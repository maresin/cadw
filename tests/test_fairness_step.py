import json
import numpy as np
import pyarrow as pa
import pytest

from cadw.core.memory_guard import MemoryGuard, MemoryLimitExceeded
from cadw.core.models import DataChars
from cadw.dataframe import CadwDataFrame
from cadw.dataset import Dataset
from cadw.ops.fairness import FairnessAudit
from cadw.pipeline import Pipeline


def _mk_fairness_df(
    groups: list[str],
    yt: np.ndarray,
    yp: np.ndarray,
    tmp_path,
    name: str = "ds",
    batch_size: int = 10,
) -> CadwDataFrame:
    schema = pa.schema([
        pa.field("g", pa.string(), nullable=True),
        pa.field("yt", pa.int64(), nullable=True),
        pa.field("yp", pa.int64(), nullable=True),
    ])
    batches = [
        pa.RecordBatch.from_arrays(
            [
                pa.array(groups[i:i + batch_size], type=pa.string()),
                pa.array(yt[i:i + batch_size], type=pa.int64()),
                pa.array(yp[i:i + batch_size], type=pa.int64()),
            ],
            schema=schema,
        )
        for i in range(0, len(yt), batch_size)
    ]
    ds = Dataset.from_batches(schema, batches, str(tmp_path / name))
    return CadwDataFrame(ds)


def _col_to_numpy(df: CadwDataFrame, col: str) -> np.ndarray:
    parts = [b.column(col).to_numpy() for b in df._iter_filtered_batches()]
    return np.concatenate(parts) if parts else np.array([], dtype=np.float64)


def test_fairness_audit_step_full_contract(tmp_path):
    # Group A: 20 rows, PPR = 0.8; Group B: 20 rows, PPR = 0.3 -> DP diff = 0.5
    groups = ["A"] * 20 + ["B"] * 20
    yt = np.tile(np.arange(2, dtype=np.int64), 20)
    yp = np.concatenate([
        np.where(np.arange(20) < 16, 1, 0).astype(np.int64),
        np.where(np.arange(20) < 6, 1, 0).astype(np.int64),
    ])

    df_single = _mk_fairness_df(groups, yt, yp, tmp_path, "single", batch_size=40)
    df_multi = _mk_fairness_df(groups, yt, yp, tmp_path, "multi", batch_size=8)

    # 1. Standalone + JSON roundtrip
    step = FairnessAudit("g", "yt", "yp", batch_size=8)
    assert step.state_bytes() == 0

    step.fit(df_multi)
    sb = step.state_bytes()
    assert sb > 0
    assert step.metrics_["demographic_parity_difference"] == pytest.approx(0.5)

    # 3. Multi-batch parity (batch_size=8 vs single batch)
    preds_multi = _col_to_numpy(step.predict(df_multi), "fairness_dp_diff")
    preds_single = _col_to_numpy(
        FairnessAudit("g", "yt", "yp").fit(df_single).predict(df_single),
        "fairness_dp_diff",
    )
    np.testing.assert_allclose(preds_multi, preds_single, rtol=1e-12, atol=1e-12)
    assert step.state_bytes() == sb

    payload = json.loads(json.dumps(step.to_dict()))
    restored = FairnessAudit.from_dict(payload)
    assert restored.state_bytes() == sb
    assert restored.metrics_["demographic_parity_difference"] == pytest.approx(0.5)
    np.testing.assert_allclose(
        preds_multi, _col_to_numpy(restored.predict(df_multi), "fairness_dp_diff")
    )

    # 2. Pipeline + JSON serialization (to_json / from_json)
    pipe = Pipeline()
    pipe.add_step("fairness", FairnessAudit("g", None, "yp"))
    pipe.fit(df_multi, target="yt")
    pipe_preds = _col_to_numpy(pipe.predict(df_multi), "fairness_dp_diff")
    np.testing.assert_allclose(preds_multi, pipe_preds, rtol=1e-12, atol=1e-12)

    pipe_dir = tmp_path / "saved_fairness_pipe"
    pipe.to_json(pipe_dir)
    pipe_restored = Pipeline.from_json(pipe_dir)
    np.testing.assert_allclose(
        pipe_preds, _col_to_numpy(pipe_restored.predict(df_multi), "fairness_dp_diff")
    )

    # 4. MemoryGuard enforcement on Step
    tight_mg = MemoryGuard(max_memory_mb=0.0001)
    with pytest.raises(MemoryLimitExceeded):
        FairnessAudit("g", "yt", "yp").fit(df_multi, memory_guard=tight_mg)

    # 5. YAML card estimate_state_bytes
    dc = DataChars(schema=df_multi._dataset.schema, n_rows=40, row_size_bytes=24)
    est = step.estimate_state_bytes(dc)
    assert isinstance(est, int) and est > 0
