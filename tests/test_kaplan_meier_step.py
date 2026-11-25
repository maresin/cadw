import json
import numpy as np
import pyarrow as pa
import pytest

from cadw.core.memory_guard import MemoryGuard, MemoryLimitExceeded
from cadw.core.models import DataChars
from cadw.dataframe import CadwDataFrame
from cadw.dataset import Dataset
from cadw.ml.kaplan_meier import KaplanMeier
from cadw.pipeline import Pipeline


def _mk_km_df(
    t: np.ndarray,
    e: np.ndarray,
    tmp_path,
    name: str = "ds",
    batch_size: int = 8,
) -> CadwDataFrame:
    schema = pa.schema([
        pa.field("t", pa.float64(), nullable=True),
        pa.field("e", pa.int64(), nullable=True),
    ])
    batches = [
        pa.RecordBatch.from_arrays(
            [
                pa.array(t[i:i + batch_size], type=pa.float64()),
                pa.array(e[i:i + batch_size], type=pa.int64()),
            ],
            schema=schema,
        )
        for i in range(0, len(t), batch_size)
    ]
    ds = Dataset.from_batches(schema, batches, str(tmp_path / name))
    return CadwDataFrame(ds)


def _col_to_numpy(df: CadwDataFrame, col: str) -> np.ndarray:
    parts = [b.column(col).to_numpy() for b in df._iter_filtered_batches()]
    return np.concatenate(parts) if parts else np.array([], dtype=np.float64)


def test_kaplan_meier_step_full_contract(tmp_path):
    t = np.array([1.0, 2.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 10.0] * 3, dtype=np.float64)
    e = np.array([1, 1, 0, 1, 0, 1, 1, 0, 1, 1] * 3, dtype=np.int64)

    df_single = _mk_km_df(t, e, tmp_path, "single", batch_size=len(t))
    df_multi = _mk_km_df(t, e, tmp_path, "multi", batch_size=5)

    # 1. Standalone + JSON roundtrip
    step = KaplanMeier("t", "e", batch_size=5)
    assert step.state_bytes() == 0

    step.fit(df_multi)
    sb = step.state_bytes()
    assert sb > 0
    assert step.survival_at(0.5) == pytest.approx(1.0)
    assert 0.0 <= step.survival_at(5.0) <= 1.0

    # 3. Multi-batch parity (batch_size=5 vs single batch)
    preds_multi = _col_to_numpy(step.predict(df_multi), "survival_prob")
    preds_single = _col_to_numpy(
        KaplanMeier("t", "e").fit(df_single).predict(df_single),
        "survival_prob",
    )
    np.testing.assert_allclose(preds_multi, preds_single, rtol=1e-12, atol=1e-12)
    assert step.state_bytes() == sb

    payload = json.loads(json.dumps(step.to_dict()))
    restored = KaplanMeier.from_dict(payload)
    assert restored.state_bytes() == sb
    np.testing.assert_allclose(
        preds_multi, _col_to_numpy(restored.predict(df_multi), "survival_prob")
    )

    # 2. Pipeline + JSON serialization (to_json / from_json)
    pipe = Pipeline()
    pipe.add_step("km", KaplanMeier("t", None))
    pipe.fit(df_multi, target="e")
    pipe_preds = _col_to_numpy(pipe.predict(df_multi), "survival_prob")
    np.testing.assert_allclose(preds_multi, pipe_preds, rtol=1e-12, atol=1e-12)

    pipe_dir = tmp_path / "saved_km_pipe"
    pipe.to_json(pipe_dir)
    pipe_restored = Pipeline.from_json(pipe_dir)
    np.testing.assert_allclose(
        pipe_preds, _col_to_numpy(pipe_restored.predict(df_multi), "survival_prob")
    )

    # 4. MemoryGuard enforcement on Step
    tight_mg = MemoryGuard(max_memory_mb=0.0001)
    with pytest.raises(MemoryLimitExceeded):
        KaplanMeier("t", "e").fit(df_multi, memory_guard=tight_mg)

    # 5. YAML card estimate_state_bytes
    schema = df_multi._dataset.schema
    assert schema is not None
    dc = DataChars(n_rows=len(t), row_size_bytes=16, schema=schema)
    est = step.estimate_state_bytes(dc)
    assert isinstance(est, int) and est >= 0
