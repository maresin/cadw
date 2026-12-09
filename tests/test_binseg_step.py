import json
import numpy as np
import pyarrow as pa
import pytest

from cadw.core.memory_guard import MemoryGuard, MemoryLimitExceeded
from cadw.core.models import DataChars
from cadw.dataframe import CadwDataFrame
from cadw.dataset import Dataset
from cadw.ts.binseg import BinarySegmentation
from cadw.pipeline import Pipeline


def _mk_series_df(y: np.ndarray, tmp_path, name: str = "ds", batch_size: int = 20) -> CadwDataFrame:
    schema = pa.schema([pa.field("y", pa.float64(), nullable=True)])
    batches = [
        pa.RecordBatch.from_arrays([pa.array(y[i:i + batch_size])], schema=schema)
        for i in range(0, len(y), batch_size)
    ]
    ds = Dataset.from_batches(schema, batches, str(tmp_path / name))
    return CadwDataFrame(ds)


def _col_to_numpy(df: CadwDataFrame, col: str) -> np.ndarray:
    parts = [b.column(col).to_numpy() for b in df._iter_filtered_batches()]
    return np.concatenate(parts) if parts else np.array([], dtype=np.float64)


def test_binseg_step_full_contract(tmp_path):
    rng = np.random.default_rng(123)
    seg1 = rng.normal(0.0, 0.1, size=40)
    seg2 = rng.normal(5.0, 0.1, size=40)
    seg3 = rng.normal(-3.0, 0.1, size=40)
    y = np.concatenate([seg1, seg2, seg3])

    df_single = _mk_series_df(y, tmp_path, "single", batch_size=120)
    df_multi = _mk_series_df(y, tmp_path, "multi", batch_size=15)

    # 1. Standalone + JSON roundtrip
    step = BinarySegmentation("y", n_bkps=2, min_size=15, batch_size=15)
    assert step.state_bytes() == 0

    step.fit(df_multi)
    sb = step.state_bytes()
    assert sb > 0
    np.testing.assert_array_equal(step.changepoints_, np.array([40, 80], dtype=np.int64))

    # 3. Multi-batch parity (batch_size=15 vs single batch)
    pred_multi = step.predict(df_multi)
    scores_multi = _col_to_numpy(pred_multi, "changepoint_score")
    labels_multi = _col_to_numpy(pred_multi, "changepoint_label")

    pred_single = (
        BinarySegmentation("y", n_bkps=2, min_size=15)
        .fit(df_single)
        .predict(df_single)
    )
    scores_single = _col_to_numpy(pred_single, "changepoint_score")
    np.testing.assert_array_equal(scores_multi, scores_single)
    assert int(labels_multi.take(40)) == 1
    assert int(labels_multi.take(80)) == 1
    assert step.state_bytes() == sb

    payload = json.loads(json.dumps(step.to_dict()))
    restored = BinarySegmentation.from_dict(payload)
    assert restored.state_bytes() == sb
    np.testing.assert_array_equal(restored.changepoints_, step.changepoints_)
    np.testing.assert_array_equal(
        scores_multi, _col_to_numpy(restored.predict(df_multi), "changepoint_score")
    )

    # 2. Pipeline + JSON serialization (to_json / from_json)
    pipe = Pipeline()
    pipe.add_step("binseg", BinarySegmentation("y", n_bkps=2, min_size=15))
    pipe.fit(df_multi, target="y")
    pipe_scores = _col_to_numpy(pipe.predict(df_multi), "changepoint_score")
    np.testing.assert_array_equal(scores_multi, pipe_scores)

    pipe_dir = tmp_path / "saved_binseg_pipe"
    pipe.to_json(pipe_dir)
    pipe_restored = Pipeline.from_json(pipe_dir)
    np.testing.assert_array_equal(
        pipe_scores, _col_to_numpy(pipe_restored.predict(df_multi), "changepoint_score")
    )

    # 4. MemoryGuard enforcement on Step
    tight_mg = MemoryGuard(max_memory_mb=0.0005)
    with pytest.raises(MemoryLimitExceeded):
        BinarySegmentation("y", n_bkps=2, min_size=15).fit(
            df_multi, memory_guard=tight_mg
        )

    # 5. YAML card estimate_state_bytes
    dc = DataChars(schema=df_multi._dataset.schema, n_rows=120, row_size_bytes=8)
    est = step.estimate_state_bytes(dc)
    assert isinstance(est, int) and est >= 0
