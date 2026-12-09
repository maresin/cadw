import json
import numpy as np
import pyarrow as pa
import pytest

from cadw.core.memory_guard import MemoryGuard, MemoryLimitExceeded
from cadw.core.models import DataChars
from cadw.dataframe import CadwDataFrame
from cadw.dataset import Dataset
from cadw.ts.hampel import HampelDetector
from cadw.pipeline import Pipeline


def _mk_series_df(y: np.ndarray, tmp_path, name: str = "ds", batch_size: int = 16) -> CadwDataFrame:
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


def test_hampel_detector_step_full_contract(tmp_path):
    rng = np.random.default_rng(42)
    n = 80
    y = rng.normal(0.0, 0.2, size=n)
    y.put(40, 25.0)

    df_single = _mk_series_df(y, tmp_path, "single", batch_size=n)
    df_multi = _mk_series_df(y, tmp_path, "multi", batch_size=7)

    # 1. Standalone + JSON roundtrip
    step = HampelDetector("y", window_size=7, n_sigma=3.0, batch_size=7)
    assert step.state_bytes() == 0

    step.fit(df_multi)
    sb = step.state_bytes()
    assert sb > 0
    assert step.window_size_ == 7

    # 3. Multi-batch parity (batch_size=7 vs single batch — bit-identical across boundaries!)
    pred_multi = step.predict(df_multi)
    scores_multi = _col_to_numpy(pred_multi, "hampel_score")
    labels_multi = _col_to_numpy(pred_multi, "hampel_label")

    pred_single = (
        HampelDetector("y", window_size=7, n_sigma=3.0)
        .fit(df_single)
        .predict(df_single)
    )
    scores_single = _col_to_numpy(pred_single, "hampel_score")
    np.testing.assert_allclose(scores_multi, scores_single, rtol=1e-12, atol=1e-12)
    assert int(labels_multi.take(40)) == 1
    assert step.state_bytes() == sb

    payload = json.loads(json.dumps(step.to_dict()))
    restored = HampelDetector.from_dict(payload)
    assert restored.state_bytes() == sb
    np.testing.assert_allclose(
        scores_multi, _col_to_numpy(restored.predict(df_multi), "hampel_score")
    )

    # 2. Pipeline + JSON serialization (to_json / from_json)
    pipe = Pipeline()
    pipe.add_step("hampel", HampelDetector(None, window_size=7, n_sigma=3.0))
    pipe.fit(df_multi, target="y")
    pipe_scores = _col_to_numpy(pipe.predict(df_multi), "hampel_score")
    np.testing.assert_allclose(scores_multi, pipe_scores, rtol=1e-12, atol=1e-12)

    pipe_dir = tmp_path / "saved_hampel_pipe"
    pipe.to_json(pipe_dir)
    pipe_restored = Pipeline.from_json(pipe_dir)
    np.testing.assert_allclose(
        pipe_scores, _col_to_numpy(pipe_restored.predict(df_multi), "hampel_score")
    )

    # 4. MemoryGuard enforcement on Step
    tight_mg = MemoryGuard(max_memory_mb=0.0001)
    with pytest.raises(MemoryLimitExceeded):
        HampelDetector("y", window_size=7).fit(df_multi, memory_guard=tight_mg)

    # 5. YAML card estimate_state_bytes
    schema = df_multi._dataset.schema
    assert schema is not None
    dc = DataChars(schema=schema, n_rows=n, row_size_bytes=8)
    est = step.estimate_state_bytes(dc)
    assert isinstance(est, int) and est > 0
