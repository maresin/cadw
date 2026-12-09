import json
import numpy as np
import pyarrow as pa
import pytest

from cadw.core.memory_guard import MemoryGuard, MemoryLimitExceeded
from cadw.core.models import DataChars
from cadw.dataframe import CadwDataFrame
from cadw.dataset import Dataset
from cadw.ts.dwt_mlead import DwtMlead
from cadw.pipeline import Pipeline


def _mk_series_df(y: np.ndarray, tmp_path, name: str = "ds", batch_size: int = 32) -> CadwDataFrame:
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


def test_dwt_mlead_step_full_contract(tmp_path):
    rng = np.random.default_rng(42)
    n = 256
    t = np.linspace(0, 12 * np.pi, n)
    y = np.sin(t) + rng.normal(0.0, 0.05, size=n)
    y = y + np.where((np.arange(n) >= 120) & (np.arange(n) < 128), 15.0, 0.0)

    df_single = _mk_series_df(y, tmp_path, "single", batch_size=n)
    df_multi = _mk_series_df(y, tmp_path, "multi", batch_size=32)

    # 1. Standalone + JSON roundtrip
    step = DwtMlead(
        "y",
        start_level=2,
        quantile_epsilon=0.05,
        min_anomaly_consistency=2,
        batch_size=32,
    )
    assert step.state_bytes() == 0

    step.fit(df_multi)
    sb = step.state_bytes()
    assert sb > 0
    assert step.max_level_ == 8

    # 3. Multi-batch parity (batch_size=32 vs single batch)
    pred_multi = step.predict(df_multi)
    scores_multi = _col_to_numpy(pred_multi, "dwt_score")
    labels_multi = _col_to_numpy(pred_multi, "dwt_label")

    pred_single = (
        DwtMlead(
            "y",
            start_level=2,
            quantile_epsilon=0.05,
            min_anomaly_consistency=2,
        )
        .fit(df_single)
        .predict(df_single)
    )
    scores_single = _col_to_numpy(pred_single, "dwt_score")
    np.testing.assert_allclose(scores_multi, scores_single, rtol=1e-12, atol=1e-12)
    assert int(labels_multi.take(124)) == 1
    assert step.state_bytes() == sb

    payload = json.loads(json.dumps(step.to_dict()))
    restored = DwtMlead.from_dict(payload)
    assert restored.state_bytes() == sb
    np.testing.assert_array_equal(restored.level_counts_, step.level_counts_)
    np.testing.assert_allclose(
        scores_multi, _col_to_numpy(restored.predict(df_multi), "dwt_score")
    )

    # 2. Pipeline + JSON serialization (to_json / from_json)
    pipe = Pipeline()
    pipe.add_step(
        "dwt",
        DwtMlead(
            None,
            start_level=2,
            quantile_epsilon=0.05,
            min_anomaly_consistency=2,
        ),
    )
    pipe.fit(df_multi, target="y")
    pipe_scores = _col_to_numpy(pipe.predict(df_multi), "dwt_score")
    np.testing.assert_allclose(scores_multi, pipe_scores, rtol=1e-12, atol=1e-12)

    pipe_dir = tmp_path / "saved_dwt_pipe"
    pipe.to_json(pipe_dir)
    pipe_restored = Pipeline.from_json(pipe_dir)
    np.testing.assert_allclose(
        pipe_scores, _col_to_numpy(pipe_restored.predict(df_multi), "dwt_score")
    )

    # 4. MemoryGuard enforcement on Step
    tight_mg = MemoryGuard(max_memory_mb=0.0005)
    with pytest.raises(MemoryLimitExceeded):
        DwtMlead("y", start_level=2).fit(df_multi, memory_guard=tight_mg)

    # 5. YAML card estimate_state_bytes
    dc = DataChars(schema=df_multi._dataset.schema, n_rows=n, row_size_bytes=8)
    est = step.estimate_state_bytes(dc)
    assert isinstance(est, int) and est >= 0
