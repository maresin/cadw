import json
import numpy as np
import pyarrow as pa
import pytest

from cadw.core.memory_guard import MemoryGuard, MemoryLimitExceeded
from cadw.core.models import DataChars
from cadw.dataframe import CadwDataFrame
from cadw.dataset import Dataset
from cadw.ml.weibull_aft import WeibullAFT
from cadw.pipeline import Pipeline


def _mk_waft_df(
    X: np.ndarray,
    t: np.ndarray,
    e: np.ndarray,
    tmp_path,
    name: str = "ds",
    batch_size: int = 12,
) -> CadwDataFrame:
    schema = pa.schema([
        pa.field("x0", pa.float64(), nullable=True),
        pa.field("x1", pa.float64(), nullable=True),
        pa.field("t", pa.float64(), nullable=True),
        pa.field("e", pa.int64(), nullable=True),
    ])
    batches = [
        pa.RecordBatch.from_arrays(
            [
                pa.array(X[i:i + batch_size, 0], type=pa.float64()),
                pa.array(X[i:i + batch_size, 1], type=pa.float64()),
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


def test_weibull_aft_step_full_contract(tmp_path):
    rng = np.random.default_rng(42)
    n = 60
    X = rng.normal(0.0, 1.0, size=(n, 2))
    t = np.exp(1.5 + 0.6 * X[:, 0] - 0.4 * X[:, 1] + rng.normal(0.0, 0.1, size=n))
    e = np.ones(n, dtype=np.int64)
    cols = ["x0", "x1"]

    df_single = _mk_waft_df(X, t, e, tmp_path, "single", batch_size=n)
    df_multi = _mk_waft_df(X, t, e, tmp_path, "multi", batch_size=12)

    # 1. Standalone + JSON roundtrip
    step = WeibullAFT(cols, time_col="t", event_col="e", batch_size=12)
    assert step.state_bytes() == 0

    step.fit(df_multi)
    sb = step.state_bytes()
    assert sb > 0

    # 3. Multi-batch parity (batch_size=12 vs single batch)
    pred_multi = _col_to_numpy(step.predict(df_multi), "median_time")
    pred_single = _col_to_numpy(
        WeibullAFT(cols, time_col="t", event_col="e")
        .fit(df_single)
        .predict(df_single),
        "median_time",
    )
    np.testing.assert_allclose(pred_multi, pred_single, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(pred_multi, step.predict_numpy(X), rtol=1e-12, atol=1e-12)
    assert step.state_bytes() == sb

    payload = json.loads(json.dumps(step.to_dict()))
    restored = WeibullAFT.from_dict(payload)
    assert restored.state_bytes() == sb
    np.testing.assert_allclose(
        pred_multi, _col_to_numpy(restored.predict(df_multi), "median_time"), rtol=1e-12, atol=1e-12
    )

    # 2. Pipeline + JSON serialization (to_json / from_json)
    pipe = Pipeline()
    pipe.add_step("waft", WeibullAFT(cols, time_col=None, event_col="e"))
    pipe.fit(df_multi, target="t")
    pipe_pred = _col_to_numpy(pipe.predict(df_multi), "median_time")
    np.testing.assert_allclose(pred_multi, pipe_pred, rtol=1e-12, atol=1e-12)

    pipe_dir = tmp_path / "saved_waft_pipe"
    pipe.to_json(pipe_dir)
    pipe_restored = Pipeline.from_json(pipe_dir)
    np.testing.assert_allclose(
        pipe_pred, _col_to_numpy(pipe_restored.predict(df_multi), "median_time"), rtol=1e-12, atol=1e-12
    )

    # 4. MemoryGuard enforcement on Step
    tight_mg = MemoryGuard(max_memory_mb=0.0001)
    with pytest.raises(MemoryLimitExceeded):
        WeibullAFT(cols, time_col="t", event_col="e").fit(df_multi, memory_guard=tight_mg)

    # 5. YAML card estimate_state_bytes
    schema = df_multi._dataset.schema
    assert schema is not None
    dc = DataChars(schema, n, 32)
    est = step.estimate_state_bytes(dc)
    assert isinstance(est, int) and est >= 0
