import json
import numpy as np
import pyarrow as pa
import pytest

from cadw.core.memory_guard import MemoryGuard, MemoryLimitExceeded
from cadw.core.models import DataChars
from cadw.dataframe import CadwDataFrame
from cadw.dataset import Dataset
from cadw.ml.uplift import UpliftForest
from cadw.pipeline import Pipeline


def _mk_uplift_df(
    X: np.ndarray,
    t: np.ndarray,
    y: np.ndarray,
    tmp_path,
    name: str = "ds",
    batch_size: int = 20,
) -> CadwDataFrame:
    schema = pa.schema([
        pa.field("x0", pa.float64(), nullable=True),
        pa.field("x1", pa.float64(), nullable=True),
        pa.field("t", pa.int64(), nullable=True),
        pa.field("y", pa.int64(), nullable=True),
    ])
    batches = [
        pa.RecordBatch.from_arrays(
            [
                pa.array(X[i:i + batch_size, 0], type=pa.float64()),
                pa.array(X[i:i + batch_size, 1], type=pa.float64()),
                pa.array(t[i:i + batch_size], type=pa.int64()),
                pa.array(y[i:i + batch_size], type=pa.int64()),
            ],
            schema=schema,
        )
        for i in range(0, len(y), batch_size)
    ]
    ds = Dataset.from_batches(schema, batches, str(tmp_path / name))
    return CadwDataFrame(ds)


def _col_to_numpy(df: CadwDataFrame, col: str) -> np.ndarray:
    parts = [b.column(col).to_numpy() for b in df._iter_filtered_batches()]
    return np.concatenate(parts) if parts else np.array([], dtype=np.float64)


def test_uplift_forest_step_full_contract(tmp_path):
    rng = np.random.default_rng(42)
    n = 120
    X = rng.normal(0.0, 1.0, size=(n, 2))
    t = (np.arange(n) % 2).astype(np.int64)
    p = np.where((X[:, 0] > 0.0) & (t == 1), 0.85, 0.25)
    y = (rng.uniform(0.0, 1.0, size=n) < p).astype(np.int64)
    cols = ["x0", "x1"]

    df_single = _mk_uplift_df(X, t, y, tmp_path, "single", batch_size=n)
    df_multi = _mk_uplift_df(X, t, y, tmp_path, "multi", batch_size=24)

    # 1. Standalone + JSON roundtrip
    step = UpliftForest(cols, "t", "y", n_estimators=10, max_depth=2, seed=42, batch_size=24)
    assert step.state_bytes() == 0

    step.fit(df_multi)
    sb = step.state_bytes()
    assert sb > 0

    # 3. Multi-batch parity (batch_size=24 vs single batch)
    pred_multi = _col_to_numpy(step.predict(df_multi), "uplift")
    pred_single = _col_to_numpy(
        UpliftForest(cols, "t", "y", n_estimators=10, max_depth=2, seed=42)
        .fit(df_single)
        .predict(df_single),
        "uplift",
    )
    np.testing.assert_allclose(pred_multi, pred_single, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(pred_multi, step.predict_numpy(X), rtol=1e-12, atol=1e-12)
    assert step.state_bytes() == sb

    payload = json.loads(json.dumps(step.to_dict()))
    restored = UpliftForest.from_dict(payload)
    assert restored.state_bytes() == sb
    np.testing.assert_allclose(
        pred_multi, _col_to_numpy(restored.predict(df_multi), "uplift"), rtol=1e-12, atol=1e-12
    )

    # 2. Pipeline + JSON serialization (to_json / from_json)
    pipe = Pipeline()
    pipe.add_step(
        "uplift",
        UpliftForest(cols, "t", None, n_estimators=10, max_depth=2, seed=42),
    )
    pipe.fit(df_multi, target="y")
    pipe_pred = _col_to_numpy(pipe.predict(df_multi), "uplift")
    np.testing.assert_allclose(pred_multi, pipe_pred, rtol=1e-12, atol=1e-12)

    pipe_dir = tmp_path / "saved_uplift_pipe"
    pipe.to_json(pipe_dir)
    pipe_restored = Pipeline.from_json(pipe_dir)
    np.testing.assert_allclose(
        pipe_pred, _col_to_numpy(pipe_restored.predict(df_multi), "uplift"), rtol=1e-12, atol=1e-12
    )

    # 4. MemoryGuard enforcement on Step
    tight_mg = MemoryGuard(max_memory_mb=0.0001)
    with pytest.raises(MemoryLimitExceeded):
        UpliftForest(cols, "t", "y", n_estimators=50, max_depth=3).fit(
            df_multi, memory_guard=tight_mg
        )

    # 5. YAML card estimate_state_bytes
    schema = df_multi._dataset.schema
    assert schema is not None
    dc = DataChars(schema, n, 32)
    est = step.estimate_state_bytes(dc)
    assert isinstance(est, int) and est >= 0
