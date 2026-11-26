import json
import numpy as np
import pyarrow as pa
import pytest

from cadw.core.memory_guard import MemoryGuard, MemoryLimitExceeded
from cadw.core.models import DataChars
from cadw.dataframe import CadwDataFrame
from cadw.dataset import Dataset
from cadw.ml.linear import LinearRegressor
from cadw.ml.stacking import Stacking
from cadw.pipeline import Pipeline


def _mk_stk_df(
    X: np.ndarray,
    y: np.ndarray,
    tmp_path,
    name: str = "ds",
    batch_size: int = 12,
) -> CadwDataFrame:
    schema = pa.schema([
        pa.field("x0", pa.float64(), nullable=True),
        pa.field("x1", pa.float64(), nullable=True),
        pa.field("y", pa.float64(), nullable=True),
    ])
    batches = [
        pa.RecordBatch.from_arrays(
            [
                pa.array(X[i:i + batch_size, 0], type=pa.float64()),
                pa.array(X[i:i + batch_size, 1], type=pa.float64()),
                pa.array(y[i:i + batch_size], type=pa.float64()),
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


def test_stacking_step_full_contract(tmp_path):
    rng = np.random.default_rng(42)
    n = 48
    X = rng.normal(0.0, 1.0, size=(n, 2))
    y = 2.0 * X[:, 0] - 1.5 * X[:, 1] + 0.5
    cols = ["x0", "x1"]

    df_single = _mk_stk_df(X, y, tmp_path, "single", batch_size=n)
    df_multi = _mk_stk_df(X, y, tmp_path, "multi", batch_size=12)

    base_specs = [
        ("ols_all", LinearRegressor(cols, "y")),
        ("ols_x0", LinearRegressor(["x0"], "y")),
    ]
    meta_spec = LinearRegressor(["base_ols_all", "base_ols_x0"], "y")

    # 1. Standalone + JSON roundtrip
    step = Stacking(
        cols,
        "y",
        base_models=base_specs,
        meta_learner=meta_spec,
        cv=3,
        task="regression",
        seed=42,
        batch_size=12,
    )
    assert step.state_bytes() == 0

    step.fit(df_multi)
    sb = step.state_bytes()
    assert sb > 0

    # 3. Multi-batch parity (batch_size=12 vs single batch)
    pred_multi = _col_to_numpy(step.predict(df_multi), "stacking_pred")
    pred_single = _col_to_numpy(
        Stacking(
            cols,
            "y",
            base_models=base_specs,
            meta_learner=meta_spec,
            cv=3,
            task="regression",
            seed=42,
        )
        .fit(df_single)
        .predict(df_single),
        "stacking_pred",
    )
    np.testing.assert_allclose(pred_multi, pred_single, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(pred_multi, y, rtol=1e-2, atol=1e-2)
    np.testing.assert_allclose(pred_multi, step.predict_numpy(X), rtol=1e-12, atol=1e-12)
    assert step.state_bytes() == sb

    payload = json.loads(json.dumps(step.to_dict()))
    restored = Stacking.from_dict(payload)
    assert restored.state_bytes() == sb
    np.testing.assert_allclose(
        pred_multi, _col_to_numpy(restored.predict(df_multi), "stacking_pred"), rtol=1e-12, atol=1e-12
    )

    # 2. Pipeline + JSON serialization (to_json / from_json)
    pipe = Pipeline()
    pipe.add_step(
        "stk",
        Stacking(
            cols,
            None,
            base_models=base_specs,
            meta_learner=meta_spec,
            cv=3,
            task="regression",
            seed=42,
        ),
    )
    pipe.fit(df_multi, target="y")
    pipe_pred = _col_to_numpy(pipe.predict(df_multi), "stacking_pred")
    np.testing.assert_allclose(pred_multi, pipe_pred, rtol=1e-12, atol=1e-12)

    pipe_dir = tmp_path / "saved_stk_pipe"
    pipe.to_json(pipe_dir)
    pipe_restored = Pipeline.from_json(pipe_dir)
    np.testing.assert_allclose(
        pipe_pred, _col_to_numpy(pipe_restored.predict(df_multi), "stacking_pred"), rtol=1e-12, atol=1e-12
    )

    # 4. MemoryGuard enforcement on Step
    tight_mg = MemoryGuard(max_memory_mb=0.0001)
    with pytest.raises(MemoryLimitExceeded):
        Stacking(
            cols,
            "y",
            base_models=base_specs,
            meta_learner=meta_spec,
            cv=3,
            task="regression",
        ).fit(df_multi, memory_guard=tight_mg)

    # 5. YAML card estimate_state_bytes
    schema = df_multi._dataset.schema
    assert schema is not None
    dc = DataChars(schema, n, 24)
    est = step.estimate_state_bytes(dc)
    assert isinstance(est, int) and est >= 0