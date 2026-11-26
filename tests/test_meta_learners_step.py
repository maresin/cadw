import json
import numpy as np
import pyarrow as pa
import pytest

from cadw.core.memory_guard import MemoryGuard, MemoryLimitExceeded
from cadw.core.models import DataChars
from cadw.dataframe import CadwDataFrame
from cadw.dataset import Dataset
from cadw.ml.meta_learners import MetaLearner
from cadw.pipeline import Pipeline


def _mk_causal_df(
    X: np.ndarray,
    t: np.ndarray,
    y: np.ndarray,
    tmp_path,
    name: str = "ds",
    batch_size: int = 10,
) -> CadwDataFrame:
    schema = pa.schema([
        pa.field("x0", pa.float64(), nullable=True),
        pa.field("x1", pa.float64(), nullable=True),
        pa.field("t", pa.float64(), nullable=True),
        pa.field("y", pa.float64(), nullable=True),
    ])
    batches = [
        pa.RecordBatch.from_arrays(
            [
                pa.array(X[i:i + batch_size, 0], type=pa.float64()),
                pa.array(X[i:i + batch_size, 1], type=pa.float64()),
                pa.array(t[i:i + batch_size], type=pa.float64()),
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


def test_meta_learner_step_full_contract(tmp_path):
    rng = np.random.default_rng(42)
    n = 48
    X = rng.normal(0.0, 1.0, size=(n, 2))
    t = (np.arange(n) % 2).astype(np.float64)
    y = 2.0 * X[:, 0] + 3.0 * t + rng.normal(0.0, 0.1, size=n)
    cols = ["x0", "x1"]

    df_single = _mk_causal_df(X, t, y, tmp_path, "single", batch_size=n)
    df_multi = _mk_causal_df(X, t, y, tmp_path, "multi", batch_size=12)

    # 1. Standalone + JSON roundtrip
    step = MetaLearner(cols, "t", "y", kind="t", n_estimators=8, max_depth=2, batch_size=12)
    assert step.state_bytes() == 0

    step.fit(df_multi)
    sb = step.state_bytes()
    assert sb > 0
    assert "share_outside_005_095" in step.overlap_

    # 3. Multi-batch parity (batch_size=12 vs single batch)
    pred_multi = step.predict(df_multi)
    cate_multi = _col_to_numpy(pred_multi, "cate")
    prop_multi = _col_to_numpy(pred_multi, "propensity")

    pred_single = (
        MetaLearner(cols, "t", "y", kind="t", n_estimators=8, max_depth=2)
        .fit(df_single)
        .predict(df_single)
    )
    np.testing.assert_allclose(cate_multi, _col_to_numpy(pred_single, "cate"), rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(prop_multi, _col_to_numpy(pred_single, "propensity"), rtol=1e-10, atol=1e-10)
    assert float(np.mean(cate_multi)) == pytest.approx(3.0, abs=0.6)
    assert step.state_bytes() == sb

    payload = json.loads(json.dumps(step.to_dict()))
    restored = MetaLearner.from_dict(payload)
    assert restored.state_bytes() == sb
    np.testing.assert_allclose(
        cate_multi, _col_to_numpy(restored.predict(df_multi), "cate"), rtol=1e-10, atol=1e-10
    )

    # 2. Pipeline + JSON serialization (to_json / from_json)
    pipe = Pipeline()
    pipe.add_step(
        "meta",
        MetaLearner(cols, "t", None, kind="t", n_estimators=8, max_depth=2),
    )
    pipe.fit(df_multi, target="y")
    pipe_cate = _col_to_numpy(pipe.predict(df_multi), "cate")
    np.testing.assert_allclose(cate_multi, pipe_cate, rtol=1e-10, atol=1e-10)

    pipe_dir = tmp_path / "saved_meta_pipe"
    pipe.to_json(pipe_dir)
    pipe_restored = Pipeline.from_json(pipe_dir)
    np.testing.assert_allclose(
        pipe_cate, _col_to_numpy(pipe_restored.predict(df_multi), "cate"), rtol=1e-10, atol=1e-10
    )

    # 4. MemoryGuard enforcement on Step
    tight_mg = MemoryGuard(max_memory_mb=0.0001)
    with pytest.raises(MemoryLimitExceeded):
        MetaLearner(cols, "t", "y", kind="t", n_estimators=20).fit(
            df_multi, memory_guard=tight_mg
        )

    # 5. YAML card estimate_state_bytes
    schema = df_multi._dataset.schema
    assert schema is not None
    dc = DataChars(n_rows=n, row_size_bytes=32, schema=schema)
    est = step.estimate_state_bytes(dc)
    assert isinstance(est, int) and est >= 0

    # 6. Polymorphic base_regressor (any Model Step, e.g. LinearRegressor / future CadwBoost)
    from cadw.ml.linear import LinearRegressor

    poly_step = MetaLearner(
        cols, "t", "y", kind="t", base_regressor=LinearRegressor(alpha=0.01)
    ).fit(df_multi)
    poly_cate = _col_to_numpy(poly_step.predict(df_multi), "cate")
    assert float(np.mean(poly_cate)) == pytest.approx(3.0, abs=0.2)
    poly_restored = MetaLearner.from_dict(json.loads(json.dumps(poly_step.to_dict())))
    np.testing.assert_allclose(
        poly_cate, _col_to_numpy(poly_restored.predict(df_multi), "cate"), rtol=1e-12, atol=1e-12
    )

