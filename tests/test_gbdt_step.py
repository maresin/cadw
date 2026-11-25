import json
import numpy as np
import pyarrow as pa
import pytest

from cadw.core.memory_guard import MemoryGuard, MemoryLimitExceeded
from cadw.core.models import DataChars
from cadw.dataframe import CadwDataFrame
from cadw.dataset import Dataset
from cadw.ml.gbdt import (
    GBDTClassifierStep,
    GBDTMulticlassStep,
    GBDTRegressorStep,
)
from cadw.pipeline import Pipeline


def _mk_df(
    X: np.ndarray,
    y: np.ndarray,
    tmp_path,
    name: str = "ds",
    batch_size: int = 20,
) -> CadwDataFrame:
    schema = pa.schema([
        pa.field("x0", pa.float64(), nullable=True),
        pa.field("x1", pa.float64(), nullable=True),
        pa.field("y", pa.float64(), nullable=True),
    ])
    batches = [
        pa.RecordBatch.from_arrays(
            [
                pa.array(X[i:i + batch_size, 0]),
                pa.array(X[i:i + batch_size, 1]),
                pa.array(y[i:i + batch_size]),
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


@pytest.mark.parametrize("kind", ["regressor", "classifier", "multiclass"])
def test_gbdt_steps_full_contract(tmp_path, kind):
    rng = np.random.default_rng(42)
    X = rng.normal(0.0, 1.0, size=(90, 2))
    if kind == "regressor":
        y = 2.5 * X[:, 0] - 1.5 * X[:, 1] + 0.5
        step_cls = GBDTRegressorStep
        kwargs = dict(n_estimators=10, max_depth=2)
    elif kind == "classifier":
        y = ((X[:, 0] + X[:, 1]) > 0.0).astype(np.float64)
        step_cls = GBDTClassifierStep
        kwargs = dict(n_estimators=10, max_depth=2)
    else:
        y = np.where(X[:, 0] < -0.4, 0.0, np.where(X[:, 0] < 0.4, 1.0, 2.0))
        step_cls = GBDTMulticlassStep
        kwargs = dict(n_estimators=10, max_depth=2, n_classes=3)

    df_single = _mk_df(X, y, tmp_path, f"{kind}_single", batch_size=90)
    df_multi = _mk_df(X, y, tmp_path, f"{kind}_multi", batch_size=15)

    # 1. Standalone + JSON roundtrip + Pattern C predict_numpy
    step = step_cls(["x0", "x1"], "y", **kwargs)
    assert step.state_bytes() == 0

    step.fit(df_multi)
    sb = step.state_bytes()
    assert sb > 0

    np_preds = step.predict_numpy(X)
    np.testing.assert_array_equal(np_preds, step.model_.predict(X))

    # 3. Multi-batch parity (batch_size=15 vs single batch)
    preds_multi = _col_to_numpy(step.predict(df_multi), "y_pred")
    preds_single = _col_to_numpy(
        step_cls(["x0", "x1"], "y", **kwargs).fit(df_single).predict(df_single),
        "y_pred",
    )
    np.testing.assert_allclose(preds_multi, preds_single, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(preds_multi, np_preds, rtol=1e-12, atol=1e-12)
    assert step.state_bytes() == sb

    payload = json.loads(json.dumps(step.to_dict()))
    restored = step_cls.from_dict(payload)
    assert restored.state_bytes() == sb
    np.testing.assert_allclose(
        preds_multi, _col_to_numpy(restored.predict(df_multi), "y_pred")
    )

    # 2. Pipeline + JSON serialization (to_json / from_json)
    pipe = Pipeline()
    pipe.add_step("gbdt", step_cls(["x0", "x1"], None, **kwargs))
    pipe.fit(df_multi, target="y")
    pipe_preds = _col_to_numpy(pipe.predict(df_multi), "y_pred")
    np.testing.assert_allclose(preds_multi, pipe_preds, rtol=1e-12, atol=1e-12)

    pipe_dir = tmp_path / f"saved_gbdt_{kind}_pipe"
    pipe.to_json(pipe_dir)
    pipe_restored = Pipeline.from_json(pipe_dir)
    np.testing.assert_allclose(
        pipe_preds, _col_to_numpy(pipe_restored.predict(df_multi), "y_pred")
    )

    # 4. MemoryGuard enforcement on Step
    tight_mg = MemoryGuard(max_memory_mb=0.0005)
    with pytest.raises(MemoryLimitExceeded):
        step_cls(["x0", "x1"], "y", **kwargs).fit(df_multi, memory_guard=tight_mg)

    # 5. YAML card estimate_state_bytes
    dc = DataChars(schema=df_multi._dataset.schema, n_rows=90, row_size_bytes=24)
    est = step.estimate_state_bytes(dc)
    assert isinstance(est, int) and est > 0
