import json
import numpy as np
import pyarrow as pa
import pytest

from cadw.core.memory_guard import MemoryGuard, MemoryLimitExceeded
from cadw.core.models import DataChars
from cadw.dataframe import CadwDataFrame
from cadw.dataset import Dataset
from cadw.ml.logistic import LogisticRegressor
from cadw.pipeline import Pipeline


def _mk_logreg_df(
    X: np.ndarray,
    y: np.ndarray,
    tmp_path,
    name: str = "ds",
    batch_size: int = 10,
) -> CadwDataFrame:
    schema = pa.schema([
        pa.field("x0", pa.float64(), nullable=True),
        pa.field("x1", pa.float64(), nullable=True),
        pa.field("y", pa.int64(), nullable=True),
    ])
    batches = [
        pa.RecordBatch.from_arrays(
            [
                pa.array(X[i:i + batch_size, 0], type=pa.float64()),
                pa.array(X[i:i + batch_size, 1], type=pa.float64()),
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


def test_logistic_regressor_step_full_contract(tmp_path):
    rng = np.random.default_rng(42)
    X = np.vstack([
        rng.normal(loc=[-2.0, -2.0], scale=0.4, size=(20, 2)),
        rng.normal(loc=[2.0, 2.0], scale=0.4, size=(20, 2)),
    ])
    y = np.array([0] * 20 + [1] * 20, dtype=np.int64)
    cols = ["x0", "x1"]

    df_single = _mk_logreg_df(X, y, tmp_path, "single", batch_size=len(y))
    df_multi = _mk_logreg_df(X, y, tmp_path, "multi", batch_size=8)

    # 1. Standalone + JSON roundtrip + Pattern C predict_numpy
    step = LogisticRegressor(cols, "y", alpha=1.0, batch_size=8)
    assert step.state_bytes() == 0

    step.fit(df_multi)
    sb = step.state_bytes()
    assert sb > 0
    assert step.model_ is not None

    # Pattern C: predict_numpy == LogisticModel.predict(X)
    np_preds = step.predict_numpy(X)
    np.testing.assert_array_equal(np_preds, step.model_.predict(X))
    np.testing.assert_allclose(
        step.predict_proba_numpy(X), step.model_.predict_proba_numpy(X)
    )

    # 3. Multi-batch parity (batch_size=8 vs single batch)
    pred_multi = step.predict(df_multi)
    probs_multi = _col_to_numpy(pred_multi, "y_prob")
    preds_multi = _col_to_numpy(pred_multi, "y_pred")

    pred_single = (
        LogisticRegressor(cols, "y", alpha=1.0).fit(df_single).predict(df_single)
    )
    np.testing.assert_allclose(
        probs_multi, _col_to_numpy(pred_single, "y_prob"), rtol=1e-12, atol=1e-12
    )
    np.testing.assert_array_equal(preds_multi, np_preds)
    np.testing.assert_array_equal(preds_multi, y)
    assert step.state_bytes() == sb

    payload = json.loads(json.dumps(step.to_dict()))
    restored = LogisticRegressor.from_dict(payload)
    assert restored.state_bytes() == sb
    np.testing.assert_allclose(
        probs_multi, _col_to_numpy(restored.predict(df_multi), "y_prob")
    )

    # 2. Pipeline + JSON serialization (to_json / from_json)
    pipe = Pipeline()
    pipe.add_step("logreg", LogisticRegressor(cols, None, alpha=1.0))
    pipe.fit(df_multi, target="y")
    pipe_probs = _col_to_numpy(pipe.predict(df_multi), "y_prob")
    np.testing.assert_allclose(probs_multi, pipe_probs, rtol=1e-12, atol=1e-12)

    pipe_dir = tmp_path / "saved_logreg_pipe"
    pipe.to_json(pipe_dir)
    pipe_restored = Pipeline.from_json(pipe_dir)
    np.testing.assert_allclose(
        pipe_probs, _col_to_numpy(pipe_restored.predict(df_multi), "y_prob")
    )

    # 4. MemoryGuard enforcement on Step
    tight_mg = MemoryGuard(max_memory_mb=0.0001)
    with pytest.raises(MemoryLimitExceeded):
        LogisticRegressor(cols, "y", alpha=1.0).fit(df_multi, memory_guard=tight_mg)

    # 5. YAML card estimate_state_bytes
    schema = df_multi._dataset.schema
    assert schema is not None
    dc = DataChars(n_rows=len(y), row_size_bytes=24, schema=schema)
    est = step.estimate_state_bytes(dc)
    assert isinstance(est, int) and est >= 0
