import json
import numpy as np
import pyarrow as pa
import pytest

from cadw.core.memory_guard import MemoryGuard, MemoryLimitExceeded
from cadw.core.models import DataChars
from cadw.dataframe import CadwDataFrame
from cadw.dataset import Dataset
from cadw.ml.naive_bayes import (
    BernoulliNBClassifier,
    GaussianNBClassifier,
    MultinomialNBClassifier,
)
from cadw.pipeline import Pipeline


def _mk_nb_df(
    X: np.ndarray,
    y: np.ndarray,
    tmp_path,
    name: str = "ds",
    batch_size: int = 8,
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


@pytest.mark.parametrize("variant", ["gaussian", "multinomial", "bernoulli"])
def test_naive_bayes_steps_full_contract(tmp_path, variant: str):
    if variant == "gaussian":
        X = np.vstack([
            np.tile([-2.0, -2.0], (16, 1)),
            np.tile([2.0, 2.0], (16, 1)),
        ])
    elif variant == "multinomial":
        X = np.vstack([
            np.tile([5.0, 0.0], (16, 1)),
            np.tile([0.0, 5.0], (16, 1)),
        ])
    else:
        X = np.vstack([
            np.tile([1.0, 0.0], (16, 1)),
            np.tile([0.0, 1.0], (16, 1)),
        ])
    y = np.array([0.0] * 16 + [1.0] * 16, dtype=np.float64)
    cols = ["x0", "x1"]

    df_single = _mk_nb_df(X, y, tmp_path, f"single_{variant}", batch_size=len(y))
    df_multi = _mk_nb_df(X, y, tmp_path, f"multi_{variant}", batch_size=8)

    if variant == "gaussian":
        step = GaussianNBClassifier(cols, "y", batch_size=8)
        single_step = GaussianNBClassifier(cols, "y")
    elif variant == "multinomial":
        step = MultinomialNBClassifier(cols, "y", alpha=1.0, batch_size=8)
        single_step = MultinomialNBClassifier(cols, "y", alpha=1.0)
    else:
        step = BernoulliNBClassifier(cols, "y", alpha=1.0, batch_size=8)
        single_step = BernoulliNBClassifier(cols, "y", alpha=1.0)

    # 1. Standalone + JSON roundtrip + Pattern C predict_numpy
    assert step.state_bytes() == 0
    step.fit(df_multi)
    sb = step.state_bytes()
    assert sb > 0
    assert step.model_ is not None

    np_preds = step.predict_numpy(X)
    np.testing.assert_array_equal(np_preds, step.model_.predict(X))
    np.testing.assert_allclose(
        step.predict_proba_numpy(X), step.model_.predict_proba(X)
    )

    # 3. Multi-batch parity (batch_size=8 vs single batch)
    preds_multi = _col_to_numpy(step.predict(df_multi), "y_pred")
    single_step.fit(df_single)
    preds_single = _col_to_numpy(single_step.predict(df_single), "y_pred")
    np.testing.assert_array_equal(preds_multi, preds_single)
    np.testing.assert_array_equal(preds_multi, y)
    assert step.state_bytes() == sb

    payload = json.loads(json.dumps(step.to_dict()))
    restored = type(step).from_dict(payload)
    assert restored.state_bytes() == sb
    np.testing.assert_array_equal(
        preds_multi, _col_to_numpy(restored.predict(df_multi), "y_pred")
    )

    # 2. Pipeline + JSON serialization (to_json / from_json)
    pipe = Pipeline()
    if variant == "gaussian":
        pipe.add_step("nb", GaussianNBClassifier(cols, None))
    elif variant == "multinomial":
        pipe.add_step("nb", MultinomialNBClassifier(cols, None, alpha=1.0))
    else:
        pipe.add_step("nb", BernoulliNBClassifier(cols, None, alpha=1.0))
    pipe.fit(df_multi, target="y")
    pipe_preds = _col_to_numpy(pipe.predict(df_multi), "y_pred")
    np.testing.assert_array_equal(preds_multi, pipe_preds)

    pipe_dir = tmp_path / f"saved_nb_{variant}_pipe"
    pipe.to_json(pipe_dir)
    pipe_restored = Pipeline.from_json(pipe_dir)
    np.testing.assert_array_equal(
        pipe_preds, _col_to_numpy(pipe_restored.predict(df_multi), "y_pred")
    )

    # 4. MemoryGuard enforcement on Step
    tight_mg = MemoryGuard(max_memory_mb=0.0001)
    with pytest.raises(MemoryLimitExceeded):
        type(step)(cols, "y").fit(df_multi, memory_guard=tight_mg)

    # 5. YAML card estimate_state_bytes
    schema = df_multi._dataset.schema
    assert schema is not None
    dc = DataChars(n_rows=len(y), row_size_bytes=24, schema=schema)
    est = step.estimate_state_bytes(dc)
    assert isinstance(est, int) and est >= 0