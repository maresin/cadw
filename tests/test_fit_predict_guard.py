"""Fit/transform/predict guards: fit required, structure intact, schema match."""
import tempfile
import numpy as np
import pyarrow as pa
import pytest

from cadw.core.memory_guard import MemoryGuard
from cadw.dataset import Dataset
from cadw.dataframe import CadwDataFrame
from cadw.ml.linear import LinearRegressor
from cadw.pipeline import Pipeline
from cadw.prep.scalers import StandardScaler


def _df(n=20, extra_cols=()):
    rng = np.random.default_rng(0)
    x1 = np.linspace(1, n, n)
    x2 = rng.normal(5, 1, n)
    y = 2 * x1 + 3 * x2 + 1
    arrays = [pa.array(x1), pa.array(x2), pa.array(y)]
    names = ["x1", "x2", "y"]
    for c in extra_cols:
        arrays.append(pa.array(np.zeros(n)))
        names.append(c)
    b = pa.RecordBatch.from_arrays(arrays, names=names)
    def _it(): yield b
    ds = Dataset.from_batches(b.schema, _it(), tempfile.mkdtemp())
    return CadwDataFrame(ds, memory_guard=MemoryGuard(max_memory_mb=10))


def _pipe(df):
    p = Pipeline(memory_guard=df._memory_guard)
    p.add_step("scale", StandardScaler(["x1", "x2"]))
    p.add_step("model", LinearRegressor(y_col="y"))
    return p


def test_predict_before_fit_raises():
    df = _df()
    p = _pipe(df)
    with pytest.raises(RuntimeError, match="not fitted"):
        p.predict(df)


def test_transform_before_fit_raises():
    df = _df()
    p = _pipe(df)
    with pytest.raises(RuntimeError, match="not fitted"):
        p.transform(df)


def test_predict_after_fit_ok():
    df = _df()
    p = _pipe(df)
    p.fit(df, target="y")
    pred = p.predict(df)
    assert pred.count() == 20


def test_predict_structure_change_raises():
    """add_step after fit -> predict refuses."""
    df = _df()
    p = _pipe(df)
    p.fit(df, target="y")
    from cadw.prep.scalers import StandardScaler as _SS
    p._steps.insert(0, _SS(["x1"]))
    p._step_names.insert(0, "extra")
    p._step_inputs.insert(0, [])
    with pytest.raises(RuntimeError, match="structure changed"):
        p.predict(df)


def test_transform_structure_change_raises():
    df = _df()
    p = _pipe(df)
    p.fit(df, target="y")
    from cadw.prep.scalers import StandardScaler as _SS
    p._steps.insert(0, _SS(["x1"]))
    p._step_names.insert(0, "extra")
    p._step_inputs.insert(0, [])
    with pytest.raises(RuntimeError, match="structure changed"):
        p.transform(df)


def test_predict_missing_input_columns_raises():
    """Trained on x1,x2 -> predict on df missing x2 -> error."""
    df = _df()
    p = _pipe(df)
    p.fit(df, target="y")
    # Same row count, missing x2
    df_missing = df[["x1", "y"]]
    with pytest.raises(RuntimeError, match="missing columns.*x2"):
        p.predict(df_missing)


def test_predict_extra_columns_ok():
    """Extra columns in predict df are allowed (model ignores them)."""
    df = _df()
    p = _pipe(df)
    p.fit(df, target="y")
    df_extra = _df(extra_cols=("z",))   # extra z
    pred = p.predict(df_extra)
    assert pred.count() == 20


def test_refit_after_change_allowed():
    """After add_step, explicit fit() re-establishes _fit_signature."""
    df = _df()
    p = _pipe(df)
    p.fit(df, target="y")
    from cadw.prep.scalers import StandardScaler as _SS
    p._steps.insert(0, _SS(["x1"]))
    p._step_names.insert(0, "extra")
    p._step_inputs.insert(0, [])
    # Refit works
    p.fit(df, target="y")
    # Predict now succeeds
    pred = p.predict(df)
    assert pred.count() == 20
