"""Standalone guard: predict/transform before fit -> RuntimeError;
input schema mismatch -> RuntimeError."""
import tempfile
import numpy as np
import pyarrow as pa
import pytest

from cadw.core.memory_guard import MemoryGuard
from cadw.dataset import Dataset
from cadw.dataframe import CadwDataFrame
from cadw.ml.linear import LinearRegressor
from cadw.prep.one_hot_encoder import OneHotEncoder
from cadw.ml.pca import PCAProjector
from cadw.prep.scalers import (StandardScaler, MinMaxScaler,
                          MaxAbsScaler, RobustScaler)
from cadw.steps.feature_select import FeatureSelect


def _df(n=10):
    rng = np.random.default_rng(0)
    b = pa.RecordBatch.from_arrays(
        [pa.array(np.arange(n, dtype=np.float64)),
         pa.array(rng.normal(5, 1, n)),
         pa.array(np.arange(n, dtype=np.float64) * 2)],
        names=["x1", "x2", "y"])
    def _it(): yield b
    ds = Dataset.from_batches(b.schema, _it(), tempfile.mkdtemp())
    return CadwDataFrame(ds, memory_guard=MemoryGuard(max_memory_mb=10))


# (instance, operation_name)
_NOT_FITTED_CASES = [
    ("StandardScaler", lambda: StandardScaler(["x1", "x2"]), "transform"),
    ("MinMaxScaler", lambda: MinMaxScaler(["x1", "x2"]), "transform"),
    ("MaxAbsScaler", lambda: MaxAbsScaler(["x1", "x2"]), "transform"),
    ("RobustScaler", lambda: RobustScaler(["x1", "x2"]), "transform"),
    ("LinearRegressor", lambda: LinearRegressor(y_col="y"), "predict"),
    ("PCAProjector", lambda: PCAProjector(["x1", "x2"], n_components=2), "transform"),
    ("OneHotEncoder", lambda: OneHotEncoder(["x1"]), "transform"),
    ("FeatureSelect", lambda: FeatureSelect(["x1"]), "transform"),
]


@pytest.mark.parametrize("name,maker,op", _NOT_FITTED_CASES,
                         ids=[c[0] for c in _NOT_FITTED_CASES])
def test_predict_transform_before_fit_raises(name, maker, op):
    df = _df()
    obj = maker()
    with pytest.raises(RuntimeError, match="not fitted.*fit\\(\\) first"):
        getattr(obj, op)(df)


@pytest.mark.parametrize("name,maker,op,fitted_maker", [
    ("LinearRegressor",
     lambda: LinearRegressor(y_col="y"),
     "predict",
     lambda df: (lambda m: (m.fit(df, target="y"), m)[1])(
         LinearRegressor(y_col="y"))),
    ("PCAProjector",
     lambda: PCAProjector(["x1", "x2"], n_components=2),
     "transform",
     lambda df: (lambda m: (m.fit(df), m)[1])(
         PCAProjector(["x1", "x2"], n_components=2))),
], ids=["LinearRegressor", "PCAProjector"])
def test_predict_transform_after_fit_ok(name, maker, op, fitted_maker):
    df = _df()
    fitted = fitted_maker(df)
    out = getattr(fitted, op)(df)
    assert out is not None


def test_input_schema_missing_columns_raises():
    """After fit, predict on df missing trained columns -> RuntimeError."""
    df = _df()
    m = LinearRegressor(["x1", "x2"], y_col="y")
    m.fit(df, target="y")
    df_missing = df[["x1", "y"]]
    with pytest.raises(RuntimeError, match="missing input columns.*x2"):
        m.predict(df_missing)


def test_scaler_input_schema_missing_columns_raises():
    df = _df()
    s = StandardScaler(["x1", "x2"])
    s.fit(df)
    df_missing = df[["x1", "y"]]
    with pytest.raises(RuntimeError, match="missing input columns.*x2"):
        s.transform(df_missing)


def test_from_dict_sets_fitted():
    """Roundtrip: from_dict state -> _fitted_=True, predict works."""
    df = _df()
    m = LinearRegressor(y_col="y")
    m.fit(df, target="y")
    m2 = LinearRegressor.from_dict(m.to_dict())
    assert m2._fitted_ is True
    pred = m2.predict(df)
    assert pred.count() == 10
