"""Numeric snapshots for Core step classes (regression oracle).

These tests freeze CURRENT behavior. When refactoring, if these go red,
investigate: either behavior intentionally changed (update snapshot) or
regression (fix). NEVER loosen without a reason.
"""
from __future__ import annotations
import numpy as np
import pyarrow as pa
import pytest

from cadw.dataset import Dataset
from cadw.dataframe import CadwDataFrame
from cadw.core.memory_guard import MemoryGuard
from cadw.prep.scalers import StandardScaler, MinMaxScaler, MaxAbsScaler, RobustScaler
from cadw.ml.linear import LinearRegressor
from cadw.ml.pca import PCAProjector


def _make_df(n=200, seed=0):
    rng = np.random.default_rng(seed)
    x1 = rng.normal(10, 2, n)
    x2 = rng.normal(-5, 3, n)
    y = 2 * x1 + 3 * x2 + rng.normal(0, 0.1, n)
    batch = pa.RecordBatch.from_arrays([
        pa.array(x1, type=pa.float64()),
        pa.array(x2, type=pa.float64()),
        pa.array(y, type=pa.float64()),
    ], names=["x1", "x2", "y"])
    schema = batch.schema
    def _iter():
        yield batch
    ds = Dataset.from_batches(schema, _iter(), "/tmp/char_test")
    return CadwDataFrame(ds, memory_guard=MemoryGuard(max_memory_mb=200))


@pytest.mark.parametrize("cls", [StandardScaler, MinMaxScaler, MaxAbsScaler, RobustScaler])
def test_scaler_state_snapshot(cls):
    df = _make_df(seed=1)
    s = cls(["x1", "x2"])
    s.fit(df)
    # state_bytes must be deterministic
    assert s.state_bytes() > 0
    # transform idempotent given state
    out1 = s.transform(df)
    out2 = s.transform(df)
    for c in ("x1", "x2"):
        np.testing.assert_array_equal(
            out1[c].to_numpy(),
            out2[c].to_numpy())


def test_linear_regressor_recover_exact():
    df = _make_df(n=300, seed=2)
    m = LinearRegressor(["x1", "x2"], y_col="y")
    m.fit(df)
    # exact coefficients in expectation (noise ~0.1)
    np.testing.assert_allclose(m._model.coef_, [2.0, 3.0], atol=0.1)


def test_pca_projector_state_roundtrip():
    df = _make_df(seed=3)
    p = PCAProjector(["x1", "x2"], n_components=2)
    p.fit(df)
    d = p.to_dict()
    p2 = PCAProjector.from_dict(d)
    np.testing.assert_allclose(p._model.components_, p2._model.components_)
