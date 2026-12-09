"""Compilation guard + row/time estimation."""
import tempfile
import numpy as np
import pyarrow as pa
import pytest

from cadw.core.memory_guard import MemoryGuard
from cadw.dataset import Dataset
from cadw.dataframe import CadwDataFrame
from cadw.ml.linear import LinearRegressor
from cadw.ml.pca import PCAProjector
from cadw.pipeline import Pipeline
from cadw.prep.scalers import StandardScaler


def _num_df(n=20, seed=0):
    rng = np.random.default_rng(seed)
    x1 = np.linspace(1, 20, n)
    x2 = rng.normal(5, 1, n)
    y = 2 * x1 + 3 * x2 + 1
    b = pa.RecordBatch.from_arrays(
        [pa.array(x1), pa.array(x2), pa.array(y)],
        names=["x1", "x2", "y"])
    def _it(): yield b
    ds = Dataset.from_batches(b.schema, _it(), tempfile.mkdtemp())
    return CadwDataFrame(ds, memory_guard=MemoryGuard(max_memory_mb=10))


def test_auto_compile_on_fit():
    """Default: fit() auto-compiles if not compiled."""
    df = _num_df()
    p = Pipeline(memory_guard=df._memory_guard)
    p.add_step("scale", StandardScaler(["x1", "x2"]))
    p.add_step("model", LinearRegressor(y_col="y"))
    p.fit(df, target="y")  # no explicit compile
    assert p._fitted
    assert getattr(p, "_compile_result", None) is not None
    assert p._compile_result.feasible


def test_strict_compile_requires_explicit():
    df = _num_df()
    p = Pipeline(memory_guard=df._memory_guard)
    p.add_step("scale", StandardScaler(["x1", "x2"]))
    p.add_step("model", LinearRegressor(y_col="y"))
    p.set_strict_compile(True)
    with pytest.raises(RuntimeError, match="compile\\(\\) not called"):
        p.fit(df, target="y")


def test_strict_compile_ok_after_explicit():
    df = _num_df()
    p = Pipeline(memory_guard=df._memory_guard)
    p.add_step("scale", StandardScaler(["x1", "x2"]))
    p.add_step("model", LinearRegressor(y_col="y"))
    p.set_strict_compile(True)
    p.compile(df, target="y")
    p.fit(df, target="y")
    assert p._fitted


def test_strict_compile_stale_on_new_step():
    df = _num_df()
    p = Pipeline(memory_guard=df._memory_guard)
    p.add_step("scale", StandardScaler(["x1", "x2"]))
    p.set_strict_compile(True)
    p.compile(df)
    # Add step after compile -> stale
    p.add_step("model", LinearRegressor(y_col="y"))
    with pytest.raises(RuntimeError, match="stale"):
        p.fit(df, target="y")


def test_compile_infeasible_raises_in_fit():
    df = _num_df()
    p = Pipeline(memory_guard=df._memory_guard)
    p.add_step("pca", PCAProjector(["x1", "x2"], n_components=2))
    p.add_step("model", LinearRegressor(["pc0", "pc1", "pc2"], y_col="y"))
    with pytest.raises(RuntimeError, match="infeasible"):
        p.fit(df, target="y")


def test_compile_est_rows():
    df = _num_df(n=20)
    p = Pipeline(memory_guard=df._memory_guard)
    p.add_step("scale", StandardScaler(["x1", "x2"]))
    p.add_step("pca", PCAProjector(["x1", "x2"], n_components=2))
    c = p.compile(df)
    # pass-through: 20 for every step
    assert c.est_final_rows == 20
    for cs in c.steps:
        assert cs.est_output_rows == 20


def test_compile_est_seconds_unavailable_warns():
    df = _num_df()
    p = Pipeline(memory_guard=df._memory_guard)
    p.add_step("scale", StandardScaler(["x1", "x2"]))
    c = p.compile(df)
    # default estimate_seconds_per_row = None -> warning + est_seconds=None
    assert c.est_seconds is None
    assert any("est_seconds unavailable" in w for w in c.warnings)
    for cs in c.steps:
        assert cs.est_seconds is None


def test_compile_est_seconds_sum():
    """If steps provide per_row, total = sum(n_rows * per_row)."""
    df = _num_df(n=100)
    p = Pipeline(memory_guard=df._memory_guard)
    # Monkeypatch estimate_seconds_per_row for the pipeline's steps
    from cadw.prep.scalers import StandardScaler as SS

    class FastScaler(SS):
        def estimate_seconds_per_row(self):
            return 1e-7

    p.add_step("scale", FastScaler(["x1", "x2"]))
    c = p.compile(df)
    # 100 rows * 1e-7 = 1e-5
    assert c.est_seconds is not None
    assert abs(c.est_seconds - 1e-5) < 1e-9
