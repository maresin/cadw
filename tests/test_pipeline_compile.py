"""Pipeline.compile: schema chain + cardinality + feasibility."""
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


def _cat_df():
    colors = ["red", "green", "blue"] * 6 + ["red", "green"]
    xs = np.arange(20, dtype=np.float64)
    y = np.where([c == "red" for c in colors], 1.0, 0.0)
    b = pa.RecordBatch.from_arrays(
        [pa.array(colors), pa.array(xs), pa.array(y)],
        names=["color", "x", "y"])
    def _it(): yield b
    ds = Dataset.from_batches(b.schema, _it(), tempfile.mkdtemp())
    return CadwDataFrame(ds,
        memory_guard=MemoryGuard(max_memory_mb=10, min_batch_rows=1))


def test_compile_schema_chain_numeric():
    df = _num_df()
    p = Pipeline(memory_guard=df._memory_guard)
    p.add_step("scale", StandardScaler(["x1", "x2"]))
    p.add_step("pca", PCAProjector(["x1", "x2"], n_components=2))
    p.add_step("model", LinearRegressor(y_col="y"))

    c = p.compile(df, target="y")
    print(f"\n[compile] feasible={c.feasible} state={c.est_total_state}")
    for cs in c.steps:
        sn = list(cs.schema_out.names) if cs.schema_out is not None else None
        print(f"  {cs.name} ({cs.step_type}): in={list(cs.schema_in.names)} out={sn}")

    assert c.feasible
    assert len(c.steps) == 3
    assert "pc0" in c.steps[1].schema_out.names
    assert "pc1" in c.steps[1].schema_out.names
    assert c.steps[2].is_predictor


def test_compile_unsatisfiable_features():
    df = _num_df()
    p = Pipeline(memory_guard=df._memory_guard)
    p.add_step("pca", PCAProjector(["x1", "x2"], n_components=2))
    p.add_step("model", LinearRegressor(["pc0", "pc1", "pc2"], y_col="y"))

    c = p.compile(df, target="y")
    print(f"\n[unsat] feasible={c.feasible} errors={c.errors}")
    assert not c.feasible
    assert any("pc2" in e for e in c.errors)


def test_compile_ohe_cardinality():
    df = _cat_df()  # color: red/green/blue (3 categories)
    p = Pipeline(memory_guard=df._memory_guard)
    p.add_step("ohe", OneHotEncoder(["color"]))

    c = p.compile(df)
    print(f"\n[ohe-compile] feasible={c.feasible} state={c.est_total_state}")
    s0 = c.steps[0]
    print(f"  cardinality_samples={s0.cardinality_samples}")
    print(f"  schema_out={list(s0.schema_out.names) if s0.schema_out else None}")

    assert c.feasible
    assert s0.cardinality_samples == {"color": 3}
    assert s0.est_state_bytes > 0
    assert s0.schema_out is not None
    names = list(s0.schema_out.names)
    assert "color_red" in names
    assert "color_green" in names
    assert "color_blue" in names
    assert "color__unknown" in names
    assert "color" not in names  # dropped
    assert "x" in names and "y" in names  # passthrough


def test_compile_infeasible_budget():
    df = _num_df()
    # Very tight budget: state will exceed
    tiny = MemoryGuard(max_memory_mb=1e-6, min_batch_rows=1)
    df2 = CadwDataFrame(df._dataset, memory_guard=tiny)
    p = Pipeline(memory_guard=tiny)
    p.add_step("scale", StandardScaler(["x1", "x2"]))
    p.add_step("pca", PCAProjector(["x1", "x2"], n_components=2))

    c = p.compile(df2)
    print(f"\n[tight] feasible={c.feasible} warnings={c.warnings}")
    # State from PCA might exceed state_limit
    assert c.est_total_state > 0


def test_compile_does_not_mutate_pipeline():
    df = _num_df()
    p = Pipeline(memory_guard=df._memory_guard)
    p.add_step("scale", StandardScaler(["x1", "x2"]))
    steps_before = list(p._steps)  # _steps is list
    n_before = len(steps_before)
    c = p.compile(df)
    steps_after = list(p._steps)
    assert len(steps_after) == n_before
    assert steps_before == steps_after
    assert not p._fitted  # compile doesn't fit
