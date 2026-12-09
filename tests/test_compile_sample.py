"""method='sample': trial run + extrapolation, no mutation."""
import tempfile
import numpy as np
import pyarrow as pa
import pytest

from cadw.core.memory_guard import MemoryGuard
from cadw.dataset import Dataset
from cadw.dataframe import CadwDataFrame
from cadw.ml.linear import LinearRegressor
from cadw.prep.one_hot_encoder import OneHotEncoder
from cadw.pipeline import Pipeline
from cadw.prep.scalers import StandardScaler


def _cat_df(n=20):
    colors = ["red", "green", "blue"] * (n // 3 + 1)
    colors = colors[:n]
    xs = np.arange(n, dtype=np.float64)
    y = np.array([1.0 if c == "red" else 0.0 for c in colors])
    b = pa.RecordBatch.from_arrays(
        [pa.array(colors), pa.array(xs), pa.array(y)],
        names=["color", "x", "y"])
    def _it(): yield b
    ds = Dataset.from_batches(b.schema, _it(), tempfile.mkdtemp())
    return CadwDataFrame(ds,
        memory_guard=MemoryGuard(max_memory_mb=10, min_batch_rows=1))


def test_sample_method_does_not_mutate_pipeline():
    df = _cat_df(30)
    p = Pipeline(memory_guard=df._memory_guard)
    p.add_step("ohe", OneHotEncoder(["color"]))
    p.add_step("model", LinearRegressor(y_col="y"))

    c = p.compile(df, target="y", method="sample", sample_n=10)
    print(f"\n[sample] feasible={c.feasible} est_seconds={c.est_seconds}")
    print(f"  warnings={c.warnings}")

    # Original pipeline: unfitted, steps un-mutated
    assert not p._fitted
    ohe_step = p._steps[0]
    assert ohe_step._model is None
    # No pre_fit_categories stale state after compile? compile sets it
    # (cache) — that's OK; but _model must stay None.
    assert ohe_step._model is None


def test_sample_method_extrapolates_time():
    df = _cat_df(30)
    p = Pipeline(memory_guard=df._memory_guard)
    p.add_step("ohe", OneHotEncoder(["color"]))
    p.add_step("model", LinearRegressor(y_col="y"))

    c = p.compile(df, target="y", method="sample", sample_n=10)
    print(f"\n[sample-time] est_seconds={c.est_seconds}")
    assert c.est_seconds is not None
    assert c.est_seconds > 0
    # Should be ~ 3x the trial time (n_full/n_sample = 30/10)
    trial_warns = [w for w in c.warnings if "trial:" in w]
    assert trial_warns, f"no trial warning; got {c.warnings}"
    print(f"[trial warn] {trial_warns[0]}")


def test_sample_method_skips_if_sample_too_small():
    df = _cat_df(5)
    p = Pipeline(memory_guard=df._memory_guard)
    p.add_step("ohe", OneHotEncoder(["color"]))
    c = p.compile(df, method="sample", sample_n=10)
    print(f"\n[skip] warnings={c.warnings}")
    # n_sample=5 == n_full=5 -> skipped
    assert any("sample method skipped" in w for w in c.warnings)


def test_sample_method_trial_failure_keeps_schema_result():
    """Trial fit fails -> schema_only result preserved + warning.

    Use a model (Predictor) with a target column that exists in schema
    but is missing from the subsample (artificial failure via bad
    target name that passes compile but fails at trial fit).
    """
    df = _cat_df(30)
    p = Pipeline(memory_guard=df._memory_guard)
    p.add_step("ohe", OneHotEncoder(["color"]))
    p.add_step("model", LinearRegressor(y_col="y"))

    # Force trial failure: monkeypatch _clone_pipeline to return broken
    import cadw.pipeline as _pl
    orig = _pl._clone_pipeline
    def _broken_clone(pipe):
        q = orig(pipe)
        # Corrupt step so fit raises
        q._steps[0] = "not-a-step"
        return q
    _pl._clone_pipeline = _broken_clone
    try:
        c = p.compile(df, target="y", method="sample", sample_n=10)
    finally:
        _pl._clone_pipeline = orig

    print(f"\n[trial-fail] feasible={c.feasible} warnings={c.warnings}")
    assert any("trial fit failed" in w for w in c.warnings), c.warnings
    # schema_only path succeeded -> still feasible
    assert c.feasible


def test_sample_method_removes_stale_seconds_warning():
    """After successful trial, 'est_seconds unavailable' is gone."""
    df = _cat_df(30)
    p = Pipeline(memory_guard=df._memory_guard)
    p.add_step("ohe", OneHotEncoder(["color"]))
    c = p.compile(df, method="sample", sample_n=10)
    print(f"\n[stale-warn] warnings={c.warnings}")
    assert not any("est_seconds unavailable" in w for w in c.warnings)
    assert any("trial:" in w for w in c.warnings)


def test_sample_method_default_is_schema_only():
    """Default method='schema_only' — no trial executed."""
    df = _cat_df(30)
    p = Pipeline(memory_guard=df._memory_guard)
    p.add_step("ohe", OneHotEncoder(["color"]))
    c = p.compile(df)
    # No trial warning present
    assert not any("trial:" in w for w in c.warnings)
