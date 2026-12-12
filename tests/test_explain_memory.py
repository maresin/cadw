"""Tests for Pipeline.explain_memory(df) pre-flight RAM profiler."""
from __future__ import annotations

import numpy as np
import pyarrow as pa

from cadw import CadwDataFrame
from cadw.core.memory_guard import MemoryGuard
from cadw.ml.anomaly_ensemble import AnomalyEnsemble
from cadw.ml.linear import LinearRegressor
from cadw.pipeline import MemoryExplanation, Pipeline
from cadw.prep.scalers import StandardScaler

def _make_df(n: int = 200, budget_mb: float = 64.0) -> CadwDataFrame:
    rng = np.random.default_rng(42)
    tbl = pa.table({
        "x0": pa.array(rng.normal(0, 1, n), type=pa.float64()),
        "x1": pa.array(rng.normal(0, 1, n), type=pa.float64()),
        "y": pa.array(rng.normal(0, 1, n), type=pa.float64()),
    })
    return CadwDataFrame.from_table(tbl, memory_guard=MemoryGuard(max_memory_mb=budget_mb))

def test_explain_memory_fits_budget_and_yaml_enrichment():
    df = _make_df(n=200, budget_mb=64.0)
    pipe = Pipeline(memory_guard=MemoryGuard(max_memory_mb=64.0))
    pipe.add_step("scaler", StandardScaler(["x0", "x1"]))
    pipe.add_step("reg", LinearRegressor(["x0", "x1"], y_col="y"))

    rep = pipe.explain_memory(df)
    assert isinstance(rep, MemoryExplanation)
    assert rep.fits_budget is True
    assert rep.peak_bytes > 0
    assert rep.total_state_bytes > 0
    assert rep.bottleneck_step in ("scaler", "reg")
    assert len(rep.steps) == 2
    assert rep.steps[0]["ram_formula"] is not None
    assert "FITS BUDGET" in str(rep)
    assert "<table" in rep._repr_html_()

    as_dict = rep.to_dict()
    assert as_dict["fits_budget"] is True
    assert len(as_dict["steps"]) == 2

def test_explain_memory_non_raising_on_tight_budget():
    df = _make_df(n=200, budget_mb=0.001)
    pipe = Pipeline(memory_guard=MemoryGuard(max_memory_mb=0.001))
    pipe.add_step("ae", AnomalyEnsemble(["x0", "x1"], contamination=0.1))

    rep = pipe.explain_memory(df)
    assert rep.fits_budget is False
    assert rep.bottleneck_step == "ae"
    assert rep.steps[0]["status"] == "EXCEEDS_BUDGET"
    assert rep.min_recommended_mb > 0.001
    assert "EXCEEDS BUDGET" in str(rep)
