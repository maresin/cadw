"""Step contract and OOC tests for SurvivalEnsemble (CoxPH + WeibullAFT)."""
from __future__ import annotations

import numpy as np
import pyarrow as pa
import pytest

from cadw import CadwDataFrame
from cadw.core.memory_guard import MemoryGuard, MemoryLimitExceeded
from cadw.ml.survival_ensemble import SurvivalEnsemble, fit_survival_ensemble
from cadw.pipeline import Pipeline


def _collect_table(df: CadwDataFrame) -> pa.Table:
    return pa.Table.from_batches(list(df._iter_filtered_batches()))


def _make_survival_df(n: int = 80, seed: int = 42, budget_mb: float = 100.0) -> CadwDataFrame:
    rng = np.random.default_rng(seed)
    x0 = rng.normal(0.0, 1.0, size=n)
    x1 = rng.normal(0.0, 1.0, size=n)
    hazard = np.exp(1.2 * x0 - 0.8 * x1)
    t = rng.exponential(1.0 / hazard) + 0.05
    event = (rng.uniform(0.0, 1.0, size=n) < 0.8).astype(np.int64)
    tbl = pa.table({
        "x0": pa.array(x0, type=pa.float64()),
        "x1": pa.array(x1, type=pa.float64()),
        "time": pa.array(t, type=pa.float64()),
        "event": pa.array(event, type=pa.int64()),
    })
    return CadwDataFrame.from_table(tbl, memory_guard=MemoryGuard(max_memory_mb=budget_mb))


def test_survival_ensemble_and_roundtrip(tmp_path):
    df = _make_survival_df(n=80, seed=23)
    ens = fit_survival_ensemble(df, ["x0", "x1"], time_col="time", event_col="event")
    assert len(ens.models_) == 2

    out = _collect_table(ens.predict(df))
    risks = out.column("risk_pred").to_numpy()
    x0 = out.column("x0").to_numpy()
    assert float(np.mean(risks[x0 > 0.5])) > float(np.mean(risks[x0 < -0.5]))

    restored = SurvivalEnsemble.from_dict(ens.to_dict())
    r2 = _collect_table(restored.predict(df)).column("risk_pred").to_numpy()
    np.testing.assert_allclose(risks, r2, rtol=1e-6, atol=1e-6)

    pipe = Pipeline()
    pipe.add_step("surv_ens", SurvivalEnsemble(["x0", "x1"], time_col="time", event_col="event"))
    pipe.fit(df, target="time")
    pipe_dir = tmp_path / "saved_surv_pipe"
    pipe.to_json(pipe_dir)
    pipe_restored = Pipeline.from_json(pipe_dir)
    p1 = _collect_table(pipe.predict(df)).column("risk_pred").to_numpy()
    p2 = _collect_table(pipe_restored.predict(df)).column("risk_pred").to_numpy()
    np.testing.assert_allclose(p1, p2, rtol=1e-6, atol=1e-6)


def test_survival_ensemble_memory_guard():
    tiny_df = _make_survival_df(n=40, budget_mb=0.001)
    with pytest.raises(MemoryLimitExceeded):
        SurvivalEnsemble(["x0", "x1"], time_col="time", event_col="event").fit(tiny_df)
