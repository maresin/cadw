"""Step contract and OOC tests for UpliftEnsemble (MetaLearner + DRLearner + UpliftForest)."""
from __future__ import annotations

import numpy as np
import pyarrow as pa
import pytest

from cadw import CadwDataFrame
from cadw.core.memory_guard import MemoryGuard, MemoryLimitExceeded
from cadw.ml.uplift_ensemble import UpliftEnsemble, fit_uplift_ensemble
from cadw.pipeline import Pipeline


def _collect_table(df: CadwDataFrame) -> pa.Table:
    return pa.Table.from_batches(list(df._iter_filtered_batches()))


def _make_uplift_df(n: int = 120, seed: int = 42, budget_mb: float = 100.0) -> CadwDataFrame:
    rng = np.random.default_rng(seed)
    x0 = rng.normal(0.0, 1.0, size=n)
    x1 = rng.normal(0.0, 1.0, size=n)
    t = (rng.uniform(0.0, 1.0, size=n) < 0.5).astype(np.int64)
    true_cate = np.where(x0 > 0.0, 0.5, -0.2)
    prob = np.clip(0.3 + 0.1 * x1 + t * true_cate, 0.05, 0.95)
    y = (rng.uniform(0.0, 1.0, size=n) < prob).astype(np.int64)
    tbl = pa.table({
        "x0": pa.array(x0, type=pa.float64()),
        "x1": pa.array(x1, type=pa.float64()),
        "treatment": pa.array(t, type=pa.int64()),
        "y": pa.array(y, type=pa.int64()),
    })
    return CadwDataFrame.from_table(tbl, memory_guard=MemoryGuard(max_memory_mb=budget_mb))


def test_uplift_ensemble_and_roundtrip(tmp_path):
    df = _make_uplift_df(n=120, seed=31)
    ens = fit_uplift_ensemble(df, ["x0", "x1"], treatment_col="treatment", y_col="y")
    assert len(ens.models_) == 3

    out = _collect_table(ens.predict(df))
    cate = out.column("cate_pred").to_numpy()
    x0 = out.column("x0").to_numpy()
    assert float(np.mean(cate[x0 > 0.3])) > float(np.mean(cate[x0 < -0.3]))

    restored = UpliftEnsemble.from_dict(ens.to_dict())
    c2 = _collect_table(restored.predict(df)).column("cate_pred").to_numpy()
    np.testing.assert_allclose(cate, c2, rtol=1e-6, atol=1e-6)

    pipe = Pipeline()
    pipe.add_step("up_ens", UpliftEnsemble(["x0", "x1"], treatment_col="treatment", y_col="y"))
    pipe.fit(df, target="y")
    pipe_dir = tmp_path / "saved_uplift_pipe"
    pipe.to_json(pipe_dir)
    pipe_restored = Pipeline.from_json(pipe_dir)
    p1 = _collect_table(pipe.predict(df)).column("cate_pred").to_numpy()
    p2 = _collect_table(pipe_restored.predict(df)).column("cate_pred").to_numpy()
    np.testing.assert_allclose(p1, p2, rtol=1e-6, atol=1e-6)


def test_uplift_ensemble_memory_guard():
    tiny_df = _make_uplift_df(n=60, budget_mb=0.001)
    with pytest.raises(MemoryLimitExceeded):
        UpliftEnsemble(["x0", "x1"], treatment_col="treatment", y_col="y").fit(tiny_df)
