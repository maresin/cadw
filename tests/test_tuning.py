"""Tests for OOC GridSearchCV, RandomizedSearchCV, TPESearchCV, and BOHBSearchCV."""
from __future__ import annotations

import numpy as np
import pyarrow as pa

from cadw import CadwDataFrame, Pipeline
from cadw.core.memory_guard import MemoryGuard
from cadw.cv import KFold
from cadw.ml.linear import LinearRegressor
from cadw.ml.tuning import (
    BOHBSearchCV,
    GridSearchCV,
    RandomizedSearchCV,
    TPESearchCV,
    log_uniform,
)

def _collect_table(df: CadwDataFrame) -> pa.Table:
    return pa.Table.from_batches(list(df._iter_filtered_batches()))

def test_grid_randomized_tpe_and_bohb_search():
    rng = np.random.default_rng(19)
    n = 120
    x0 = rng.normal(0.0, 1.0, n)
    x1 = rng.normal(0.0, 1.0, n)
    y = 3.0 * x0 - 2.0 * x1 + rng.normal(0.0, 0.25, n)
    df = CadwDataFrame.from_table(
        pa.table({"x0": pa.array(x0, type=pa.float64()), "x1": pa.array(x1, type=pa.float64()), "y": pa.array(y, type=pa.float64())}),
        memory_guard=MemoryGuard(max_memory_mb=64.0),
    )

    pipe = Pipeline(memory_guard=MemoryGuard(max_memory_mb=64.0))
    pipe.add_step("reg", LinearRegressor(["x0", "x1"], y_col="y"))
    cv = KFold(n_splits=3, shuffle=False)

    gs = GridSearchCV(pipe, {"reg__alpha": [0.001, 0.1, 10.0]}, cv=cv, y_col="y", scoring="rmse").fit(df, target="y")
    assert gs.best_params_["reg__alpha"] in (0.001, 0.1)
    assert np.isfinite(gs.best_score_)
    preds = _collect_table(gs.predict(df))
    assert "y_pred" in preds.column_names and preds.num_rows == n

    rs = RandomizedSearchCV(pipe, {"reg__alpha": log_uniform(1e-4, 1.0)}, n_iter=4, cv=cv, y_col="y", scoring="rmse", random_state=7).fit(df, target="y")
    assert 1e-4 <= rs.best_params_["reg__alpha"] <= 1.0

    tpe = TPESearchCV(pipe, {"reg__alpha": log_uniform(1e-4, 1.0)}, n_trials=6, n_startup_trials=3, cv=cv, y_col="y", scoring="rmse", random_state=11).fit(df, target="y")
    assert len(tpe.cv_results_) == 6 and np.isfinite(tpe.best_score_)

    bohb = BOHBSearchCV(pipe, {"reg__alpha": log_uniform(1e-4, 1.0)}, n_candidates=4, min_resource_frac=0.3, eta=2, cv=cv, y_col="y", scoring="rmse", random_state=13).fit(df, target="y")
    assert np.isfinite(bohb.best_score_)
    assert bohb.best_estimator_ is not None
