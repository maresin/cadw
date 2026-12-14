"""Tests for TableOptimizer (LP / MILP / Knapsack) and BayesianOptimizer."""
from __future__ import annotations

import numpy as np
import pyarrow as pa
import pytest

from cadw import CadwDataFrame
from cadw.ml.optimization import MILPOptimizer
from cadw.ops.optim import BayesianOptimizer
from cadw.core.memory_guard import MemoryGuard, MemoryLimitExceeded

def _collect_table(df: CadwDataFrame) -> pa.Table:
    return pa.Table.from_batches(list(df._iter_filtered_batches()))

def test_table_optimizer_knapsack_and_group_quotas():
    tbl = pa.table({
        "id": pa.array([0, 1, 2, 3, 4], type=pa.int64()),
        "seg": pa.array(["A", "A", "B", "B", "B"]),
        "profit": pa.array([10.0, 9.0, 12.0, 8.0, 4.0], type=pa.float64()),
        "cost": pa.array([5.0, 4.0, 6.0, 4.0, 2.0], type=pa.float64()),
    })
    df = CadwDataFrame.from_table(tbl, memory_guard=MemoryGuard(max_memory_mb=64.0))

    opt = MILPOptimizer(
        objective_col="profit",
        sense="maximize",
        constraints=[("cost", "<=", 11.0)],
        group_col="seg",
        group_max={"A": 1, "B": 1},
        integrality="binary",
        output_col="selected",
    )
    res_df = opt.solve(df)
    out = _collect_table(res_df)
    sel = out.column("selected").to_numpy()
    costs = out.column("cost").to_numpy()
    profits = out.column("profit").to_numpy()

    # Best valid choice with <=1 per segment and total cost <= 11:
    # id=0 (seg A, profit=10, cost=5) + id=2 (seg B, profit=12, cost=6) -> profit=22, cost=11
    assert float(np.dot(costs, sel)) <= 11.0 + 1e-6
    np.testing.assert_allclose(float(np.dot(profits, sel)), 22.0, atol=1e-6)
    assert opt.result_["success"] is True

    tiny_df = CadwDataFrame.from_table(tbl, memory_guard=MemoryGuard(max_memory_mb=0.0001))
    with pytest.raises(MemoryLimitExceeded):
        opt.solve(tiny_df)

def test_bayesian_optimizer_finds_optimum():
    bo = BayesianOptimizer(
        {"x": (-2.0, 4.0), "y": (-3.0, 3.0)},
        n_initial=6,
        n_iter=14,
        maximize=True,
        random_state=17,
    )
    best = bo.optimize(lambda p: -((p["x"] - 1.5) ** 2 + (p["y"] + 0.5) ** 2))
    assert bo.best_score_ > -0.25
    assert abs(best["x"] - 1.5) < 0.6
    assert abs(best["y"] + 0.5) < 0.6
