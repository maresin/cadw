"""Tests for OOC Offline RL (FQI, CQL, QEnsemble, OPE) and SplitConformal."""
from __future__ import annotations

import numpy as np
import pyarrow as pa

from cadw import CadwDataFrame, Pipeline
from cadw.ml.conformal import SplitConformal
from cadw.ml.offline_rl import FittedQIteration, OffPolicyEvaluator, QEnsemblePolicy
from cadw.core.memory_guard import MemoryGuard
from cadw.ml.linear import LinearRegressor

def _collect_table(df: CadwDataFrame) -> pa.Table:
    return pa.Table.from_batches(list(df._iter_filtered_batches()))

def test_fitted_q_iteration_cql_ensemble_and_ope():
    rng = np.random.default_rng(11)
    n = 160
    s = rng.normal(0.0, 1.0, n)
    a = (rng.uniform(0.0, 1.0, n) < 0.5).astype(np.int64)
    optimal = (s > 0.0).astype(np.int64)
    r = np.where(a == optimal, 2.0, -1.0) + rng.normal(0.0, 0.1, n)
    s_next = 0.5 * s + rng.normal(0.0, 0.2, n)
    done = np.zeros(n, dtype=np.int64)

    tbl = pa.table({
        "s": pa.array(s, type=pa.float64()),
        "action": pa.array(a, type=pa.int64()),
        "reward": pa.array(r, type=pa.float64()),
        "s_next": pa.array(s_next, type=pa.float64()),
        "done": pa.array(done, type=pa.int64()),
        "propensity": pa.array(np.full(n, 0.5), type=pa.float64()),
    })
    df = CadwDataFrame.from_table(tbl, memory_guard=MemoryGuard(max_memory_mb=64.0))

    fqi = FittedQIteration(["s"], n_actions=2, gamma=0.9, n_iter=4)
    fqi.fit(df)
    pred_df = fqi.predict(df)
    acts = _collect_table(pred_df).column("best_action").to_numpy()
    assert float(np.mean(acts == optimal)) > 0.90

    restored = FittedQIteration.from_dict(fqi.to_dict())
    np.testing.assert_array_equal(acts, _collect_table(restored.predict(df)).column("best_action").to_numpy())

    ens = QEnsemblePolicy(["s"], n_actions=2, gamma=0.9, n_iter=3)
    ens.fit(df)
    ens_df = ens.predict(df)
    ens_acts = _collect_table(ens_df).column("best_action").to_numpy()
    assert float(np.mean(ens_acts == optimal)) > 0.88

    ope = OffPolicyEvaluator(clip_weight=10.0).evaluate(
        ens_df,
        logged_action_col="action",
        target_action_col="best_action",
        reward_col="reward",
        propensity_col="propensity",
    )
    assert ope["snips_value"] > ope["behavior_value"]

def test_split_conformal_coverage_and_pipeline(tmp_path):
    rng = np.random.default_rng(19)
    n = 200
    x = rng.normal(0.0, 2.0, n)
    y = 3.0 * x - 1.0 + rng.normal(0.0, 0.5, n)
    df = CadwDataFrame.from_table(
        pa.table({"x": pa.array(x, type=pa.float64()), "y": pa.array(y, type=pa.float64())}),
        memory_guard=MemoryGuard(max_memory_mb=64.0),
    )

    pipe = Pipeline(memory_guard=MemoryGuard(max_memory_mb=64.0))
    pipe.add_step("conf_reg", SplitConformal(LinearRegressor(["x"], y_col="y"), y_col="y", alpha=0.1))
    pipe.fit(df, target="y")

    pdir = tmp_path / "saved_conf"
    pipe.to_json(pdir)
    restored = Pipeline.from_json(pdir)
    out = _collect_table(restored.predict(df))

    lo = out.column("y_lower").to_numpy()
    hi = out.column("y_upper").to_numpy()
    yt = out.column("y").to_numpy()
    coverage = float(np.mean((yt >= lo) & (yt <= hi)))
    assert coverage >= 0.82
