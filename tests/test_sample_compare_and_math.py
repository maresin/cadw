"""Tests for OOC ab_test, compare_samples, log1p, sqrt, winsorize, and zscore."""
from __future__ import annotations

import numpy as np
import pyarrow as pa

from cadw import CadwDataFrame
from cadw.core.memory_guard import MemoryGuard

def _collect_table(df: CadwDataFrame) -> pa.Table:
    return pa.Table.from_batches(list(df._iter_filtered_batches()))

def test_ab_test_and_compare_samples_ooc():
    rng = np.random.default_rng(42)
    n = 200
    grp = np.array([0] * 100 + [1] * 100, dtype=np.int64)
    metric = np.concatenate([rng.normal(10.0, 1.0, 100), rng.normal(12.5, 1.0, 100)])
    cat = np.array(["A"] * 80 + ["B"] * 20 + ["A"] * 20 + ["B"] * 80)

    df = CadwDataFrame.from_table(
        pa.table({"group": grp, "rev": metric, "seg": cat}),
        memory_guard=MemoryGuard(max_memory_mb=64.0),
    )

    ab = df.ab_test("group", "rev", control=0, treatment=1, method="welch")
    assert ab["significant"] is True
    assert ab["lift_abs"] > 2.0
    assert ab["p_value"] < 1e-10

    ab_mw = df.ab_test("group", "rev", control=0, treatment=1, method="mannwhitney")
    assert ab_mw["significant"] is True

    df_ctrl = df[df["group"] == 0]
    df_trt = df[df["group"] == 1]
    cmp = df_ctrl.compare_samples(df_trt, columns=["rev", "seg"])
    assert cmp["rev"]["welch_p"] < 1e-10
    assert cmp["rev"]["ks_p"] < 1e-10
    assert cmp["seg"]["chi2_p"] < 1e-10

def test_math_and_robust_transforms_ooc():
    tbl = pa.table({
        "v": pa.array([0.0, 3.0, 8.0, 1000.0], type=pa.float64()),
        "s": pa.array([10.0, 20.0, 30.0, 40.0], type=pa.float64()),
    })
    df = CadwDataFrame.from_table(tbl, memory_guard=MemoryGuard(max_memory_mb=64.0))

    # log1p & sqrt
    t_log = _collect_table(df.log1p(["v"])).column("v").to_numpy()
    np.testing.assert_allclose(t_log, np.log1p([0.0, 3.0, 8.0, 1000.0]))

    t_sqrt = _collect_table(df.sqrt(["v"])).column("v").to_numpy()
    np.testing.assert_allclose(t_sqrt, np.sqrt([0.0, 3.0, 8.0, 1000.0]))

    # winsorize clips extreme outlier 1000.0
    t_win = _collect_table(df.winsorize(0.0, 0.75, columns=["v"])).column("v").to_numpy()
    assert float(np.max(t_win)) < 500.0

    # zscore (standard & robust)
    t_z = _collect_table(df.zscore(["s"])).column("s").to_numpy()
    np.testing.assert_allclose(np.mean(t_z), 0.0, atol=1e-12)
    np.testing.assert_allclose(np.std(t_z, ddof=1), 1.0, atol=1e-12)

    t_rz = _collect_table(df.zscore(["v"], robust=True)).column("v").to_numpy()
    assert abs(float(t_rz[1])) < 1.0
