"""Tests for OOC GroupImputer, IterativeImputer (MICE), and TimeSeriesImputer."""
from __future__ import annotations

import numpy as np
import pyarrow as pa

from cadw import CadwDataFrame, Pipeline
from cadw.core.memory_guard import MemoryGuard
from cadw.prep import GroupImputer, IterativeImputer, TimeSeriesImputer

def _collect_table(df: CadwDataFrame) -> pa.Table:
    return pa.Table.from_batches(list(df._iter_filtered_batches()))

def test_group_imputer_median_mode_and_pipeline_roundtrip(tmp_path):
    train_tbl = pa.table({
        "city": pa.array(["NN", "NN", "NN", "MSK", "MSK", "MSK"]),
        "income": pa.array([100.0, 200.0, None, 500.0, 700.0, None], type=pa.float64()),
        "plan": pa.array(["basic", "basic", None, "pro", "pro", None]),
    })
    test_tbl = pa.table({
        "city": pa.array(["NN", "MSK", "SPB"]),  # SPB unseen -> global fallback
        "income": pa.array([None, None, None], type=pa.float64()),
        "plan": pa.array([None, None, None]),
    })
    mg = MemoryGuard(max_memory_mb=64.0)
    tr_df = CadwDataFrame.from_table(train_tbl, memory_guard=mg)
    te_df = CadwDataFrame.from_table(test_tbl, memory_guard=mg)

    pipe = Pipeline(memory_guard=mg)
    pipe.add_step("g_num", GroupImputer(["income"], group_cols="city", strategy="median"))
    pipe.add_step("g_cat", GroupImputer(["plan"], group_cols="city", strategy="most_frequent"))
    pipe.fit(tr_df)

    pdir = tmp_path / "g_imp_pipe"
    pipe.to_json(pdir)
    restored = Pipeline.from_json(pdir)
    out = _collect_table(restored.transform(te_df))

    # NN median = 150.0, MSK median = 600.0, SPB global median = 350.0
    np.testing.assert_allclose(out.column("income").to_numpy(), [150.0, 600.0, 350.0])
    assert out.column("plan").to_pylist()[:2] == ["basic", "pro"]

def test_iterative_imputer_mice_recovers_linear_relation():
    rng = np.random.default_rng(23)
    n = 120
    x0 = rng.normal(5.0, 2.0, n)
    x1 = 2.0 * x0 + 3.0 + rng.normal(0.0, 0.05, n)
    x1_obs = x1.copy()
    x1_obs[::5] = np.nan

    df = CadwDataFrame.from_table(
        pa.table({"x0": pa.array(x0, type=pa.float64()), "x1": pa.array(x1_obs, type=pa.float64())}),
        memory_guard=MemoryGuard(max_memory_mb=64.0),
    )
    mice = IterativeImputer(["x0", "x1"], estimator="linear", max_iter=3, add_indicator=True)
    mice.fit(df)
    out = _collect_table(mice.transform(df))
    imputed = out.column("x1").to_numpy()
    np.testing.assert_allclose(imputed[::5], x1[::5], rtol=0.05, atol=0.3)
    assert int(np.sum(out.column("x1_isna").to_numpy())) == 24

def test_timeseries_imputer_panel_with_limit():
    tbl = pa.table({
        "sid": pa.array(["s1", "s1", "s1", "s1", "s2", "s2", "s2", "s2"]),
        "t": pa.array([1, 2, 3, 4, 1, 2, 3, 4], type=pa.int64()),
        "v": pa.array([10.0, np.nan, 30.0, 40.0, 100.0, np.nan, np.nan, 400.0], type=pa.float64()),
    })
    df = CadwDataFrame.from_table(tbl, memory_guard=MemoryGuard(max_memory_mb=64.0))
    ts_imp = TimeSeriesImputer(["v"], time_col="t", group_col="sid", method="linear", limit=1, fallback_fill=True)
    ts_imp.fit(df)
    out = _collect_table(ts_imp.transform(df))
    vals = out.column("v").to_numpy()
    # s1 gap length=1 -> interpolated to 20.0; s2 gap length=2 > limit=1 -> falls back to median (35.0)
    np.testing.assert_allclose(vals[:4], [10.0, 20.0, 30.0, 40.0])
    assert vals[5] == vals[6]

def test_advanced_interpolation_methods_and_df_interpolate():
    # 1. Irregular timestamps: time_aware vs index-based linear
    # t =, y = [0, nan, 100] -> at t=1 exact time_aware value is 10.0 (whereas index-based gives 50.0)
    tbl = pa.table({
        "t": pa.array([0.0, 1.0, 10.0], type=pa.float64()),
        "y": pa.array([0.0, np.nan, 100.0], type=pa.float64()),
    })
    df = CadwDataFrame.from_table(tbl, memory_guard=MemoryGuard(max_memory_mb=64.0))
    out_ta = _collect_table(df.interpolate(method="time_aware", time_col="t", columns=["y"]))
    np.testing.assert_allclose(out_ta.column("y").to_numpy(), [0.0, 10.0, 100.0])

    # 2. Monotone PCHIP spline (no overshoot on step-like monotone curve)
    tbl_p = pa.table({
        "t": pa.array([0.0, 1.0, 2.0, 3.0, 4.0], type=pa.float64()),
        "y": pa.array([0.0, 0.0, np.nan, 10.0, 10.0], type=pa.float64()),
    })
    df_p = CadwDataFrame.from_table(tbl_p, memory_guard=MemoryGuard(max_memory_mb=64.0))
    out_pchip = _collect_table(df_p.interpolate(method="pchip", time_col="t", columns=["y"])).column("y").to_numpy()
    assert 0.0 <= out_pchip[2] <= 10.0
    np.testing.assert_allclose(out_pchip[2], 5.0, atol=1e-6)

    # 3. Seasonal gap filling (period=2)
    tbl_s = pa.table({
        "t": pa.array([0, 1, 2, 3], type=pa.int64()),
        "y": pa.array([10.0, 50.0, np.nan, 52.0], type=pa.float64()),
    })
    df_s = CadwDataFrame.from_table(tbl_s, memory_guard=MemoryGuard(max_memory_mb=64.0))
    out_seas = _collect_table(df_s.interpolate(method="seasonal", time_col="t", period=2, columns=["y"])).column("y").to_numpy()
    np.testing.assert_allclose(out_seas, [10.0, 50.0, 10.0, 52.0])
