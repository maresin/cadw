"""Tests for Winsorizer, IQRClipper, GroupAggFeatures, AutoInteractionSelector, Catch22Features, and TabularForecasterBase."""
from __future__ import annotations

import numpy as np
import pyarrow as pa

from cadw import CadwDataFrame, Pipeline
from cadw.core.memory_guard import MemoryGuard
from cadw.prep import (
    AutoInteractionSelector,
    Catch22Features,
    GroupAggFeatures,
    IQRClipper,
    Winsorizer,
)
from cadw.ts.forecaster_base import TabularForecasterBase
from cadw.ts.gbdt_forecaster import GBDTForecaster

def _collect_table(df: CadwDataFrame) -> pa.Table:
    return pa.Table.from_batches(list(df._iter_filtered_batches()))

def test_winsorizer_and_iqr_clipper():
    vals = np.array([10.0, 11.0, 12.0, 10.5, 11.5, 10.2, 11.8, 10.9, 11.1, 1000.0], dtype=np.float64)
    df = CadwDataFrame.from_table(pa.table({"x": pa.array(vals, type=pa.float64())}), memory_guard=MemoryGuard(max_memory_mb=64.0))

    iqr = IQRClipper(["x"], factor=1.5, add_indicator=True).fit(df)
    out_iqr = _collect_table(iqr.transform(df))
    clipped = out_iqr.column("x").to_numpy()
    flags = out_iqr.column("x_is_outlier").to_numpy()
    assert clipped[-1] < 20.0
    assert flags[-1] == 1.0 and np.sum(flags[:-1]) == 0.0

    win = Winsorizer(["x"], limits=(0.1, 0.1), add_indicator=False).fit(df)
    out_win = _collect_table(win.transform(df)).column("x").to_numpy()
    assert np.max(out_win) < 1000.0

def test_group_agg_auto_interaction_and_catch22(tmp_path):
    rng = np.random.default_rng(42)
    n = 80
    g = ["A"] * 40 + ["B"] * 40
    t = np.concatenate([np.arange(40), np.arange(40)]).astype(np.int64)
    x0 = np.concatenate([rng.normal(10.0, 1.0, 40), rng.normal(100.0, 5.0, 40)])
    x1 = rng.uniform(1.0, 5.0, n)
    y = 3.0 * (x0 * x1) + rng.normal(0.0, 0.2, n)
    df = CadwDataFrame.from_table(
        pa.table({
            "g": pa.array(g), "t": pa.array(t, type=pa.int64()),
            "x0": pa.array(x0, type=pa.float64()), "x1": pa.array(x1, type=pa.float64()),
            "y": pa.array(y, type=pa.float64()),
        }),
        memory_guard=MemoryGuard(max_memory_mb=64.0),
    )

    pipe = Pipeline(memory_guard=MemoryGuard(max_memory_mb=64.0))
    pipe.add_step("gagg", GroupAggFeatures("g", ["x0"]))
    pipe.add_step("inter", AutoInteractionSelector(["x0", "x1"], y_col="y", top_k=1))
    pipe.fit(df, target="y")

    pdir = tmp_path / "fg_pipe"
    pipe.to_json(pdir)
    restored = Pipeline.from_json(pdir)
    out = _collect_table(restored.transform(df))
    assert "x0_by_g_zscore" in out.column_names
    assert "x0_mul_x1" in out.column_names

    c22 = _collect_table(Catch22Features("g", "t", "x0").fit(df).transform(df))
    assert c22.num_rows == 2
    assert "x0_cid_ce" in c22.column_names and "x0_permutation_entropy" in c22.column_names

def test_tabular_forecaster_base_with_trend_transform():
    from cadw.prep import CalendarFeatures
    assert issubclass(GBDTForecaster, TabularForecasterBase)
    t = pa.array(np.arange(1_700_000_000, 1_700_000_000 + 40 * 3600, 3600, dtype=np.int64), type=pa.timestamp("s"))
    y = 2.0 * np.arange(40, dtype=np.float64) + 5.0
    df_ts = CadwDataFrame.from_table(
        pa.table({"ts": t, "y": pa.array(y, type=pa.float64())}),
        memory_guard=MemoryGuard(max_memory_mb=64.0),
    )
    m = GBDTForecaster(
        mode="recursive", lags=(1, 2), n_estimators=50, max_depth=2,
        feature_steps=[CalendarFeatures("ts", features=("hour",))],
        target_transform="diff",
    )
    m.fit(df_ts, target_col="y")
    preds = m.predict(3)
    assert len(preds) == 3
    assert preds[2] > preds[1] > preds[0] > 80.0

def test_tabular_forecasters_feature_matrix_and_ensemble_dedup():
    from cadw.prep import CalendarFeatures, CyclicalFeatures
    from cadw.ts.cadwboost_forecaster import CADWBoostForecaster
    from cadw.ts.ensemble import EnsembleForecaster
    from cadw.ts.naive import NaiveForecaster

    n = 48
    t = pa.array(np.arange(1_700_000_000, 1_700_000_000 + n * 3600, 3600, dtype=np.int64), type=pa.timestamp("s"))
    hours = np.arange(n) % 24
    y = 10.0 + 5.0 * np.sin(2.0 * np.pi * hours / 24.0) + 0.1 * np.arange(n)
    df_ts = CadwDataFrame.from_table(
        pa.table({"ts": t, "y": pa.array(y, type=pa.float64())}),
        memory_guard=MemoryGuard(max_memory_mb=64.0),
    )

    steps = [CalendarFeatures("ts", features=("hour",)), CyclicalFeatures("ts", features=("hour",))]
    gbdt = GBDTForecaster(mode="recursive", lags=(1, 2), n_estimators=20, max_depth=2, feature_steps=steps)
    gbdt.fit(df_ts, target_col="y")
    assert gbdt._feature_names is not None
    assert "ts_hour" in gbdt._feature_names and "ts_hour_sin" in gbdt._feature_names
    assert gbdt._X is not None and gbdt._X.shape[1] == 6  # 2 lags + trend + 3 generated features

    ens = EnsembleForecaster(
        [
            GBDTForecaster(mode="recursive", lags=(1, 2), n_estimators=15, feature_steps=steps),
            CADWBoostForecaster(lags=(1, 2), n_estimators=15, feature_steps=steps),
            NaiveForecaster(),
        ],
        weights="equal",
    )
    ens.fit(df_ts, target_col="y")
    inner_gbdt = ens._pipelines[0]._pipeline.forecaster
    assert 'ts_hour' in inner_gbdt._feature_names and 'ts_hour_sin' in inner_gbdt._feature_names
    fc = ens.predict(3)
    assert len(fc) == 3 and np.all(np.isfinite(fc))

def test_tabular_forecaster_chained_target_transform():
    from cadw.ts.target_transforms import Differencer, STLTransformer
    n_train, horizon, period = 48, 6, 12
    t = np.arange(n_train + horizon, dtype=np.float64)
    y_all = 10.0 + 0.8 * t + 5.0 * np.sin(2.0 * np.pi * t / period)
    df_tr = CadwDataFrame.from_table(
        pa.table({"y": pa.array(y_all[:n_train], type=pa.float64())}),
        memory_guard=MemoryGuard(max_memory_mb=32.0),
    )
    m = GBDTForecaster(
        mode="recursive", lags=(1, 2, 3), n_estimators=40, max_depth=3,
        target_transform=[STLTransformer(period=period), Differencer(lags=1)],
    )
    m.fit(df_tr, target_col="y")
    preds = m.predict(horizon)
    rmse = float(np.sqrt(np.mean((y_all[n_train:] - preds) ** 2)))
    assert rmse < 1.5

def test_tabular_forecasters_long_horizon_with_future_df():
    from cadw.prep import CalendarFeatures, CyclicalFeatures
    from cadw.ts.cadwboost_forecaster import CADWBoostForecaster
    from cadw.ts.ensemble import EnsembleForecaster
    from cadw.ts.naive import NaiveForecaster

    n_train, horizon = 48, 24
    n_total = n_train + horizon
    t_all = np.arange(1_700_000_000, 1_700_000_000 + n_total * 3600, 3600, dtype=np.int64)
    hours = np.arange(n_total) % 24
    y_all = 30.0 + 8.0 * np.sin(2.0 * np.pi * hours / 24.0)

    df_tr = CadwDataFrame.from_table(
        pa.table({
            "ts": pa.array(t_all[:n_train], type=pa.timestamp("s")),
            "y": pa.array(y_all[:n_train], type=pa.float64()),
        }),
        memory_guard=MemoryGuard(max_memory_mb=64.0),
    )
    df_fut = CadwDataFrame.from_table(
        pa.table({"ts": pa.array(t_all[n_train:], type=pa.timestamp("s"))}),
        memory_guard=MemoryGuard(max_memory_mb=64.0),
    )

    steps = [CalendarFeatures("ts", features=("hour",)), CyclicalFeatures("ts", features=("hour",))]
    gbdt = GBDTForecaster(mode="recursive", lags=(1, 2), n_estimators=40, max_depth=3, feature_steps=steps)
    gbdt.fit(df_tr, target_col="y")
    p_with_fut = gbdt.predict(horizon, future_df=df_fut)
    rmse_fut = float(np.sqrt(np.mean((y_all[n_train:] - p_with_fut) ** 2)))
    p_no_fut = gbdt.predict(horizon)
    rmse_no_fut = float(np.sqrt(np.mean((y_all[n_train:] - p_no_fut) ** 2)))
    assert rmse_fut < 3.0 and rmse_fut < rmse_no_fut

    ens = EnsembleForecaster(
        [
            GBDTForecaster(mode="recursive", lags=(1, 2), n_estimators=30, feature_steps=steps),
            CADWBoostForecaster(lags=(1, 2), n_estimators=30, feature_steps=steps),
            NaiveForecaster(),
        ],
        weights="equal",
    )
    ens.fit(df_tr, target_col="y")
    p_ens = ens.predict(horizon, future_df=df_fut)
    assert len(p_ens) == horizon and np.all(np.isfinite(p_ens))


def test_tabular_forecaster_rolling_in_sample_and_roundtrip():
    from cadw.prep import CalendarFeatures
    from cadw.ts.target_transforms import Differencer, STLTransformer

    n_train, horizon, period = 48, 6, 12
    t_all = np.arange(1_700_000_000, 1_700_000_000 + (n_train + horizon) * 3600, 3600, dtype=np.int64)
    idx = np.arange(n_train + horizon, dtype=np.float64)
    y_all = 15.0 + 0.6 * idx + 4.0 * np.sin(2.0 * np.pi * idx / period)

    df_tr = CadwDataFrame.from_table(
        pa.table({"ts": pa.array(t_all[:n_train], type=pa.timestamp("s")), "y": pa.array(y_all[:n_train], type=pa.float64())}),
        memory_guard=MemoryGuard(max_memory_mb=64.0),
    )
    df_fut = CadwDataFrame.from_table(
        pa.table({"ts": pa.array(t_all[n_train:], type=pa.timestamp("s"))}),
        memory_guard=MemoryGuard(max_memory_mb=64.0),
    )

    m = GBDTForecaster(
        mode="recursive",
        lags=(1, 2),
        rolling_windows=(3, 6),
        n_estimators=30,
        max_depth=3,
        feature_steps=[CalendarFeatures("ts", features=("hour",))],
        target_transform=[STLTransformer(period=period), Differencer(lags=1)],
    )
    m.fit(df_tr, target_col="y")
    assert m._feature_names is not None
    assert "y_roll_mean_3" in m._feature_names and "y_roll_std_6" in m._feature_names and "ts_hour" in m._feature_names

    ins = m.predict_in_sample()
    assert len(ins) == len(m._y) and np.isfinite(ins[-1])

    p_orig = m.predict(horizon, future_df=df_fut)
    d = m.to_dict()
    m_restored = GBDTForecaster.from_dict(d)
    p_rest = m_restored.predict(horizon, future_df=df_fut)
    np.testing.assert_allclose(p_orig, p_rest, rtol=1e-10, atol=1e-10)

def test_croston_and_gp_forecasters():
    from cadw.ts import CrostonForecaster, GaussianProcessForecaster

    # 1. Intermittent demand series (sparse zeros + occasional bursts)
    y_sparse = np.array([0.0, 0.0, 5.0, 0.0, 0.0, 0.0, 4.0, 0.0, 0.0, 6.0, 0.0, 0.0], dtype=np.float64)
    for variant in ("croston", "sba", "tsb"):
        cf = CrostonForecaster(alpha=0.2, variant=variant).fit(y_sparse)
        fc = cf.predict(4)
        assert len(fc) == 4 and np.all(fc > 0.5) and np.all(fc < 3.0)
        assert cf.state_nbytes() == 256

    # 2. Irregularly sampled series with GaussianProcessForecaster + credible intervals
    t_irreg = np.array([0.0, 1.0, 2.5, 3.0, 5.2, 6.0, 7.0, 8.8, 10.0, 11.0, 12.0, 13.5, 14.0, 15.0], dtype=np.float64)
    y_irreg = 10.0 + 4.0 * np.sin(2.0 * np.pi * t_irreg / 12.0)
    df_gp = CadwDataFrame.from_table(
        pa.table({"t": pa.array(t_irreg, type=pa.float64()), "y": pa.array(y_irreg, type=pa.float64())}),
        memory_guard=MemoryGuard(max_memory_mb=64.0),
    )
    gp = GaussianProcessForecaster(kernel="rbf+periodic", period=12.0, length_scale=10.0, noise_level=1e-3)
    gp.fit(df_gp, target_col="y", time_col="t")
    mu, lo, hi = gp.predict_interval(3, alpha=0.1)
    assert len(mu) == 3 and np.all(lo < mu) and np.all(mu < hi)
    assert gp.state_nbytes() > 256


def test_backtest_with_tabular_features_and_gp_msis():
    from cadw.prep import CalendarFeatures, CyclicalFeatures
    from cadw.ts import CrostonForecaster, GaussianProcessForecaster, backtest_forecaster

    n = 60
    t_s = np.arange(1_700_000_000, 1_700_000_000 + n * 3600, 3600, dtype=np.int64)
    hours = np.arange(n) % 24
    y = 25.0 + 6.0 * np.sin(2.0 * np.pi * hours / 24.0)
    df_bt = CadwDataFrame.from_table(
        pa.table({"ts": pa.array(t_s, type=pa.timestamp("s")), "y": pa.array(y, type=pa.float64())}),
        memory_guard=MemoryGuard(max_memory_mb=64.0),
    )

    steps = [CalendarFeatures("ts", features=("hour",)), CyclicalFeatures("ts", features=("hour",))]
    gbdt = GBDTForecaster(mode="recursive", lags=(1, 2), n_estimators=25, max_depth=3, feature_steps=steps)
    summ, _ = backtest_forecaster(
        df_bt, gbdt, target_col="y", time_col="ts",
        horizon=4, n_folds=3, metrics=("mae", "rmse"), conformal_alpha=0.1,
    )
    m_map = {r["metric"]: r["mean"] for r in summ}
    assert m_map["rmse"] < 3.5
    assert "conformal_radius_h1" in m_map and m_map["conformal_radius_h1"] >= 0.0

    gp = GaussianProcessForecaster(kernel="rbf+periodic", period=24.0, length_scale=12.0, noise_level=1e-2)
    summ_gp, _ = backtest_forecaster(
        df_bt, gp, target_col="y", time_col="ts",
        horizon=3, n_folds=2, metrics=("mae", "msis"),
    )
    gp_map = {r["metric"]: r["mean"] for r in summ_gp}
    assert "msis" in gp_map and np.isfinite(gp_map["msis"])

    cf = CrostonForecaster(variant="sba").fit(np.array([0.0, 0.0, 5.0, 0.0, 0.0, 4.0, 0.0, 6.0]))
    cf2 = CrostonForecaster.from_dict(cf.to_dict())
    np.testing.assert_allclose(cf.predict(3), cf2.predict(3))
    gp.fit(df_bt, target_col="y", time_col="ts")
    gp2 = GaussianProcessForecaster.from_dict(gp.to_dict())
    np.testing.assert_allclose(gp.predict(3), gp2.predict(3))

def test_panel_forecasters_and_time_delta_features():
    from cadw.prep import GroupAggFeatures, TimeDeltaFeatures
    from cadw.ts import CADWBoostForecaster
    from cadw.ts.target_transforms import Differencer

    t_a = np.array([0, 1, 3, 4, 7, 8, 9, 12, 13, 14, 15, 16], dtype=np.int64) * 3600 + 1_700_000_000
    t_b = np.array([0, 2, 3, 5, 6, 8, 10, 11, 12, 13, 14, 15], dtype=np.int64) * 3600 + 1_700_000_000
    y_a = 10.0 + 1.0 * np.arange(12, dtype=np.float64)
    y_b = 50.0 + 2.0 * np.arange(12, dtype=np.float64)

    df_pan = CadwDataFrame.from_table(
        pa.table({
            "store": pa.array(["store_A"] * 12 + ["store_B"] * 12),
            "ts": pa.array(np.concatenate([t_a, t_b]), type=pa.timestamp("s")),
            "y": pa.array(np.concatenate([y_a, y_b]), type=pa.float64()),
        }),
        memory_guard=MemoryGuard(max_memory_mb=64.0),
    )

    steps = [
        TimeDeltaFeatures("ts", group_col="store"),
        GroupAggFeatures("store", ["ts_dt_sec"]),
    ]
    gbdt = GBDTForecaster(
        mode="recursive", lags=(1, 2), rolling_windows=(3,), n_estimators=25, max_depth=3,
        feature_steps=steps, target_transform=Differencer(lags=1),
    )
    gbdt.fit(df_pan, target_col="y", time_col="ts", group_col="store")
    fc_df = gbdt.predict(3)
    fc_tbl = _collect_table(fc_df)
    assert fc_tbl.num_rows == 6
    assert set(fc_tbl.column_names) == {"store", "step", "forecast"}

    preds_a = [fc_tbl.column("forecast")[i].as_py() for i in range(6) if fc_tbl.column("store")[i].as_py() == "store_A"]
    preds_b = [fc_tbl.column("forecast")[i].as_py() for i in range(6) if fc_tbl.column("store")[i].as_py() == "store_B"]
    assert preds_a[2] > preds_a[0] > 21.0
    assert preds_b[2] > preds_b[0] > 72.0

    cb = CADWBoostForecaster(lags=(1, 2), n_estimators=20, max_depth=3, feature_steps=steps, target_transform="diff")
    cb.fit(df_pan, target_col="y", time_col="ts", group_col="store")
    cb_tbl = _collect_table(cb.predict(2))
    assert cb_tbl.num_rows == 4

def test_ts_classifiers_stepwise_panel_and_hivecote():
    from cadw.prep import CalendarFeatures, TimeDeltaFeatures
    from cadw.ts import CADWBoostTSClassifier, GBDTTSClassifier, HIVECOTEClassifier

    # 1. Step-wise & panel event classification (2 groups, irregular timestamps, rolling windows)
    t_a = np.arange(16, dtype=np.int64) * 3600 + 1_700_000_000
    t_b = np.arange(16, dtype=np.int64) * 3600 + 1_700_000_000
    sig_a = np.array([1.0, 1.2, 1.1, 8.5, 9.0, 8.8, 1.0, 1.1, 1.2, 8.7, 9.1, 8.9, 1.0, 1.1, 8.6, 9.0])
    sig_b = np.array([0.8, 0.9, 7.9, 8.4, 0.9, 1.0, 0.8, 8.1, 8.5, 0.9, 1.0, 8.2, 8.6, 0.9, 1.0, 8.3])
    lbl_a = (sig_a > 5.0).astype(np.int64)
    lbl_b = (sig_b > 5.0).astype(np.int64)

    df_ev = CadwDataFrame.from_table(
        pa.table({
            "device": pa.array(["dev_1"] * 16 + ["dev_2"] * 16),
            "ts": pa.array(np.concatenate([t_a, t_b]), type=pa.timestamp("s")),
            "sensor": pa.array(np.concatenate([sig_a, sig_b]), type=pa.float64()),
            "alert": pa.array(np.concatenate([lbl_a, lbl_b]), type=pa.int64()),
        }),
        memory_guard=MemoryGuard(max_memory_mb=64.0),
    )

    steps = [TimeDeltaFeatures("ts", group_col="device"), CalendarFeatures("ts", features=("hour",))]
    clf = GBDTTSClassifier(lags=(1, 2), rolling_windows=(3,), feature_steps=steps, n_estimators=20, max_depth=2)
    clf.fit(df_ev, target="alert", time_col="ts", group_col="device")
    pred_tbl = _collect_table(clf.predict(df_ev))
    prob_tbl = _collect_table(clf.predict_proba(df_ev))
    assert pred_tbl.num_rows == 32
    assert "proba_0" in prob_tbl.column_names and "proba_1" in prob_tbl.column_names
    acc = float(np.mean(pred_tbl.column("prediction").to_numpy() == np.concatenate([lbl_a, lbl_b])))
    assert acc >= 0.9

    clf2 = CADWBoostTSClassifier.from_dict(clf.to_dict())
    np.testing.assert_array_equal(
        _collect_table(clf2.predict(df_ev)).column("prediction").to_numpy(),
        pred_tbl.column("prediction").to_numpy(),
    )

    # 2. Whole-series classification with HIVECOTEClassifier (low vs high frequency waves)
    s_ids, s_t, s_v, s_y = [], [], [], []
    t_grid = np.linspace(0.0, 2.0 * np.pi, 24)
    for sid in range(12):
        cls_id = sid % 2
        freq = 1.0 if cls_id == 0 else 4.0
        vals = np.sin(freq * t_grid) + 0.05 * np.cos(sid + t_grid)
        s_ids.extend([f"s_{sid}"] * 24)
        s_t.extend(np.arange(24, dtype=np.int64).tolist())
        s_v.extend(vals.tolist())
        s_y.extend([cls_id] * 24)

    df_ws = CadwDataFrame.from_table(
        pa.table({
            "series_id": pa.array(s_ids),
            "time": pa.array(s_t, type=pa.int64()),
            "value": pa.array(s_v, type=pa.float64()),
            "label": pa.array(s_y, type=pa.int64()),
        }),
        memory_guard=MemoryGuard(max_memory_mb=64.0),
    )
    hc = HIVECOTEClassifier(num_kernels=28, n_estimators=15, max_depth=2)
    hc.fit(df_ws, target="label")
    hc_pred = _collect_table(hc.predict(df_ws))
    hc_prob = _collect_table(hc.predict_proba(df_ws))
    assert hc_pred.num_rows == 12
    assert "proba_0" in hc_prob.column_names and "proba_1" in hc_prob.column_names
    hc_acc = float(np.mean(hc_pred.column("prediction").to_numpy() == np.array([i % 2 for i in range(12)])))
    assert hc_acc >= 0.85

    hc2 = HIVECOTEClassifier.from_dict(hc.to_dict())
    np.testing.assert_array_equal(
        _collect_table(hc2.predict(df_ws)).column("prediction").to_numpy(),
        hc_pred.column("prediction").to_numpy(),
    )

def test_multivariate_backtest_var_bvar_vecm():
    from cadw.ts import BVARModel, VARModel, VECMModel, backtest_forecaster

    rng = np.random.default_rng(7)
    n = 60
    t = np.arange(n, dtype=np.int64)
    rw = np.cumsum(rng.normal(0.0, 0.3, size=n)) + 10.0
    y1 = rw + rng.normal(0.0, 0.2, size=n)
    y2 = 2.0 * rw + 5.0 + rng.normal(0.0, 0.2, size=n)
    df_mv = CadwDataFrame.from_table(
        pa.table({"t": pa.array(t), "y1": pa.array(y1), "y2": pa.array(y2)}),
        memory_guard=MemoryGuard(max_memory_mb=64.0),
    )

    for model in (
        VARModel(p=2, columns=["y1", "y2"]),
        BVARModel(p=2, columns=["y1", "y2"]),
        VECMModel(k_ar_diff=2, coint_rank=1, columns=["y1", "y2"]),
    ):
        summ, folds = backtest_forecaster(
            df_mv, model, target_cols=["y1", "y2"], time_col="t",
            horizon=3, n_folds=3, metrics=("mae", "rmse"), conformal_alpha=0.1,
        )
        m_names = {r["metric"] for r in summ}
        assert {"mae", "rmse", "mae[y1]", "rmse[y2]", "conformal_radius_h1", "conformal_radius_h1[y1]"}.issubset(m_names)
        assert len(folds) > 0
