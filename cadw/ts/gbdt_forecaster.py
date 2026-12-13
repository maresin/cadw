"""GBDT time-series forecaster (direct / recursive / multi-output)."""
from __future__ import annotations

from typing import Optional
import numpy as np
import pyarrow as pa
from cadw.prep.ts_features import _BATCH, _check, make_features
from .forecaster_base import ForecasterBase, TabularForecasterBase, _bind_memory_guard, _check_df, _extract_series

# ==================== GBDTForecaster ====================

def _build_lag_matrix(y, lags, seasonal_periods=(), *, memory_guard=None):
    """Return (X, valid_idx) where X is (n - max_lag, n_features).

    Features: y_lag1..y_lagp, plus y_lag(s*k) for seasonal s.
    All features are NaNs for t < max_lag; those rows are dropped.
    Trend row index (t) is added as 'trend' column.

    v0.9.90-S5: optional memory_guard. Guard before np.column_stack:
    peak = (n - max_lag) * (n_lags + 1) * 8.
    """
    n = len(y)
    all_lags = list(lags)
    for s in seasonal_periods:
        for k in lags:
            all_lags.append(s * k)
    all_lags = sorted(set(int(k) for k in all_lags))
    max_lag = max(all_lags)
    if n <= max_lag + 1:
        raise ValueError(
            f"GBDTForecaster: need n > max_lag + 1; n={n}, "
            f"max_lag={max_lag}"
        )
    if memory_guard is not None:
        n_rows = n - max_lag
        est = n_rows * (len(all_lags) + 1) * 8
        memory_guard.check_state(est, name="gbdt_forecaster.lag_matrix")
    idx = np.arange(max_lag, n)
    cols = []
    for k in all_lags:
        cols.append(y[idx - k])
    cols.append(idx.astype(np.float64))  # trend
    X = np.column_stack(cols)
    return X, idx, all_lags


class _NumpyReg:
    """Minimal wrapper: fit GBDT on numpy X, y using cadw.ml.fit_gbdt_regressor.

    Builds a temporary CadwDataFrame internally. This is where every
    allocation is routed through MemoryGuard.
    """

    def __init__(self, memory_guard=None):
        self.guard = memory_guard
        self.model = None
        self.feature_names = None

    def fit(self, X, y, feature_names, *, n_estimators=50, max_depth=3, learning_rate=0.1):
        from cadw import CadwDataFrame
        import pyarrow as pa
        cols = {"__target__": pa.array(y, type=pa.float64())}
        for i, name in enumerate(feature_names):
            cols[name] = pa.array(X[:, i], type=pa.float64())
        df = CadwDataFrame.from_table(pa.table(cols))
        from cadw.ml.gbdt import fit_gbdt_regressor
        model = fit_gbdt_regressor(
            df, feature_names, "__target__",
            n_estimators=n_estimators, max_depth=max_depth,
            learning_rate=learning_rate, memory_guard=self.guard,
        )
        self.model = model
        self.feature_names = list(feature_names)
        return self

    def state_nbytes(self) -> int:
        """Delegate to wrapped GBDTRegressor (self.model)."""
        if self.model is None:
            return 0
        if hasattr(self.model, "state_nbytes"):
            return int(self.model.state_nbytes())
        return 0

    def predict(self, X):
        assert self.model is not None
        return self.model.predict(X)

    def to_dict(self) -> dict:
        if self.model is None:
            return {"feature_names": self.feature_names, "model": None}

        def _ser_val(v):
            if isinstance(v, np.ndarray):
                return {"__ndarray__": v.tolist(), "dtype": str(v.dtype)}
            if isinstance(v, (np.floating, np.integer)):
                return v.item()
            if isinstance(v, list):
                return [_ser_val(x) for x in v]
            if hasattr(v, "__dict__"):
                return {"__obj__": {k: _ser_val(val) for k, val in v.__dict__.items()}}
            return v

        return {
            "feature_names": self.feature_names,
            "model": {k: _ser_val(v) for k, v in self.model.__dict__.items()},
        }

    @classmethod
    def from_dict(cls, data: dict) -> "_NumpyReg":
        from types import SimpleNamespace
        from cadw.ml.gbdt import GBDTRegressor

        def _deser_val(v):
            if isinstance(v, dict):
                if "__ndarray__" in v:
                    return np.asarray(v["__ndarray__"], dtype=v.get("dtype", "float64"))
                if "__obj__" in v:
                    ns = SimpleNamespace()
                    for k, val in v["__obj__"].items():
                        setattr(ns, k, _deser_val(val))
                    return ns
                if v and all(isinstance(dk, str) and dk.isdigit() for dk in v):
                    return {int(dk): _deser_val(dv) for dk, dv in v.items()}
                return {dk: _deser_val(dv) for dk, dv in v.items()}
            if isinstance(v, list):
                return [_deser_val(x) for x in v]
            return v

        obj = cls()
        obj.feature_names = data.get("feature_names")
        m_data = data.get("model")
        if m_data is not None:
            m = GBDTRegressor.__new__(GBDTRegressor)
            for k, v in m_data.items():
                setattr(m, k, _deser_val(v))
            obj.model = m
        else:
            obj.model = None
        return obj

class GBDTForecaster(TabularForecasterBase):
    cadw_function = "GBDTForecaster"

    """Gradient-boosted trees forecaster (three modes).

    Parameters:
      mode='direct' (default): h independent models, one per horizon.
        No error propagation; features come from training data only.
        In direct mode horizons are DETERMINED BY predict(steps):
          - fit(df, ..., horizons=None) defers all training until the
            first predict(steps) call, at which point exactly `steps`
            horizon models are trained (skforecast/Nixtla-style).
          - fit(df, ..., horizons=K) trains K horizon models eagerly;
            predict(steps) with steps > K raises ValueError.
        No silent extrapolation. A caller that asks for 20 steps gets
        20 distinct horizon models (or a clear error).
      mode='recursive': one model predicting 1 step ahead; predictions
        are fed back as features. Propagates error; use for parity.
      mode='multi_output': h independent models called jointly; the
        label 'multi_output (h-independent)' is explicit because CADW
        GBDT has no native multi-target. Same deferred training as
        'direct'.
      lags=(1, 2, 3): base lags.
      seasonal_periods=(7,) or (): seasonal lags = s * lags.
      n_estimators=50, max_depth=3, learning_rate=0.1: GBDT hyperparams.

    RAM: O(N x max_lag) numpy feature matrix for the training data +
    per-batch MemoryGuard checks in the GBDT Reduce passes.
    """

    def __init__(
        self, mode="direct", lags=(1, 2, 3), seasonal_periods=(),
        n_estimators=50, max_depth=3, learning_rate=0.1,
        differencing="none", decompose="none",
        decompose_periods=None, feature_steps=None,
        target_transform=None, rolling_windows=None, *, output_col: str = "forecast",
    ):
        super().__init__(feature_steps=feature_steps, target_transform=target_transform, rolling_windows=rolling_windows, output_col=output_col)
        if isinstance(lags, list):
            lags = tuple(lags)
        if isinstance(seasonal_periods, list):
            seasonal_periods = tuple(seasonal_periods)
        if mode not in ("direct", "recursive", "multi_output"):
            raise ValueError(
                f"GBDTForecaster: mode must be 'direct', 'recursive', "
                f"or 'multi_output'; got {mode!r}"
            )
        # v0.9.83: capability-based transforms (GBDT can't extrapolate
        # trend; external differencing/STL via AutoForecastPipeline
        # machinery).
        if differencing not in ("none", "auto", None):
            if not (isinstance(differencing, int) and differencing > 0):
                raise ValueError(
                    f"GBDTForecaster: differencing={differencing!r} "
                    f"must be 'none', 'auto', None, or positive int"
                )
        if decompose not in ("none", "stl", "mstl", None):
            raise ValueError(
                f"GBDTForecaster: decompose={decompose!r} "
                f"must be 'none', 'stl', 'mstl', or None"
            )
        if decompose in ("stl", "mstl"):
            if not decompose_periods:
                raise ValueError(
                    f"GBDTForecaster: decompose={decompose!r} requires "
                    f"decompose_periods non-empty"
                )
            if decompose == "mstl" and len(decompose_periods) < 2:
                raise ValueError(
                    f"GBDTForecaster: decompose='mstl' requires "
                    f">= 2 decompose_periods; got {len(decompose_periods)}"
                )
        self.mode = mode
        self.lags = tuple(int(k) for k in lags)
        self.seasonal_periods = tuple(int(s) for s in seasonal_periods)
        self.n_estimators = int(n_estimators)
        self.max_depth = int(max_depth)
        self.learning_rate = float(learning_rate)
        self._models = None
        self._feature_names = None
        self._tail_features = None
        self._exog_cols: list[str] = []
        self._last_exog: Optional[np.ndarray] = None
        self._panel_mode_: bool = False
        self._y = None
        self._X = None
        self._idx = None
        self._all_lags = None
        self._n_horizons = 0
        self._is_fitted = False
        # v0.9.83: capability-based transforms
        self.differencing = differencing
        self.decompose = decompose
        self.decompose_periods = (
            list(decompose_periods) if decompose_periods else None)
        self._inner_pipeline = None
        # Instance-level capability flags (override class defaults — GBDT
        # has no class-level flags, so getattr(...) would return False).
        # When transforms are configured, GBDT reports handles_* = True so
        # an outer AutoForecastPipeline will not double-wrap.
        has_trend = (
            differencing == "auto"
            or (isinstance(differencing, int) and differencing > 0))
        has_season = decompose in ("stl", "mstl")
        self.handles_trend = has_trend
        self.handles_seasonality = has_season
        self.handles_multi_seasonality = (decompose == "mstl")

    def _build_inner_pipeline(self):
        """Construct TransformedTargetForecaster wrapping a copy of self.

        v0.9.83: lazy import of transforms to avoid circular dependency
        (transforms.py imports ForecasterBase from models.py).
        Returns None if no transforms configured.
        """
        from cadw.ts.target_transforms import (
            AutoStationarizer, Differencer, MSTLTransformer,
            STLTransformer, TransformedTargetForecaster,
        )
        import copy
        transformers = []
        if self.decompose == "stl":
            assert self.decompose_periods is not None
            transformers.append(
                STLTransformer(int(self.decompose_periods[0])))
        elif self.decompose == "mstl":
            assert self.decompose_periods is not None
            transformers.append(
                MSTLTransformer(list(self.decompose_periods)))
        if self.differencing == "auto":
            transformers.append(
                AutoStationarizer(seasonal_period=None))
        elif isinstance(self.differencing, int) and self.differencing > 0:
            transformers.append(Differencer(lags=self.differencing))
        if not transformers:
            return None
        inner = copy.copy(self)
        inner.differencing = "none"
        inner.decompose = "none"
        inner.decompose_periods = None
        inner._inner_pipeline = None
        inner._models = None
        inner._y = None
        inner._X = None
        inner._idx = None
        inner._tail_features = None
        inner._is_fitted = False
        return TransformedTargetForecaster(transformers, inner)

    def fit(
        self, df, target_col=None, *, target=None, time_col=None, group_col=None,
        horizons=None, memory_guard=None,
    ):
        target_col = target_col if target_col is not None else target
        if target_col is None:
            raise ValueError("GBDTForecaster.fit: target_col (or target) is required")
        df = _bind_memory_guard(df, memory_guard)
        # v0.9.83: if transforms configured, delegate to inner pipeline
        if (self.differencing not in ("none", None)
                or self.decompose not in ("none", None)):
            if self._inner_pipeline is None:
                self._inner_pipeline = self._build_inner_pipeline()
            if self._inner_pipeline is not None:
                self._inner_pipeline.fit(
                    df, target_col, time_col=time_col,
                    group_col=group_col)
                self._is_fitted = True
                return self
        _check_df(df, target_col, time_col, group_col)
        if self.feature_steps:
            df = self._prepare_features(df, fit=True, target=target_col, phase="pre_detrend")
        if group_col is not None:
            self._panel_mode_ = True
            self._memory_guard = df._memory_guard
            g_order, s_by_g, ex_by_g, ex_cols = self._fit_panel_groups(
                df, target_col, time_col=time_col, group_col=group_col
            )
            X_pan, y_pan, all_lags = self._build_panel_lag_matrix(
                g_order, s_by_g, ex_by_g, self.lags, self.seasonal_periods
            )
            self._exog_cols = list(ex_cols)
            self._all_lags = all_lags
            self._feature_names = (
                [f"y_lag{k}" for k in all_lags]
                + ["trend"]
                + self._rolling_feature_names()
                + list(self._exog_cols)
                + ["group_id"]
            )
            self._y = y_pan
            self._X = X_pan
            self._idx = np.arange(len(y_pan))
            self._tail_features = X_pan[-1].copy()
            self._models = []
            self._n_horizons = 0
            self._is_fitted = True
            self._train_n_horizons(1)
            return self
        self._panel_mode_ = False
        y = self._fit_target_series(_extract_series(df, target_col, time_col=time_col))
        if len(y) < 5:
            raise ValueError("GBDTForecaster: need at least 5 observations")
        self._y = y
        self._memory_guard = df._memory_guard
        exog_cols = self._collect_exog_cols(df, target_col, time_col=time_col, group_col=group_col)
        exog_mat = self._extract_exog_matrix(df, exog_cols, time_col=time_col, group_col=group_col)
        X, idx, all_lags = _build_lag_matrix(
            y, self.lags, self.seasonal_periods,
            memory_guard=df._memory_guard,
        )
        roll_mat = self._compute_rolling_matrix(y, idx)
        if roll_mat is not None:
            X = np.column_stack([X, roll_mat])
        if exog_mat is not None and exog_mat.shape[0] >= len(y):
            ex_aligned = exog_mat[-len(y):][idx]
            X = np.column_stack([X, ex_aligned])
            self._exog_cols = list(exog_cols)
            self._last_exog = exog_mat[-1].copy()
        else:
            self._exog_cols = []
            self._last_exog = None
        self._feature_names = [f"y_lag{k}" for k in all_lags] + ["trend"] + self._rolling_feature_names() + list(self._exog_cols)
        self._all_lags = all_lags
        self._X = X
        self._idx = idx
        self._tail_features = X[-1].copy()
        self._models = []
        self._n_horizons = 0
        self._is_fitted = True
        # Eager training if horizons given (recursive always needs 1).
        if self.mode == "recursive":
            self._train_n_horizons(1)
        elif horizons is not None:
            if not isinstance(horizons, int) or horizons < 1:
                raise ValueError(
                    f"GBDTForecaster.fit: horizons must be int >= 1; "
                    f"got {horizons!r}"
                )
            self._train_n_horizons(int(horizons))
        return self

    def _train_n_horizons(self, n_hor):
        """Train (or re-use) exactly n_hor horizon models.

        For direct/multi_output: one model per horizon h=1..n_hor.
        For recursive: only horizon 1 (one-step model).
        """
        if self._n_horizons >= n_hor:
            return  # already have enough
        assert self._y is not None and self._X is not None and self._idx is not None and self._models is not None
        y = self._y
        X = self._X
        idx = self._idx
        for h in range(self._n_horizons + 1, n_hor + 1):
            yh = np.full(len(idx), np.nan)
            for j in range(len(idx)):
                t = idx[j]
                if t + h <= len(y) - 1:
                    yh[j] = y[t + h]
            mask = ~np.isnan(yh) & ~np.isnan(X).any(axis=1)
            if mask.sum() < 3:
                raise ValueError(
                    f"GBDTForecaster: not enough rows for horizon {h} "
                    f"(have {int(mask.sum())}, need 3). Reduce lags or "
                    f"provide a longer training series."
                )
            reg = _NumpyReg(memory_guard=self._memory_guard)
            reg.fit(
                X[mask], yh[mask], self._feature_names,
                n_estimators=self.n_estimators,
                max_depth=self.max_depth,
                learning_rate=self.learning_rate,
            )
            self._models.append(reg)
        self._n_horizons = n_hor

    def _build_features_for_step(self, y_hist, exog_row: Optional[np.ndarray] = None):
        assert self._all_lags is not None
        roll_step = self._compute_rolling_step(y_hist)
        n_roll = len(roll_step) if roll_step is not None else 0
        ex = exog_row if exog_row is not None else self._last_exog
        n_ex = len(ex) if ex is not None else 0
        n_lags = len(self._all_lags)
        arr = np.empty(n_lags + 1 + n_roll + n_ex, dtype=np.float64)
        for i, k in enumerate(self._all_lags):
            arr[i] = y_hist[-k]
        arr[n_lags] = float(len(y_hist))
        if roll_step is not None and n_roll > 0:
            arr[n_lags + 1 : n_lags + 1 + n_roll] = roll_step
        if ex is not None and n_ex > 0:
            arr[n_lags + 1 + n_roll :] = ex
        return arr

    def predict(self, steps=None, *, horizon=None, future_df=None):
        if future_df is not None:
            self._active_future_df = future_df
            try:
                return self.predict(steps, horizon=horizon)
            finally:
                self._active_future_df = None
        if steps is not None and not isinstance(steps, (int, bool)) and (hasattr(steps, "_dataset") or hasattr(steps, "_columns")):
            n_s = int(horizon) if horizon is not None else int(steps.count())
            self._active_future_df = steps
            try:
                preds = self._predict(n_s)
            finally:
                self._active_future_df = None
            from cadw.dataframe import CadwDataFrame
            from cadw.dataset import Dataset
            import tempfile
            out_tbl = pa.table({self.output_col: pa.array(np.asarray(preds, dtype=np.float64), type=pa.float64())})
            ds = Dataset.from_batches(out_tbl.schema, out_tbl.to_batches(), tempfile.mkdtemp(prefix="cadw_fc_"))
            return CadwDataFrame(ds, memory_guard=getattr(steps, "_memory_guard", None))
        if steps is not None and not isinstance(steps, (int, bool)):
            if horizon is not None:
                return super().predict(steps, horizon=horizon)
            return super().predict(steps)
        if not getattr(self, "_is_fitted", False):
            raise RuntimeError(
                f"{type(self).__name__}.predict called before fit")
        if not isinstance(steps, int) or isinstance(steps, bool):
            raise TypeError(
                f"GBDTForecaster.predict: steps must be int, "
                f"got {type(steps).__name__}")
        if self._inner_pipeline is not None:
            return self._inner_pipeline.predict(steps)
        if steps < 1:
            raise ValueError(
                f"GBDTForecaster.predict: steps must be >= 1, "
                f"got {steps}")
        return self._predict(steps)

    def _get_state(self) -> dict:
        state = super()._get_state()
        if state:
            state['_tabular'] = self._tabular_state_to_dict()
        if not state:
            return state
        for arr_attr in ("_y", "_X", "_idx", "_tail_features"):
            val = getattr(self, arr_attr, None)
            if val is not None:
                arr = np.asarray(val)
                state[arr_attr] = {"__ndarray__": arr.tolist(), "dtype": str(arr.dtype)}
        for plain_attr in ("_all_lags", "_feature_names", "_n_horizons"):
            if hasattr(self, plain_attr):
                val = getattr(self, plain_attr)
                state[plain_attr] = list(val) if (plain_attr == "_all_lags" and val is not None) else val
        models = getattr(self, "_models", None)
        if isinstance(models, list):
            state["_models"] = [m.to_dict() for m in models]
        return state

    def _set_state(self, state: dict) -> None:
        if not state:
            return
        models_l = state.pop("_models", None)
        super()._set_state(state)
        if isinstance(state, dict) and '_tabular' in state:
            self._tabular_state_from_dict(state['_tabular'])
        lags_val = getattr(self, "_all_lags", None)
        if isinstance(lags_val, list):
            self._all_lags = tuple(lags_val)
        if isinstance(models_l, list):
            self._models = [_NumpyReg.from_dict(m) for m in models_l]

    def predict_in_sample(self):
        # v0.9.83: pipeline predict_in_sample has a length mismatch
        # (GBDT returns NaN-padded n-length; transforms were fit on
        # n - d). Not supported in transform mode; naked mode works
        # normally.
        # v0.9.84-fix2: explicit _is_fitted check (test_predict_before_
        # fit_raises expects RuntimeError when called before fit).
        if self._inner_pipeline is not None:
            raise NotImplementedError(
                "GBDTForecaster.predict_in_sample with transforms "
                "(differencing/decompose): not supported due to length "
                "mismatch. Use naked GBDT for in-sample, or call "
                "pipeline.forecaster.predict_in_sample() directly to "
                "inspect the inner model's in-sample residual on the "
                "transformed series.")
        if not getattr(self, "_is_fitted", False):
            raise RuntimeError(
                f"{type(self).__name__}.predict_in_sample called "
                f"before fit")
        return self._predict_in_sample()

    def state_nbytes(self):
        """Persistent state: per-horizon GBDT models + lag matrices.

        Delegates to _inner_pipeline (differencing/decompose) when present.
        Otherwise counts:
          - sum of per-horizon GBDTRegressor.state_nbytes()
          - _y        (n,) f64     -- needed for recursive mode + deferred horizons
          - _X        (n, d) f64   -- lag matrix; needed by _train_n_horizons
          - _idx      (n,) int64   -- origin indices; needed by _train_n_horizons
          - _tail_features (d,) f64
          - +256 header
        S1 audit (2026-11-09): previous version under-reported by ~3x
        (n=1000) to ~2500x (n=1e6, d=4) — treated as bounded_state bug.
        """
        if self._inner_pipeline is not None:
            return int(self._inner_pipeline.state_nbytes())
        total = 256
        # n-sized persistent fields
        for attr in ("_y", "_X", "_idx", "_tail_features"):
            v = getattr(self, attr, None)
            if v is not None and hasattr(v, "nbytes"):
                total += int(v.nbytes)
        # per-horizon fitted models
        models = getattr(self, "_models", None) or []
        for m in models:
            if hasattr(m, "state_nbytes"):
                total += int(m.state_nbytes())
        return int(total)

    def _predict(self, steps):
        assert self._y is not None and self._models is not None
        if getattr(self, "_panel_mode_", False):
            if self._n_horizons < 1:
                self._train_n_horizons(1)
            model = self._models[0]
            raw_preds_by_g = {}
            for g_idx, gv in enumerate(self._panel_groups_):
                y_hist_g: list[float] = self._panel_series_[gv].tolist()
                last_ex_g = self._panel_last_exog_.get(gv)
                out_g = np.empty(steps, dtype=np.float64)
                for h in range(steps):
                    base_x = self._build_features_for_step(y_hist_g, exog_row=last_ex_g)
                    x_g = np.append(base_x, float(g_idx)).reshape(1, -1)
                    p = float(np.asarray(model.predict(x_g))[0])
                    out_g[h] = p
                    y_hist_g.append(p)
                raw_preds_by_g[gv] = out_g
            return self._format_panel_forecast(raw_preds_by_g, steps)
        if self.mode == "recursive":
            if self._n_horizons < 1:
                self._train_n_horizons(1)
            fut_exog = self._prepare_future_exog(getattr(self, '_active_future_df', None), steps, self._exog_cols)
            y_hist: list[float] = self._y.tolist()
            out = np.empty(steps, dtype=np.float64)
            model = self._models[0]
            for h in range(steps):
                ex_row = fut_exog[h] if fut_exog is not None else None
                x = self._build_features_for_step(y_hist, exog_row=ex_row).reshape(1, -1)
                p = float(np.asarray(model.predict(x))[0])
                out[h] = p
                y_hist.append(p)
            return self._inverse_target_forecast(out, steps)
        # direct / multi_output: guarantee exactly `steps` horizon models.
        self._train_n_horizons(int(steps))
        assert self._tail_features is not None
        out = np.empty(steps, dtype=np.float64)
        tail = self._tail_features.reshape(1, -1)
        fut_exog = self._prepare_future_exog(getattr(self, '_active_future_df', None), steps, self._exog_cols)
        for h in range(steps):
            row_in = tail.copy()
            if fut_exog is not None and len(self._exog_cols) > 0:
                row_in[0, -len(self._exog_cols) :] = fut_exog[h]
            out[h] = float(np.asarray(self._models[h].predict(row_in))[0])
        return self._inverse_target_forecast(out, steps)

    def _predict_in_sample(self):
        assert self._y is not None and self._all_lags is not None and self._models is not None
        y = self._y
        n = len(y)
        max_lag = max(self._all_lags)
        out = np.full(n, np.nan, dtype=np.float64)
        if n <= max_lag:
            return out
        if self._n_horizons < 1:
            self._train_n_horizons(1)
        if self._X is not None and self._idx is not None:
            preds = self._models[0].predict(self._X)
            out[self._idx] = np.asarray(preds)
            return out
        X, idx, _ = _build_lag_matrix(y, self.lags, self.seasonal_periods)
        preds = self._models[0].predict(X)
        out[idx] = np.asarray(preds)
        return out





def _register_gbdt_forecaster() -> None:
    try:
        from cadw.pipeline import register_step_type
        register_step_type(GBDTForecaster.__name__, GBDTForecaster)
    except Exception:
        pass

_register_gbdt_forecaster()
