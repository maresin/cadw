"""SARIMA time-series forecaster (CSS / Hannan-Rissanen)."""
from __future__ import annotations
import numpy as np
from cadw.prep.ts_features import _check
from .forecaster_base import ForecasterBase, _bind_memory_guard, _check_df, _collect_last_w, _extract_series

# ==================== SARIMA (CSS / Hannan-Rissanen) ====================

def _difference(y, d):
    """Apply d-th order regular differencing. Non-finite leading rows
    of order k are NaN."""
    out = y.copy()
    for _ in range(d):
        new = np.full_like(out, np.nan)
        new[1:] = out[1:] - out[:-1]
        out = new
    return out


def _seasonal_difference(y, D, s):
    out = y.copy()
    for _ in range(D):
        new = np.full_like(out, np.nan)
        new[s:] = out[s:] - out[:-s]
        out = new
    return out


def _integrate_back(y_forecast, y_levels, d, D, s, seasonal_period_last):
    """Undo differencing on forecasts.

    ORDER: reverse of _prep (which does d regular THEN D seasonal).
    So integration order is D seasonal FIRST, then d regular.
    v0.9.25a fix: prior code did d→D — structurally wrong for D>0
    (produced forecasts that were monotone-inflated by the seasonal
    level carried through regular cumsum). Not caught by tests because
    every SARIMA test in v0.9.24 had D=0.

    y_levels[lvl] = last observed value at lvl-th regular-diff level:
      lvl=0 -> y_raw[-1]            (original scale, centered)
      lvl=1 -> diff(y_raw)[-1]      (1st regular diff)
      lvl=2 -> diff(diff(y_raw))[-1] etc.
    seasonal_period_last = last s values of _difference(y_raw, d) —
      i.e., the series BEFORE seasonal diff, AFTER regular diff.
    v0.9.25a fix: prior caller passed y_raw[-s:] — wrong for d>0
    (y_raw has not been regular-differenced yet; _seasonal_difference
    is applied to diff(y_raw), so the head s values must come from
    diff(y_raw), not y_raw).
    """
    f = np.asarray(y_forecast, dtype=np.float64)
    # Undo seasonal differencing FIRST (reverse of _prep order).
    for _ in range(D):
        out = np.empty_like(f)
        for h in range(len(f)):
            if h < s:
                out[h] = f[h] + seasonal_period_last[h]
            else:
                out[h] = f[h] + out[h - s]
        f = out
    # Then undo regular differencing (d levels, outer→inner).
    for lvl in range(d):
        base = y_levels[lvl] if lvl < len(y_levels) else 0.0
        if not np.isfinite(base):
            base = 0.0
        f = np.cumsum(f) + base
    return f


def _ar_fit(y, p):
    """Fit AR(p) to y via OLS on available rows. Returns (coef, resid)."""
    n = len(y)
    if n <= p:
        raise ValueError(f"AR fit: n={n} <= p={p}")
    Y = y[p:]
    X = np.empty((n - p, p), dtype=np.float64)
    for i in range(p):
        X[:, i] = y[p - i - 1:n - i - 1]
    # drop rows with NaN
    mask = ~(np.isnan(Y) | np.isnan(X).any(axis=1))
    Y = Y[mask]
    X = X[mask]
    if len(Y) < p + 1:
        raise ValueError(f"AR fit: insufficient rows after NaN drop ({len(Y)})")
    beta, *_ = np.linalg.lstsq(X, Y, rcond=None)
    resid = np.full(n, np.nan, dtype=np.float64)
    resid[mask.nonzero()[0] + p] = Y - X @ beta
    return beta, resid


def _hannan_rissanen(y, p, q, ar_m=None):
    """Hannan-Rissanen two-step ARMA(p,q) fit.

    Step 1: fit a high-order AR(m) to get residual estimates.
    Step 2: regress y_t on y_{t-1..p} and e_{t-1..q} via OLS.
    Returns (ar_coefs, ma_coefs, sigma2).
    """
    if ar_m is None:
        ar_m = max(p, q) + p
        if ar_m < 1:
            ar_m = 1
    # Step 1
    _, e = _ar_fit(y, ar_m)
    # Step 2: OLS on (y lags, e lags)
    n = len(y)
    start = max(p, q) + ar_m  # ensure e available for all q lags
    Y = y[start:]
    X = np.empty((n - start, p + q), dtype=np.float64)
    for i in range(p):
        X[:, i] = y[start - i - 1:n - i - 1]
    for i in range(q):
        X[:, p + i] = e[start - i - 1:n - i - 1]
    mask = ~(np.isnan(Y) | np.isnan(X).any(axis=1))
    Y = Y[mask]
    X = X[mask]
    if len(Y) < p + q + 2:
        raise ValueError(
            f"Hannan-Rissanen: insufficient rows ({len(Y)}); "
            f"reduce orders or increase N"
        )
    beta, *_ = np.linalg.lstsq(X, Y, rcond=None)
    ar = beta[:p] if p else np.empty(0)
    ma = beta[p:] if q else np.empty(0)
    resid = Y - X @ beta
    sigma2 = float(np.mean(resid ** 2))
    return ar, ma, sigma2


def _arma_forecast_short(last_p_y, last_q_e, ar, ma, steps):
    """v0.9.196: out-of-sample ARMA forecast from O(p+q) state.

    Bit-identical to _arma_forecast(y, ar, ma, sigma2, steps) for
    out-of-sample when len(y) >= max(p, q) + p (P53c verified atol=1e-12).

    Requires only:
      last_p_y: last p of y_clean (= yd[valid])
      last_q_e: last q of residuals (from _ar_fit(y_clean, max(p,q)+p))
    """
    p = len(ar)
    q = len(ma)
    y_ext = list(last_p_y)
    e_ext = list(last_q_e)
    if len(y_ext) < p:
        raise ValueError(
            f"_arma_forecast_short: last_p_y len {len(y_ext)} < p={p}")
    if len(e_ext) < q:
        raise ValueError(
            f"_arma_forecast_short: last_q_e len {len(e_ext)} < q={q}")
    fc = np.empty(steps, dtype=np.float64)
    for h in range(steps):
        val = 0.0
        for i in range(p):
            val += ar[i] * y_ext[-i - 1]
        for i in range(q):
            val += ma[i] * e_ext[-i - 1]
        fc[h] = val
        y_ext.append(val)
        e_ext.append(0.0)
    return fc


def _arma_forecast(y, ar, ma, sigma2, steps, in_sample=False):
    """Recursive ARMA forecast using the fitted coefficients."""
    p = len(ar)
    q = len(ma)
    n = len(y)
    if in_sample:
        # one-step-ahead predictions in-sample (best-effort OLS fit)
        out = np.full(n, np.nan, dtype=np.float64)
        # Step 1 residuals from a high-order AR fit as approximate e
        m = max(p, q) + p if (p or q) else 1
        if n > m:
            _, e = _ar_fit(y, m)
        else:
            e = np.full(n, 0.0)
        for t in range(m, n):
            s = 0.0
            for i in range(p):
                if t - i - 1 >= 0 and not np.isnan(y[t - i - 1]):
                    s += ar[i] * y[t - i - 1]
            for i in range(q):
                if t - i - 1 >= 0 and not np.isnan(e[t - i - 1]):
                    s += ma[i] * e[t - i - 1]
            out[t] = s
        return out
    # Out-of-sample recursive forecast
    y_ext = list(y)
    e_ext = [0.0] * n
    # Initialize e_ext via in-sample residuals
    m = max(p, q) + p if (p or q) else 1
    if n > m:
        _, e = _ar_fit(y, m)
        for i, v in enumerate(e):
            if not np.isnan(v):
                e_ext[i] = v
    fc = np.empty(steps, dtype=np.float64)
    for h in range(steps):
        s = 0.0
        for i in range(p):
            s += ar[i] * y_ext[-i - 1]
        for i in range(q):
            s += ma[i] * e_ext[-i - 1]
        fc[h] = s
        y_ext.append(s)
        e_ext.append(0.0)  # MA residual for future = 0 in expectation
    return fc


class SARIMAForecaster(ForecasterBase):
    cadw_function = "SARIMAForecaster"

    """SARIMA(p,d,q)(P,D,Q,s) via CSS Hannan-Rissanen.

    - order=(p,d,q); seasonal_order=(P,D,Q) or None; s=int or None.
    - auto=True and (order is None or seasonal_order is None):
        grid: p,q in 0..2, d in 0..1;
        seasonal (if s not None): P,Q,D in 0..1.
        Select by AIC = n_obs * ln(sigma2) + 2*n_params.
    - auto=False: requires order (and seasonal_order if s set).

    WARNING: AIC can under-difference trending series. On a random
    walk the level-stationary ARMA fit often has lower AIC than the
    integrated (d=1) fit, so auto=True may pick d=0. For clearly
    trending or unit-root series, set order=(p,1,q) explicitly. This
    is a documented limitation of AIC-based selection, not a bug in
    the CSS fit. If a level-stationary fit is chosen on trending
    data, forecasts will mean-revert toward the fitted intercept.
    """

    handles_trend: bool = True
    handles_seasonality: bool = True
    handles_multi_seasonality: bool = False

    DEFAULT_P_GRID = (0, 1, 2)
    DEFAULT_D_GRID = (0, 1)
    DEFAULT_Q_GRID = (0, 1, 2)
    DEFAULT_SP_GRID = (0, 1)
    DEFAULT_SD_GRID = (0, 1)
    DEFAULT_SQ_GRID = (0, 1)

    def __init__(
        self, order=None, seasonal_order=None, s=None, auto=None,
        params: str = "auto", *, output_col: str = "forecast",
    ):
        """SARIMA forecaster (v0.9.195: params dispatch).

        params:
          - "auto" (default): AICc grid over (p,d,q)(P,D,Q). Needs full y
            (O(n) transient). same as legacy auto=True.
          - "manual": single order fit. Window-truncation via max_window
            in fit() (O(W_eff), bounded_by_window).
        auto: bool | None (deprecated; maps to params).
        """
        super().__init__(output_col=output_col)
        if isinstance(order, list):
            order = tuple(order)
        if isinstance(seasonal_order, list):
            seasonal_order = tuple(seasonal_order)
        if isinstance(order, list):
            order = tuple(order)
        if isinstance(seasonal_order, list):
            seasonal_order = tuple(seasonal_order)
        # v0.9.195: back-compat `auto=` -> `params=`.
        if auto is not None:
            import warnings as _w
            _w.warn(
                "SARIMAForecaster: `auto=` is deprecated in v0.9.195; "
                "use params='auto'|'manual'. auto=True -> params='auto', "
                "auto=False -> params='manual'. Removed in v1.0.0.",
                DeprecationWarning, stacklevel=2,
            )
            params = "auto" if auto else "manual"
        if params not in ("auto", "manual"):
            raise ValueError(
                f"SARIMAForecaster: params must be 'auto'|'manual', "
                f"got {params!r}")
        self.order = order
        self.seasonal_order = seasonal_order
        self.s = s
        self.params = params
        self.auto = (params == "auto")  # back-compat introspection
        if order is not None and (not isinstance(order, tuple) or len(order) != 3):
            raise ValueError("order must be a 3-tuple (p,d,q)")
        if seasonal_order is not None and (
            not isinstance(seasonal_order, tuple) or len(seasonal_order) != 3
        ):
            raise ValueError(
                "seasonal_order must be a 3-tuple (P,D,Q)"
            )
        if seasonal_order is not None and s is None:
            raise ValueError(
                "SARIMA: seasonal_order requires s (seasonal period)"
            )
        if s is not None and (not isinstance(s, int) or s < 2):
            raise ValueError(f"SARIMA: s must be int >= 2; got {s}")
        self._fit_info = {}
        # v0.9.195 OOC state (replaces y_raw_ / _y_centered_)
        self._y_centered_recent_ = None
        self._y_mean_ = 0.0
        self.n_train_ = None
        self.target_col_ = None
        self.time_col_ = None
        self._saved_y_ = None
        # v0.9.196: precomputed predict state (O(model))
        self._last_p_y_centered_ = None
        self._last_q_e_ = None
        self._y_levels_ = None
        self._seas_last_ = None

    def fit(self, df, target_col=None, *, target=None, time_col=None, group_col=None,
            save_y=False, max_window: "str | int | None" = "auto",
            strict: bool = False, memory_guard=None):
        """Fit SARIMA (v0.9.195: params dispatch).

        params="auto" (default): AICc grid over (p,d,q)(P,D,Q). Full y
        transient (O(n)); save_y irrelevant.
        params="manual": single order fit. max_window applies:
          - "auto" (default): W_eff from guard via _collect_last_w.
          - int W: W_eff = min(W, n); strict=True -> refuse if W < n.
          - None: full fit (bounded_by_domain fallback; no truncation).
        """
        target_col = target_col if target_col is not None else target
        if target_col is None:
            raise ValueError('SARIMAForecaster.fit: target_col (or target) is required')
        df = _bind_memory_guard(df, memory_guard)
        _check_df(df, target_col, time_col, group_col)
        self.target_col_ = target_col
        self.time_col_ = time_col
        self._clear_approximation()
        if self.params == "auto":
            if save_y:
                raise ValueError(
                    "SARIMAForecaster(params='auto').fit: save_y=True "
                    "is not supported in auto mode (CV delegates to "
                    "best config); use params='manual'.")
            return self._fit_auto(
                df, target_col, time_col=time_col, group_col=group_col)
        return self._fit_manual(
            df, target_col, time_col=time_col, group_col=group_col,
            save_y=save_y, max_window=max_window, strict=strict)

    def _fit_auto(self, df, target_col, *, time_col=None, group_col=None):
        """Auto grid (AICc over (p,d,q)(P,D,Q)); full y transient."""
        _check_df(df, target_col, time_col, group_col)
        y = _extract_series(df, target_col, time_col=time_col)
        if len(y) < 4:
            raise ValueError("SARIMA: need at least 4 observations")
        self.n_train_ = int(y.size)
        y_clean = y[~np.isnan(y)]
        self._y_mean_ = float(y_clean.mean()) if len(y_clean) else 0.0
        self._y_centered_recent_ = y - self._y_mean_
        self._saved_y_ = None
        self._fit(self._y_centered_recent_)
        self._precompute_predict_state()
        self._is_fitted = True
        return self

    def _fit_manual(self, df, target_col, *, time_col=None, group_col=None,
                    save_y=False, max_window: "str | int | None" = "auto", strict=False):
        """Single order fit; window-truncation via _collect_last_w."""
        _check_df(df, target_col, time_col, group_col)
        s = self.s

        # save_y + max_window=int -> semantic conflict
        if save_y and isinstance(max_window, int):
            raise ValueError(
                "SARIMAForecaster.fit: save_y=True incompatible with "
                f"max_window=int({max_window}); use max_window=None.")

        if save_y or max_window is None:
            y = _extract_series(df, target_col, time_col=time_col)
            n_total = int(y.size)
            lost = None
        else:
            mg = getattr(df, "_memory_guard", None)
            if mg is None:
                y = _extract_series(df, target_col, time_col=time_col)
                n_total = int(y.size)
                lost = None
            else:
                # Unit bytes: y + y_centered + yd (each W_eff*f64) + X matrix
                # (W_eff*p*f64, transient inside _ar_fit). Conservative: 4*f64.
                unit_bytes = 4 * 8
                W_max = mg.get_window_size(
                    unit_bytes=unit_bytes, target_fraction=0.25)
                if max_window == "auto":
                    W_eff = W_max
                elif isinstance(max_window, int):
                    if strict and max_window > int(df.count()):
                        from cadw.core.memory_guard import MemoryLimitExceeded
                        raise MemoryLimitExceeded(
                            f"SARIMAForecaster.fit: max_window={max_window} "
                            f"> n_rows; strict=True refuses.",
                            model="SARIMAForecaster",
                            params={"max_window": max_window,
                                    "strict": True},
                        )
                    W_eff = min(int(max_window), W_max)
                else:
                    raise ValueError(
                        f"SARIMAForecaster: max_window must be "
                        f"'auto'|int|None, got "
                        f"{type(max_window).__name__}")
                # Min W_eff for one HR fit: max(p, s*D, q) + 4
                p_, d_, q_ = self.order or (0, 0, 0)
                P_, D_, Q_ = self.seasonal_order or (0, 0, 0)
                p_max = max(p_, P_ * (s or 1), q_, Q_ * (s or 1))
                min_w = max(p_max, (s or 1) * D_ if D_ else 0, 4) + 4
                if W_eff < min_w:
                    from cadw.core.memory_guard import MemoryLimitExceeded
                    raise MemoryLimitExceeded(
                        f"SARIMAForecaster.fit: W_eff={W_eff} < "
                        f"required min {min_w} (p / s*D / q). Increase "
                        f"budget or reduce orders.",
                        model="SARIMAForecaster",
                        params={"order": self.order,
                                "seasonal_order": self.seasonal_order,
                                "s": s},
                    )
                y_used, n_total, lost = _collect_last_w(
                    df, target_col, W_eff, time_col=time_col)
                if lost is not None:
                    from cadw.core.approximation import ApproximationInfo
                    self._record_approximation(ApproximationInfo(
                        type="window_truncated",
                        axis="n",
                        requested=max_window,
                        effective=W_eff,
                        reason=("budget_limit" if max_window == "auto"
                                else "explicit"),
                        lost_range=lost,
                        accuracy_impact=(
                            f"SARIMA(p,d,q)(P,D,Q) fit on last {W_eff} obs"),
                    ))
                y = y_used

        if len(y) < 4:
            raise ValueError("SARIMA: need at least 4 observations")
        self.n_train_ = int(n_total)
        y_clean = y[~np.isnan(y)]
        self._y_mean_ = float(y_clean.mean()) if len(y_clean) else 0.0
        self._y_centered_recent_ = y - self._y_mean_
        self._saved_y_ = y.copy() if save_y else None
        self._fit(self._y_centered_recent_)
        self._precompute_predict_state()
        self._is_fitted = True
        return self

    def _prep(self, y, d, D, s):
        yd = _difference(y, d) if d else y.copy()
        if D and s is not None:
            yd = _seasonal_difference(yd, D, s)
        # drop NaNs from head; keep length bookkeeping
        return yd

    def _fit_one(self, y, p, d, q, P, D, Q, s):
        yd = self._prep(y, d, D, s)
        # Fit regular ARMA on yd.
        try:
            ar, ma, sigma2 = _hannan_rissanen(yd, p + P * (s if s else 0), q + Q * (s if s else 0))
        except Exception as e:
            return None, None, None, f"{type(e).__name__}: {e}"
        # v0.9.25a-fix1: allow sigma2 == 0 (perfect fit is valid —
        # e.g. exactly linear series with d=1,D=1 gives all-zero
        # twice-differenced and sigma2=0). Reject only negative or
        # non-finite. AIC uses log(max(sigma2, 1e-300)) so it stays
        # finite for sigma2=0 (log(0)=-inf produced non-comparable
        # -inf across candidates, even though -inf is a valid "best"
        # signal).
        if sigma2 < 0 or not np.isfinite(sigma2):
            return None, None, None, f"sigma2={sigma2!r}"
        n_valid = int(np.sum(~np.isnan(yd)))
        n_params = p + q + P + Q + 1
        sigma2_safe = max(sigma2, 1e-300)
        aic = n_valid * np.log(sigma2_safe) + 2 * n_params
        return (ar, ma, sigma2, yd), aic, sigma2, None

    def _precompute_predict_state(self):
        """v0.9.196: extract O(model) predict state from _yd / _y_centered_recent_.

        After this, _predict needs only:
          _last_p_y_centered_ (p), _last_q_e_ (q),
          _y_levels_ (d), _seas_last_ (s).
        Releases _yd (transient) and _y_centered_recent_ (unless save_y).
        """
        p = len(self._ar) if self._ar is not None else 0
        q = len(self._ma) if self._ma is not None else 0
        d = self._order_[1]
        D = self._seasonal_order_[1]
        s = self.s

        # last p of y_clean (= yd[valid])
        yd = self._yd
        if yd is None:
            self._last_p_y_centered_ = np.empty(0, dtype=np.float64)
            self._last_q_e_ = np.empty(0, dtype=np.float64)
            self._y_levels_ = np.empty(0, dtype=np.float64)
            self._seas_last_ = np.empty(0, dtype=np.float64)
            return
        valid = ~np.isnan(yd)
        y_clean = yd[valid]
        self._last_p_y_centered_ = (
            y_clean[-p:].copy() if p > 0
            else np.empty(0, dtype=np.float64))

        # last q residuals (from _ar_fit(y_clean, max(p,q)+p))
        if q > 0:
            m_len = max(p, q) + p
            if len(y_clean) > m_len:
                _, e = _ar_fit(y_clean, m_len)
                e_fin = e[~np.isnan(e)]
                self._last_q_e_ = (
                    e_fin[-q:].copy() if len(e_fin) >= q
                    else np.zeros(q, dtype=np.float64))
            else:
                self._last_q_e_ = np.zeros(q, dtype=np.float64)
        else:
            self._last_q_e_ = np.empty(0, dtype=np.float64)

        # y_levels: last centered value at each regular-diff level
        assert self._y_centered_recent_ is not None
        if d > 0:
            levels = []
            ycl = self._y_centered_recent_
            for _ in range(d):
                levels.append(float(ycl[-1]))
                ycl = _difference(ycl, 1)
            self._y_levels_ = np.array(levels, dtype=np.float64)
        else:
            self._y_levels_ = np.empty(0, dtype=np.float64)

        # seas_last: last s of _difference(y_centered, d)
        if D and s:
            ycl = self._y_centered_recent_
            for _ in range(d):
                ycl = _difference(ycl, 1)
            self._seas_last_ = (
                ycl[-s:].copy() if len(ycl) >= s
                else np.zeros(s, dtype=np.float64))
        else:
            self._seas_last_ = np.empty(0, dtype=np.float64)

        # Release O(n) state (unless legacy save_y)
        self._yd = None
        if self._saved_y_ is None:
            self._y_centered_recent_ = None

    def _fit(self, y):
        s = self.s
        if not self.auto or self.order is not None:
            p, d, q = self.order or (0, 0, 0)
            P, D, Q = self.seasonal_order or (0, 0, 0)
            res, aic, sigma2, err = self._fit_one(y, p, d, q, P, D, Q, s)
            if res is None:
                raise ValueError(
                    f"SARIMA fit failed for (p,d,q)(P,D,Q)=({p},{d},{q})"
                    f"({P},{D},{Q}): {err}"
                )
            ar, ma, sigma2_, yd = res
            self._ar = ar
            self._ma = ma
            self._sigma2 = sigma2_
            self._order_ = (p, d, q)
            self._seasonal_order_ = (P, D, Q)
            self._yd = yd
            self._fit_info = {
                "aic": aic,
                "sigma2": sigma2_,
                "order": (p, d, q),
                "seasonal_order": (P, D, Q),
            }
            return
        # auto: grid search
        best = None
        best_aic = np.inf
        best_info = None
        seasonal_grid = (
            [(0, 0, 0)] if s is None
            else [(P, D, Q)
                  for P in self.DEFAULT_SP_GRID
                  for D in self.DEFAULT_SD_GRID
                  for Q in self.DEFAULT_SQ_GRID]
        )
        for p in self.DEFAULT_P_GRID:
            for d in self.DEFAULT_D_GRID:
                for q in self.DEFAULT_Q_GRID:
                    for P, D, Q in seasonal_grid:
                        res, aic, sigma2, err = self._fit_one(
                            y, p, d, q, P, D, Q, s,
                        )
                        if res is None:
                            continue
                        if aic is not None and aic < best_aic:
                            best_aic = aic
                            best = res
                            best_info = {
                                "aic": aic,
                                "sigma2": sigma2,
                                "order": (p, d, q),
                                "seasonal_order": (P, D, Q),
                            }
        if best is None:
            raise ValueError(
                "SARIMA auto: all candidate fits failed; try reducing grid"
            )
        assert best_info is not None
        self._ar, self._ma, self._sigma2, self._yd = best
        self._order_ = best_info["order"]
        self._seasonal_order_ = best_info["seasonal_order"]
        self._fit_info = best_info

    def _formula_extras(self) -> dict:
        return {'s': int(self.s) if self.s is not None else 1}

    def state_nbytes(self):
        """v0.9.196: O(model) honest.

        = (p + q + d + s) * f64 + 256 (+ _saved_y_.nbytes if legacy).
        After _precompute_predict_state: _yd / _y_centered_recent_ released.
        """
        if self._ar is None:
            return 0
        sz = 256
        for attr in ("_last_p_y_centered_", "_last_q_e_",
                     "_y_levels_", "_seas_last_"):
            v = getattr(self, attr, None)
            if v is not None:
                sz += int(v.nbytes)
        if self._saved_y_ is not None:
            sz += int(self._saved_y_.nbytes)
        return int(sz)
    def _predict(self, steps):
        """v0.9.196: O(steps) forecast from precomputed O(model) state."""
        if self._last_p_y_centered_ is None:
            raise RuntimeError("SARIMA: model not fitted")
        fc_diff = _arma_forecast_short(
            self._last_p_y_centered_, self._last_q_e_,
            self._ar, self._ma, steps,
        )
        p, d, q = self._order_
        P, D, Q = self._seasonal_order_
        s = self.s
        if d or D:
            assert self._y_levels_ is not None and self._seas_last_ is not None
            fc = _integrate_back(
                fc_diff, tuple(self._y_levels_), d, D, s,
                self._seas_last_,
            )
        else:
            fc = fc_diff
        return (fc + self._y_mean_).astype(np.float64)
    def predict_in_sample(self, df=None):
        """In-sample prediction (v0.9.196: df required, state O(model)).

        - df given: streaming (OOC) — recompute on df via _extract_series.
        - df=None + save_y=True (legacy): uses _saved_y_.
        - df=None otherwise: TypeError (OOC default; no persistent
          full y since v0.9.196).
        - d>0 or D>0: all-NaN (documented limitation; THF falls back
          to OLS).
        """
        if not self._is_fitted:
            raise RuntimeError(
                f"{type(self).__name__}.predict_in_sample called before fit")
        assert self.n_train_ is not None
        n_out = int(self.n_train_)
        p, d, q = self._order_
        P, D, Q = self._seasonal_order_
        if d or D:
            return np.full(n_out, np.nan)

        if df is not None:
            y = _extract_series(df, self.target_col_,
                                 time_col=self.time_col_)
            return self._predict_in_sample_from(
                y - self._y_mean_, n_out)
        if self._saved_y_ is not None:
            return self._predict_in_sample_from(
                self._saved_y_ - self._y_mean_, n_out)
        raise TypeError(
            f"{type(self).__name__}.predict_in_sample: df is required "
            f"(OOC default since v0.9.196 — state O(model)). Use "
            f"fit(..., save_y=True) for legacy no-df calls.")

    def _predict_in_sample_from(self, y_centered, n_out):
        """Compute in-sample preds on given centered y; returns len=n_out.

        NaN padding at head if len(y_centered) < n_out (manual mode
        W_eff < n_train).
        """
        p, d, q = self._order_
        P, D, Q = self._seasonal_order_
        n_recent = len(y_centered)
        yd = self._prep(y_centered, d, D, self.s)
        valid = ~np.isnan(yd)
        if not valid.any():
            return np.full(n_out, np.nan)
        y_clean = yd[valid]
        fc_diff = _arma_forecast(
            y_clean, self._ar, self._ma, self._sigma2, 0, in_sample=True,
        )
        out = np.full(n_out, np.nan, dtype=np.float64)
        if len(fc_diff) == n_recent:
            offset = n_out - n_recent
            out[offset:] = fc_diff + self._y_mean_
        return out




def _register_sarima_forecaster() -> None:
    try:
        from cadw.pipeline import register_step_type
        register_step_type(SARIMAForecaster.__name__, SARIMAForecaster)
    except Exception:
        pass

_register_sarima_forecaster()
