"""CADWBoostForecaster — time-series forecaster built on CADWBoost (Model step)."""
from __future__ import annotations

from cadw.ts.forecaster_base import TabularForecasterBase

from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from cadw.ml._cadwboost.model import CADWBoost

import numpy as np

from cadw.ts.forecaster_base import ForecasterBase, _bind_memory_guard, _check_df, _extract_series


def _make_lag_features(series: np.ndarray, lags: tuple[int, ...]) -> np.ndarray:
    """Given 1D series, build (n - max_lag, len(lags)) lag features."""
    n = len(series)
    max_lag = max(lags)
    n_out = n - max_lag
    if n_out <= 0:
        raise ValueError(f"series too short ({n}) for max lag {max_lag}")
    X = np.empty((n_out, len(lags)))
    for j, lag in enumerate(lags):
        X[:, j] = series[max_lag - lag : max_lag - lag + n_out]
    return X


def _make_y_direct(series: np.ndarray, lags: tuple[int, ...], horizon: int):
    """For direct strategy: X = lag features, y = series[t + horizon]."""
    n = len(series)
    max_lag = max(lags)
    n_out = n - max_lag - horizon + 1
    if n_out <= 0:
        raise ValueError(
            f"series too short ({n}) for max_lag={max_lag} + horizon={horizon}"
        )
    X = np.empty((n_out, len(lags)))
    for j, lag in enumerate(lags):
        X[:, j] = series[max_lag - lag : max_lag - lag + n_out]
    y = series[max_lag + horizon - 1 : max_lag + horizon - 1 + n_out]
    return X, y


class CADWBoostForecaster(TabularForecasterBase):
    """CADWBoost-based forecaster inheriting from ForecasterBase(Model).

    Supports both:
      - Classic 1D array calls: fit(series_1d, horizon=...) / predict(horizon: int)
      - CadwDataFrame & Pipeline calls: fit(df, target_col=..., target=..., memory_guard=...) / predict(df)
    """

    cadw_function = "CADWBoostForecaster"

    def __init__(
        self,
        lags: tuple | list = (1, 2, 3, 7),
        mode: str = "recursive",
        n_estimators: int = 100,
        max_depth: int = 4,
        learning_rate: float = 0.1,
        random_state: int = 0,
        feature_steps=None,
        target_transform=None,
        rolling_windows=None,
        *,
        output_col: str = "forecast",
        **boost_kwargs,
    ):
        super().__init__(feature_steps=feature_steps, target_transform=target_transform, rolling_windows=rolling_windows, output_col=output_col)
        if mode not in ("recursive", "direct"):
            raise ValueError(f"mode must be 'recursive'|'direct'; got {mode!r}")
        self.lags = tuple(int(l) for l in lags)
        self.mode = mode
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.random_state = random_state
        self.boost_kwargs = boost_kwargs
        self.series_: Optional[np.ndarray] = None
        self.model_: Optional[CADWBoost] = None
        self.models_: Optional[list[CADWBoost]] = None
        self.max_horizon_: int = 0
        self._active_future_exog: Optional[np.ndarray] = None
        self._exog_cols: list[str] = []
        self._last_exog: Optional[np.ndarray] = None
        self._fit_exog_mat: Optional[np.ndarray] = None

    @property
    def fitted_(self) -> bool:
        return self._fitted_

    @fitted_.setter
    def fitted_(self, value: bool) -> None:
        self._fitted_ = bool(value)

    def fit(
        self,
        df_or_series,
        target_col: Optional[str] = None,
        *,
        target: Optional[str] = None,
        time_col: Optional[str] = None,
        group_col: Optional[str] = None,
        horizon: int = 1,
        memory_guard=None,
    ):
        """Fit on either CadwDataFrame (with target_col/target) or 1D array-like."""
        from cadw.ml._cadwboost.model import CADWBoost
        col = target_col if target_col is not None else target
        if col is not None or hasattr(df_or_series, "_dataset") or hasattr(df_or_series, "_columns"):
            if col is None:
                raise ValueError("CADWBoostForecaster.fit: target_col (or target) is required for DataFrame")
            df = _bind_memory_guard(df_or_series, memory_guard)
            _check_df(df, col, time_col, group_col)
            series = _extract_series(df, col, time_col=time_col)
        else:
            if memory_guard is not None:
                memory_guard.check_state(512, name="CADWBoostForecaster.state")
            series = np.asarray(df_or_series, dtype=np.float64).ravel()

        self.series_ = series.copy()

        if self.mode == "recursive":
            X = _make_lag_features(series, self.lags)
            idx_arr = np.arange(max(self.lags), len(series))
            roll_mat = self._compute_rolling_matrix(series, idx_arr)
            if roll_mat is not None:
                X = np.column_stack([X, roll_mat])
            if self._exog_cols and self._fit_exog_mat is not None:
                X = np.column_stack([X, self._fit_exog_mat[-X.shape[0]:]])
            y = series[max(self.lags) :]
            self.model_ = CADWBoost(
                n_estimators=self.n_estimators,
                max_depth=self.max_depth,
                learning_rate=self.learning_rate,
                loss="mse",
                random_state=self.random_state,
                **self.boost_kwargs,
            )
            self.model_.fit(X, y)
            self.models_ = None
        else:
            if horizon < 1:
                raise ValueError(f"horizon must be >=1; got {horizon}")
            self.max_horizon_ = int(horizon)
            from cadw.ml._cadwboost.model import CADWBoost
            self.models_ = []
            for h in range(1, horizon + 1):
                X, y = _make_y_direct(series, self.lags, h)
                if self._exog_cols and self._fit_exog_mat is not None:
                    X = np.column_stack([X, self._fit_exog_mat[-X.shape[0]:]])
                m = CADWBoost(
                    n_estimators=self.n_estimators,
                    max_depth=self.max_depth,
                    learning_rate=self.learning_rate,
                    loss="mse",
                    random_state=self.random_state + h,
                    **self.boost_kwargs,
                )
                m.fit(X, y)
                self.models_.append(m)
            self.model_ = None

        self._fitted_ = True
        return self

    def _predict(self, steps: int) -> np.ndarray:
        if self.mode == "direct" and steps > self.max_horizon_:
            raise ValueError(
                f"direct mode fitted for horizon {self.max_horizon_}, cannot predict {steps}"
            )
        assert self.series_ is not None
        if self.mode == "direct":
            assert self.models_ is not None and self.series_ is not None
            h = min(steps, self.max_horizon_)
            n_ex = len(self._last_exog) if (self._exog_cols and self._last_exog is not None) else 0
            X_last = np.empty((1, len(self.lags) + n_ex))
            for j, lag in enumerate(self.lags):
                X_last[0, j] = self.series_[-lag]
            if n_ex > 0 and self._last_exog is not None:
                X_last[0, len(self.lags) :] = self._last_exog
            m = self.models_[h - 1]
            return np.array([np.asarray(m.predict(X_last))[0]], dtype=np.float64)

        assert self.model_ is not None
        series = list(self.series_)
        preds = []
        for h in range(steps):
            roll_step = self._compute_rolling_step(series)
            n_roll = len(roll_step) if roll_step is not None else 0
            ex_vec = self._active_future_exog[h] if self._active_future_exog is not None else self._last_exog
            n_ex = len(ex_vec) if (self._exog_cols and ex_vec is not None) else 0
            n_lags = len(self.lags)
            X = np.empty((1, n_lags + n_roll + n_ex))
            for j, lag in enumerate(self.lags):
                X[0, j] = series[-lag]
            if roll_step is not None and n_roll > 0:
                X[0, n_lags : n_lags + n_roll] = roll_step
            if n_ex > 0 and ex_vec is not None:
                X[0, n_lags + n_roll :] = ex_vec
            p = float(np.asarray(self.model_.predict(X))[0])
            preds.append(p)
            series.append(p)
        return np.array(preds, dtype=np.float64)

    def predict(self, steps=1, *, horizon=None, future_df=None):
        if steps is None and horizon is not None:
            steps = horizon
        n_s = int(horizon) if horizon is not None else (int(steps) if isinstance(steps, int) else int(steps.count()))
        self._active_future_exog = self._prepare_future_exog(future_df, n_s, self._exog_cols)
        try:
            return super().predict(steps, horizon=horizon)
        finally:
            self._active_future_exog = None

    def state_nbytes(self) -> int:
        s_bytes = int(self.series_.nbytes) if self.series_ is not None else 0
        if self.model_ is not None:
            return s_bytes + int(self.model_.state_nbytes())
        if self.models_ is not None:
            return s_bytes + sum(int(m.state_nbytes()) for m in self.models_)
        return s_bytes

    def _get_state(self) -> dict:
        from cadw.ml._cadwboost._serialize import model_to_dict
        if not self._fitted_:
            return {}
        return {
            "_fitted_": True,
            "series_": self.series_.tolist() if self.series_ is not None else None,
            "max_horizon_": int(self.max_horizon_),
            "model_": model_to_dict(self.model_) if self.model_ is not None else None,
            "models_": [model_to_dict(m) for m in self.models_] if self.models_ is not None else None,
            "_tabular": self._tabular_state_to_dict(),
        }

    def _set_state(self, state: dict) -> None:
        from cadw.ml._cadwboost.model import CADWBoost
        from cadw.ml._cadwboost._serialize import dict_to_model
        if not state:
            return
        s_list = state.get("series_")
        self.series_ = np.asarray(s_list, dtype=np.float64) if s_list is not None else None
        self.max_horizon_ = int(state.get("max_horizon_", 0))
        m_dict = state.get("model_")
        self.model_ = dict_to_model(m_dict, CADWBoost) if m_dict is not None else None
        ms_list = state.get("models_")
        self.models_ = [dict_to_model(d, CADWBoost) for d in ms_list] if ms_list is not None else None
        if "_tabular" in state:
            self._tabular_state_from_dict(state["_tabular"])
        self._fitted_ = bool(state.get("_fitted_", True))


def fit_forecaster(
    series,
    *,
    horizon: int = 1,
    lags=(1, 2, 3, 7),
    mode: str = "recursive",
    **kwargs,
):
    """Convenience: fit and return CADWBoostForecaster."""
    f = CADWBoostForecaster(lags=lags, mode=mode, **kwargs)
    f.fit(series, horizon=horizon)
    return f


def _register_cadwboost_forecaster() -> None:
    try:
        from cadw.pipeline import register_step_type
        register_step_type(CADWBoostForecaster.__name__, CADWBoostForecaster)
    except Exception:
        pass


_register_cadwboost_forecaster()
