"""Gaussian Process time-series forecaster with irregular timestamps and analytic credible intervals."""
from __future__ import annotations

from typing import Optional

import numpy as np
import pyarrow as pa
from scipy.linalg import cho_factor, cho_solve

from cadw.ts.forecaster_base import ForecasterBase, _BATCH, _bind_memory_guard, _check, _check_df, _extract_series

class GaussianProcessForecaster(ForecasterBase):
    """Gaussian Process forecaster (Rasmussen & Williams 2006) supporting irregular time grids and intervals."""

    cadw_function = "GaussianProcessForecaster"
    handles_trend = True
    handles_seasonality = True

    def __init__(
        self,
        kernel: str = "rbf+periodic",
        *,
        length_scale: float = 5.0,
        period: float = 12.0,
        periodic_length_scale: float = 1.0,
        noise_level: float = 1e-2,
        n_restarts: int = 0,
        output_col: str = "forecast",
    ) -> None:
        super().__init__(output_col=output_col)
        kname = str(kernel).strip().lower()
        if kname not in ("rbf", "matern32", "periodic", "rbf+periodic"):
            raise ValueError(f"GaussianProcessForecaster: unknown kernel {kernel!r}")
        self.kernel = kname
        self.length_scale = float(length_scale)
        self.period = float(period)
        self.periodic_length_scale = float(periodic_length_scale)
        self.noise_level = float(noise_level)
        self.n_restarts = int(n_restarts)
        self.t_train_: Optional[np.ndarray] = None
        self.y_mean_: float = 0.0
        self.y_std_: float = 1.0
        self.dt_default_: float = 1.0
        self.L_: Optional[np.ndarray] = None
        self.alpha_: Optional[np.ndarray] = None

    def _cov_matrix(self, t1: np.ndarray, t2: np.ndarray) -> np.ndarray:
        d = np.abs(t1[:, None] - t2[None, :])
        l_tr = max(self.length_scale, 1e-6)
        if self.kernel == "rbf":
            return np.exp(-0.5 * (d / l_tr) ** 2)
        if self.kernel == "matern32":
            r = (np.sqrt(3.0) * d) / l_tr
            return (1.0 + r) * np.exp(-r)
        p = max(self.period, 1e-6)
        l_p = max(self.periodic_length_scale, 1e-6)
        k_per = np.exp(-2.0 * (np.sin(np.pi * d / p) ** 2) / (l_p ** 2))
        if self.kernel == "periodic":
            return k_per
        return np.exp(-0.5 * (d / l_tr) ** 2) + k_per

    @staticmethod
    def _extract_time_axis(df, time_col: Optional[str], n_expected: int) -> np.ndarray:
        if time_col is None or time_col not in df._columns:
            return np.arange(n_expected, dtype=np.float64)
        vals: list[float] = []
        for batch in df.select([time_col])._iter_arrow_batches(batch_size=_BATCH):
            _check(getattr(df, "_memory_guard", None), batch, "gp.extract_time", 2.0)
            col = batch.column(time_col)
            if pa.types.is_timestamp(col.type):
                col = col.cast(pa.int64())
            arr = col.to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
            vals.extend(arr.tolist())
        t = np.asarray(vals[:n_expected], dtype=np.float64)
        if t.size >= 2:
            diffs = np.diff(t)
            med = float(np.median(diffs[diffs > 0])) if np.any(diffs > 0) else 1.0
            if med > 0:
                t = (t - t[0]) / med
        return t

    def fit(self, df, target_col=None, *, target=None, time_col=None, group_col=None, memory_guard=None, **kwargs):
        if isinstance(df, np.ndarray):
            y = np.asarray(df, dtype=np.float64).ravel()
            t = np.arange(y.size, dtype=np.float64)
        else:
            target_col = target_col if target_col is not None else target
            if target_col is None:
                raise ValueError("GaussianProcessForecaster.fit: target_col (or target) is required")
            df = _bind_memory_guard(df, memory_guard)
            _check_df(df, target_col, time_col, group_col)
            if time_col is not None:
                keys = ([group_col] if group_col is not None else []) + [time_col]
                df = df.sort_values(keys)
            y = _extract_series(df, target_col, time_col=None, group_col=group_col)
            t = self._extract_time_axis(df, time_col, y.size)

        n = y.size
        if n < 3:
            raise ValueError("GaussianProcessForecaster: need at least 3 observations")
        mg = memory_guard if memory_guard is not None else (None if isinstance(df, np.ndarray) else getattr(df, "_memory_guard", None))
        if mg is not None:
            mg.check_state(n * n * 8 * 2 + 4096, name="GaussianProcessForecaster.gram")

        self.y_mean_ = float(np.mean(y))
        sd = float(np.std(y))
        self.y_std_ = sd if sd > 1e-12 else 1.0
        y_norm = (y - self.y_mean_) / self.y_std_

        diffs = np.diff(t)
        self.dt_default_ = float(np.median(diffs[diffs > 0])) if np.any(diffs > 0) else 1.0
        self.t_train_ = t.copy()

        K = self._cov_matrix(t, t)
        K[np.diag_indices(n)] += max(self.noise_level, 1e-8)
        c, lower = cho_factor(K, lower=True)
        self.L_ = c
        self.alpha_ = cho_solve((c, lower), y_norm)
        self.y_ = y
        self._is_fitted = True
        return self

    def predict_mean_std(self, steps: int, *, future_times: Optional[np.ndarray] = None) -> tuple[np.ndarray, np.ndarray]:
        assert self.t_train_ is not None and self.L_ is not None and self.alpha_ is not None
        if future_times is not None:
            t_star = np.asarray(future_times, dtype=np.float64).ravel()
        else:
            t_star = self.t_train_[-1] + np.arange(1, steps + 1, dtype=np.float64) * self.dt_default_
        k_star = self._cov_matrix(self.t_train_, t_star)
        mu_norm = k_star.T @ self.alpha_
        v = np.linalg.solve(np.tril(self.L_), k_star)
        k_ss = np.diag(self._cov_matrix(t_star, t_star)) + max(self.noise_level, 1e-8)
        var_norm = np.maximum(k_ss - np.sum(v * v, axis=0), 1e-12)
        mu = mu_norm * self.y_std_ + self.y_mean_
        std = np.sqrt(var_norm) * self.y_std_
        return mu, std

    def predict_interval(self, steps: int, *, alpha: float = 0.1, future_times: Optional[np.ndarray] = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        from scipy.stats import norm
        mu, std = self.predict_mean_std(steps, future_times=future_times)
        z = float(norm.ppf(1.0 - alpha / 2.0))
        return mu, mu - z * std, mu + z * std

    def _predict(self, steps: int) -> np.ndarray:
        mu, _ = self.predict_mean_std(steps)
        return mu

    def _predict_in_sample(self) -> np.ndarray:
        assert self.t_train_ is not None
        mu, _ = self.predict_mean_std(self.t_train_.size, future_times=self.t_train_)
        return mu

    def state_nbytes(self) -> int:
        if self.L_ is None or self.t_train_ is None:
            return 0
        return int(self.L_.nbytes + self.t_train_.nbytes + (self.alpha_.nbytes if self.alpha_ is not None else 0) + 256)

def _register_gp() -> None:
    try:
        from cadw.pipeline import register_step_type
        register_step_type(GaussianProcessForecaster.__name__, GaussianProcessForecaster)
    except Exception:
        pass

_register_gp()
__all__ = ["GaussianProcessForecaster"]
