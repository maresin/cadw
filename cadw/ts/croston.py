"""Intermittent demand forecasters: Croston (1972), SBA (Syntetos-Boylan 2005), and TSB (2011)."""
from __future__ import annotations

from typing import Optional

import numpy as np

from cadw.ts.forecaster_base import ForecasterBase, _bind_memory_guard, _check_df, _iter_target_batches

class CrostonForecaster(ForecasterBase):
    """Out-of-core O(1)-state forecaster for intermittent/sparse demand series."""

    cadw_function = "CrostonForecaster"
    handles_trend = False
    handles_seasonality = False

    def __init__(
        self,
        alpha: float = 0.1,
        *,
        beta: Optional[float] = None,
        variant: str = "sba",
        output_col: str = "forecast",
    ) -> None:
        super().__init__(output_col=output_col)
        if not (0.0 < float(alpha) <= 1.0):
            raise ValueError(f"CrostonForecaster: alpha must be in (0, 1]; got {alpha}")
        v = str(variant).strip().lower()
        if v not in ("croston", "sba", "tsb"):
            raise ValueError(f"CrostonForecaster: variant must be 'croston'|'sba'|'tsb'; got {variant!r}")
        self.alpha = float(alpha)
        self.beta = float(beta) if beta is not None else float(alpha)
        if not (0.0 < self.beta <= 1.0):
            raise ValueError(f"CrostonForecaster: beta must be in (0, 1]; got {beta}")
        self.variant = v
        self.z_: float = 0.0
        self.p_: float = 1.0
        self.rate_: float = 0.0
        self.y_: Optional[np.ndarray] = None

    def fit(self, df, target_col=None, *, target=None, time_col=None, group_col=None, memory_guard=None, **kwargs):
        if isinstance(df, np.ndarray):
            batches = [np.asarray(df, dtype=np.float64).ravel()]
            mg = memory_guard
        else:
            target_col = target_col if target_col is not None else target
            if target_col is None:
                raise ValueError("CrostonForecaster.fit: target_col (or target) is required")
            df = _bind_memory_guard(df, memory_guard)
            _check_df(df, target_col, time_col, group_col)
            mg = getattr(df, "_memory_guard", None)
            batches = _iter_target_batches(df, target_col, time_col=time_col, group_col=group_col)

        if mg is not None:
            mg.check_state(256, name="CrostonForecaster.state")

        a, b = self.alpha, self.beta
        n_seen = 0
        started = False
        z = 0.0
        p = 1.0
        prob = 0.0
        q = 1.0
        tail_buf: list[float] = []

        for chunk in batches:
            for val in chunk:
                yv = float(val)
                if not np.isfinite(yv):
                    continue
                n_seen += 1
                tail_buf.append(yv)
                if len(tail_buf) > 64:
                    tail_buf.pop(0)
                if not started:
                    if yv > 0.0:
                        started = True
                        z = yv
                        p = float(n_seen)
                        prob = 1.0 / float(n_seen)
                        q = 1.0
                else:
                    if self.variant == "tsb":
                        if yv > 0.0:
                            z = a * yv + (1.0 - a) * z
                            prob = b * 1.0 + (1.0 - b) * prob
                        else:
                            prob = (1.0 - b) * prob
                    else:
                        if yv > 0.0:
                            z = a * yv + (1.0 - a) * z
                            p = b * q + (1.0 - b) * p
                            q = 1.0
                        else:
                            q += 1.0

        if n_seen < 2:
            raise ValueError("CrostonForecaster: need at least 2 observations")
        if not started:
            self.z_ = 0.0
            self.p_ = 1.0
            self.rate_ = 0.0
        elif self.variant == "tsb":
            self.z_ = z
            self.p_ = 1.0 / max(prob, 1e-12)
            self.rate_ = prob * z
        else:
            self.z_ = z
            self.p_ = max(p, 1e-12)
            factor = (1.0 - b / 2.0) if self.variant == "sba" else 1.0
            self.rate_ = factor * (self.z_ / self.p_)

        self.y_ = np.asarray(tail_buf, dtype=np.float64)
        self._is_fitted = True
        return self

    def _predict(self, steps: int) -> np.ndarray:
        return np.full(steps, float(self.rate_), dtype=np.float64)

    def _predict_in_sample(self) -> np.ndarray:
        assert self.y_ is not None
        return np.full(self.y_.size, float(self.rate_), dtype=np.float64)

    def state_nbytes(self) -> int:
        return 256 if getattr(self, "_is_fitted", False) else 0


    def _get_state(self) -> dict:
        state = super()._get_state()
        if not state:
            return state
        state.update({
            "z_": float(self.z_),
            "p_": float(self.p_),
            "rate_": float(self.rate_),
            "y_": self.y_.tolist() if self.y_ is not None else None,
        })
        return state

    def _set_state(self, state: dict) -> None:
        super()._set_state(state)
        if not state:
            return
        self.z_ = float(state.get("z_", 0.0))
        self.p_ = float(state.get("p_", 1.0))
        self.rate_ = float(state.get("rate_", 0.0))
        yl = state.get("y_")
        self.y_ = np.asarray(yl, dtype=np.float64) if yl is not None else None

def _register_croston() -> None:
    try:
        from cadw.pipeline import register_step_type
        register_step_type(CrostonForecaster.__name__, CrostonForecaster)
    except Exception:
        pass

_register_croston()
__all__ = ["CrostonForecaster"]
