"""Naive time-series baseline forecaster (Pattern C — Model step)."""
from __future__ import annotations

from typing import Optional

import numpy as np

from .forecaster_base import ForecasterBase, _check_df, _extract_series, _iter_target_batches


class NaiveForecaster(ForecasterBase):
    """Naive baselines (Pattern C — Model step).

    strategies:
      'last'      - y_{T+h} = y_T
      'seasonal'  - y_{T+h} = y_{T+h - s} (s=period; s required)
      'drift'     - y_{T+h} = y_T + h * mean(diff(y))

    RAM: O(period) persistent state; streaming fit over batches.
    """

    _layer = "batch"
    is_barrier = True
    cadw_function = "NaiveForecaster"

    def __init__(
        self,
        strategy: str = "last",
        period: Optional[int] = None,
        *,
        output_col: str = "forecast",
    ):
        super().__init__(output_col=output_col)
        if strategy not in ("last", "seasonal", "drift"):
            raise ValueError(
                f"NaiveForecaster: strategy must be 'last', "
                f"'seasonal', or 'drift'; got {strategy!r}"
            )
        if strategy == "seasonal":
            if period is None or int(period) < 1:
                raise ValueError(
                    "NaiveForecaster: strategy='seasonal' requires "
                    "period >= 1"
                )
        self.strategy = strategy
        self.period = int(period) if period is not None else None
        self.last_k_: Optional[np.ndarray] = None
        self.drift_mean_: Optional[float] = None
        self._saved_y_: Optional[np.ndarray] = None
        self.target_col_: Optional[str] = None
        self.time_col_: Optional[str] = None

    def _formula_extras(self) -> dict:
        return {"period": self.period if self.period is not None else 1}

    def fit(
        self,
        df,
        target_col: Optional[str] = None,
        *,
        target: Optional[str] = None,
        time_col: Optional[str] = None,
        group_col: Optional[str] = None,
        save_y: bool = False,
        memory_guard=None,
    ):
        """Fit Naive baseline (streaming O(batch + period) RAM)."""
        col = target_col if target_col is not None else target
        if col is None:
            raise ValueError("NaiveForecaster.fit: target_col (or target) is required")
        _check_df(df, col, time_col, group_col)
        self.target_col_ = col
        self.time_col_ = time_col

        s = self.period if self.strategy == "seasonal" else 1
        assert s is not None

        mg = memory_guard if memory_guard is not None else getattr(df, "_memory_guard", None)
        if mg is not None:
            mg.check_state(s * 8 + 256, name="NaiveForecaster.state")

        tail_buf: list[float] = []
        n_total = 0
        diff_sum = 0.0
        diff_count = 0
        prev_val: Optional[float] = None
        saved_parts: Optional[list[np.ndarray]] = [] if save_y else None

        for arr in _iter_target_batches(
            df, col, time_col=time_col, batch_size=None
        ):
            if arr.size == 0:
                continue
            if mg is not None:
                mg.check_batch(arr, name="NaiveForecaster.batch", extra_factor=3.5)
            if prev_val is not None and not (
                np.isnan(prev_val) or np.isnan(arr[0])
            ):
                diff_sum += float(arr[0]) - prev_val
                diff_count += 1
            if arr.size > 1:
                diffs = np.diff(arr)
                mask = ~np.isnan(diffs)
                diff_sum += float(np.sum(diffs[mask]))
                diff_count += int(mask.sum())
            prev_val = float(arr[-1])
            if arr.size >= s:
                tail_buf = arr[-s:].tolist()
            else:
                tail_buf.extend(arr.tolist())
                if len(tail_buf) > s:
                    tail_buf = tail_buf[-s:]
            n_total += arr.size
            if saved_parts is not None:
                saved_parts.append(arr)
        if n_total < 2:
            raise ValueError(
                "NaiveForecaster: need at least 2 observations to fit"
            )

        last_k_arr = np.array(tail_buf, dtype=np.float64)

        if self.strategy == "last":
            self.last_k_ = last_k_arr[-1:].copy()
            self.drift_mean_ = None
        elif self.strategy == "seasonal":
            if n_total < s:
                raise ValueError(
                    f"NaiveForecaster seasonal: need len(y) >= period; "
                    f"len(y)={n_total}, s={s}"
                )
            self.last_k_ = last_k_arr.copy()
            self.drift_mean_ = None
        else:
            self.last_k_ = last_k_arr[-1:].copy()
            self.drift_mean_ = (
                diff_sum / diff_count if diff_count > 0 else 0.0
            )

        self._saved_y_ = (
            np.concatenate(saved_parts)
            if saved_parts
            else None
        )
        self._fitted_ = True
        return self

    def state_nbytes(self) -> int:
        if not self._fitted_:
            return 0
        k = int(self.last_k_.nbytes) if self.last_k_ is not None else 0
        ys = int(self._saved_y_.nbytes) if self._saved_y_ is not None else 0
        return int(k + ys + 256)

    def _predict(self, steps: int) -> np.ndarray:
        assert self.last_k_ is not None
        if self.strategy == "last":
            return np.full(steps, self.last_k_[0], dtype=np.float64)
        if self.strategy == "seasonal":
            assert self.period is not None
            s = self.period
            out = np.empty(steps, dtype=np.float64)
            for h in range(steps):
                out[h] = self.last_k_[h % s]
            return out
        drift = self.drift_mean_ if self.drift_mean_ is not None else 0.0
        return self.last_k_[0] + drift * np.arange(1, steps + 1, dtype=np.float64)

    def predict_in_sample(self, df=None) -> np.ndarray:
        self._ensure_ready_for("predict_in_sample")
        if df is not None:
            assert self.target_col_ is not None
            y = _extract_series(df, self.target_col_, time_col=self.time_col_)
            return self._predict_in_sample_from_y(y)
        if self._saved_y_ is not None:
            return self._predict_in_sample_from_y(self._saved_y_)
        raise TypeError(
            f"{type(self).__name__}.predict_in_sample: df is required "
            f"(OOC default since v0.9.182). Use fit(..., save_y=True) for "
            f"legacy no-df calls (adds O(n) persistent state)."
        )

    def _predict_in_sample_from_y(self, y: np.ndarray) -> np.ndarray:
        T = len(y)
        out = np.full(T, np.nan, dtype=np.float64)
        if self.strategy == "last":
            out[1:] = y[:-1]
        elif self.strategy == "seasonal":
            assert self.period is not None
            s = self.period
            if T > s:
                out[s:] = y[:-s]
        else:
            diffs = np.diff(y)
            diffs = diffs[~np.isnan(diffs)]
            drift = float(diffs.mean()) if len(diffs) else 0.0
            out[1:] = y[:-1] + drift
        return out


def _register_naive_forecaster() -> None:
    try:
        from cadw.pipeline import register_step_type
    except Exception:
        return
    try:
        register_step_type(NaiveForecaster.__name__, NaiveForecaster)
    except Exception:
        pass


_register_naive_forecaster()
