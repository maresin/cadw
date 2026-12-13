"""Zero-shot pretrained foundation forecasters wrapping Amazon Chronos-Bolt & Chronos-2."""
from __future__ import annotations

import importlib
from typing import Any, Optional

import numpy as np

from cadw.ts.forecaster_base import ForecasterBase, _bind_memory_guard, _check_df, _extract_series

class ChronosForecaster(ForecasterBase):
    """Tier-3 zero-shot wrapper for Amazon Chronos-Bolt and Chronos-2 models."""

    cadw_function = "ChronosForecaster"
    handles_trend = True
    handles_seasonality = True

    _MODEL_SIZES_BYTES = {
        "amazon/chronos-bolt-tiny": 36_000_000,
        "amazon/chronos-bolt-mini": 88_000_000,
        "amazon/chronos-2-small": 115_000_000,
    }

    def __init__(
        self,
        model_id: str = "amazon/chronos-bolt-mini",
        *,
        context_length: int = 512,
        device_map: str = "cpu",
        quantile_levels: tuple[float, ...] = (0.1, 0.5, 0.9),
        pipeline: Optional[Any] = None,
        output_col: str = "forecast",
    ) -> None:
        super().__init__(output_col=output_col)
        self.model_id = str(model_id)
        self.context_length = int(context_length)
        self.device_map = str(device_map)
        self.quantile_levels = tuple(float(q) for q in quantile_levels)
        self._pipeline = pipeline
        self.context_: Optional[np.ndarray] = None

    def _get_pipeline(self) -> Any:
        if self._pipeline is not None:
            return self._pipeline
        try:
            chronos_mod = importlib.import_module("chronos")
            pipeline_cls = getattr(chronos_mod, "BaseChronosPipeline")
        except Exception as exc:
            raise ImportError(
                f"{type(self).__name__} requires optional 'chronos-forecasting' and 'torch' packages. "
                "Install via `pip install chronos-forecasting torch` or pass a prebuilt `pipeline=...`."
            ) from exc
        self._pipeline = pipeline_cls.from_pretrained(self.model_id, device_map=self.device_map)
        return self._pipeline

    def fit(self, df, target_col=None, *, target=None, time_col=None, group_col=None, memory_guard=None, **kwargs):
        if isinstance(df, np.ndarray):
            y = np.asarray(df, dtype=np.float64).ravel()
            mg = memory_guard
        else:
            target_col = target_col if target_col is not None else target
            if target_col is None:
                raise ValueError(f"{type(self).__name__}.fit: target_col (or target) is required")
            df = _bind_memory_guard(df, memory_guard)
            _check_df(df, target_col, time_col, group_col)
            mg = getattr(df, "_memory_guard", None)
            y = _extract_series(df, target_col, time_col=time_col, group_col=group_col)

        y = y[np.isfinite(y)]
        if y.size < 2:
            raise ValueError(f"{type(self).__name__}: need at least 2 finite observations")
        if mg is not None:
            mg.check_state(min(y.size, self.context_length) * 8 + 4096, name=f"{type(self).__name__}.context")

        self.context_ = y[-self.context_length :].copy()
        self.y_ = self.context_
        self._is_fitted = True
        return self

    def predict_quantiles(self, steps: int, *, quantiles: Optional[tuple[float, ...] | list[float]] = None) -> dict[float, np.ndarray]:
        assert self.context_ is not None
        pipe = self._get_pipeline()
        q_levels = tuple(float(q) for q in (quantiles if quantiles is not None else self.quantile_levels))
        try:
            torch_mod = importlib.import_module("torch")
            ctx = torch_mod.tensor(self.context_, dtype=torch_mod.float32)
        except Exception:
            ctx = self.context_.astype(np.float32)

        raw = pipe.predict(context=ctx, prediction_length=int(steps))
        arr = raw.detach().cpu().numpy() if hasattr(raw, "detach") else np.asarray(raw, dtype=np.float64)
        # Expected Chronos-Bolt shape: (1, num_quantiles, steps) or (num_quantiles, steps) or (1, steps)
        if arr.ndim == 3:
            arr = arr[0]
        if arr.ndim == 1:
            return {q: arr[:steps].astype(np.float64) for q in q_levels}

        n_q = arr.shape[0]
        out: dict[float, np.ndarray] = {}
        for q in q_levels:
            idx = int(np.clip(round(q * (n_q - 1)), 0, n_q - 1))
            out[q] = arr[idx, :steps].astype(np.float64)
        return out

    def prediction_interval(self, steps: int, *, level: float = 0.8) -> tuple[np.ndarray, np.ndarray]:
        alpha = 1.0 - float(level)
        q_lo = round(alpha / 2.0, 4)
        q_hi = round(1.0 - alpha / 2.0, 4)
        q_map = self.predict_quantiles(steps, quantiles=(q_lo, 0.5, q_hi))
        return q_map[q_lo], q_map[q_hi]

    def _predict(self, steps: int) -> np.ndarray:
        q_map = self.predict_quantiles(steps, quantiles=(0.5,))
        return q_map[0.5]

    def _predict_in_sample(self) -> np.ndarray:
        assert self.context_ is not None
        return self.context_.copy()

    def state_nbytes(self) -> int:
        c_bytes = int(self.context_.nbytes) if self.context_ is not None else 0
        return c_bytes + 4096

class ChronosBoltTiny(ChronosForecaster):
    """Amazon Chronos-Bolt-Tiny (9M params) zero-shot forecaster."""

    cadw_function = "ChronosBoltTiny"

    def __init__(self, *, context_length: int = 512, device_map: str = "cpu", pipeline: Optional[Any] = None, output_col: str = "forecast") -> None:
        super().__init__(model_id="amazon/chronos-bolt-tiny", context_length=context_length, device_map=device_map, pipeline=pipeline, output_col=output_col)

class ChronosBoltMini(ChronosForecaster):
    """Amazon Chronos-Bolt-Mini (21M params) zero-shot forecaster."""

    cadw_function = "ChronosBoltMini"

    def __init__(self, *, context_length: int = 512, device_map: str = "cpu", pipeline: Optional[Any] = None, output_col: str = "forecast") -> None:
        super().__init__(model_id="amazon/chronos-bolt-mini", context_length=context_length, device_map=device_map, pipeline=pipeline, output_col=output_col)

class Chronos2Small(ChronosForecaster):
    """Amazon Chronos-2-small (28M params, 8192 context) zero-shot forecaster."""

    cadw_function = "Chronos2Small"

    def __init__(self, *, context_length: int = 8192, device_map: str = "cpu", pipeline: Optional[Any] = None, output_col: str = "forecast") -> None:
        super().__init__(model_id="amazon/chronos-2-small", context_length=context_length, device_map=device_map, pipeline=pipeline, output_col=output_col)

from cadw.pipeline import register_step_type as _register_step_type

for _cls in (ChronosForecaster, ChronosBoltTiny, ChronosBoltMini, Chronos2Small):
    _register_step_type(_cls.__name__, _cls)

__all__ = ["ChronosForecaster", "ChronosBoltTiny", "ChronosBoltMini", "Chronos2Small"]
