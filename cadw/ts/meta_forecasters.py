"""Composite meta-forecasters wrapping target transformers and auto pipelines."""
from __future__ import annotations

from typing import Any, Optional

from typing import Any
import numpy as np
from cadw.prep.ts_features import _check
from .forecaster_base import ForecasterBase, _bind_memory_guard, _check_df, _extract_series
from .target_transforms import AutoStationarizer, BaseTransformer, Differencer, MSTLTransformer, STLTransformer

# ── TransformedTargetForecaster ──────────────────────────────────

class TransformedTargetForecaster(ForecasterBase):
    cadw_function = "TransformedTargetForecaster"

    """Pipeline: transformers (in order) then forecaster.

    At fit: y -> t1 -> t2 -> ... -> tN -> base.fit(tN_result)
    At predict: base.predict(steps) -> tN.inverse -> ... -> t1.inverse

    Parameters
    ----------
    transformers : list[BaseTransformer]
        Applied in list order to y. Inverted in reverse order at predict.
    forecaster : ForecasterBase
        Base model fit on the fully-transformed series.
    """

    def __init__(self, transformers: list[BaseTransformer], forecaster: ForecasterBase, *, output_col: str = "forecast"):
        super().__init__(output_col=output_col)
        if not transformers:
            raise ValueError(
                "TransformedTargetForecaster: at least one transformer")
        if forecaster is None:
            raise ValueError(
                "TransformedTargetForecaster: forecaster is required")
        self.transformers = list(transformers)
        self.forecaster = forecaster
        # Forward capability: pipeline handles trend/seasonality only if
        # EITHER the base forecaster does OR a transformer covers it.
        # Simplification: inherit base forecaster's flags; differencing
        # makes any model "handles trend", so if first transformer is
        # Differencer with lags>0 -> handles_trend = True. Similarly for
        # seasonality.
        # v0.9.79a-fix1: capability flags are optional on models
        # (Theta/OTM/AutoTheta/ETS/AutoETS/SARIMA have them;
        # NaiveForecaster and legacy models don't). Default to False
        # via getattr.
        self.handles_trend = (
            getattr(forecaster, "handles_trend", False)
            or any(isinstance(t, Differencer) and t.lags > 0
                   for t in self.transformers))
        self.handles_seasonality = (
            getattr(forecaster, "handles_seasonality", False)
            or any(isinstance(t, Differencer) and t.D > 0
                   for t in self.transformers))
        self.handles_multi_seasonality = getattr(
            forecaster, "handles_multi_seasonality", False)

    def fit(self, df, target_col=None, *, target=None, time_col=None, group_col=None, memory_guard=None):
        target_col = target_col if target_col is not None else target
        if target_col is None:
            raise ValueError('TransformedTargetForecaster.fit: target_col (or target) is required')
        df = _bind_memory_guard(df, memory_guard)
        _check_df(df, target_col, time_col, group_col)
        y = _extract_series(df, target_col, time_col=time_col)
        # v0.9.129: guard before O(n) transforms + base forecaster fit.
        # Peak = (3 + n_transformers) * n * 8 + 4096. bounded_by_domain
        # n <= 1e6.
        _mg = getattr(df, "_memory_guard", None)
        if _mg is not None:
            _mg.check_state(
                (3 + 8 * len(self.transformers)) * y.size * 8 + 4096,
                name="ttf.fit",
            )
        y_current = y.copy()
        for t in self.transformers:
            t.fit(y_current)
            y_current = t.transform(y_current)
        # Build a CadwDataFrame of the transformed series + aligned exog/calendar columns
        import pyarrow as pa
        from cadw import CadwDataFrame
        from cadw.ts.forecaster_base import TabularForecasterBase
        tbl_dict: dict[str, pa.Array] = {target_col: pa.array(y_current, type=pa.float64())}
        if isinstance(self.forecaster, TabularForecasterBase):
            ex_cols = self.forecaster._collect_exog_cols(df, target_col, time_col=time_col, group_col=group_col)
            if ex_cols:
                ex_mat = self.forecaster._extract_exog_matrix(df, ex_cols, time_col=time_col, group_col=group_col)
                n_out = int(y_current.size)
                if ex_mat is not None and ex_mat.shape[0] >= n_out:
                    ex_tail = ex_mat[-n_out:]
                    for j, col_name in enumerate(ex_cols):
                        tbl_dict[col_name] = pa.array(ex_tail[:, j], type=pa.float64())
        transformed_df = CadwDataFrame.from_table(
            pa.table(tbl_dict), memory_guard=getattr(df, "_memory_guard", None))
        self.forecaster.fit(transformed_df, target_col,
                            time_col=None, group_col=None)
        self.y_ = y
        self._is_fitted = True
        return self

    def predict(self, steps: Any = None, *, horizon: Optional[int] = None, future_df: Any = None):
        self._active_future_df = future_df
        try:
            return super().predict(int(steps)) if isinstance(steps, int) else super().predict(steps, horizon=horizon)
        finally:
            self._active_future_df = None

    def _predict(self, steps: int) -> np.ndarray:
        fut = getattr(self, '_active_future_df', None)
        if fut is not None and hasattr(self.forecaster, 'predict'):
            try:
                out = self.forecaster.predict(steps, future_df=fut)
            except TypeError:
                out = self.forecaster.predict(steps)
        else:
            out = self.forecaster.predict(steps)
        for t in reversed(self.transformers):
            out = t.inverse_transform(out, steps)
        return out

    def _get_state(self) -> dict:
        state = super()._get_state()
        if not state:
            return state
        if hasattr(self.forecaster, "to_dict"):
            state["_forecaster"] = self.forecaster.to_dict()
        t_states = []
        for t in self.transformers:
            td: dict[str, Any] = {"__cls__": type(t).__name__}
            for k, v in t.__dict__.items():
                if isinstance(v, np.ndarray):
                    td[k] = {"__ndarray__": v.tolist(), "dtype": str(v.dtype)}
                elif isinstance(v, (np.floating, np.integer)):
                    td[k] = v.item()
                else:
                    td[k] = v
            t_states.append(td)
        state["_transformers_state"] = t_states
        return state

    def _set_state(self, state: dict) -> None:
        if not state:
            return
        from cadw.pipeline import _STEP_REGISTRY
        fc_d = state.pop("_forecaster", None)
        t_states = state.pop("_transformers_state", None)
        super()._set_state(state)
        if isinstance(fc_d, dict):
            self.forecaster = _STEP_REGISTRY[fc_d["type"]].from_dict(fc_d)
        if isinstance(t_states, list) and len(t_states) == len(self.transformers):
            for t, td in zip(self.transformers, t_states):
                for k, v in td.items():
                    if k == "__cls__":
                        continue
                    if isinstance(v, dict) and "__ndarray__" in v:
                        setattr(t, k, np.asarray(v["__ndarray__"], dtype=v.get("dtype", "float64")))
                    else:
                        setattr(t, k, v)

    def predict_in_sample(self, df=None):
        """v0.9.182: accepts df for OOC inner forecasters (Naive v0.9.182+).

        - df=None: legacy no-df call (inner forecaster must support it).
        - df=given: passes df to inner forecaster if its
          predict_in_sample accepts df (signature-inspected); legacy
          inner uses no-df path.
        """
        import inspect
        fc: Any = self.forecaster
        accepts_df = False
        if df is not None:
            try:
                sig = inspect.signature(fc.predict_in_sample)
                accepts_df = "df" in sig.parameters
            except (ValueError, TypeError):
                accepts_df = False
        if accepts_df:
            out = fc.predict_in_sample(df)
        else:
            out = fc.predict_in_sample()
        # In-sample: inverse_transform with `steps = len(out)`; no
        # original_tail needed because state from fit is available.
        for t in reversed(self.transformers):
            out = t.inverse_transform(out, out.size)
        return out

    def prediction_interval(self, steps, level=0.95):
        # Approximate: run PI through forecaster, then inverse_transform
        # endpoints. Exact interval transform only for linear inverters
        # (differencing is linear); STL inverse is additive so endpoints
        # stay valid.
        fc: Any = self.forecaster
        if hasattr(fc, "prediction_interval"):
            lo, hi = fc.prediction_interval(steps, level)
        else:
            f = self.forecaster.predict(steps)
            lo, hi = f, f
        for t in reversed(self.transformers):
            lo = t.inverse_transform(lo, steps)
            hi = t.inverse_transform(hi, steps)
        return lo, hi

    def state_nbytes(self):
        # v0.9.129: per-transformer exact state (AP22 fix: was 1024
        # invented constant).
        base = (self.forecaster.state_nbytes()
                if hasattr(self.forecaster, "state_nbytes") else 4096)
        for t in self.transformers:
            base += t.state_nbytes()
        return int(base + 256)

    def get_params(self) -> dict:
        return {
            "transformers": [t.get_params() for t in self.transformers],
            "forecaster": type(self.forecaster).__name__,
        }



class AutoForecastPipeline(ForecasterBase):
    cadw_function = "AutoForecastPipeline"

    """Capability-based per-model transform pipeline.

    Wraps any ForecasterBase. Reads its capability flags
    (handles_trend, handles_seasonality, handles_multi_seasonality);
    applies transforms only where the underlying model cannot handle
    that component natively.

    Transform ordering (v0.9.80):
      1. Seasonal removal (if model cannot handle): STLTransformer
         (single period) or MSTLTransformer (multiple periods).
      2. Trend removal (if model cannot handle): AutoStationarizer
         (differencing with auto d; seasonal_period=None because
         seasonality was handled by STL above).

    Forward: y -> [STL: y - S] -> [AutoStat: Delta^d(y - S)]
    Inverse: forecast -> [AutoStat: cumsum] -> [STL: + S]
    Order matches literature convention (STL+ARIMA: STL first,
    differencing on deseasonalized series).

    If the base model already handles both trend and seasonality
    (e.g. SARIMA, ETS, AutoETS, AutoTheta), the pipeline stays
    "naked" (no transforms added) and delegates directly to the base.

    Parameters
    ----------
    forecaster : ForecasterBase
    seasonal_periods : list[int] | None
        Seasonal period(s). If None/empty and base needs seasonality,
        STL is not added (differencing still applied for trend). User
        may accept degraded seasonality or set these explicitly.
    max_d : int, default=2
    max_D : int, default=1  (only used by AutoStationarizer's D
        heuristic; here AutoStationarizer is created with
        seasonal_period=None so D=0)
    acf_threshold, seasonal_strength_threshold : float
        Passed to AutoStationarizer.
    """

    def __init__(self, forecaster: ForecasterBase, *,
                 seasonal_periods: list | None = None,
                 max_d: int = 2, max_D: int = 1,
                 acf_threshold: float = 0.8,
                 seasonal_strength_threshold: float = 0.5, output_col: str = "forecast"):
        super().__init__(output_col=output_col)
        if forecaster is None:
            raise ValueError(
                "AutoForecastPipeline: forecaster is required")
        self.forecaster = forecaster
        self.seasonal_periods = (list(seasonal_periods)
                                 if seasonal_periods is not None else [])
        self.max_d = int(max_d)
        self.max_D = int(max_D)
        self.acf_threshold = float(acf_threshold)
        self.seasonal_strength_threshold = float(
            seasonal_strength_threshold)

        transformers = self._build_transformers()
        self.transformers = transformers
        self._pipeline = (
            TransformedTargetForecaster(transformers, forecaster)
            if transformers else None)

        # Capability flags: base handles OR transformer covers
        self.handles_trend = (
            getattr(forecaster, "handles_trend", False)
            or any(isinstance(t, Differencer) and t.lags > 0
                   for t in transformers)
            or any(isinstance(t, AutoStationarizer)
                   for t in transformers))
        self.handles_seasonality = (
            getattr(forecaster, "handles_seasonality", False)
            or any(isinstance(t, STLTransformer) for t in transformers)
            or any(isinstance(t, MSTLTransformer) for t in transformers))
        self.handles_multi_seasonality = (
            getattr(forecaster, "handles_multi_seasonality", False)
            or any(isinstance(t, MSTLTransformer)
                   for t in transformers))

    def _build_transformers(self) -> list:
        transformers = []
        needs_seasonal = not getattr(self.forecaster,
                                     "handles_seasonality", False)
        needs_multi = not getattr(self.forecaster,
                                  "handles_multi_seasonality", False)
        needs_trend = not getattr(self.forecaster,
                                  "handles_trend", False)

        # 1. Seasonal (STL / MSTL)
        if needs_seasonal and self.seasonal_periods:
            if len(self.seasonal_periods) >= 2 and needs_multi:
                transformers.append(MSTLTransformer(self.seasonal_periods))
            else:
                # If multi-period requested but base handles multi,
                # just use first period (base handles rest natively).
                transformers.append(
                    STLTransformer(self.seasonal_periods[0]))
        # 2. Trend (differencing on deseasonalized)
        if needs_trend:
            transformers.append(AutoStationarizer(
                seasonal_period=None,  # seasonality handled by STL
                max_d=self.max_d, max_D=0,
                acf_threshold=self.acf_threshold,
                seasonal_strength_threshold=(
                    self.seasonal_strength_threshold)))
        return transformers

    def fit(self, df, target_col=None, *, target=None, time_col=None, group_col=None, memory_guard=None):
        target_col = target_col if target_col is not None else target
        if target_col is None:
            raise ValueError('AutoForecastPipeline.fit: target_col (or target) is required')
        df = _bind_memory_guard(df, memory_guard)
        if self._pipeline is not None:
            self._pipeline.fit(df, target_col,
                               time_col=time_col, group_col=group_col)
        else:
            self.forecaster.fit(df, target_col,
                                time_col=time_col, group_col=group_col)
        # Extract y for state/roundtrip.
        from cadw.ts.forecaster_base import _extract_series
        self.y_ = _extract_series(df, target_col, time_col=time_col)
        self._is_fitted = True
        return self

    def _predict(self, steps: int) -> np.ndarray:
        if self._pipeline is not None:
            return np.asarray(self._pipeline.predict(steps), dtype=np.float64)
        return np.asarray(self.forecaster.predict(steps), dtype=np.float64)

    def _get_state(self) -> dict:
        state = super()._get_state()
        if not state:
            return state
        if self._pipeline is not None and hasattr(self._pipeline, "to_dict"):
            state["_inner_ttf"] = self._pipeline.to_dict()
        elif hasattr(self.forecaster, "to_dict"):
            state["_inner_fc"] = self.forecaster.to_dict()
        return state

    def _set_state(self, state: dict) -> None:
        if not state:
            return
        from cadw.pipeline import _STEP_REGISTRY
        ttf_d = state.pop("_inner_ttf", None)
        fc_d = state.pop("_inner_fc", None)
        super()._set_state(state)
        if isinstance(ttf_d, dict):
            self._pipeline = _STEP_REGISTRY[ttf_d["type"]].from_dict(ttf_d)
        elif isinstance(fc_d, dict):
            self.forecaster = _STEP_REGISTRY[fc_d["type"]].from_dict(fc_d)

    def predict_in_sample(self, df=None):
        """v0.9.182: accepts df, passes through to inner pipeline/forecaster.

        - df=None: legacy no-df call.
        - df=given: passes df to target (self._pipeline or self.forecaster)
          if its predict_in_sample accepts df (signature-inspected).
        """
        import inspect
        target = (self._pipeline if self._pipeline is not None
                  else self.forecaster)
        accepts_df = False
        if df is not None:
            try:
                sig = inspect.signature(target.predict_in_sample)
                accepts_df = "df" in sig.parameters
            except (ValueError, TypeError):
                accepts_df = False
        t_any: Any = target
        if accepts_df:
            return t_any.predict_in_sample(df)
        return t_any.predict_in_sample()

    def prediction_interval(self, steps, level=0.95):
        target = (self._pipeline if self._pipeline is not None
                  else self.forecaster)
        t_any: Any = target
        if hasattr(t_any, "prediction_interval"):
            return t_any.prediction_interval(steps, level)
        f = self.predict(steps)
        return f, f

    def state_nbytes(self):
        target = (self._pipeline if self._pipeline is not None
                  else self.forecaster)
        return int(target.state_nbytes())

    def get_params(self) -> dict:
        return {
            "forecaster": type(self.forecaster).__name__,
            "seasonal_periods": list(self.seasonal_periods),
            "n_transformers": len(self.transformers),
            "transformers": [t.get_params()
                             for t in self.transformers],
        }


def _register_meta_forecasters() -> None:
    try:
        from cadw.pipeline import register_step_type
        register_step_type(TransformedTargetForecaster.__name__, TransformedTargetForecaster)
        register_step_type(AutoForecastPipeline.__name__, AutoForecastPipeline)
    except Exception:
        pass

_register_meta_forecasters()
