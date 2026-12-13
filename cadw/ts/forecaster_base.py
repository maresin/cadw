# CADW time-series forecasters (v0.9.24).
#
# Three forecasters on a common API:
#   - NaiveForecaster(strategy='last'|'seasonal'|'drift')
#   - SARIMAForecaster(order=None, seasonal_order=None, s=None, auto=True)
#   - GBDTForecaster(mode='direct'|'recursive'|'multi_output', ...)
#
# Common API contract (ForecasterBase):
#   fit(df, target_col, *, time_col=None, group_col=None, **kwargs)
#   predict(steps)   -> np.ndarray (len=steps), 1-D, finite point forecasts
#   predict_in_sample() -> np.ndarray (len=n_train)
# Predict before fit raises RuntimeError. steps < 1 raises ValueError.
#
# SARIMA: CSS (conditional sum of squares) fit via iterative Hannan-
# Rissanen. Supports regular ARIMA(p,d,q) and optional seasonal
# (P,D,Q,s). Auto-ARIMA grid (AIC):
#   - order=None and auto=True:
#       p,q in 0..2, d in 0..1  -> 18 combos
#       if seasonal (s and seasonal_order=None):
#           P,Q,D in 0..1 -> 8x more combos (144 total)
#       if seasonal_order=None and s=None: seasonal=False (18 combos)
#   - order/seasonal_order explicitly set: auto disabled, single fit.
# AIC = n_obs * ln(sigma2) + 2 * n_params. Bounded grid prevents O(N) flail.
#
# GBDT: three modes; default is 'direct' (per plan):
#   - 'recursive': one model, feeding predictions back as inputs.
#     Propagates error across steps; keep for parity, not recommended.
#   - 'direct' (default): h independent models, one per horizon. No
#     error propagation, no feature build leakage.
#   - 'multi_output': h independent models predicting vector jointly
#     (CADW GBDT has no native multi-target; this is 'multi-output
#     (h-independent)'. Explicit, documented).
#
# All forecasters route per-batch data through MemoryGuard via
# make_features / _extract_series helpers. GBDT additionally uses
# cadw.ml.gbdt (which routes Reduce ops through the guard).
from __future__ import annotations
from cadw.core.approximation import ApproximationMixin
from cadw.steps.base import Model

from typing import TYPE_CHECKING, Any, Optional, overload

if TYPE_CHECKING:
    from cadw.dataframe import CadwDataFrame

import numpy as np
import pyarrow as pa

from cadw.prep.ts_features import _BATCH, _check, make_features


def _extract_series(df, target_col, *, time_col=None, group_col=None,
                     group_value=None):
    # Extract target as float64 numpy array; optionally filter to one
    # group, optionally sort by time_col. Streams batches, no full-frame
    # materialization.
    #
    # v0.9.90-S5: two paths.
    #   - No group filter: pre-allocate np.empty(df.count(), float64),
    #     fill per batch. Peak = n*8 bytes (not n*~36 via Python list);
    #     guard.check_state(n*8) fires before alloc.
    #   - Group filter: Python-list path retained (per-series n is
    #     small; filtered count would require two-pass scan). Guarded
    #     per batch by _check.
    if target_col not in df._columns:
        raise KeyError(f"target column {target_col!r} not in df")
    if time_col is not None and time_col not in df._columns:
        raise KeyError(f"time_col {time_col!r} not in df")
    if group_col is not None and group_col not in df._columns:
        raise KeyError(f"group_col {group_col!r} not in df")

    if time_col is not None:
        keys = ([group_col] if group_col is not None else []) + [time_col]
        df = df.sort_values(keys)

    filter_active = (group_col is not None and group_value is not None)

    if not filter_active:
        n_total = int(df.count())
        if n_total > 0 and df._memory_guard is not None:
            df._memory_guard.check_state(
                n_total * 8, name="ts.extract_series")
        arr = np.empty(n_total, dtype=np.float64)
        off = 0
        for batch in df._iter_arrow_batches(batch_size=_BATCH):
            _check(df._memory_guard, batch, "ts.extract_series", 3.5)
            vals = batch.column(target_col).to_pylist()
            n_b = len(vals)
            if off + n_b > n_total:
                # df.count() and iterate() disagree — fall back safely
                # by trimming to first n_total (defensive).
                n_b = max(0, n_total - off)
                vals = vals[:n_b]
            # Fill slice with float(v) or nan
            slice_ = arr[off:off + n_b]
            for i, v in enumerate(vals):
                slice_[i] = float(v) if v is not None else np.nan
            off += n_b
            if off >= n_total:
                break
        if off < n_total:
            # Fewer rows than count() claimed (filter mismatch inside
            # df?) — trim.
            arr = arr[:off]
        return arr

    # group-filter path (Python-list, per-series small)
    out = []
    for batch in df._iter_arrow_batches(batch_size=_BATCH):
        _check(df._memory_guard, batch, "ts.extract_series", 3.5)
        vals = batch.column(target_col).to_pylist()
        gvals = batch.column(group_col).to_pylist()
        out.extend(
            float(v) if v is not None else np.nan
            for v, g in zip(vals, gvals) if g == group_value)
    return np.asarray(out, dtype=np.float64)


def _check_df(df, target_col, time_col=None, group_col=None):
    if target_col not in df._columns:
        raise KeyError(f"target column {target_col!r} not in df")
    if time_col is not None and time_col not in df._columns:
        raise KeyError(f"time_col {time_col!r} not in df")
    if group_col is not None and group_col not in df._columns:
        raise KeyError(f"group_col {group_col!r} not in df")


def _iter_target_batches(
    df, target_col, *, time_col=None, group_col=None, group_value=None,
    batch_size=None,
):
    """v0.9.186 (DEC-070): streaming target extraction — yields per-batch
    float64 arrays.

    Companion to ``_extract_series`` (which materializes full O(n) array).
    Use when caller has an O(1)/O(model) accumulator (e.g. Naive's last_k
    deque + drift_mean). For full-array consumers (stl_decompose,
    _ses_fit's `fitted`), use ``_extract_series``.

    Parameters
    ----------
    df : CadwDataFrame
    target_col : str
    time_col : str | None
        If set, sorts df by time_col (external sort, OOC-safe).
    group_col : str | None
    group_value : Any | None
        If both set, filters df to that group. Falls back to non-streaming
        ``_extract_series`` (small per-series).
    batch_size : int | None
        Passed to ``_iter_filtered_batches``.

    Yields
    ------
    np.ndarray, shape (b,) — one batch (float64); b <= batch_size.
    """
    if target_col not in df._columns:
        raise KeyError(f"target column {target_col!r} not in df")
    if time_col is not None and time_col not in df._columns:
        raise KeyError(f"time_col {time_col!r} not in df")
    if group_col is not None and group_col not in df._columns:
        raise KeyError(f"group_col {group_col!r} not in df")

    if time_col is not None:
        keys = ([group_col] if group_col is not None else []) + [time_col]
        df = df.sort_values(keys)

    if group_col is not None and group_value is not None:
        # Group-filtered: fall back to non-streaming (small per-series).
        yield _extract_series(
            df, target_col, time_col=None,
            group_col=group_col, group_value=group_value)
        return

    mg = getattr(df, "_memory_guard", None)

    # v0.9.186 (DEC-023 fix): derive batch_size from memory_guard when None.
    # MemoryGuard returns ~1.3M for single-f64 (8 B/row) at 500 MB budget;
    # that's >> n and yields 1 batch = n (full materialization). Cap at
    # 10_000 to force streaming multi-batch (100+ batches for n=1e6).
    if batch_size is None:
        derived = None
        if mg is not None:
            try:
                derived = mg.get_batch_rows(expansion_factor=3.5)
            except (AttributeError, TypeError):
                derived = None
        if derived and derived > 0:
            batch_size = min(int(derived), 10_000)
        else:
            batch_size = 10_000

    for b in df._iter_filtered_batches(batch_size=batch_size):
        if mg is not None:
            mg.check_batch(
                b, name="ts.iter_target_batches", extra_factor=3.5)
        arr = b.column(target_col).to_numpy(zero_copy_only=False).astype(
            np.float64, copy=False)
        yield arr


def _collect_last_w(
    df, target_col, W, *, time_col=None, group_col=None,
    group_value=None, batch_size=None,
):
    """v0.9.189 (DEC-072): streaming buffer of last W observations.

    Ring buffer, O(W) RAM. Returns (y_used, n_total, lost_range):
    - n_total <= W: y_used = full y (bit-identical to _extract_series),
      lost_range = None.
    - n_total > W: y_used = last W observations (truncation);
      lost_range = (0, n_total - W).

    Callers: ETS/AutoETS (HW + grid search on last W),
    Theta/OTM s>1 (stl_decompose on last W).

    YAML flip to bounded_state:true + n_scalability:bounded_by_window
    uses this primitive; W_eff from guard.get_window_size() (typically
    target_fraction=0.25, unit_bytes = state_bytes + batch transient).
    """
    W = int(W)
    if W < 2:
        raise ValueError(f"_collect_last_w: W must be >= 2, got {W}")

    buf = np.zeros(W, dtype=np.float64)
    filled = 0
    head = 0
    n_total = 0

    for arr in _iter_target_batches(
            df, target_col, time_col=time_col,
            group_col=group_col, group_value=group_value,
            batch_size=batch_size):
        if arr.size == 0:
            continue
        # Fast path: if batch fully fills remaining buffer and no overflow
        for v in arr:
            buf[head] = float(v)
            head = (head + 1) % W
            if filled < W:
                filled += 1
            n_total += 1

    if filled < W:
        y_used = buf[:filled].copy()
    else:
        # Linearize ring: [head:W] + [0:head]
        y_used = np.concatenate([buf[head:], buf[:head]])

    lost = (0, n_total - filled) if n_total > filled else None
    return y_used, n_total, lost


class ForecasterBase(Model, ApproximationMixin):
    """Unified forecaster contract inheriting from Model(Step) (DEC-ARCH-03).

    Supports both classic TS calls and CadwDataFrame Pipeline steps:
      - fit(df, target_col=None, *, target=None, time_col=None, group_col=None, memory_guard=None) -> self
      - predict(steps: int) -> np.ndarray (1-D point forecasts)
      - predict(df: CadwDataFrame, *, horizon: int | None = None) -> CadwDataFrame
    """

    _layer = "batch"
    is_barrier = True
    approximation: list | None = None

    def __init__(self, *, output_col: str = "forecast"):
        self._fitted_: bool = False
        self.output_col: str = output_col
        self.approximation = None

    @property
    def _is_fitted(self) -> bool:
        return self._fitted_

    @_is_fitted.setter
    def _is_fitted(self, value: bool) -> None:
        self._fitted_ = bool(value)

    def _clear_approximation(self) -> None:
        self.approximation = None

    def _record_approximation(self, info) -> None:
        from cadw.core.approximation import ApproximationInfo
        if not isinstance(info, ApproximationInfo):
            raise TypeError(
                f"_record_approximation: expected ApproximationInfo, got {type(info).__name__}"
            )
        if self.approximation is None:
            self.approximation = []
        self.approximation.append(info)
        import warnings as _warnings
        from cadw.core.warnings import ApproximationWarning
        _warnings.warn(ApproximationWarning(str(info)), stacklevel=3)

    def _record_approximations_batch(self, infos: list) -> None:
        if not infos:
            return
        from cadw.core.approximation import ApproximationInfo
        for info in infos:
            if not isinstance(info, ApproximationInfo):
                raise TypeError(
                    f"_record_approximations_batch: expected ApproximationInfo, got {type(info).__name__}"
                )
        if self.approximation is None:
            self.approximation = []
        self.approximation.extend(infos)
        import warnings as _warnings
        from cadw.core.warnings import ApproximationWarning
        msg = (
            str(infos[0])
            if len(infos) == 1
            else f"{len(infos)} approximations applied (first: {infos[0]})"
        )
        _warnings.warn(ApproximationWarning(msg), stacklevel=3)

    def state_nbytes(self) -> int:
        return 0

    def state_bytes(self) -> int:
        if not self._fitted_:
            return 0
        return int(self.state_nbytes())


    @staticmethod
    def _encode_param(v):
        from cadw.steps.base import Step
        if isinstance(v, Step):
            return {"__cadw_step__": {"type": type(v).__name__, **v.to_dict()}}
        if hasattr(v, "inverse_transform") and hasattr(v, "get_params"):
            return {"__cadw_tt__": type(v).__name__, "params": v.get_params()}
        if isinstance(v, list):
            return [ForecasterBase._encode_param(x) for x in v]
        if isinstance(v, tuple):
            return {"__tuple__": [ForecasterBase._encode_param(x) for x in v]}
        return v

    @staticmethod
    def _decode_param(v):
        from cadw.steps.base import Step
        import cadw.ts.target_transforms as _tt
        if isinstance(v, dict):
            if "__cadw_step__" in v:
                from cadw.pipeline import _STEP_REGISTRY
                sub_d = v["__cadw_step__"]
                return _STEP_REGISTRY[sub_d["type"]].from_dict(sub_d)
            if "__cadw_tt__" in v:
                import inspect
                cls = getattr(_tt, v["__cadw_tt__"])
                raw_p = v.get("params", {})
                sig = inspect.signature(cls.__init__).parameters
                init_p = {pk: pv for pk, pv in raw_p.items() if pk in sig and pk != "self"}
                obj = cls(**init_p)
                for pk, pv in raw_p.items():
                    if pk not in init_p:
                        setattr(obj, pk, pv)
                return obj
            if "__tuple__" in v:
                return tuple(ForecasterBase._decode_param(x) for x in v["__tuple__"])
        if isinstance(v, list):
            return [ForecasterBase._decode_param(x) for x in v]
        return v

    def to_dict(self) -> dict:
        d = super().to_dict()
        d["params"] = {k: self._encode_param(v) for k, v in d.get("params", {}).items()}
        return d

    @classmethod
    def from_dict(cls, d: dict):
        d_copy = dict(d)
        d_copy["params"] = {k: cls._decode_param(v) for k, v in d.get("params", {}).items()}
        return super().from_dict(d_copy)

    def _get_state(self) -> dict:
        if not self._fitted_:
            return {}
        state: dict = {"_fitted_": True}
        for k, v in self.__dict__.items():
            if k in ("_fitted_", "_layer", "_inner", "_memory_guard", "approximation") or (not k.endswith("_") and k not in ("_ar", "_ma", "_sar", "_sma", "_fit_info", "_n_lag_dy", "_det_const")):
                continue
            if isinstance(v, np.ndarray):
                state[k] = {"__ndarray__": v.tolist(), "dtype": str(v.dtype)}
            elif isinstance(v, list) and v and all(isinstance(x, np.ndarray) for x in v):
                state[k] = {"__ndarray_list__": [x.tolist() for x in v], "dtype": str(v[0].dtype)}
            elif isinstance(v, tuple):
                state[k] = {"__tuple__": list(v)}
            elif isinstance(v, (np.floating, np.integer)):
                state[k] = v.item()
            else:
                state[k] = v
        return state

    def _set_state(self, state: dict) -> None:
        if not state:
            return
        for k, v in state.items():
            if isinstance(v, dict) and "__ndarray__" in v:
                setattr(self, k, np.asarray(v["__ndarray__"], dtype=v.get("dtype", "float64")))
            elif isinstance(v, dict) and "__ndarray_list__" in v:
                dt = v.get("dtype", "float64")
                setattr(self, k, [np.asarray(x, dtype=dt) for x in v["__ndarray_list__"]])
            elif isinstance(v, dict) and "__tuple__" in v:
                setattr(self, k, tuple(v["__tuple__"]))
            else:
                setattr(self, k, v)
        self._fitted_ = bool(state.get("_fitted_", True))

    def estimate_state_bytes(self, dc) -> int:
        if self.cadw_function:
            try:
                from cadw.core.yaml_formula_model import estimate_card_state_bytes
                return int(
                    estimate_card_state_bytes(
                        self.cadw_function, dc
                    )
                )
            except Exception:
                pass
        return self.state_bytes()

    def fit(self, df, target_col=None, *, target=None, time_col=None, group_col=None, memory_guard=None, **kwargs):
        raise NotImplementedError

    @overload
    def predict(self, steps: int, *, horizon: None = None, future_df: Any = None) -> np.ndarray: ...
    @overload
    def predict(self, steps: CadwDataFrame, *, horizon: int | None = None, future_df: Any = None) -> CadwDataFrame: ...
    @overload
    def predict(self, steps: None = None, *, horizon: int, future_df: Any = None) -> np.ndarray: ...
    def predict(self, steps=None, *, horizon=None, future_df=None):
        if not self._fitted_:
            raise RuntimeError(f"{type(self).__name__}.predict called before fit")
        if steps is None and horizon is not None:
            steps = horizon
        if isinstance(steps, int) and not isinstance(steps, bool):
            if steps < 1:
                raise ValueError(f"{type(self).__name__}.predict: steps must be >= 1; got {steps}")
            return self._predict(steps)
        if steps is not None and not isinstance(steps, bool) and (hasattr(steps, "_dataset") or hasattr(steps, "_columns")):
            from cadw.dataframe import CadwDataFrame
            from cadw.dataset import Dataset
            n_steps = int(horizon) if horizon is not None else int(steps.count())
            if n_steps < 1:
                raise ValueError(f"{type(self).__name__}.predict: horizon must be >= 1; got {n_steps}")
            preds = np.asarray(self._predict(n_steps), dtype=np.float64)
            import tempfile
            if preds.ndim == 2:
                k = preds.shape[1]
                cols_attr = getattr(self, "columns", None)
                if cols_attr and len(cols_attr) == k:
                    col_names = [f"{self.output_col}_{c}" for c in cols_attr]
                elif k == 1:
                    col_names = [self.output_col]
                else:
                    col_names = [f"{self.output_col}_{j}" for j in range(k)]
                schema = pa.schema([pa.field(cn, pa.float64(), nullable=True) for cn in col_names])
                arrays = [pa.array(preds[:, j], type=pa.float64()) for j in range(k)]
                batch = pa.RecordBatch.from_arrays(arrays, schema=schema)
            else:
                schema = pa.schema([pa.field(self.output_col, pa.float64(), nullable=True)])
                batch = pa.RecordBatch.from_arrays([pa.array(preds, type=pa.float64())], schema=schema)
            ds = Dataset.from_batches(schema, [batch], tempfile.mkdtemp(prefix="cadw_fc_"))
            return CadwDataFrame(ds, memory_guard=getattr(steps, "_memory_guard", None))
        raise TypeError(
            f"{type(self).__name__}.predict: steps must be int or CadwDataFrame; got {type(steps).__name__}"
        )

    def predict_in_sample(self):
        if not self._fitted_:
            raise RuntimeError(f"{type(self).__name__}.predict_in_sample called before fit")
        return self._predict_in_sample()

    def _predict(self, steps):
        raise NotImplementedError

    def _predict_in_sample(self):
        raise NotImplementedError


def _bind_memory_guard(df, memory_guard):
    if memory_guard is None:
        return df
    memory_guard.check_state(512, name="Forecaster.state")

    class _DFWithMG:
        def __init__(self, inner, mg):
            self._inner = inner
            self._memory_guard = mg

        def __getattr__(self, name):
            return getattr(self._inner, name)

    return _DFWithMG(df, memory_guard)


from .naive import NaiveForecaster  # noqa: E402, F401
from .sarima import (  # noqa: E402, F401
    SARIMAForecaster,
    _ar_fit,
    _arma_forecast,
    _arma_forecast_short,
    _difference,
    _hannan_rissanen,
    _integrate_back,
    _seasonal_difference,
)

class TabularForecasterBase(ForecasterBase):
    """Base class for tabular/tree forecasters supporting idempotent feature_steps, rolling_windows, and target_transform."""

    def __init__(
        self,
        *,
        feature_steps: Optional[list] = None,
        target_transform: Optional[Any] = None,
        rolling_windows: Optional[tuple[int, ...] | list[int]] = None,
        output_col: str = "forecast",
    ) -> None:
        super().__init__(output_col=output_col)
        self.feature_steps: list = list(feature_steps) if feature_steps is not None else []
        self.target_transform = target_transform
        self.rolling_windows: tuple[int, ...] = tuple(int(w) for w in rolling_windows) if rolling_windows else ()
        for w in self.rolling_windows:
            if w < 2:
                raise ValueError(f"TabularForecasterBase: rolling_windows entries must be >= 2; got {w}")
        self._fitted_target_transform_: Optional[Any] = None

    def _resolve_target_transformers(self) -> list[Any]:
        tt = self.target_transform
        if tt is None:
            return []
        items = list(tt) if isinstance(tt, (list, tuple)) else [tt]
        out: list[Any] = []
        for item in items:
            if isinstance(item, str):
                from cadw.ts.target_transforms import AutoStationarizer, Differencer
                key = item.strip().lower()
                if key == "auto":
                    out.append(AutoStationarizer())
                elif key == "diff":
                    out.append(Differencer(lags=1))
                else:
                    raise ValueError(f"TabularForecasterBase: unknown target_transform {item!r}")
            elif item is not None:
                out.append(item)
        return out

    def _prepare_features(self, df, *, fit: bool = True, target: Optional[str] = None, phase: str = "all"):
        cur = df
        cur_cols = set(cur.columns)
        for step in self.feature_steps:
            is_target_lag = getattr(step, "cadw_function", "") in ("LagFeatures", "RollingDiffFeatures")
            if phase == "pre_detrend" and is_target_lag:
                continue
            if phase == "post_detrend" and not is_target_lag:
                continue
            out_cols = step.output_columns() if hasattr(step, "output_columns") else []
            if out_cols and all(c in cur_cols for c in out_cols):
                continue
            req_cols = [getattr(step, attr) for attr in ("ts_col", "time_col", "group_col", "target_col") if getattr(step, attr, None)]
            if any(rc not in cur_cols for rc in req_cols):
                continue
            if fit and hasattr(step, "fit"):
                step.fit(cur, target=target)
            if hasattr(step, "transform"):
                cur = step.transform(cur)
                cur_cols = set(cur.columns)
        return cur

    def _warn_redundant_seasonality(self, trs: list[Any]) -> None:
        stl_periods = {int(getattr(t, "period", 0)) for t in trs if getattr(t, "period", None)}
        if not stl_periods:
            return
        for step in self.feature_steps:
            if getattr(step, "cadw_function", "") == "FourierFeatures":
                fp = int(round(float(getattr(step, "period", 0.0))))
                if fp in stl_periods:
                    import warnings
                    warnings.warn(
                        f"{type(self).__name__}: both STLTransformer(period={fp}) and FourierFeatures(period={fp}) "
                        f"target the same seasonal period; STL already removes the mean seasonal cycle.",
                        UserWarning,
                        stacklevel=3,
                    )

    def _fit_target_series(self, y: np.ndarray) -> np.ndarray:
        trs = self._resolve_target_transformers()
        self._warn_redundant_seasonality(trs)
        if not trs:
            self._fitted_target_transform_ = []
            return y
        cur = y
        fitted: list[Any] = []
        for tr in trs:
            tr.fit(cur)
            cur = tr.transform(cur)
            fitted.append(tr)
        self._fitted_target_transform_ = fitted
        return cur

    def _rolling_feature_names(self) -> list[str]:
        names: list[str] = []
        for w in self.rolling_windows:
            names.extend([f"y_roll_mean_{w}", f"y_roll_std_{w}"])
        return names

    def _compute_rolling_matrix(self, y: np.ndarray, idx: np.ndarray) -> Optional[np.ndarray]:
        if not self.rolling_windows:
            return None
        n_rows = len(idx)
        mat = np.empty((n_rows, 2 * len(self.rolling_windows)), dtype=np.float64)
        for r_i, t in enumerate(idx):
            for w_i, w in enumerate(self.rolling_windows):
                start = max(0, int(t) - w + 1)
                win = y[start : int(t) + 1]
                mat[r_i, 2 * w_i] = float(np.mean(win)) if len(win) > 0 else np.nan
                mat[r_i, 2 * w_i + 1] = float(np.std(win)) if len(win) > 1 else 0.0
        return mat

    def _compute_rolling_step(self, y_hist: list[float] | np.ndarray) -> Optional[np.ndarray]:
        if not self.rolling_windows:
            return None
        out = np.empty(2 * len(self.rolling_windows), dtype=np.float64)
        n_h = len(y_hist)
        for w_i, w in enumerate(self.rolling_windows):
            win = y_hist[max(0, n_h - w) : n_h]
            out[2 * w_i] = float(np.mean(win)) if len(win) > 0 else 0.0
            out[2 * w_i + 1] = float(np.std(win)) if len(win) > 1 else 0.0
        return out

    def _tabular_state_to_dict(self) -> dict[str, Any]:
        trs = self._fitted_target_transform_ or []
        if not isinstance(trs, list):
            trs = [trs]
        tr_states: list[dict[str, Any]] = []
        for tr in trs:
            td: dict[str, Any] = {"__cls__": type(tr).__name__}
            for k, v in tr.__dict__.items():
                if isinstance(v, np.ndarray):
                    td[k] = {"__ndarray__": v.tolist()}
                elif isinstance(v, list) and v and isinstance(v[0], np.ndarray):
                    td[k] = {"__ndarray_list__": [arr.tolist() for arr in v]}
                else:
                    td[k] = v
            tr_states.append(td)
        last_ex = getattr(self, "_last_exog", None)
        return {
            "rolling_windows": list(self.rolling_windows),
            "exog_cols": list(getattr(self, "_exog_cols", [])),
            "last_exog": last_ex.tolist() if isinstance(last_ex, np.ndarray) else None,
            "target_transforms": tr_states,
        }

    def _tabular_state_from_dict(self, state: dict[str, Any]) -> None:
        self.rolling_windows = tuple(int(w) for w in state.get("rolling_windows", ()))
        self._exog_cols = list(state.get("exog_cols", []))
        le = state.get("last_exog")
        self._last_exog = np.asarray(le, dtype=np.float64) if le is not None else None
        from cadw.ts import target_transforms as _tt
        cls_map = {
            "Differencer": _tt.Differencer,
            "STLTransformer": _tt.STLTransformer,
            "MSTLTransformer": _tt.MSTLTransformer,
            "AutoStationarizer": _tt.AutoStationarizer,
        }
        restored: list[Any] = []
        for td in state.get("target_transforms", []):
            cname = td.get("__cls__", "")
            cls = cls_map.get(cname)
            if cls is None:
                continue
            obj = cls.__new__(cls)
            for k, v in td.items():
                if k == "__cls__":
                    continue
                if isinstance(v, dict) and "__ndarray__" in v:
                    setattr(obj, k, np.asarray(v["__ndarray__"], dtype=np.float64))
                elif isinstance(v, dict) and "__ndarray_list__" in v:
                    setattr(obj, k, [np.asarray(a, dtype=np.float64) for a in v["__ndarray_list__"]])
                else:
                    setattr(obj, k, v)
            restored.append(obj)
        self._fitted_target_transform_ = restored

    def _inverse_target_forecast(self, y_pred: np.ndarray, steps: int) -> np.ndarray:
        trs = self._fitted_target_transform_
        if not trs:
            return y_pred
        items = trs if isinstance(trs, list) else [trs]
        cur = y_pred
        for tr in reversed(items):
            cur = tr.inverse_transform(cur, steps=steps)
        return cur

    def _collect_exog_cols(self, df, target_col: str, time_col: Optional[str] = None, group_col: Optional[str] = None) -> list[str]:
        skip = {target_col}
        if time_col:
            skip.add(time_col)
        if group_col:
            skip.add(group_col)
        schema = getattr(getattr(df, "_dataset", None), "schema", None)
        if schema is None:
            return []
        return [
            f.name for f in schema
            if f.name not in skip and (pa.types.is_integer(f.type) or pa.types.is_floating(f.type))
        ]

    def _extract_exog_matrix(
        self,
        df,
        exog_cols: list[str],
        *,
        time_col: Optional[str] = None,
        group_col: Optional[str] = None,
    ) -> Optional[np.ndarray]:
        if not exog_cols:
            return None
        if time_col is not None:
            keys = ([group_col] if group_col is not None else []) + [time_col]
            df = df.sort_values(keys)
        n_total = int(df.count())
        d = len(exog_cols)
        if n_total == 0:
            return np.zeros((0, d), dtype=np.float64)
        if getattr(df, "_memory_guard", None) is not None:
            df._memory_guard.check_state(n_total * d * 8, name="ts.extract_exog")
        mat = np.empty((n_total, d), dtype=np.float64)
        off = 0
        for batch in df.select(exog_cols)._iter_arrow_batches(batch_size=_BATCH):
            _check(getattr(df, "_memory_guard", None), batch, "ts.extract_exog", 2.0)
            nb = batch.num_rows
            if nb == 0:
                continue
            take = min(nb, n_total - off)
            for j, c in enumerate(exog_cols):
                arr = batch.column(c).to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
                mat[off : off + take, j] = arr[:take]
            off += take
            if off >= n_total:
                break
        return mat[:off]

    def _prepare_future_exog(
        self,
        future_df: Any,
        steps: int,
        exog_cols: list[str],
        *,
        time_col: Optional[str] = None,
        group_col: Optional[str] = None,
    ) -> Optional[np.ndarray]:
        if future_df is None or not exog_cols:
            return None
        cur = future_df
        if hasattr(cur, "_iter_filtered_batches") and self.feature_steps:
            cur = self._prepare_features(cur, fit=False, phase="pre_detrend")
        mat = self._extract_exog_matrix(cur, exog_cols, time_col=time_col, group_col=group_col)
        if mat is None or mat.shape[0] == 0:
            return None
        if mat.shape[0] >= steps:
            return mat[:steps]
        pad = np.repeat(mat[-1:], steps - mat.shape[0], axis=0)
        return np.vstack([mat, pad])


    def _fit_panel_groups(
        self,
        df,
        target_col: str,
        *,
        time_col: Optional[str] = None,
        group_col: str,
    ) -> tuple[list[Any], dict[Any, np.ndarray], dict[Any, Optional[np.ndarray]], list[str]]:
        keys = [group_col] + ([time_col] if time_col is not None else [])
        df_s = df.sort_values(keys)
        mg = getattr(df_s, "_memory_guard", None)
        exog_cols = self._collect_exog_cols(df_s, target_col, time_col=time_col, group_col=group_col)

        sel_cols = [group_col, target_col] + exog_cols
        raw_y_by_g: dict[Any, list[float]] = {}
        raw_ex_by_g: dict[Any, list[list[float]]] = {}
        group_order: list[Any] = []
        seen_g: set[Any] = set()

        for batch in df_s.select(sel_cols)._iter_arrow_batches(batch_size=_BATCH):
            _check(mg, batch, "ts.panel_extract", 2.0)
            nb = batch.num_rows
            if nb == 0:
                continue
            g_vals = batch.column(group_col).to_pylist()
            y_arr = batch.column(target_col).to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
            ex_arrays = [
                batch.column(c).to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
                for c in exog_cols
            ]
            for i in range(nb):
                gv = g_vals[i]
                yv = float(y_arr[i])
                if not np.isfinite(yv):
                    continue
                if gv not in seen_g:
                    seen_g.add(gv)
                    group_order.append(gv)
                    raw_y_by_g[gv] = []
                    raw_ex_by_g[gv] = []
                raw_y_by_g[gv].append(yv)
                if exog_cols:
                    raw_ex_by_g[gv].append([float(arr[i]) for arr in ex_arrays])

        self._panel_group_col_ = group_col
        self._panel_groups_ = list(group_order)
        self._panel_transforms_: dict[Any, list[Any]] = {}
        self._panel_series_: dict[Any, np.ndarray] = {}
        self._panel_last_exog_: dict[Any, Optional[np.ndarray]] = {}
        exog_by_g: dict[Any, Optional[np.ndarray]] = {}

        for gv in group_order:
            y_raw = np.asarray(raw_y_by_g[gv], dtype=np.float64)
            y_tr = self._fit_target_series(y_raw)
            fitted_list = self._fitted_target_transform_
            self._panel_transforms_[gv] = list(fitted_list) if isinstance(fitted_list, list) else ([fitted_list] if fitted_list is not None else [])
            self._panel_series_[gv] = y_tr
            if exog_cols:
                ex_m = np.asarray(raw_ex_by_g[gv], dtype=np.float64)
                if ex_m.shape[0] >= y_tr.size:
                    ex_m = ex_m[-y_tr.size :]
                exog_by_g[gv] = ex_m
                self._panel_last_exog_[gv] = ex_m[-1].copy() if ex_m.shape[0] > 0 else None
            else:
                exog_by_g[gv] = None
                self._panel_last_exog_[gv] = None

        return group_order, self._panel_series_, exog_by_g, exog_cols

    def _build_panel_lag_matrix(
        self,
        group_order: list[Any],
        series_by_g: dict[Any, np.ndarray],
        exog_by_g: dict[Any, Optional[np.ndarray]],
        lags: tuple[int, ...] | list[int],
        seasonal_periods: tuple[int, ...] | list[int] = (),
    ) -> tuple[np.ndarray, np.ndarray, list[int]]:
        X_parts: list[np.ndarray] = []
        y_parts: list[np.ndarray] = []
        all_lags_out: list[int] = []
        for g_idx, gv in enumerate(group_order):
            yg = series_by_g[gv]
            Xg, idxg, all_lags = _build_lag_matrix(yg, lags, seasonal_periods)
            if Xg.shape[0] == 0:
                continue
            all_lags_out = all_lags
            roll_m = self._compute_rolling_matrix(yg, idxg)
            if roll_m is not None:
                Xg = np.column_stack([Xg, roll_m])
            ex_m = exog_by_g.get(gv)
            if ex_m is not None and ex_m.shape[0] >= yg.size:
                Xg = np.column_stack([Xg, ex_m[idxg]])
            g_col_arr = np.full((Xg.shape[0], 1), float(g_idx), dtype=np.float64)
            Xg = np.column_stack([Xg, g_col_arr])
            X_parts.append(Xg)
            y_parts.append(yg[idxg])
        if not X_parts:
            raise ValueError("TabularForecasterBase: no panel group had enough rows for configured lags")
        return np.vstack(X_parts), np.concatenate(y_parts), all_lags_out

    def _format_panel_forecast(self, raw_preds_by_g: dict[Any, np.ndarray], steps: int):
        from cadw.dataframe import CadwDataFrame
        from cadw.dataset import Dataset
        import tempfile

        g_out: list[Any] = []
        s_out: list[int] = []
        v_out: list[float] = []
        for gv in self._panel_groups_:
            p_raw = np.asarray(raw_preds_by_g[gv], dtype=np.float64)
            trs = self._panel_transforms_.get(gv, [])
            cur = p_raw
            for tr in reversed(trs):
                cur = tr.inverse_transform(cur, steps=steps)
            for h_i in range(steps):
                g_out.append(gv)
                s_out.append(h_i + 1)
                v_out.append(float(cur[h_i]))

        out_tbl = pa.table({
            self._panel_group_col_: pa.array(g_out),
            "step": pa.array(s_out, type=pa.int64()),
            self.output_col: pa.array(v_out, type=pa.float64()),
        })
        ds = Dataset.from_batches(out_tbl.schema, out_tbl.to_batches(), tempfile.mkdtemp(prefix="cadw_panel_fc_"))
        return CadwDataFrame(ds, memory_guard=getattr(self, "_memory_guard", None))

    def feature_steps_bytes(self, dc=None) -> int:
        total = 0
        for step in self.feature_steps:
            if hasattr(step, "estimate_state_bytes"):
                total += int(step.estimate_state_bytes(dc))
        return total


from .gbdt_forecaster import (  # noqa: E402, F401
    GBDTForecaster,
    _NumpyReg,
    _build_lag_matrix,
)


# ==================== forecaster registry ====================

def get_forecaster(name, **kwargs):
    """Return a fresh forecaster by short name ('naive', 'sarima', 'gbdt').

    Registry used by CadwDataFrame.ts.fit_forecaster and the accessor.
    """
    n = str(name).lower()
    if n == 'naive':
        return NaiveForecaster(**kwargs)
    if n == 'sarima':
        return SARIMAForecaster(**kwargs)
    if n == 'gbdt':
        return GBDTForecaster(**kwargs)
    raise ValueError(
        f"get_forecaster: unknown name {name!r}; "
        f"valid: 'naive', 'sarima', 'gbdt'"
    )


__all__ = [
    "ForecasterBase",
    "TabularForecasterBase",
    "NaiveForecaster",
    "SARIMAForecaster",
    "GBDTForecaster",
    "get_forecaster",
]


