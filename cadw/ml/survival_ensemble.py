"""Heterogeneous Out-of-Core Survival Analysis Ensemble.

Combines semi-parametric proportional hazards (CoxPH) and parametric
accelerated failure time (WeibullAFT) models via streaming O(1) Welford
z-score risk calibration via ReduceOp and weighted risk blending.
"""
from __future__ import annotations

import copy
import importlib
from typing import Any, Optional, Sequence

import numpy as np
import pyarrow as pa

from cadw.core.memory_guard import MemoryGuard
from cadw.dataset import Dataset
from cadw.ml.anomaly_ensemble import _MomentsOp
from cadw.ops.reduce import reduce
from cadw.steps.base import Model

_HEADER_BYTES = 256


def _clone_surv(est: Any) -> Any:
    if hasattr(est, "to_dict") and hasattr(type(est), "from_dict"):
        d = est.to_dict()
        d.pop("fitted", None)
        d.pop("state", None)
        return type(est).from_dict(d)
    return copy.deepcopy(est)


def _infer_surv_col_and_sign(est: Any) -> tuple[str, float]:
    cls_name = type(est).__name__
    for attr in ("_output_col", "output_col"):
        val = getattr(est, attr, None)
        if val:
            col = str(val)
            sign = -1.0 if ("time" in col or cls_name == "WeibullAFT") else 1.0
            return col, sign
    if cls_name == "WeibullAFT":
        return "median_time", -1.0
    return "risk_pred", 1.0


def _default_survival_models(
    X_cols: Optional[Sequence[str]],
    time_col: Optional[str],
    event_col: str,
    batch_size: Optional[int],
) -> list[tuple[str, Any, float]]:
    from cadw.ml.coxph import CoxPH
    from cadw.ml.weibull_aft import WeibullAFT

    cols = list(X_cols) if X_cols is not None else None
    return [
        (
            "coxph",
            CoxPH(
                X_cols=cols,
                time_col=time_col,
                event_col=event_col,
                batch_size=batch_size,
                output_col="risk_cox",
            ),
            1.0,
        ),
        (
            "weibull_aft",
            WeibullAFT(
                feature_cols=cols,
                time_col=time_col,
                event_col=event_col,
                batch_size=batch_size,
                output_col="median_time",
            ),
            -1.0,
        ),
    ]


class SurvivalEnsemble(Model):
    """Heterogeneous out-of-core survival analysis ensemble step."""

    is_barrier = True
    cadw_function = "fit_survival_ensemble"

    __slots__ = (
        "_X_cols",
        "_time_col",
        "_event_col",
        "_model_specs",
        "_weights",
        "_batch_size",
        "_output_col",
        "_fitted_models",
        "_score_stats",
    )

    def __init__(
        self,
        X_cols: Optional[Sequence[str] | str] = None,
        time_col: Optional[str] = None,
        event_col: str = "event",
        *,
        models: Optional[Sequence[tuple]] = None,
        weights: Optional[Sequence[float]] = None,
        batch_size: Optional[int] = None,
        output_col: str = "risk_pred",
    ) -> None:
        if isinstance(X_cols, str):
            self._X_cols: Optional[list[str]] = [X_cols]
        elif X_cols is not None:
            self._X_cols = list(X_cols)
        else:
            self._X_cols = None

        self._time_col: Optional[str] = str(time_col) if time_col is not None else None
        self._event_col = str(event_col)
        self._model_specs: Optional[list[tuple]] = list(models) if models is not None else None
        self._weights: Optional[list[float]] = [float(w) for w in weights] if weights is not None else None
        self._batch_size = batch_size
        self._output_col = str(output_col)

        self._fitted_models: list[tuple[str, Any, str, float]] = []
        self._score_stats: list[tuple[float, float]] = []

    @property
    def models_(self) -> list[tuple[str, Any]]:
        return [(name, est) for name, est, _, _ in self._fitted_models]

    def _normalized_weights(self, m: int) -> np.ndarray:
        if self._weights is None:
            return np.full(m, 1.0 / m, dtype=np.float64)
        if len(self._weights) != m:
            raise ValueError(f"SurvivalEnsemble: len(weights)={len(self._weights)} != n_models={m}")
        w = np.asarray(self._weights, dtype=np.float64)
        s = float(w.sum())
        if s <= 0.0:
            raise ValueError("SurvivalEnsemble: sum of weights must be positive")
        return w / s

    def fit(self, df, target=None, *, memory_guard: Optional[MemoryGuard] = None):
        t_col = self._time_col if self._time_col is not None else target
        if t_col is not None:
            self._time_col = str(t_col)
        mg = memory_guard if memory_guard is not None else getattr(df, "_memory_guard", None)
        if mg is None:
            mg = MemoryGuard(max_memory_mb=64)

        raw_specs = (
            self._model_specs
            if self._model_specs is not None
            else _default_survival_models(self._X_cols, self._time_col, self._event_col, self._batch_size)
        )
        if not raw_specs:
            raise ValueError("SurvivalEnsemble: models must be non-empty")

        fitted: list[tuple[str, Any, str, float]] = []
        stats: list[tuple[float, float]] = []

        for item in raw_specs:
            if len(item) == 2:
                name, est = item
                sc, sign = _infer_surv_col_and_sign(est)
            elif len(item) == 3:
                name, est, sign = item
                sc, _ = _infer_surv_col_and_sign(est)
                sign = float(sign)
            else:
                raise ValueError(f"SurvivalEnsemble: invalid model spec {item!r}")

            clone = _clone_surv(est)
            if self._X_cols is not None:
                if hasattr(clone, "_X_cols") and getattr(clone, "_X_cols") is None:
                    clone._X_cols = list(self._X_cols)
                if hasattr(clone, "_feature_cols") and getattr(clone, "_feature_cols") is None:
                    clone._feature_cols = list(self._X_cols)
            if self._time_col is not None and hasattr(clone, "_time_col") and getattr(clone, "_time_col") is None:
                clone._time_col = self._time_col

            try:
                clone.fit(df, target=self._time_col, memory_guard=mg)
            except TypeError:
                try:
                    clone.fit(df, memory_guard=mg)
                except TypeError:
                    clone.fit(df)

            pred_df = clone.predict(df)

            def _iter_sc(pdf=pred_df, col=sc, s=sign):
                schema = pa.schema([pa.field("s", pa.float64())])
                for b in pdf._iter_filtered_batches():
                    arr = b.column(col).to_numpy(zero_copy_only=False).astype(np.float64, copy=False) * s
                    yield pa.RecordBatch.from_arrays([pa.array(arr, type=pa.float64())], schema=schema)

            mean_s, std_s = reduce(_iter_sc(), _MomentsOp(), mg, log=False)
            fitted.append((str(name), clone, sc, float(sign)))
            stats.append((mean_s, std_s))

        self._fitted_models = fitted
        self._score_stats = stats
        self._fitted_ = True
        return self

    def predict(self, df):
        if not getattr(self, "_fitted_", False):
            raise RuntimeError("SurvivalEnsemble: call fit() before predict()")
        from cadw import CadwDataFrame
        mg = getattr(df, "_memory_guard", None) or MemoryGuard(max_memory_mb=64)
        m = len(self._fitted_models)
        weights = self._normalized_weights(m)

        pred_dfs = [est.predict(df) for _, est, _, _ in self._fitted_models]
        iters = [pdf._iter_filtered_batches() for pdf in pred_dfs]

        out_schema = pa.schema([
            *list(df._dataset.schema),
            pa.field(self._output_col, pa.float64()),
        ])

        def _iter_out():
            for orig_b in df._iter_filtered_batches():
                mg.check_batch(orig_b, name="survival_ensemble.predict", extra_factor=2.0)
                n_b = orig_b.num_rows
                member_batches = [next(it) for it in iters]
                if n_b == 0:
                    continue
                z_mat = np.empty((n_b, m), dtype=np.float64)
                for j, ((_, _, sc, sign), (mean_s, std_s), mb) in enumerate(
                    zip(self._fitted_models, self._score_stats, member_batches)
                ):
                    raw = mb.column(sc).to_numpy(zero_copy_only=False).astype(np.float64, copy=False) * sign
                    z_mat[:, j] = (raw - mean_s) / std_s
                blended = z_mat @ weights
                arrays = [orig_b.column(c) for c in df._columns]
                arrays.append(pa.array(blended, type=pa.float64()))
                yield pa.RecordBatch.from_arrays(arrays, schema=out_schema)

        ds = Dataset.from_batches(out_schema, _iter_out(), df._new_dataset_dir())
        return CadwDataFrame(ds, memory_guard=mg, spill_dir=getattr(df, "_spill_dir", None))

    def estimate_state_bytes(self, dc=None) -> int:
        if dc is None:
            from cadw.core.models import DataChars
            dc = DataChars(n_rows=100, schema=pa.schema([]), row_size_bytes=32)
        total = _HEADER_BYTES + len(self._score_stats) * 32
        for _, est, _, _ in self._fitted_models:
            fn = getattr(est, "estimate_state_bytes", None)
            if callable(fn):
                try:
                    total += int(fn(dc))  # type: ignore[arg-type]
                except TypeError:
                    total += int(fn())  # type: ignore[arg-type]
        return total

    def to_dict(self) -> dict[str, Any]:
        members = []
        for name, est, sc, sign in self._fitted_models:
            cls = type(est)
            members.append({
                "name": name,
                "module": cls.__module__,
                "qualname": cls.__name__,
                "score_col": sc,
                "sign": sign,
                "state": est.to_dict() if hasattr(est, "to_dict") else {},
            })
        return {
            "X_cols": list(self._X_cols) if self._X_cols is not None else None,
            "time_col": self._time_col,
            "event_col": self._event_col,
            "weights": list(self._weights) if self._weights is not None else None,
            "batch_size": self._batch_size,
            "output_col": self._output_col,
            "fitted": bool(getattr(self, "_fitted_", False)),
            "models": members,
            "score_stats": [list(s) for s in self._score_stats],
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "SurvivalEnsemble":
        if "state" in d and isinstance(d["state"], dict):
            merged = dict(d)
            merged.update(d["state"])
            d = merged
        obj = cls(
            X_cols=d.get("X_cols"),
            time_col=d.get("time_col"),
            event_col=d.get("event_col", "event"),
            weights=d.get("weights"),
            batch_size=d.get("batch_size"),
            output_col=d.get("output_col", "risk_pred"),
        )
        fitted_list: list[tuple[str, Any, str, float]] = []
        for item in d.get("models", []):
            mod = importlib.import_module(item["module"])
            est_cls = getattr(mod, item["qualname"])
            est = est_cls.from_dict(item.get("state", {}))
            fitted_list.append((item["name"], est, item["score_col"], float(item["sign"])))
        obj._fitted_models = fitted_list
        obj._score_stats = [(float(m), float(s)) for m, s in d.get("score_stats", [])]
        obj._fitted_ = bool(d.get("fitted", False))
        return obj


def fit_survival_ensemble(
    df,
    X_cols: Optional[Sequence[str] | str] = None,
    time_col: Optional[str] = None,
    event_col: str = "event",
    *,
    models: Optional[Sequence[tuple]] = None,
    weights: Optional[Sequence[float]] = None,
    batch_size: Optional[int] = None,
    output_col: str = "risk_pred",
    memory_guard: Optional[MemoryGuard] = None,
) -> SurvivalEnsemble:
    """Fit a heterogeneous out-of-core SurvivalEnsemble on CadwDataFrame."""
    ens = SurvivalEnsemble(
        X_cols=X_cols,
        time_col=time_col,
        event_col=event_col,
        models=models,
        weights=weights,
        batch_size=batch_size,
        output_col=output_col,
    )
    return ens.fit(df, target=time_col, memory_guard=memory_guard)


from cadw.pipeline import register_step_type as _register_step_type
_register_step_type("SurvivalEnsemble", SurvivalEnsemble)
