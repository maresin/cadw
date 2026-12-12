"""Heterogeneous Out-of-Core Causal Uplift Ensemble.

Combines diverse CATE / uplift estimators (by default: MetaLearner(kind='t') +
DRLearner [doubly-robust AIPW] + UpliftForest [causal trees]) via batched
weighted averaging on the native CATE scale.
"""
from __future__ import annotations

import copy
import importlib
from typing import Any, Optional, Sequence

import numpy as np
import pyarrow as pa

from cadw.core.memory_guard import MemoryGuard
from cadw.dataset import Dataset
from cadw.steps.base import Model

_HEADER_BYTES = 256


def _clone_uplift(est: Any) -> Any:
    if hasattr(est, "to_dict") and hasattr(type(est), "from_dict"):
        d = est.to_dict()
        d.pop("fitted", None)
        d.pop("state", None)
        return type(est).from_dict(d)
    return copy.deepcopy(est)


def _infer_cate_col(est: Any) -> str:
    for attr in ("_output_col", "output_col"):
        val = getattr(est, attr, None)
        if val:
            return str(val)
    cls_name = type(est).__name__
    if cls_name == "UpliftForest":
        return "uplift"
    if cls_name == "MetaLearner":
        return "cate"
    return "cate_pred"


def _default_uplift_models(
    X_cols: Optional[Sequence[str]],
    treatment_col: str,
    y_col: Optional[str],
    batch_size: Optional[int],
) -> list[tuple[str, Any]]:
    from cadw.ml.dr_learner import DRLearner
    from cadw.ml.meta_learners import MetaLearner
    from cadw.ml.uplift import UpliftForest

    cols = list(X_cols) if X_cols is not None else None
    return [
        (
            "t_learner",
            MetaLearner(
                X_cols=cols,
                treatment_col=treatment_col,
                y_col=y_col,
                kind="t",
                n_estimators=25,
                batch_size=batch_size,
                output_col="cate_t",
            ),
        ),
        (
            "dr_learner",
            DRLearner(
                X_cols=cols,
                treatment_col=treatment_col,
                outcome_col=y_col,
                batch_size=batch_size,
                output_col="cate_dr",
            ),
        ),
        (
            "uplift_forest",
            UpliftForest(
                X_cols=cols,
                treatment_col=treatment_col,
                y_col=y_col,
                n_estimators=25,
                batch_size=batch_size,
                output_col="cate_uf",
            ),
        ),
    ]


class UpliftEnsemble(Model):
    """Heterogeneous out-of-core causal uplift (CATE) ensemble step."""

    is_barrier = True
    cadw_function = "fit_uplift_ensemble"

    __slots__ = (
        "_X_cols",
        "_treatment_col",
        "_y_col",
        "_model_specs",
        "_weights",
        "_batch_size",
        "_output_col",
        "_fitted_models",
    )

    def __init__(
        self,
        X_cols: Optional[Sequence[str] | str] = None,
        treatment_col: str = "treatment",
        y_col: Optional[str] = None,
        *,
        models: Optional[Sequence[tuple[str, Any]]] = None,
        weights: Optional[Sequence[float]] = None,
        batch_size: Optional[int] = None,
        output_col: str = "cate_pred",
    ) -> None:
        if isinstance(X_cols, str):
            self._X_cols: Optional[list[str]] = [X_cols]
        elif X_cols is not None:
            self._X_cols = list(X_cols)
        else:
            self._X_cols = None

        self._treatment_col = str(treatment_col)
        self._y_col: Optional[str] = str(y_col) if y_col is not None else None
        self._model_specs: Optional[list[tuple[str, Any]]] = (
            [(str(n), est) for n, est in models] if models is not None else None
        )
        self._weights: Optional[list[float]] = [float(w) for w in weights] if weights is not None else None
        self._batch_size = batch_size
        self._output_col = str(output_col)

        self._fitted_models: list[tuple[str, Any, str]] = []

    @property
    def models_(self) -> list[tuple[str, Any]]:
        return [(name, est) for name, est, _ in self._fitted_models]

    def _normalized_weights(self, m: int) -> np.ndarray:
        if self._weights is None:
            return np.full(m, 1.0 / m, dtype=np.float64)
        if len(self._weights) != m:
            raise ValueError(f"UpliftEnsemble: len(weights)={len(self._weights)} != n_models={m}")
        w = np.asarray(self._weights, dtype=np.float64)
        s = float(w.sum())
        if s <= 0.0:
            raise ValueError("UpliftEnsemble: sum of weights must be positive")
        return w / s

    def fit(self, df, target=None, *, memory_guard: Optional[MemoryGuard] = None):
        y_c = self._y_col if self._y_col is not None else target
        if y_c is not None:
            self._y_col = str(y_c)
        mg = memory_guard if memory_guard is not None else getattr(df, "_memory_guard", None)
        if mg is None:
            mg = MemoryGuard(max_memory_mb=64)

        raw_specs = (
            self._model_specs
            if self._model_specs is not None
            else _default_uplift_models(self._X_cols, self._treatment_col, self._y_col, self._batch_size)
        )
        if not raw_specs:
            raise ValueError("UpliftEnsemble: models must be non-empty")

        fitted: list[tuple[str, Any, str]] = []
        for name, est in raw_specs:
            clone = _clone_uplift(est)
            if self._X_cols is not None and hasattr(clone, "_X_cols") and getattr(clone, "_X_cols") is None:
                clone._X_cols = list(self._X_cols)
            if self._y_col is not None:
                if hasattr(clone, "_y_col") and getattr(clone, "_y_col") is None:
                    clone._y_col = self._y_col
                if hasattr(clone, "_outcome_col") and getattr(clone, "_outcome_col") is None:
                    clone._outcome_col = self._y_col

            try:
                clone.fit(df, target=self._y_col, memory_guard=mg)
            except TypeError:
                try:
                    clone.fit(df, memory_guard=mg)
                except TypeError:
                    clone.fit(df)

            ccol = _infer_cate_col(clone)
            fitted.append((str(name), clone, ccol))

        self._fitted_models = fitted
        self._fitted_ = True
        return self

    def predict(self, df):
        if not getattr(self, "_fitted_", False):
            raise RuntimeError("UpliftEnsemble: call fit() before predict()")
        from cadw import CadwDataFrame
        mg = getattr(df, "_memory_guard", None) or MemoryGuard(max_memory_mb=64)
        m = len(self._fitted_models)
        weights = self._normalized_weights(m)

        pred_dfs = [est.predict(df) for _, est, _ in self._fitted_models]
        iters = [pdf._iter_filtered_batches() for pdf in pred_dfs]

        out_schema = pa.schema([
            *list(df._dataset.schema),
            pa.field(self._output_col, pa.float64()),
        ])

        def _iter_out():
            for orig_b in df._iter_filtered_batches():
                mg.check_batch(orig_b, name="uplift_ensemble.predict", extra_factor=2.0)
                n_b = orig_b.num_rows
                member_batches = [next(it) for it in iters]
                if n_b == 0:
                    continue
                cate_mat = np.empty((n_b, m), dtype=np.float64)
                for j, ((_, _, ccol), mb) in enumerate(zip(self._fitted_models, member_batches)):
                    cate_mat[:, j] = mb.column(ccol).to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
                blended = cate_mat @ weights
                arrays = [orig_b.column(c) for c in df._columns]
                arrays.append(pa.array(blended, type=pa.float64()))
                yield pa.RecordBatch.from_arrays(arrays, schema=out_schema)

        ds = Dataset.from_batches(out_schema, _iter_out(), df._new_dataset_dir())
        return CadwDataFrame(ds, memory_guard=mg, spill_dir=getattr(df, "_spill_dir", None))

    def estimate_state_bytes(self, dc=None) -> int:
        if dc is None:
            from cadw.core.models import DataChars
            dc = DataChars(n_rows=100, schema=pa.schema([]), row_size_bytes=32)
        total = _HEADER_BYTES + len(self._fitted_models) * 32
        for _, est, _ in self._fitted_models:
            fn = getattr(est, "estimate_state_bytes", None)
            if callable(fn):
                try:
                    total += int(fn(dc))  # type: ignore[arg-type]
                except TypeError:
                    total += int(fn())  # type: ignore[arg-type]
        return total

    def to_dict(self) -> dict[str, Any]:
        members = []
        for name, est, ccol in self._fitted_models:
            cls = type(est)
            members.append({
                "name": name,
                "module": cls.__module__,
                "qualname": cls.__name__,
                "cate_col": ccol,
                "state": est.to_dict() if hasattr(est, "to_dict") else {},
            })
        return {
            "X_cols": list(self._X_cols) if self._X_cols is not None else None,
            "treatment_col": self._treatment_col,
            "y_col": self._y_col,
            "weights": list(self._weights) if self._weights is not None else None,
            "batch_size": self._batch_size,
            "output_col": self._output_col,
            "fitted": bool(getattr(self, "_fitted_", False)),
            "models": members,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "UpliftEnsemble":
        if "state" in d and isinstance(d["state"], dict):
            merged = dict(d)
            merged.update(d["state"])
            d = merged
        obj = cls(
            X_cols=d.get("X_cols"),
            treatment_col=d.get("treatment_col", "treatment"),
            y_col=d.get("y_col"),
            weights=d.get("weights"),
            batch_size=d.get("batch_size"),
            output_col=d.get("output_col", "cate_pred"),
        )
        fitted_list: list[tuple[str, Any, str]] = []
        for item in d.get("models", []):
            mod = importlib.import_module(item["module"])
            est_cls = getattr(mod, item["qualname"])
            est = est_cls.from_dict(item.get("state", {}))
            fitted_list.append((item["name"], est, item["cate_col"]))
        obj._fitted_models = fitted_list
        obj._fitted_ = bool(d.get("fitted", False))
        return obj


def fit_uplift_ensemble(
    df,
    X_cols: Optional[Sequence[str] | str] = None,
    treatment_col: str = "treatment",
    y_col: Optional[str] = None,
    *,
    models: Optional[Sequence[tuple[str, Any]]] = None,
    weights: Optional[Sequence[float]] = None,
    batch_size: Optional[int] = None,
    output_col: str = "cate_pred",
    memory_guard: Optional[MemoryGuard] = None,
) -> UpliftEnsemble:
    """Fit a heterogeneous out-of-core UpliftEnsemble on CadwDataFrame."""
    ens = UpliftEnsemble(
        X_cols=X_cols,
        treatment_col=treatment_col,
        y_col=y_col,
        models=models,
        weights=weights,
        batch_size=batch_size,
        output_col=output_col,
    )
    return ens.fit(df, target=y_col, memory_guard=memory_guard)


from cadw.pipeline import register_step_type as _register_step_type
_register_step_type("UpliftEnsemble", UpliftEnsemble)
