"""Heterogeneous Out-of-Core Ranking & Recommendation Ensemble.

Combines diverse ranking/recsys models (e.g., PairwiseLogistic + LambdaMART +
ListNet for Learning-to-Rank, or ALS + HybridMF for Recommendation Systems)
via streaming O(1) Welford z-score calibration via ReduceOp and weighted blending.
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


def _clone_ranker(est: Any) -> Any:
    if hasattr(est, "to_dict") and hasattr(type(est), "from_dict"):
        d = est.to_dict()
        d.pop("fitted", None)
        d.pop("state", None)
        return type(est).from_dict(d)
    return copy.deepcopy(est)


def _infer_score_col(est: Any) -> str:
    for attr in ("_output_col", "output_col", "_score_col", "score_col"):
        val = getattr(est, attr, None)
        if val:
            return str(val)
    return "score"


def _default_ltr_rankers(
    X_cols: Optional[Sequence[str]],
    query_col: str,
    y_col: Optional[str],
    batch_size: Optional[int],
) -> list[tuple[str, Any]]:
    from cadw.ml.lambdamart import LambdaMART
    from cadw.ml.listnet import ListNet
    from cadw.ml.pairwise_logistic import PairwiseLogistic

    cols = list(X_cols) if X_cols is not None else None
    return [
        (
            "pairwise_logistic",
            PairwiseLogistic(
                X_cols=cols,
                qid_col=query_col,
                relevance_col=y_col,
                n_epochs=15,
                batch_size=batch_size,
                output_col="score_pw",
            ),
        ),
        (
            "lambdamart",
            LambdaMART(
                X_cols=cols,
                y_col=y_col,
                query_col=query_col,
                n_estimators=30,
                max_depth=3,
                batch_size=batch_size,
                output_col="score_lm",
            ),
        ),
        (
            "listnet",
            ListNet(
                X_cols=cols,
                qid_col=query_col,
                relevance_col=y_col,
                n_epochs=15,
                batch_size=batch_size,
                output_col="score_ln",
            ),
        ),
    ]


class RankBlendEnsemble(Model):
    """Heterogeneous out-of-core ranking & recommendation ensemble step.

    Combines diverse rankers/recommenders (e.g., PairwiseLogistic + LambdaMART +
    ListNet for LTR, or ALS + HybridMF for RecSys), calibrates per-model score
    scales via O(1) Welford ReduceOp, and streams weighted blended scores.
    """

    is_barrier = True
    cadw_function = "fit_rank_ensemble"

    __slots__ = (
        "_X_cols",
        "_y_col",
        "_query_col",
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
        y_col: Optional[str] = None,
        *,
        query_col: str = "query_id",
        models: Optional[Sequence[tuple[str, Any]]] = None,
        weights: Optional[Sequence[float]] = None,
        batch_size: Optional[int] = None,
        output_col: str = "score",
    ) -> None:
        if isinstance(X_cols, str):
            self._X_cols: Optional[list[str]] = [X_cols]
        elif X_cols is not None:
            self._X_cols = list(X_cols)
        else:
            self._X_cols = None

        self._y_col: Optional[str] = str(y_col) if y_col is not None else None
        self._query_col = str(query_col)
        self._model_specs: Optional[list[tuple[str, Any]]] = (
            [(str(n), est) for n, est in models] if models is not None else None
        )
        self._weights: Optional[list[float]] = [float(w) for w in weights] if weights is not None else None
        self._batch_size = batch_size
        self._output_col = str(output_col)

        self._fitted_models: list[tuple[str, Any, str]] = []
        self._score_stats: list[tuple[float, float]] = []

    @property
    def models_(self) -> list[tuple[str, Any]]:
        return [(name, est) for name, est, _ in self._fitted_models]

    def _normalized_weights(self, m: int) -> np.ndarray:
        if self._weights is None:
            return np.full(m, 1.0 / m, dtype=np.float64)
        if len(self._weights) != m:
            raise ValueError(f"RankBlendEnsemble: len(weights)={len(self._weights)} != n_models={m}")
        w = np.asarray(self._weights, dtype=np.float64)
        s = float(w.sum())
        if s <= 0.0:
            raise ValueError("RankBlendEnsemble: sum of weights must be positive")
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
            else _default_ltr_rankers(self._X_cols, self._query_col, self._y_col, self._batch_size)
        )
        if not raw_specs:
            raise ValueError("RankBlendEnsemble: models must be non-empty")

        fitted: list[tuple[str, Any, str]] = []
        stats: list[tuple[float, float]] = []

        for name, est in raw_specs:
            clone = _clone_ranker(est)
            if self._X_cols is not None and hasattr(clone, "_X_cols") and getattr(clone, "_X_cols") is None:
                clone._X_cols = list(self._X_cols)
            if self._y_col is not None:
                if hasattr(clone, "_y_col") and getattr(clone, "_y_col") is None:
                    clone._y_col = self._y_col
                if hasattr(clone, "_relevance_col") and getattr(clone, "_relevance_col") is None:
                    clone._relevance_col = self._y_col
            try:
                if self._y_col is not None:
                    clone.fit(df, target=self._y_col, memory_guard=mg)
                else:
                    clone.fit(df, memory_guard=mg)
            except TypeError:
                try:
                    clone.fit(df, memory_guard=mg)
                except TypeError:
                    clone.fit(df)

            sc = _infer_score_col(clone)
            pred_df = clone.predict(df)

            def _iter_sc(pdf=pred_df, col=sc):
                schema = pa.schema([pa.field("s", pa.float64())])
                for b in pdf._iter_filtered_batches():
                    arr = b.column(col).to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
                    yield pa.RecordBatch.from_arrays([pa.array(arr, type=pa.float64())], schema=schema)

            mean_s, std_s = reduce(_iter_sc(), _MomentsOp(), mg, log=False)
            fitted.append((str(name), clone, sc))
            stats.append((mean_s, std_s))

        self._fitted_models = fitted
        self._score_stats = stats
        self._fitted_ = True
        return self

    def predict(self, df):
        if not getattr(self, "_fitted_", False):
            raise RuntimeError("RankBlendEnsemble: call fit() before predict()")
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
                mg.check_batch(orig_b, name="rank_ensemble.predict", extra_factor=2.0)
                n_b = orig_b.num_rows
                member_batches = [next(it) for it in iters]
                if n_b == 0:
                    continue
                z_mat = np.empty((n_b, m), dtype=np.float64)
                for j, ((_, _, sc), (mean_s, std_s), mb) in enumerate(
                    zip(self._fitted_models, self._score_stats, member_batches)
                ):
                    raw = mb.column(sc).to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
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
        for name, est, sc in self._fitted_models:
            cls = type(est)
            members.append({
                "name": name,
                "module": cls.__module__,
                "qualname": cls.__name__,
                "score_col": sc,
                "state": est.to_dict() if hasattr(est, "to_dict") else {},
            })
        return {
            "X_cols": list(self._X_cols) if self._X_cols is not None else None,
            "y_col": self._y_col,
            "query_col": self._query_col,
            "weights": list(self._weights) if self._weights is not None else None,
            "batch_size": self._batch_size,
            "output_col": self._output_col,
            "fitted": bool(getattr(self, "_fitted_", False)),
            "models": members,
            "score_stats": [list(s) for s in self._score_stats],
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "RankBlendEnsemble":
        if "state" in d and isinstance(d["state"], dict):
            merged = dict(d)
            merged.update(d["state"])
            d = merged
        obj = cls(
            X_cols=d.get("X_cols"),
            y_col=d.get("y_col"),
            query_col=d.get("query_col", "query_id"),
            weights=d.get("weights"),
            batch_size=d.get("batch_size"),
            output_col=d.get("output_col", "score"),
        )
        fitted_list: list[tuple[str, Any, str]] = []
        for item in d.get("models", []):
            mod = importlib.import_module(item["module"])
            est_cls = getattr(mod, item["qualname"])
            est = est_cls.from_dict(item.get("state", {}))
            fitted_list.append((item["name"], est, item["score_col"]))
        obj._fitted_models = fitted_list
        obj._score_stats = [(float(m), float(s)) for m, s in d.get("score_stats", [])]
        obj._fitted_ = bool(d.get("fitted", False))
        return obj


def fit_rank_ensemble(
    df,
    X_cols: Optional[Sequence[str] | str] = None,
    y_col: Optional[str] = None,
    *,
    query_col: str = "query_id",
    models: Optional[Sequence[tuple[str, Any]]] = None,
    weights: Optional[Sequence[float]] = None,
    batch_size: Optional[int] = None,
    output_col: str = "score",
    memory_guard: Optional[MemoryGuard] = None,
) -> RankBlendEnsemble:
    """Fit a heterogeneous out-of-core RankBlendEnsemble on CadwDataFrame."""
    ens = RankBlendEnsemble(
        X_cols=X_cols,
        y_col=y_col,
        query_col=query_col,
        models=models,
        weights=weights,
        batch_size=batch_size,
        output_col=output_col,
    )
    return ens.fit(df, target=y_col, memory_guard=memory_guard)

from cadw.pipeline import register_step_type as _register_step_type

_register_step_type("RankBlendEnsemble", RankBlendEnsemble)
