"""Agglomerative hierarchical clustering (bottom-up).

Sklearn parity: sklearn.cluster.AgglomerativeClustering for all four
linkages (ward, complete, average, single) via scipy.cluster.hierarchy
dense linkage.

OOC (Pattern #3 intrinsic — dense linkage O(n^2)):
  - All linkages: scipy dense linkage matrix O(n^2).
  - refuse_at_guard {n: 5000}.
  - Approximate single-linkage via k-NN graph + MST deferred to
    v0.9.216+ (opt-in mode='approx'; HDBSCAN-style approximation,
    loses exact sklearn parity for high k_neighbors).

Honest status: debt (dense O(n^2) intrinsic).

Reference: Ward 1963; scipy.cluster.hierarchy.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import sys as _sys
from typing import Optional, Sequence

import numpy as np
import pyarrow as pa

from cadw.core.memory_guard import MemoryGuard, MemoryLimitExceeded
from cadw.dataset import Dataset
from cadw.ml._logging import log_fit
from cadw.ops.batch import batch_to_float64_matrix as _batch_to_X
from cadw.steps.base import Model


_MAX_N_DENSE = 5000  # scipy dense linkage O(n^2)


def _state_bytes_recursive(obj, seen=None) -> int:
    """Honest state_bytes for Python containers + numpy arrays."""
    if seen is None:
        seen = set()
    if id(obj) in seen:
        return 0
    seen.add(id(obj))
    if isinstance(obj, dict):
        return (
            _sys.getsizeof(obj)
            + sum(
                _sys.getsizeof(k) + _state_bytes_recursive(v, seen)
                for k, v in obj.items()
            )
        )
    if isinstance(obj, (list, tuple)):
        return _sys.getsizeof(obj) + sum(
            _state_bytes_recursive(v, seen) for v in obj
        )
    if isinstance(obj, np.ndarray):
        return int(obj.nbytes)
    return _sys.getsizeof(obj)


@dataclass
class AgglomerativeResult:
    """Legacy result container for fit_agglomerative compatibility."""
    labels_: Optional[np.ndarray] = None
    n_clusters_: int = 0
    linkage_: str = "ward"
    n_train_: int = 0
    X_cols: list = field(default_factory=list)

    def state_nbytes(self) -> int:
        sz = 256
        if self.labels_ is not None:
            sz += int(self.labels_.nbytes)
        return int(sz)

    def to_dict(self) -> dict:
        return {
            "n_clusters": int(self.n_clusters_),
            "linkage": self.linkage_,
            "n_train": int(self.n_train_),
        }


class AgglomerativeClustering(Model):
    """Agglomerative hierarchical clustering step (Pattern A — inline).

    - fit(df, target=None) -> self: computes dense linkage on X_cols, stores
      training labels_ and cluster centroids_ for inductive predict(df).
    - predict(df) -> CadwDataFrame: assigns nearest cluster centroid to rows
      and appends `{output_col}` (int64).
    - to_dict() / from_dict(d) — JSON-compatible state serialization.
    """
    _layer = "intrinsic"
    is_barrier = True
    cadw_function = "fit_agglomerative"

    __slots__ = (
        "_X_cols",
        "_n_clusters",
        "_linkage",
        "_metric",
        "_batch_size",
        "_output_col",
        "_labels",
        "_centroids",
        "_n_clusters_actual",
        "_n_train",
    )

    def __init__(
        self,
        X_cols: Optional[Sequence[str]] = None,
        *,
        n_clusters: int = 2,
        linkage: str = "ward",
        metric: str = "euclidean",
        batch_size: Optional[int] = None,
        output_col: str = "cluster",
    ) -> None:
        if isinstance(X_cols, str):
            X_cols = [X_cols]
        if n_clusters < 2:
            raise ValueError(
                f"AgglomerativeClustering: n_clusters must be >= 2; "
                f"got {n_clusters}"
            )
        if linkage not in ("single", "ward", "complete", "average"):
            raise ValueError(
                f"AgglomerativeClustering: linkage must be "
                f"single|ward|complete|average; got {linkage!r}"
            )
        if metric != "euclidean":
            raise ValueError(
                f"AgglomerativeClustering: metric 'euclidean' only "
                f"(others deferred); got {metric!r}"
            )
        self._X_cols: Optional[list[str]] = (
            list(X_cols) if X_cols is not None else None
        )
        self._n_clusters = int(n_clusters)
        self._linkage = linkage
        self._metric = metric
        self._batch_size = batch_size
        self._output_col = str(output_col)

        self._labels: Optional[np.ndarray] = None
        self._centroids: Optional[np.ndarray] = None
        self._n_clusters_actual: int = 0
        self._n_train: int = 0

    @property
    def labels_(self) -> Optional[np.ndarray]:
        return self._labels

    @property
    def centroids_(self) -> Optional[np.ndarray]:
        return self._centroids

    @property
    def n_clusters_(self) -> int:
        return self._n_clusters_actual

    @property
    def n_train_(self) -> int:
        return self._n_train

    def _resolve_cols(self, df) -> list[str]:
        if self._X_cols is not None:
            if not self._X_cols:
                raise ValueError("AgglomerativeClustering: X_cols is empty")
            missing = [c for c in self._X_cols if c not in df.columns]
            if missing:
                raise KeyError(
                    f"AgglomerativeClustering: columns missing: {missing}"
                )
            return list(self._X_cols)
        cols = []
        for c in df.columns:
            t = df._dataset.schema.field(c).type
            if pa.types.is_integer(t) or pa.types.is_floating(t):
                cols.append(c)
        if not cols:
            raise ValueError("AgglomerativeClustering: X_cols is empty")
        return cols

    def fit(self, df, target=None, *, memory_guard: Optional[MemoryGuard] = None):
        cols = self._resolve_cols(df)
        self._X_cols = cols

        mg = memory_guard or getattr(df, "_memory_guard", None)
        n = int(df.count())
        d = len(cols)
        if n < 1:
            raise ValueError("AgglomerativeClustering: empty df")
        if n <= self._n_clusters:
            raise ValueError(
                f"AgglomerativeClustering: n={n} must be > "
                f"n_clusters={self._n_clusters}"
            )

        if n > _MAX_N_DENSE:
            raise MemoryLimitExceeded(
                f"AgglomerativeClustering: n={n} > {_MAX_N_DENSE} (dense scipy "
                f"linkage O(n^2) intrinsic). Options: (a) subsample df; "
                f"(b) use MiniBatchKMeans (approximate); "
                f"(c) wait for v0.9.216+ approximate single-linkage "
                f"(k-NN graph + MST, opt-in mode='approx').",
                model="AgglomerativeClustering",
                params={"n": n, "linkage": self._linkage},
            )

        bs = self._batch_size
        if bs is None:
            bs = max(1, min(n, 1000))
        bs = max(1, min(int(bs), n))

        # State: X (n*d) + linkage (n^2)
        state_est = n * d * 8 + n * n * 8 + 256
        if mg is not None and hasattr(mg, "check_state"):
            mg.check_state(state_est, name="agglomerative.state")

        X_parts = []
        for b in df._iter_filtered_batches(batch_size=bs):
            if mg is not None and hasattr(mg, "check_batch"):
                mg.check_batch(b, name="agglomerative.X", extra_factor=2.0)
            X_parts.append(_batch_to_X(b, cols))
        X = (
            np.vstack(X_parts)
            if len(X_parts) > 1
            else X_parts[0]
            if X_parts
            else np.empty((0, d), dtype=np.float64)
        )
        if np.isnan(X).any():
            raise ValueError(
                "AgglomerativeClustering: X contains NaN; impute first"
            )

        from scipy.cluster.hierarchy import fcluster as _scipy_fcluster
        from scipy.cluster.hierarchy import linkage as _scipy_linkage

        Z = _scipy_linkage(X, method=self._linkage, metric=self._metric)
        labels_arr = _scipy_fcluster(
            Z, t=self._n_clusters, criterion="maxclust"
        )
        labels_arr = labels_arr.astype(np.int64) - 1
        n_actual = int(len(np.unique(labels_arr)))

        centroids = np.zeros((n_actual, d), dtype=np.float64)
        for k in range(n_actual):
            mask = labels_arr == k
            if np.any(mask):
                centroids[k] = X[mask].mean(axis=0)

        self._labels = labels_arr
        self._centroids = centroids
        self._n_clusters_actual = n_actual
        self._n_train = int(n)
        self._fitted_ = True

        try:
            log_fit("agglomerative", state_bytes=self.state_bytes())
        except Exception:
            pass

        return self

    def predict(self, df):
        assert self._X_cols is not None
        self._ensure_ready_for("predict")
        assert self._X_cols is not None
        self._ensure_input_columns(
            self._X_cols, df._columns, operation="predict"
        )
        from cadw.dataframe import CadwDataFrame

        orig_schema = df._dataset.schema
        assert orig_schema is not None
        out_fields = [orig_schema.field(c) for c in df._columns]
        out_fields.append(pa.field(self._output_col, pa.int64(), nullable=True))
        out_schema = pa.schema(out_fields)

        cols = self._X_cols
        centroids = self._centroids

        def _iter_pred():
            for b in df._iter_filtered_batches():
                Xm = _batch_to_X(b, cols)
                if np.isnan(Xm).any():
                    raise ValueError(
                        "AgglomerativeClustering.predict: X contains NaN; "
                        "impute first"
                    )
                assert centroids is not None
                diffs = Xm[:, None, :] - centroids[None, :, :]
                dists = np.sum(diffs * diffs, axis=2)
                pred = np.argmin(dists, axis=1).astype(np.int64)
                arrays = [b.column(c) for c in df._columns]
                arrays.append(pa.array(pred, type=pa.int64()))
                yield pa.RecordBatch.from_arrays(arrays, schema=out_schema)

        new_ds = Dataset.from_batches(
            out_schema, _iter_pred(), df._new_dataset_dir()
        )
        return CadwDataFrame(
            new_ds,
            memory_guard=df._memory_guard,
            spill_dir=df._spill_dir,
        )

    def estimate_state_bytes(self, dc) -> int:
        from cadw.core.yaml_formula_model import estimate_card_state_bytes

        d = len(self._X_cols) if self._X_cols is not None else len(dc.schema)
        return estimate_card_state_bytes(
            "fit_agglomerative", dc, d_override=d
        )

    def state_bytes(self) -> int:
        if self._labels is None:
            return 0
        return (
            _state_bytes_recursive(self._X_cols)
            + _state_bytes_recursive(self._labels)
            + _state_bytes_recursive(self._centroids)
        )

    def to_dict(self) -> dict:
        return {
            "X_cols": self._X_cols,
            "n_clusters": self._n_clusters,
            "linkage": self._linkage,
            "metric": self._metric,
            "batch_size": self._batch_size,
            "output_col": self._output_col,
            "labels": self._labels.tolist() if self._labels is not None else None,
            "centroids": (
                self._centroids.tolist() if self._centroids is not None else None
            ),
            "n_clusters_actual": self._n_clusters_actual,
            "n_train": self._n_train,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "AgglomerativeClustering":
        obj = cls(
            X_cols=d.get("X_cols"),
            n_clusters=d.get("n_clusters", 2),
            linkage=d.get("linkage", "ward"),
            metric=d.get("metric", "euclidean"),
            batch_size=d.get("batch_size"),
            output_col=d.get("output_col", "cluster"),
        )
        if d.get("labels") is not None:
            obj._labels = np.asarray(d["labels"], dtype=np.int64)
            obj._centroids = np.asarray(d["centroids"], dtype=np.float64)
            obj._n_clusters_actual = int(
                d.get("n_clusters_actual", len(obj._centroids))
            )
            obj._n_train = int(d.get("n_train", len(obj._labels)))
            obj._fitted_ = True
        return obj


def fit_agglomerative(
    df,
    X_cols,
    *,
    n_clusters: int = 2,
    linkage: str = "ward",
    metric: str = "euclidean",
    batch_size: Optional[int] = None,
    memory_guard: Optional[MemoryGuard] = None,
) -> AgglomerativeResult:
    """Agglomerative hierarchical clustering (dense scipy linkage).

    Compatibility wrapper around AgglomerativeClustering.
    """
    if not X_cols:
        raise ValueError("fit_agglomerative: X_cols is empty")
    model = AgglomerativeClustering(
        X_cols=X_cols,
        n_clusters=n_clusters,
        linkage=linkage,
        metric=metric,
        batch_size=batch_size,
    )
    model.fit(df, memory_guard=memory_guard)
    return AgglomerativeResult(
        labels_=model.labels_,
        n_clusters_=model.n_clusters_,
        linkage_=linkage,
        n_train_=model.n_train_,
        X_cols=list(X_cols),
    )


def _register_agglomerative():
    """Register AgglomerativeClustering with Pipeline step registry."""
    try:
        from cadw.pipeline import register_step_type
    except Exception:
        return
    try:
        register_step_type(AgglomerativeClustering.__name__, AgglomerativeClustering)
    except Exception:
        pass


_register_agglomerative()
