"""KMeansOnly baseline (B6 consensus baseline).

Single-run KMeans baseline — what consensus must beat. Thin wrapper
over fit_kmeans (verified). No cross-algorithm agreement; just the
plain KMeans result.

OOC (Pattern #1 batch-layer, axis=n):
  state = O(k*d) (centroids + inertia); independent of n.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np
import pyarrow as pa

from cadw.core.memory_guard import MemoryGuard
from cadw.dataset import Dataset
from cadw.ml import fit_kmeans
from cadw.ml._logging import log_fit
from cadw.steps.base import Model


@dataclass
class KMeansOnlyResult:
    """KMeansOnly baseline result.

    labels_: (n,) int64 (via fit_kmeans.predict)
    cluster_centers_: (k, d) f64
    k: int
    X_cols: list
    """
    labels_: Optional[np.ndarray] = None
    cluster_centers_: Optional[np.ndarray] = None
    k: int = 0
    X_cols: list = field(default_factory=list)
    n_train_: int = 0

    def state_nbytes(self) -> int:
        sz = 256
        if self.cluster_centers_ is not None:
            sz += int(self.cluster_centers_.nbytes)
        if self.labels_ is not None:
            sz += int(self.labels_.nbytes)
        return int(sz)

    def to_dict(self) -> dict:
        return {"k": int(self.k), "n_train": int(self.n_train_)}


def fit_kmeans_only(
    df,
    X_cols,
    *,
    k: int = 8,
    n_init: int = 10,
    max_iter: int = 300,
    tol: float = 1e-4,
    seed: int = 42,
    batch_size: Optional[int] = None,
    memory_guard: Optional[MemoryGuard] = None,
) -> KMeansOnlyResult:
    """KMeansOnly baseline (thin wrapper over fit_kmeans).

    OOC: state = O(k*d) via fit_kmeans (Pattern #1).
    """
    if k < 1:
        raise ValueError(f"fit_kmeans_only: k must be >= 1; got {k}")
    if not X_cols:
        raise ValueError("fit_kmeans_only: X_cols is empty")

    mg = memory_guard or getattr(df, "_memory_guard", None)
    km = fit_kmeans(df, X_cols, k=k, n_init=n_init, max_iter=max_iter,
                     tol=tol, seed=seed, batch_size=batch_size,
                     memory_guard=mg)

    # Extract labels via chunked predict
    if mg is not None and hasattr(mg, "check_state"):
        mg.check_state(int(df.count()) * 8, name="kmeans_only.labels")
    labels_parts = []
    for b in df._iter_filtered_batches(batch_size=batch_size):
        X_b = np.column_stack([
            b.column(c).to_numpy(zero_copy_only=False).astype(
                np.float64, copy=False)
            for c in X_cols
        ])
        labels_parts.append(km.predict(X_b))
    labels = (np.concatenate(labels_parts) if labels_parts
              else np.empty(0, dtype=np.int64))

    return KMeansOnlyResult(
        labels_=labels,
        cluster_centers_=km.cluster_centers_.copy(),
        k=int(k),
        X_cols=list(X_cols),
        n_train_=int(df.count()),
    )

class KMeansOnly(Model):
    """Single-run KMeans baseline clustering step (Pattern A — inline).

    - fit(df, target=None) -> self: fits cluster centroids via `fit_kmeans`
      with `O(k * d)` state (`cluster_centers_`, `inertia_`).
    - predict(df) -> CadwDataFrame: streams batches out-of-core and appends
      nearest cluster assignments `{output_col}` (`int64`).
    - to_dict() / from_dict(d) — JSON-compatible state serialization.
    """
    is_barrier = True
    cadw_function = "fit_kmeans_only"

    __slots__ = (
        "_X_cols",
        "_k",
        "_n_init",
        "_max_iter",
        "_tol",
        "_seed",
        "_batch_size",
        "_output_col",
        "_cluster_centers",
        "_inertia",
        "_n_train",
    )

    def __init__(
        self,
        X_cols: Optional[Sequence[str] | str] = None,
        *,
        k: int = 8,
        n_init: int = 10,
        max_iter: int = 300,
        tol: float = 1e-4,
        seed: int = 42,
        batch_size: Optional[int] = None,
        output_col: str = "cluster",
    ) -> None:
        if int(k) < 1:
            raise ValueError(f"KMeansOnly: k must be >= 1; got {k}")
        if isinstance(X_cols, str):
            self._X_cols: Optional[list[str]] = [X_cols]
        elif X_cols is not None:
            self._X_cols = list(X_cols)
        else:
            self._X_cols = None

        self._k = int(k)
        self._n_init = int(n_init)
        self._max_iter = int(max_iter)
        self._tol = float(tol)
        self._seed = int(seed)
        self._batch_size = batch_size
        self._output_col = str(output_col)

        self._cluster_centers: Optional[np.ndarray] = None
        self._inertia: float = float("nan")
        self._n_train: int = 0

    @property
    def cluster_centers_(self) -> Optional[np.ndarray]:
        return self._cluster_centers

    @property
    def inertia_(self) -> float:
        return self._inertia

    @property
    def n_train_(self) -> int:
        return self._n_train

    def _resolve_cols(self, df, target=None) -> list[str]:
        if self._X_cols is not None:
            cols = list(self._X_cols)
        else:
            orig_schema = df._dataset.schema
            assert orig_schema is not None
            cols = []
            for c in df._columns:
                if target is not None and c == target:
                    continue
                t = orig_schema.field(c).type
                if pa.types.is_integer(t) or pa.types.is_floating(t):
                    cols.append(c)
        if not cols:
            raise ValueError("KMeansOnly: X_cols is empty")
        for c in cols:
            if c not in df._columns:
                raise KeyError(f"KMeansOnly: column {c!r} not in {df._columns}")
        return cols

    def _assign_labels(self, X: np.ndarray) -> np.ndarray:
        assert self._cluster_centers is not None
        diff = X[:, None, :] - self._cluster_centers[None, :, :]
        d2 = (diff * diff).sum(axis=2)
        return np.asarray(d2.argmin(axis=1), dtype=np.int64)

    def fit(self, df, target=None, *, memory_guard: Optional[MemoryGuard] = None):
        cols = self._resolve_cols(df, target=target)
        self._X_cols = cols
        mg = memory_guard if memory_guard is not None else getattr(df, "_memory_guard", None)

        km = fit_kmeans(
            df,
            cols,
            k=self._k,
            n_init=self._n_init,
            max_iter=self._max_iter,
            tol=self._tol,
            seed=self._seed,
            batch_size=self._batch_size,
            memory_guard=mg,
        )
        self._cluster_centers = np.asarray(km.cluster_centers_, dtype=np.float64).copy()
        self._inertia = float(km.inertia_)
        self._n_train = int(km.n_rows_)
        self._fitted_ = True

        try:
            log_fit(
                "kmeans_only",
                loss=self._inertia,
                state_bytes=self.state_bytes(),
            )
        except Exception:
            pass
        return self

    def predict(self, df):
        self._ensure_ready_for("predict")
        assert self._X_cols is not None and self._cluster_centers is not None
        self._ensure_input_columns(self._X_cols, df._columns, operation="predict")

        orig_schema = df._dataset.schema
        assert orig_schema is not None
        out_fields = [orig_schema.field(c) for c in df._columns]
        out_fields.append(pa.field(self._output_col, pa.int64(), nullable=True))
        out_schema = pa.schema(out_fields)

        cols = self._X_cols
        mg = getattr(df, "_memory_guard", None)

        def _iter_pred():
            for b in df._iter_filtered_batches(batch_size=self._batch_size):
                if mg is not None and hasattr(mg, "check_batch"):
                    mg.check_batch(b, name="kmeans_only.predict", extra_factor=2.0)
                X_b = np.column_stack([
                    b.column(c).cast(pa.float64(), safe=False).to_numpy(zero_copy_only=False)
                    for c in cols
                ])
                labels_b = self._assign_labels(X_b)
                arrays = [b.column(c) for c in df._columns]
                arrays.append(pa.array(labels_b, type=pa.int64()))
                yield pa.RecordBatch.from_arrays(arrays, schema=out_schema)

        new_ds = Dataset.from_batches(
            out_schema, _iter_pred(), df._new_dataset_dir()
        )
        return df.__class__(
            new_ds,
            memory_guard=df._memory_guard,
            spill_dir=df._spill_dir,
        )

    def predict_numpy(self, X: np.ndarray) -> np.ndarray:
        self._ensure_ready_for("predict_numpy")
        assert self._cluster_centers is not None
        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        return self._assign_labels(arr)

    def estimate_state_bytes(self, dc) -> int:
        from cadw.core.yaml_formula_model import estimate_card_state_bytes

        d = len(self._X_cols) if self._X_cols is not None else max(1, len(dc.schema))
        try:
            return int(
                estimate_card_state_bytes(
                    "fit_kmeans_only", dc, d_override=d, k=self._k
                )
            )
        except KeyError:
            return int(256 + self._k * d * 8)

    def state_bytes(self) -> int:
        if not self._fitted_ or self._cluster_centers is None:
            return 0
        cols_b = sum(len(c) + 56 for c in (self._X_cols or ())) + 64
        return int(256 + cols_b + self._cluster_centers.nbytes)

    def to_dict(self) -> dict:
        return {
            "X_cols": self._X_cols,
            "k": self._k,
            "n_init": self._n_init,
            "max_iter": self._max_iter,
            "tol": self._tol,
            "seed": self._seed,
            "batch_size": self._batch_size,
            "output_col": self._output_col,
            "inertia": self._inertia,
            "n_train": self._n_train,
            "cluster_centers": (
                self._cluster_centers.tolist()
                if self._cluster_centers is not None
                else None
            ),
            "fitted": bool(self._fitted_),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "KMeansOnly":
        obj = cls(
            X_cols=d.get("X_cols"),
            k=d.get("k", 8),
            n_init=d.get("n_init", 10),
            max_iter=d.get("max_iter", 300),
            tol=d.get("tol", 1e-4),
            seed=d.get("seed", 42),
            batch_size=d.get("batch_size"),
            output_col=d.get("output_col", "cluster"),
        )
        if d.get("fitted") and d.get("cluster_centers") is not None:
            obj._cluster_centers = np.asarray(d["cluster_centers"], dtype=np.float64)
            obj._inertia = float(d.get("inertia", float("nan")))
            obj._n_train = int(d.get("n_train", 0))
            obj._fitted_ = True
        return obj


def _register_kmeans_only():
    """Register KMeansOnly with Pipeline step registry."""
    try:
        from cadw.pipeline import register_step_type
    except Exception:
        return
    try:
        register_step_type(KMeansOnly.__name__, KMeansOnly)
    except Exception:
        pass


_register_kmeans_only()
