"""EuclideanKMeansZ (shape-based clustering, z-normalized).

KMeans on per-row z-normalized series with Euclidean distance.
Shape-aware baseline; ignores temporal shifts (unlike KShape which
uses SBD / cross-correlation).

OOC (Pattern #1 batch-layer, axis=n):
  z-normalize per row (in-memory transform per batch); fit_kmeans state
  O(k*d). Independent of n.

Reference: Paparrizos & Gravano 2015 (KShape paper §2.3; Euclidean z-norm
baseline for comparison).
"""
from __future__ import annotations

import shutil
import sys as _sys
import uuid
from dataclasses import dataclass, field
from pathlib import Path as _Path
from typing import Optional, Sequence

import numpy as np
import pyarrow as pa

from cadw.core.memory_guard import MemoryGuard
from cadw.dataset import Dataset
from cadw.ml import fit_kmeans
from cadw.ml._logging import log_fit
from cadw.ops.stats import znormalize_rows
from cadw.steps.base import Model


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
class EuclideanKMeansZResult:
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


def _batch_to_X(b, X_cols):
    arrs = []
    for c in X_cols:
        col = b.column(c)
        if not pa.types.is_floating(col.type):
            col = col.cast(pa.float64())
        arrs.append(
            col.to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
        )
    return np.column_stack(arrs) if arrs else np.empty((b.num_rows, 0))

class EuclideanKMeansZ(Model):
    """Shape-based KMeans on per-row z-normalized series (Pattern A — inline).

    - fit(df, target=None) -> self: z-normalizes rows per batch into a spilled
      memmap dataset, runs out-of-core KMeans, and stores cluster_centers_.
    - predict(df) -> CadwDataFrame: z-normalizes rows per batch and assigns each
      row to its nearest Euclidean centroid in z-space, appending `{output_col}`
      (int64) out-of-core.
    - to_dict() / from_dict(d) — JSON-compatible state serialization.
    """
    _layer = "intrinsic"
    is_barrier = True
    cadw_function = "fit_euclidean_kmeans_z"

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
        "_n_train",
    )

    def __init__(
        self,
        X_cols: Optional[Sequence[str]] = None,
        *,
        k: int = 8,
        n_init: int = 10,
        max_iter: int = 300,
        tol: float = 1e-4,
        seed: int = 42,
        batch_size: Optional[int] = None,
        output_col: str = "cluster",
    ) -> None:
        if isinstance(X_cols, str):
            X_cols = [X_cols]
        if int(k) < 1:
            raise ValueError(f"EuclideanKMeansZ: k must be >= 1; got {k}")
        self._X_cols: Optional[list[str]] = (
            list(X_cols) if X_cols is not None else None
        )
        self._k = int(k)
        self._n_init = int(n_init)
        self._max_iter = int(max_iter)
        self._tol = float(tol)
        self._seed = int(seed)
        self._batch_size = batch_size
        self._output_col = str(output_col)

        self._cluster_centers: Optional[np.ndarray] = None
        self._n_train: int = 0

    @property
    def cluster_centers_(self) -> Optional[np.ndarray]:
        return self._cluster_centers

    @property
    def k_(self) -> int:
        return self._k

    @property
    def n_train_(self) -> int:
        return self._n_train

    def _resolve_cols(self, df) -> list[str]:
        if self._X_cols is not None:
            if not self._X_cols:
                raise ValueError("EuclideanKMeansZ: X_cols is empty")
            missing = [c for c in self._X_cols if c not in df.columns]
            if missing:
                raise KeyError(
                    f"EuclideanKMeansZ: columns missing: {missing}"
                )
            return list(self._X_cols)
        cols = []
        for c in df.columns:
            t = df._dataset.schema.field(c).type
            if pa.types.is_integer(t) or pa.types.is_floating(t):
                cols.append(c)
        if not cols:
            raise ValueError("EuclideanKMeansZ: X_cols is empty")
        return cols

    def _fit_with_labels(
        self, df, *, memory_guard: Optional[MemoryGuard] = None
    ) -> np.ndarray:
        cols = self._resolve_cols(df)
        self._X_cols = cols

        mg = memory_guard or getattr(df, "_memory_guard", None)
        n = int(df.count())
        if n < 1:
            raise ValueError("EuclideanKMeansZ: empty df")
        d = len(cols)

        bs = self._batch_size
        if bs is None:
            bs = max(1, min(n, 1000))
        bs = max(1, min(int(bs), n))

        if mg is not None and hasattr(mg, "check_state"):
            from cadw.core.yaml_formula_model import estimate_card_state_bytes

            est = estimate_card_state_bytes(
                "fit_euclidean_kmeans_z",
                df,
                d_override=d,
                k=self._k,
                k_est=self._k,
            )
            mg.check_state(est, name="euclidean_kmeans_z.state")

        work_dir = (
            _Path(getattr(df, "_spill_dir", None) or "/tmp")
            / f"ekz_{uuid.uuid4().hex[:8]}"
        )
        work_dir.mkdir(parents=True, exist_ok=True)
        zn_path = work_dir / "X_zn.bin"
        try:
            mm = np.memmap(
                str(zn_path), dtype=np.float64, mode="w+", shape=(n, d)
            )
            row = 0
            for b in df._iter_filtered_batches(batch_size=bs):
                if mg is not None and hasattr(mg, "check_batch"):
                    mg.check_batch(
                        b, name="euclidean_kmeans_z.zn", extra_factor=3.0
                    )
                X_b = _batch_to_X(b, cols)
                nb = len(X_b)
                mm[row:row + nb] = znormalize_rows(X_b)
                row += nb
            mm.flush()
            del mm

            from cadw import CadwDataFrame

            zn_cols = [f"zn_{j}" for j in range(d)]
            schema = pa.schema([pa.field(c, pa.float64()) for c in zn_cols])

            def _iter_zn():
                rmm = np.memmap(
                    str(zn_path), dtype=np.float64, mode="r", shape=(n, d)
                )
                try:
                    for s in range(0, n, bs):
                        e = min(s + bs, n)
                        blk = np.asarray(rmm[s:e])
                        yield pa.RecordBatch.from_arrays(
                            [
                                pa.array(blk[:, j], type=pa.float64())
                                for j in range(d)
                            ],
                            schema=schema,
                        )
                finally:
                    del rmm

            ds_zn = Dataset.from_batches(
                schema, _iter_zn(), df._new_dataset_dir()
            )
            zn_df = CadwDataFrame(
                ds_zn,
                memory_guard=mg,
                spill_dir=getattr(df, "_spill_dir", None),
            )
            km = fit_kmeans(
                zn_df,
                zn_cols,
                k=self._k,
                n_init=self._n_init,
                max_iter=self._max_iter,
                tol=self._tol,
                seed=self._seed,
                batch_size=bs,
                memory_guard=mg,
            )
            labels = np.empty(n, dtype=np.int64)
            pos = 0
            for b in zn_df._iter_filtered_batches(batch_size=bs):
                if mg is not None and hasattr(mg, "check_batch"):
                    mg.check_batch(
                        b,
                        name="euclidean_kmeans_z.predict",
                        extra_factor=2.0,
                    )
                X_b = np.column_stack(
                    [
                        b.column(f"zn_{j}").to_numpy(zero_copy_only=False)
                        for j in range(d)
                    ]
                )
                nb = len(X_b)
                labels[pos:pos + nb] = np.asarray(km.predict(X_b), dtype=np.int64)
                pos += nb
        finally:
            shutil.rmtree(work_dir, ignore_errors=True)

        self._cluster_centers = km.cluster_centers_.copy()
        self._n_train = int(n)
        self._fitted_ = True

        try:
            log_fit("euclidean_kmeans_z", state_bytes=self.state_bytes())
        except Exception:
            pass
        return labels

    def fit(self, df, target=None, *, memory_guard: Optional[MemoryGuard] = None):
        self._fit_with_labels(df, memory_guard=memory_guard)
        return self

    def predict(self, df):
        assert self._X_cols is not None and self._cluster_centers is not None
        self._ensure_ready_for("predict")
        assert self._X_cols is not None and self._cluster_centers is not None
        self._ensure_input_columns(
            self._X_cols, df._columns, operation="predict"
        )
        orig_schema = df._dataset.schema
        assert orig_schema is not None
        out_fields = [orig_schema.field(c) for c in df._columns]
        out_fields.append(pa.field(self._output_col, pa.int64(), nullable=True))
        out_schema = pa.schema(out_fields)

        cols = self._X_cols
        centers = self._cluster_centers
        c_norm2 = np.sum(centers * centers, axis=1)
        mg = getattr(df, "_memory_guard", None)

        def _iter_pred():
            for b in df._iter_filtered_batches(batch_size=self._batch_size):
                if mg is not None and hasattr(mg, "check_batch"):
                    mg.check_batch(
                        b,
                        name="euclidean_kmeans_z.predict",
                        extra_factor=2.0,
                    )
                X_b = _batch_to_X(b, cols)
                m = len(X_b)
                if m == 0:
                    pred = np.zeros(0, dtype=np.int64)
                else:
                    Z_b = znormalize_rows(X_b)
                    d2 = (
                        np.sum(Z_b * Z_b, axis=1)[:, None]
                        - 2.0 * Z_b @ centers.T
                        + c_norm2[None, :]
                    )
                    pred = np.argmin(np.maximum(d2, 0.0), axis=1).astype(
                        np.int64
                    )
                arrays = [b.column(c) for c in df._columns]
                arrays.append(pa.array(pred, type=pa.int64()))
                yield pa.RecordBatch.from_arrays(arrays, schema=out_schema)

        new_ds = Dataset.from_batches(
            out_schema, _iter_pred(), df._new_dataset_dir()
        )
        return df.__class__(
            new_ds,
            memory_guard=df._memory_guard,
            spill_dir=df._spill_dir,
        )

    def estimate_state_bytes(self, dc) -> int:
        from cadw.core.yaml_formula_model import estimate_card_state_bytes

        d = len(self._X_cols) if self._X_cols is not None else len(dc.schema)
        return int(
            estimate_card_state_bytes(
                "fit_euclidean_kmeans_z",
                dc,
                d_override=d,
                k=self._k,
                k_est=self._k,
            )
        )

    def state_bytes(self) -> int:
        if not self._fitted_ or self._cluster_centers is None:
            return 0
        return (
            _state_bytes_recursive(self._X_cols)
            + _state_bytes_recursive(self._cluster_centers)
            + 64
        )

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
            "n_train": self._n_train,
            "cluster_centers": (
                self._cluster_centers.tolist()
                if self._cluster_centers is not None
                else None
            ),
            "fitted": bool(self._fitted_),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "EuclideanKMeansZ":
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
            obj._cluster_centers = np.asarray(
                d["cluster_centers"], dtype=np.float64
            )
            obj._n_train = int(d.get("n_train", 0))
            obj._fitted_ = True
        return obj


def fit_euclidean_kmeans_z(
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
) -> EuclideanKMeansZResult:
    """EuclideanKMeansZ (KMeans on per-row z-normalized series).

    Compatibility wrapper around EuclideanKMeansZ step.
    """
    if not X_cols:
        raise ValueError("fit_euclidean_kmeans_z: X_cols is empty")
    step = EuclideanKMeansZ(
        X_cols=X_cols,
        k=k,
        n_init=n_init,
        max_iter=max_iter,
        tol=tol,
        seed=seed,
        batch_size=batch_size,
    )
    labels = step._fit_with_labels(df, memory_guard=memory_guard)
    return EuclideanKMeansZResult(
        labels_=labels,
        cluster_centers_=np.asarray(step.cluster_centers_).copy(),
        k=int(k),
        X_cols=list(X_cols),
        n_train_=step.n_train_,
    )


def _register_euclidean_kmeans_z():
    """Register EuclideanKMeansZ with Pipeline step registry."""
    try:
        from cadw.pipeline import register_step_type
    except Exception:
        return
    try:
        register_step_type(EuclideanKMeansZ.__name__, EuclideanKMeansZ)
    except Exception:
        pass


_register_euclidean_kmeans_z()
