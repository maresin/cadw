"""DBSCAN (Ester et al. 1996).

Density-based clustering: core points have >= min_samples neighbors
within eps; clusters are connected components of core points +
border points.

Algorithm:
  1. Core detection: for each point Q, count neighbors within eps.
     Chunked via sq_dists(Q_chunk, X_batch), state O(batch^2).
  2. Union-Find: for each core Q, union Q with all neighbors P within eps.
     UF parent (n int32) + size (n int32) intrinsic O(n).
  3. Labels: cluster_id = UF root for core/border points; -1 for noise.
     SpillArray (disk O(n)).

OOC:
  - core mask (n bool) + labels (n int64): SpillArray.
  - UF parent/size: O(n) int32 each — intrinsic (union-find needs
    random access). Cannot stream without approximation.
  - SlowOperationWarning (AP22) for O(n^2/eps^d) compute.
  - bounded_by_domain {n: 1e6} (UF 8 MB at 1e6).

Reference: Ester, Kriegel, Sander, Xu 1996, KDD.
"""
from __future__ import annotations

import sys as _sys
from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np
import pyarrow as pa

from cadw.core.memory_guard import (
    MemoryGuard,
    MemoryLimitExceeded,
)
from cadw.core.spill import SpillArray
from cadw.core.warnings import SlowOperationWarning
from cadw.dataset import Dataset
from cadw.ml._logging import log_fit
from cadw.ops.batch import batch_to_float64_matrix as _batch_to_X
from cadw.ops.linalg import sq_dists
from cadw.steps.base import Model


_MAX_N_INTRINSIC = 1_000_000  # UF + labels: ~16 MB at 1e6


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


class _UF:
    """Union-Find with path compression + union by rank."""

    def __init__(self, n):
        self.parent = np.arange(n, dtype=np.int32)
        self.rank = np.zeros(n, dtype=np.int8)

    def find(self, i):
        root = i
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[i] != root:
            nxt = self.parent[i]
            self.parent[i] = root
            i = nxt
        return root

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1


@dataclass
class DBSCANResult:
    """DBSCAN fit result.

    labels_: AutoArrayResult (int64) — -1 noise, 0..k-1 cluster.
    n_clusters_: int (excluding noise).
    n_noise_: int.
    core_sample_indices_: np.ndarray (bool mask, size n).
    X_cols: list.
    eps_: float.
    min_samples_: int.
    """
    labels_: object = None
    n_clusters_: int = 0
    n_noise_: int = 0
    core_sample_indices_: Optional[np.ndarray] = None
    X_cols: list = field(default_factory=list)
    eps_: float = 0.5
    min_samples_: int = 5
    n_train_: int = 0

    def state_nbytes(self) -> int:
        sz = 256
        if self.core_sample_indices_ is not None:
            sz += int(self.core_sample_indices_.nbytes)
        if self.labels_ is not None and hasattr(self.labels_, "nbytes"):
            sz += int(getattr(self.labels_, "nbytes", 0))
        return int(sz)

    def to_dict(self) -> dict:
        return {
            "n_clusters": int(self.n_clusters_),
            "n_noise": int(self.n_noise_),
            "eps": float(self.eps_),
            "min_samples": int(self.min_samples_),
            "n_train": int(self.n_train_),
        }


def _iter_X(df, X_cols, batch_size, mg):
    for b in df._iter_filtered_batches(batch_size=batch_size):
        if mg is not None and hasattr(mg, "check_batch"):
            mg.check_batch(b, name="dbscan.X", extra_factor=2.0)
        yield _batch_to_X(b, X_cols)

class DBSCAN(Model):
    """DBSCAN density-based clustering step (Ester et al. 1996) (Pattern A — inline).

    - fit(df, target=None) -> self: runs chunked 3-pass DBSCAN over X_cols,
      storing core_samples_, core_labels_, core_sample_indices_, labels_,
      n_clusters_, and n_noise_.
    - predict(df) -> CadwDataFrame: assigns new rows to the cluster of their
      nearest core sample within `eps` (or -1 noise), appending `{output_col}`
      (int64) out-of-core.
    - to_dict() / from_dict(d) — JSON-compatible state serialization.
    """
    _layer = "intrinsic"
    is_barrier = True
    cadw_function = "fit_dbscan"

    __slots__ = (
        "_X_cols",
        "_eps",
        "_min_samples",
        "_batch_size",
        "_output",
        "_output_col",
        "_labels",
        "_n_clusters",
        "_n_noise",
        "_core_mask",
        "_core_samples",
        "_core_labels",
        "_n_train",
    )

    def __init__(
        self,
        X_cols: Optional[Sequence[str]] = None,
        *,
        eps: float = 0.5,
        min_samples: int = 5,
        batch_size: Optional[int] = None,
        output: str = "auto",
        output_col: str = "cluster",
    ) -> None:
        if isinstance(X_cols, str):
            X_cols = [X_cols]
        if float(eps) <= 0:
            raise ValueError(f"DBSCAN: eps must be > 0; got {eps}")
        if int(min_samples) < 1:
            raise ValueError(
                f"DBSCAN: min_samples must be >= 1; got {min_samples}"
            )
        self._X_cols: Optional[list[str]] = (
            list(X_cols) if X_cols is not None else None
        )
        self._eps = float(eps)
        self._min_samples = int(min_samples)
        self._batch_size = batch_size
        self._output = str(output)
        self._output_col = str(output_col)

        self._labels: object = None
        self._n_clusters: int = 0
        self._n_noise: int = 0
        self._core_mask: Optional[np.ndarray] = None
        self._core_samples: Optional[np.ndarray] = None
        self._core_labels: Optional[np.ndarray] = None
        self._n_train: int = 0

    @property
    def labels_(self):
        return self._labels

    @property
    def n_clusters_(self) -> int:
        return self._n_clusters

    @property
    def n_noise_(self) -> int:
        return self._n_noise

    @property
    def core_sample_indices_(self) -> Optional[np.ndarray]:
        return self._core_mask

    @property
    def core_samples_(self) -> Optional[np.ndarray]:
        return self._core_samples

    @property
    def core_labels_(self) -> Optional[np.ndarray]:
        return self._core_labels

    @property
    def n_train_(self) -> int:
        return self._n_train

    def _resolve_cols(self, df) -> list[str]:
        if self._X_cols is not None:
            if not self._X_cols:
                raise ValueError("DBSCAN: X_cols is empty")
            missing = [c for c in self._X_cols if c not in df.columns]
            if missing:
                raise KeyError(f"DBSCAN: columns missing: {missing}")
            return list(self._X_cols)
        cols = []
        for c in df.columns:
            t = df._dataset.schema.field(c).type
            if pa.types.is_integer(t) or pa.types.is_floating(t):
                cols.append(c)
        if not cols:
            raise ValueError("DBSCAN: X_cols is empty")
        return cols

    def fit(self, df, target=None, *, memory_guard: Optional[MemoryGuard] = None):
        cols = self._resolve_cols(df)
        self._X_cols = cols

        mg = memory_guard or getattr(df, "_memory_guard", None)
        n = int(df.count())
        d = len(cols)
        if n < 1:
            raise ValueError("DBSCAN: empty df")
        if n > _MAX_N_INTRINSIC:
            raise MemoryLimitExceeded(
                f"DBSCAN: n={n} > {_MAX_N_INTRINSIC} (UF + labels O(n) "
                f"intrinsic). Options: (a) subsample df; (b) reduce via "
                f"sampling + assign; (c) use MiniBatchKMeans (approximate).",
                model="DBSCAN",
                params={"n": n, "min_samples": self._min_samples},
            )

        bs = self._batch_size
        if bs is None:
            bs = max(1, min(n, 1000))
        bs = max(1, min(int(bs), n))

        state_est = n * 4 * 2 + n * 1 + 256
        if mg is not None and hasattr(mg, "check_state"):
            mg.check_state(state_est, name="dbscan.state")

        est_ops = n * n
        est_time_s = est_ops / 1e8
        if est_time_s > 60.0:
            import warnings as _w
            _w.warn(
                f"DBSCAN: n={n}, eps={self._eps}, min_samples={self._min_samples}; "
                f"O(n^2) compute ~{est_time_s:.0f}s (>{60.0:.0f}s). "
                f"Options: (a) increase eps; (b) subsample; "
                f"(c) use knn_query + filter (needs known k).",
                SlowOperationWarning,
                stacklevel=2,
            )

        eps2 = self._eps * self._eps

        # Pass 1: core detection
        core = np.zeros(n, dtype=bool)
        global_offset = 0
        for Q_b in _iter_X(df, cols, bs, mg):
            qn = len(Q_b)
            if qn == 0:
                continue
            counts = np.zeros(qn, dtype=np.int64)
            for X_b in _iter_X(df, cols, bs, mg):
                if len(X_b) == 0:
                    continue
                D = sq_dists(Q_b, X_b)
                counts += (D <= eps2).sum(axis=1)
            core[global_offset:global_offset + qn] = counts >= self._min_samples
            global_offset += qn

        # Pass 2: union-find for core points
        uf = _UF(n)
        global_offset = 0
        for Q_b in _iter_X(df, cols, bs, mg):
            qn = len(Q_b)
            if qn == 0:
                continue
            core_q = core[global_offset:global_offset + qn]
            if not core_q.any():
                global_offset += qn
                continue
            x_off = 0
            for X_b in _iter_X(df, cols, bs, mg):
                xn = len(X_b)
                if xn == 0:
                    continue
                D = sq_dists(Q_b, X_b)
                for qi in range(qn):
                    if not bool(core_q.take(qi)):
                        continue
                    gi = global_offset + qi
                    near = np.flatnonzero(D[qi] <= eps2)
                    for xj_local in near:
                        uf.union(gi, x_off + int(xj_local))
                x_off += xn
            global_offset += qn
        # Pass 3: labels from UF roots (core + border; noise = -1)
        labels_arr = np.full(n, -1, dtype=np.int64)
        global_offset = 0
        for Q_b in _iter_X(df, cols, bs, mg):
            qn = len(Q_b)
            if qn == 0:
                continue
            core_q = core[global_offset:global_offset + qn]
            for qi in range(qn):
                if bool(core_q.take(qi)):
                    gi = global_offset + qi
                    labels_arr.put(gi, uf.find(gi))
            global_offset += qn

        global_offset = 0
        for Q_b in _iter_X(df, cols, bs, mg):
            qn = len(Q_b)
            if qn == 0:
                continue
            core_q = core[global_offset:global_offset + qn]
            x_off = 0
            for X_b in _iter_X(df, cols, bs, mg):
                xn = len(X_b)
                if xn == 0:
                    continue
                D = sq_dists(Q_b, X_b)
                for qi in range(qn):
                    gi = global_offset + qi
                    if bool(core_q.take(qi)) or int(labels_arr.take(gi)) != -1:
                        continue
                    near = np.flatnonzero(D[qi] <= eps2)
                    for xj_local in near:
                        gj = x_off + int(xj_local)
                        if bool(core.take(gj)):
                            labels_arr.put(gi, uf.find(gj))
                            break
                x_off += xn
            global_offset += qn

        unique_roots = np.unique(labels_arr[labels_arr >= 0])
        root_to_cluster = {int(r): i for i, r in enumerate(unique_roots)}
        n_clusters = len(unique_roots)
        for i in range(n):
            val = int(labels_arr.take(i))
            if val >= 0:
                labels_arr.put(i, root_to_cluster[val])

        n_noise = int((labels_arr == -1).sum())

        # Collect core samples and their cluster labels for inductive predict()
        n_core = int(core.sum())
        if n_core > 0:
            core_samples = np.empty((n_core, d), dtype=np.float64)
            core_labels = labels_arr[core].copy()
            c_pos = 0
            g_off = 0
            for X_b in _iter_X(df, cols, bs, mg):
                xn = len(X_b)
                if xn == 0:
                    continue
                mask_b = core[g_off:g_off + xn]
                cnt = int(mask_b.sum())
                if cnt > 0:
                    core_samples[c_pos:c_pos + cnt] = X_b[mask_b]
                    c_pos += cnt
                g_off += xn
        else:
            core_samples = np.empty((0, d), dtype=np.float64)
            core_labels = np.empty(0, dtype=np.int64)

        spill_ratio = {"memory": 1.0, "auto": 0.5, "disk": 0.0}.get(self._output, 0.5)
        buf = SpillArray(
            guard=mg, width=1, dtype=np.float64,
            name="dbscan.labels", spill_ratio=spill_ratio,
        )
        CHUNK = 4096
        for s in range(0, n, CHUNK):
            e = min(s + CHUNK, n)
            buf.write_array(labels_arr[s:e])
        labels_res = buf.finalize()

        self._labels = labels_res
        self._n_clusters = int(n_clusters)
        self._n_noise = n_noise
        self._core_mask = core
        self._core_samples = core_samples
        self._core_labels = core_labels
        self._n_train = int(n)
        self._fitted_ = True

        try:
            log_fit("dbscan", state_bytes=self.state_bytes())
        except Exception:
            pass
        return self

    def predict(self, df):
        assert self._X_cols is not None and self._core_labels is not None and self._core_samples is not None
        self._ensure_ready_for("predict")
        assert self._X_cols is not None and self._core_labels is not None and self._core_samples is not None
        self._ensure_input_columns(
            self._X_cols, df._columns, operation="predict"
        )
        orig_schema = df._dataset.schema
        assert orig_schema is not None
        out_fields = [orig_schema.field(c) for c in df._columns]
        out_fields.append(pa.field(self._output_col, pa.int64(), nullable=True))
        out_schema = pa.schema(out_fields)

        cols = self._X_cols
        core_samples = self._core_samples
        core_labels = self._core_labels
        eps2 = self._eps * self._eps
        mg = getattr(df, "_memory_guard", None)

        def _iter_pred():
            for b in df._iter_filtered_batches(batch_size=self._batch_size):
                if mg is not None and hasattr(mg, "check_batch"):
                    mg.check_batch(b, name="dbscan.predict", extra_factor=2.0)
                X_b = _batch_to_X(b, cols)
                m = len(X_b)
                pred = np.full(m, -1, dtype=np.int64)
                if m > 0 and len(core_samples) > 0:
                    D = sq_dists(X_b, core_samples)
                    min_idx = np.argmin(D, axis=1)
                    min_d2 = D[np.arange(m), min_idx]
                    within = min_d2 <= eps2
                    pred[within] = core_labels[min_idx[within]]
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
        return int(estimate_card_state_bytes("fit_dbscan", dc, d_override=d))

    def state_bytes(self) -> int:
        if not self._fitted_:
            return 0
        return (
            _state_bytes_recursive(self._X_cols)
            + _state_bytes_recursive(self._core_samples)
            + _state_bytes_recursive(self._core_labels)
            + 64
        )

    def to_dict(self) -> dict:
        return {
            "X_cols": self._X_cols,
            "eps": self._eps,
            "min_samples": self._min_samples,
            "batch_size": self._batch_size,
            "output": self._output,
            "output_col": self._output_col,
            "n_clusters": self._n_clusters,
            "n_noise": self._n_noise,
            "n_train": self._n_train,
            "core_samples": (
                self._core_samples.tolist()
                if self._core_samples is not None
                else None
            ),
            "core_labels": (
                self._core_labels.tolist()
                if self._core_labels is not None
                else None
            ),
            "fitted": bool(self._fitted_),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "DBSCAN":
        obj = cls(
            X_cols=d.get("X_cols"),
            eps=d.get("eps", 0.5),
            min_samples=d.get("min_samples", 5),
            batch_size=d.get("batch_size"),
            output=d.get("output", "auto"),
            output_col=d.get("output_col", "cluster"),
        )
        if d.get("fitted"):
            obj._n_clusters = int(d.get("n_clusters", 0))
            obj._n_noise = int(d.get("n_noise", 0))
            obj._n_train = int(d.get("n_train", 0))
            if d.get("core_samples") is not None:
                obj._core_samples = np.asarray(d["core_samples"], dtype=np.float64)
            if d.get("core_labels") is not None:
                obj._core_labels = np.asarray(d["core_labels"], dtype=np.int64)
            obj._fitted_ = True
        return obj


def fit_dbscan(
    df,
    X_cols,
    *,
    eps: float = 0.5,
    min_samples: int = 5,
    batch_size: Optional[int] = None,
    output: str = "auto",
    memory_guard: Optional[MemoryGuard] = None,
) -> DBSCANResult:
    """DBSCAN (Ester et al. 1996).

    Compatibility wrapper around DBSCAN step.
    """
    if not X_cols:
        raise ValueError("fit_dbscan: X_cols is empty")
    model = DBSCAN(
        X_cols=X_cols,
        eps=eps,
        min_samples=min_samples,
        batch_size=batch_size,
        output=output,
    )
    model.fit(df, memory_guard=memory_guard)
    return DBSCANResult(
        labels_=model.labels_,
        n_clusters_=model.n_clusters_,
        n_noise_=model.n_noise_,
        core_sample_indices_=model.core_sample_indices_,
        X_cols=list(X_cols),
        eps_=float(eps),
        min_samples_=int(min_samples),
        n_train_=model.n_train_,
    )


def _register_dbscan():
    """Register DBSCAN with Pipeline step registry."""
    try:
        from cadw.pipeline import register_step_type
    except Exception:
        return
    try:
        register_step_type(DBSCAN.__name__, DBSCAN)
    except Exception:
        pass


_register_dbscan()
