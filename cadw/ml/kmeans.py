
"""k-means clustering (v0.7.1).

Composition: iter-Reduce (assign + accumulate) + update.
Peak RAM = batch + O(k×d). Independent of N.

Algorithm:
    1. k-means++ init from first sample batch.
    2. Repeat until shift < tol or max_iter:
        a. Reduce: assign each row to nearest centroid; accumulate
           sums (k×d), counts (k), inertia = Σ ||x - c||².
        b. Update: centroids = sums / counts (empty → keep old).

    shift = max ||centroid_new - centroid_old||_inf.
"""
from __future__ import annotations

from cadw.ml._common import _column_to_f64, _stack_numeric

from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np
import pyarrow as pa

from cadw.core.memory_guard import MemoryGuard
from cadw.ops.reduce import ReduceOp, reduce
from cadw.steps.base import Model



class KMeansStepOp(ReduceOp):
    """One Reduce pass: assign rows to nearest centroid + accumulate.

    State: sums (k, d), counts (k), inertia (float). O(k×d).
    Centroid-array passed from previous iteration.
    Nulls in any feature → row skipped.
    """

    def __init__(
        self,
        feature_cols: Sequence[str],
        centroids: np.ndarray,
    ) -> None:
        if not feature_cols:
            raise ValueError("KMeansStepOp: feature_cols must be non-empty")
        self.feature_cols = list(feature_cols)
        self.centroids = np.asarray(centroids, dtype=np.float64)
        if self.centroids.ndim != 2:
            raise ValueError(
                f"KMeansStepOp: centroids must be 2D; "
                f"got shape {self.centroids.shape}"
            )
        self.k, self.d = self.centroids.shape

    def batch_memory_factor(self) -> float:
        """v0.9.22 (§13.4/243, AUDIT_ML §1.4): update() creates two
        (n, k, d) float64 tensors (diff then diff*diff) — 2·k·
        batch.nbytes transient. Prior inherited 1.0 → k=100, d=50,
        batch=10k: real peak ~800 MB vs check_batch 4 MB. Override
        to 2k. Output identity unchanged (guard-only edit)."""
        return 2.0 * float(self.k)

    def init(self):
        return (
            np.zeros((self.k, self.d), dtype=np.float64),
            np.zeros(self.k, dtype=np.int64),
            0.0,
        )

    def update(self, state, batch):
        sums, counts, inertia = state
        X = _stack_numeric(batch, self.feature_cols)
        mask = ~np.isnan(X).any(axis=1)
        X = X[mask]
        if X.shape[0] == 0:
            return state
        # Squared distances (n, k)
        # (n, k) = sum over d of (x - c)²
        diff = X[:, None, :] - self.centroids[None, :, :]
        d2 = (diff * diff).sum(axis=2)
        labels = d2.argmin(axis=1)
        inertia += float(d2[np.arange(X.shape[0]), labels].sum())
        # Accumulate per-cluster sums / counts
        for j in range(self.k):
            m = labels == j
            if m.any():
                sums[j] += X[m].sum(axis=0)
                counts[j] += int(m.sum())
        return (sums, counts, inertia)

    def merge(self, a, b):
        return (a[0] + b[0], a[1] + b[1], a[2] + b[2])

    def state_nbytes(self, state):
        sums, counts, _ = state
        return int(sums.nbytes + counts.nbytes + 8)

    def estimate_state_nbytes(self):
        k, d = self.k, self.d
        return 8 * k * d + 8 * k + 8

    def finalize(self, state):
        sums, counts, inertia = state
        return {
            "sums": sums, "counts": counts, "inertia": float(inertia),
        }






def _kmeans_plus_plus_init(
    df, X_cols: Sequence[str], k: int, seed: int,
    *, batch_size: int | None = None,
) -> np.ndarray:
    """k-means++ init from first sample batch. Deterministic with seed."""
    rng = np.random.default_rng(seed)
    sample: np.ndarray | None = None
    _mg = getattr(df, "_memory_guard", None)
    for b in df._iter_filtered_batches(batch_size=batch_size):
        # v0.9.138: G2 — check_batch before _stack_numeric (2x batch).
        if _mg is not None and hasattr(_mg, "check_batch"):
            _mg.check_batch(b, name="kmeans.plus_plus", extra_factor=2.0)
        X = _stack_numeric(b, X_cols)
        mask = ~np.isnan(X).any(axis=1)
        X = X[mask]
        if X.shape[0] > 0:
            sample = X
            break
    if sample is None or sample.shape[0] == 0:
        raise ValueError("fit_kmeans: no valid (non-null) rows in df")

    n, d = sample.shape
    if n < k:
        # v0.9.138: honest refuse-at-guard. If tight guard forced
        # batch_rows < k, this is OOM-prevention, not ValueError —
        # caller should get MemoryLimitExceeded (STABILITY_PROTOCOL §2.2).
        # Fall through to MemoryLimitExceeded when guard is present;
        # ValueError only for genuinely small n (n < k with ample budget).
        total_rows = int(df.count()) if hasattr(df, "count") else n
        if total_rows >= k and _mg is not None and hasattr(_mg, "check_state"):
            from cadw.core.memory_guard import MemoryLimitExceeded
            raise MemoryLimitExceeded(
                f"fit_kmeans: batch_rows={n} < k={k} "
                f"(guard usable budget too tight); "
                f"increase memory_guard or reduce k"
            )
        raise ValueError(
            f"fit_kmeans: k={k} > available rows={n}"
        )

    # First centroid: random
    centers = np.empty((k, d), dtype=np.float64)
    first = rng.integers(0, n)
    centers[0] = sample[first]

    # Subsequent: weighted by D²
    closest_sq = ((sample - centers[0]) ** 2).sum(axis=1)
    for j in range(1, k):
        probs = closest_sq / closest_sq.sum() if closest_sq.sum() > 0 else None
        idx = rng.choice(n, p=probs) if probs is not None else rng.integers(0, n)
        centers[j] = sample[idx]
        new_sq = ((sample - centers[j]) ** 2).sum(axis=1)
        closest_sq = np.minimum(closest_sq, new_sq)
    return centers


@dataclass
class KMeansModel:
    """Fitted k-means model."""

    cluster_centers_: np.ndarray  # (k, d)
    feature_names_: list[str]
    inertia_: float
    n_iter_: int
    converged_: bool
    n_rows_: int
    fitted_: bool = True

    @property
    def k(self) -> int:
        return self.cluster_centers_.shape[0]

    def state_nbytes(self) -> int:
        """Persistent state RAM (bytes).

        v0.9.138: formula from code (AP23). Stored:
          cluster_centers_ (k*d*f64) + inertia_ (f64) + header 256.
        feature_names_ (list[str]) + n_iter_/n_rows_/converged_/
        fitted_ (small scalars) — 256 covers per-instance overhead.
        """
        return int(self.cluster_centers_.nbytes + 8 + 256)

    def to_dict(self) -> dict:
        return {
            "cluster_centers": self.cluster_centers_.tolist(),
            "feature_names": self.feature_names_,
            "inertia": float(self.inertia_),
            "n_iter": int(self.n_iter_),
            "converged": bool(self.converged_),
            "n_rows": int(self.n_rows_),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "KMeansModel":
        return cls(
            cluster_centers_=np.asarray(d["cluster_centers"], dtype=np.float64),
            feature_names_=list(d["feature_names"]),
            inertia_=float(d.get("inertia", 0.0)),
            n_iter_=int(d.get("n_iter", 0)),
            converged_=bool(d.get("converged", True)),
            n_rows_=int(d.get("n_rows", 0)),
            fitted_=True,
        )

    def predict_numpy(self, X: np.ndarray) -> np.ndarray:
        """Predict cluster labels directly on a 2D numpy matrix."""
        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        if arr.shape[1] != len(self.feature_names_):
            raise ValueError(
                f"predict_numpy: X has {arr.shape[1]} features, "
                f"expected {len(self.feature_names_)}"
            )
        return np.asarray(self._labels_for_array(arr), dtype=np.int64)

    def _labels_for_array(self, X: np.ndarray) -> np.ndarray:
        diff = X[:, None, :] - self.cluster_centers_[None, :, :]
        d2 = (diff * diff).sum(axis=2)
        return d2.argmin(axis=1)

    def predict(self, X):
        """Predict cluster labels.

        - np.ndarray (n, d) → np.ndarray (n,) int64
        - CadwDataFrame → CadwDataFrame with `cluster` column (int64)
        """
        if isinstance(X, np.ndarray):
            if X.ndim == 1:
                X = X.reshape(1, -1)
            if X.shape[1] != len(self.feature_names_):
                raise ValueError(
                    f"predict: X has {X.shape[1]} features, "
                    f"expected {len(self.feature_names_)}"
                )
            return self._labels_for_array(X).astype(np.int64)

        from cadw.dataframe import CadwDataFrame
        from cadw.dataset import Dataset
        if not isinstance(X, CadwDataFrame):
            raise TypeError(
                f"predict: X must be np.ndarray or CadwDataFrame; "
                f"got {type(X).__name__}"
            )
        for c in self.feature_names_:
            if c not in X.columns:
                raise KeyError(f"predict: column {c!r} not in df")

        out_col = "cluster"
        orig_schema = X._dataset.schema
        assert orig_schema is not None
        out_fields = [orig_schema.field(c) for c in X._columns]
        out_fields.append(pa.field(out_col, pa.int64(), nullable=True))
        out_schema = pa.schema(out_fields)

        centers = self.cluster_centers_

        def _iter_pred():
            for b in X._iter_filtered_batches():
                Xm = _stack_numeric(b, self.feature_names_)
                n = Xm.shape[0]
                labels = np.full(n, -1, dtype=np.int64)  # -1 = null
                mask = ~np.isnan(Xm).any(axis=1)
                if mask.any():
                    Xv = Xm[mask]
                    diff = Xv[:, None, :] - centers[None, :, :]
                    d2 = (diff * diff).sum(axis=2)
                    labels[mask] = d2.argmin(axis=1)
                arrays = [b.column(c) for c in X._columns]
                # -1 → null
                arr = pa.array(
                    [None if v < 0 else int(v) for v in labels],
                    type=pa.int64(),
                )
                arrays.append(arr)
                yield pa.RecordBatch.from_arrays(arrays, schema=out_schema)

        new_ds = Dataset.from_batches(
            out_schema, _iter_pred(), X._new_dataset_dir()
        )
        return CadwDataFrame(
            new_ds,
            memory_guard=X._memory_guard,
            spill_dir=X._spill_dir,
        )


def fit_kmeans(
    df,
    X_cols,
    k: int,
    *,
    n_init: int = 3,
    max_iter: int = 300,
    tol: float = 1e-4,
    seed: int = 42,
    batch_size: "int | None" = None,
    memory_guard: Optional[MemoryGuard] = None,
) -> KMeansModel:
    """Fit k-means clustering via iter-Reduce.

    - X_cols: numeric feature columns.
    - k: number of clusters.
    - n_init: number of random inits (k-means++ seeded). Best inertia kept.
    - max_iter, tol: stopping criteria.
    - seed: for reproducibility.
    - batch_size: None (default) → auto-derive from guard (DEC-023).
    - memory_guard: default df._memory_guard.

    Peak RAM = batch + O(k×d). Independent of N.

    Raises:
        ValueError: empty X, k < 1, k > valid rows, all-null data.
        KeyError: missing column.
        TypeError: non-numeric column.
    """
    if isinstance(X_cols, str):
        X_cols = [X_cols]
    else:
        X_cols = list(X_cols)
    if not X_cols:
        raise ValueError("fit_kmeans: X_cols must be non-empty")
    if not isinstance(k, int):
        raise TypeError(f"fit_kmeans: k must be int; got {type(k).__name__}")
    if k < 1:
        raise ValueError(f"fit_kmeans: k must be >= 1; got {k}")
    if n_init < 1:
        raise ValueError(f"fit_kmeans: n_init must be >= 1; got {n_init}")
    if max_iter < 1:
        raise ValueError(f"fit_kmeans: max_iter must be >= 1; got {max_iter}")
    if tol <= 0:
        raise ValueError(f"fit_kmeans: tol must be > 0; got {tol}")
    for c in X_cols:
        if c not in df.columns:
            raise KeyError(f"fit_kmeans: column {c!r} not in df")

    schema = df._dataset.schema
    assert schema is not None
    for c in X_cols:
        t = schema.field(c).type
        if not (pa.types.is_integer(t) or pa.types.is_floating(t)):
            raise TypeError(
                f"fit_kmeans: column {c!r} has type {t}; "
                f"numeric required (use encode_categorical for strings)"
            )

    mg = memory_guard or df._memory_guard
    d = len(X_cols)

    # v0.9.138 (DEC-023 pattern): auto-derive batch_size if None.
    # KMeansStepOp state = sums(k,d) + counts(k) + inertia = k*d*8 + k*8.
    # Before fix, _iter_filtered_batches() defaulted to 1 batch = n.
    if batch_size is None:
        from cadw.ml._memory_estimate import derive_batch_size as _dbs
        _probe_op = KMeansStepOp(X_cols, np.zeros((k, d), dtype=np.float64))
        batch_size = _dbs(_probe_op, df, mg, None)

    best: Optional[dict] = None
    for init_idx in range(n_init):
        init_seed = seed + init_idx
        centers = _kmeans_plus_plus_init(df, X_cols, k, init_seed,
                                          batch_size=batch_size)
        n_iter = 0
        converged = False
        inertia = float("inf")
        n_valid = 0

        for it in range(max_iter):
            n_iter = it + 1
            op = KMeansStepOp(X_cols, centers)
            res = reduce(df._iter_filtered_batches(batch_size=batch_size),
                         op, mg, log=False)
            n_valid = res["counts"].sum()
            if n_valid == 0:
                raise ValueError("fit_kmeans: no valid (non-null) rows")
            sums = res["sums"]
            counts = res["counts"]
            inertia = res["inertia"]

            # Update: mean per cluster; empty cluster keeps old
            new_centers = centers.copy()
            for j in range(k):
                if counts[j] > 0:
                    new_centers[j] = sums[j] / counts[j]

            shift = float(np.max(np.abs(new_centers - centers)))
            centers = new_centers

            # v0.9.31: uniform training log (opt-in via CADW_LOG=1).
            try:
                from cadw.ml._logging import log_fit
                log_fit("kmeans", iter_i=n_iter, iter_n=max_iter,
                        loss=float(inertia), state_bytes=int(k*centers.shape[1]*8))
            except Exception:
                pass

            if shift < tol:
                converged = True
                break

        if best is None or inertia < best["inertia"]:
            best = {
                "centers": centers.copy(),
                "inertia": float(inertia),
                "n_iter": int(n_iter),
                "converged": bool(converged),
                "n_rows": int(n_valid),
            }

    assert best is not None
    return KMeansModel(
        cluster_centers_=best["centers"],
        feature_names_=list(X_cols),
        inertia_=best["inertia"],
        n_iter_=best["n_iter"],
        converged_=best["converged"],
        n_rows_=best["n_rows"],
    )

class KMeans(Model):
    """Out-of-core k-means clustering step via iter-Reduce.

    Pattern C — публичное numpy-ядро.
    Wraps `fit_kmeans` and `KMeansModel` for Pipeline and standalone Step usage.
    """
    is_barrier = True
    cadw_function = "fit_kmeans"

    def __init__(
        self,
        X_cols: Optional[Sequence[str] | str] = None,
        k: int = 3,
        *,
        n_init: int = 3,
        max_iter: int = 300,
        tol: float = 1e-4,
        seed: int = 42,
        batch_size: Optional[int] = None,
        output_col: str = "cluster",
    ) -> None:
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
        self._model: Optional[KMeansModel] = None

    @property
    def model_(self) -> Optional[KMeansModel]:
        return self._model

    @property
    def cluster_centers_(self) -> Optional[np.ndarray]:
        return self._model.cluster_centers_ if self._model is not None else None

    @property
    def inertia_(self) -> float:
        return float(self._model.inertia_) if self._model is not None else float("nan")

    def _resolve_cols(self, df, target=None) -> list[str]:
        if self._X_cols is not None:
            return list(self._X_cols)
        orig_schema = df._dataset.schema
        assert orig_schema is not None
        cols = []
        for c in df.columns:
            if target is not None and c == target:
                continue
            t = orig_schema.field(c).type
            if pa.types.is_integer(t) or pa.types.is_floating(t):
                cols.append(c)
        if not cols:
            raise ValueError("KMeans: X_cols must be non-empty")
        return cols

    def fit(self, df, target=None, *, memory_guard: Optional[MemoryGuard] = None):
        cols = self._resolve_cols(df, target=target)
        self._X_cols = cols
        mg = memory_guard if memory_guard is not None else getattr(df, "_memory_guard", None)
        self._model = fit_kmeans(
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
        self._fitted_ = True
        return self

    def predict(self, df):
        self._ensure_ready_for("predict")
        assert self._model is not None and self._X_cols is not None
        self._ensure_input_columns(self._X_cols, df._columns, operation="predict")
        from cadw.dataframe import CadwDataFrame
        out_df = self._model.predict(df)
        assert isinstance(out_df, CadwDataFrame)
        if self._output_col != "cluster":
            out_df = out_df.rename({"cluster": self._output_col})
        return out_df

    def predict_numpy(self, X: np.ndarray) -> np.ndarray:
        """Alias to KMeansModel.predict_numpy(X)."""
        self._ensure_ready_for("predict_numpy")
        assert self._model is not None
        return np.asarray(self._model.predict_numpy(X), dtype=np.int64)

    def estimate_state_bytes(self, dc) -> int:
        from cadw.core.yaml_formula_model import estimate_card_state_bytes

        d = len(self._X_cols) if self._X_cols is not None else max(1, len(dc.schema))
        return int(
            estimate_card_state_bytes(
                "fit_kmeans", dc, d_override=d, k=self._k
            )
        )

    def state_bytes(self) -> int:
        if self._model is None:
            return 0
        return int(self._model.state_nbytes())

    def to_dict(self) -> dict:
        out = {
            "X_cols": self._X_cols,
            "k": self._k,
            "n_init": self._n_init,
            "max_iter": self._max_iter,
            "tol": self._tol,
            "seed": self._seed,
            "batch_size": self._batch_size,
            "output_col": self._output_col,
        }
        if self._model is not None:
            out["state"] = self._model.to_dict()
        return out

    @classmethod
    def from_dict(cls, d: dict) -> "KMeans":
        step = cls(
            X_cols=d.get("X_cols"),
            k=d.get("k", 3),
            n_init=d.get("n_init", 3),
            max_iter=d.get("max_iter", 300),
            tol=d.get("tol", 1e-4),
            seed=d.get("seed", 42),
            batch_size=d.get("batch_size"),
            output_col=d.get("output_col", "cluster"),
        )
        st = d.get("state")
        if st is not None:
            step._model = KMeansModel.from_dict(st)
            step._fitted_ = True
        return step


def _register_kmeans():
    """Register KMeans with Pipeline step registry."""
    try:
        from cadw.pipeline import register_step_type
    except Exception:
        return
    try:
        register_step_type(KMeans.__name__, KMeans)
    except Exception:
        pass


_register_kmeans()
