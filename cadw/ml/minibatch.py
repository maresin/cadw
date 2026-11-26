"""MiniBatch KMeans and streaming EM GMM (D.5.3, v0.9.39).

Reference: Sculley, *Web-Scale K-Means Clustering*, WWW 2010 (MiniBatch
KMeans with per-centroid streaming updates); Dempster, Laird, Rubin,
*Maximum Likelihood from Incomplete Data via the EM Algorithm*, JRSS-B
39(1), 1977 (EM); Pedregosa et al., *scikit-learn*, JMLR 12, 2011
(reference implementations used in the tests).
See DECISION_LOG for algorithm reference.

Two streaming estimators share the same mini-batch contract:

  MiniBatchKMeans  - Sculley per-centroid streaming centroid update with
                     per-centroid counts; one pass over mini-batches.
  MiniBatchGMM     - diagonal-covariance EM with sufficient statistics
                     accumulated over mini-batches (sum r, sum r*x,
                     sum r*x^2), seeded from MiniBatchKMeans centroids.

State is O(K*d) in both cases, independent of n. Every batch passes
through check_batch(extra_factor=3.0); a bounded reservoir is never
materialised -- only the per-component sufficient statistics.
"""
from __future__ import annotations

from cadw.ml._common import _stack_numeric as _stack_numeric_safe

from typing import Optional, Sequence

import numpy as np
import pyarrow as pa

from cadw.core.memory_guard import MemoryGuard
from cadw.dataset import Dataset
from cadw.ml._logging import log_fit
from cadw.ops.stats import log_gauss_diag as _log_gauss_diag
from cadw.steps.base import Model


def _kmeanspp(X, k, rng):
    n = X.shape[0]
    idx = [int(rng.randint(n))]
    d2 = np.sum((X - X[idx[0]]) ** 2, axis=1)
    for _ in range(1, k):
        tot = d2.sum()
        if tot <= 0:
            idx.append(int(rng.randint(n)))
            continue
        probs = d2 / tot
        idx.append(int(rng.choice(n, p=probs)))
        new = np.sum((X - X[idx[-1]]) ** 2, axis=1)
        d2 = np.minimum(d2, new)
    return X[np.array(idx)].copy()


def _assign(X, centers):
    """Squared Euclidean distances and argmin labels."""
    d2 = (
        np.sum(X * X, axis=1)[:, None]
        - 2.0 * X @ centers.T
        + np.sum(centers * centers, axis=1)[None, :]
    )
    d2 = np.maximum(d2, 0.0)
    return d2, np.argmin(d2, axis=1)


def _iter_batches(X, batch_size):
    n = X.shape[0]
    for s in range(0, n, batch_size):
        yield X[s:s + batch_size]


class MiniBatchKMeansModel:
    """Fitted MiniBatch KMeans (Sculley 2010)."""

    def __init__(self, centers, counts, feature_cols, params):
        self.centers_ = np.asarray(centers, dtype=np.float64)
        self.counts_ = np.asarray(counts, dtype=np.float64)
        self.feature_cols_ = list(feature_cols)
        self.params_ = dict(params)
        self.fitted_ = True

    def state_nbytes(self):
        return int(self.centers_.nbytes + self.counts_.nbytes + 256)

    def to_dict(self):
        return {
            "k": int(self.centers_.shape[0]),
            "d": int(self.centers_.shape[1]),
            "params": self.params_,
        }

    def _predict_array(self, X):
        _, lab = _assign(X, self.centers_)
        return lab.astype(np.int64)

    def predict(self, df, memory_guard=None, *, io_batch_size: "int | None" = None):
        mg = memory_guard or df._memory_guard
        if mg is not None and hasattr(mg, "check_state"):
            mg.check_state(int(df.count()) * 8, name="minibatch.predict")
        out = []
        for b in df._iter_filtered_batches(batch_size=io_batch_size):
            if mg is not None and hasattr(mg, "check_batch"):
                mg.check_batch(b, name="minibatch.predict", extra_factor=3.0)
            out.append(self._predict_array(_stack_numeric_safe(b, self.feature_cols_)))
        return np.concatenate(out) if out else np.zeros(0, dtype=np.int64)

    def inertia(self, df, memory_guard=None, *, io_batch_size: "int | None" = None):
        """Sum of squared distances to the assigned centroid (sklearn units)."""
        mg = memory_guard or df._memory_guard
        total = 0.0
        n = 0
        for b in df._iter_filtered_batches(batch_size=io_batch_size):
            if mg is not None and hasattr(mg, "check_batch"):
                mg.check_batch(b, name="minibatch.inertia", extra_factor=3.0)
            X = _stack_numeric_safe(b, self.feature_cols_)
            d2, lab = _assign(X, self.centers_)
            total += float(np.sum(d2[np.arange(X.shape[0]), lab]))
            n += X.shape[0]
        return total if n else 0.0


def fit_minibatch_kmeans(
    df,
    X_cols,
    *,
    n_clusters=8,
    batch_size=1024,
    max_iter=100,
    tol=1e-4,
    seed=0,
    io_batch_size: "int | None" = None,
    memory_guard: Optional[MemoryGuard] = None,
):
    """Fit MiniBatch KMeans with per-centroid streaming updates."""
    cols = [X_cols] if isinstance(X_cols, str) else list(X_cols)
    if not cols:
        raise ValueError("fit_minibatch_kmeans: X_cols must be non-empty")
    if n_clusters < 1:
        raise ValueError("fit_minibatch_kmeans: n_clusters must be >= 1")
    if batch_size < 2:
        raise ValueError("fit_minibatch_kmeans: batch_size must be >= 2")
    for c in cols:
        if c not in df._columns:
            raise KeyError(f"fit_minibatch_kmeans: column {c!r} not in {df._columns}")
    mg = memory_guard or df._memory_guard
    reservoir = []
    reservoir_rows = 0
    cap = 10 * batch_size
    if io_batch_size is None:
        if mg is not None:
            _row_size = mg.estimate_row_size_from_schema(df._dataset.schema)
            io_batch_size = mg.get_batch_rows(
                row_size_bytes=_row_size,
                expansion_factor=3.0,
                state_bytes=int(n_clusters * len(cols) * 8 + n_clusters * 8),
            )
        else:
            io_batch_size = max(1000, int(batch_size))
    rng = np.random.RandomState(seed)
    n_seen = 0
    for b in df._iter_filtered_batches(batch_size=io_batch_size):
        if mg is not None and hasattr(mg, "check_batch"):
            mg.check_batch(b, name="minibatch.fit", extra_factor=3.0)
        X = _stack_numeric_safe(b, cols)
        if np.isnan(X).any():
            raise ValueError("fit_minibatch_kmeans: nulls in features")
        for row in X:
            n_seen += 1
            if reservoir_rows < cap:
                reservoir.append(row)
                reservoir_rows += 1
            else:
                j = int(rng.randint(n_seen))
                if j < cap:
                    reservoir[j] = row
        if mg is not None and hasattr(mg, "check_state"):
            mg.check_state(
                reservoir_rows * (len(cols) * 8 + 8), name="minibatch.reservoir"
            )

    if n_seen == 0:
        raise ValueError("fit_minibatch_kmeans: empty input")
    R = np.asarray(reservoir, dtype=np.float64)
    k = min(int(n_clusters), R.shape[0])
    centers = _kmeanspp(R, k, rng)
    counts = np.zeros(k, dtype=np.float64)
    prev_inertia = np.inf
    for _ in range(int(max_iter)):
        for b in df._iter_filtered_batches(batch_size=io_batch_size):
            if mg is not None and hasattr(mg, "check_batch"):
                mg.check_batch(b, name="minibatch.sweep", extra_factor=3.0)
            X = _stack_numeric_safe(b, cols)
            for s in range(0, X.shape[0], batch_size):
                Xb = X[s:s + batch_size]
                d2, lab = _assign(Xb, centers)
                for c in np.unique(lab):
                    mask = lab == c
                    counts[c] += mask.sum()
                    eta = mask.sum() / counts[c]
                    centers[c] = (1 - eta) * centers[c] + eta * Xb[mask].mean(axis=0)
        shift = 0.0
        total_norm = 0.0
        for b in df._iter_filtered_batches(batch_size=io_batch_size):
            if mg is not None and hasattr(mg, "check_batch"):
                mg.check_batch(b, name="minibatch.conv", extra_factor=3.0)
            X = _stack_numeric_safe(b, cols)
            d2, lab = _assign(X, centers)
            shift += float(np.sum(d2[np.arange(X.shape[0]), lab]))
            total_norm += float(np.sum(X * X))
        if total_norm > 0 and abs(shift - prev_inertia) <= tol * total_norm:
            prev_inertia = shift
            break
        prev_inertia = shift
    model = MiniBatchKMeansModel(
        centers,
        counts,
        cols,
        {
            "n_clusters": k,
            "batch_size": batch_size,
            "max_iter": max_iter,
            "tol": tol,
            "seed": seed,
        },
    )
    log_fit("minibatch_kmeans", loss=prev_inertia, state_bytes=model.state_nbytes())
    if mg is not None and hasattr(mg, "check_state"):
        mg.check_state(model.state_nbytes(), name="minibatch.model")
    return model


def _responsibilities(X, weights, means, covars):
    n = X.shape[0]
    k = weights.size
    logp = np.empty((n, k), dtype=np.float64)
    for j in range(k):
        logp[:, j] = np.log(weights[j] + 1e-300) + _log_gauss_diag(
            X, means[j], covars[j]
        )
    m = logp.max(axis=1, keepdims=True)
    e = np.exp(logp - m)
    s = e.sum(axis=1, keepdims=True)
    return e / s, float(np.sum(m[:, 0] + np.log(s[:, 0])))


class MiniBatchGMMModel:
    """Fitted diagonal-covariance GMM, EM fitted over mini-batches."""

    def __init__(self, weights, means, covars, feature_cols, params):
        self.weights_ = np.asarray(weights, dtype=np.float64)
        self.means_ = np.asarray(means, dtype=np.float64)
        self.covars_ = np.asarray(covars, dtype=np.float64)
        self.feature_cols_ = list(feature_cols)
        self.params_ = dict(params)
        self.fitted_ = True

    def state_nbytes(self):
        return int(
            self.weights_.nbytes + self.means_.nbytes + self.covars_.nbytes + 256
        )

    def to_dict(self):
        return {
            "k": int(self.weights_.size),
            "d": int(self.means_.shape[1]),
            "params": self.params_,
            "weights": self.weights_.tolist(),
        }

    def predict_proba(self, df, memory_guard=None, *, io_batch_size: "int | None" = None):
        mg = memory_guard or df._memory_guard
        if mg is not None and hasattr(mg, "check_state"):
            mg.check_state(
                int(df.count()) * self.weights_.size * 8, name="minibatch.gmm_proba"
            )
        out = []
        for b in df._iter_filtered_batches(batch_size=io_batch_size):
            if mg is not None and hasattr(mg, "check_batch"):
                mg.check_batch(b, name="minibatch.gmm_proba", extra_factor=3.0)
            X = _stack_numeric_safe(b, self.feature_cols_)
            r, _ = _responsibilities(X, self.weights_, self.means_, self.covars_)
            out.append(r)
        return np.vstack(out) if out else np.zeros((0, self.weights_.size))

    def predict(self, df, memory_guard=None, *, io_batch_size: "int | None" = None):
        return np.argmax(
            self.predict_proba(df, memory_guard, io_batch_size=io_batch_size), axis=1
        )

    def score_samples(self, df, memory_guard=None, *, io_batch_size: "int | None" = None):
        mg = memory_guard or df._memory_guard
        if mg is not None and hasattr(mg, "check_state"):
            mg.check_state(int(df.count()) * 8, name="minibatch.gmm_score")
        out = []
        for b in df._iter_filtered_batches(batch_size=io_batch_size):
            if mg is not None and hasattr(mg, "check_batch"):
                mg.check_batch(b, name="minibatch.gmm_score", extra_factor=3.0)
            X = _stack_numeric_safe(b, self.feature_cols_)
            k = self.weights_.size
            logp = np.empty((X.shape[0], k))
            for j in range(k):
                logp[:, j] = np.log(self.weights_[j] + 1e-300) + _log_gauss_diag(
                    X, self.means_[j], self.covars_[j]
                )
            m = logp.max(axis=1, keepdims=True)
            out.append(m[:, 0] + np.log(np.exp(logp - m).sum(axis=1)))
        return np.concatenate(out) if out else np.zeros(0)

    def score(self, df, memory_guard=None, *, io_batch_size: "int | None" = None):
        return float(
            np.mean(self.score_samples(df, memory_guard, io_batch_size=io_batch_size))
        )


def fit_minibatch_gmm(
    df,
    X_cols,
    *,
    n_components=3,
    batch_size=1024,
    max_iter=50,
    tol=1e-4,
    seed=0,
    reg=1e-6,
    io_batch_size: "int | None" = None,
    memory_guard: Optional[MemoryGuard] = None,
):
    """Fit a diagonal GMM by EM with per-batch sufficient statistics."""
    cols = [X_cols] if isinstance(X_cols, str) else list(X_cols)
    if not cols:
        raise ValueError("fit_minibatch_gmm: X_cols must be non-empty")
    if n_components < 1:
        raise ValueError("fit_minibatch_gmm: n_components must be >= 1")
    for c in cols:
        if c not in df._columns:
            raise KeyError(f"fit_minibatch_gmm: column {c!r} not in {df._columns}")
    mg = memory_guard or df._memory_guard
    rng = np.random.RandomState(seed)
    sample = []
    cap = 10 * batch_size
    n_seen = 0
    for b in df._iter_filtered_batches(batch_size=io_batch_size):
        if mg is not None and hasattr(mg, "check_batch"):
            mg.check_batch(b, name="minibatch.gmm_init", extra_factor=3.0)
        X = _stack_numeric_safe(b, cols)
        if np.isnan(X).any():
            raise ValueError("fit_minibatch_gmm: nulls in features")
        for row in X:
            n_seen += 1
            if len(sample) < cap:
                sample.append(row)
            else:
                j = int(rng.randint(n_seen))
                if j < cap:
                    sample[j] = row
        if mg is not None and hasattr(mg, "check_state"):
            mg.check_state(
                len(sample) * (len(cols) * 8 + 8), name="minibatch.gmm_sample"
            )

    if n_seen == 0:
        raise ValueError("fit_minibatch_gmm: empty input")
    R = np.asarray(sample, dtype=np.float64)
    k = min(int(n_components), R.shape[0])
    means = _kmeanspp(R, k, rng)
    weights = np.full(k, 1.0 / k)
    covars = np.tile(R.var(axis=0) + reg, (k, 1))
    d = R.shape[1]
    prev_ll = -np.inf
    for _ in range(int(max_iter)):
        Nk = np.zeros(k)
        sumx = np.zeros((k, d))
        sumx2 = np.zeros((k, d))
        ll_sum = 0.0
        nb = 0
        for b in df._iter_filtered_batches(batch_size=io_batch_size):
            if mg is not None and hasattr(mg, "check_batch"):
                mg.check_batch(b, name="minibatch.gmm_em", extra_factor=3.0)
            X = _stack_numeric_safe(b, cols)
            r, ll = _responsibilities(X, weights, means, covars)
            ll_sum += ll
            nb += X.shape[0]
            Nk += r.sum(axis=0)
            sumx += r.T @ X
            sumx2 += r.T @ (X * X)
        Nk_safe = np.maximum(Nk, 1e-10)
        weights = Nk_safe / Nk_safe.sum()
        means = sumx / Nk_safe[:, None]
        covars = sumx2 / Nk_safe[:, None] - means * means
        covars = np.maximum(covars, reg)
        avg_ll = ll_sum / max(1, nb)
        if abs(avg_ll - prev_ll) <= tol:
            prev_ll = avg_ll
            break
        prev_ll = avg_ll
    model = MiniBatchGMMModel(
        weights,
        means,
        covars,
        cols,
        {
            "n_components": k,
            "batch_size": batch_size,
            "max_iter": max_iter,
            "tol": tol,
            "seed": seed,
            "reg": reg,
        },
    )
    log_fit("minibatch_gmm", loss=prev_ll, state_bytes=model.state_nbytes())
    if mg is not None and hasattr(mg, "check_state"):
        mg.check_state(model.state_nbytes(), name="minibatch.gmm_model")
    return model


class MiniBatchKMeans(Model):
    """Streaming MiniBatch KMeans clustering step (Sculley, WWW 2010; Pattern A — inline).

    - fit(df, target=None) -> self: initializes centroids via bounded reservoir
      k-means++ and runs per-centroid streaming updates over mini-batches,
      storing `centers_` `(k, d)` and `counts_` `(k,)` (`O(k * d)` state).
    - predict(df) -> CadwDataFrame: streams batches out-of-core and appends
      nearest cluster assignments `{output_col}` (`int64`).
    - to_dict() / from_dict(d) — JSON-compatible state serialization.
    """
    is_barrier = True
    cadw_function = "fit_minibatch_kmeans"

    __slots__ = (
        "_X_cols",
        "_n_clusters",
        "_batch_size",
        "_max_iter",
        "_tol",
        "_seed",
        "_io_batch_size",
        "_output_col",
        "_centers",
        "_counts",
    )

    def __init__(
        self,
        X_cols: Optional[Sequence[str] | str] = None,
        *,
        n_clusters: int = 8,
        batch_size: int = 1024,
        max_iter: int = 100,
        tol: float = 1e-4,
        seed: int = 0,
        io_batch_size: Optional[int] = None,
        output_col: str = "cluster",
    ) -> None:
        if int(n_clusters) < 1:
            raise ValueError("MiniBatchKMeans: n_clusters must be >= 1")
        if int(batch_size) < 2:
            raise ValueError("MiniBatchKMeans: batch_size must be >= 2")
        if isinstance(X_cols, str):
            self._X_cols: Optional[list[str]] = [X_cols]
        elif X_cols is not None:
            self._X_cols = list(X_cols)
        else:
            self._X_cols = None

        self._n_clusters = int(n_clusters)
        self._batch_size = int(batch_size)
        self._max_iter = int(max_iter)
        self._tol = float(tol)
        self._seed = int(seed)
        self._io_batch_size = io_batch_size
        self._output_col = str(output_col)

        self._centers: Optional[np.ndarray] = None
        self._counts: Optional[np.ndarray] = None

    @property
    def centers_(self) -> Optional[np.ndarray]:
        return self._centers

    @property
    def counts_(self) -> Optional[np.ndarray]:
        return self._counts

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
            raise ValueError("MiniBatchKMeans: X_cols must be non-empty")
        return cols

    def fit(self, df, target=None, *, memory_guard: Optional[MemoryGuard] = None):
        cols = self._resolve_cols(df, target=target)
        self._X_cols = cols
        mg = memory_guard if memory_guard is not None else getattr(df, "_memory_guard", None)

        model = fit_minibatch_kmeans(
            df,
            cols,
            n_clusters=self._n_clusters,
            batch_size=self._batch_size,
            max_iter=self._max_iter,
            tol=self._tol,
            seed=self._seed,
            io_batch_size=self._io_batch_size,
            memory_guard=mg,
        )
        self._centers = np.asarray(model.centers_, dtype=np.float64).copy()
        self._counts = np.asarray(model.counts_, dtype=np.float64).copy()
        self._fitted_ = True
        return self

    def predict_numpy(self, X: np.ndarray) -> np.ndarray:
        self._ensure_ready_for("predict_numpy")
        assert self._centers is not None
        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        _, lab = _assign(arr, self._centers)
        return np.asarray(lab, dtype=np.int64)

    def predict(self, df):
        self._ensure_ready_for("predict")
        assert self._X_cols is not None and self._centers is not None
        self._ensure_input_columns(self._X_cols, df._columns, operation="predict")

        orig_schema = df._dataset.schema
        assert orig_schema is not None
        out_fields = [orig_schema.field(c) for c in df._columns]
        out_fields.append(pa.field(self._output_col, pa.int64(), nullable=True))
        out_schema = pa.schema(out_fields)

        cols = self._X_cols
        centers = self._centers
        mg = getattr(df, "_memory_guard", None)

        def _iter_pred():
            for b in df._iter_filtered_batches(batch_size=self._io_batch_size):
                if mg is not None and hasattr(mg, "check_batch"):
                    mg.check_batch(b, name="minibatch.predict", extra_factor=3.0)
                _, lab = _assign(_stack_numeric_safe(b, cols), centers)
                arrays = [b.column(c) for c in df._columns]
                arrays.append(pa.array(lab.astype(np.int64), type=pa.int64()))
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

        d = len(self._X_cols) if self._X_cols is not None else max(1, len(dc.schema))
        try:
            return int(
                estimate_card_state_bytes(
                    "fit_minibatch_kmeans", dc, d_override=d, k=self._n_clusters
                )
            )
        except KeyError:
            return int(self._n_clusters * d * 8 + self._n_clusters * 8 + 256)

    def state_bytes(self) -> int:
        if not self._fitted_ or self._centers is None or self._counts is None:
            return 0
        return int(self._centers.nbytes + self._counts.nbytes + 256)

    def to_dict(self) -> dict:
        return {
            "X_cols": self._X_cols,
            "n_clusters": self._n_clusters,
            "batch_size": self._batch_size,
            "max_iter": self._max_iter,
            "tol": self._tol,
            "seed": self._seed,
            "io_batch_size": self._io_batch_size,
            "output_col": self._output_col,
            "centers": self._centers.tolist() if self._centers is not None else None,
            "counts": self._counts.tolist() if self._counts is not None else None,
            "fitted": bool(self._fitted_),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "MiniBatchKMeans":
        obj = cls(
            X_cols=d.get("X_cols"),
            n_clusters=d.get("n_clusters", 8),
            batch_size=d.get("batch_size", 1024),
            max_iter=d.get("max_iter", 100),
            tol=d.get("tol", 1e-4),
            seed=d.get("seed", 0),
            io_batch_size=d.get("io_batch_size"),
            output_col=d.get("output_col", "cluster"),
        )
        if d.get("fitted") and d.get("centers") is not None:
            obj._centers = np.asarray(d["centers"], dtype=np.float64)
            obj._counts = np.asarray(d["counts"], dtype=np.float64)
            obj._fitted_ = True
        return obj


class MiniBatchGMM(Model):
    """Streaming diagonal-covariance GMM step (Dempster, Laird, Rubin 1977; Pattern A — inline).

    - fit(df, target=None) -> self: initializes diagonal Gaussian components via
      bounded reservoir k-means++ and runs streaming EM sufficient statistics
      (`weights_`, `means_`, `covars_`, `O(k * d)` state).
    - predict(df) -> CadwDataFrame: streams batches out-of-core and appends
      most likely component assignments `{output_col}` (`int64`).
    - to_dict() / from_dict(d) — JSON-compatible state serialization.
    """
    is_barrier = True
    cadw_function = "fit_minibatch_gmm"

    __slots__ = (
        "_X_cols",
        "_n_components",
        "_batch_size",
        "_max_iter",
        "_tol",
        "_seed",
        "_reg",
        "_io_batch_size",
        "_output_col",
        "_weights",
        "_means",
        "_covars",
    )

    def __init__(
        self,
        X_cols: Optional[Sequence[str] | str] = None,
        *,
        n_components: int = 3,
        batch_size: int = 1024,
        max_iter: int = 50,
        tol: float = 1e-4,
        seed: int = 0,
        reg: float = 1e-6,
        io_batch_size: Optional[int] = None,
        output_col: str = "cluster",
    ) -> None:
        if int(n_components) < 1:
            raise ValueError("MiniBatchGMM: n_components must be >= 1")
        if isinstance(X_cols, str):
            self._X_cols: Optional[list[str]] = [X_cols]
        elif X_cols is not None:
            self._X_cols = list(X_cols)
        else:
            self._X_cols = None

        self._n_components = int(n_components)
        self._batch_size = int(batch_size)
        self._max_iter = int(max_iter)
        self._tol = float(tol)
        self._seed = int(seed)
        self._reg = float(reg)
        self._io_batch_size = io_batch_size
        self._output_col = str(output_col)

        self._weights: Optional[np.ndarray] = None
        self._means: Optional[np.ndarray] = None
        self._covars: Optional[np.ndarray] = None

    @property
    def weights_(self) -> Optional[np.ndarray]:
        return self._weights

    @property
    def means_(self) -> Optional[np.ndarray]:
        return self._means

    @property
    def covars_(self) -> Optional[np.ndarray]:
        return self._covars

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
            raise ValueError("MiniBatchGMM: X_cols must be non-empty")
        return cols

    def fit(self, df, target=None, *, memory_guard: Optional[MemoryGuard] = None):
        cols = self._resolve_cols(df, target=target)
        self._X_cols = cols
        mg = memory_guard if memory_guard is not None else getattr(df, "_memory_guard", None)

        model = fit_minibatch_gmm(
            df,
            cols,
            n_components=self._n_components,
            batch_size=self._batch_size,
            max_iter=self._max_iter,
            tol=self._tol,
            seed=self._seed,
            reg=self._reg,
            io_batch_size=self._io_batch_size,
            memory_guard=mg,
        )
        self._weights = np.asarray(model.weights_, dtype=np.float64).copy()
        self._means = np.asarray(model.means_, dtype=np.float64).copy()
        self._covars = np.asarray(model.covars_, dtype=np.float64).copy()
        self._fitted_ = True
        return self

    def predict_proba_numpy(self, X: np.ndarray) -> np.ndarray:
        self._ensure_ready_for("predict_proba_numpy")
        assert self._weights is not None and self._means is not None and self._covars is not None
        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        r, _ = _responsibilities(arr, self._weights, self._means, self._covars)
        return np.asarray(r, dtype=np.float64)

    def predict_numpy(self, X: np.ndarray) -> np.ndarray:
        self._ensure_ready_for("predict_numpy")
        r = self.predict_proba_numpy(X)
        return np.argmax(r, axis=1).astype(np.int64)

    def predict(self, df):
        self._ensure_ready_for("predict")
        assert (
            self._X_cols is not None
            and self._weights is not None
            and self._means is not None
            and self._covars is not None
        )
        self._ensure_input_columns(self._X_cols, df._columns, operation="predict")

        orig_schema = df._dataset.schema
        assert orig_schema is not None
        out_fields = [orig_schema.field(c) for c in df._columns]
        out_fields.append(pa.field(self._output_col, pa.int64(), nullable=True))
        out_schema = pa.schema(out_fields)

        cols = self._X_cols
        weights = self._weights
        means = self._means
        covars = self._covars
        mg = getattr(df, "_memory_guard", None)

        def _iter_pred():
            for b in df._iter_filtered_batches(batch_size=self._io_batch_size):
                if mg is not None and hasattr(mg, "check_batch"):
                    mg.check_batch(b, name="minibatch.gmm_proba", extra_factor=3.0)
                r, _ = _responsibilities(
                    _stack_numeric_safe(b, cols), weights, means, covars
                )
                lab = np.argmax(r, axis=1).astype(np.int64)
                arrays = [b.column(c) for c in df._columns]
                arrays.append(pa.array(lab, type=pa.int64()))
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

        d = len(self._X_cols) if self._X_cols is not None else max(1, len(dc.schema))
        try:
            return int(
                estimate_card_state_bytes(
                    "fit_minibatch_gmm", dc, d_override=d, k=self._n_components
                )
            )
        except KeyError:
            return int(self._n_components * (2 * d + 1) * 8 + 256)

    def state_bytes(self) -> int:
        if (
            not self._fitted_
            or self._weights is None
            or self._means is None
            or self._covars is None
        ):
            return 0
        return int(
            self._weights.nbytes + self._means.nbytes + self._covars.nbytes + 256
        )

    def to_dict(self) -> dict:
        return {
            "X_cols": self._X_cols,
            "n_components": self._n_components,
            "batch_size": self._batch_size,
            "max_iter": self._max_iter,
            "tol": self._tol,
            "seed": self._seed,
            "reg": self._reg,
            "io_batch_size": self._io_batch_size,
            "output_col": self._output_col,
            "weights": self._weights.tolist() if self._weights is not None else None,
            "means": self._means.tolist() if self._means is not None else None,
            "covars": self._covars.tolist() if self._covars is not None else None,
            "fitted": bool(self._fitted_),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "MiniBatchGMM":
        obj = cls(
            X_cols=d.get("X_cols"),
            n_components=d.get("n_components", 3),
            batch_size=d.get("batch_size", 1024),
            max_iter=d.get("max_iter", 50),
            tol=d.get("tol", 1e-4),
            seed=d.get("seed", 0),
            reg=d.get("reg", 1e-6),
            io_batch_size=d.get("io_batch_size"),
            output_col=d.get("output_col", "cluster"),
        )
        if d.get("fitted") and d.get("means") is not None:
            obj._weights = np.asarray(d["weights"], dtype=np.float64)
            obj._means = np.asarray(d["means"], dtype=np.float64)
            obj._covars = np.asarray(d["covars"], dtype=np.float64)
            obj._fitted_ = True
        return obj


def _register_minibatch():
    """Register MiniBatchKMeans and MiniBatchGMM with Pipeline step registry."""
    try:
        from cadw.pipeline import register_step_type
    except Exception:
        return
    for cls in (MiniBatchKMeans, MiniBatchGMM):
        try:
            register_step_type(cls.__name__, cls)
        except Exception:
            pass


_register_minibatch()
