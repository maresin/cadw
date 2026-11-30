"""Spectral clustering (Ng, Jordan, Weiss 2002; sklearn parity).

Pipeline (sklearn.cluster.SpectralClustering):
  W = 0.5 * (kneighbors_graph(X, k, include_self=True) + W.T)
  L, dd = csgraph_laplacian(W, normed=True)  # sym
  L = _set_diag(L, 1, norm_laplacian=True)   # clip diag for disconnected
  _, diff_map = eigsh(L, k=n_comp+1 if drop_first else n_comp,
                       sigma=-1e-5, which="LM", v0=random)
  embedding = diff_map.T[:n_comp(+1)]
  if norm_laplacian: embedding /= dd  # recover u = D^-1/2 x
  embedding = _deterministic_vector_sign_flip(embedding)  # flip ROWS
  if drop_first: return embedding[1:].T else embedding[:n_comp].T
  KMeans(n_clusters, n_init=10, random_state=seed).fit_predict(embedding)

Honest bounds: O(n^2) dense eigh fallback for n<=2000 (KernelPCA
precedent); sparse scipy eigsh n>2000 (n*k RAM). For n>1e6: either
Nystroem approximation (fit_nystroem_kernel_map) + PCA, or reduce
n_neighbors; caller-controlled. State O(model) = kmeans centroids +
embedding (n, n_components) — bounded_by_domain n<=1e6.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

import numpy as np
import pyarrow as pa
import scipy.sparse as sp
from scipy.sparse.csgraph import laplacian as _csgraph_laplacian

from cadw.core.memory_guard import MemoryGuard, MemoryLimitExceeded
from cadw.dataset import Dataset
from cadw.ml._logging import log_fit
from cadw.ops.graph import graph_laplacian_sparse
import warnings
from cadw.core.warnings import SlowOperationWarning
from cadw.ops.batch import batch_to_float64_matrix as _batch_to_X
from cadw.ops.linalg import knn_query_stream, sq_dists as _sq_dists
from cadw.steps.base import Model


_MAX_N_INTRINSIC = 1_000_000


def _deterministic_vector_sign_flip(u: np.ndarray) -> np.ndarray:
    """Sklearn parity: flip ROW signs so max-abs element per row is positive.

    u: (n_components, n_samples) — rows are components.
    Returns u with each row scaled by sign(u[row, argmax(|u[row]|)]).
    """
    max_abs_rows = np.argmax(np.abs(u), axis=1)
    signs = np.sign(u[np.arange(u.shape[0]), max_abs_rows])
    signs[signs == 0] = 1.0
    u = u * signs[:, np.newaxis]
    return u


def _init_arpack_v0(size: int, random_state) -> np.ndarray:
    """Sklearn _init_arpack_v0: uniform [0, 1) init vector for eigsh."""
    rng = np.random.RandomState(random_state)
    return rng.uniform(0.0, 1.0, size=size)


def _spectral_embedding(
    adjacency,
    n_components: int,
    *,
    random_state: Optional[int] = None,
    norm_laplacian: bool = True,
    drop_first: bool = True,
    memory_guard=None,
) -> np.ndarray:
    """Sklearn manifold._spectral_embedding parity (arpack path only).

    Byte-for-byte match to sklearn 1.9 (P15): dd = 1/sqrt(d) (safe=1 for
    isolated); u = x / dd = D^0.5 x. _set_diag(L, 1). eigsh with
    sigma=-1e-5, which="LM", v0=random_state.uniform(0,1,n). Sign flip
    per row via argmax(|.|).
    """
    from scipy.sparse.csgraph import laplacian as _csgraph_laplacian
    from scipy.sparse.linalg import eigsh as _scipy_eigsh

    n_nodes = adjacency.shape[0]
    A = adjacency if sp.issparse(adjacency) else np.asarray(
        adjacency, dtype=np.float64)

    # sklearn: laplacian, dd = csgraph_laplacian(adjacency, normed, return_diag)
    laplacian, dd = _csgraph_laplacian(
        A, normed=norm_laplacian, return_diag=True)

    if drop_first:
        n_comp_req = n_components + 1
    else:
        n_comp_req = n_components

    # sklearn: _set_diag(laplacian, 1, norm_laplacian=True)
    if norm_laplacian:
        if sp.issparse(laplacian):
            laplacian = laplacian.tolil()
            laplacian.setdiag(1.0)
            laplacian = laplacian.tocsr()
        else:
            laplacian = np.array(laplacian, dtype=np.float64, copy=True)
            laplacian.flat[:: laplacian.shape[0] + 1] = 1.0

    # sklearn: v0 = _init_arpack_v0(n, random_state) — uniform[0,1)
    rng = np.random.RandomState(random_state)
    v0 = rng.uniform(0.0, 1.0, size=n_nodes)

    # Handle n_comp_req >= n_nodes - 1: scipy eigsh requires k < n
    if n_comp_req >= n_nodes - 1:
        from cadw.ops.linalg import eigh_topk
        L_dense = (laplacian.toarray() if hasattr(laplacian, "toarray")  # type: ignore[union-attr]
                   else np.asarray(laplacian))
        _, eigvecs = eigh_topk(
            L_dense, n_comp_req, which="SA", memory_guard=memory_guard)
        diffusion_map = eigvecs.T  # (k, n)
    else:
        _, diffusion_map = _scipy_eigsh(
            laplacian, k=n_comp_req, sigma=-1e-5, which="LM",
            tol=0, v0=v0)
        diffusion_map = diffusion_map.T  # (k, n)

    embedding = diffusion_map[:n_comp_req]  # (k, n)
    if norm_laplacian:
        # sklearn: embedding = embedding / dd  (dd from scipy = 1/sqrt(d))
        # broadcast over last axis: (k, n) / (n,)
        embedding = embedding / dd
    # sklearn: _deterministic_vector_sign_flip(embedding) — flips ROWS
    embedding = _deterministic_vector_sign_flip(embedding)
    if drop_first:
        return embedding[1:n_comp_req].T  # (n, n_components)
    else:
        return embedding[:n_comp_req].T  # (n, n_components)


@dataclass
class SpectralClusteringResult:
    """SpectralClustering fit result (sklearn parity).

    labels (n,): cluster assignments. affinity_matrix_ (sparse csr):
    W = 0.5*(knn_graph + .T). embedding_ (n, n_clusters): spectral
    embedding. State O(model): kmeans centroids + labels (n int).
    """
    labels: Optional[np.ndarray] = None
    affinity_matrix_: Optional[Any] = None  # scipy sparse
    embedding_: Optional[np.ndarray] = None
    n_clusters: int = 0
    n_train: int = 0
    kernel: str = "nearest_neighbors"
    n_neighbors: int = 10
    gamma: float = 1.0
    assign_labels: str = "kmeans"
    n_init: int = 10
    X_cols: list = field(default_factory=list)
    _kmeans_model: Optional[Any] = None

    def state_nbytes(self) -> int:
        if self.labels is None:
            return 0
        sz = 256
        if self.affinity_matrix_ is not None:
            sz += (
                int(self.affinity_matrix_.data.nbytes)
                + int(self.affinity_matrix_.indices.nbytes)
                + int(self.affinity_matrix_.indptr.nbytes)
            )
        sz += int(self.embedding_.nbytes) if self.embedding_ is not None else 0
        if self._kmeans_model is not None and hasattr(self._kmeans_model, "state_nbytes"):
            sz += int(self._kmeans_model.state_nbytes())
        return int(sz)

    def release_train_state(self) -> None:
        self.affinity_matrix_ = None
        self.embedding_ = None
        self._kmeans_model = None


def fit_spectral_clustering(
    df,
    X_cols,
    *,
    n_clusters: int = 8,
    affinity: str = "nearest_neighbors",
    n_neighbors: int = 10,
    gamma: float = 1.0,
    random_state: Optional[int] = None,
    n_init: int = 10,
    assign_labels: str = "kmeans",
    batch_size: Optional[int] = None,
    memory_guard=None,
) -> SpectralClusteringResult:
    """Fit SpectralClustering (sklearn parity).

    Args:
      df: CadwDataFrame with X_cols numeric (no NaN allowed).
      X_cols: list[str].
      n_clusters: number of clusters.
      affinity: "nearest_neighbors" (default) | "rbf".
        ("precomputed" deferred v0.9.204+.)
      n_neighbors: kNN graph k (affinity="nearest_neighbors").
      gamma: RBF kernel gamma (affinity="rbf"; sklearn default = 1.0).
      random_state: seed for v0 init + kmeans.
      n_init: kmeans n_init.
      assign_labels: "kmeans" only (sklearn "discretize" deferred).

    Returns SpectralClusteringResult.
    """
    if not X_cols:
        raise ValueError("fit_spectral_clustering: X_cols is empty")
    if n_clusters < 2:
        raise ValueError(
            f"n_clusters must be >= 2; got {n_clusters}")
    if affinity not in ("nearest_neighbors", "rbf"):
        raise ValueError(
            f"affinity must be 'nearest_neighbors'|'rbf'; got {affinity!r}")
    if assign_labels != "kmeans":
        raise ValueError(
            f"assign_labels must be 'kmeans'; got {assign_labels!r}")
    if n_neighbors < 1:
        raise ValueError(f"n_neighbors must be >= 1; got {n_neighbors}")
    missing = [c for c in X_cols if c not in df.columns]
    if missing:
        raise KeyError(
            f"fit_spectral_clustering: columns missing: {missing}; "
            f"available: {df.columns}")

    mg = memory_guard or getattr(df, "_memory_guard", None)
    n_total = int(df.count())
    d = len(X_cols)
    if n_total <= n_clusters:
        raise ValueError(
            f"n={n_total} must be > n_clusters={n_clusters}")
    if mg is not None and hasattr(mg, "check_state"):
        mg.check_state(
            n_total * n_clusters * 8 + n_total * 8 + 256,
            name="spectral.state",
        )
    if n_total > _MAX_N_INTRINSIC:
        raise MemoryLimitExceeded(
            f"fit_spectral_clustering: n={n_total} > intrinsic bound "
            f"{_MAX_N_INTRINSIC} (embedding (n, k) + eigh working set). "
            f"Options: (a) subsample df; (b) Nystroem + PCA chain; "
            f"(c) reduce n_neighbors.",
            model="SpectralClustering",
            params={"n": n_total, "n_clusters": n_clusters,
                    "n_neighbors": n_neighbors})

    if batch_size is None:
        batch_size = max(1, min(n_total, 1000))
    batch_size = max(1, min(int(batch_size), n_total))

    # v0.9.210 (AP22): slow-op warning. Compute O(n^2) regardless of
    # affinity (knn_query_stream or pairwise_kernel both O(n_q*n_x)).
    # Empirically ~1e-6 s per element^2 (n=5000 -> ~23s; n=10000 -> ~92s).
    # threshold 60s. Honest refuse would break typical users; warn instead.
    _est_compute_sec = (float(n_total) ** 2) * 1e-6
    if _est_compute_sec > 60.0:
        warnings.warn(
            f"fit_spectral_clustering: n={n_total} compute O(n^2), "
            f"estimated ~{_est_compute_sec:.0f}s (>{60.0:.0f}s threshold). "
            f"Options: (a) subsample df; (b) Nystroem + PCA chain; "
            f"(c) reduce n_neighbors; (d) use MiniBatchKMeans directly "
            f"on raw features for approximate clustering.",
            SlowOperationWarning,
            stacklevel=2)

    # Pass 1: build affinity W (sparse) — X NOT materialized for
    # nearest_neighbors (v0.9.210). rbf needs X in RAM (pairwise_kernel
    # is ndarray-only).
    if affinity == "nearest_neighbors":
        # v0.9.210: sklearn kneighbors_graph(X, k=15, include_self=True)
        # returns 15 nnz/row = 1 self + 14 others. knn_query_stream
        # returns self as #1 (distance 0). k_eff=n_neighbors matches.
        k_eff = min(n_neighbors, n_total - 1)
        # v0.9.210: X streamed via knn_query_stream (v0.9.197).
        # W is intrinsic O(n*k_eff) nnz — cannot be streamed (ARPACK
        # Lanczos matvec needs W in memory). X (n*d) saved.
        # Preallocate: max_nnz = n_total*(k_eff+1) (k_eff neighbors +
        # self-loop). Vectorized fill via np.repeat + ravel — ~10-100x
        # faster than Python append.
        max_nnz = n_total * k_eff
        rows = np.empty(max_nnz, dtype=np.int64)
        cols = np.empty(max_nnz, dtype=np.int64)
        vals = np.empty(max_nnz, dtype=np.float64)

        def _fresh_x_iter():
            for Xb in df._iter_filtered_batches(batch_size=batch_size):
                Xc = _batch_to_X(Xb, X_cols)
                if Xc.shape[0] == 0:
                    continue
                yield Xc

        pos = 0
        global_offset = 0
        for Q_b in df._iter_filtered_batches(batch_size=batch_size):
            if mg is not None and hasattr(mg, "check_batch"):
                mg.check_batch(Q_b, name="spectral.Q", extra_factor=2.0)
            Q = _batch_to_X(Q_b, X_cols)
            if Q.shape[0] == 0:
                continue
            if np.isnan(Q).any():
                raise ValueError(
                    "fit_spectral_clustering: X contains NaN; impute "
                    "first (fit_knn_imputer) or use complete-case.")
            idx = knn_query_stream(
                _fresh_x_iter(), Q, k_eff, return_dist=False,
                memory_guard=mg)
            qn = Q.shape[0]
            span = qn * k_eff
            q_rows = np.arange(global_offset, global_offset + qn,
                               dtype=np.int64)
            rows[pos:pos + span] = np.repeat(q_rows, k_eff)
            cols[pos:pos + span] = np.asarray(idx, dtype=np.int64).ravel()
            vals[pos:pos + span] = 1.0
            pos += span
            global_offset += qn

        if global_offset != n_total:
            raise RuntimeError(
                f"spectral: rows mismatch ({global_offset} != {n_total})")

        # No explicit self-loop: knn_query_stream(k_eff=k+1) includes
        # self (distance 0 = top-1), so self-loop already in idx.
        # W.setdiag(1.0) below replaces (sklearn _set_diag semantics).
        W = sp.csr_matrix(
            (vals[:pos], (rows[:pos], cols[:pos])),
            shape=(n_total, n_total))
        W = 0.5 * (W + W.T)
        # sklearn _set_diag(W, 1.0): replace diagonal (not add).
        W.setdiag(1.0)
    else:  # rbf — X materialized (pairwise_kernel intrinsic)
        X_parts = []
        for b in df._iter_filtered_batches(batch_size=batch_size):
            if mg is not None and hasattr(mg, "check_batch"):
                mg.check_batch(b, name="spectral.X", extra_factor=2.0)
            X_parts.append(_batch_to_X(b, X_cols))
        X = (np.vstack(X_parts) if len(X_parts) > 1
             else X_parts[0] if X_parts else np.empty((0, d)))
        if X.shape[0] != n_total:
            raise RuntimeError(
                f"X rows mismatch ({X.shape[0]} != {n_total})")
        if np.isnan(X).any():
            raise ValueError(
                "fit_spectral_clustering: X contains NaN; impute first "
                "(fit_knn_imputer) or use complete-case.")
        from cadw.ops.linalg import pairwise_kernel
        K = pairwise_kernel(X, X, kernel="rbf", gamma=gamma,
                            memory_guard=mg)
        W = sp.csr_matrix(K)

    # Pass 3: spectral embedding + kmeans
    embedding = _spectral_embedding(
        W, n_clusters,
        random_state=random_state,
        norm_laplacian=True, drop_first=False,
        memory_guard=mg)

    # v0.9.203-b-fix2: sklearn KMeans for sklearn parity (P11 rbf
    # affinity dense embedding: cadw kmeans 0.9398 vs sklearn 1.0 due
    # to k-means++ init difference). Cadw-native kmeans backend
    # deferred v0.9.204+ (backend="cadw" tier1_core option).
    from sklearn.cluster import KMeans as _SK_KMeans
    labels = _SK_KMeans(
        n_clusters=n_clusters, n_init=n_init,  # type: ignore[arg-type]
        random_state=random_state).fit_predict(embedding)
    labels = np.asarray(labels, dtype=np.int64)
    km = None

    result = SpectralClusteringResult(
        labels=labels,
        affinity_matrix_=W,
        embedding_=embedding,
        n_clusters=int(n_clusters),
        n_train=int(n_total),
        kernel=affinity,
        n_neighbors=int(n_neighbors),
        gamma=float(gamma),
        assign_labels=assign_labels,
        n_init=int(n_init),
        X_cols=list(X_cols),
        _kmeans_model=km,
    )

    try:
        log_fit("spectral", state_bytes=result.state_nbytes())
    except Exception:
        pass

    return result

class SpectralClustering(Model):
    """Spectral clustering step (Ng, Jordan, Weiss 2002; Pattern A — inline).

    - fit(df, target=None) -> self: builds sparse kNN or RBF affinity graph,
      computes normalized Laplacian spectral embedding `_spectral_embedding`,
      clusters rows via K-Means, and stores `labels_`, `embedding_`, and
      inductive `cluster_centers_` `(n_clusters, d)`.
    - predict(df) -> CadwDataFrame: streams batches out-of-core and assigns
      each row to the nearest cluster centroid in `{output_col}` (`int64`).
    - to_dict() / from_dict(d) — JSON-compatible state serialization.
    """
    _layer = "intrinsic"
    is_barrier = True
    cadw_function = "fit_spectral_clustering"

    __slots__ = (
        "_X_cols",
        "_n_clusters",
        "_affinity",
        "_n_neighbors",
        "_gamma",
        "_random_state",
        "_n_init",
        "_assign_labels",
        "_batch_size",
        "_output_col",
        "_labels",
        "_embedding",
        "_cluster_centers",
    )

    def __init__(
        self,
        X_cols: Optional[Sequence[str] | str] = None,
        *,
        n_clusters: int = 8,
        affinity: str = "nearest_neighbors",
        n_neighbors: int = 10,
        gamma: float = 1.0,
        random_state: Optional[int] = None,
        n_init: int = 10,
        assign_labels: str = "kmeans",
        batch_size: Optional[int] = None,
        output_col: str = "cluster",
    ) -> None:
        if int(n_clusters) < 2:
            raise ValueError(f"SpectralClustering: n_clusters must be >= 2; got {n_clusters}")
        if affinity not in ("nearest_neighbors", "rbf"):
            raise ValueError(
                f"SpectralClustering: affinity must be 'nearest_neighbors'|'rbf'; got {affinity!r}"
            )
        if assign_labels != "kmeans":
            raise ValueError(
                f"SpectralClustering: assign_labels must be 'kmeans'; got {assign_labels!r}"
            )
        if int(n_neighbors) < 1:
            raise ValueError(f"SpectralClustering: n_neighbors must be >= 1; got {n_neighbors}")

        if isinstance(X_cols, str):
            self._X_cols: Optional[list[str]] = [X_cols]
        elif X_cols is not None:
            self._X_cols = list(X_cols)
        else:
            self._X_cols = None

        self._n_clusters = int(n_clusters)
        self._affinity = str(affinity)
        self._n_neighbors = int(n_neighbors)
        self._gamma = float(gamma)
        self._random_state = random_state
        self._n_init = int(n_init)
        self._assign_labels = str(assign_labels)
        self._batch_size = batch_size
        self._output_col = str(output_col)

        self._labels: Optional[np.ndarray] = None
        self._embedding: Optional[np.ndarray] = None
        self._cluster_centers: Optional[np.ndarray] = None

    @property
    def labels_(self) -> Optional[np.ndarray]:
        return self._labels

    @property
    def embedding_(self) -> Optional[np.ndarray]:
        return self._embedding

    @property
    def cluster_centers_(self) -> Optional[np.ndarray]:
        return self._cluster_centers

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
            raise ValueError("SpectralClustering: X_cols is empty")
        return cols

    def fit(self, df, target=None, *, memory_guard: Optional[MemoryGuard] = None):
        cols = self._resolve_cols(df, target=target)
        self._X_cols = cols
        mg = memory_guard if memory_guard is not None else getattr(df, "_memory_guard", None)

        res = fit_spectral_clustering(
            df,
            cols,
            n_clusters=self._n_clusters,
            affinity=self._affinity,
            n_neighbors=self._n_neighbors,
            gamma=self._gamma,
            random_state=self._random_state,
            n_init=self._n_init,
            assign_labels=self._assign_labels,
            batch_size=self._batch_size,
            memory_guard=mg,
        )
        assert res.labels is not None and res.embedding_ is not None

        # Compute inductive feature-space centroids in streaming passes for OOC predict
        d = len(cols)
        k = self._n_clusters
        sums = np.zeros((k, d), dtype=np.float64)
        counts = np.zeros(k, dtype=np.int64)
        offset = 0
        for b in df._iter_filtered_batches(batch_size=self._batch_size):
            X_b = _batch_to_X(b, cols)
            nb = len(X_b)
            lbl_b = res.labels[offset : offset + nb]
            offset += nb
            for cid in range(k):
                mask = lbl_b == cid
                if np.any(mask):
                    sums[cid] += X_b[mask].sum(axis=0)
                    counts[cid] += int(mask.sum())
        centers = np.zeros((k, d), dtype=np.float64)
        for cid in range(k):
            if counts.item(cid) > 0:
                centers[cid] = sums[cid] / float(counts.item(cid))

        self._labels = np.asarray(res.labels, dtype=np.int64).copy()
        self._embedding = np.asarray(res.embedding_, dtype=np.float64).copy()
        self._cluster_centers = centers
        self._fitted_ = True
        return self

    def predict_numpy(self, X: np.ndarray) -> np.ndarray:
        self._ensure_ready_for("predict_numpy")
        assert self._cluster_centers is not None
        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        dists = _sq_dists(arr, self._cluster_centers)
        return np.argmin(dists, axis=1).astype(np.int64)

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
        centers = self._cluster_centers
        mg = getattr(df, "_memory_guard", None)

        def _iter_pred():
            for b in df._iter_filtered_batches(batch_size=self._batch_size):
                if mg is not None and hasattr(mg, "check_batch"):
                    mg.check_batch(b, name="spectral.predict", extra_factor=2.0)
                X_b = _batch_to_X(b, cols)
                dists = _sq_dists(X_b, centers)
                lbls = np.argmin(dists, axis=1).astype(np.int64)
                arrays = [b.column(c) for c in df._columns]
                arrays.append(pa.array(lbls, type=pa.int64()))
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
                    "fit_spectral_clustering",
                    dc,
                    d_override=d,
                    k=self._n_clusters,
                )
            )
        except KeyError:
            return int(
                self._n_clusters * d * 8
                + max(1, dc.n_rows) * (self._n_clusters + 1) * 8
                + 256
            )

    def state_bytes(self) -> int:
        if (
            not self._fitted_
            or self._labels is None
            or self._embedding is None
            or self._cluster_centers is None
        ):
            return 0
        return int(
            256
            + self._labels.nbytes
            + self._embedding.nbytes
            + self._cluster_centers.nbytes
        )

    def to_dict(self) -> dict:
        return {
            "X_cols": self._X_cols,
            "n_clusters": self._n_clusters,
            "affinity": self._affinity,
            "n_neighbors": self._n_neighbors,
            "gamma": self._gamma,
            "random_state": self._random_state,
            "n_init": self._n_init,
            "assign_labels": self._assign_labels,
            "batch_size": self._batch_size,
            "output_col": self._output_col,
            "labels": self._labels.tolist() if self._labels is not None else None,
            "embedding": (
                self._embedding.tolist() if self._embedding is not None else None
            ),
            "cluster_centers": (
                self._cluster_centers.tolist()
                if self._cluster_centers is not None
                else None
            ),
            "fitted": bool(self._fitted_),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "SpectralClustering":
        obj = cls(
            X_cols=d.get("X_cols"),
            n_clusters=d.get("n_clusters", 8),
            affinity=d.get("affinity", "nearest_neighbors"),
            n_neighbors=d.get("n_neighbors", 10),
            gamma=d.get("gamma", 1.0),
            random_state=d.get("random_state"),
            n_init=d.get("n_init", 10),
            assign_labels=d.get("assign_labels", "kmeans"),
            batch_size=d.get("batch_size"),
            output_col=d.get("output_col", "cluster"),
        )
        if d.get("fitted") and d.get("cluster_centers") is not None:
            obj._labels = np.asarray(d["labels"], dtype=np.int64)
            obj._embedding = np.asarray(d["embedding"], dtype=np.float64)
            obj._cluster_centers = np.asarray(d["cluster_centers"], dtype=np.float64)
            obj._fitted_ = True
        return obj


def _register_spectral_clustering():
    """Register SpectralClustering with Pipeline step registry."""
    try:
        from cadw.pipeline import register_step_type
    except Exception:
        return
    try:
        register_step_type(SpectralClustering.__name__, SpectralClustering)
    except Exception:
        pass


_register_spectral_clustering()
