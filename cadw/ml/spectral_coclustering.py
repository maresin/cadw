"""Spectral co-clustering (Dhillon 2001).

Bipartite spectral clustering on a checkerboard matrix A (r x c). Rows
and columns are clustered simultaneously on the spectral embedding.

Reference:
  Dhillon 2001, "Co-clustering documents and words using bipartite
  spectral graph partitioning", KDD 2001.

Sklearn parity: SpectralCoclustering(svd_method='randomized', n_init=10,
init='k-means++'). Note: sklearn svd_method='arpack' has a known issue
(svds returns unsorted sigmas; n_discard=1 drops arbitrary) — CADW uses
exact eigh (always sorted descending) and is bit-correct, potentially
more accurate than sklearn's randomized path on k>=3.

OOC pattern (ROADMAP §OOC by primitive #1 batch-layer):
  - axis = r (rows unbounded): chunked Reduce passes
  - gram_dim = c (bounded): state c^2 * f64 (eigh Gram)
  - honest bound: bounded_by_window {gram_dim: 1e4} = 800 MB Gram
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np
import pyarrow as pa

from cadw.core.memory_guard import MemoryGuard
from cadw.core.spill import SpillArray, AutoArrayResult
from cadw.dataset.dataset import Dataset
from cadw.ml._logging import log_fit
from cadw.ops.batch import batch_to_float64_matrix as _batch_to_X
from cadw.ops.linalg import eigh_topk, sq_dists
from cadw.steps.base import Model


def _svd_flip_columns(V):
    """Sklearn svd_flip(u_based_decision=False) column-wise in-place.

    For each column, find argmax(|col|); if negative, flip column sign.
    """
    V = V.copy()
    for j in range(V.shape[1]):
        col = V[:, j]
        idx = int(np.argmax(np.abs(col)))
        if col[idx] < 0:
            V[:, j] *= -1
    return V


@dataclass
class SpectralCoclusteringResult:
    """SpectralCoclustering fit result (Dhillon 2001).

    row_labels_: (r,) int64 — AutoArrayResult (spillable) or ndarray
    column_labels_: (c,) int64 — ndarray (c bounded, RAM)
    row_diag_: (r,) f64 — NOT stored (recomputable)
    col_diag_: (c,) f64 — RAM
    sigma_: (k_used,) f64 — sqrt eigenvalues (after n_discard)
    n_clusters: int
    r, c: int (input dims)
    k_sv: int (svd order = 1 + ceil(log2(k)))
    """
    row_labels_: object = None       # AutoArrayResult | np.ndarray
    column_labels_: Optional[np.ndarray] = None
    col_diag_: Optional[np.ndarray] = None
    sigma_: Optional[np.ndarray] = None
    n_clusters: int = 0
    r: int = 0
    c: int = 0
    k_sv: int = 0

    def state_nbytes(self) -> int:
        """Persistent state: col_labels (c) + col_diag (c) + sigma (k_used)
        + row_labels handle (SpillArray disk O(r) not counted — RAM O(chunk))
        + header 256.
        """
        sz = 256
        if self.column_labels_ is not None:
            sz += int(self.column_labels_.nbytes)
        if self.col_diag_ is not None:
            sz += int(self.col_diag_.nbytes)
        if self.sigma_ is not None:
            sz += int(self.sigma_.nbytes)
        return int(sz)

    def to_dict(self) -> dict:
        return {
            "n_clusters": int(self.n_clusters),
            "r": int(self.r),
            "c": int(self.c),
            "k_sv": int(self.k_sv),
            "sigma": self.sigma_.tolist() if self.sigma_ is not None else [],
            "col_diag_shape": (self.col_diag_.shape
                               if self.col_diag_ is not None else None),
        }


def fit_spectral_coclustering(
    df,
    X_cols,
    n_clusters: int = 3,
    *,
    n_discard: int = 1,
    chunk_size: Optional[int] = None,
    memory_guard: Optional[MemoryGuard] = None,
    random_state: int = 0,
) -> SpectralCoclusteringResult:
    """Spectral co-clustering on bipartite matrix df[X_cols].

    Args:
      df: CadwDataFrame, rows = one side of bipartite (users, docs),
          X_cols = other side (items, terms). Values must be non-negative
          (sklearn `make_nonnegative`; negative -> 0).
      X_cols: list of numeric column names; c = len(X_cols).
      n_clusters: int >= 1; k.
      n_discard: default 1 (sklearn); drop n_discard largest sigmas.
      chunk_size: rows per batch (auto from guard if None).
      memory_guard: optional.
      random_state: for kmeans.

    Returns SpectralCoclusteringResult.

    OOC (pattern #1 batch-layer):
      - state = c^2*f64 (Gram) + c*k_sv*f64 + chunk*(c+k_sv)*f64*2 + 256
      - independent of r (rows unbounded)
      - bounded_by_window {axis: gram_dim = min(r,c), bound: 1e4}
        (c^2*8 = 800 MB at c=1e4 — realistic vocab/items range)

    Raises ValueError / KeyError / MemoryLimitExceeded.
    """
    if not X_cols:
        raise ValueError("fit_spectral_coclustering: X_cols is empty")
    X_cols = list(X_cols)
    if not isinstance(n_clusters, int):
        raise TypeError(
            f"n_clusters must be int; got {type(n_clusters).__name__}")
    if n_clusters < 1:
        raise ValueError(f"n_clusters must be >= 1; got {n_clusters}")
    if n_discard < 0:
        raise ValueError(f"n_discard must be >= 0; got {n_discard}")
    missing = [c for c in X_cols if c not in df.columns]
    if missing:
        raise KeyError(
            f"X_cols missing: {missing}; available: {df.columns}")

    mg = memory_guard or getattr(df, "_memory_guard", None)
    if mg is None:
        mg = MemoryGuard(max_memory_mb=64)
    r = int(df.count())
    c = len(X_cols)
    if r < 1 or c < 1:
        raise ValueError(f"need r>=1 and c>=1; got r={r}, c={c}")

    k_sv = 1 + int(np.ceil(np.log2(max(1, n_clusters))))
    k_used = k_sv - n_discard
    if k_used < 1:
        raise ValueError(
            f"n_discard={n_discard} >= k_sv={k_sv}; no singular vectors "
            f"left. Reduce n_discard or increase n_clusters.")
    if k_used > min(r, c):
        raise ValueError(
            f"k_used={k_used} > min(r={r}, c={c}); "
            f"reduce n_clusters or n_discard")

    if chunk_size is None:
        try:
            avail = (mg.available_bytes() if mg is not None else 8 << 20)
        except Exception:
            avail = 8 << 20
        target = min(8 << 20, avail // 20)
        bsz = max(1, target // max(1, (c + k_sv + 4) * 16))
        bsz = min(int(bsz), r)
    else:
        bsz = max(1, int(chunk_size))
    bsz = max(1, min(bsz, r))

    # state guard: Gram + V + transients
    state_bytes = (c * c * 8             # G (c,c)
                   + c * k_sv * 8        # V (c,k_sv)
                   + k_sv * 8            # eigvals
                   + bsz * (c + k_sv) * 8 * 2  # per-chunk transients
                   + 256)
    if mg is not None and hasattr(mg, "check_state"):
        mg.check_state(state_bytes, name="coclust.state")

    # ============================================
    # Pass 1: col_sum (c,)
    # ============================================
    col_sum = np.zeros(c, dtype=np.float64)
    for b in df._iter_filtered_batches(batch_size=bsz):
        if mg is not None and hasattr(mg, "check_batch"):
            mg.check_batch(b, name="coclust.col_sum", extra_factor=2.0)
        X_b = _batch_to_X(b, X_cols)
        if X_b.shape[0] == 0:
            continue
        # non-negative (sklearn make_nonnegative)
        X_b = np.maximum(X_b, 0.0)
        col_sum += X_b.sum(axis=0)

    with np.errstate(divide="ignore", invalid="ignore"):
        col_diag = 1.0 / np.sqrt(col_sum)
    col_diag = np.where(np.isnan(col_diag), 0.0, col_diag)
    # also handle inf (col_sum=0): 1/sqrt(0) = inf; make_nonnegative gives 0
    col_diag = np.where(np.isinf(col_diag), 0.0, col_diag)

    # ============================================
    # Pass 2: G = A_norm^T A_norm (c, c)
    # (row_diag recompute per chunk — no O(r) state)
    # ============================================
    G = np.zeros((c, c), dtype=np.float64)
    for b in df._iter_filtered_batches(batch_size=bsz):
        if mg is not None and hasattr(mg, "check_batch"):
            mg.check_batch(b, name="coclust.gram", extra_factor=3.0)
        X_b = _batch_to_X(b, X_cols)
        if X_b.shape[0] == 0:
            continue
        X_b = np.maximum(X_b, 0.0)
        rs_b = X_b.sum(axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            rd_b = 1.0 / np.sqrt(rs_b)
        rd_b = np.where(np.isnan(rd_b), 0.0, rd_b)
        rd_b = np.where(np.isinf(rd_b), 0.0, rd_b)
        A_norm_b = X_b * rd_b[:, None] * col_diag[None, :]
        G += A_norm_b.T @ A_norm_b

    # ============================================
    # eigh_topk on G → V, sigma (descending)
    # ============================================
    eigvals, V = eigh_topk(G, k_sv, which="LA", memory_guard=mg)
    eigvals = np.maximum(eigvals, 0.0)
    sigma = np.sqrt(eigvals)

    # n_discard=1: drop first singular vector (sklearn convention)
    V_red = V[:, n_discard:]
    sigma_red = sigma[n_discard:]

    # svd_flip V (sklearn): per-column argmax sign
    V_red = _svd_flip_columns(V_red)

    # ============================================
    # Pass 3: Z_r = row_diag * U (SpillArray, r x k_used)
    # U = A_norm @ V_red / sigma_red
    # ============================================
    sigma_safe = np.maximum(sigma_red, 1e-12)
    zr_sp = SpillArray(
        guard=mg, width=k_used, dtype=np.float64,
        name="coclust.Zr", spill_ratio=0.5)

    for b in df._iter_filtered_batches(batch_size=bsz):
        if mg is not None and hasattr(mg, "check_batch"):
            mg.check_batch(b, name="coclust.U", extra_factor=3.0)
        X_b = _batch_to_X(b, X_cols)
        if X_b.shape[0] == 0:
            continue
        X_b = np.maximum(X_b, 0.0)
        rs_b = X_b.sum(axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            rd_b = 1.0 / np.sqrt(rs_b)
        rd_b = np.where(np.isnan(rd_b), 0.0, rd_b)
        rd_b = np.where(np.isinf(rd_b), 0.0, rd_b)
        A_norm_b = X_b * rd_b[:, None] * col_diag[None, :]
        U_b = (A_norm_b @ V_red) / sigma_safe[None, :]
        # Z_r row: row_diag * U (sklearn formula)
        Z_r_b = rd_b[:, None] * U_b
        zr_sp.write_array(Z_r_b)
    Z_r = zr_sp.finalize()

    # ============================================
    # Z_c = col_diag * V_red (c, k_used) — RAM (c bounded)
    # ============================================
    Z_c = col_diag[:, None] * V_red

    # ============================================
    # Build Z df (r+c, k_used): stream Z_r + one Z_c batch
    # ============================================
    z_schema = pa.schema(
        [pa.field(f"z{j}", pa.float64()) for j in range(k_used)])

    def _iter_z_batches():
        for chunk_arr in Z_r:  # re-iterable AutoArrayResult
            arr = np.asarray(chunk_arr)
            if arr.ndim == 1:
                arr = arr[:, None]
            yield pa.RecordBatch.from_arrays(
                [pa.array(arr[:, j], type=pa.float64())
                 for j in range(k_used)],
                schema=z_schema)
        yield pa.RecordBatch.from_arrays(
            [pa.array(Z_c[:, j], type=pa.float64())
             for j in range(k_used)],
            schema=z_schema)

    z_ds = Dataset.from_batches(
        z_schema, _iter_z_batches(), df._new_dataset_dir())
    z_df = type(df)(z_ds, memory_guard=mg,
                    spill_dir=getattr(df, "_spill_dir", None))

    # ============================================
    # fit_kmeans on Z (verified, OOC in (r+c))
    # ============================================
    from cadw.ml import fit_kmeans
    km = fit_kmeans(
        z_df, [f"z{j}" for j in range(k_used)],
        k=n_clusters, n_init=10, seed=random_state,
        memory_guard=mg, batch_size=bsz)
    assert km.cluster_centers_ is not None
    centers = km.cluster_centers_  # (n_clusters, k_used)


    # ============================================
    # row_labels (r,): chunked sq_dists + argmin → SpillArray int64
    # ============================================
    row_lbl_sp = SpillArray(
        guard=mg, width=1, dtype=np.int64,  # type: ignore[arg-type]
        name="coclust.row_labels", spill_ratio=0.5)
    for chunk_arr in Z_r:  # re-iterable
        arr = np.asarray(chunk_arr)
        if arr.ndim == 1:
            arr = arr[:, None]
        # (chunk, n_clusters) sq distances
        diff = arr[:, None, :] - centers[None, :, :]
        d2 = (diff * diff).sum(axis=2)
        row_lbl_sp.write_array(
            d2.argmin(axis=1).astype(np.int64, copy=False))
    row_labels = row_lbl_sp.finalize()

    # ============================================
    # col_labels (c,): RAM (c bounded by gram_dim)
    # ============================================
    diff = Z_c[:, None, :] - centers[None, :, :]
    d2 = (diff * diff).sum(axis=2)
    col_labels = d2.argmin(axis=1).astype(np.int64, copy=False)

    result = SpectralCoclusteringResult(
        row_labels_=row_labels,
        column_labels_=col_labels,
        col_diag_=col_diag,
        sigma_=sigma_red.astype(np.float64),
        n_clusters=int(n_clusters),
        r=int(r),
        c=int(c),
        k_sv=int(k_sv),
    )

    try:
        log_fit("spectral_coclustering", state_bytes=result.state_nbytes())
    except Exception:
        pass

    return result

class SpectralCoclustering(Model):
    """Spectral co-clustering step (Dhillon 2001; Pattern A — inline).

    - fit(df, target=None) -> self: accumulates normalized bipartite Gram matrix
      `G = A_norm^T A_norm`, extracts singular vectors via `eigh_topk`, fits
      joint row/column spectral K-Means `cluster_centers_`, and stores bounded
      state `(column_labels_, col_diag_, sigma_, row_proj_W_, cluster_centers_)`
      (`O(c * k_used + n_clusters * k_used)` RAM, independent of `r`).
    - predict(df) -> CadwDataFrame: streams batches out-of-core, embeds each row
      onto `row_proj_W_`, and appends co-cluster assignment `{output_col}` (`int64`).
    - to_dict() / from_dict(d) — JSON-compatible state serialization.
    """
    _layer = "intrinsic"
    is_barrier = True
    cadw_function = "fit_spectral_coclustering"

    __slots__ = (
        "_X_cols",
        "_n_clusters",
        "_n_discard",
        "_chunk_size",
        "_random_state",
        "_output_col",
        "_column_labels",
        "_col_diag",
        "_sigma",
        "_row_proj_W",
        "_cluster_centers",
    )

    def __init__(
        self,
        X_cols: Optional[Sequence[str] | str] = None,
        *,
        n_clusters: int = 3,
        n_discard: int = 1,
        chunk_size: Optional[int] = None,
        random_state: int = 0,
        output_col: str = "cocluster",
    ) -> None:
        if int(n_clusters) < 1:
            raise ValueError(
                f"SpectralCoclustering: n_clusters must be >= 1; got {n_clusters}"
            )
        if int(n_discard) < 0:
            raise ValueError(
                f"SpectralCoclustering: n_discard must be >= 0; got {n_discard}"
            )
        if isinstance(X_cols, str):
            self._X_cols: Optional[list[str]] = [X_cols]
        elif X_cols is not None:
            self._X_cols = list(X_cols)
        else:
            self._X_cols = None

        self._n_clusters = int(n_clusters)
        self._n_discard = int(n_discard)
        self._chunk_size = chunk_size
        self._random_state = int(random_state)
        self._output_col = str(output_col)

        self._column_labels: Optional[np.ndarray] = None
        self._col_diag: Optional[np.ndarray] = None
        self._sigma: Optional[np.ndarray] = None
        self._row_proj_W: Optional[np.ndarray] = None
        self._cluster_centers: Optional[np.ndarray] = None

    @property
    def column_labels_(self) -> Optional[np.ndarray]:
        return self._column_labels

    @property
    def col_diag_(self) -> Optional[np.ndarray]:
        return self._col_diag

    @property
    def sigma_(self) -> Optional[np.ndarray]:
        return self._sigma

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
            raise ValueError("SpectralCoclustering: X_cols is empty")
        return cols

    def fit(self, df, target=None, *, memory_guard: Optional[MemoryGuard] = None):
        cols = self._resolve_cols(df, target=target)
        self._X_cols = cols
        mg = memory_guard if memory_guard is not None else getattr(df, "_memory_guard", None)
        if mg is None:
            mg = MemoryGuard(max_memory_mb=64)

        res = fit_spectral_coclustering(
            df,
            cols,
            n_clusters=self._n_clusters,
            n_discard=self._n_discard,
            chunk_size=self._chunk_size,
            memory_guard=mg,
            random_state=self._random_state,
        )
        assert res.column_labels_ is not None and res.col_diag_ is not None and res.sigma_ is not None

        # Recompute bounded Gram right singular vectors V_red (c, k_used) and joint K-Means centers
        c = len(cols)
        k_sv = int(res.k_sv)
        col_diag = np.asarray(res.col_diag_, dtype=np.float64)
        sigma_red = np.asarray(res.sigma_, dtype=np.float64)
        k_used = len(sigma_red)
        bsz = int(self._chunk_size) if self._chunk_size is not None else 1000

        G = np.zeros((c, c), dtype=np.float64)
        for b in df._iter_filtered_batches(batch_size=bsz):
            X_b = np.maximum(_batch_to_X(b, cols), 0.0)
            if len(X_b) == 0:
                continue
            rs_b = X_b.sum(axis=1)
            with np.errstate(divide="ignore", invalid="ignore"):
                rd_b = 1.0 / np.sqrt(rs_b)
            rd_b = np.where(np.isfinite(rd_b), rd_b, 0.0)
            A_norm_b = X_b * rd_b[:, None] * col_diag[None, :]
            G += A_norm_b.T @ A_norm_b

        _, V = eigh_topk(G, k_sv, which="LA", memory_guard=mg)
        V_red = _svd_flip_columns(V[:, self._n_discard :])
        sigma_safe = np.maximum(sigma_red, 1e-12)
        row_proj_W = col_diag[:, None] * V_red / sigma_safe[None, :]
        Z_c = col_diag[:, None] * V_red

        z_schema = pa.schema([pa.field(f"z{j}", pa.float64()) for j in range(k_used)])

        def _iter_z():
            for b in df._iter_filtered_batches(batch_size=bsz):
                X_b = np.maximum(_batch_to_X(b, cols), 0.0)
                if len(X_b) == 0:
                    continue
                rs_b = X_b.sum(axis=1)
                with np.errstate(divide="ignore", invalid="ignore"):
                    rd_b = 1.0 / np.sqrt(rs_b)
                rd_b = np.where(np.isfinite(rd_b), rd_b, 0.0)
                Z_r_b = (rd_b * rd_b)[:, None] * (X_b @ row_proj_W)
                yield pa.RecordBatch.from_arrays(
                    [pa.array(Z_r_b[:, j], type=pa.float64()) for j in range(k_used)],
                    schema=z_schema,
                )
            yield pa.RecordBatch.from_arrays(
                [pa.array(Z_c[:, j], type=pa.float64()) for j in range(k_used)],
                schema=z_schema,
            )

        z_ds = Dataset.from_batches(z_schema, _iter_z(), df._new_dataset_dir())
        z_df = type(df)(z_ds, memory_guard=mg, spill_dir=getattr(df, "_spill_dir", None))
        from cadw.ml import fit_kmeans
        km = fit_kmeans(
            z_df,
            [f"z{j}" for j in range(k_used)],
            k=self._n_clusters,
            n_init=10,
            seed=self._random_state,
            memory_guard=mg,
            batch_size=bsz,
        )
        assert km.cluster_centers_ is not None

        self._column_labels = np.asarray(res.column_labels_, dtype=np.int64).copy()
        self._col_diag = col_diag.copy()
        self._sigma = sigma_red.copy()
        self._row_proj_W = np.asarray(row_proj_W, dtype=np.float64)
        self._cluster_centers = np.asarray(km.cluster_centers_, dtype=np.float64).copy()
        self._fitted_ = True
        return self

    def _embed_rows_np(self, X: np.ndarray) -> np.ndarray:
        assert self._row_proj_W is not None
        X_pos = np.maximum(X, 0.0)
        rs = X_pos.sum(axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            rd = 1.0 / np.sqrt(rs)
        rd = np.where(np.isfinite(rd), rd, 0.0)
        return (rd * rd)[:, None] * (X_pos @ self._row_proj_W)

    def predict_numpy(self, X: np.ndarray) -> np.ndarray:
        self._ensure_ready_for("predict_numpy")
        assert self._cluster_centers is not None
        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        Z_r = self._embed_rows_np(arr)
        dists = sq_dists(Z_r, self._cluster_centers)
        return np.argmin(dists, axis=1).astype(np.int64)

    def predict(self, df):
        self._ensure_ready_for("predict")
        assert (
            self._X_cols is not None
            and self._row_proj_W is not None
            and self._cluster_centers is not None
        )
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
            for b in df._iter_filtered_batches(batch_size=self._chunk_size):
                if mg is not None and hasattr(mg, "check_batch"):
                    mg.check_batch(b, name="coclust.predict", extra_factor=2.0)
                Z_r = self._embed_rows_np(_batch_to_X(b, cols))
                dists = sq_dists(Z_r, centers)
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
                    "fit_spectral_coclustering",
                    dc,
                    d_override=d,
                    k=self._n_clusters,
                )
            )
        except KeyError:
            k_sv = 1 + int(np.ceil(np.log2(max(1, self._n_clusters))))
            return int(d * d * 8 + d * k_sv * 8 + 256)

    def state_bytes(self) -> int:
        if (
            not self._fitted_
            or self._column_labels is None
            or self._col_diag is None
            or self._sigma is None
            or self._row_proj_W is None
            or self._cluster_centers is None
        ):
            return 0
        return int(
            256
            + self._column_labels.nbytes
            + self._col_diag.nbytes
            + self._sigma.nbytes
            + self._row_proj_W.nbytes
            + self._cluster_centers.nbytes
        )

    def to_dict(self) -> dict:
        return {
            "X_cols": self._X_cols,
            "n_clusters": self._n_clusters,
            "n_discard": self._n_discard,
            "chunk_size": self._chunk_size,
            "random_state": self._random_state,
            "output_col": self._output_col,
            "column_labels": (
                self._column_labels.tolist()
                if self._column_labels is not None
                else None
            ),
            "col_diag": (
                self._col_diag.tolist() if self._col_diag is not None else None
            ),
            "sigma": self._sigma.tolist() if self._sigma is not None else None,
            "row_proj_W": (
                self._row_proj_W.tolist() if self._row_proj_W is not None else None
            ),
            "cluster_centers": (
                self._cluster_centers.tolist()
                if self._cluster_centers is not None
                else None
            ),
            "fitted": bool(self._fitted_),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "SpectralCoclustering":
        obj = cls(
            X_cols=d.get("X_cols"),
            n_clusters=d.get("n_clusters", 3),
            n_discard=d.get("n_discard", 1),
            chunk_size=d.get("chunk_size"),
            random_state=d.get("random_state", 0),
            output_col=d.get("output_col", "cocluster"),
        )
        if d.get("fitted") and d.get("cluster_centers") is not None:
            obj._column_labels = np.asarray(d["column_labels"], dtype=np.int64)
            obj._col_diag = np.asarray(d["col_diag"], dtype=np.float64)
            obj._sigma = np.asarray(d["sigma"], dtype=np.float64)
            obj._row_proj_W = np.asarray(d["row_proj_W"], dtype=np.float64)
            obj._cluster_centers = np.asarray(d["cluster_centers"], dtype=np.float64)
            obj._fitted_ = True
        return obj


def _register_spectral_coclustering():
    """Register SpectralCoclustering with Pipeline step registry."""
    try:
        from cadw.pipeline import register_step_type
    except Exception:
        return
    try:
        register_step_type(SpectralCoclustering.__name__, SpectralCoclustering)
    except Exception:
        pass


_register_spectral_coclustering()
