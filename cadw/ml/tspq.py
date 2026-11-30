"""T-squared + Q (Hotelling + Squared Prediction Error) anomaly detection.

Multivariate statistical process control based on PCA:
  - fit PCA on baseline / all samples
  - T^2 = ||proj_retained / sqrt(lambda)||^2  (score-space Hotelling)
  - Q   = ||x - recon_retained||^2           (residual SPE)
  - flag anomaly if T^2 > T2_limit OR Q > Q_limit
  - combined score = max(T^2 / T2_limit, Q / Q_limit)

SKAB (v0.9) leaderboard: T-squared+Q = F1 0.76 (best non-learning CPU-friendly).
When only T^2 is used (no residual), F1 = 0.66 — Q residual is what pushes
it into SOTA range for gradual changepoints.

Reference: SKAB ControlCharts (YKatser/ControlCharts) and PyOD PCA.

Pure numpy — no sklearn/pyod/scipy/torch in cadw/ (AST-guard
test_no_bench_deps_in_core.py).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np
import pyarrow as pa

from cadw.core.memory_guard import MemoryGuard
from cadw.dataset import Dataset
from cadw.ops.batch import batch_to_float64_matrix as _stack_X
from cadw.steps.base import Model
from .sub_pca import _map_max, _map_mean


@dataclass
class T2QResult:
    """Result of fit_t2q.

    Attributes
    ----------
    decision_scores : np.ndarray, shape (n,)
        Combined anomaly score = max(T2 / T2_limit, Q / Q_limit).
        > 1.0 means flagged.
    labels : np.ndarray, shape (n,), int
        0/1 per-timestamp labels (T2 > T2_limit OR Q > Q_limit).
    threshold : float
        Combined threshold = 1.0 (scores normalised by their limits).
    t2_scores : np.ndarray, shape (n,)
        Per-timestamp T^2 (Hotelling) score.
    q_scores : np.ndarray, shape (n,)
        Per-timestamp Q (SPE) score.
    t2_limit : float
        Percentile-based T^2 threshold.
    q_limit : float
        Percentile-based Q threshold.
    n_components : int
        Number of retained PCA components.
    components : np.ndarray, shape (n_components, n_features)
        Retained principal axes (rows).
    eigvals : np.ndarray, shape (n_components,)
        Retained eigenvalues.
    mean : np.ndarray, shape (n_features,)
        Training mean.
    window_size, stride : int
        Windowing parameters.
    contamination : float
    aggregate : str
    n_channels : int
    """
    def state_nbytes(self) -> int:
        """Persistent state (bytes), v0.9.140.

        O(n) output arrays (decision_scores, labels, t2_scores,
        q_scores = 4n*f64) + O(k*d) PCA (components, eigvals, mean)
        + 256 header. bounded_state: false, bounded_by_domain n<=1e6
        (DEC-039 pattern, same as hampel/sub_pca v0.9.116).
        """
        return int(
            self.decision_scores.nbytes + self.labels.nbytes
            + self.t2_scores.nbytes + self.q_scores.nbytes
            + self.components.nbytes + self.eigvals.nbytes
            + self.mean.nbytes + 256)



    decision_scores: np.ndarray
    labels: np.ndarray
    threshold: float
    t2_scores: np.ndarray
    q_scores: np.ndarray
    t2_limit: float
    q_limit: float
    n_components: int
    components: np.ndarray
    eigvals: np.ndarray
    mean: np.ndarray
    window_size: int
    stride: int
    contamination: float
    aggregate: str
    n_channels: int


# v0.9.130 (DEC-054): _probe_memory_limit_mb -> 
# cadw.core.memory_guard.probe_limit_mb (single source of truth).
from cadw.core.memory_guard import probe_limit_mb as _probe_memory_limit_mb


def _make_windows(X: np.ndarray, w: int, stride: int) -> np.ndarray:
    if X.ndim == 1:
        X = X[:, None]
    n, c = X.shape
    if w == 1:
        return X[stride - 1::stride] if stride > 1 else X.copy()
    n_w = (n - w) // stride + 1
    if n_w < 1:
        raise ValueError(
            f"series length {n} < window_size {w}")
    idx = np.arange(n_w)[:, None] * stride + np.arange(w)[None, :]
    return X[idx].reshape(n_w, w * c)


def _resolve_k(n_components, eigvals: np.ndarray) -> int:
    m = len(eigvals)
    if n_components is None:
        # auto: cumulative variance >= 0.9, at least 1, at most m-1
        # (leave at least 1 component in Q residual for meaningful SPE)
        total = float(eigvals.sum())
        if total < 1e-12:
            return 1
        cumsum = np.cumsum(eigvals / total)
        k = int(np.searchsorted(cumsum, 0.9) + 1)
        return max(1, min(k, max(1, m - 1)))
    if isinstance(n_components, float) and 0.0 < n_components < 1.0:
        total = float(eigvals.sum())
        if total < 1e-12:
            return 1
        cumsum = np.cumsum(eigvals / total)
        k = int(np.searchsorted(cumsum, n_components) + 1)
        return max(1, min(k, m))
    k = int(n_components)
    return max(1, min(k, m))


def _fit_pca_eigh(centered: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n_w = len(centered)
    cov = (centered.T @ centered) / max(n_w - 1, 1)
    eigvals, eigvecs = np.linalg.eigh(cov)
    order = np.argsort(eigvals)[::-1]
    return eigvals[order], eigvecs[:, order]


def _fit_pca_eigh_from_cov(cov, n_w):
    """v0.9.91-S6b: same eigendecomp, from pre-computed cov.

    Matches _fit_pca_eigh output exactly (same eigh + descending sort).
    """
    eigvals, eigvecs = np.linalg.eigh(cov)
    order = np.argsort(eigvals)[::-1]
    return eigvals[order], eigvecs[:, order]


def _resolve_chunk_nw_tspq(d: int, guard=None) -> int:
    """Chunk size, 8 MB target (or state_limit//8). Per-window:
    chunk buffer (d*8) + proj (k*8) + recon (d*8) ~ 3*d*8.
    """
    default_target = 8 * 1024 * 1024
    target_bytes = default_target
    if guard is not None:
        sl = getattr(guard, "state_limit_bytes", None)
        if isinstance(sl, (int, float)) and sl > 0:
            target_bytes = min(int(target_bytes), max(1, int(sl) // 8))
    bytes_per_window = 8 * max(int(d), 1) * 3
    n = max(100, target_bytes // bytes_per_window)
    return min(10_000, n)


def _iter_window_chunks_tspq(X, w, stride, chunk_nw):
    """Yield (chunk(nb, d), start). w=1, stride>1 preserved."""
    if X.ndim == 1:
        X = X[:, None]
    n, c = X.shape
    if w == 1:
        if stride == 1:
            for s in range(0, n, chunk_nw):
                e = min(s + chunk_nw, n)
                yield X[s:e], s
        else:
            starts_all = np.arange(stride - 1, n, stride)
            n_s = len(starts_all)
            for s in range(0, n_s, chunk_nw):
                e = min(s + chunk_nw, n_s)
                yield X[starts_all[s:e]], s
        return
    n_s = (n - w) // stride + 1
    if n_s < 1:
        return
    offsets = np.arange(w, dtype=np.int64)
    for start in range(0, n_s, chunk_nw):
        end = min(start + chunk_nw, n_s)
        abs_starts = np.arange(start, end, dtype=np.int64) * stride
        idx = abs_starts[:, None] + offsets[None, :]
        yield X[idx].reshape(end - start, w * c), start


def fit_t2q(
    series: np.ndarray,
    *,
    window_size: int = 1,
    stride: int = 1,
    n_components: int | float | None = None,
    contamination: float = 0.1,
    aggregate: str = "max",
    guard=None,
) -> T2QResult:
    """T^2 + Q (Hotelling + SPE) anomaly detection.

    Parameters
    ----------
    series : np.ndarray, shape (n,) or (n, c)
        Univariate or multivariate time series.
    window_size : int, default=1
        1 = per-sample SPC (SKAB convention for (n,c) multivariate).
        >1 = windowing (needed for univariate (n,) so PCA is meaningful).
    stride : int, default=1
        Step between windows (only used when window_size > 1).
    n_components : int | float | None
        None -> auto (90% cumulative variance, at least 1, at most m-1).
        float in (0,1) -> cumulative variance threshold.
        int -> exact, clipped to [1, m].
    contamination : float, default=0.1
        Expected anomaly fraction (used only for threshold).
    aggregate : str, default="max"
        For window_size > 1: "max" or "mean".
    guard : MemoryGuard | None

    Returns
    -------
    T2QResult
    """
    X = np.asarray(series, dtype=np.float64)
    if X.ndim == 1:
        n = len(X)
        c = 1
    elif X.ndim == 2:
        n, c = X.shape
    else:
        raise ValueError(f"series must be 1D or 2D, got ndim={X.ndim}")

    if window_size == 1 and c == 1:
        # Univariate per-sample is degenerate (T^2 = (x-mu)^2/var, Q=0);
        # force windowing.
        window_size = min(50, max(2, n // 20))
        if window_size < 2:
            raise ValueError(
                f"univariate per-sample T2Q is degenerate; "
                f"need n >= 40 (got n={n})")

    # v0.9.87-fix1b(2/2) (audit HIGH-1): guard check BEFORE
    # _make_windows allocation. Validation order matches original
    # _make_windows semantics: '< window_size' first, then
    # 'too few samples'.
    if n < window_size:
        raise ValueError(
            f"series length {n} < window_size {window_size}")
    n_s_pre = (n - window_size) // stride + 1
    if n_s_pre < 2:
        raise ValueError(
            f"too few samples ({n_s_pre}) for PCA (need >= 2)")
    d_pre = window_size * c

    if guard is not None:
        # v0.9.91-S6b: chunked peak, not full-window.
        #   chunk buf     = chunk * d * 8 (×3 temps)
        #   t2/q output   = 2 * n_s * 8
        #   cov + eigh    = d * d * 8 * 3
        _chunk_pre = _resolve_chunk_nw_tspq(d_pre, guard)
        est_bytes = (_chunk_pre * d_pre * 8 * 3
                     + 2 * n_s_pre * 8
                     + d_pre * d_pre * 8 * 3)
        if hasattr(guard, "check_state") and callable(guard.check_state):
            guard.check_state(est_bytes, name="tspq.chunked")
        else:
            limit_mb = _probe_memory_limit_mb(guard)
            if limit_mb is not None and limit_mb > 0:
                if est_bytes > limit_mb * 1024 * 1024:
                    from cadw.core.memory_guard import MemoryLimitExceeded
                    raise MemoryLimitExceeded(
                        f"T2Q estimated {est_bytes} bytes > "
                        f"guard {limit_mb * 1024 * 1024:.0f} bytes")

    # v0.9.91-S6b: no full (n_s, d) materialize. Pass 1a mean,
    # pass 1b cov (M2), pass 2 scores. Peak = chunk*d*8 +
    # 3*n_s*8 + d*d*8 (was 4*n_s*d*8).
    n_s = n_s_pre
    d = d_pre
    chunk_nw = _resolve_chunk_nw_tspq(d, guard)

    # Pass 1a: mean (chunked)
    mean = np.zeros(d, dtype=np.float64)
    n_count = 0
    for chunk, _ in _iter_window_chunks_tspq(
            X, window_size, stride, chunk_nw):
        mean += chunk.sum(axis=0)
        n_count += chunk.shape[0]
    mean /= max(n_count, 1)

    # Pass 1b: cov via M2 (chunked)
    M2 = np.zeros((d, d), dtype=np.float64)
    for chunk, _ in _iter_window_chunks_tspq(
            X, window_size, stride, chunk_nw):
        centered_b = chunk - mean
        M2 += centered_b.T @ centered_b
    cov = M2 / max(n_count - 1, 1)

    eigvals, eigvecs = _fit_pca_eigh_from_cov(cov, n_count)
    k = _resolve_k(n_components, eigvals)
    components = eigvecs[:, :k].T  # (k, d)
    kept_eigvals = eigvals[:k]

    safe_eig = np.where(kept_eigvals < 1e-12, 1.0, kept_eigvals)
    t2 = np.empty(n_s, dtype=np.float64)
    q = np.empty(n_s, dtype=np.float64)

    # Pass 2: chunked scores
    for chunk, start in _iter_window_chunks_tspq(
            X, window_size, stride, chunk_nw):
        centered_b = chunk - mean
        proj_b = centered_b @ components.T
        recon_b = proj_b @ components
        resid_b = centered_b - recon_b
        nb = chunk.shape[0]
        t2[start:start + nb] = (
            (proj_b ** 2) / safe_eig).sum(axis=1)
        q[start:start + nb] = (resid_b ** 2).sum(axis=1)

    # Percentile-based limits (SKAB convention: separate, OR threshold)
    t2_limit = float(np.percentile(t2, 100.0 * (1.0 - contamination)))
    q_limit = float(np.percentile(q, 100.0 * (1.0 - contamination)))
    if t2_limit <= 0:
        t2_limit = 1e-12
    if q_limit <= 0:
        q_limit = 1e-12

    # Combined per-sample score
    combined = np.maximum(t2 / t2_limit, q / q_limit)

    # v0.9.140 (DEC-039 fix, same as hampel/sub_pca v0.9.116):
    # guard before O(n) aggregation output. est_bytes above only
    # counted 2*n_s*8 (t2/q); post-aggregation t2_ts/q_ts/dec_ts/labels
    # = 4*n*8 unguarded. At n=1e6 budget=5MB this silently OOMed.
    if window_size > 1 and guard is not None and hasattr(guard, "check_state"):
        guard.check_state(int(4 * n * 8), name="tspq.output")

    # Aggregate window scores to timestamps
    if window_size == 1:
        t2_ts = t2
        q_ts = q
        dec_ts = combined
    elif aggregate == "max":
        t2_ts = _map_max(t2, window_size, n, stride=stride)
        q_ts = _map_max(q, window_size, n, stride=stride)
        dec_ts = _map_max(combined, window_size, n, stride=stride)
    elif aggregate == "mean":
        t2_ts = _map_mean(t2, window_size, n, stride=stride)
        q_ts = _map_mean(q, window_size, n, stride=stride)
        dec_ts = _map_mean(combined, window_size, n, stride=stride)
    else:
        raise ValueError(
            f"aggregate must be 'max' or 'mean', got {aggregate!r}")

    labels = (dec_ts > 1.0).astype(int)

    return T2QResult(
        decision_scores=dec_ts,
        labels=labels,
        threshold=1.0,
        t2_scores=t2_ts,
        q_scores=q_ts,
        t2_limit=t2_limit,
        q_limit=q_limit,
        n_components=k,
        components=components,
        eigvals=kept_eigvals,
        mean=mean,
        window_size=window_size,
        stride=stride,
        contamination=contamination,
        aggregate=aggregate,
        n_channels=c,
    )

class TSPQ(Model):
    """T-squared + Q (Hotelling + SPE) PCA anomaly detection step (Pattern A — inline).

    - fit(df, target=None) -> self: fits PCA subspace `(components_, eigvals_, mean_)`
      and percentile limits `(t2_limit_, q_limit_)` (`O(k * d + d)` bounded state).
    - predict(df) -> CadwDataFrame: streams batches out-of-core (with two-sided
      `(window_size - 1)` halo when `window_size > 1`) and appends `{score_col}`,
      `{label_col}`, `{t2_col}`, and `{q_col}`.
    - to_dict() / from_dict(d) — JSON-compatible state serialization.
    """
    _layer = "intrinsic"
    is_barrier = True
    cadw_function = "fit_t2q"

    __slots__ = (
        "_X_cols",
        "_window_size",
        "_stride",
        "_n_components_init",
        "_contamination",
        "_aggregate",
        "_batch_size",
        "_score_col",
        "_label_col",
        "_t2_col",
        "_q_col",
        "_window_size_eff",
        "_n_components",
        "_n_channels",
        "_components",
        "_eigvals",
        "_mean",
        "_t2_limit",
        "_q_limit",
    )

    def __init__(
        self,
        X_cols: Optional[Sequence[str] | str] = None,
        *,
        window_size: int = 1,
        stride: int = 1,
        n_components: int | float | None = None,
        contamination: float = 0.1,
        aggregate: str = "max",
        batch_size: Optional[int] = None,
        score_col: str = "anomaly_score",
        label_col: str = "anomaly_label",
        t2_col: str = "t2_score",
        q_col: str = "q_score",
    ) -> None:
        if int(window_size) < 1:
            raise ValueError(f"TSPQ: window_size must be >= 1, got {window_size}")
        if int(stride) < 1:
            raise ValueError(f"TSPQ: stride must be >= 1, got {stride}")
        if aggregate not in ("max", "mean"):
            raise ValueError(f"TSPQ: aggregate must be 'max' or 'mean', got {aggregate!r}")
        if isinstance(X_cols, str):
            self._X_cols: Optional[list[str]] = [X_cols]
        elif X_cols is not None:
            self._X_cols = list(X_cols)
        else:
            self._X_cols = None

        self._window_size = int(window_size)
        self._stride = int(stride)
        self._n_components_init: int | float | None = n_components
        self._contamination = float(contamination)
        self._aggregate = str(aggregate)
        self._batch_size = batch_size
        self._score_col = str(score_col)
        self._label_col = str(label_col)
        self._t2_col = str(t2_col)
        self._q_col = str(q_col)

        self._window_size_eff: int = int(window_size)
        self._n_components: int = 0
        self._n_channels: int = 0
        self._components: Optional[np.ndarray] = None
        self._eigvals: Optional[np.ndarray] = None
        self._mean: Optional[np.ndarray] = None
        self._t2_limit: float = 1.0
        self._q_limit: float = 1.0

    @property
    def components_(self) -> Optional[np.ndarray]:
        return self._components

    @property
    def eigvals_(self) -> Optional[np.ndarray]:
        return self._eigvals

    @property
    def mean_(self) -> Optional[np.ndarray]:
        return self._mean

    @property
    def t2_limit_(self) -> float:
        return self._t2_limit

    @property
    def q_limit_(self) -> float:
        return self._q_limit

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
            raise ValueError("TSPQ: X_cols is empty")
        return cols

    def fit(self, df, target=None, *, memory_guard: Optional[MemoryGuard] = None):
        cols = self._resolve_cols(df, target=target)
        self._X_cols = cols
        mg = memory_guard if memory_guard is not None else getattr(df, "_memory_guard", None)

        parts: list[np.ndarray] = []
        for b in df._iter_filtered_batches(batch_size=self._batch_size):
            if mg is not None and hasattr(mg, "check_batch"):
                mg.check_batch(b, name="tspq.read", extra_factor=2.0)
            X_b = _stack_X(b, cols)
            if len(X_b) > 0:
                parts.append(X_b)
        if not parts:
            raise ValueError("TSPQ: empty input")
        X = np.vstack(parts) if len(parts) > 1 else parts.pop(0)
        series_in = X.ravel() if len(cols) == 1 else X

        res = fit_t2q(
            series_in,
            window_size=self._window_size,
            stride=self._stride,
            n_components=self._n_components_init,
            contamination=self._contamination,
            aggregate=self._aggregate,
            guard=mg,
        )
        self._window_size_eff = int(res.window_size)
        self._n_components = int(res.n_components)
        self._n_channels = int(res.n_channels)
        self._components = np.asarray(res.components, dtype=np.float64).copy()
        self._eigvals = np.asarray(res.eigvals, dtype=np.float64).copy()
        self._mean = np.asarray(res.mean, dtype=np.float64).copy()
        self._t2_limit = float(res.t2_limit)
        self._q_limit = float(res.q_limit)
        self._fitted_ = True
        return self

    def _score_segment_np(self, seg: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        assert (
            self._components is not None
            and self._eigvals is not None
            and self._mean is not None
        )
        arr = np.asarray(seg, dtype=np.float64)
        n_seg = len(arr)
        w = self._window_size_eff
        stride = self._stride
        if n_seg < w:
            z = np.zeros(n_seg, dtype=np.float64)
            return z, z, z
        n_s = (n_seg - w) // stride + 1
        d = len(self._mean)
        chunk_nw = _resolve_chunk_nw_tspq(d, None)
        safe_eig = np.where(self._eigvals < 1e-12, 1.0, self._eigvals)
        t2 = np.empty(n_s, dtype=np.float64)
        q = np.empty(n_s, dtype=np.float64)

        for chunk, start in _iter_window_chunks_tspq(arr, w, stride, chunk_nw):
            centered_b = chunk - self._mean
            proj_b = centered_b @ self._components.T
            resid_b = centered_b - (proj_b @ self._components)
            nb = len(chunk)
            t2[start : start + nb] = ((proj_b ** 2) / safe_eig).sum(axis=1)
            q[start : start + nb] = (resid_b ** 2).sum(axis=1)

        combined = np.maximum(t2 / self._t2_limit, q / self._q_limit)
        if w == 1 and stride == 1:
            return combined, t2, q
        if self._aggregate == "max":
            return (
                np.asarray(_map_max(combined, w, n_seg, stride=stride), dtype=np.float64),
                np.asarray(_map_max(t2, w, n_seg, stride=stride), dtype=np.float64),
                np.asarray(_map_max(q, w, n_seg, stride=stride), dtype=np.float64),
            )
        return (
            np.asarray(_map_mean(combined, w, n_seg, stride=stride), dtype=np.float64),
            np.asarray(_map_mean(t2, w, n_seg, stride=stride), dtype=np.float64),
            np.asarray(_map_mean(q, w, n_seg, stride=stride), dtype=np.float64),
        )

    def predict_numpy(self, series: np.ndarray) -> np.ndarray:
        self._ensure_ready_for("predict_numpy")
        arr = np.asarray(series, dtype=np.float64)
        dec, _, _ = self._score_segment_np(arr)
        return dec

    def predict(self, df):
        self._ensure_ready_for("predict")
        assert (
            self._X_cols is not None
            and self._components is not None
            and self._eigvals is not None
            and self._mean is not None
        )
        self._ensure_input_columns(self._X_cols, df._columns, operation="predict")

        orig_schema = df._dataset.schema
        assert orig_schema is not None
        out_fields = [orig_schema.field(c) for c in df._columns]
        out_fields.append(pa.field(self._score_col, pa.float64(), nullable=True))
        out_fields.append(pa.field(self._label_col, pa.int64(), nullable=True))
        out_fields.append(pa.field(self._t2_col, pa.float64(), nullable=True))
        out_fields.append(pa.field(self._q_col, pa.float64(), nullable=True))
        out_schema = pa.schema(out_fields)

        cols = self._X_cols
        halo = self._window_size_eff - 1
        mg = getattr(df, "_memory_guard", None)

        def _iter_pred():
            buf_x: Optional[np.ndarray] = None
            pending_batches: list[tuple[pa.RecordBatch, int]] = []
            emitted_prefix = 0

            for b in df._iter_filtered_batches(batch_size=self._batch_size):
                if mg is not None and hasattr(mg, "check_batch"):
                    mg.check_batch(b, name="tspq.predict", extra_factor=2.0)
                block = _stack_X(b, cols)
                nb = len(block)
                if buf_x is None or len(buf_x) == 0:
                    buf_x = block
                else:
                    buf_x = np.concatenate([buf_x, block], axis=0)
                pending_batches.append((b, nb))

                while pending_batches:
                    first_b, first_nb = pending_batches.pop(0)
                    ready_end = emitted_prefix + first_nb
                    if len(buf_x) - ready_end < halo:
                        pending_batches.insert(0, (first_b, first_nb))
                        break
                    dec_all, t2_all, q_all = self._score_segment_np(
                        buf_x[: ready_end + halo]
                    )
                    dec_b = dec_all[emitted_prefix:ready_end]
                    t2_b = t2_all[emitted_prefix:ready_end]
                    q_b = q_all[emitted_prefix:ready_end]
                    lab_b = (dec_b > 1.0).astype(np.int64)
                    arrays = [first_b.column(c) for c in df._columns]
                    arrays.append(pa.array(dec_b, type=pa.float64()))
                    arrays.append(pa.array(lab_b, type=pa.int64()))
                    arrays.append(pa.array(t2_b, type=pa.float64()))
                    arrays.append(pa.array(q_b, type=pa.float64()))
                    yield pa.RecordBatch.from_arrays(arrays, schema=out_schema)
                    trim = max(0, ready_end - halo)
                    if trim > 0:
                        buf_x = buf_x[trim:]
                        emitted_prefix = ready_end - trim
                    else:
                        emitted_prefix = ready_end

            if pending_batches and buf_x is not None:
                dec_all, t2_all, q_all = self._score_segment_np(buf_x)
                cursor = emitted_prefix
                for rem_b, rem_nb in pending_batches:
                    dec_b = dec_all[cursor : cursor + rem_nb]
                    t2_b = t2_all[cursor : cursor + rem_nb]
                    q_b = q_all[cursor : cursor + rem_nb]
                    cursor += rem_nb
                    lab_b = (dec_b > 1.0).astype(np.int64)
                    arrays = [rem_b.column(c) for c in df._columns]
                    arrays.append(pa.array(dec_b, type=pa.float64()))
                    arrays.append(pa.array(lab_b, type=pa.int64()))
                    arrays.append(pa.array(t2_b, type=pa.float64()))
                    arrays.append(pa.array(q_b, type=pa.float64()))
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

        c = len(self._X_cols) if self._X_cols is not None else max(1, len(dc.schema))
        d = self._window_size_eff * c
        k = (
            self._n_components
            if self._n_components > 0
            else (
                int(self._n_components_init)
                if isinstance(self._n_components_init, int)
                else max(1, d // 2)
            )
        )
        for card_name in ("fit_t2q", "fit_tspq"):
            try:
                return int(
                    estimate_card_state_bytes(
                        card_name, dc, d_override=d, k=k, n_components=k
                    )
                )
            except KeyError:
                continue
        return int((k * d + k + d) * 8 + 256)

    def state_bytes(self) -> int:
        if (
            not self._fitted_
            or self._components is None
            or self._eigvals is None
            or self._mean is None
        ):
            return 0
        return int(
            self._components.nbytes
            + self._eigvals.nbytes
            + self._mean.nbytes
            + 256
        )

    def to_dict(self) -> dict:
        return {
            "X_cols": self._X_cols,
            "window_size": self._window_size,
            "stride": self._stride,
            "n_components_init": self._n_components_init,
            "contamination": self._contamination,
            "aggregate": self._aggregate,
            "batch_size": self._batch_size,
            "score_col": self._score_col,
            "label_col": self._label_col,
            "t2_col": self._t2_col,
            "q_col": self._q_col,
            "window_size_eff": self._window_size_eff,
            "n_components": self._n_components,
            "n_channels": self._n_channels,
            "t2_limit": float(self._t2_limit),
            "q_limit": float(self._q_limit),
            "components": (
                self._components.tolist() if self._components is not None else None
            ),
            "eigvals": self._eigvals.tolist() if self._eigvals is not None else None,
            "mean": self._mean.tolist() if self._mean is not None else None,
            "fitted": bool(self._fitted_),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "TSPQ":
        obj = cls(
            X_cols=d.get("X_cols"),
            window_size=d.get("window_size", 1),
            stride=d.get("stride", 1),
            n_components=d.get("n_components_init"),
            contamination=d.get("contamination", 0.1),
            aggregate=d.get("aggregate", "max"),
            batch_size=d.get("batch_size"),
            score_col=d.get("score_col", "anomaly_score"),
            label_col=d.get("label_col", "anomaly_label"),
            t2_col=d.get("t2_col", "t2_score"),
            q_col=d.get("q_col", "q_score"),
        )
        if (
            d.get("fitted")
            and d.get("components") is not None
            and d.get("eigvals") is not None
            and d.get("mean") is not None
        ):
            obj._window_size_eff = int(d.get("window_size_eff", obj._window_size))
            obj._n_components = int(d.get("n_components", 0))
            obj._n_channels = int(d.get("n_channels", 0))
            obj._t2_limit = float(d.get("t2_limit", 1.0))
            obj._q_limit = float(d.get("q_limit", 1.0))
            obj._components = np.asarray(d["components"], dtype=np.float64)
            obj._eigvals = np.asarray(d["eigvals"], dtype=np.float64)
            obj._mean = np.asarray(d["mean"], dtype=np.float64)
            obj._fitted_ = True
        return obj


def _register_tspq():
    """Register TSPQ with Pipeline step registry."""
    try:
        from cadw.pipeline import register_step_type
    except Exception:
        return
    try:
        register_step_type(TSPQ.__name__, TSPQ)
    except Exception:
        pass


_register_tspq()


