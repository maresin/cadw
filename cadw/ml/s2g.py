"""S2G (Series2Graph): graph-based subsequence anomaly detection.

Boniol & Palpanas (2020), PVLDB 13(11). "Series2Graph: Graph-based
Subsequence Anomaly Detection in Time Series."

Algorithm (paper, with one documented deviation):
  1. Local convolution (Section 4.1): for each subsequence S of length
     ℓ, compute z = mean of λ = ℓ/3 consecutive points. Result is a
     vector of length ℓ−λ+1 — a shape-invariant representation without
     explicit shift alignment (no SBD in original S2G).
  2. PCA to 3 components, then rotate space so the (max − min) direction
     becomes the mean axis. Keep components 2 and 3 (shape axes) →
     2D point per subsequence. Angle = atan2(comp3, comp2).
  3. Nodes: quantize angles on [−π, π] into r bins, one node per bin.
     Original paper uses KDE-density peaks along r rays; documented
     deviation — uniform bins give a deterministic node count and are
     comparable on synthetic benchmarks. For n >> r the bins correspond
     closely to KDE peaks.
  4. Edge construction: directed edge (N_i, N_j) with i ≠ j counted as
     w(e) = # occurrences of consecutive node pair in the trajectory.
  5. Degrees: deg(N) = number of distinct incident edges (in + out,
     self-loops excluded from W).
  6. Edge normalcy (Def. 3): Norm(e) = w(e) · (deg(src(e)) − 1), only
     for src ≠ dst.
  7. Query scoring (Section 4.4): query length ℓ_q ≥ ℓ. Slide pattern
     window of length ℓ across the query → path of nodes of length
     ℓ_q − ℓ + 1. Path normalcy = mean normalcy over non-self edges in
     the path. Query anomaly score = −Path normalcy (higher = more
     anomalous).
  8. Timestamp score = max over covering queries (worst-case).
  9. Threshold θ = percentile(1 − contamination) on timestamp scores.

Reference: TimeEval/TimeEval-algorithms/series2graph; s2gpp (Rust).

Pure numpy — no sklearn/scipy/torch/aeon in cadw/ (AST-guard
test_no_bench_deps_in_core.py).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pyarrow as pa

from cadw.core.memory_guard import MemoryGuard
from cadw.dataset import Dataset
from cadw.steps.base import Model


@dataclass
class S2GResult:
    decision_scores: np.ndarray
    labels: np.ndarray
    threshold: float
    node_ids: np.ndarray
    transition_matrix: np.ndarray
    degrees: np.ndarray
    embedding: np.ndarray
    window_size: int
    query_window_size: int
    convolution_size: int
    n_nodes: int
    contamination: float

    def state_nbytes(self) -> int:
        """Persistent state: decision_scores(n f64) + labels(n i64)
        + node_ids(n_w i64) + transition_matrix(n_nodes² f64)
        + degrees(n_nodes f64) + embedding(n_w,2 f64) + header.

        v0.9.115: honest O(n) (CoxPH-precedent). Formula:
        40*n*f64 + n_nodes*n_nodes*f64 + n_nodes*f64 + 264.
        bounded_by_domain n<=1e6 accepts this (~40 MB at n=1e6).
        """
        return int(
            self.decision_scores.nbytes
            + self.labels.nbytes
            + self.node_ids.nbytes
            + self.transition_matrix.nbytes
            + self.degrees.nbytes
            + self.embedding.nbytes
            + 8    # threshold
            + 256  # dataclass header
        )


# v0.9.130 (DEC-054): _probe_memory_limit_mb -> 
# cadw.core.memory_guard.probe_limit_mb (single source of truth).
from cadw.core.memory_guard import probe_limit_mb as _probe_memory_limit_mb


# ── Local convolution (Section 4.1, step 1) ───────────────────────

def _local_convolution(windows: np.ndarray, lam: int) -> np.ndarray:
    """Sliding-mean (uniform convolution) of length lam inside each window.

    windows: (n_w, l). Returns (n_w, l - lam + 1) — shape-invariant
    subsequence representation (no shift alignment needed).
    """
    n_w, w = windows.shape
    if lam < 1 or lam > w:
        raise ValueError(
            f"convolution_size must be in [1, window_size={w}], got {lam}")
    out_len = w - lam + 1
    if out_len < 1:
        raise ValueError(
            f"convolution_size={lam} leaves no output (window_size={w})")
    cumsum = np.cumsum(windows, axis=1)
    cs_padded = np.concatenate(
        [np.zeros((n_w, 1), dtype=windows.dtype), cumsum], axis=1)
    return (cs_padded[:, lam:] - cs_padded[:, :-lam]) / float(lam)


# v0.9.87-P4c (audit HIGH-1 full fix): streaming s2g pipeline.
# Peak RAM O(chunk_nw * (w + 3*d_z)) regardless of n. Output
# pattern_nodes(n_w,) + points_2d(n_w,2) kept (public S2GResult
# fields). See METHODOLOGY §5 (windowed state_type).


def _resolve_chunk_nw_s2g(w: int, d_z: int, guard=None) -> int:
    """Chunk size so per-chunk peak RAM stays within budget."""
    default_target = 8 * 1024 * 1024
    target_bytes = default_target
    if guard is not None:
        state_limit = getattr(guard, "state_limit_bytes", None)
        if (isinstance(state_limit, (int, float))
                and state_limit > 0):
            target_bytes = min(int(target_bytes),
                               max(1, int(state_limit) // 8))
    bytes_per_window = (w + 3 * d_z + 6) * 8
    n = max(100, target_bytes // bytes_per_window)
    return min(10_000, n)


def _iter_x_window_chunks(x: np.ndarray, window_size: int,
                          chunk_nw: int):
    """Yield (chunk(nb, w), start) chunks from 1D x.

    Strided read + bounded materialization: only chunk_nw windows
    resident at a time.
    """
    n = len(x)
    n_w = n - window_size + 1
    if n_w < 1:
        return
    offsets = np.arange(window_size, dtype=np.int64)
    for start in range(0, n_w, chunk_nw):
        end = min(start + chunk_nw, n_w)
        abs_starts = np.arange(start, end, dtype=np.int64)
        idx = abs_starts[:, None] + offsets[None, :]
        yield x[idx], start


def _basis_from_v1(v1: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Orthonormal (e1, e2, e3) with e1 = v1 (unit)."""
    v2_seed = np.array([0.0, 1.0, 0.0])
    if abs(float(np.dot(v1, v2_seed))) > 0.9:
        v2_seed = np.array([1.0, 0.0, 0.0])
    e1 = v1
    e2 = v2_seed - np.dot(v2_seed, e1) * e1
    n2 = float(np.linalg.norm(e2))
    if n2 < 1e-12:
        e2 = np.array([0.0, 0.0, 1.0])
        e2 = e2 - np.dot(e2, e1) * e1
        n2 = float(np.linalg.norm(e2))
    e2 = e2 / max(n2, 1e-12)
    e3 = np.cross(e1, e2)
    return e1, e2, e3


def _stream_embed_to_nodes(x: np.ndarray, window_size: int,
                           convolution_size: int, n_nodes: int,
                           chunk_nw: int):
    """Streaming (n,) -> (pattern_nodes(n_w,), points_2d(n_w,2)).

    4 passes:
      1. mean_z = sum(z)/n_w
      2. cov_z = sum((z-mean)^T (z-mean)) / (n_w-1)
      3. proj3 min/max for v1 rotation axis
      4. final: proj3 -> rotate -> points_2d -> angles -> nodes
    Peak O(chunk_nw * (w + 3*d_z) + d_z^2).
    """
    n = len(x)
    n_w = n - window_size + 1
    if n_w < 2:
        raise ValueError(f"too few windows: n_w={n_w} < 2")
    d_z = window_size - convolution_size + 1

    # Pass 1: mean_z
    total = np.zeros(d_z, dtype=np.float64)
    for cw, _ in _iter_x_window_chunks(x, window_size, chunk_nw):
        z = _local_convolution(cw, convolution_size)
        total += z.sum(axis=0)
    mean_z = total / n_w

    # Pass 2: cov_z
    M2 = np.zeros((d_z, d_z), dtype=np.float64)
    for cw, _ in _iter_x_window_chunks(x, window_size, chunk_nw):
        z = _local_convolution(cw, convolution_size)
        centered = z - mean_z
        M2 += centered.T @ centered
    cov_z = M2 / max(n_w - 1, 1)

    # Eigh -> top-3 components (deterministic order)
    eigvals, eigvecs = np.linalg.eigh(cov_z)
    order = np.argsort(eigvals)[::-1][:3]
    components = eigvecs[:, order]  # (d_z, 3)

    # Pass 3: proj3 min/max (for v1 axis)
    proj_min = np.full(3, np.inf, dtype=np.float64)
    proj_max = np.full(3, -np.inf, dtype=np.float64)
    for cw, _ in _iter_x_window_chunks(x, window_size, chunk_nw):
        z = _local_convolution(cw, convolution_size)
        centered = z - mean_z
        proj3 = centered @ components
        proj_min = np.minimum(proj_min, proj3.min(axis=0))
        proj_max = np.maximum(proj_max, proj3.max(axis=0))

    v1 = proj_max - proj_min
    norm1 = float(np.linalg.norm(v1))
    if norm1 < 1e-12:
        v1 = np.array([1.0, 0.0, 0.0])
    else:
        v1 = v1 / norm1
    e1, e2, e3 = _basis_from_v1(v1)
    R = np.stack([e1, e2, e3], axis=0)

    # Pass 4: final embed + quantize
    edges = np.linspace(-np.pi, np.pi, n_nodes + 1)
    points_chunks = []
    nodes_chunks = []
    for cw, _ in _iter_x_window_chunks(x, window_size, chunk_nw):
        z = _local_convolution(cw, convolution_size)
        centered = z - mean_z
        proj3 = centered @ components
        proj_rot = proj3 @ R.T
        p2 = proj_rot[:, 1:3]
        angles = np.arctan2(p2[:, 1], p2[:, 0])
        ids = np.digitize(angles, edges) - 1
        nodes = np.clip(ids, 0, n_nodes - 1)
        points_chunks.append(p2)
        nodes_chunks.append(nodes)

    return (np.concatenate(nodes_chunks),
            np.concatenate(points_chunks))


# ── 3D PCA + rotation (Section 4.1, steps 2–3) ────────────────────

def _embed_shape(z_matrix: np.ndarray
                 ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """PCA on z_matrix, keep top-3 components, rotate so (max−min) direction
    becomes the mean axis. Keep shape components 2 & 3 → 2D points.

    Returns (points_2d (n, 2), components (d, 3), mean (d,)).
    """
    n, d = z_matrix.shape
    if n < 2:
        raise ValueError(f"need >= 2 rows for PCA, got {n}")
    mean = z_matrix.mean(axis=0)
    centered = z_matrix - mean
    cov = (centered.T @ centered) / max(n - 1, 1)
    eigvals, eigvecs = np.linalg.eigh(cov)
    order = np.argsort(eigvals)[::-1][:3]
    components = eigvecs[:, order]  # (d, 3)
    proj3 = centered @ components    # (n, 3)

    # v1 = direction from min to max in 3D projection space
    v1 = proj3.max(axis=0) - proj3.min(axis=0)
    norm1 = float(np.linalg.norm(v1))
    if norm1 < 1e-12:
        v1 = np.array([1.0, 0.0, 0.0])
    else:
        v1 = v1 / norm1
    e1, e2, e3 = _basis_from_v1(v1)

    # Rotate projections so v1 → x-axis
    R = np.stack([e1, e2, e3], axis=0)  # (3, 3)
    proj_rot = proj3 @ R.T              # (n, 3)
    points_2d = proj_rot[:, 1:3]        # shape components (axes 2, 3)
    return points_2d, components, mean


# ── Node quantization (paper uses KDE peaks; uniform bins here) ──

def _angles_from_points(points_2d: np.ndarray) -> np.ndarray:
    return np.arctan2(points_2d[:, 1], points_2d[:, 0])


def _quantize_to_nodes(angles: np.ndarray, n_nodes: int) -> np.ndarray:
    """Uniform bin on [−π, π] into n_nodes bins → node id per angle."""
    edges = np.linspace(-np.pi, np.pi, n_nodes + 1)
    ids = np.digitize(angles, edges) - 1
    return np.clip(ids, 0, n_nodes - 1)


# ── Graph construction (Section 4.2) ──────────────────────────────

def _build_graph(node_ids: np.ndarray, n_nodes: int) -> np.ndarray:
    """W[src, dst] = # transitions (src ≠ dst) between consecutive nodes."""
    W = np.zeros((n_nodes, n_nodes), dtype=np.float64)
    for t in range(1, len(node_ids)):
        a, b = int(node_ids[t - 1]), int(node_ids[t])
        if a != b:
            W[a, b] += 1.0
    return W


def _compute_degrees(W: np.ndarray) -> np.ndarray:
    """deg(N) = # distinct incident edges (in + out, self-loops excluded)."""
    in_deg = (W > 0).sum(axis=0).astype(np.float64)
    out_deg = (W > 0).sum(axis=1).astype(np.float64)
    return in_deg + out_deg


# ── Path normalcy (Definition 3 + Section 4.4) ────────────────────

def _path_normalcy(path_nodes: np.ndarray, W: np.ndarray,
                   deg: np.ndarray) -> float:
    """Mean edge normalcy over non-self transitions in path.

    Norm(e) = w(e) · (deg(src(e)) − 1) for src ≠ dst.
    Path with no non-self edges → 0.0 (conservative: no evidence of
    normality).
    """
    if len(path_nodes) < 2:
        return 0.0
    total = 0.0
    count = 0
    for k in range(len(path_nodes) - 1):
        a, b = int(path_nodes[k]), int(path_nodes[k + 1])
        if a == b:
            continue
        w_ab = float(W[a, b])
        d = float(deg[a])
        # (d - 1) can be 0 if the node has exactly 1 out-edge and 0 in-edges.
        # That edge alone is "non-normal" by Definition 3 — include it as
        # zero contribution (worst case for anomaly).
        normalcy = w_ab * max(d - 1.0, 0.0)
        total += normalcy
        count += 1
    if count == 0:
        return 0.0
    return total / count


# ── Query scoring (Section 4.4) ───────────────────────────────────

def _score_queries(pattern_nodes: np.ndarray, n: int, *,
                   window_size: int, query_window_size: int,
                   W: np.ndarray, deg: np.ndarray
                   ) -> tuple[np.ndarray, np.ndarray]:
    """Return (query_scores, query_starts).

    v0.9.87-P4c: accepts pre-computed pattern_nodes (was: recomputed
    windows from x internally — duplicate work + second G3 violation).
    Caller (fit_s2g) passes pattern_nodes from _stream_embed_to_nodes.

    pattern_nodes: (n_patterns,) int64 pattern trajectory.
    n: original series length (needed for n_q = n - query_window + 1).
    """
    n_patterns = len(pattern_nodes)
    if n_patterns < 1:
        raise ValueError(
            f"series length {n} < window_size {window_size}")
    n_q = n - query_window_size + 1
    if n_q < 1:
        n_q = 1
    query_starts = np.arange(n_q)
    path_len = query_window_size - window_size + 1
    if path_len < 1:
        raise ValueError(
            f"query_window_size ({query_window_size}) < window_size "
            f"({window_size})")
    scores = np.empty(n_q, dtype=np.float64)
    for i, start in enumerate(query_starts):
        path = pattern_nodes[start:start + path_len]
        normalcy = _path_normalcy(path, W, deg)
        scores[i] = -normalcy
    return scores, query_starts


# ── Aggregation: max over covering queries ────────────────────────

def _aggregate_to_timestamps(query_scores: np.ndarray,
                             query_starts: np.ndarray,
                             query_window_size: int,
                             n: int) -> np.ndarray:
    """Per-timestamp score = max over queries that cover the timestamp."""
    ts_scores = np.full(n, -np.inf, dtype=np.float64)
    for score, start in zip(query_scores, query_starts):
        end = min(start + query_window_size, n)
        np.maximum(ts_scores[start:end], score, out=ts_scores[start:end])
    ts_scores[~np.isfinite(ts_scores)] = 0.0
    return ts_scores


# ── Public API ────────────────────────────────────────────────────

def fit_s2g(
    df_or_series, value_col=None, *,
    window_size: int = 50, query_window_size: int = 75,
    n_nodes: int = 50, contamination: float = 0.1,
    guard=None, output: str = "memory", io_batch_size: "int | None" = None,
) -> S2GResult:
    """S2G anomaly detection (v0.9.115 dual dispatch).

    df path: fit_s2g(df, value_col, io_batch_size=None)
    (io_batch_size controls df-iterator batch size).

    output="memory"|"auto" -> in-memory; "disk" -> NotImplementedError
    (SpillArray v0.9.116+, DEC-013).
    """
    if output not in ("memory", "auto"):
        raise NotImplementedError(
            f"fit_s2g: output={output!r} not supported "
            f"(decision_scores is O(n) ndarray; SpillArray v0.9.116+, DEC-013)")
    is_df = (hasattr(df_or_series, "_iter_filtered_batches")
             and hasattr(df_or_series, "_columns"))
    if is_df:
        if value_col is None:
            raise ValueError("fit_s2g: value_col required when df is passed")
        if value_col not in df_or_series._columns:
            raise KeyError(
                f"fit_s2g: column {value_col!r} not in {df_or_series._columns}")
        return _fit_s2g_df(
            df_or_series, value_col,
            window_size=window_size, query_window_size=query_window_size,
            n_nodes=n_nodes, contamination=contamination,
            guard=guard, io_batch_size=io_batch_size)
    if value_col is not None:
        raise ValueError("fit_s2g: value_col only used with df input")
    return _fit_s2g_series(
        df_or_series,
        window_size=window_size, query_window_size=query_window_size,
        n_nodes=n_nodes, contamination=contamination, guard=guard)


def _fit_s2g_series(series, *, window_size, query_window_size, n_nodes,
                     contamination, guard):
    return _fit_s2g_series_impl(
        series,
        window_size=window_size, query_window_size=query_window_size,
        n_nodes=n_nodes, contamination=contamination, guard=guard)


def _fit_s2g_df(df, value_col, *, window_size, query_window_size, n_nodes,
                 contamination, guard, io_batch_size=None):
    mg = guard if guard is not None else getattr(df, "_memory_guard", None)
    parts = []
    for b in df._iter_filtered_batches(batch_size=io_batch_size):
        if mg is not None and hasattr(mg, "check_batch"):
            mg.check_batch(b, name="s2g.batch", extra_factor=2.0)
        x_b = b.column(value_col).cast(
            pa.float64(), safe=False).to_numpy(zero_copy_only=False)
        if x_b.size > 0:
            parts.append(x_b)
    if not parts:
        raise ValueError(f"fit_s2g: column {value_col!r} is empty")
    series = np.concatenate(parts) if len(parts) > 1 else parts[0]
    return _fit_s2g_series(
        series,
        window_size=window_size, query_window_size=query_window_size,
        n_nodes=n_nodes, contamination=contamination, guard=mg)


def _fit_s2g_series_impl(
    series: np.ndarray,
    *,
    window_size: int = 50,
    query_window_size: int = 75,
    n_nodes: int = 50,
    contamination: float = 0.1,
    guard=None,
) -> S2GResult:
    """S2G anomaly detection.

    Parameters
    ----------
    series : np.ndarray, shape (n,)
    window_size : int, default=50
        Pattern length ℓ (TimeEval default).
    query_window_size : int, default=75
        Query length ℓ_q ≥ ℓ (TimeEval default).
    n_nodes : int, default=50
        Number of angle bins (paper uses r=50 rays by default).
    contamination : float, default=0.1
        Expected anomaly fraction (threshold = percentile(1-contamination)).
    guard : MemoryGuard | None

    Returns
    -------
    S2GResult
    """
    x = np.asarray(series, dtype=np.float64).ravel()
    n = len(x)
    if n < window_size:
        raise ValueError(
            f"series length {n} < window_size {window_size}")
    if query_window_size < window_size:
        raise ValueError(
            f"query_window_size ({query_window_size}) must be >= "
            f"window_size ({window_size})")
    if n_nodes < 2:
        raise ValueError(f"n_nodes must be >= 2, got {n_nodes}")

    lam = max(1, window_size // 3)  # TimeEval: convolution_size = ℓ/3

    # v0.9.87-P4c (audit HIGH-1 full fix): streaming embed + nodes;
    # dedupe _score_queries (was: recomputed pattern_nodes from x).
    # Peak RAM = O(chunk_nw*(w+3*d_z)) + output pattern_nodes(n_w,)
    # + points_2d(n_w,2) + W(n_nodes^2) — none of which is O(n*w).
    _n_w = n - window_size + 1
    _d_z = window_size - lam + 1
    _chunk_nw = _resolve_chunk_nw_s2g(window_size, _d_z, guard)

    if guard is not None:
        # input x (n*8) + per-chunk buffers + output (nodes 8*n_w +
        # points 16*n_w) + W/deg (n_nodes^2*8)
        per_chunk = _chunk_nw * (window_size + 3 * _d_z + 6) * 8
        output = _n_w * 24
        W_bounded = n_nodes * n_nodes * 8
        est_bytes = int(n * 8 + per_chunk + output + W_bounded)
        if hasattr(guard, "check_state") and callable(guard.check_state):
            guard.check_state(est_bytes, name="s2g.state")
        else:
            limit_mb = _probe_memory_limit_mb(guard)
            if limit_mb is not None and limit_mb > 0:
                if est_bytes > limit_mb * 1024 * 1024:
                    from cadw.core.memory_guard import MemoryLimitExceeded
                    raise MemoryLimitExceeded(
                        f"S2G estimated {est_bytes} bytes > "
                        f"guard {limit_mb * 1024 * 1024:.0f} bytes")

    # Streaming embed: (n,) -> pattern_nodes(n_w,), points_2d(n_w,2)
    pattern_nodes, points_2d = _stream_embed_to_nodes(
        x, window_size, lam, n_nodes, _chunk_nw)

    # Graph (bounded by n_nodes^2)
    W = _build_graph(pattern_nodes, n_nodes)
    deg = _compute_degrees(W)

    # Query scoring (uses pre-computed pattern_nodes — no recompute)
    query_scores, query_starts = _score_queries(
        pattern_nodes, n,
        window_size=window_size, query_window_size=query_window_size,
        W=W, deg=deg)

    # Aggregate to timestamps
    ts_scores = _aggregate_to_timestamps(
        query_scores, query_starts, query_window_size, n)

    threshold = float(np.percentile(
        ts_scores, 100.0 * (1.0 - contamination)))
    labels = (ts_scores > threshold).astype(int)

    return S2GResult(
        decision_scores=ts_scores,
        labels=labels,
        threshold=threshold,
        node_ids=pattern_nodes,
        transition_matrix=W,
        degrees=deg,
        embedding=points_2d,
        window_size=window_size,
        query_window_size=query_window_size,
        convolution_size=lam,
        n_nodes=n_nodes,
        contamination=contamination,
    )

class S2G(Model):
    """Series2Graph subsequence anomaly detection step (Boniol & Palpanas, PVLDB 2020; Pattern A — inline).

    - fit(df, target=None) -> self: streams sliding local convolutions, fits 3D PCA
      shape projection `(mean_z_, components_, rotation_)`, transition graph
      `(transition_matrix_, degrees_)`, and anomaly quantile `threshold_`
      (`O(n_nodes^2 + d_z^2)` bounded model state).
    - predict(df) -> CadwDataFrame: streams batches out-of-core with two-sided
      `(query_window_size - 1)` halo overlap and appends `{score_col}` (`float64`)
      and `{label_col}` (`int64`).
    - to_dict() / from_dict(d) — JSON-compatible state serialization.
    """
    _layer = "intrinsic"
    is_barrier = True
    cadw_function = "fit_s2g"

    __slots__ = (
        "_value_col",
        "_window_size",
        "_query_window_size",
        "_n_nodes",
        "_contamination",
        "_io_batch_size",
        "_score_col",
        "_label_col",
        "_mean_z",
        "_components",
        "_rotation",
        "_transition_matrix",
        "_degrees",
        "_threshold",
    )

    def __init__(
        self,
        value_col: Optional[str] = None,
        *,
        window_size: int = 50,
        query_window_size: int = 75,
        n_nodes: int = 50,
        contamination: float = 0.1,
        io_batch_size: Optional[int] = None,
        score_col: str = "anomaly_score",
        label_col: str = "anomaly_label",
    ) -> None:
        if int(window_size) < 3:
            raise ValueError(f"S2G: window_size must be >= 3, got {window_size}")
        if int(query_window_size) < int(window_size):
            raise ValueError(
                f"S2G: query_window_size ({query_window_size}) must be >= "
                f"window_size ({window_size})"
            )
        if int(n_nodes) < 2:
            raise ValueError(f"S2G: n_nodes must be >= 2, got {n_nodes}")

        self._value_col: Optional[str] = str(value_col) if value_col is not None else None
        self._window_size = int(window_size)
        self._query_window_size = int(query_window_size)
        self._n_nodes = int(n_nodes)
        self._contamination = float(contamination)
        self._io_batch_size = io_batch_size
        self._score_col = str(score_col)
        self._label_col = str(label_col)

        self._mean_z: Optional[np.ndarray] = None
        self._components: Optional[np.ndarray] = None
        self._rotation: Optional[np.ndarray] = None
        self._transition_matrix: Optional[np.ndarray] = None
        self._degrees: Optional[np.ndarray] = None
        self._threshold: float = 0.0

    @property
    def transition_matrix_(self) -> Optional[np.ndarray]:
        return self._transition_matrix

    @property
    def degrees_(self) -> Optional[np.ndarray]:
        return self._degrees

    @property
    def threshold_(self) -> float:
        return self._threshold

    def _resolve_col(self, df, target=None) -> str:
        col = self._value_col if self._value_col is not None else target
        if col is None:
            raise ValueError("S2G: value_col (or target) is required")
        if col not in df._columns:
            raise KeyError(f"S2G: column {col!r} not in {df._columns}")
        return str(col)

    def fit(self, df, target=None, *, memory_guard: Optional[MemoryGuard] = None):
        col = self._resolve_col(df, target=target)
        self._value_col = col
        mg = memory_guard if memory_guard is not None else getattr(df, "_memory_guard", None)

        res = _fit_s2g_df(
            df,
            col,
            window_size=self._window_size,
            query_window_size=self._query_window_size,
            n_nodes=self._n_nodes,
            contamination=self._contamination,
            guard=mg,
            io_batch_size=self._io_batch_size,
        )

        # Compute deterministic 3D PCA + rotation parameters for inductive scoring
        parts: list[np.ndarray] = []
        for b in df._iter_filtered_batches(batch_size=self._io_batch_size):
            x_b = (
                b.column(col)
                .cast(pa.float64(), safe=False)
                .to_numpy(zero_copy_only=False)
            )
            if x_b.size > 0:
                parts.append(x_b)
        x_full = np.concatenate(parts) if len(parts) > 1 else parts.pop(0)

        w = self._window_size
        lam = max(1, w // 3)
        d_z = w - lam + 1
        chunk_nw = _resolve_chunk_nw_s2g(w, d_z, mg)
        n_w = len(x_full) - w + 1

        total = np.zeros(d_z, dtype=np.float64)
        for cw, _ in _iter_x_window_chunks(x_full, w, chunk_nw):
            total += _local_convolution(cw, lam).sum(axis=0)
        mean_z = total / n_w

        M2 = np.zeros((d_z, d_z), dtype=np.float64)
        for cw, _ in _iter_x_window_chunks(x_full, w, chunk_nw):
            centered = _local_convolution(cw, lam) - mean_z
            M2 += centered.T @ centered
        cov_z = M2 / max(n_w - 1, 1)
        eigvals, eigvecs = np.linalg.eigh(cov_z)
        order = np.argsort(eigvals)[::-1][:3]
        components = eigvecs[:, order]

        proj_min = np.full(3, np.inf, dtype=np.float64)
        proj_max = np.full(3, -np.inf, dtype=np.float64)
        for cw, _ in _iter_x_window_chunks(x_full, w, chunk_nw):
            proj3 = (_local_convolution(cw, lam) - mean_z) @ components
            proj_min = np.minimum(proj_min, proj3.min(axis=0))
            proj_max = np.maximum(proj_max, proj3.max(axis=0))
        v1 = proj_max - proj_min
        norm1 = float(np.linalg.norm(v1))
        v1 = v1 / norm1 if norm1 >= 1e-12 else np.array([1.0, 0.0, 0.0])
        e1, e2, e3 = _basis_from_v1(v1)
        R = np.stack([e1, e2, e3], axis=0)

        self._mean_z = np.asarray(mean_z, dtype=np.float64)
        self._components = np.asarray(components, dtype=np.float64)
        self._rotation = np.asarray(R, dtype=np.float64)
        self._transition_matrix = np.asarray(res.transition_matrix, dtype=np.float64).copy()
        self._degrees = np.asarray(res.degrees, dtype=np.float64).copy()
        self._threshold = float(res.threshold)
        self._fitted_ = True
        return self

    def _score_segment_np(self, seg: np.ndarray) -> np.ndarray:
        assert (
            self._mean_z is not None
            and self._components is not None
            and self._rotation is not None
            and self._transition_matrix is not None
            and self._degrees is not None
        )
        n_seg = len(seg)
        w = self._window_size
        qw = self._query_window_size
        if n_seg < w:
            return np.zeros(n_seg, dtype=np.float64)
        lam = max(1, w // 3)
        d_z = w - lam + 1
        chunk_nw = _resolve_chunk_nw_s2g(w, d_z, None)
        edges = np.linspace(-np.pi, np.pi, self._n_nodes + 1)
        nodes_chunks: list[np.ndarray] = []
        for cw, _ in _iter_x_window_chunks(seg, w, chunk_nw):
            z = _local_convolution(cw, lam)
            proj3 = (z - self._mean_z) @ self._components
            proj_rot = proj3 @ self._rotation.T
            p2 = proj_rot[:, 1:3]
            angles = np.arctan2(p2[:, 1], p2[:, 0])
            ids = np.digitize(angles, edges) - 1
            nodes_chunks.append(np.clip(ids, 0, self._n_nodes - 1))
        pattern_nodes = np.concatenate(nodes_chunks)
        q_scores, q_starts = _score_queries(
            pattern_nodes,
            n_seg,
            window_size=w,
            query_window_size=qw,
            W=self._transition_matrix,
            deg=self._degrees,
        )
        return np.asarray(
            _aggregate_to_timestamps(q_scores, q_starts, qw, n_seg),
            dtype=np.float64,
        )

    def predict_numpy(self, series: np.ndarray) -> np.ndarray:
        self._ensure_ready_for("predict_numpy")
        arr = np.asarray(series, dtype=np.float64).ravel()
        return self._score_segment_np(arr)

    def predict(self, df):
        self._ensure_ready_for("predict")
        assert (
            self._value_col is not None
            and self._transition_matrix is not None
            and self._degrees is not None
        )
        self._ensure_input_columns([self._value_col], df._columns, operation="predict")

        orig_schema = df._dataset.schema
        assert orig_schema is not None
        out_fields = [orig_schema.field(c) for c in df._columns]
        out_fields.append(pa.field(self._score_col, pa.float64(), nullable=True))
        out_fields.append(pa.field(self._label_col, pa.int64(), nullable=True))
        out_schema = pa.schema(out_fields)

        col = self._value_col
        halo = self._query_window_size - 1
        thr = self._threshold
        mg = getattr(df, "_memory_guard", None)

        def _iter_pred():
            buf_x = np.empty(0, dtype=np.float64)
            pending_batches: list[tuple[pa.RecordBatch, int]] = []
            emitted_prefix = 0

            for b in df._iter_filtered_batches(batch_size=self._io_batch_size):
                if mg is not None and hasattr(mg, "check_batch"):
                    mg.check_batch(b, name="s2g.predict", extra_factor=2.0)
                x = np.asarray(
                    b.column(col)
                    .cast(pa.float64(), safe=False)
                    .to_numpy(zero_copy_only=False),
                    dtype=np.float64,
                )
                nb = len(x)
                buf_x = np.concatenate([buf_x, x]) if len(buf_x) > 0 else x
                pending_batches.append((b, nb))

                while pending_batches:
                    first_b, first_nb = pending_batches.pop(0)
                    ready_end = emitted_prefix + first_nb
                    if len(buf_x) - ready_end < halo:
                        pending_batches.insert(0, (first_b, first_nb))
                        break
                    sc_all = self._score_segment_np(buf_x[: ready_end + halo])
                    sc_b = sc_all[emitted_prefix:ready_end]
                    lab_b = (sc_b > thr).astype(np.int64)
                    arrays = [first_b.column(c) for c in df._columns]
                    arrays.append(pa.array(sc_b, type=pa.float64()))
                    arrays.append(pa.array(lab_b, type=pa.int64()))
                    yield pa.RecordBatch.from_arrays(arrays, schema=out_schema)
                    trim = max(0, ready_end - halo)
                    if trim > 0:
                        buf_x = buf_x[trim:]
                        emitted_prefix = ready_end - trim
                    else:
                        emitted_prefix = ready_end

            if pending_batches:
                sc_all = self._score_segment_np(buf_x)
                cursor = emitted_prefix
                for rem_b, rem_nb in pending_batches:
                    sc_b = sc_all[cursor : cursor + rem_nb]
                    cursor += rem_nb
                    lab_b = (sc_b > thr).astype(np.int64)
                    arrays = [rem_b.column(c) for c in df._columns]
                    arrays.append(pa.array(sc_b, type=pa.float64()))
                    arrays.append(pa.array(lab_b, type=pa.int64()))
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

        try:
            return int(
                estimate_card_state_bytes(
                    "fit_s2g",
                    dc,
                    w=self._window_size,
                    n_nodes=self._n_nodes,
                )
            )
        except KeyError:
            return int(
                self._n_nodes * self._n_nodes * 8 + self._n_nodes * 8 + 264
            )

    def state_bytes(self) -> int:
        if (
            not self._fitted_
            or self._transition_matrix is None
            or self._degrees is None
            or self._mean_z is None
            or self._components is None
            or self._rotation is None
        ):
            return 0
        return int(
            self._transition_matrix.nbytes
            + self._degrees.nbytes
            + self._mean_z.nbytes
            + self._components.nbytes
            + self._rotation.nbytes
            + 8
            + 256
        )

    def to_dict(self) -> dict:
        return {
            "value_col": self._value_col,
            "window_size": self._window_size,
            "query_window_size": self._query_window_size,
            "n_nodes": self._n_nodes,
            "contamination": self._contamination,
            "io_batch_size": self._io_batch_size,
            "score_col": self._score_col,
            "label_col": self._label_col,
            "threshold": float(self._threshold),
            "mean_z": self._mean_z.tolist() if self._mean_z is not None else None,
            "components": (
                self._components.tolist() if self._components is not None else None
            ),
            "rotation": self._rotation.tolist() if self._rotation is not None else None,
            "transition_matrix": (
                self._transition_matrix.tolist()
                if self._transition_matrix is not None
                else None
            ),
            "degrees": self._degrees.tolist() if self._degrees is not None else None,
            "fitted": bool(self._fitted_),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "S2G":
        obj = cls(
            value_col=d.get("value_col"),
            window_size=d.get("window_size", 50),
            query_window_size=d.get("query_window_size", 75),
            n_nodes=d.get("n_nodes", 50),
            contamination=d.get("contamination", 0.1),
            io_batch_size=d.get("io_batch_size"),
            score_col=d.get("score_col", "anomaly_score"),
            label_col=d.get("label_col", "anomaly_label"),
        )
        if d.get("fitted") and d.get("transition_matrix") is not None:
            obj._mean_z = np.asarray(d["mean_z"], dtype=np.float64)
            obj._components = np.asarray(d["components"], dtype=np.float64)
            obj._rotation = np.asarray(d["rotation"], dtype=np.float64)
            obj._transition_matrix = np.asarray(
                d["transition_matrix"], dtype=np.float64
            )
            obj._degrees = np.asarray(d["degrees"], dtype=np.float64)
            obj._threshold = float(d.get("threshold", 0.0))
            obj._fitted_ = True
        return obj


def _register_s2g():
    """Register S2G with Pipeline step registry."""
    try:
        from cadw.pipeline import register_step_type
    except Exception:
        return
    try:
        register_step_type(S2G.__name__, S2G)
    except Exception:
        pass


_register_s2g()
