"""Extended Isolation Forest (EIF) anomaly detection.

Hariri, Carrasco Kind, Brunner (2019), IEEE TKDE 31(10).
Generalises Isolation Forest by replacing axis-parallel cuts with
random hyperplanes: at each node draw unit normal v (Gaussian normalized,
extension_level+1 random non-zero components) and random intercept
alpha in [min(x.v), max(x.v)]; split by sign of v.x - alpha.

Anomaly score: s(x) = 2 ** (-E[h(x)] / c(psi)), where h is path length,
c(psi) = 2*H(psi-1) - 2*(psi-1)/psi (H = harmonic).

Windowing (aeon convention): sliding windows of `window_size` timestamps
and `stride`; multivariate channels are stacked into one feature vector
of length window_size * n_channels. Per-window scores are aggregated to
per-timestamp scores (max or mean).

Pure numpy — no sklearn/aeon/torch/scipy in cadw/ (AST-guard
test_no_bench_deps_in_core.py).

References:
  - paper: https://arxiv.org/abs/1811.02141
  - reference impl: https://github.com/sahandha/eif
  - aeon wrapper: aeon.anomaly_detection.ExtendedIsolationForest
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pyarrow as pa
import sys as _sys
from typing import Optional, Sequence

from cadw.core.memory_guard import MemoryGuard
from cadw.dataset import Dataset
from cadw.ml._logging import log_fit
from cadw.ops.batch import batch_to_float64_matrix as _batch_to_X
from cadw.steps.base import Model

from cadw.ts.sub_pca import _map_max, _map_mean


@dataclass
class EIFResult:
    """Result of fit_eif.

    Attributes
    ----------
    decision_scores : np.ndarray, shape (n,)
        Per-timestamp anomaly score in [0, 1]; higher = more anomalous.
    labels : np.ndarray, shape (n,), int
        0/1 binary labels (score > threshold).
    threshold : float
        Percentile(100*(1-contamination)) of decision_scores.
    window_scores : np.ndarray, shape (n_windows,)
        Raw per-window anomaly scores in [0, 1].
    n_estimators, max_samples, extension_level : int
        Forest hyperparameters.
    window_size, stride : int
        Windowing parameters.
    contamination : float
    aggregate : str
        "max" or "mean".
    n_channels : int
        Number of channels in input (1 for univariate).
    """
    decision_scores: np.ndarray
    labels: np.ndarray
    threshold: float
    window_scores: np.ndarray
    n_estimators: int
    max_samples: int
    extension_level: int
    window_size: int
    stride: int
    contamination: float
    aggregate: str
    n_channels: int

    def state_nbytes(self):
        """Persistent output state: 3 n-sized arrays + 256 header.

        v0.9.114: honest O(n). decision_scores (n)*8 + labels (n)*8 +
        window_scores (n_w~n)*8 + 256. Forest is hyperparameter-bounded
        (n_estimators*psi nodes, Python objects, ~O(model) not O(n))
        and is not included here — see class docstring. bounded_by_domain
        n<=1e6 (CoxPH v0.9.114 precedent) accepts the O(n) output.
        """
        return int(
            self.decision_scores.nbytes
            + self.labels.nbytes
            + self.window_scores.nbytes
            + 256
        )


# ── MemoryGuard probe (same defensive logic as sub_pca) ───────────

# v0.9.130 (DEC-054): _probe_memory_limit_mb -> 
# cadw.core.memory_guard.probe_limit_mb (single source of truth).
from cadw.core.memory_guard import probe_limit_mb as _probe_memory_limit_mb


# ── c(psi): expected path length of unsuccessful BST search ───────

def _c(psi: int) -> float:
    if psi <= 1:
        return 0.0
    if psi == 2:
        return 1.0
    h = np.log(psi - 1.0) + 0.5772156649015329  # H(psi-1) approx
    return 2.0 * h - 2.0 * (psi - 1.0) / psi


# ── Random normal vector with extension_level ─────────────────────

def _random_normal(d: int, extension_level: int,
                   rng: np.random.Generator) -> np.ndarray:
    """Unit normal with extension_level+1 non-zero components.

    extension_level=0 -> single +/-1 component (axis-parallel, IForest).
    extension_level=d-1 -> all d components ~ N(0,1)/||.|| (full EIF).
    """
    n_active = extension_level + 1
    v = np.zeros(d, dtype=np.float64)
    idx = rng.choice(d, size=n_active, replace=False)
    v[idx] = rng.standard_normal(n_active)
    norm = float(np.linalg.norm(v))
    if norm < 1e-12:
        v[idx[0]] = 1.0
        return v
    return v / norm


# ── Single EIF tree ──────────────────────────────────────────────

class _EIFTree:
    __slots__ = ("X", "v", "alpha", "left", "right", "leaf_size")

    def __init__(self) -> None:
        self.X = None
        self.v = None
        self.alpha = 0.0
        self.left = None
        self.right = None
        self.leaf_size = 0

    def fit(self, X: np.ndarray, indices: np.ndarray, depth: int,
            max_depth: int, extension_level: int,
            rng: np.random.Generator) -> "_EIFTree":
        n = len(indices)
        if depth >= max_depth or n <= 1:
            self.leaf_size = n
            return self
        d = X.shape[1]
        v = _random_normal(d, extension_level, rng)
        proj = X[indices] @ v
        lo, hi = float(proj.min()), float(proj.max())
        if hi - lo < 1e-12:
            self.leaf_size = n
            return self
        alpha = float(rng.uniform(lo, hi))
        left_idx = indices[proj < alpha]
        right_idx = indices[proj >= alpha]
        if len(left_idx) == 0 or len(right_idx) == 0:
            self.leaf_size = n
            return self
        self.v = v
        self.alpha = alpha
        self.left = _EIFTree().fit(X, left_idx, depth + 1, max_depth,
                                   extension_level, rng)
        self.right = _EIFTree().fit(X, right_idx, depth + 1, max_depth,
                                    extension_level, rng)
        return self

    def path_length(self, x: np.ndarray, depth: int = 0) -> float:
        if self.leaf_size > 0:
            return float(depth) + _c(self.leaf_size)
        if float(x @ self.v) < self.alpha:
            return self.left.path_length(x, depth + 1)  # type: ignore[union-attr]
        return self.right.path_length(x, depth + 1)  # type: ignore[union-attr]


# ── Forest ────────────────────────────────────────────────────────

class _EIFForest:
    def __init__(self, n_estimators: int, max_samples: int,
                 extension_level: int, random_state: int | None) -> None:
        self.n_estimators = n_estimators
        self.max_samples = max_samples
        self.extension_level = extension_level
        self.random_state = random_state
        self.trees: list[_EIFTree] = []
        self.max_depth: int = 0
        self._c_psi: float = 0.0

    def fit(self, X: np.ndarray) -> "_EIFForest":
        n, d = X.shape
        psi = min(self.max_samples, n)
        self.max_depth = int(np.ceil(np.log2(max(psi, 2))))
        self._c_psi = _c(psi)
        rng = np.random.default_rng(self.random_state)
        self.trees = []
        for _ in range(self.n_estimators):
            idx = rng.choice(n, size=psi, replace=False)
            tree = _EIFTree().fit(X, idx, 0, self.max_depth,
                                  self.extension_level, rng)
            self.trees.append(tree)
        return self

    def score(self, X: np.ndarray) -> np.ndarray:
        n = X.shape[0]
        paths = np.zeros(n, dtype=np.float64)
        for tree in self.trees:
            for i in range(n):
                paths[i] += tree.path_length(X[i])
        paths /= self.n_estimators
        if self._c_psi <= 0.0:
            return np.zeros(n, dtype=np.float64)
        return np.power(2.0, -paths / self._c_psi)


# ── Windowing ─────────────────────────────────────────────────────

def _make_windows(X: np.ndarray, window_size: int,
                  stride: int) -> np.ndarray:
    """(n, n_channels) -> (n_windows, window_size*n_channels)."""
    if X.ndim == 1:
        X = X[:, None]
    n, c = X.shape
    n_w = (n - window_size) // stride + 1
    if n_w < 1:
        raise ValueError(
            f"series length {n} < window_size {window_size}")
    idx = np.arange(n_w)[:, None] * stride + np.arange(window_size)[None, :]
    return X[idx].reshape(n_w, window_size * c)


# ── Streaming helpers (v0.9.91-S6b) ──────────────────────────────

def _resolve_chunk_nw_eif(d: int, guard=None) -> int:
    """Chunk size so peak RAM per chunk stays within budget.

    8 MB default; if guard exposes state_limit_bytes, cap to
    state_limit // 8. bytes_per_window ≈ 8 * d * 2 (window + score
    temp).
    """
    default_target = 8 * 1024 * 1024
    target_bytes = default_target
    if guard is not None:
        sl = getattr(guard, "state_limit_bytes", None)
        if isinstance(sl, (int, float)) and sl > 0:
            target_bytes = min(int(target_bytes), max(1, int(sl) // 8))
    bytes_per_window = 8 * max(int(d), 1) * 2
    n = max(100, target_bytes // bytes_per_window)
    return min(10_000, n)


def _iter_window_chunks_eif(X: np.ndarray, w: int, stride: int,
                            chunk_nw: int):
    """Yield (chunk(nb, w*c), start). No full (n_w, w*c) materialize."""
    if X.ndim == 1:
        X = X[:, None]
    n, c = X.shape
    n_w = (n - w) // stride + 1
    if n_w < 1:
        return
    offsets = np.arange(w, dtype=np.int64)
    for start in range(0, n_w, chunk_nw):
        end = min(start + chunk_nw, n_w)
        abs_starts = np.arange(start, end, dtype=np.int64) * stride
        idx = abs_starts[:, None] + offsets[None, :]
        yield X[idx].reshape(end - start, w * c), start


# ── Public API ────────────────────────────────────────────────────

def fit_eif(
    df_or_series,
    value_col=None,
    *,
    n_estimators: int = 100,
    max_samples: "int | str" = "auto",
    extension_level: int | None = None,
    window_size: int = 50,
    stride: int = 1,
    contamination: float = 0.1,
    aggregate: str = "max",
    random_state: int | None = 42,
    guard=None,
    batch_size: "int | None" = None,
) -> EIFResult:
    """Dual dispatch (v0.9.116): df + value_col | series (legacy).

    df path: fit_eif(df, value_col)
    Legacy:  fit_eif(series)  # equivalent to previous behaviour
    """
    is_df = (hasattr(df_or_series, "_iter_filtered_batches")
             and hasattr(df_or_series, "_columns"))
    if is_df:
        if value_col is None:
            raise ValueError(
                "fit_eif: value_col required when df is passed")
        if value_col not in df_or_series._columns:
            raise KeyError(
                f"fit_eif: column {value_col!r} not in {df_or_series._columns}")
        return _fit_eif_df(
            df_or_series, value_col,
            n_estimators=n_estimators,
            max_samples=max_samples,
            extension_level=extension_level,
            window_size=window_size,
            stride=stride,
            contamination=contamination,
            aggregate=aggregate,
            random_state=random_state,
            guard=guard, batch_size=batch_size)
    if value_col is not None:
        raise ValueError(
            "fit_eif: value_col only used with df input; omit for np.ndarray")
    return _fit_eif_series(
        df_or_series,
        n_estimators=n_estimators,
        max_samples=max_samples,
        extension_level=extension_level,
        window_size=window_size,
        stride=stride,
        contamination=contamination,
        aggregate=aggregate,
        random_state=random_state,
        guard=guard)


def _fit_eif_series(series, *,
    n_estimators: int = 100,
    max_samples: "int | str" = "auto",
    extension_level: int | None = None,
    window_size: int = 50,
    stride: int = 1,
    contamination: float = 0.1,
    aggregate: str = "max",
    random_state: int | None = 42,
    guard=None,
):
    return _fit_eif_series_impl(
        series,
        n_estimators=n_estimators,
        max_samples=max_samples,
        extension_level=extension_level,
        window_size=window_size,
        stride=stride,
        contamination=contamination,
        aggregate=aggregate,
        random_state=random_state,
        guard=guard)


def _fit_eif_df(df, value_col, *,
    n_estimators: int = 100,
    max_samples: "int | str" = "auto",
    extension_level: int | None = None,
    window_size: int = 50,
    stride: int = 1,
    contamination: float = 0.1,
    aggregate: str = "max",
    random_state: int | None = 42,
    guard=None,
    batch_size=None):
    mg = guard if guard is not None else getattr(df, "_memory_guard", None)
    if mg is not None and hasattr(mg, "check_state"):
        mg.check_state(int(df.count()) * 8, name="eif.series")
    parts = []
    for b in df._iter_filtered_batches(batch_size=batch_size):
        if mg is not None and hasattr(mg, "check_batch"):
            mg.check_batch(b, name="fit_eif.batch", extra_factor=2.0)
        x_b = b.column(value_col).cast(
            pa.float64(), safe=False).to_numpy(zero_copy_only=False)
        if x_b.size > 0:
            parts.append(x_b)
    if not parts:
        raise ValueError(f"fit_eif: column {value_col!r} is empty")
    series = np.concatenate(parts) if len(parts) > 1 else parts[0]
    return _fit_eif_series(
        series,
        n_estimators=n_estimators,
        max_samples=max_samples,
        extension_level=extension_level,
        window_size=window_size,
        stride=stride,
        contamination=contamination,
        aggregate=aggregate,
        random_state=random_state,
        guard=mg)


def _fit_eif_series_impl(
    series: np.ndarray,
    *,
    n_estimators: int = 100,
    max_samples: int | str = "auto",
    extension_level: int | None = None,
    window_size: int = 50,
    stride: int = 1,
    contamination: float = 0.1,
    aggregate: str = "max",
    random_state: int | None = 42,
    guard=None,
) -> EIFResult:
    """Extended Isolation Forest anomaly detection with windowing.

    Parameters
    ----------
    series : np.ndarray, shape (n,) or (n, n_channels)
        Univariate or multivariate time series.
    n_estimators : int, default=100
        Number of isolation trees.
    max_samples : int or "auto", default="auto"
        Subsample size per tree. "auto" -> min(256, n_windows).
    extension_level : int or None, default=None
        Number of random non-axis components minus 1 (0 = standard IForest,
        d-1 = fully extended). None -> n_features - 1 (fully extended).
    window_size : int, default=50
        Window length in timestamps.
    stride : int, default=1
        Step between consecutive windows.
    contamination : float, default=0.1
        Fraction expected anomalous; used only for threshold.
    aggregate : str or default="max"
        "max" or "mean" aggregation of window scores to timestamps.
    random_state : int or None, default=42
    guard : MemoryGuard | None

    Returns
    -------
    EIFResult
    """
    X = np.asarray(series, dtype=np.float64)
    if X.ndim == 1:
        n = len(X)
        c = 1
    elif X.ndim == 2:
        n, c = X.shape
    else:
        raise ValueError(f"series must be 1D or 2D, got ndim={X.ndim}")
    if n < window_size:
        raise ValueError(
            f"series length {n} < window_size {window_size}")

    # v0.9.87-fix1b (audit HIGH-1): guard check BEFORE
    # _make_windows allocation. Analytic shape only.
    if stride < 1:
        raise ValueError(f"stride must be >= 1, got {stride}")
    n_w_pre = (n - window_size) // stride + 1
    d_pre = window_size * c
    if n_w_pre < 1:
        raise ValueError(
            f"n_windows={n_w_pre} < 1 (n={n}, window_size={window_size}, "
            f"stride={stride})")
    if max_samples == "auto":
        _ms_pre = min(256, n_w_pre)
    else:
        _ms_pre = min(int(max_samples), n_w_pre)
    if extension_level is None:
        _ext_pre = d_pre - 1
    else:
        _ext_pre = int(extension_level)
    if not (0 <= _ext_pre <= d_pre - 1):
        raise ValueError(
            f"extension_level must be in [0, {d_pre - 1}], "
            f"got {extension_level}")

    if guard is not None:
        # v0.9.91-S6b-fix3: peak under chunked fit.
        #   gathered  = n_est * psi * d * 8   (unique fit windows)
        #   w_scores  = n_w * 8               (output)
        #   chunk buf = chunk_nw * d * 8 * 2
        _psi_est = max_samples if isinstance(max_samples, int) else 256
        _psi_est = min(_psi_est, n_w_pre)
        _chunk_est = _resolve_chunk_nw_eif(d_pre, guard)
        est_bytes = (int(n_estimators) * _psi_est * d_pre * 8
                     + n_w_pre * 8
                     + _chunk_est * d_pre * 8 * 2)
        if hasattr(guard, "check_state") and callable(guard.check_state):
            guard.check_state(est_bytes, name="eif.windows")
        else:
            limit_mb = _probe_memory_limit_mb(guard)
            if limit_mb is not None and limit_mb > 0:
                if est_bytes > limit_mb * 1024 * 1024:
                    from cadw.core.memory_guard import MemoryLimitExceeded
                    raise MemoryLimitExceeded(
                        f"EIF estimated {est_bytes} bytes > "
                        f"guard {limit_mb * 1024 * 1024:.0f} bytes")

    # v0.9.91-S6b-fix3: bit-identical chunked fit.
    # Pre-sample per-tree indices via rng.choice(n_w, size=psi,
    # replace=False) with same rng sequence as _EIFForest.fit
    # (one choice call per tree); gather all unique sampled windows
    # in a single chunked pass; build trees manually with rng state
    # advancing exactly as _EIFForest.fit does (choice, then pass
    # same rng to _EIFTree.fit).
    # Peak = n_est*psi*d*8 (unique gathered windows, hyperparameter-
    # bound) + n_w*8 (scores) + chunk*d*8*2.
    n_w = n_w_pre
    d = d_pre
    if max_samples == "auto":
        max_samples = min(256, n_w)
    if max_samples > n_w:  # type: ignore[operator]
        max_samples = n_w
    if extension_level is None:
        extension_level = d - 1

    chunk_nw = _resolve_chunk_nw_eif(d, guard)
    psi_actual = min(max_samples, n_w)

    # Phase 1: pre-sample per-tree indices (same rng sequence as
    # _EIFForest.fit: fresh default_rng(random_state), one choice()
    # per tree, size=psi, replace=False).
    rng_fit = np.random.default_rng(random_state)
    tree_indices: list = []
    unique_set: set = set()
    for _ in range(int(n_estimators)):
        idx = rng_fit.choice(n_w, size=psi_actual, replace=False)  # type: ignore[call-overload]
        tree_indices.append(idx)
        unique_set.update(int(i) for i in idx)
    unique_sorted = np.array(sorted(unique_set), dtype=np.int64)
    pos_map = {int(v): j for j, v in enumerate(unique_sorted)}

    # Phase 2: one chunked pass, gather all unique sampled windows.
    gathered = np.empty((len(unique_sorted), d), dtype=np.float64)
    for chunk, start in _iter_window_chunks_eif(
            X, window_size, stride, chunk_nw):
        nb = chunk.shape[0]
        end = start + nb
        lo = int(np.searchsorted(unique_sorted, start, side='left'))
        hi = int(np.searchsorted(unique_sorted, end, side='left'))
        for k in range(lo, hi):
            g = int(unique_sorted[k])
            gathered[k] = chunk[g - start]

    # Phase 3: build trees with rng state identical to _EIFForest.fit.
    forest = _EIFForest(
        n_estimators=n_estimators,
        max_samples=max_samples,  # type: ignore[arg-type]
        extension_level=extension_level,  # type: ignore[arg-type]
        random_state=random_state,
    )
    forest.max_depth = int(np.ceil(np.log2(max(psi_actual, 2))))
    forest._c_psi = _c(psi_actual)  # type: ignore[arg-type]
    forest.trees = []
    rng_build = np.random.default_rng(random_state)
    for t in range(int(n_estimators)):
        # Advance rng_build exactly as _EIFForest.fit would
        # (result discarded — we already have tree_indices[t]).
        _ = rng_build.choice(n_w, size=psi_actual, replace=False)  # type: ignore[call-overload]
        local_idx = np.fromiter(
            (pos_map[int(i)] for i in tree_indices[t]),
            dtype=np.int64, count=psi_actual)  # type: ignore[arg-type]
        sample_t = gathered[local_idx]
        tree = _EIFTree().fit(
            sample_t, np.arange(psi_actual, dtype=np.int64), 0,
            forest.max_depth, extension_level, rng_build)  # type: ignore[arg-type]
        forest.trees.append(tree)

    # Chunked scoring: window_scores is (n_w,) output — acceptable.
    window_scores = np.empty(n_w, dtype=np.float64)
    for chunk, start in _iter_window_chunks_eif(
            X, window_size, stride, chunk_nw):
        cs = forest.score(chunk)
        window_scores[start:start + len(cs)] = cs

    if aggregate == "max":
        scores = _map_max(window_scores, window_size, n, stride=stride)
    elif aggregate == "mean":
        scores = _map_mean(window_scores, window_size, n, stride=stride)
    else:
        raise ValueError(
            f"aggregate must be 'max' or 'mean', got {aggregate!r}")

    threshold = float(np.percentile(
        scores, 100.0 * (1.0 - contamination)))
    labels = (scores > threshold).astype(int)

    return EIFResult(
        decision_scores=scores,
        labels=labels,
        threshold=threshold,
        window_scores=window_scores,
        n_estimators=n_estimators,
        max_samples=max_samples,  # type: ignore[arg-type]
        extension_level=extension_level,  # type: ignore[arg-type]
        window_size=window_size,
        stride=stride,
        contamination=contamination,
        aggregate=aggregate,
        n_channels=c,
    )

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


def _eif_tree_nbytes(tree: Optional[_EIFTree]) -> int:
    if tree is None:
        return 0
    sz = 64
    if tree.v is not None:
        sz += int(tree.v.nbytes)
    if tree.left is not None:
        sz += _eif_tree_nbytes(tree.left)
    if tree.right is not None:
        sz += _eif_tree_nbytes(tree.right)
    return sz


def _eif_tree_to_dict(tree: Optional[_EIFTree]) -> Optional[dict]:
    if tree is None:
        return None
    if tree.leaf_size > 0 or tree.v is None:
        return {"leaf_size": int(tree.leaf_size)}
    return {
        "v": tree.v.tolist(),
        "alpha": float(tree.alpha),
        "left": _eif_tree_to_dict(tree.left),
        "right": _eif_tree_to_dict(tree.right),
    }


def _eif_tree_from_dict(d: Optional[dict]) -> Optional[_EIFTree]:
    if d is None:
        return None
    t = _EIFTree()
    if "leaf_size" in d and "v" not in d:
        t.leaf_size = int(d["leaf_size"])
        return t
    t.v = np.asarray(d["v"], dtype=np.float64)
    t.alpha = float(d["alpha"])
    t.left = _eif_tree_from_dict(d.get("left"))
    t.right = _eif_tree_from_dict(d.get("right"))
    return t


class ExtendedIsolationForest(Model):
    """Extended Isolation Forest anomaly detection step (Hariri et al. 2019) (Pattern A — inline).

    - fit(df, target=None) -> self: builds chunked random-hyperplane isolation
      forest on sliding windows of `value_col` (or `target` if `value_col` is
      None) and calibrates anomaly threshold_ from contamination.
    - predict(df) -> CadwDataFrame: scores sliding windows in chunks using
      learned trees, aggregates to timestamps (max/mean), and appends
      `{score_col}` (float64) and `{label_col}` (int64) out-of-core.
    - to_dict() / from_dict(d) — JSON-compatible tree & threshold serialization.
    """
    _layer = "intrinsic"
    is_barrier = True
    cadw_function = "fit_eif"

    __slots__ = (
        "_value_col",
        "_n_estimators",
        "_max_samples",
        "_extension_level",
        "_window_size",
        "_stride",
        "_contamination",
        "_aggregate",
        "_random_state",
        "_batch_size",
        "_score_col",
        "_label_col",
        "_forest",
        "_threshold",
        "_n_channels",
    )

    def __init__(
        self,
        value_col: Optional["str | Sequence[str]"] = None,
        *,
        n_estimators: int = 100,
        max_samples: "int | str" = "auto",
        extension_level: Optional[int] = None,
        window_size: int = 50,
        stride: int = 1,
        contamination: float = 0.1,
        aggregate: str = "max",
        random_state: Optional[int] = 42,
        batch_size: Optional[int] = None,
        score_col: str = "eif_score",
        label_col: str = "eif_label",
    ) -> None:
        if int(n_estimators) < 1:
            raise ValueError(f"ExtendedIsolationForest: n_estimators must be >= 1, got {n_estimators}")
        if int(window_size) < 1:
            raise ValueError(f"ExtendedIsolationForest: window_size must be >= 1, got {window_size}")
        if int(stride) < 1:
            raise ValueError(f"ExtendedIsolationForest: stride must be >= 1, got {stride}")
        if aggregate not in ("max", "mean"):
            raise ValueError(f"ExtendedIsolationForest: aggregate must be 'max' or 'mean', got {aggregate!r}")
        if isinstance(value_col, str):
            self._value_col: Optional[list[str]] = [value_col]
        elif value_col is not None:
            self._value_col = list(value_col)
        else:
            self._value_col = None

        self._n_estimators = int(n_estimators)
        self._max_samples = max_samples
        self._extension_level: Optional[int] = (
            int(extension_level) if extension_level is not None else None
        )
        self._window_size = int(window_size)
        self._stride = int(stride)
        self._contamination = float(contamination)
        self._aggregate = str(aggregate)
        self._random_state = random_state
        self._batch_size = batch_size
        self._score_col = str(score_col)
        self._label_col = str(label_col)

        self._forest: Optional[_EIFForest] = None
        self._threshold: float = 0.5
        self._n_channels: int = 1

    @property
    def threshold_(self) -> float:
        return self._threshold

    @property
    def n_channels_(self) -> int:
        return self._n_channels

    def _resolve_cols(self, df, target=None) -> list[str]:
        if self._value_col is not None:
            cols = list(self._value_col)
        elif target is not None:
            cols = [target] if isinstance(target, str) else list(target)
        else:
            raise ValueError("ExtendedIsolationForest: value_col (or target) is required")
        if not cols:
            raise ValueError("ExtendedIsolationForest: value_col is empty")
        for c in cols:
            if c not in df._columns:
                raise KeyError(f"ExtendedIsolationForest: column {c!r} not in {df._columns}")
        return cols

    def _read_matrix(self, df, cols: list[str], mg=None) -> np.ndarray:
        c = len(cols)
        if mg is not None and hasattr(mg, "check_state"):
            mg.check_state(int(df.count()) * c * 8, name="eif.series")
        parts = []
        for b in df._iter_filtered_batches(batch_size=self._batch_size):
            if mg is not None and hasattr(mg, "check_batch"):
                mg.check_batch(b, name="eif.batch", extra_factor=2.0)
            if c == 1:
                col_name = cols.copy().pop()
                arr = (
                    b.column(col_name)
                    .cast(pa.float64(), safe=False)
                    .to_numpy(zero_copy_only=False)
                )
                if arr.size > 0:
                    parts.append(arr.reshape(-1, 1))
            else:
                mat = _batch_to_X(b, cols)
                if mat.size > 0:
                    parts.append(mat)
        if not parts:
            raise ValueError(f"ExtendedIsolationForest: columns {cols!r} are empty")
        X = np.vstack(parts) if len(parts) > 1 else parts.pop()
        return X.ravel() if c == 1 else X

    def fit(self, df, target=None, *, memory_guard: Optional[MemoryGuard] = None):
        cols = self._resolve_cols(df, target=target)
        self._value_col = cols
        mg = memory_guard if memory_guard is not None else getattr(df, "_memory_guard", None)

        X = self._read_matrix(df, cols, mg=mg)
        if X.ndim == 1:
            n = len(X)
            c = 1
        else:
            n, c = X.shape
        if n < self._window_size:
            raise ValueError(f"series length {n} < window_size {self._window_size}")

        n_w = (n - self._window_size) // self._stride + 1
        d = self._window_size * c
        if n_w < 1:
            raise ValueError(
                f"n_windows={n_w} < 1 (n={n}, window_size={self._window_size}, stride={self._stride})"
            )
        ms = min(256, n_w) if self._max_samples == "auto" else min(int(self._max_samples), n_w)
        ext = (d - 1) if self._extension_level is None else int(self._extension_level)
        if not (0 <= ext <= d - 1):
            raise ValueError(f"extension_level must be in [0, {d - 1}], got {self._extension_level}")

        if mg is not None:
            _psi_est = min(int(self._max_samples) if isinstance(self._max_samples, int) else 256, n_w)
            _chunk_est = _resolve_chunk_nw_eif(d, mg)
            est_bytes = (
                int(self._n_estimators) * _psi_est * d * 8
                + n_w * 8
                + _chunk_est * d * 8 * 2
            )
            if hasattr(mg, "check_state") and callable(mg.check_state):
                mg.check_state(est_bytes, name="eif.windows")

        chunk_nw = _resolve_chunk_nw_eif(d, mg)
        psi_actual = min(ms, n_w)

        rng_fit = np.random.default_rng(self._random_state)
        tree_indices: list = []
        unique_set: set = set()
        for _ in range(self._n_estimators):
            idx = rng_fit.choice(n_w, size=psi_actual, replace=False)
            tree_indices.append(idx)
            unique_set.update(int(i) for i in idx)
        unique_sorted = np.array(sorted(unique_set), dtype=np.int64)
        pos_map = {int(v): j for j, v in enumerate(unique_sorted)}

        gathered = np.empty((len(unique_sorted), d), dtype=np.float64)
        for chunk, start in _iter_window_chunks_eif(X, self._window_size, self._stride, chunk_nw):
            nb = len(chunk)
            end = start + nb
            lo = int(np.searchsorted(unique_sorted, start, side="left"))
            hi = int(np.searchsorted(unique_sorted, end, side="left"))
            for k in range(lo, hi):
                g = int(unique_sorted.take(k))
                gathered[k] = chunk[g - start]

        forest = _EIFForest(
            n_estimators=self._n_estimators,
            max_samples=ms,
            extension_level=ext,
            random_state=self._random_state,
        )
        forest.max_depth = int(np.ceil(np.log2(max(psi_actual, 2))))
        forest._c_psi = _c(psi_actual)
        forest.trees = []
        rng_build = np.random.default_rng(self._random_state)
        for t in range(self._n_estimators):
            _ = rng_build.choice(n_w, size=psi_actual, replace=False)
            local_idx = np.fromiter(
                (pos_map[int(i)] for i in tree_indices[t]),
                dtype=np.int64,
                count=psi_actual,
            )
            sample_t = gathered[local_idx]
            tree = _EIFTree().fit(
                sample_t,
                np.arange(psi_actual, dtype=np.int64),
                0,
                forest.max_depth,
                ext,
                rng_build,
            )
            forest.trees.append(tree)

        window_scores = np.empty(n_w, dtype=np.float64)
        for chunk, start in _iter_window_chunks_eif(X, self._window_size, self._stride, chunk_nw):
            cs = forest.score(chunk)
            window_scores[start:start + len(cs)] = cs

        if self._aggregate == "max":
            scores = _map_max(window_scores, self._window_size, n, stride=self._stride)
        else:
            scores = _map_mean(window_scores, self._window_size, n, stride=self._stride)

        self._forest = forest
        self._threshold = float(np.percentile(scores, 100.0 * (1.0 - self._contamination)))
        self._n_channels = int(c)
        self._fitted_ = True

        try:
            log_fit("eif", state_bytes=self.state_bytes())
        except Exception:
            pass
        return self

    def predict(self, df):
        assert self._forest is not None and self._value_col is not None
        self._ensure_ready_for("predict")
        assert self._forest is not None and self._value_col is not None
        self._ensure_input_columns(self._value_col, df._columns, operation="predict")

        mg = getattr(df, "_memory_guard", None)
        X = self._read_matrix(df, self._value_col, mg=mg)
        n = len(X)
        if n < self._window_size:
            raise ValueError(f"series length {n} < window_size {self._window_size}")

        n_w = (n - self._window_size) // self._stride + 1
        d = self._window_size * self._n_channels
        chunk_nw = _resolve_chunk_nw_eif(d, mg)
        window_scores = np.empty(n_w, dtype=np.float64)
        for chunk, start in _iter_window_chunks_eif(X, self._window_size, self._stride, chunk_nw):
            cs = self._forest.score(chunk)
            window_scores[start:start + len(cs)] = cs

        if self._aggregate == "max":
            scores = _map_max(window_scores, self._window_size, n, stride=self._stride)
        else:
            scores = _map_mean(window_scores, self._window_size, n, stride=self._stride)
        labels = (scores > self._threshold).astype(np.int64)

        orig_schema = df._dataset.schema
        assert orig_schema is not None
        out_fields = [orig_schema.field(c) for c in df._columns]
        out_fields.append(pa.field(self._score_col, pa.float64(), nullable=True))
        out_fields.append(pa.field(self._label_col, pa.int64(), nullable=True))
        out_schema = pa.schema(out_fields)

        def _iter_out():
            offset = 0
            for b in df._iter_filtered_batches(batch_size=self._batch_size):
                m = b.num_rows
                arrays = [b.column(c) for c in df._columns]
                arrays.append(pa.array(scores[offset:offset + m], type=pa.float64()))
                arrays.append(pa.array(labels[offset:offset + m], type=pa.int64()))
                offset += m
                yield pa.RecordBatch.from_arrays(arrays, schema=out_schema)

        new_ds = Dataset.from_batches(out_schema, _iter_out(), df._new_dataset_dir())
        return df.__class__(
            new_ds,
            memory_guard=df._memory_guard,
            spill_dir=df._spill_dir,
        )

    def estimate_state_bytes(self, dc) -> int:
        from cadw.core.yaml_formula_model import estimate_card_state_bytes

        return int(
            estimate_card_state_bytes(
                "fit_eif",
                dc,
                n_estimators=self._n_estimators,
                window_size=self._window_size,
            )
        )

    def state_bytes(self) -> int:
        if not self._fitted_ or self._forest is None:
            return 0
        trees_b = sum(_eif_tree_nbytes(t) for t in self._forest.trees)
        return (
            _state_bytes_recursive(self._value_col)
            + trees_b
            + 128
        )

    def to_dict(self) -> dict:
        forest_payload = None
        if self._forest is not None:
            forest_payload = {
                "n_estimators": int(self._forest.n_estimators),
                "max_samples": int(self._forest.max_samples),
                "extension_level": int(self._forest.extension_level),
                "random_state": self._forest.random_state,
                "max_depth": int(self._forest.max_depth),
                "c_psi": float(self._forest._c_psi),
                "trees": [_eif_tree_to_dict(t) for t in self._forest.trees],
            }
        return {
            "value_col": self._value_col,
            "n_estimators": self._n_estimators,
            "max_samples": self._max_samples,
            "extension_level": self._extension_level,
            "window_size": self._window_size,
            "stride": self._stride,
            "contamination": self._contamination,
            "aggregate": self._aggregate,
            "random_state": self._random_state,
            "batch_size": self._batch_size,
            "score_col": self._score_col,
            "label_col": self._label_col,
            "threshold": self._threshold,
            "n_channels": self._n_channels,
            "forest": forest_payload,
            "fitted": bool(self._fitted_),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "ExtendedIsolationForest":
        obj = cls(
            value_col=d.get("value_col"),
            n_estimators=d.get("n_estimators", 100),
            max_samples=d.get("max_samples", "auto"),
            extension_level=d.get("extension_level"),
            window_size=d.get("window_size", 50),
            stride=d.get("stride", 1),
            contamination=d.get("contamination", 0.1),
            aggregate=d.get("aggregate", "max"),
            random_state=d.get("random_state", 42),
            batch_size=d.get("batch_size"),
            score_col=d.get("score_col", "eif_score"),
            label_col=d.get("label_col", "eif_label"),
        )
        if d.get("fitted") and d.get("forest") is not None:
            fp = d["forest"]
            forest = _EIFForest(
                n_estimators=int(fp["n_estimators"]),
                max_samples=int(fp["max_samples"]),
                extension_level=int(fp["extension_level"]),
                random_state=fp.get("random_state"),
            )
            forest.max_depth = int(fp["max_depth"])
            forest._c_psi = float(fp["c_psi"])
            forest.trees = [t for td in fp.get("trees", []) if (t := _eif_tree_from_dict(td)) is not None]
            obj._forest = forest
            obj._threshold = float(d.get("threshold", 0.5))
            obj._n_channels = int(d.get("n_channels", 1))
            obj._fitted_ = True
        return obj


def _register_eif():
    """Register ExtendedIsolationForest with Pipeline step registry."""
    try:
        from cadw.pipeline import register_step_type
    except Exception:
        return
    try:
        register_step_type(ExtendedIsolationForest.__name__, ExtendedIsolationForest)
    except Exception:
        pass


_register_eif()
