"""STRAY: streaming TS anomaly detection via robust KNN + EVT.

Talagala, Hyndman, Smith-Miles (2021). "Anomaly Detection in High
Dimensional Data." JCGS 30(2).

Algorithm (STRAY-inspired pure-numpy reimplementation):
  1. Robust standardize: (x - median) / (1.4826 * MAD)
  2. Distance to k-th nearest neighbour (excluding self)
  3. Fit GPD to the exceedances above the (1-tail_fraction) quantile
  4. -log(p_value) per point where p_value = SF(exceedance) * n_tail/n
  5. Anomaly if score > -log(alpha)

Deviations from sktime STRAY (documented):
  - GPD fit: Method of Moments (closed form, numpy-only) instead of MLE
    via scipy.stats.genpareto.fit. Shape xi may differ by up to ~0.1
    for heavy-tailed distributions; ranking is preserved for typical
    cases (verified in tests).
  - KNN: brute-force pairwise (chunked, memory-bounded). Exact O(n^2)
    time. For n > ~20k, use EIF or Sub-PCA which scale better.

Reference: sktime.annotation.STRAY.
Pure numpy — no sklearn/scipy/torch in cadw/ (AST-guard).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np
import pyarrow as pa

from cadw.core.memory_guard import MemoryGuard, MemoryLimitExceeded
from cadw.core.memory_guard import probe_limit_mb as _probe_memory_limit_mb
from cadw.dataset import Dataset
from cadw.ops.batch import batch_to_float64_matrix as _stack_X
from cadw.steps.base import Model


@dataclass
class STRAYResult:
    decision_scores: np.ndarray
    labels: np.ndarray
    threshold: float
    k: int
    tail_fraction: float
    alpha: float
    contamination: float | None
    xi: float
    beta: float
    tail_threshold: float
    n_tail: int

    def state_nbytes(self) -> int:
        """Persistent state (bytes), v0.9.140.

        O(n) output arrays (decision_scores, labels = 2n*f64) + 256
        header. bounded_state: false, tier1_core_exception (n<=20k
        documented CPU bound at AP22).
        """
        return int(self.decision_scores.nbytes + self.labels.nbytes
                   + 256)


def _kth_nn_distances(X: np.ndarray, k: int,
                      max_mb: float = 100.0) -> np.ndarray:
    """Distance from each row to its k-th nearest neighbour (excluding self).

    Brute-force pairwise, chunked over rows so peak memory stays under
    max_mb (MB). O(n^2 * d) time; exact.
    """
    n = len(X)
    if n < 2:
        raise ValueError(f"need n>=2, got {n}")
    k = min(k, n - 1)
    # chunk_size * n * 8 (bytes per dist matrix) <= max_mb * 1e6
    chunk_size = max(1, min(n, int(max_mb * 1e6 / (n * 8))))
    result = np.empty(n, dtype=np.float64)
    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        diff = X[start:end, None, :] - X[None, :, :]
        d_sq = np.einsum("ijk,ijk->ij", diff, diff)
        d_mat = np.sqrt(np.maximum(d_sq, 0.0))
        rows = np.arange(end - start)
        cols = np.arange(start, end)
        d_mat[rows, cols] = np.inf
        result[start:end] = np.partition(d_mat, k - 1, axis=1)[:, k - 1]
    return result


def _gpd_fit_mom(y: np.ndarray) -> tuple[float, float]:
    """Method of Moments GPD fit. Returns (xi, beta).

    MoM formulas:
      xi = 0.5 * (1 - m1^2 / m2)
      beta = m1 * (1 - xi)
    where m1 = mean, m2 = variance. Clipped to valid GPD range; falls
    back to exponential (xi=0) when degenerate.
    """
    if len(y) < 5:
        return 0.0, max(float(np.mean(y)) if len(y) > 0 else 1.0, 1e-12)
    m1 = float(y.mean())
    var = float(y.var())
    if var < 1e-12 or m1 < 1e-12:
        return 0.0, max(m1, 1e-12)
    ratio = m1 * m1 / var
    xi = 0.5 * (1.0 - ratio)
    xi = float(np.clip(xi, -0.5, 0.49))
    beta = m1 * (1.0 - xi)
    if beta <= 0:
        beta = max(m1, 1e-12)
    return xi, beta


def _gpd_sf(y: np.ndarray, xi: float, beta: float) -> np.ndarray:
    """GPD survival function SF(y) = P(Y > y)."""
    y = np.maximum(y, 0.0)
    if abs(xi) < 1e-9:
        return np.exp(-np.minimum(y / beta, 700.0))
    z = 1.0 + xi * y / beta
    if xi > 0:
        return np.where(z > 0, np.power(np.maximum(z, 1e-12), -1.0 / xi), 0.0)
    # xi < 0: bounded support at -beta/xi
    support = -beta / xi  # positive
    safe_z = np.maximum(z, 1e-12)
    return np.where(y < support, np.power(safe_z, -1.0 / xi), 0.0)

def fit_stray(
    series: np.ndarray,
    *,
    k: int = 50,
    tail_fraction: float = 0.1,
    alpha: float = 0.01,
    contamination: float | None = None,
    max_mb: float = 100.0,
    guard=None,
) -> STRAYResult:
    """STRAY anomaly detection.

    Parameters
    ----------
    series : np.ndarray, shape (n,) or (n, c)
        Univariate or multivariate time series (per-timestamp vectors).
    k : int, default=50
        k-th nearest neighbour used for distance ranking.
    tail_fraction : float, default=0.1
        Fraction of largest KNN distances used to fit GPD.
    alpha : float, default=0.01
        Significance level. Threshold for decision_scores = -log(alpha).
        Ignored if `contamination` is set.
    contamination : float | None, default=None
        If set, threshold = percentile(decision_scores, 100*(1-c)).
    max_mb : float, default=100.0
        Peak-memory bound (MB) for KNN pairwise chunking.
    guard : MemoryGuard | None

    Returns
    -------
    STRAYResult
    """
    x = np.asarray(series, dtype=np.float64)
    if x.ndim == 1:
        X = x.reshape(-1, 1)
    elif x.ndim == 2:
        X = x
    else:
        raise ValueError(f"series must be 1D or 2D, got ndim={x.ndim}")
    n = len(X)
    d_cols = X.size // max(n, 1)
    if n < k + 1:
        raise ValueError(
            f"series length {n} too short for k={k} (need n>=k+1)")
    if not (0.0 < tail_fraction < 1.0):
        raise ValueError(
            f"tail_fraction must be in (0, 1), got {tail_fraction}")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")

    if guard is not None:
        est_bytes = 8 * n * d_cols * min(n, 4 * k)
        limit_mb = _probe_memory_limit_mb(guard)
        if limit_mb is not None and limit_mb > 0:
            if est_bytes > limit_mb * 1024 * 1024:
                raise MemoryLimitExceeded(
                    f"STRAY estimated {est_bytes} bytes > "
                    f"guard {limit_mb * 1024 * 1024:.0f} bytes")

    # Robust standardize (per-column)
    med = np.median(X, axis=0)
    mad = 1.4826 * np.median(np.abs(X - med), axis=0)
    # Fallback per column: mad -> std -> 1.0
    std = X.std(axis=0)
    fallback = np.where(mad < 1e-12, std, mad)
    fallback = np.where(fallback < 1e-12, 1.0, fallback)
    z = (X - med) / fallback

    kth = _kth_nn_distances(z, k=k, max_mb=max_mb)

    # GPD tail fit
    sorted_kth = np.sort(kth)
    n_tail = max(int(n * tail_fraction), 20)
    n_tail = min(n_tail, n - 1)
    tail_threshold = float(sorted_kth[-n_tail])
    exceedances = sorted_kth[-n_tail:] - tail_threshold
    exceedances = exceedances[exceedances > 1e-12]
    xi, beta = _gpd_fit_mom(exceedances)

    # -log(p_value) decision scores
    decision_scores = np.zeros(n, dtype=np.float64)
    in_tail = kth > tail_threshold
    if in_tail.any():
        excess = kth[in_tail] - tail_threshold
        sf = _gpd_sf(excess, xi, beta)
        p_value = sf * (n_tail / n)
        p_value = np.clip(p_value, 1e-10, 1.0)
        decision_scores[in_tail] = -np.log(p_value)

    # Threshold
    if contamination is not None:
        thr = float(np.percentile(
            decision_scores, 100.0 * (1.0 - contamination)))
        if thr <= 0:
            thr = float(-np.log(alpha))
    else:
        thr = float(-np.log(alpha))

    labels = (decision_scores > thr).astype(int)

    return STRAYResult(
        decision_scores=decision_scores,
        labels=labels,
        threshold=thr,
        k=k,
        tail_fraction=tail_fraction,
        alpha=alpha,
        contamination=contamination,
        xi=xi,
        beta=beta,
        tail_threshold=tail_threshold,
        n_tail=n_tail,
    )

class STRAY(Model):
    """STRAY streaming anomaly detection step via robust KNN + EVT (Talagala et al., JCGS 2021; Pattern A — inline).

    - fit(df, target=None) -> self: computes per-column median/MAD standardization
      `(med_, scale_)`, chunked k-NN distances, and Method-of-Moments GPD tail
      parameters `(xi_, beta_, tail_threshold_, n_tail_, threshold_)`.
    - predict(df) -> CadwDataFrame: streams batches out-of-core, computes k-NN
      exceedance `-log(p_value)` scores `{score_col}` (`float64`) and binary
      labels `{label_col}` (`int64`).
    - to_dict() / from_dict(d) — JSON-compatible state serialization.
    """
    is_barrier = True
    cadw_function = "fit_stray"

    __slots__ = (
        "_X_cols",
        "_k",
        "_tail_fraction",
        "_alpha",
        "_contamination",
        "_max_mb",
        "_batch_size",
        "_score_col",
        "_label_col",
        "_med",
        "_scale",
        "_ref_z",
        "_xi",
        "_beta",
        "_tail_threshold",
        "_n_tail",
        "_n_ref",
        "_threshold",
    )

    def __init__(
        self,
        X_cols: Optional[Sequence[str] | str] = None,
        *,
        k: int = 50,
        tail_fraction: float = 0.1,
        alpha: float = 0.01,
        contamination: Optional[float] = None,
        max_mb: float = 100.0,
        batch_size: Optional[int] = None,
        score_col: str = "anomaly_score",
        label_col: str = "anomaly_label",
    ) -> None:
        if int(k) < 1:
            raise ValueError(f"STRAY: k must be >= 1, got {k}")
        if not (0.0 < float(tail_fraction) < 1.0):
            raise ValueError(
                f"STRAY: tail_fraction must be in (0, 1), got {tail_fraction}"
            )
        if not (0.0 < float(alpha) < 1.0):
            raise ValueError(f"STRAY: alpha must be in (0, 1), got {alpha}")

        if isinstance(X_cols, str):
            self._X_cols: Optional[list[str]] = [X_cols]
        elif X_cols is not None:
            self._X_cols = list(X_cols)
        else:
            self._X_cols = None

        self._k = int(k)
        self._tail_fraction = float(tail_fraction)
        self._alpha = float(alpha)
        self._contamination: Optional[float] = (
            float(contamination) if contamination is not None else None
        )
        self._max_mb = float(max_mb)
        self._batch_size = batch_size
        self._score_col = str(score_col)
        self._label_col = str(label_col)

        self._med: Optional[np.ndarray] = None
        self._scale: Optional[np.ndarray] = None
        self._ref_z: Optional[np.ndarray] = None
        self._xi: float = 0.0
        self._beta: float = 1.0
        self._tail_threshold: float = 0.0
        self._n_tail: int = 0
        self._n_ref: int = 0
        self._threshold: float = float(-np.log(self._alpha))

    @property
    def threshold_(self) -> float:
        return self._threshold

    @property
    def xi_(self) -> float:
        return self._xi

    @property
    def beta_(self) -> float:
        return self._beta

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
            raise ValueError("STRAY: X_cols is empty")
        return cols

    def fit(self, df, target=None, *, memory_guard: Optional[MemoryGuard] = None):
        cols = self._resolve_cols(df, target=target)
        self._X_cols = cols
        mg = memory_guard if memory_guard is not None else getattr(df, "_memory_guard", None)

        parts: list[np.ndarray] = []
        for b in df._iter_filtered_batches(batch_size=self._batch_size):
            if mg is not None and hasattr(mg, "check_batch"):
                mg.check_batch(b, name="stray.read", extra_factor=2.0)
            X_b = _stack_X(b, cols)
            if len(X_b) > 0:
                parts.append(X_b)
        if not parts:
            raise ValueError("STRAY: empty input")
        X = np.vstack(parts) if len(parts) > 1 else parts.pop(0)

        res = fit_stray(
            X,
            k=self._k,
            tail_fraction=self._tail_fraction,
            alpha=self._alpha,
            contamination=self._contamination,
            max_mb=self._max_mb,
            guard=mg,
        )

        med = np.median(X, axis=0)
        mad = 1.4826 * np.median(np.abs(X - med), axis=0)
        std = X.std(axis=0)
        fallback = np.where(mad < 1e-12, std, mad)
        fallback = np.where(fallback < 1e-12, 1.0, fallback)
        z = (X - med) / fallback

        self._med = np.asarray(med, dtype=np.float64)
        self._scale = np.asarray(fallback, dtype=np.float64)
        self._ref_z = np.asarray(z, dtype=np.float64)
        self._xi = float(res.xi)
        self._beta = float(res.beta)
        self._tail_threshold = float(res.tail_threshold)
        self._n_tail = int(res.n_tail)
        self._n_ref = len(X)
        self._threshold = float(res.threshold)
        self._fitted_ = True
        return self

    def _score_matrix_np(self, X: np.ndarray) -> np.ndarray:
        assert (
            self._med is not None
            and self._scale is not None
            and self._ref_z is not None
        )
        n_q = len(X)
        if n_q == 0:
            return np.zeros(0, dtype=np.float64)
        z_q = (X - self._med) / self._scale
        n_ref = len(self._ref_z)
        k_eff = min(self._k, n_ref - 1)
        chunk_size = max(1, min(n_q, int(self._max_mb * 1e6 / max(1, n_ref * 8))))
        kth = np.empty(n_q, dtype=np.float64)
        for start in range(0, n_q, chunk_size):
            end = min(start + chunk_size, n_q)
            diff = z_q[start:end, None, :] - self._ref_z[None, :, :]
            d_sq = np.einsum("ijk,ijk->ij", diff, diff)
            d_mat = np.sqrt(np.maximum(d_sq, 0.0))
            # Exclude exact self-match (distance == 0.0) so in-sample parity is exact
            d_mat = np.where(d_mat <= 1e-15, np.inf, d_mat)
            kth[start:end] = np.partition(d_mat, k_eff - 1, axis=1)[:, k_eff - 1]

        scores = np.zeros(n_q, dtype=np.float64)
        in_tail = kth > self._tail_threshold
        if in_tail.any():
            excess = kth[in_tail] - self._tail_threshold
            sf = _gpd_sf(excess, self._xi, self._beta)
            p_val = np.clip(sf * (self._n_tail / max(1, self._n_ref)), 1e-10, 1.0)
            scores[in_tail] = -np.log(p_val)
        return scores

    def predict_numpy(self, series: np.ndarray) -> np.ndarray:
        self._ensure_ready_for("predict_numpy")
        arr = np.asarray(series, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)
        return self._score_matrix_np(arr)

    def predict(self, df):
        self._ensure_ready_for("predict")
        assert self._X_cols is not None
        self._ensure_input_columns(self._X_cols, df._columns, operation="predict")

        orig_schema = df._dataset.schema
        assert orig_schema is not None
        out_fields = [orig_schema.field(c) for c in df._columns]
        out_fields.append(pa.field(self._score_col, pa.float64(), nullable=True))
        out_fields.append(pa.field(self._label_col, pa.int64(), nullable=True))
        out_schema = pa.schema(out_fields)

        cols = self._X_cols
        thr = self._threshold
        mg = getattr(df, "_memory_guard", None)

        def _iter_pred():
            for b in df._iter_filtered_batches(batch_size=self._batch_size):
                if mg is not None and hasattr(mg, "check_batch"):
                    mg.check_batch(b, name="stray.predict", extra_factor=2.0)
                sc_b = self._score_matrix_np(_stack_X(b, cols))
                lab_b = (sc_b > thr).astype(np.int64)
                arrays = [b.column(c) for c in df._columns]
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

        d = len(self._X_cols) if self._X_cols is not None else max(1, len(dc.schema))
        try:
            return int(
                estimate_card_state_bytes(
                    "fit_stray", dc, d_override=d, k=self._k
                )
            )
        except KeyError:
            return int(max(1, dc.n_rows) * d * 8 + 2 * d * 8 + 256)

    def state_bytes(self) -> int:
        if (
            not self._fitted_
            or self._ref_z is None
            or self._med is None
            or self._scale is None
        ):
            return 0
        return int(
            self._ref_z.nbytes + self._med.nbytes + self._scale.nbytes + 256
        )

    def to_dict(self) -> dict:
        return {
            "X_cols": self._X_cols,
            "k": self._k,
            "tail_fraction": self._tail_fraction,
            "alpha": self._alpha,
            "contamination": self._contamination,
            "max_mb": self._max_mb,
            "batch_size": self._batch_size,
            "score_col": self._score_col,
            "label_col": self._label_col,
            "med": self._med.tolist() if self._med is not None else None,
            "scale": self._scale.tolist() if self._scale is not None else None,
            "ref_z": self._ref_z.tolist() if self._ref_z is not None else None,
            "xi": float(self._xi),
            "beta": float(self._beta),
            "tail_threshold": float(self._tail_threshold),
            "n_tail": int(self._n_tail),
            "n_ref": int(self._n_ref),
            "threshold": float(self._threshold),
            "fitted": bool(self._fitted_),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "STRAY":
        obj = cls(
            X_cols=d.get("X_cols"),
            k=d.get("k", 50),
            tail_fraction=d.get("tail_fraction", 0.1),
            alpha=d.get("alpha", 0.01),
            contamination=d.get("contamination"),
            max_mb=d.get("max_mb", 100.0),
            batch_size=d.get("batch_size"),
            score_col=d.get("score_col", "anomaly_score"),
            label_col=d.get("label_col", "anomaly_label"),
        )
        if d.get("fitted") and d.get("ref_z") is not None:
            obj._med = np.asarray(d["med"], dtype=np.float64)
            obj._scale = np.asarray(d["scale"], dtype=np.float64)
            obj._ref_z = np.asarray(d["ref_z"], dtype=np.float64)
            obj._xi = float(d.get("xi", 0.0))
            obj._beta = float(d.get("beta", 1.0))
            obj._tail_threshold = float(d.get("tail_threshold", 0.0))
            obj._n_tail = int(d.get("n_tail", 0))
            obj._n_ref = int(d.get("n_ref", len(obj._ref_z)))
            obj._threshold = float(d.get("threshold", float(-np.log(obj._alpha))))
            obj._fitted_ = True
        return obj


def _register_stray():
    """Register STRAY with Pipeline step registry."""
    try:
        from cadw.pipeline import register_step_type
    except Exception:
        return
    try:
        register_step_type(STRAY.__name__, STRAY)
    except Exception:
        pass


_register_stray()

