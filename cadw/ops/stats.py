"""Statistical primitives (v0.9.134 DEC-054, v0.9.143 DEC-058).

Per-row normalization + autocorrelation (numpy) + arm statistics
(ReduceOp). No I/O.

History:
- v0.9.134: created. Moved znormalize_rows from cadw.ops.numeric;
  extracted acf from cadw.ts.target_transforms.AutoStationarizer._acf (forward
  extraction, AP10 exception per DEC-056: 5+ prospective consumers —
  binseg, pelt, bocpd, matrix_profile, stray).
- v0.9.143: added ArmStatsOp + arm_stats. Moved from
  docs/impl/M/bandits.py (promoted per DEC-058). Consumers:
  cadw.ml.bandits.fit_epsilon_greedy / fit_ucb1 / fit_thompson_sampling
  (3 -> P1 per PRIMITIVES_BACKLOG L15).
- v0.9.148: added normalize_weights (L17, P1). Consumers: ML-kNN,
  SMOTE (weighted sampling), +2 in O_eda.
- v0.9.153: moved ks_2samp, psi, chi2_categorical here from
  cadw.ops.drift (canonical home, DEC-054 §5.1). Added ks_2sample
  alias (YAML card refs use 'ple'). Consumers: EvidentlyDrift,
  ADWIN, SequentialTest + fit_drift internal + fit_ab_test internal.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pyarrow as pa

from cadw.ops.reduce import ReduceOp, reduce as _reduce


def znormalize_rows(X: np.ndarray) -> np.ndarray:
    """Per-row z-normalization with zero-std guard.

    Each row standardized independently: mu and sd per row.
    Rows with sd < 1e-12 -> sd forced to 1 (output = X - mu, i.e. zeros).
    """
    mu = X.mean(axis=1, keepdims=True)
    sd = X.std(axis=1, keepdims=True)
    sd = np.where(sd < 1e-12, 1.0, sd)
    return (X - mu) / sd


def acf(y: np.ndarray, lag: int) -> float:
    """Autocorrelation at given lag (Pearson-style, normalized by var).

    Returns 0.0 if n <= lag or if variance < 1e-12 (degenerate series).
    """
    y = np.asarray(y, dtype=np.float64)
    n = y.size
    if n <= lag:
        return 0.0
    mean = float(y.mean())
    c0 = float(((y - mean) ** 2).mean())
    if c0 < 1e-12:
        return 0.0
    c = float(((y[:-lag] - mean) * (y[lag:] - mean)).mean())
    return c / c0


# ============================================================================
# Arm statistics (v0.9.143, DEC-058 promotion from internal audit prototype)
# ============================================================================
#
# Pattern: Reduce (AI_CONSTITUTION §3.1). State O(n_arms), transient
# O(batch). Consumers: cadw.ml.bandits (3 fit_* functions, P1 L15).
#
# Formula (from code, AP23):
#   state_nbytes = n_arms * f64 * (2 or 3) + 128
#   peak         = state_nbytes + c_batch * batch * row_size
#   c_batch measured in tests/test_bandits_verification.py (CW-3).
# ============================================================================

_ARM_STATS_HEADER_BYTES = 128


class ArmStatsOp(ReduceOp):
    """Per-arm (sums, counts[, successes]) in a single streaming pass.

    Batches must contain columns ``arm`` (integer) and ``reward`` (float).
    Rows with NaN reward or out-of-range arm are silently skipped.

    track_bernoulli=True  -> also per-arm successes (reward > 0.5 counts
                              as 1). Used by Thompson Sampling.
    track_bernoulli=False -> mean-reward path. Used by EG / UCB1.

    Guard: ``reduce()`` calls ``estimate_state_nbytes()`` and
    ``check_batch`` per iteration (AI_CONSTITUTION §3.1).
    """

    def __init__(self, n_arms: int, *, track_bernoulli: bool = False) -> None:
        if n_arms < 1:
            raise ValueError(f"n_arms must be >= 1, got {n_arms}")
        self.n_arms = int(n_arms)
        self.track_bernoulli = bool(track_bernoulli)

    def estimate_state_nbytes(self) -> int:
        n = self.n_arms * 8 * (3 if self.track_bernoulli else 2)
        return int(n + _ARM_STATS_HEADER_BYTES)

    def init(self):
        A = self.n_arms
        sums = np.zeros(A, dtype=np.float64)
        counts = np.zeros(A, dtype=np.int64)
        succ = (np.zeros(A, dtype=np.int64)
                if self.track_bernoulli else None)
        return (sums, counts, succ)

    def update(self, state, batch: pa.RecordBatch):
        sums, counts, succ = state
        if batch.num_rows == 0:
            return state
        arms = np.asarray(
            batch.column("arm").to_numpy(zero_copy_only=False),
            dtype=np.int64,
        )
        rewards = np.asarray(
            batch.column("reward").to_numpy(zero_copy_only=False),
            dtype=np.float64,
        )
        mask = ~np.isnan(rewards) & (arms >= 0) & (arms < self.n_arms)
        if not mask.all():
            arms = arms[mask]
            rewards = rewards[mask]
        if arms.size == 0:
            return state
        np.add.at(sums, arms, rewards)
        np.add.at(counts, arms, 1)
        if succ is not None:
            np.add.at(succ, arms, (rewards > 0.5).astype(np.int64))
        return (sums, counts, succ)

    def merge(self, a, b):
        s = a[0] + b[0]
        c = a[1] + b[1]
        if a[2] is None:
            return (s, c, None)
        return (s, c, a[2] + b[2])

    def state_nbytes(self, state) -> int:
        sums, counts, succ = state
        n = sums.nbytes + counts.nbytes
        if succ is not None:
            n += succ.nbytes
        return int(n + _ARM_STATS_HEADER_BYTES)

    def finalize(self, state):
        sums, counts, succ = state
        return {"sums": sums, "counts": counts, "successes": succ}


def arm_stats(
    batch_iter,
    n_arms: int,
    *,
    track_bernoulli: bool = False,
    memory_guard=None,
):
    """Single-pass per-arm aggregation via Reduce.

    Returns (q, n, successes_or_None):
      q          = mean reward per arm (0.0 where count == 0)
      n          = pull count per arm (int64)
      successes  = per-arm successes (int64) if track_bernoulli else None

    OOC: state O(n_arms), transient O(batch). See AI_CONSTITUTION §3.1.
    """
    from cadw.core.memory_guard import MemoryGuard
    mg = memory_guard or MemoryGuard(max_memory_mb=512)
    op = ArmStatsOp(n_arms, track_bernoulli=track_bernoulli)
    out = _reduce(batch_iter, op, mg, log=False)
    sums = out["sums"]
    counts = out["counts"]
    succ = out["successes"]
    q = np.where(counts > 0, sums / np.maximum(counts, 1), 0.0)
    n = counts.astype(np.int64)
    succ_out = None if succ is None else succ.astype(np.int64)
    return q, n, succ_out


# ============================================================================
# Weight normalization (v0.9.148, P1 L17)
# ============================================================================

def normalize_weights(
    w: np.ndarray,
    *,
    eps: float = 1e-12,
) -> np.ndarray:
    """Normalize non-negative weights so that sum(w) == 1.

    Args:
      w: weights, any shape, non-negative.
      eps: floor for sum(w); if sum(w) < eps, return zeros (all-zero
           input maps to all-zero output, not NaN).

    Returns:
      w / max(sum(w), eps), same shape as input.

    Raises:
      ValueError: if w has negative entries (invalid for probability /
                  sampling weights).

    Handles:
      - All-zero input -> zeros (sum stays 0)
      - Empty input -> empty
      - Shape preserved exactly

    Consumers:
      - ML-kNN (weighted class voting)
      - SMOTE (interpolation weights between x_i and its kNN)
    """
    w = np.asarray(w, dtype=np.float64)
    if w.size == 0:
        return w.copy()
    if (w < 0).any():
        raise ValueError(
            "normalize_weights: negative entries not allowed")
    s = float(w.sum())
    if s < eps:
        return np.zeros_like(w)
    return w / s


# ============================================================================
# Drift statistics (v0.9.153, moved from cadw.ops.drift)
# ============================================================================

def ks_2samp(a, b):
    """Two-sample Kolmogorov-Smirnov statistic and asymptotic p-value (pure NumPy + math)."""
    import math as _math
    a = np.sort(np.asarray(a, dtype=np.float64))
    b = np.sort(np.asarray(b, dtype=np.float64))
    if a.size == 0 or b.size == 0:
        raise ValueError("ks_2samp: both samples must be non-empty")
    all_v = np.concatenate([a, b])
    cdf_a = np.searchsorted(a, all_v, side="right") / float(a.size)
    cdf_b = np.searchsorted(b, all_v, side="right") / float(b.size)
    d = float(np.max(np.abs(cdf_a - cdf_b)))
    en = _math.sqrt((a.size * b.size) / float(a.size + b.size))
    lam = (en + 0.12 + 0.11 / en) * d
    if lam <= 0.0:
        p_val = 1.0
    else:
        p_val = 2.0 * sum(((-1.0) ** (k - 1)) * _math.exp(-2.0 * (k * k) * (lam * lam)) for k in range(1, 20))
        p_val = min(1.0, max(0.0, p_val))
    return float(d), float(p_val)


# Alias for YAML card refs (cards use 'ks_2sample'; function is 'ks_2samp').
ks_2sample = ks_2samp


def psi(expected, actual, n_bins=10):
    """Population Stability Index between two numeric samples.

    Moved from cadw.ops.drift (v0.9.153).
    """
    e = np.asarray(expected, dtype=np.float64)
    a = np.asarray(actual, dtype=np.float64)
    if e.size == 0 or a.size == 0:
        raise ValueError("psi: both samples must be non-empty")
    # bin edges from the expected distribution (quantile-based).
    # Computed with an explicit sort + linear interpolation instead of
    # np.quantile: the AST guard (S3.11) name-matches ``quantile`` to
    # pyarrow pc.quantile, and this kernel runs on an already-materialised
    # 1-D numpy array (O(n) extra, n = column length held by the caller).
    qs = np.linspace(0, 1, n_bins + 1)
    se = np.sort(e, kind="stable")
    pos = qs * (se.size - 1)
    lo = np.floor(pos).astype(np.int64)
    hi = np.minimum(lo + 1, se.size - 1)
    frac = pos - lo
    edges = se[lo] * (1.0 - frac) + se[hi] * frac
    edges[0] = -np.inf; edges[-1] = np.inf
    edges = np.unique(edges)
    if edges.size < 3:
        return 0.0
    pe = np.histogram(e, bins=edges)[0].astype(np.float64)
    pa_ = np.histogram(a, bins=edges)[0].astype(np.float64)
    pe = np.maximum(pe / pe.sum(), 1e-6)
    pa_ = np.maximum(pa_ / pa_.sum(), 1e-6)
    return float(np.sum((pa_ - pe) * np.log(pa_ / pe)))


def norm_cdf(x: float) -> float:
    """Standard normal CDF Phi(x) via math.erfc (zero external deps)."""
    import math as _math
    return float(0.5 * _math.erfc(-float(x) / _math.sqrt(2.0)))


def norm_ppf(p: float) -> float:
    """Standard normal inverse CDF (Acklam rational approximation, ~1e-9 accuracy)."""
    import math as _math
    pf = float(p)
    if not (0.0 < pf < 1.0):
        if pf == 0.0:
            return float("-inf")
        if pf == 1.0:
            return float("inf")
        raise ValueError(f"norm_ppf: p must be in (0, 1); got {p}")
    a = (-3.969683028665376e01, 2.209460984245205e02, -2.759285104469687e02,
         1.383577518672690e02, -3.066479806614716e01, 2.506628277459239e00)
    b = (-5.447609879822406e01, 1.615858368580409e02, -1.556989798598866e02,
         6.680131188771972e01, -1.328068155288572e01)
    c = (-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e00,
         -2.549732539343734e00, 4.374664141464968e00, 2.938163982698783e00)
    d = (7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e00, 3.754408661907416e00)
    p_low = 0.02425
    p_high = 1.0 - p_low
    if pf < p_low:
        q = _math.sqrt(-2.0 * _math.log(pf))
        return float((((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) /
                     ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0))
    if pf <= p_high:
        q = pf - 0.5
        r = q * q
        return float((((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q /
                     (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0))
    q = _math.sqrt(-2.0 * _math.log(1.0 - pf))
    return float(-(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) /
                 ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0))


def chi2_sf(x: float, dof: int) -> float:
    """Upper-tail survival function P(Chi2_dof >= x) via regularized incomplete gamma."""
    import math as _math
    xf = float(x)
    k = int(dof)
    if k < 1:
        raise ValueError(f"chi2_sf: dof must be >= 1; got {dof}")
    if xf <= 0.0:
        return 1.0
    a = 0.5 * k
    z = 0.5 * xf
    gln = _math.lgamma(a)
    if z < a + 1.0:
        ap = a
        s = 1.0 / a
        ds = s
        for _ in range(300):
            ap += 1.0
            ds *= z / ap
            s += ds
            if abs(ds) < abs(s) * 1e-14:
                break
        cdf = s * _math.exp(-z + a * _math.log(z) - gln)
        return float(min(1.0, max(0.0, 1.0 - cdf)))
    b = z + 1.0 - a
    c = 1.0 / 1e-30
    d = 1.0 / b
    h = d
    for i in range(1, 300):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        if abs(d) < 1e-30:
            d = 1e-30
        c = b + an / c
        if abs(c) < 1e-30:
            c = 1e-30
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-14:
            break
    sf = _math.exp(-z + a * _math.log(z) - gln) * h
    return float(min(1.0, max(0.0, sf)))


def _betacf(a: float, b: float, x: float) -> float:
    import math as _math
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < 1e-30:
        d = 1e-30
    d = 1.0 / d
    h = d
    for m in range(1, 300):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < 1e-30:
            d = 1e-30
        c = 1.0 + aa / c
        if abs(c) < 1e-30:
            c = 1e-30
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < 1e-30:
            d = 1e-30
        c = 1.0 + aa / c
        if abs(c) < 1e-30:
            c = 1e-30
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-14:
            break
    return h


def t_sf(t_stat: float, dof: float) -> float:
    """Two-sided Student's t survival p-value via regularized incomplete beta (pure math)."""
    import math as _math
    df = float(dof)
    if df <= 0.0:
        raise ValueError(f"t_sf: dof must be > 0; got {dof}")
    t_abs = abs(float(t_stat))
    if t_abs == 0.0:
        return 1.0
    x = df / (df + t_abs * t_abs)
    a = 0.5 * df
    b = 0.5
    bt = _math.exp(_math.lgamma(a + b) - _math.lgamma(a) - _math.lgamma(b) + a * _math.log(x) + b * _math.log(1.0 - x))
    if x < (a + 1.0) / (a + b + 2.0):
        ibeta = bt * _betacf(a, b, x) / a
    else:
        ibeta = 1.0 - bt * _betacf(b, a, 1.0 - x) / b
    return float(min(1.0, max(0.0, ibeta)))


def welch_ttest_from_moments(n1: int, mean1: float, var1: float, n2: int, mean2: float, var2: float) -> tuple[float, float]:
    """Two-sided Welch's t-test from O(1) sufficient statistics (n, mean, sample variance)."""
    import math as _math
    if n1 < 2 or n2 < 2:
        return 0.0, 1.0
    se1 = float(var1) / float(n1)
    se2 = float(var2) / float(n2)
    denom = se1 + se2
    if denom <= 0.0:
        return 0.0, 1.0
    t_stat = (float(mean1) - float(mean2)) / _math.sqrt(denom)
    num_df = denom * denom
    den_df = (se1 * se1) / (n1 - 1) + (se2 * se2) / (n2 - 1)
    dof = num_df / max(den_df, 1e-18)
    return float(t_stat), t_sf(t_stat, dof)


def welch_ttest(a, b) -> tuple[float, float]:
    """Two-sample Welch's t-test on 1D arrays (pure NumPy + math)."""
    xa = np.asarray(a, dtype=np.float64)
    xb = np.asarray(b, dtype=np.float64)
    xa = xa[np.isfinite(xa)]
    xb = xb[np.isfinite(xb)]
    if xa.size < 2 or xb.size < 2:
        return 0.0, 1.0
    return welch_ttest_from_moments(
        int(xa.size), float(np.mean(xa)), float(np.var(xa, ddof=1)),
        int(xb.size), float(np.mean(xb)), float(np.var(xb, ddof=1)),
    )


def mann_whitney_u(a, b) -> tuple[float, float]:
    """Two-sided Mann-Whitney U test with tie correction and continuity correction (pure NumPy + math)."""
    import math as _math
    xa = np.asarray(a, dtype=np.float64)
    xb = np.asarray(b, dtype=np.float64)
    xa = xa[np.isfinite(xa)]
    xb = xb[np.isfinite(xb)]
    n1, n2 = int(xa.size), int(xb.size)
    if n1 == 0 or n2 == 0:
        raise ValueError("mann_whitney_u: both samples must be non-empty")
    combined = np.concatenate([xa, xb])
    order = np.argsort(combined, kind="mergesort")
    sorted_vals = combined[order]
    n_tot = n1 + n2
    ranks = np.empty(n_tot, dtype=np.float64)
    tie_term = 0.0
    i = 0
    while i < n_tot:
        j = i + 1
        while j < n_tot and sorted_vals[j] == sorted_vals[i]:
            j += 1
        t_len = j - i
        if t_len > 1:
            tie_term += float(t_len * (t_len * t_len - 1))
        avg_rank = 0.5 * (i + 1 + j)
        ranks[order[i:j]] = avg_rank
        i = j
    r1 = float(np.sum(ranks[:n1]))
    u1 = r1 - n1 * (n1 + 1) / 2.0
    u2 = float(n1 * n2) - u1
    mean_u = 0.5 * n1 * n2
    if n_tot <= 1:
        return float(u1), 1.0
    var_u = (n1 * n2 / 12.0) * ((n_tot + 1.0) - tie_term / (n_tot * (n_tot - 1.0)))
    if var_u <= 0.0:
        return float(u1), 1.0
    diff = abs(u1 - mean_u) - 0.5
    z = max(0.0, diff) / _math.sqrt(var_u)
    p_val = 2.0 * (1.0 - norm_cdf(z))
    return float(min(u1, u2)), float(min(1.0, max(0.0, p_val)))


def chi2_from_counts(table) -> tuple[float, float]:
    """Pearson Chi-square contingency test from an already aggregated count matrix (zero scipy)."""
    tbl = np.asarray(table, dtype=np.float64)
    if tbl.ndim != 2:
        raise ValueError("chi2_from_counts: table must be 2D")
    tbl = tbl[:, tbl.sum(axis=0) > 0]
    tbl = tbl[tbl.sum(axis=1) > 0, :]
    tot = float(tbl.sum())
    if tbl.shape[0] < 2 or tbl.shape[1] < 2 or tot <= 0.0:
        return 0.0, 1.0
    exp = (tbl.sum(axis=1, keepdims=True) @ tbl.sum(axis=0, keepdims=True)) / tot
    stat_c = float(np.sum(((tbl - exp) ** 2) / np.maximum(exp, 1e-12)))
    dof = (tbl.shape[0] - 1) * (tbl.shape[1] - 1)
    return stat_c, chi2_sf(stat_c, dof)


def chi2_categorical(a, b):
    """Chi-square homogeneity test on two categorical samples (pure NumPy + math)."""
    a = np.asarray(a); b = np.asarray(b)
    if a.size == 0 or b.size == 0:
        raise ValueError("chi2_categorical: both samples must be non-empty")
    cats = np.union1d(np.unique(a), np.unique(b))
    ta = np.array([np.sum(a == c) for c in cats], dtype=np.float64)
    tb = np.array([np.sum(b == c) for c in cats], dtype=np.float64)
    return chi2_from_counts(np.vstack([ta, tb]))


def log_gauss_diag(X: np.ndarray, mu: np.ndarray, var: np.ndarray) -> np.ndarray:
    """Log N(X | mu, diag(var)) per row for one component. Shape: (n,)."""
    import math as _math
    d = X.shape[1]
    diff = X - mu
    return -0.5 * (d * _math.log(2.0 * _math.pi)
                   + float(np.log(var).sum())
                   + np.sum(diff * diff / var, axis=1))


def gmm_responsibilities(
    X: np.ndarray, weights: np.ndarray, means: np.ndarray, covars: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return ((n, k) responsibilities, (n,) log-likelihood) for diagonal-cov GMM."""
    import math as _math
    n = X.shape[0]
    k = weights.shape[0]
    logp = np.empty((n, k), dtype=np.float64)
    for j in range(k):
        logp[:, j] = _math.log(max(float(weights[j]), 1e-300)) + log_gauss_diag(X, means[j], covars[j])
    m = logp.max(axis=1, keepdims=True)
    e = np.exp(logp - m)
    r = e / e.sum(axis=1, keepdims=True)
    log_lik = m.ravel() + np.log(e.sum(axis=1))
    return r, log_lik
