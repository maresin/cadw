"""BOCPD: Bayesian Online Change-Point Detection (Student-t likelihood).

Adams & MacKay (2007). "Bayesian Online Changepoint Detection."
arXiv:0710.3742.

Uses a Student-t predictive likelihood (from a Normal-Inverse-Gamma
conjugate prior) rather than Gaussian. This is critical for robustness
to outliers in industrial sensor data (SKAB changepoint benchmark:
BOCPD-StudentT gets 32% DetRate at 13% FAR; BOCPD-Gaussian typically
0% DR on the same data).

Algorithm:
  Run-length posterior r_t | x_{1:t}, with r in [0, t].
  Hazard rate H = 1/lambda (constant; lambda = expected run length).
  Growth: p(r_t = r_{t-1}+1) = (1 - H) * predictive(x_t | r_{t-1})
  Change: p(r_t = 0) = H * predictive_from_prior(x_t)
  Predictive (Student-t):
    df      = 2 * alpha
    loc     = mu
    scale^2 = beta * (kappa + 1) / (alpha * kappa)
  Posterior update (growth):
    mu'    = (kappa * mu + x) / (kappa + 1)
    kappa' = kappa + 1
    alpha' = alpha + 0.5
    beta'  = beta + 0.5 * kappa * (x - mu)^2 / (kappa + 1)
  Change reset: back to prior (mu0, kappa0, alpha0, beta0).

Anomaly score at t = R[0] = P(r_t = 0 | x_{1:t}) = P(change at t).
  Threshold = 0.5 (mode is change-point). This is the standard
  Adams & MacKay output used by gwgundersen/bocd. (v0.9.72-fix3:
  earlier used P(r < run_length_threshold), which drifted to zero
  threshold on stationary series and over-flagged.)

Reference: gwgundersen/bocd (bocd/studentt.py).

Pure numpy — no sklearn/scipy/torch in cadw/ (AST-guard
test_no_bench_deps_in_core.py).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pyarrow as pa
import sys as _sys
from typing import Optional

from cadw.core.memory_guard import MemoryGuard
from cadw.dataset import Dataset
from cadw.ml._logging import log_fit
from cadw.steps.base import Model



@dataclass
class BOCPDResult:
    decision_scores: np.ndarray
    labels: np.ndarray
    threshold: float
    changepoints: np.ndarray
    run_length_posterior: np.ndarray
    argmax_run_length: np.ndarray
    hazard_rate: float
    mu0: float
    kappa0: float
    alpha0: float
    beta0: float
    run_length_threshold: int
    contamination: float | None
    # v0.9.87-fix1c: posterior_keep = effective keep size for
    # run_length_posterior (compact mode); None means full
    # (n rows, opt-in via full_posterior=True).
    posterior_keep: int | None = None
    is_spilled: bool = False

    def state_nbytes(self):
        """v0.9.219-b: O(1) when spilled, O(n) legacy memory.

        Memory path (v0.9.114 baseline): decision_scores (n) + labels (n)
        + argmax_run_length (n) + run_length_posterior (compact
        posterior_keep*(max_run+1)) + 256. bounded_by_domain n<=1e6.

        Spilled path: state O(1) (256 header) + run_length_posterior
        (keep*(max_run+1)*8, bounded by hyperparams).
        """
        sz = 256
        if getattr(self, "is_spilled", False):
            try:
                sz += int(self.run_length_posterior.nbytes)
            except Exception:
                pass
            return int(sz)
        return int(
            self.decision_scores.nbytes
            + self.labels.nbytes
            + self.argmax_run_length.nbytes
            + self.run_length_posterior.nbytes
            + 256
        )

# v0.9.130 (DEC-054): _probe_memory_limit_mb -> 
# cadw.core.memory_guard.probe_limit_mb (single source of truth).
from cadw.core.memory_guard import probe_limit_mb as _probe_memory_limit_mb


def _student_t_logpdf(x: float, df: float, loc: float,
                      scale: float) -> float:
    """Log-pdf of Student-t (scalar; used for prior predictive only)."""
    if df <= 0 or scale <= 0:
        return -np.inf
    z = (x - loc) / scale
    return (
        math.lgamma((df + 1.0) / 2.0)
        - math.lgamma(df / 2.0)
        - 0.5 * math.log(df * math.pi)
        - math.log(scale)
        - (df + 1.0) / 2.0 * math.log1p(z * z / df)
    )


def _posterior_params(x: float, mu: float, kappa: float,
                      alpha: float, beta: float) -> tuple:
    """NIG posterior update with one observation x (scalar reference)."""
    mu_new = (kappa * mu + x) / (kappa + 1.0)
    kappa_new = kappa + 1.0
    alpha_new = alpha + 0.5
    beta_new = beta + 0.5 * kappa * (x - mu) ** 2 / (kappa + 1.0)
    return mu_new, kappa_new, alpha_new, beta_new


def fit_bocpd(
    df_or_series,
    value_col=None,
    *,
    hazard_rate: float = 1.0 / 250.0,
    mu0: float = 0.0,
    kappa0: float = 1.0,
    alpha0: float = 1.0,
    beta0: float = 1.0,
    run_length_threshold: int = 10,
    contamination: float | None = None,
    max_run: int | None = None,
    burn_in: int | None = None,
    guard=None,
    full_posterior: bool = False,
    posterior_keep: int = 64,
    batch_size: "int | None" = None,
    output: str = "auto",
) -> BOCPDResult:
    """Dual dispatch (v0.9.116): df + value_col | series (legacy).

    df path: fit_bocpd(df, value_col)
    Legacy:  fit_bocpd(series)  # equivalent to previous behaviour

    v0.9.219-b: output='auto' (default) -> SpillArray (OOC in n);
    output='memory' -> legacy ndarray; output='disk' -> forced spill.
    """
    if output not in ("memory", "auto", "disk"):
        raise ValueError(
            f"fit_bocpd: output must be 'memory'|'auto'|'disk'; got {output!r}")
    is_df = (hasattr(df_or_series, "_iter_filtered_batches")
             and hasattr(df_or_series, "_columns"))
    if is_df:
        if value_col is None:
            raise ValueError(
                "fit_bocpd: value_col required when df is passed")
        if value_col not in df_or_series._columns:
            raise KeyError(
                f"fit_bocpd: column {value_col!r} not in {df_or_series._columns}")
        return _fit_bocpd_df(
            df_or_series, value_col,
            hazard_rate=hazard_rate,
            mu0=mu0,
            kappa0=kappa0,
            alpha0=alpha0,
            beta0=beta0,
            run_length_threshold=run_length_threshold,
            contamination=contamination,
            max_run=max_run,
            burn_in=burn_in,
            full_posterior=full_posterior,
            posterior_keep=posterior_keep,
            guard=guard, batch_size=batch_size,
            output=output)
    if value_col is not None:
        raise ValueError(
            "fit_bocpd: value_col only used with df input; omit for np.ndarray")
    if output == "disk":
        raise NotImplementedError(
            "fit_bocpd: output='disk' requires df input "
            "(ndarray already in RAM)")
    return _fit_bocpd_series(
        df_or_series,
        hazard_rate=hazard_rate,
        mu0=mu0,
        kappa0=kappa0,
        alpha0=alpha0,
        beta0=beta0,
        run_length_threshold=run_length_threshold,
        contamination=contamination,
        max_run=max_run,
        burn_in=burn_in,
        full_posterior=full_posterior,
        posterior_keep=posterior_keep,
        guard=guard)


def _fit_bocpd_series(series, *,
    hazard_rate: float = 1.0 / 250.0,
    mu0: float = 0.0,
    kappa0: float = 1.0,
    alpha0: float = 1.0,
    beta0: float = 1.0,
    run_length_threshold: int = 10,
    contamination: float | None = None,
    max_run: int | None = None,
    burn_in: int | None = None,
    guard=None,
    full_posterior: bool = False,
    posterior_keep: int = 64,
):
    return _fit_bocpd_series_impl(
        series,
        hazard_rate=hazard_rate,
        mu0=mu0,
        kappa0=kappa0,
        alpha0=alpha0,
        beta0=beta0,
        run_length_threshold=run_length_threshold,
        contamination=contamination,
        max_run=max_run,
        burn_in=burn_in,
        full_posterior=full_posterior,
        posterior_keep=posterior_keep,
        guard=guard)


def _fit_bocpd_df(df, value_col, *,
    hazard_rate: float = 1.0 / 250.0,
    mu0: float = 0.0,
    kappa0: float = 1.0,
    alpha0: float = 1.0,
    beta0: float = 1.0,
    run_length_threshold: int = 10,
    contamination: float | None = None,
    max_run: int | None = None,
    burn_in: int | None = None,
    guard=None,
    full_posterior: bool = False,
    posterior_keep: int = 64,
    batch_size=None,
    output: str = "auto"):
    """v0.9.219-b: dispatch memory (legacy) / auto-disk (streaming)."""
    if contamination is not None and output != "memory":
        raise NotImplementedError(
            f"fit_bocpd: contamination={contamination!r} requires "
            f"output='memory' (percentile needs full anomaly_score array); "
            f"got output={output!r}")
    if full_posterior and output != "memory":
        raise NotImplementedError(
            f"fit_bocpd: full_posterior=True requires output='memory' "
            f"(R_hist is (n, max_run+1) = O(n*max_run)); "
            f"got output={output!r}")

    mg = guard if guard is not None else getattr(df, "_memory_guard", None)

    if output == "memory":
        parts = []
        for b in df._iter_filtered_batches(batch_size=batch_size):
            if mg is not None and hasattr(mg, "check_batch"):
                mg.check_batch(b, name="fit_bocpd.batch", extra_factor=2.0)
            x_b = b.column(value_col).cast(
                pa.float64(), safe=False).to_numpy(zero_copy_only=False)
            if x_b.size > 0:
                parts.append(x_b)
        if not parts:
            raise ValueError(f"fit_bocpd: column {value_col!r} is empty")
        series = np.concatenate(parts) if len(parts) > 1 else parts[0]
        return _fit_bocpd_series(
            series,
            hazard_rate=hazard_rate, mu0=mu0, kappa0=kappa0,
            alpha0=alpha0, beta0=beta0,
            run_length_threshold=run_length_threshold,
            contamination=contamination, max_run=max_run,
            burn_in=burn_in, full_posterior=full_posterior,
            posterior_keep=posterior_keep, guard=mg)

    return _fit_bocpd_df_streaming(
        df, value_col,
        hazard_rate=hazard_rate, mu0=mu0, kappa0=kappa0,
        alpha0=alpha0, beta0=beta0,
        run_length_threshold=run_length_threshold,
        max_run=max_run, burn_in=burn_in,
        posterior_keep=posterior_keep,
        guard=mg, output=output, batch_size=batch_size)


def _fit_bocpd_df_streaming(df, value_col, *,
    hazard_rate: float = 1.0 / 250.0,
    mu0: float = 0.0,
    kappa0: float = 1.0,
    alpha0: float = 1.0,
    beta0: float = 1.0,
    run_length_threshold: int = 10,
    max_run: int | None = None,
    burn_in: int | None = None,
    posterior_keep: int = 64,
    guard=None,
    output: str = "auto",
    batch_size=None):
    """v0.9.219-b: streaming online BOCPD.

    State: R/mu/beta (max_run+1); R_hist (_keep, max_run+1) ring buffer.
    Output: anomaly_score/argmax_run/labels -> SpillArray.
    changepoints: pass 2 accumulate (flatnonzero per chunk; sparse).
    """
    from cadw.core.spill import SpillArray

    mg = guard
    n_total = int(df.count())
    if n_total < 10:
        raise ValueError(f"series too short for BOCPD (min 10), got {n_total}")
    if not (0.0 < hazard_rate < 1.0):
        raise ValueError(
            f"hazard_rate must be in (0, 1), got {hazard_rate}")
    if kappa0 <= 0 or alpha0 <= 0 or beta0 <= 0:
        raise ValueError(
            f"prior params must be positive: kappa0={kappa0}, "
            f"alpha0={alpha0}, beta0={beta0}")
    if run_length_threshold < 1:
        raise ValueError(
            f"run_length_threshold must be >= 1, got {run_length_threshold}")

    if max_run is None:
        max_run = min(n_total, 200)
    max_run = max(2, min(int(max_run), n_total))
    if burn_in is None:
        burn_in = 2 * run_length_threshold
    burn_in = max(0, min(int(burn_in), n_total))
    if (isinstance(posterior_keep, bool)
            or not isinstance(posterior_keep, int)
            or posterior_keep < 1):
        raise ValueError(
            f"posterior_keep must be int >= 1, got {posterior_keep!r}")
    _keep = max(1, min(int(posterior_keep), n_total))

    if mg is not None and hasattr(mg, "check_state"):
        mg.check_state(
            8 * _keep * (max_run + 1) + 3 * 8 * (max_run + 1) + 256,
            name="bocpd.streaming.state")

    spill_ratio = 0.0 if output == "disk" else 0.5
    score_buf = SpillArray(
        guard=mg, width=1, dtype=np.float64,
        name="bocpd.scores", spill_ratio=spill_ratio)
    argmax_buf = SpillArray(
        guard=mg, width=1, dtype=np.float64,
        name="bocpd.argmax", spill_ratio=spill_ratio)

    H = hazard_rate
    rs = np.arange(max_run + 1, dtype=np.float64)
    df_arr = 2.0 * alpha0 + rs
    kappa_arr = kappa0 + rs
    log_df_pi_arr = 0.5 * np.log(df_arr * math.pi)
    log_gamma_ratio_arr = np.array([
        math.lgamma(df_arr[i] / 2.0 + 0.5) - math.lgamma(df_arr[i] / 2.0)
        for i in range(max_run + 1)
    ])
    alpha_arr = df_arr / 2.0
    scale_denom_base = alpha_arr * kappa_arr

    df0 = 2.0 * alpha0
    scale_prior = math.sqrt(beta0 * (kappa0 + 1.0) / (alpha0 * kappa0))
    log_prior_const = (
        math.lgamma(df0 / 2.0 + 0.5) - math.lgamma(df0 / 2.0)
        - 0.5 * math.log(df0 * math.pi) - math.log(scale_prior)
    )

    R = np.zeros(max_run + 1, dtype=np.float64)
    R[0] = 1.0
    mu = np.full(max_run + 1, mu0, dtype=np.float64)
    beta = np.full(max_run + 1, beta0, dtype=np.float64)
    R_hist = np.zeros((_keep, max_run + 1), dtype=np.float64)

    if batch_size is None:
        try:
            if mg is not None and hasattr(mg, "estimate_row_size_from_schema"):
                row_size = mg.estimate_row_size_from_schema(df._dataset.schema)
                batch_size = mg.get_batch_rows(
                    row_size_bytes=row_size,
                    expansion_factor=2.0,
                    state_bytes=(3 * (max_run + 1) * 8
                                 + _keep * (max_run + 1) * 8))
            else:
                batch_size = 1000
        except Exception:
            batch_size = 1000
    batch_size = max(1, min(int(batch_size), n_total))

    t = 0
    for b in df._iter_filtered_batches(batch_size=batch_size):
        if mg is not None and hasattr(mg, "check_batch"):
            mg.check_batch(b, name="fit_bocpd.batch", extra_factor=2.0)
        x_b = b.column(value_col).cast(
            pa.float64(), safe=False).to_numpy(zero_copy_only=False)
        nb = x_b.size
        if nb == 0:
            continue
        scores_b = np.empty(nb, dtype=np.float64)
        argmax_b = np.empty(nb, dtype=np.float64)
        for j in range(nb):
            xt = float(x_b[j])
            scale = np.sqrt(beta * (kappa_arr + 1.0) / scale_denom_base)
            z = (xt - mu) / scale
            log_pred = (
                log_gamma_ratio_arr - log_df_pi_arr - np.log(scale)
                - (df_arr + 1.0) / 2.0 * np.log1p(z * z / df_arr)
            )
            pred = np.exp(log_pred)
            growth = R * pred * (1.0 - H)

            z_prior = (xt - mu0) / scale_prior
            log_prior_pred = (log_prior_const
                              - (df0 + 1.0) / 2.0 * np.log1p(
                                  z_prior * z_prior / df0))
            cp_prob = float(R.sum() * math.exp(log_prior_pred) * H)

            R_new = np.empty(max_run + 1, dtype=np.float64)
            R_new[0] = cp_prob
            R_new[1:] = growth[:-1]
            total = R_new.sum()
            if total < 1e-300:
                R_new[0] = 1.0
                total = 1.0
            R = R_new / total

            mu_new = np.empty_like(mu)
            beta_new = np.empty_like(beta)
            mu_new[0] = mu0
            beta_new[0] = beta0
            if max_run >= 1:
                kappa_old = kappa_arr[:-1]
                kappa_new_arr = kappa_arr[1:]
                mu_new[1:] = (kappa_old * mu[:-1] + xt) / kappa_new_arr
                beta_new[1:] = (beta[:-1]
                                + 0.5 * kappa_old * (xt - mu[:-1]) ** 2
                                / kappa_new_arr)
            mu = mu_new
            beta = beta_new

            scores_b[j] = float(R[0])
            argmax_b[j] = float(np.argmax(R))
            R_hist[t % _keep] = R
            t += 1

        score_buf.write_array(scores_b.reshape(-1, 1))
        argmax_buf.write_array(argmax_b.reshape(-1, 1))

    if t != n_total:
        raise RuntimeError(f"bocpd streaming: t={t}, n={n_total}")

    if _keep < n_total:
        _offset = n_total % _keep
        run_length_posterior = np.vstack(
            [R_hist[_offset:], R_hist[:_offset]])
    else:
        run_length_posterior = R_hist

    threshold = 0.5

    # v0.9.219-b-v4: finalize score_buf ONCE; mask burn-in -> new SpillArray.
    final_scores_unmasked = score_buf.finalize()
    score_buf_masked = SpillArray(
        guard=mg, width=1, dtype=np.float64,
        name="bocpd.scores_masked", spill_ratio=spill_ratio)
    labels_buf = SpillArray(
        guard=mg, width=1, dtype=np.float64,
        name="bocpd.labels", spill_ratio=spill_ratio)
    changepoints: list[int] = []
    t_off = 0
    for chunk in final_scores_unmasked:
        arr = np.asarray(chunk).ravel().astype(np.float64, copy=False)
        nb = len(arr)
        if nb == 0:
            continue
        if t_off < burn_in:
            mask_end = min(t_off + nb, burn_in)
            arr = arr.copy()
            arr[:mask_end - t_off] = 0.0
        score_buf_masked.write_array(arr.reshape(-1, 1))
        labels_b = (arr > threshold).astype(np.float64)
        labels_buf.write_array(labels_b.reshape(-1, 1))
        local_cp = np.flatnonzero(labels_b > 0)
        if local_cp.size > 0:
            for lc in local_cp:
                changepoints.append(t_off + int(lc))
        t_off += nb

    final_scores = score_buf_masked.finalize()
    final_labels = labels_buf.finalize()
    final_argmax = argmax_buf.finalize()
    spilled = bool(
        getattr(final_scores, "is_spilled", False)
        or getattr(final_labels, "is_spilled", False)
        or getattr(final_argmax, "is_spilled", False)
    )
    if spilled:
        decision_scores_out = final_scores
        labels_out = final_labels
        argmax_out = final_argmax
    else:
        decision_scores_out = np.asarray(final_scores).ravel()
        labels_out = np.asarray(final_labels).ravel()
        argmax_out = np.asarray(final_argmax).ravel()

    return BOCPDResult(
        decision_scores=np.asarray(decision_scores_out),
        labels=np.asarray(labels_out),
        threshold=threshold,
        changepoints=np.asarray(changepoints, dtype=np.int64),
        run_length_posterior=run_length_posterior,
        argmax_run_length=np.asarray(argmax_out),
        hazard_rate=H,
        mu0=mu0, kappa0=kappa0, alpha0=alpha0, beta0=beta0,
        run_length_threshold=run_length_threshold,
        contamination=None,
        posterior_keep=_keep,
        is_spilled=True,
    )



def _fit_bocpd_series_impl(
    series: np.ndarray,
    *,
    hazard_rate: float = 1.0 / 250.0,
    mu0: float = 0.0,
    kappa0: float = 1.0,
    alpha0: float = 1.0,
    beta0: float = 1.0,
    run_length_threshold: int = 10,
    contamination: float | None = None,
    max_run: int | None = None,
    burn_in: int | None = None,
    guard=None,
    full_posterior: bool = False,
    posterior_keep: int = 64,
) -> BOCPDResult:
    """BOCPD with Student-t predictive likelihood.

    Parameters
    ----------
    series : np.ndarray, shape (n,)
        1D univariate series.
    hazard_rate : float, default=1/250
        Constant hazard H in (0, 1). Expected run length = 1/H.
    mu0, kappa0, alpha0, beta0 : float
        Normal-Inverse-Gamma prior on segment mean/variance.
        Defaults: mu0=0, kappa0=1, alpha0=1, beta0=1 (weakly informative).
        For non-normalised data, set mu0=median(series),
        beta0=var(series).
    run_length_threshold : int, default=10
        DEPRECATED (v0.9.72-fix3). Kept for backward compatibility;
        no effect on score (score = R[0], P(change)). Must still be >= 1.
    contamination : float | None
        If set, threshold = percentile(1-contamination) on scores.
    max_run : int | None, default=None
        Cap on run-length truncation. None -> min(n, 200).
        v0.9.72-fix1: cap prevents O(n * max_run) Python loop blowup
        (initial v0.9.72 had per-element Python calls, not vectorized).
        Production should not exceed ~500; higher values don't help
        because posterior mass beyond 500 is negligible for
        hazard_rate >= 1/500.
    burn_in : int | None, default=None
        First `burn_in` timestamps get decision_scores = 0 (no data
        yet; posterior mass concentrated at small run-lengths because
        there are not enough observations to establish a long run).
        None -> 2 * run_length_threshold.
        v0.9.72-fix2: without burn-in masking, BOCPD flags the first
        ~200 timestamps as anomalies on any series (bench: 400 false
        positives in [0..207] on n=20000, contamination=0.02).
    guard : MemoryGuard | None

    Returns
    -------
    BOCPDResult
    """
    x = np.asarray(series, dtype=np.float64).ravel()
    n = len(x)
    if n < 10:
        raise ValueError(f"series too short for BOCPD (min 10), got {n}")
    if not (0.0 < hazard_rate < 1.0):
        raise ValueError(
            f"hazard_rate must be in (0, 1), got {hazard_rate}")
    if kappa0 <= 0 or alpha0 <= 0 or beta0 <= 0:
        raise ValueError(
            f"prior params must be positive: kappa0={kappa0}, "
            f"alpha0={alpha0}, beta0={beta0}")
    if run_length_threshold < 1:
        raise ValueError(
            f"run_length_threshold must be >= 1, "
            f"got {run_length_threshold}")

    if max_run is None:
        max_run = min(n, 200)
    max_run = max(2, min(int(max_run), n))

    if burn_in is None:
        burn_in = 2 * run_length_threshold
    burn_in = max(0, min(int(burn_in), n))

    # v0.9.87-fix1c: compact rolling buffer (default) or full
    # posterior (opt-in via full_posterior=True). Audit HIGH: full
    # R_history is 8*n*(max_run+1) bytes -> 1.6 GB @ n=1M,
    # max_run=200. Compact keeps only last `_keep` posteriors in
    # a ring buffer + full-length argmax_run + anomaly_score arrays.
    if full_posterior:
        _keep = n
    else:
        if (isinstance(posterior_keep, bool)
                or not isinstance(posterior_keep, int)
                or posterior_keep < 1):
            raise ValueError(
                f"posterior_keep must be int >= 1, got {posterior_keep!r}")
        _keep = max(1, min(int(posterior_keep), n))

    if guard is not None:
        # v0.9.87-fix1c: est = R_hist + argmax_run + anomaly_score
        # (R_hist dominates when _keep == n; 16*n for the two n-sized
        # 8-byte arrays). Old est 8*n*(max_run+1)*4 overestimated by
        # ~4x, blocking moderately-tight guards even though real
        # usage was lower. Now matches actual.
        est_bytes = 8 * _keep * (max_run + 1) + 16 * n
        if hasattr(guard, "check_state") and callable(guard.check_state):
            guard.check_state(est_bytes, name="bocpd.history")
        else:
            limit_mb = _probe_memory_limit_mb(guard)
            if limit_mb is not None and limit_mb > 0:
                if est_bytes > limit_mb * 1024 * 1024:
                    from cadw.core.memory_guard import MemoryLimitExceeded
                    raise MemoryLimitExceeded(
                        f"BOCPD estimated {est_bytes} bytes > "
                        f"guard {limit_mb * 1024 * 1024:.0f} bytes")

    H = hazard_rate

    # v0.9.72-fix1: analytic alpha/df/kappa arrays (never updated).
    # Invariant: alpha[r] = alpha0 + r/2, kappa[r] = kappa0 + r.
    # Only mu and beta need array tracking per step.
    rs = np.arange(max_run + 1, dtype=np.float64)
    df_arr = 2.0 * alpha0 + rs
    kappa_arr = kappa0 + rs
    log_df_pi_arr = 0.5 * np.log(df_arr * math.pi)
    log_gamma_ratio_arr = np.array([
        math.lgamma(df_arr[i] / 2.0 + 0.5) - math.lgamma(df_arr[i] / 2.0)
        for i in range(max_run + 1)
    ])
    # alpha_arr = df_arr / 2, used in scale denominator
    alpha_arr = df_arr / 2.0
    scale_denom_base = alpha_arr * kappa_arr

    # Prior predictive constant (for cp_prob)
    df0 = 2.0 * alpha0
    scale_prior = math.sqrt(beta0 * (kappa0 + 1.0) / (alpha0 * kappa0))
    log_prior_const = (
        math.lgamma(df0 / 2.0 + 0.5) - math.lgamma(df0 / 2.0)
        - 0.5 * math.log(df0 * math.pi) - math.log(scale_prior)
    )

    R = np.zeros(max_run + 1, dtype=np.float64)
    R[0] = 1.0
    mu = np.full(max_run + 1, mu0, dtype=np.float64)
    beta = np.full(max_run + 1, beta0, dtype=np.float64)

    anomaly_score = np.zeros(n, dtype=np.float64)
    argmax_run = np.zeros(n, dtype=np.int64)
    # v0.9.87-fix1c: R_hist is (_keep, max_run+1) compact or
    # (n, max_run+1) full — governed by full_posterior.
    R_hist = np.zeros((_keep, max_run + 1), dtype=np.float64)
    k_ = min(run_length_threshold, max_run + 1)

    for t in range(n):
        xt = float(x[t])

        # Vectorized Student-t log-pdf over all r
        scale = np.sqrt(beta * (kappa_arr + 1.0) / scale_denom_base)
        z = (xt - mu) / scale
        log_pred = (
            log_gamma_ratio_arr - log_df_pi_arr - np.log(scale)
            - (df_arr + 1.0) / 2.0 * np.log1p(z * z / df_arr)
        )
        pred = np.exp(log_pred)

        growth = R * pred * (1.0 - H)

        # Prior predictive (scalar)
        z_prior = (xt - mu0) / scale_prior
        log_prior_pred = (log_prior_const
                          - (df0 + 1.0) / 2.0 * np.log1p(
                              z_prior * z_prior / df0))
        cp_prob = float(R.sum() * math.exp(log_prior_pred) * H)

        # Assemble new R
        R_new = np.empty(max_run + 1, dtype=np.float64)
        R_new[0] = cp_prob
        R_new[1:] = growth[:-1]
        total = R_new.sum()
        if total < 1e-300:
            R_new[0] = 1.0
            total = 1.0
        R = R_new / total

        # Vectorized posterior update (shift; reset r=0 to prior)
        mu_new = np.empty_like(mu)
        beta_new = np.empty_like(beta)
        mu_new[0] = mu0
        beta_new[0] = beta0
        if max_run >= 1:
            kappa_old = kappa_arr[:-1]
            kappa_new_arr = kappa_arr[1:]
            mu_new[1:] = (kappa_old * mu[:-1] + xt) / kappa_new_arr
            beta_new[1:] = (beta[:-1]
                            + 0.5 * kappa_old * (xt - mu[:-1]) ** 2
                            / kappa_new_arr)
        mu = mu_new
        beta = beta_new

        # v0.9.72-fix3: score = P(change-point at t) = R[0].
        # Prior scoring used R[:k].sum() (mass at small run lengths);
        # this drifts toward the percentile threshold because cp_prob
        # accumulates at every step, so R[0] > 0 even in stationary
        # periods. Adams & MacKay and gwgundersen/bocd use R[0]
        # directly with a fixed 0.5 threshold (mode is change).
        # run_length_threshold is deprecated (kept for backward compat;
        # no effect on score).
        anomaly_score[t] = float(R[0])
        argmax_run[t] = int(np.argmax(R))
        # v0.9.87-fix1c: ring-buffer write in compact mode
        R_hist[t if full_posterior else t % _keep] = R

    # v0.9.87-fix1c: reorder ring buffer into chronological order.
    # R_hist[t % _keep] = R leaves rows in ring order; reorder so
    # run_length_posterior[i] = R at time (n - _keep + i).
    #   n=10, keep=3: writes at slots 0,1,2,0,1,2,0,1,2,0.
    #   After loop: R_hist[0]=R[9], R_hist[1]=R[7], R_hist[2]=R[8].
    #   Chronological last 3: R[7], R[8], R[9] = slots 1,2,0.
    #   offset = 10 % 3 = 1; vstack([R_hist[1:], R_hist[:1]]) = correct.
    if not full_posterior and _keep < n:
        _offset = n % _keep
        run_length_posterior = np.vstack(
            [R_hist[_offset:], R_hist[:_offset]])
    else:
        run_length_posterior = R_hist

    # v0.9.72-fix2: mask burn-in period (no data yet).
    if burn_in > 0:
        anomaly_score[:burn_in] = 0.0

    # v0.9.72-fix3: threshold = max(percentile, 0.5) when contamination
    # set, else 0.5. R[0] is the actual P(change); requiring > 0.5 means
    # "mode is change-point" (Adams & MacKay convention). The
    # max(percentile, 0.5) floor prevents the 400-false-positive
    # explosion on stationary series (v0.9.72-fix2 bug: percentile on
    # drift scores was ~0.001, so everything got flagged).
    if contamination is not None:
        p_thresh = float(np.percentile(
            anomaly_score, 100.0 * (1.0 - contamination)))
        threshold = max(p_thresh, 0.5)
    else:
        threshold = 0.5

    labels = (anomaly_score > threshold).astype(int)
    changepoints = np.flatnonzero(labels)

    return BOCPDResult(
        decision_scores=anomaly_score,
        labels=labels,
        threshold=threshold,
        changepoints=changepoints,
        run_length_posterior=run_length_posterior,
        argmax_run_length=argmax_run,
        hazard_rate=H,
        mu0=mu0,
        kappa0=kappa0,
        alpha0=alpha0,
        beta0=beta0,
        run_length_threshold=run_length_threshold,
        contamination=contamination,
        posterior_keep=(None if full_posterior else _keep),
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


class BOCPD(Model):
    """Bayesian Online Change-Point Detection step (Student-t) (Pattern A — inline)."""
    _layer = "window"
    is_barrier = True
    cadw_function = "fit_bocpd"

    __slots__ = (
        "_value_col",
        "_hazard_rate",
        "_mu0",
        "_kappa0",
        "_alpha0",
        "_beta0",
        "_run_length_threshold",
        "_contamination",
        "_max_run",
        "_burn_in",
        "_posterior_keep",
        "_batch_size",
        "_output",
        "_score_col",
        "_label_col",
        "_threshold",
        "_changepoints",
        "_run_length_posterior",
    )

    def __init__(
        self,
        value_col: Optional[str] = None,
        *,
        hazard_rate: float = 1.0 / 250.0,
        mu0: float = 0.0,
        kappa0: float = 1.0,
        alpha0: float = 1.0,
        beta0: float = 1.0,
        run_length_threshold: int = 10,
        contamination: Optional[float] = None,
        max_run: Optional[int] = None,
        burn_in: Optional[int] = None,
        posterior_keep: int = 64,
        batch_size: Optional[int] = None,
        output: str = "auto",
        score_col: str = "bocpd_score",
        label_col: str = "bocpd_label",
    ) -> None:
        if not (0.0 < float(hazard_rate) < 1.0):
            raise ValueError(f"BOCPD: hazard_rate must be in (0, 1), got {hazard_rate}")
        if kappa0 <= 0 or alpha0 <= 0 or beta0 <= 0:
            raise ValueError("BOCPD: prior params (kappa0, alpha0, beta0) must be > 0")
        if int(run_length_threshold) < 1:
            raise ValueError(
                f"BOCPD: run_length_threshold must be >= 1, got {run_length_threshold}"
            )
        if output not in ("memory", "auto", "disk"):
            raise ValueError(
                f"BOCPD: output must be 'memory'|'auto'|'disk'; got {output!r}"
            )
        self._value_col: Optional[str] = value_col
        self._hazard_rate = float(hazard_rate)
        self._mu0 = float(mu0)
        self._kappa0 = float(kappa0)
        self._alpha0 = float(alpha0)
        self._beta0 = float(beta0)
        self._run_length_threshold = int(run_length_threshold)
        self._contamination: Optional[float] = (
            float(contamination) if contamination is not None else None
        )
        self._max_run: Optional[int] = int(max_run) if max_run is not None else None
        self._burn_in: Optional[int] = int(burn_in) if burn_in is not None else None
        self._posterior_keep = int(posterior_keep)
        self._batch_size = batch_size
        self._output = output
        self._score_col = str(score_col)
        self._label_col = str(label_col)

        self._threshold: float = 0.5
        self._changepoints: Optional[np.ndarray] = None
        self._run_length_posterior: Optional[np.ndarray] = None

    @property
    def threshold_(self) -> float:
        return self._threshold

    @property
    def changepoints_(self) -> Optional[np.ndarray]:
        return self._changepoints

    @property
    def run_length_posterior_(self) -> Optional[np.ndarray]:
        return self._run_length_posterior

    def _resolve_col(self, df, target=None) -> str:
        col = self._value_col if self._value_col is not None else target
        if col is None:
            raise ValueError("BOCPD: value_col (or target) is required")
        if col not in df._columns:
            raise KeyError(f"BOCPD: column {col!r} not in {df._columns}")
        return col

    def fit(self, df, target=None, *, memory_guard: Optional[MemoryGuard] = None):
        col = self._resolve_col(df, target=target)
        self._value_col = col
        mg = memory_guard if memory_guard is not None else getattr(df, "_memory_guard", None)

        res = _fit_bocpd_df(
            df,
            col,
            hazard_rate=self._hazard_rate,
            mu0=self._mu0,
            kappa0=self._kappa0,
            alpha0=self._alpha0,
            beta0=self._beta0,
            run_length_threshold=self._run_length_threshold,
            contamination=self._contamination,
            max_run=self._max_run,
            burn_in=self._burn_in,
            guard=mg,
            full_posterior=False,
            posterior_keep=self._posterior_keep,
            batch_size=self._batch_size,
            output=self._output,
        )
        self._threshold = float(res.threshold)
        self._changepoints = np.asarray(res.changepoints, dtype=np.int64).copy()
        self._run_length_posterior = np.asarray(
            res.run_length_posterior, dtype=np.float64
        ).copy()
        self._fitted_ = True

        try:
            log_fit("bocpd", state_bytes=self.state_bytes())
        except Exception:
            pass
        return self

    def predict(self, df):
        assert self._mu0 is not None and self._value_col is not None
        self._ensure_ready_for("predict")
        assert self._mu0 is not None and self._value_col is not None
        self._ensure_input_columns([self._value_col], df._columns, operation="predict")
        mg = getattr(df, "_memory_guard", None)

        res = _fit_bocpd_df(
            df,
            self._value_col,
            hazard_rate=self._hazard_rate,
            mu0=self._mu0,
            kappa0=self._kappa0,
            alpha0=self._alpha0,
            beta0=self._beta0,
            run_length_threshold=self._run_length_threshold,
            contamination=self._contamination,
            max_run=self._max_run,
            burn_in=self._burn_in,
            guard=mg,
            full_posterior=False,
            posterior_keep=self._posterior_keep,
            batch_size=self._batch_size,
            output=self._output,
        )
        scores_arr = (
            res.decision_scores  # type: ignore[attr-defined].ravel().astype(np.float64)
            if hasattr(res.decision_scores, "to_numpy")
            else np.asarray(res.decision_scores, dtype=np.float64).ravel()
        )
        labels_arr = (scores_arr > self._threshold).astype(np.int64)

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
                arrays.append(pa.array(scores_arr[offset:offset + m], type=pa.float64()))
                arrays.append(pa.array(labels_arr[offset:offset + m], type=pa.int64()))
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

        max_run_est = (
            self._max_run
            if self._max_run is not None
            else min(int(dc.n_rows or 200), 200)
        )
        return int(
            estimate_card_state_bytes(
                "fit_bocpd",
                dc,
                max_run=int(max_run_est),
                posterior_keep=self._posterior_keep,
            )
        )

    def state_bytes(self) -> int:
        if not self._fitted_:
            return 0
        return (
            _state_bytes_recursive(self._value_col)
            + _state_bytes_recursive(self._changepoints)
            + _state_bytes_recursive(self._run_length_posterior)
            + _state_bytes_recursive(self._threshold)
        )

    def to_dict(self) -> dict:
        return {
            "value_col": self._value_col,
            "hazard_rate": self._hazard_rate,
            "mu0": self._mu0,
            "kappa0": self._kappa0,
            "alpha0": self._alpha0,
            "beta0": self._beta0,
            "run_length_threshold": self._run_length_threshold,
            "contamination": self._contamination,
            "max_run": self._max_run,
            "burn_in": self._burn_in,
            "posterior_keep": self._posterior_keep,
            "batch_size": self._batch_size,
            "output": self._output,
            "score_col": self._score_col,
            "label_col": self._label_col,
            "threshold": self._threshold,
            "changepoints": (
                self._changepoints.tolist()
                if self._changepoints is not None
                else None
            ),
            "run_length_posterior": (
                self._run_length_posterior.tolist()
                if self._run_length_posterior is not None
                else None
            ),
            "fitted": bool(self._fitted_),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "BOCPD":
        obj = cls(
            value_col=d.get("value_col"),
            hazard_rate=d.get("hazard_rate", 1.0 / 250.0),
            mu0=d.get("mu0", 0.0),
            kappa0=d.get("kappa0", 1.0),
            alpha0=d.get("alpha0", 1.0),
            beta0=d.get("beta0", 1.0),
            run_length_threshold=d.get("run_length_threshold", 10),
            contamination=d.get("contamination"),
            max_run=d.get("max_run"),
            burn_in=d.get("burn_in"),
            posterior_keep=d.get("posterior_keep", 64),
            batch_size=d.get("batch_size"),
            output=d.get("output", "auto"),
            score_col=d.get("score_col", "bocpd_score"),
            label_col=d.get("label_col", "bocpd_label"),
        )
        if d.get("fitted"):
            obj._threshold = float(d.get("threshold", 0.5))
            if d.get("changepoints") is not None:
                obj._changepoints = np.asarray(d["changepoints"], dtype=np.int64)
            if d.get("run_length_posterior") is not None:
                obj._run_length_posterior = np.asarray(
                    d["run_length_posterior"], dtype=np.float64
                )
            obj._fitted_ = True
        return obj


def _register_bocpd():
    """Register BOCPD with Pipeline step registry."""
    try:
        from cadw.pipeline import register_step_type
    except Exception:
        return
    try:
        register_step_type(BOCPD.__name__, BOCPD)
    except Exception:
        pass


_register_bocpd()
