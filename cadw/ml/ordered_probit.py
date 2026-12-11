"""Bayesian ordered probit (dual method: SGHMC / Gibbs).

Reference:
  Albert & Chib (1993). Bayesian analysis of binary and polychotomous
    response data. JASA. (z-augmentation Gibbs)
  Chen et al. (2014). SGHMC. ICML.

Model: y ∈ {0,...,K-1}, latent z = x·β + ε, ε ~ N(0,1), y = k iff
  c_{k-1} < z ≤ c_k, with c_{-1} = -inf, c_{K-1} = +inf.
Cutpoints reparameterized: c_j = a_0 + Σ_{m=1..j} exp(a_m) for j≥1;
  c_0 = a_0. Unconstrained parameterization a = (a_0, a_1..a_{K-2}).

method='sghmc' (default): mini-batch SGHMC over marginal log-posterior
  p(β, a | y, X). OOC via subsampling — achieved.
method='gibbs': exact posterior via z-augmentation. O(n) per iter,
  requires full data → bounded_by_domain {n: 1e5}, precedent MH/NUTS
  W_probabilistic debt.

Predict: mean over posterior samples (n_draws).
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Optional, Sequence

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from cadw.ops.reduce import ReduceOp, reduce
import pyarrow as pa

from cadw.core.memory_guard import MemoryGuard
from cadw.dataset import Dataset
from cadw.ml._logging import log_fit
from cadw.ops.batch import batch_to_float64_matrix as _stack_X
from cadw.ops.mcmc import sgmcmc, srvr_hmc
from cadw.steps.base import Model


def _norm_pdf(x):
    """Standard normal PDF φ(x)."""
    return np.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)


def _norm_cdf(x):
    """Standard normal CDF Φ(x)."""
    return np.vectorize(
        lambda v: 0.5 * (1.0 + math.erf(v / math.sqrt(2.0))),
        otypes=[np.float64])(x)


def _cutpoints_from_a(a: np.ndarray, K: int) -> np.ndarray:
    """Reparameterize a -> c (K-1 cutpoints). c_0=a_0, c_j=c_0+Σ exp(a_m)."""
    if K < 2:
        raise ValueError(f"K >= 2 required; got {K}")
    c = np.empty(K - 1, dtype=np.float64)
    c[0] = a[0]
    if K > 2:
        incr = np.exp(a[1:])
        c[1:] = a[0] + np.cumsum(incr)
    return c


def _ordered_probit_grad_log_den_data(batch, theta, X_cols, y_col, K):
    """Sum over batch of ∇log p(y_i | x_i, θ). For sgmcmc (v0.9.229-a)."""
    d = len(X_cols)
    beta = theta[:d]
    a = theta[d:]
    c = _cutpoints_from_a(a, K)
    c_full = np.concatenate(([-np.inf], c, [np.inf]))

    X = _stack_X(batch, X_cols)
    y = batch.column(y_col).to_numpy(
        zero_copy_only=False).astype(np.int64, copy=False)
    n_b = X.shape[0]
    if n_b == 0:
        return np.zeros_like(theta)

    eta = X @ beta
    pdf_at = _norm_pdf(c_full[None, :] - eta[:, None])
    cdf_at = _norm_cdf(c_full[None, :] - eta[:, None])
    idx = np.arange(n_b)
    p_obs = cdf_at[idx, y + 1] - cdf_at[idx, y]
    p_obs = np.maximum(p_obs, 1e-12)

    _GRAD_CLIP = 5.0
    dl_obs_deta = np.clip(
        (pdf_at[idx, y] - pdf_at[idx, y + 1]) / p_obs, -_GRAD_CLIP, _GRAD_CLIP)
    dl_dbeta = X.T @ dl_obs_deta

    dl_dc = np.zeros(K - 1, dtype=np.float64)
    y_arr = y
    phi_lower = np.clip(pdf_at[idx, y] / p_obs, -_GRAD_CLIP, _GRAD_CLIP)
    phi_upper = np.clip(pdf_at[idx, y + 1] / p_obs, -_GRAD_CLIP, _GRAD_CLIP)
    if K > 1:
        valid_lower = y_arr >= 1
        if valid_lower.any():
            lower_idx = (y_arr[valid_lower] - 1).astype(np.int64)
            dl_dc -= np.bincount(
                lower_idx, weights=phi_lower[valid_lower],
                minlength=K - 1).astype(np.float64)[:K - 1]
        valid_upper = y_arr <= K - 2
        if valid_upper.any():
            upper_idx = y_arr[valid_upper].astype(np.int64)
            dl_dc += np.bincount(
                upper_idx, weights=phi_upper[valid_upper],
                minlength=K - 1).astype(np.float64)[:K - 1]

    dl_da = np.zeros(K - 1, dtype=np.float64)
    dl_da[0] = dl_dc.sum()
    if K > 2:
        exp_a = np.exp(a[1:])
        suffix_sum = np.cumsum(dl_dc[1:][::-1])[::-1]
        dl_da[1:] = exp_a * suffix_sum

    return np.concatenate([dl_dbeta, dl_da])


def _ordered_probit_grad_log_den_prior(theta, prior_scale):
    """Full prior gradient: ∇log N(0, prior_scale²) = -θ/prior_scale²."""
    return -theta / (prior_scale ** 2)


@dataclass
class OrderedProbitModel:
    """Bayesian ordered probit with posterior samples."""
    coef_mean_: np.ndarray
    cutpoints_mean_: np.ndarray
    coef_samples_: np.ndarray
    cutpoints_samples_: np.ndarray
    feature_names_: list
    n_classes_: int
    prior_scale_: float
    method_: str
    n_samples_: int
    n_rows_: int
    seed_: int

    def state_nbytes(self) -> int:
        return int(
            self.coef_mean_.nbytes
            + self.cutpoints_mean_.nbytes
            + self.coef_samples_.nbytes
            + self.cutpoints_samples_.nbytes
            + 256
        )

    def _predict_proba_single(self, X: np.ndarray, beta: np.ndarray,
                              c: np.ndarray) -> np.ndarray:
        """(n, K) probs for one sample (beta, c)."""
        eta = X @ beta
        c_full = np.concatenate(([-np.inf], c, [np.inf]))
        cdf_at = _norm_cdf(c_full[None, :] - eta[:, None])
        probs = cdf_at[:, 1:] - cdf_at[:, :-1]
        return probs

    def predict_proba(self, df, *, n_draws: int = 100,
                      memory_guard: Optional[MemoryGuard] = None,
                      batch_size: Optional[int] = None):
        """Average over n_draws posterior samples; returns CadwDataFrame via streaming Dataset."""
        from cadw import CadwDataFrame
        mg = memory_guard or df._memory_guard
        for c in self.feature_names_:
            if c not in df._columns:
                raise KeyError(f"predict_proba: column {c!r} not in df")
        K = self.n_classes_
        rng = np.random.default_rng(self.seed_ + 1000)
        draws_eff = min(int(n_draws), self.n_samples_)
        idx = rng.choice(self.n_samples_, size=draws_eff, replace=False)
        out_schema = pa.schema([
            pa.field(f"class_{k}_proba", pa.float64()) for k in range(K)
        ])
        _bs = batch_size if batch_size is not None else 1000

        def _iter():
            for b in df._iter_filtered_batches(batch_size=_bs):
                if b.num_rows == 0:
                    continue
                if mg is not None and hasattr(mg, "check_batch"):
                    mg.check_batch(b, name="ordered_probit.predict_proba",
                                   extra_factor=3.0)
                X = _stack_X(b, self.feature_names_)
                batch_out = np.zeros((X.shape[0], K), dtype=np.float64)
                for si in idx:
                    beta = self.coef_samples_[si]
                    c = self.cutpoints_samples_[si]
                    batch_out += self._predict_proba_single(X, beta, c)
                batch_out /= float(draws_eff)
                arrays = [pa.array(batch_out[:, k], type=pa.float64()) for k in range(K)]
                yield pa.RecordBatch.from_arrays(arrays, schema=out_schema)

        ds = Dataset.from_batches(out_schema, _iter(), df._new_dataset_dir())
        return CadwDataFrame(ds, memory_guard=mg, spill_dir=getattr(df, "_spill_dir", None))

    def predict(self, df, *, n_draws: int = 100,
                memory_guard: Optional[MemoryGuard] = None,
                batch_size: Optional[int] = None):
        """argmax of predict_proba -> CadwDataFrame with class_pred via streaming Dataset."""
        from cadw import CadwDataFrame
        mg = memory_guard or df._memory_guard
        proba_df = self.predict_proba(
            df, n_draws=n_draws, memory_guard=mg, batch_size=batch_size)
        out_schema = pa.schema([pa.field("class_pred", pa.int64())])
        K = self.n_classes_

        def _iter():
            for b in proba_df._iter_filtered_batches():
                if b.num_rows == 0:
                    continue
                cols = np.column_stack([
                    b.column(f"class_{k}_proba").to_numpy(zero_copy_only=False)
                    for k in range(K)])
                preds = np.argmax(cols, axis=1).astype(np.int64)
                yield pa.RecordBatch.from_arrays(
                    [pa.array(preds, type=pa.int64())], schema=out_schema)

        ds = Dataset.from_batches(out_schema, _iter(), df._new_dataset_dir())
        return CadwDataFrame(ds, memory_guard=mg, spill_dir=getattr(df, "_spill_dir", None))



class _MinMaxLabelOp(ReduceOp):
    """Streaming O(1) min/max label detector for OrderedProbit."""

    def __init__(self, y_col: str) -> None:
        self.y_col = y_col

    def init(self):
        return (None, None)

    def update(self, state, batch: pa.RecordBatch):
        col = batch.column(self.y_col)
        if len(col) == 0:
            return state
        mm: Any = pc.min_max(col).as_py()
        if mm["min"] is None or mm["max"] is None:
            return state
        b_min, b_max = int(mm["min"]), int(mm["max"])
        cur_min, cur_max = state
        return (
            b_min if cur_min is None else min(cur_min, b_min),
            b_max if cur_max is None else max(cur_max, b_max),
        )

    def merge(self, a, b):
        if a[0] is None:
            return b
        if b[0] is None:
            return a
        return (min(a[0], b[0]), max(a[1], b[1]))

    def finalize(self, state):
        return state

    def state_nbytes(self, state) -> int:
        return 64

    def estimate_state_nbytes(self) -> int:
        return 64


def fit_ordered_probit(
    df,
    X_cols: "str | Sequence[str]",
    y_col: str,
    *,
    n_classes: "int | None" = None,
    method: str = "sghmc",
    n_samples: int = 500,
    n_burnin: int = 3000,
    lr: float = 0.01,
    max_tree_depth: int = 8,
    prior_scale: float = 1.0,
    seed: int = 0,
    memory_guard: Optional[MemoryGuard] = None,
    batch_size: "int | None" = None,
) -> OrderedProbitModel:
    """Fit Bayesian ordered probit (dual method)."""
    if isinstance(X_cols, str):
        X_cols = [X_cols]
    X_cols = list(X_cols)
    if not X_cols:
        raise ValueError("fit_ordered_probit: X_cols is empty")
    if y_col in X_cols:
        raise ValueError(
            f"fit_ordered_probit: {y_col!r} must not be in X_cols")
    if method not in ("sghmc", "gibbs", "srvr-hmc", "nuts"):
        raise ValueError(
            f"fit_ordered_probit: method 'sghmc'|'gibbs'; got {method!r}")
    if prior_scale <= 0:
        raise ValueError(f"prior_scale > 0; got {prior_scale}")

    for c in X_cols + [y_col]:
        if c not in df.columns:
            raise KeyError(f"fit_ordered_probit: column {c!r} not in df")

    schema = df._dataset.schema
    assert schema is not None
    for c in X_cols:
        t = schema.field(c).type
        if not (pa.types.is_integer(t) or pa.types.is_floating(t)):
            raise TypeError(
                f"fit_ordered_probit: X column {c!r} has type {t}")

    mg = memory_guard or df._memory_guard
    d = len(X_cols)
    n_total = int(df.count())
    if n_total == 0:
        raise ValueError("fit_ordered_probit: empty input")

    y_min, y_max = reduce(
        df._iter_filtered_batches(batch_size=10000),
        _MinMaxLabelOp(y_col),
        mg,
        log=False,
    )
    if y_min is None or y_max is None:
        raise ValueError("fit_ordered_probit: empty or all-null target column")
    K_detected = int(y_max) - int(y_min) + 1
    if K_detected < 2:
        raise ValueError(
            f"fit_ordered_probit: need >= 2 classes; got {K_detected} "
            f"(min={y_min}, max={y_max})")
    if n_classes is not None and n_classes != K_detected:
        raise ValueError(
            f"fit_ordered_probit: n_classes={n_classes} != detected "
            f"{K_detected} (min={y_min}, max={y_max}); "
            f"y must be 0-based contiguous")
    K = K_detected

    theta_init = np.zeros(d + (K - 1), dtype=np.float64)
    for kk in range(K - 1):
        q = (kk + 1) / float(K)
        import math as _math
        try:
            from cadw.ops.numeric import erfinv
            theta_init[d + kk] = _math.sqrt(2.0) * float(np.asarray(erfinv(2.0 * q - 1.0)))
        except Exception:
            theta_init[d + kk] = 0.0
    if K > 1:
        c_quantiles = theta_init[d:].copy()
        theta_init[d] = c_quantiles[0]
        if K > 2:
            diffs = np.maximum(np.diff(c_quantiles), 0.3)
            theta_init[d + 1:] = np.log(diffs)

    if mg is not None and hasattr(mg, "check_state"):
        mg.check_state(
            n_samples * (d + K - 1) * 8 + (d + K - 1) * 8 * 4 + 256,
            name="ordered_probit.state")

    if method == "sghmc":
        _V_hat = np.eye(d + K - 1)
        _C = 20.0 * np.eye(d + K - 1)

        def _gdata(batch, th):
            return _ordered_probit_grad_log_den_data(
                batch, th, X_cols, y_col, K)

        def _gprior(th):
            return _ordered_probit_grad_log_den_prior(th, prior_scale)

        _bs_sghmc = batch_size
        if _bs_sghmc is None:
            _bs_sghmc = max(50, min(1000, int(n_total // 10)))

        samples = sgmcmc(
            df, _gdata, _gprior, theta_init,
            V_hat=_V_hat, C=_C,
            n_samples=int(n_samples), n_burnin=int(n_burnin),
            batch_size=int(_bs_sghmc), lr=float(lr), seed=int(seed),
            memory_guard=mg)

        coef_samples = samples[:, :d]
        a_samples = samples[:, d:]
        cutpoint_samples = np.stack(
            [_cutpoints_from_a(a, K) for a in a_samples], axis=0)
    elif method == "srvr-hmc":
        def _gdata_srvr(batch, th):
            return _ordered_probit_grad_log_den_data(
                batch, th, X_cols, y_col, K)

        def _gprior_srvr(th):
            return _ordered_probit_grad_log_den_prior(th, prior_scale)

        _B_srvr = min(100, max(50, int(n_total // 10)))
        samples = srvr_hmc(
            df, _gdata_srvr, _gprior_srvr, theta_init,
            n_samples=int(n_samples), n_burnin=int(n_burnin),
            L=10, B=_B_srvr, lr=float(lr), gamma=20.0, u=1.0,
            seed=int(seed), memory_guard=mg)
        coef_samples = samples[:, :d]
        a_samples = samples[:, d:]
        cutpoint_samples = np.stack(
            [_cutpoints_from_a(a, K) for a in a_samples], axis=0)

    else:
        if n_total > 100000:
            from cadw.core.memory_guard import MemoryLimitExceeded
            raise MemoryLimitExceeded(
                f"fit_ordered_probit(method='gibbs'): n={n_total} > 1e5. "
                f"Gibbs requires full data per iteration (intrinsic). "
                f"Use method='sghmc' for large n. Precedent: MH/NUTS "
                f"W_probabilistic debt.")
        if mg is not None and hasattr(mg, "check_state"):
            mg.check_state(n_total * (d + 1) * 8 + 256,
                           name="ordered_probit.gibbs_data")
        X_all = np.empty((n_total, d), dtype=np.float64)
        y_all_arr = np.empty(n_total, dtype=np.int64)
        off = 0
        for b in df._iter_filtered_batches(batch_size=10000):
            if mg is not None and hasattr(mg, "check_batch"):
                mg.check_batch(b, name="ordered_probit.gibbs_scan",
                               extra_factor=2.0)
            X_all[off:off + b.num_rows] = _stack_X(b, X_cols)
            y_all_arr[off:off + b.num_rows] = b.column(y_col).to_numpy(
                zero_copy_only=False).astype(np.int64, copy=False)
            off += b.num_rows

        rng = np.random.default_rng(int(seed))
        theta = theta_init.copy()
        samples = np.empty((int(n_samples), d + K - 1), dtype=np.float64)
        sample_idx = 0
        for it in range(int(n_burnin) + int(n_samples)):
            beta = theta[:d]
            c = _cutpoints_from_a(theta[d:], K)
            c_full = np.concatenate(([-np.inf], c, [np.inf]))
            eta = X_all @ beta
            z = np.empty(n_total)
            for k in range(K):
                mask = (y_all_arr == k)
                lo = c_full[k] - eta[mask]
                hi = c_full[k + 1] - eta[mask]
                nk = int(mask.sum())
                if nk == 0:
                    continue
                lo_cdf = _norm_cdf(lo) if np.isfinite(lo).any() else np.zeros(nk)
                hi_cdf = _norm_cdf(hi) if np.isfinite(hi).any() else np.ones(nk)
                lo_cdf = np.where(np.isfinite(lo), lo_cdf, 0.0)
                hi_cdf = np.where(np.isfinite(hi), hi_cdf, 1.0)
                u = rng.uniform(size=nk)
                p = lo_cdf + u * (hi_cdf - lo_cdf)
                p = np.clip(p, 1e-12, 1.0 - 1e-12)
                from cadw.ops.numeric import erfinv
                z_t = np.array([
                    math.sqrt(2.0) * float(np.asarray(erfinv(float(2.0 * pi - 1.0))))
                    for pi in p
                ])
                z[mask] = z_t + eta[mask]
            XtX = X_all.T @ X_all + np.eye(d) / (prior_scale ** 2)
            Xtz = X_all.T @ z
            beta_post_mean = np.linalg.solve(XtX, Xtz)
            beta_post_cov = np.linalg.inv(XtX)
            beta_new = rng.multivariate_normal(beta_post_mean, beta_post_cov)
            c_new = np.empty(K - 1, dtype=np.float64)
            for k in range(K - 1):
                lower_mask = (y_all_arr == k)
                upper_mask = (y_all_arr > k)
                lo = z[lower_mask].max() if lower_mask.any() else -np.inf
                hi = z[upper_mask].min() if upper_mask.any() else np.inf
                if np.isfinite(lo) and np.isfinite(hi):
                    if hi > lo:
                        c_new[k] = rng.uniform(lo, hi)
                    else:
                        c_new[k] = 0.5 * (lo + hi)
                elif np.isfinite(lo):
                    c_new[k] = lo + rng.exponential(1.0)
                elif np.isfinite(hi):
                    c_new[k] = hi - rng.exponential(1.0)
                else:
                    c_new[k] = 0.0
            a_new = np.empty(K - 1, dtype=np.float64)
            a_new[0] = c_new[0]
            if K > 2:
                diffs = np.maximum(np.diff(c_new), 1e-8)
                a_new[1:] = np.log(diffs)
            theta = np.concatenate([beta_new, a_new])
            if it >= int(n_burnin) and sample_idx < int(n_samples):
                samples[sample_idx] = theta
                sample_idx += 1
                if sample_idx >= int(n_samples):
                    break

        coef_samples = samples[:, :d]
        a_samples = samples[:, d:]
        cutpoint_samples = np.stack(
            [_cutpoints_from_a(a, K) for a in a_samples], axis=0)

    model = OrderedProbitModel(
        coef_mean_=coef_samples.mean(axis=0),
        cutpoints_mean_=cutpoint_samples.mean(axis=0),
        coef_samples_=coef_samples,
        cutpoints_samples_=cutpoint_samples,
        feature_names_=list(X_cols),
        n_classes_=K,
        prior_scale_=float(prior_scale),
        method_=method,
        n_samples_=int(n_samples),
        n_rows_=int(n_total),
        seed_=int(seed),
    )
    log_fit("ordered_probit", state_bytes=model.state_nbytes())
    return model

class OrderedProbit(Model):
    """Bayesian ordered probit regression step (Albert & Chib 1993; Chen et al. 2014; Pattern A — inline).

    - fit(df, target=None) -> self: runs SGHMC / SRVR-HMC / Albert-Chib Gibbs
      posterior sampling over `(beta, cutpoints)`, storing `coef_mean_`,
      `cutpoints_mean_`, `coef_samples_`, and `cutpoints_samples_`.
    - predict(df) -> CadwDataFrame: streams batches out-of-core, averages
      cumulative normal class probabilities over `n_draws` posterior samples,
      and appends `{output_col}` (`int64`) and `{proba_prefix}_{0..K-1}` (`float64`).
    - to_dict() / from_dict(d) — JSON-compatible state serialization.
    """
    is_barrier = True
    cadw_function = "fit_ordered_probit"

    __slots__ = (
        "_X_cols",
        "_y_col",
        "_n_classes",
        "_method",
        "_n_samples",
        "_n_burnin",
        "_lr",
        "_max_tree_depth",
        "_prior_scale",
        "_seed",
        "_batch_size",
        "_n_draws",
        "_output_col",
        "_proba_prefix",
        "_coef_mean",
        "_cutpoints_mean",
        "_coef_samples",
        "_cutpoints_samples",
        "_n_classes_fitted",
        "_n_rows",
    )

    def __init__(
        self,
        X_cols: Optional[Sequence[str] | str] = None,
        y_col: Optional[str] = None,
        *,
        n_classes: Optional[int] = None,
        method: str = "sghmc",
        n_samples: int = 500,
        n_burnin: int = 3000,
        lr: float = 0.01,
        max_tree_depth: int = 8,
        prior_scale: float = 1.0,
        seed: int = 0,
        batch_size: Optional[int] = None,
        n_draws: int = 100,
        output_col: str = "class_pred",
        proba_prefix: str = "class",
    ) -> None:
        if method not in ("sghmc", "gibbs", "srvr-hmc", "nuts"):
            raise ValueError(
                f"OrderedProbit: method must be 'sghmc'|'gibbs'|'srvr-hmc'|'nuts'; got {method!r}"
            )
        if float(prior_scale) <= 0.0:
            raise ValueError(f"OrderedProbit: prior_scale must be > 0; got {prior_scale}")
        if isinstance(X_cols, str):
            self._X_cols: Optional[list[str]] = [X_cols]
        elif X_cols is not None:
            self._X_cols = list(X_cols)
        else:
            self._X_cols = None

        self._y_col: Optional[str] = str(y_col) if y_col is not None else None
        self._n_classes: Optional[int] = int(n_classes) if n_classes is not None else None
        self._method = str(method)
        self._n_samples = int(n_samples)
        self._n_burnin = int(n_burnin)
        self._lr = float(lr)
        self._max_tree_depth = int(max_tree_depth)
        self._prior_scale = float(prior_scale)
        self._seed = int(seed)
        self._batch_size = batch_size
        self._n_draws = int(n_draws)
        self._output_col = str(output_col)
        self._proba_prefix = str(proba_prefix)

        self._coef_mean: Optional[np.ndarray] = None
        self._cutpoints_mean: Optional[np.ndarray] = None
        self._coef_samples: Optional[np.ndarray] = None
        self._cutpoints_samples: Optional[np.ndarray] = None
        self._n_classes_fitted: int = 0
        self._n_rows: int = 0

    @property
    def coef_mean_(self) -> Optional[np.ndarray]:
        return self._coef_mean

    @property
    def cutpoints_mean_(self) -> Optional[np.ndarray]:
        return self._cutpoints_mean

    @property
    def n_classes_(self) -> int:
        return self._n_classes_fitted

    def _resolve_cols(self, df, target=None) -> tuple[list[str], str]:
        y_c = self._y_col if self._y_col is not None else target
        if y_c is None:
            raise ValueError("OrderedProbit: y_col (or target) is required")
        if self._X_cols is not None:
            cols = list(self._X_cols)
        else:
            orig_schema = df._dataset.schema
            assert orig_schema is not None
            cols = []
            for c in df._columns:
                if c == y_c:
                    continue
                t = orig_schema.field(c).type
                if pa.types.is_integer(t) or pa.types.is_floating(t):
                    cols.append(c)
        if not cols:
            raise ValueError("OrderedProbit: X_cols is empty")
        return cols, str(y_c)

    def fit(self, df, target=None, *, memory_guard: Optional[MemoryGuard] = None):
        cols, y_c = self._resolve_cols(df, target=target)
        self._X_cols = cols
        self._y_col = y_c
        mg = memory_guard if memory_guard is not None else getattr(df, "_memory_guard", None)

        model = fit_ordered_probit(
            df,
            cols,
            y_c,
            n_classes=self._n_classes,
            method=self._method,
            n_samples=self._n_samples,
            n_burnin=self._n_burnin,
            lr=self._lr,
            max_tree_depth=self._max_tree_depth,
            prior_scale=self._prior_scale,
            seed=self._seed,
            memory_guard=mg,
            batch_size=self._batch_size,
        )
        self._coef_mean = np.asarray(model.coef_mean_, dtype=np.float64).copy()
        self._cutpoints_mean = np.asarray(model.cutpoints_mean_, dtype=np.float64).copy()
        self._coef_samples = np.asarray(model.coef_samples_, dtype=np.float64).copy()
        self._cutpoints_samples = np.asarray(model.cutpoints_samples_, dtype=np.float64).copy()
        self._n_classes_fitted = int(model.n_classes_)
        self._n_rows = int(model.n_rows_)
        self._fitted_ = True
        return self

    def _proba_np(self, X: np.ndarray, n_draws: Optional[int] = None) -> np.ndarray:
        assert self._coef_samples is not None and self._cutpoints_samples is not None
        K = self._n_classes_fitted
        n_s = len(self._coef_samples)
        draws_eff = min(int(self._n_draws if n_draws is None else n_draws), n_s)
        rng = np.random.default_rng(self._seed + 1000)
        idx = rng.choice(n_s, size=draws_eff, replace=False)
        probs = np.zeros((len(X), K), dtype=np.float64)
        for si in idx:
            eta = X @ self._coef_samples[si]
            c_full = np.concatenate(([-np.inf], self._cutpoints_samples[si], [np.inf]))
            cdf_at = _norm_cdf(c_full[None, :] - eta[:, None])
            probs += cdf_at[:, 1:] - cdf_at[:, :-1]
        probs /= float(draws_eff)
        return probs

    def predict_proba_numpy(self, X: np.ndarray, n_draws: Optional[int] = None) -> np.ndarray:
        self._ensure_ready_for("predict_proba_numpy")
        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        return self._proba_np(arr, n_draws=n_draws)

    def predict_numpy(self, X: np.ndarray, n_draws: Optional[int] = None) -> np.ndarray:
        self._ensure_ready_for("predict_numpy")
        probs = self.predict_proba_numpy(X, n_draws=n_draws)
        return np.argmax(probs, axis=1).astype(np.int64)

    def predict(self, df):
        self._ensure_ready_for("predict")
        assert (
            self._X_cols is not None
            and self._coef_samples is not None
            and self._cutpoints_samples is not None
        )
        self._ensure_input_columns(self._X_cols, df._columns, operation="predict")

        K = self._n_classes_fitted
        orig_schema = df._dataset.schema
        assert orig_schema is not None
        out_fields = [orig_schema.field(c) for c in df._columns]
        out_fields.append(pa.field(self._output_col, pa.int64(), nullable=True))
        for k in range(K):
            out_fields.append(
                pa.field(f"{self._proba_prefix}_{k}_proba", pa.float64(), nullable=True)
            )
        out_schema = pa.schema(out_fields)

        cols = self._X_cols
        mg = getattr(df, "_memory_guard", None)

        def _iter_pred():
            for b in df._iter_filtered_batches(batch_size=self._batch_size):
                if mg is not None and hasattr(mg, "check_batch"):
                    mg.check_batch(b, name="ordered_probit.predict_proba", extra_factor=3.0)
                probs_b = self._proba_np(_stack_X(b, cols))
                pred_b = np.argmax(probs_b, axis=1).astype(np.int64)
                arrays = [b.column(c) for c in df._columns]
                arrays.append(pa.array(pred_b, type=pa.int64()))
                for k in range(K):
                    arrays.append(pa.array(probs_b[:, k], type=pa.float64()))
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

        d = len(self._X_cols) if self._X_cols is not None else max(1, len(dc.schema) - 1)
        K = self._n_classes_fitted if self._n_classes_fitted > 0 else (self._n_classes or 3)
        try:
            return int(
                estimate_card_state_bytes(
                    "fit_ordered_probit",
                    dc,
                    d_override=d,
                    k=K,
                    n_samples=self._n_samples,
                )
            )
        except KeyError:
            return int(
                (self._n_samples + 1) * (d + K - 1) * 8 + 256
            )

    def state_bytes(self) -> int:
        if (
            not self._fitted_
            or self._coef_mean is None
            or self._cutpoints_mean is None
            or self._coef_samples is None
            or self._cutpoints_samples is None
        ):
            return 0
        return int(
            self._coef_mean.nbytes
            + self._cutpoints_mean.nbytes
            + self._coef_samples.nbytes
            + self._cutpoints_samples.nbytes
            + 256
        )

    def to_dict(self) -> dict:
        return {
            "X_cols": self._X_cols,
            "y_col": self._y_col,
            "n_classes": self._n_classes,
            "method": self._method,
            "n_samples": self._n_samples,
            "n_burnin": self._n_burnin,
            "lr": self._lr,
            "max_tree_depth": self._max_tree_depth,
            "prior_scale": self._prior_scale,
            "seed": self._seed,
            "batch_size": self._batch_size,
            "n_draws": self._n_draws,
            "output_col": self._output_col,
            "proba_prefix": self._proba_prefix,
            "n_classes_fitted": self._n_classes_fitted,
            "n_rows": self._n_rows,
            "coef_mean": self._coef_mean.tolist() if self._coef_mean is not None else None,
            "cutpoints_mean": (
                self._cutpoints_mean.tolist() if self._cutpoints_mean is not None else None
            ),
            "coef_samples": (
                self._coef_samples.tolist() if self._coef_samples is not None else None
            ),
            "cutpoints_samples": (
                self._cutpoints_samples.tolist()
                if self._cutpoints_samples is not None
                else None
            ),
            "fitted": bool(self._fitted_),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "OrderedProbit":
        obj = cls(
            X_cols=d.get("X_cols"),
            y_col=d.get("y_col"),
            n_classes=d.get("n_classes"),
            method=d.get("method", "sghmc"),
            n_samples=d.get("n_samples", 500),
            n_burnin=d.get("n_burnin", 3000),
            lr=d.get("lr", 0.01),
            max_tree_depth=d.get("max_tree_depth", 8),
            prior_scale=d.get("prior_scale", 1.0),
            seed=d.get("seed", 0),
            batch_size=d.get("batch_size"),
            n_draws=d.get("n_draws", 100),
            output_col=d.get("output_col", "class_pred"),
            proba_prefix=d.get("proba_prefix", "class"),
        )
        if d.get("fitted") and d.get("coef_mean") is not None:
            obj._coef_mean = np.asarray(d["coef_mean"], dtype=np.float64)
            obj._cutpoints_mean = np.asarray(d["cutpoints_mean"], dtype=np.float64)
            obj._coef_samples = np.asarray(d["coef_samples"], dtype=np.float64)
            obj._cutpoints_samples = np.asarray(d["cutpoints_samples"], dtype=np.float64)
            obj._n_classes_fitted = int(d.get("n_classes_fitted", len(obj._cutpoints_mean) + 1))
            obj._n_rows = int(d.get("n_rows", 0))
            obj._fitted_ = True
        return obj


def _register_ordered_probit():
    """Register OrderedProbit with Pipeline step registry."""
    try:
        from cadw.pipeline import register_step_type
    except Exception:
        return
    try:
        register_step_type(OrderedProbit.__name__, OrderedProbit)
    except Exception:
        pass


_register_ordered_probit()
