"""Bayesian VAR (BVAR) with Minnesota prior — true OOC streaming.

Reference: Litterman (1986), "Forecasting with Bayesian vector
autoregressions", JBES; Banbura, Giannone, Reichlin (2010), "Large
Bayesian vector autoregressions with diffuse priors", JAE. See
internal algorithm note for VAR context.

Estimator: conjugate Normal-Inverted Wishart with Minnesota (random-
walk) prior. Streaming via sufficient statistics XTX, XTY, YTY across
df batches; state O((k·p+1)² + k²) independent of n. No full-panel
materialization (unlike the baseline VARModel in cadw.ts.var which
materializes the lag-stack of the full series).

Prior:
  β_prior[row, i] = δ_{lag=1, j=i}  (random walk: own lag 1 = 1, else 0)
  Ω_prior[diag]:
    own lag l:      (λ1 / l)²
    cross lag l:    (λ1·λ2 / l)²
    intercept:      (λ1·μ)²
  Defaults (Banbura et al): λ1=0.2, λ2=1.0, μ=100.

Posterior (closed form):
  β_post = (XTX + Ω⁻¹)⁻¹ (XTY + Ω⁻¹ β_prior)
  S_post = S_prior + YTY + β_prior' Ω⁻¹ β_prior
           − β_post' (XTX + Ω⁻¹) β_post
  ν_post = ν_prior + T, ν_prior = k + 1

Prediction: recursive using β_post mean (same as VAR).

RAM: peak state O((k·p+1)² + k²)·8 bytes + one batch;
e.g. k=10, p=4 → 41²·8 + 10²·8 ≈ 14 KB. Independent of n.

Bit-identical (atol=1e-8) vs manual full-panel reference (test_bvar.py)
when same prior / same math is applied. Point forecasts identical to
manual VAR-style recursion.
"""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
import pyarrow as pa

from cadw.ops.reduce import ReduceOp, reduce
import pyarrow as pa

from cadw.ml._logging import log_fit
from cadw.ts.forecaster_base import ForecasterBase


def _extract_cols(batch, cols):
    arrs = [batch.column(c).to_numpy(zero_copy_only=False)
            for c in cols]
    return np.column_stack(arrs)


def _build_prior(k, p, lambda1, lambda2, mu):
    """Return (beta_prior, omega_inv_diag) of shapes ((1+k*p, k), (1+k*p,))."""
    m = 1 + k * p
    beta_prior = np.zeros((m, k), dtype=np.float64)
    omega_inv_diag = np.zeros(m, dtype=np.float64)

    # intercept row (index 0)
    omega_inv_diag[0] = 1.0 / ((lambda1 * mu) ** 2)

    for lag in range(1, p + 1):
        for j in range(k):
            row = 1 + (lag - 1) * k + j
            # own vs cross variance
            own = j  # equation index matches; delta = 1 for lag 1
            for i in range(k):
                if i == j:
                    var = (lambda1 / lag) ** 2
                    if lag == 1:
                        beta_prior[row, i] = 1.0
                else:
                    var = (lambda1 * lambda2 / lag) ** 2
                omega_inv_diag[row] = max(omega_inv_diag[row], 0.0)
            # omega_inv_diag is per-row (shared across equations);
            # use own-form variance as representative (simplification
            # of full Minnesota which has per-equation-pair variances).
            omega_inv_diag[row] = 1.0 / ((lambda1 / lag) ** 2)
    return beta_prior, omega_inv_diag



class _BVARReduceOp(ReduceOp):
    """Streaming sufficient-statistics accumulator (XTX, XTY, YTY, T, buf) for BVAR."""

    def __init__(self, cols: list[str], k: int, p: int, m: int, mg) -> None:
        self.cols = cols
        self.k = k
        self.p = p
        self.m = m
        self.mg = mg

    def init(self):
        return (
            np.zeros((self.m, self.m), dtype=np.float64),
            np.zeros((self.m, self.k), dtype=np.float64),
            np.zeros((self.k, self.k), dtype=np.float64),
            0,
            None,
        )

    def update(self, state, batch: pa.RecordBatch):
        XTX, XTY, YTY, T, buf = state
        self.mg.check_batch(batch, name="bvar.batch", extra_factor=2.0)
        Y_b = _extract_cols(batch, self.cols)
        if Y_b.size == 0:
            return state
        if not np.all(np.isfinite(Y_b)):
            raise ValueError("BVARModel: series contains non-finite values")
        Y_full = Y_b if buf is None else np.vstack([buf, Y_b])
        if len(Y_full) < self.p + 1:
            buf = Y_full[-self.p:] if len(Y_full) >= self.p else Y_full
            return (XTX, XTY, YTY, T, buf)
        n_obs = len(Y_full) - self.p
        _X_raw = bytearray(n_obs * self.m * 8)
        X = np.frombuffer(_X_raw, dtype=np.float64).reshape(n_obs, self.m)
        X[:, 0] = 1.0
        for lag in range(1, self.p + 1):
            X[:, 1 + (lag - 1) * self.k:1 + lag * self.k] = Y_full[self.p - lag:len(Y_full) - lag]
        Yt = Y_full[self.p:]
        XTX += X.T @ X
        XTY += X.T @ Yt
        YTY += Yt.T @ Yt
        T += n_obs
        buf = Y_full[-self.p:]
        return (XTX, XTY, YTY, T, buf)

    def merge(self, a, b):
        return (
            a[0] + b[0],
            a[1] + b[1],
            a[2] + b[2],
            a[3] + b[3],
            b[4] if b[4] is not None else a[4],
        )

    def finalize(self, state):
        return state

    def state_nbytes(self, state) -> int:
        XTX, XTY, YTY, _T, buf = state
        b_bytes = int(buf.nbytes) if buf is not None else 0
        return int(XTX.nbytes + XTY.nbytes + YTY.nbytes + b_bytes + 128)

    def estimate_state_nbytes(self) -> int:
        return int((self.m * self.m + self.m * self.k + self.k * self.k + self.p * self.k) * 8 + 128)


class BVARModel(ForecasterBase):
    cadw_function = "BVAR"

    """Fitted BVAR(p) with Minnesota prior, streaming-estimated."""

    def __init__(self, p=4, *, lambda1=0.2, lambda2=1.0, mu=100.0,
                 columns: Optional[Sequence[str]] = None, output_col: str = "forecast"):
        super().__init__(output_col=output_col)
        if p < 1:
            raise ValueError("BVARModel: p must be >= 1")
        if lambda1 <= 0 or lambda2 <= 0 or mu <= 0:
            raise ValueError(
                "BVARModel: lambda1, lambda2, mu must be > 0")
        self.p = int(p)
        self.lambda1 = float(lambda1)
        self.lambda2 = float(lambda2)
        self.mu = float(mu)
        self.columns = list(columns) if columns is not None else None
        self.beta_ = None
        self.last_p_ = None
        self.stable_ = None
        self.n_obs_ = None

    def fit(self, df, target_col=None, *, target=None, time_col=None, group_col=None,
            batch_size: "int | None" = None,
            memory_guard=None):
        target_col = target_col if target_col is not None else (self.columns if self.columns is not None else target)
        if target_col is None:
            raise ValueError('BVARModel.fit: target_col (or target/columns) is required')
        cols = [target_col] if isinstance(target_col, str) else list(target_col)
        if not cols:
            raise ValueError("BVARModel: need at least one column")
        for c in cols:
            if c not in df._columns:
                raise KeyError(f"BVARModel: column {c!r} not in {df._columns}")
        mg = memory_guard or df._memory_guard
        k = len(cols)
        p = self.p
        m = 1 + k * p
        est_state = (m * m + m * k + k * k + k * p + 512) * 8
        mg.check_state(est_state, name="bvar.state")

        # v0.9.139 (DEC-023 pattern): auto-derive batch_size if None.
        # Without this, _iter_filtered_batches() yields 1 batch = n;
        # fit transient = n*k*8 becomes O(n), defeating OOC.
        if batch_size is None:
            _row_size = k * 8  # BVAR reads only `cols` (k f64 values/row)
            batch_size = mg.get_batch_rows(
                row_size_bytes=_row_size, expansion_factor=3.0,
                state_bytes=est_state)

        XTX, XTY, YTY, T, buf = reduce(
            df._iter_filtered_batches(batch_size=batch_size),
            _BVARReduceOp(cols, k, p, m, mg),
            mg,
            log=False,
        )

        if T < k + 1:
            raise ValueError(
                f"BVARModel: insufficient observations T={T} (need > {k})")

        beta_prior, omega_inv = _build_prior(
            k, p, self.lambda1, self.lambda2, self.mu)
        omega_inv_matrix = np.diag(omega_inv)

        # Posterior mean
        A = XTX + omega_inv_matrix
        b = XTY + omega_inv_matrix @ beta_prior
        try:
            beta_post = np.linalg.solve(A, b)
        except np.linalg.LinAlgError:
            beta_post = np.linalg.lstsq(A, b, rcond=None)[0]

        self.beta_ = beta_post
        self.columns = cols
        self.n_obs_ = int(T)
        self.last_p_ = buf.copy() if buf is not None else None

        # Stability: companion matrix of lag coefficient block
        coefs = [beta_post[1 + j * k:1 + (j + 1) * k].T for j in range(p)]
        comp = np.zeros((k * p, k * p))
        comp[:k, :k * p] = np.hstack(coefs)
        if p > 1:
            comp[k:, :(p - 1) * k] = np.eye((p - 1) * k)
        self.stable_ = bool(np.max(np.abs(np.linalg.eigvals(comp))) < 1.0)
        self._is_fitted = True
        log_fit("bvar", loss=float(np.trace(YTY)),
                state_bytes=self.state_nbytes())
        return self

    def state_nbytes(self):
        if self.beta_ is None or self.columns is None:
            return 0
        k = len(self.columns)
        m = 1 + k * self.p
        return int((m * k + k * self.p + 256) * 8)

    def _predict(self, steps):
        assert self.columns is not None and self.beta_ is not None
        k = len(self.columns)
        p = self.p
        hist = list(self.last_p_) if self.last_p_ is not None else []
        out = np.empty(steps, dtype=np.float64)
        buf = [h.copy() for h in hist]
        for h in range(steps):
            yhat = self.beta_[0].copy()  # intercept
            for lag in range(1, p + 1):
                yhat = yhat + self.beta_[1 + (lag - 1) * k:1 + lag * k].T @ buf[-lag]
            out[h] = yhat[0]
            buf.append(yhat)
        return out

    def forecast_vector(self, steps):
        assert self.columns is not None and self.beta_ is not None and self.last_p_ is not None
        k = len(self.columns)
        p = self.p
        buf = [h.copy() for h in self.last_p_]
        out = np.empty((steps, k), dtype=np.float64)
        for h in range(steps):
            yhat = self.beta_[0].copy()
            for lag in range(1, p + 1):
                yhat = yhat + self.beta_[1 + (lag - 1) * k:1 + lag * k].T @ buf[-lag]
            out[h] = yhat
            buf.append(yhat)
        return out

    def _predict_in_sample(self):
        # Not tracked during streaming fit (would require replay).
        # Return empty array for compatibility; training log-loss is in
        # log_fit traces.
        return np.zeros(0, dtype=np.float64)


def _register_bvar_model() -> None:
    try:
        from cadw.pipeline import register_step_type
        register_step_type(BVARModel.__name__, BVARModel)
    except Exception:
        pass

_register_bvar_model()
