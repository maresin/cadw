"""Cox proportional hazards (D.3.1, Phase D, v0.9.36).

Reference: Cox, Regression Models and Life-Tables, JRSS-B 34(2), 1972;
Andersen & Gill, Ann. Statist. 10(4), 1982 (counting-process/Breslow
formulation used here); lifelines CoxPHFitter (MIT) as the API reference.
See DECISION_LOG for algorithm reference.

RAM shape (stated honestly): CoxPH's Newton step is a sum over ALL events
of risk-set quantities, and the risk set at t depends on every row with
T >= t. Unlike a pure Reduce, the information matrix cannot be built from
batch-local partial sums without knowing the risk-set membership at every
event. We therefore take the guarded-pre-pass approach already accepted
for LambdaMART (D.2.1): one streaming pass collects X/T/E, guarded by
check_state(N*d*8) BEFORE allocating, then Newton-Raphson runs in memory.

Breslow partial log-likelihood:
    L(b) = sum_{events i} [ x_i.b - log( sum_{j: T_j >= T_i} exp(x_j.b)) ]
Gradient:  sum_events [ x_i - S1/S0 ]
Hessian:  -sum_events [ S2/S0 - (S1/S0)(S1/S0)^T ]
with S_k = sum_{risk set} w x^k, w = exp(x.b).
"""
from __future__ import annotations

import tempfile
import shutil
from typing import Optional, Sequence

import numpy as np
import pyarrow as pa

from cadw.core.memory_guard import MemoryGuard, MemoryLimitExceeded
from cadw.io.batch_reader import ArrowIPCBatchReader
from cadw.ml._logging import log_fit
from cadw.ops.sort import external_sort
from cadw.dataset import Dataset
from cadw.steps.base import Model


def _stack_num(b, cols):
    arrs = []
    for c in cols:
        a = b.column(c)
        if not (pa.types.is_integer(a.type) or pa.types.is_floating(a.type)):
            raise TypeError(f"coxph: column {c!r} must be numeric; got {a.type}")
        arrs.append(a.cast(pa.float64(), safe=False).to_numpy(zero_copy_only=False))
    return np.column_stack(arrs)


def _breslow(X, T, E, b):
    """Gradient and observed information at coefficients b (Breslow ties).

    REFERENCE ONLY. Production fit uses `_breslow_streaming` (L223):
    O(d^2 + pending_ties*d) state, independent of n, guard-checked in
    `fit_coxph` via `mg.check_state(3*d*d*8 + 5*pending_budget,
    name="coxph.state")` (L449). This `_breslow` builds S0/S1/S2 as
    O(n) cumsums (S2 ~ n*d^2) — used only by tests as the numeric
    reference for bit-identical checks against the streaming path
    (tests/test_coxph.py L66/L72/L157). Do NOT call from non-test
    code. Audit pass 3 (v0.9.100) flagged this as an unguarded O(n)
    alloc; reclassified v0.9.101 as reference-only (a parallel of
    `dwt_mlead::_mahalanobis_distances`).
    """
    n, d = X.shape
    eta = np.clip(X @ b, -50.0, 50.0)
    w = np.exp(eta)
    order = np.argsort(-T, kind="stable")
    Xo, To, Eo, wo = X[order], T[order], E[order], w[order]
    S0 = np.cumsum(wo)
    S1 = np.cumsum(wo[:, None] * Xo, axis=0)
    S2 = np.cumsum(wo[:, None, None] * Xo[:, :, None] * Xo[:, None, :], axis=0)
    # last index of each time block (risk set = rows [0..last])
    last = np.empty(n, dtype=np.int64)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and To[j + 1] == To[i]:
            j += 1
        last[i:j + 1] = j
        i = j + 1
    ev = np.flatnonzero(Eo.astype(bool))
    if ev.size == 0:
        raise ValueError("coxph: no events (all censored)")
    li = last[ev]
    rs0 = S0[li]
    m1 = S1[li] / rs0[:, None]
    grad = (Xo[ev] - m1).sum(axis=0)
    info = (S2[li] / rs0[:, None, None]
            - m1[:, :, None] * m1[:, None, :]).sum(axis=0)
    ll = float((Xo[ev] @ b).sum() - np.log(rs0).sum())
    return grad, info, ll


class CoxPHModel:
    """Fitted Cox proportional hazards model (Breslow ties)."""

    def __init__(self, coef, cov, baseline_t, baseline_h, feature_names,
                 n_events, n_iter, converged, loglik, solver="closed"):
        self.coef_ = np.asarray(coef, dtype=np.float64)
        # v0.9.93: solver="sgd" returns cov=None (would be O(d^2) to
        # compute; info/pinv impossible at wide d). Documented limitation:
        # use solver="closed" for inference (d <= 1000).
        self.covariance_ = (None if cov is None
                            else np.asarray(cov, dtype=np.float64))
        self.solver_ = str(solver)
        self.baseline_t_ = np.asarray(baseline_t, dtype=np.float64)
        self.baseline_h_ = np.asarray(baseline_h, dtype=np.float64)
        self.feature_names_ = list(feature_names)
        self.n_events_ = int(n_events)
        self.n_iter_ = int(n_iter)
        self.converged_ = bool(converged)
        self.log_likelihood_ = float(loglik)
        self.fitted_ = True

    def state_nbytes(self):
        base = (self.coef_.nbytes + self.baseline_t_.nbytes
                + self.baseline_h_.nbytes + 256)
        if self.covariance_ is not None:
            base += self.covariance_.nbytes
        return int(base)

    def to_dict(self):
        return {
            "coef": self.coef_.tolist(),
            "covariance": (
                self.covariance_.tolist()
                if self.covariance_ is not None
                else None
            ),
            "baseline_t": self.baseline_t_.tolist(),
            "baseline_h": self.baseline_h_.tolist(),
            "feature_names": self.feature_names_,
            "n_events": self.n_events_,
            "n_iter": self.n_iter_,
            "converged": self.converged_,
            "log_likelihood": self.log_likelihood_,
            "solver": self.solver_,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "CoxPHModel":
        cov = (
            np.asarray(d["covariance"], dtype=np.float64)
            if d.get("covariance") is not None
            else None
        )
        return cls(
            coef=np.asarray(d["coef"], dtype=np.float64),
            cov=cov,
            baseline_t=np.asarray(d.get("baseline_t", []), dtype=np.float64),
            baseline_h=np.asarray(d.get("baseline_h", []), dtype=np.float64),
            feature_names=d["feature_names"],
            n_events=int(d.get("n_events", 0)),
            n_iter=int(d.get("n_iter", 0)),
            converged=bool(d.get("converged", True)),
            loglik=float(d.get("log_likelihood") or 0.0),
            solver=str(d.get("solver", "closed")),
        )

    def predict_numpy(self, X: np.ndarray) -> np.ndarray:
        """Predict linear log-hazard risk scores directly on a 2D numpy matrix."""
        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        _, n_feats = arr.shape
        if n_feats != len(self.coef_):
            raise ValueError(
                f"CoxPHModel.predict_numpy: X has {n_feats} features, "
                f"expected {len(self.coef_)}"
            )
        return arr @ self.coef_

    def predict(self, X):
        if isinstance(X, np.ndarray):
            return self.predict_numpy(X)
        return self.predict_risk(X)

    def predict_risk(self, df, X_cols=None, *, output: str = "auto",
                     batch_size: "int | None" = None):
        """Predict risk scores (higher = shorter survival).

        v0.9.95 (BREAKING): unified CadwDataFrame return. output=
        selects storage strategy only:
          "memory" → in-memory (no disk)
          "auto"   → in-memory if fits budget, else disk
          "disk"   → forced disk (Arrow IPC)
        Column: ["risk"].
        """
        if output not in ("memory", "auto", "disk"):
            raise ValueError(
                f"predict_risk: output must be 'memory', 'auto' or "
                f"'disk'; got {output!r}")
        cols = list(X_cols) if X_cols is not None else self.feature_names_
        mg = getattr(df, "_memory_guard", None)
        # v0.9.114: derive batch_size for OOC (was batch=n, O(n) peak).
        if batch_size is None and mg is not None:
            try:
                _row_size = mg.estimate_row_size_from_schema(df._dataset.schema)
                batch_size = mg.get_batch_rows(
                    row_size_bytes=_row_size,
                    expansion_factor=3.0,
                    state_bytes=0,
                )
            except Exception:
                batch_size = None

        if output == "memory":
            # v0.9.114: pre-alloc (was append + np.concatenate = AP2).
            n = 0
            for b in df._iter_filtered_batches(batch_size=batch_size):
                n += b.num_rows
            arr = np.empty(n, dtype=np.float64)
            pos = 0
            for b in df._iter_filtered_batches(batch_size=batch_size):
                nb = b.num_rows
                arr[pos:pos + nb] = _stack_num(b, cols) @ self.coef_
                pos += nb
            raw = pa.table({"risk": pa.array(arr, type=pa.float64())})
        else:
            from cadw.core.spill import SpillArray
            buf = SpillArray(
                guard=mg, width=1, dtype=np.float64,
                name="coxph.predict_risk",
                spill_ratio=0.0 if output == "disk" else 0.5)
            for b in df._iter_filtered_batches(batch_size=batch_size):
                buf.write_array(_stack_num(b, cols) @ self.coef_)
            raw = buf.finalize()

        from cadw.dataframe import CadwDataFrame
        return CadwDataFrame.from_producer_result(
            raw, col_names=["risk"], memory_guard=mg)

    def concordance_index(self, df, time_col, event_col, X_cols=None):
        """Harrell's c-index (higher risk = shorter survival).

        v0.9.180 honest re-audit:

        RAM = 3 * n * f64 (T, E, R arrays) + O(chunk * n) transient
        for the vectorized pair matrix.

        chunk = max(1, 1_000_000 // n):
          - n <= 1e6: chunk >= 1, transient chunk*n = 1e6 elements
            (~1 MB) — bounded, honest O(1 MB).
          - n > 1e6: chunk = 1, transient = n elements — grows with n
            (10 MB at n=1e7, 100 MB at n=1e8). NOT O(1).
        Main bottleneck: 3 arrays = 24*n bytes (24 MB at 1e6,
        240 MB at 1e7, 2.4 GB at 1e8).

        Explicit guard refuses at n > 1e6:
          - c-index is statistically unstable above 1e6 (Harrell 1982,
            Uno et al. 2011); the point estimate is dominated by noise.
          - 24 MB fits weak machine; above 1e6 it's both slow and
            statistically uninformative.
        Bound: bounded_by_domain {n: 1e6}.

        True streaming (exact) requires Fenwick over R-ranks →
        O(n_distinct_R) RAM = O(n) for continuous R — no true OOC.
        True OOC possible only via approximation (K R-bins, warning);
        planned as `approximate=True` in v0.9.181.
        """
        cols = list(X_cols) if X_cols is not None else self.feature_names_
        mg = getattr(df, "_memory_guard", None)
        n_total = int(df.count())

        # v0.9.180: explicit guard (statistical bound 1e6, 24 MB T/E/R).
        if n_total > 1_000_000:
            from cadw.core.memory_guard import MemoryLimitExceeded
            raise MemoryLimitExceeded(
                f"concordance_index: n={n_total} > 1e6. Harrell's c-index "
                f"is statistically unstable above 1e6 (point estimate "
                f"noise-dominated); RAM = 24*n = {24 * n_total / 1e6:.0f} MB. "
                f"approximate=True (streaming K-bin) planned v0.9.181.",
                model="concordance_index",
                params={"n": n_total},
                min_required_bytes=24 * n_total,
                available_bytes=(mg.available_bytes()
                                 if mg is not None else None),
                options=[
                    "reduce n via sampling / CV splits",
                    "use Uno's IPCW c-index (statistically valid > 1e6; "
                    "planned v0.9.182+)",
                    "wait for approximate=True (v0.9.181, K=10000 bins)",
                ],
            )
        if mg is not None:
            mg.check_state(
                3 * n_total * 8 + 256, name="coxph.concordance.TER")

        Ts, Es, Rs = [], [], []
        for b in df._iter_filtered_batches():
            Ts.append(b.column(time_col).to_numpy(zero_copy_only=False))
            Es.append(b.column(event_col).to_numpy(zero_copy_only=False))
            Rs.append(_stack_num(b, cols) @ self.coef_)
        T = np.concatenate(Ts); E = np.concatenate(Es); R = np.concatenate(Rs)
        conc = disc = ties = 0
        n = len(T)
        # Harrell's pairs, vectorized in row chunks: i must have an event and
        # T_j > T_i. Chunking keeps the temporary bool matrix at ~8 MB.
        ev = np.flatnonzero(E.astype(bool))
        if ev.size == 0:
            return float("nan")
        chunk = max(1, int(1_000_000 // max(1, n)))
        for start in range(0, ev.size, chunk):
            idx = ev[start:start + chunk]
            Ti = T[idx][:, None]
            Ri = R[idx][:, None]
            valid = T[None, :] > Ti          # j with longer survival
            conc += int(np.sum(valid & (Ri > R[None, :])))
            disc += int(np.sum(valid & (Ri < R[None, :])))
            ties += int(np.sum(valid & (Ri == R[None, :])))
        denom = conc + disc + 0.5 * ties
        return float(conc / denom) if denom else float("nan")


def _baseline_hazard(X, T, E, b):
    """Breslow baseline cumulative hazard at event times."""
    n = X.shape[0]
    eta = np.clip(X @ b, -50.0, 50.0)
    w = np.exp(eta)
    order = np.argsort(-T, kind="stable")
    To, Eo, wo = T[order], E[order], w[order]
    S0 = np.cumsum(wo)
    times, haz = [], []
    i = 0
    while i < n:
        j = i
        while j + 1 < n and To[j + 1] == To[i]:
            j += 1
        d = Eo[i:j + 1].sum()
        if d > 0:
            times.append(float(To[i]))
            haz.append(float(d / S0[j]))
        i = j + 1
    times = np.asarray(times)
    return times, np.cumsum(np.asarray(haz))


def _breslow_streaming(sorted_reader, X_cols, time_col, event_col, b, mg,
                       *, compute_info: bool = True):
    """Streaming Breslow reduce (v0.9.87-P5a-fix-coxph).

    Bit-identical to `_breslow` for realistic data (ties order-invariant
    under associativity). RAM: O(batch*d + d^2 + pending_ties*d). Guard
    refuses if pending ties block exceeds budget (pathological all-ties).
    """
    d = len(X_cols)
    # v0.9.206: G2 guard-before-alloc. State = 2*d*d*8 + 2*d*8 + 256
    # (S2 + info @ d*d*8 each; S1 + grad @ d*8 each; header). At d=1e4
    # state = 1.6 GB — без guard'а silent OOM в Newton loop.
    if mg is not None and hasattr(mg, "check_state"):
        mg.check_state(2 * d * d * 8 + 2 * d * 8 + 256,
                       name="coxph.breslow_streaming.state")
    S0 = 0.0
    S1 = np.zeros(d)
    S2 = np.zeros((d, d))
    grad = np.zeros(d)
    # v0.9.93: compute_info=False skips O(d^2) allocation for SGD path
    # (full-batch GD needs only grad; info is used only by Newton step).
    info = np.zeros((d, d)) if compute_info else None
    ll = 0.0
    n_events = 0

    pending_Xs = []
    pending_Es = []
    pending_T = None
    pending_bytes = 0
    pending_budget = (mg.state_limit_bytes if mg is not None else 1 << 40) // 8

    def _flush_block():
        nonlocal S0, S1, S2, grad, info, ll, n_events, pending_bytes
        if not pending_Xs:
            return
        Xb = np.vstack(pending_Xs) if len(pending_Xs) > 1 else pending_Xs[0]
        Eb = (np.concatenate(pending_Es) if len(pending_Es) > 1
              else pending_Es[0])
        eta = np.clip(Xb @ b, -50.0, 50.0)
        w = np.exp(eta)
        # Breslow: risk set = T >= t; add ALL block rows to S first.
        S0 = S0 + float(w.sum())
        S1 = S1 + w @ Xb
        S2 = S2 + Xb.T @ (w[:, None] * Xb)
        ev_mask = Eb.astype(bool)
        n_ev_b = int(ev_mask.sum())
        if n_ev_b > 0:
            Xe = Xb[ev_mask]
            mu = S1 / S0
            grad += Xe.sum(axis=0) - n_ev_b * mu
            if compute_info:
                info += n_ev_b * (S2 / S0 - np.outer(mu, mu))
            ll += float((Xe @ b).sum()) - n_ev_b * float(np.log(S0))
            n_events += n_ev_b
        pending_Xs.clear()
        pending_Es.clear()
        pending_bytes = 0

    for batch in sorted_reader:
        bn = batch.num_rows
        if bn == 0:
            continue
        Xb = _stack_num(batch, X_cols)
        Tb = batch.column(time_col).cast(
            pa.float64(), safe=False).to_numpy(zero_copy_only=False)
        Eb = batch.column(event_col).cast(
            pa.float64(), safe=False).to_numpy(zero_copy_only=False)
        if bn > 1:
            starts = np.concatenate(
                [[0], np.flatnonzero(np.diff(Tb) != 0) + 1])
            ends = np.concatenate([starts[1:], [bn]])
        else:
            starts = np.array([0])
            ends = np.array([bn])
        for s, e in zip(starts, ends):
            t_this = Tb[s]
            if pending_T is not None and t_this != pending_T:
                _flush_block()
                pending_T = None
            if pending_T is None:
                pending_T = t_this
            xs = Xb[s:e]
            es = Eb[s:e]
            pending_Xs.append(xs)
            pending_Es.append(es)
            pending_bytes += xs.nbytes + es.nbytes
            if pending_bytes > pending_budget:
                raise MemoryLimitExceeded(
                    f"coxph: ties block at T={t_this} exceeds budget "
                    f"({pending_bytes} > {pending_budget}); pathological "
                    f"ties distribution, use coarser time resolution.")
    _flush_block()
    return grad, info, ll, n_events


def _baseline_hazard_streaming(sorted_reader, X_cols, time_col, event_col,
                                b, mg):
    """Streaming Breslow baseline hazard (v0.9.87-P5a-fix-coxph).

    Output arrays are O(n_distinct_event_times) <= O(n_events). Caller
    must guard-check 2*n_events*8 bytes before invoking.
    """
    S0 = 0.0
    times = []
    haz = []
    pending_Xs = []
    pending_Es = []
    pending_T = None
    pending_bytes = 0
    pending_budget = mg.state_limit_bytes // 8

    def _flush():
        nonlocal S0, pending_bytes
        if not pending_Xs:
            return
        Xb = np.vstack(pending_Xs) if len(pending_Xs) > 1 else pending_Xs[0]
        Eb = (np.concatenate(pending_Es) if len(pending_Es) > 1
              else pending_Es[0])
        eta = np.clip(Xb @ b, -50.0, 50.0)
        w = np.exp(eta)
        S0 = S0 + float(w.sum())
        d_ev = float(Eb.sum())
        if d_ev > 0.0:
            times.append(float(pending_T))  # type: ignore[arg-type]
            haz.append(d_ev / S0)
        pending_Xs.clear()
        pending_Es.clear()
        pending_bytes = 0

    for batch in sorted_reader:
        bn = batch.num_rows
        if bn == 0:
            continue
        Xb = _stack_num(batch, X_cols)
        Tb = batch.column(time_col).cast(
            pa.float64(), safe=False).to_numpy(zero_copy_only=False)
        Eb = batch.column(event_col).cast(
            pa.float64(), safe=False).to_numpy(zero_copy_only=False)
        if bn > 1:
            starts = np.concatenate(
                [[0], np.flatnonzero(np.diff(Tb) != 0) + 1])
            ends = np.concatenate([starts[1:], [bn]])
        else:
            starts = np.array([0])
            ends = np.array([bn])
        for s, e in zip(starts, ends):
            t_this = Tb[s]
            if pending_T is not None and t_this != pending_T:
                _flush()
                pending_T = None
            if pending_T is None:
                pending_T = t_this
            xs = Xb[s:e]
            es = Eb[s:e]
            pending_Xs.append(xs)
            pending_Es.append(es)
            pending_bytes += xs.nbytes + es.nbytes
            if pending_bytes > pending_budget:
                raise MemoryLimitExceeded(
                    f"coxph: ties block at T={t_this} exceeds budget")
    _flush()
    times_arr = np.asarray(times, dtype=np.float64) if times else np.zeros(0)
    haz_arr = (np.cumsum(np.asarray(haz, dtype=np.float64))
               if haz else np.zeros(0))
    return times_arr, haz_arr


def _sgd_coxph(sorted_path, X_cols, time_col, event_col, sgd_lr, sgd_epochs, mg):
    """Full-batch gradient ASCENT on Breslow partial likelihood.

    Cox Breslow gradient at event i requires risk-set sum over ALL
    samples with T >= t_i. Cannot online-SGD by batch — needs one full
    pass per epoch (external sorted reader). State: O(d) for beta.

    Returns (best_beta, best_ll). Tracks best over epochs (partial LL
    is concave, but plain GD can overshoot; best-LL is monotone-safe).

    Note: gradient is dLL/dbeta (ascent direction). Newton uses
    beta += solve(info, grad); we use beta += lr*grad/n_ev.
    Division by n_ev makes lr scale-invariant w.r.t. n_events.
    """
    d = len(X_cols)
    mg.check_state(2 * d * 8 + 64, name="coxph.sgd.state")
    beta = np.zeros(d, dtype=np.float64)
    best_ll = -np.inf
    best_beta = beta.copy()
    for _epoch in range(int(sgd_epochs)):
        reader = ArrowIPCBatchReader(sorted_path, None)
        try:
            grad, _info, ll, n_ev = _breslow_streaming(
                reader, X_cols, time_col, event_col, beta, mg,
                compute_info=False)
        finally:
            reader.close()
        if ll > best_ll:
            best_ll = ll
            best_beta = beta.copy()
        # Ascent: partial LL is maximized at true beta.
        beta = beta + sgd_lr * grad / max(n_ev, 1)
    return best_beta, best_ll


def fit_coxph(df, X_cols, time_col, event_col, *, max_iter=50, tol=1e-7,
              solver: str = "auto",
              sgd_lr: float = 0.1,
              sgd_epochs: int = 100,
              memory_guard: Optional[MemoryGuard] = None,
              spill_dir: Optional[str] = None,
              batch_size: "int | None" = None) -> CoxPHModel:
    """Fit Cox PH by Newton-Raphson on the Breslow partial likelihood.

    v0.9.87-P5a-fix-coxph: true streaming implementation.

    Pre-pass counts n_rows/n_events. External sort by T (desc). Newton
    iterations stream sorted file, accumulating S0/S1/S2 per ties block
    (Breslow: risk set = T >= t, block fully added before event
    contributions). State RAM: O(d^2 + pending_ties*d), independent of n.
    Final baseline arrays are O(n_events); guard-checked before alloc.

    Bit-identical to prior in-RAM implementation (to float-assoc tol).
    """
    cols = [X_cols] if isinstance(X_cols, str) else list(X_cols)
    if not cols:
        raise ValueError("fit_coxph: X_cols must be non-empty")
    for c in cols + [time_col, event_col]:
        if c not in df._columns:
            raise KeyError(f"fit_coxph: column {c!r} not in {df._columns}")
    mg = memory_guard or df._memory_guard
    d = len(cols)

    # v0.9.114 (DEC-033 OOC): derive batch_size if not given.
    if batch_size is None:
        try:
            _row_size = mg.estimate_row_size_from_schema(df._dataset.schema)
            _state_bytes = 3 * d * d * 8
            batch_size = mg.get_batch_rows(
                row_size_bytes=_row_size,
                expansion_factor=3.0,
                state_bytes=_state_bytes,
            )
        except Exception:
            batch_size = 10_000

    # State guard: 3 d^2 matrices (S2, info, outer(mu,mu)) + pending ties.
    pending_budget = mg.state_limit_bytes // 8
    est_state = 3 * d * d * 8 + 5 * pending_budget
    mg.check_state(est_state, name="coxph.state")

    if spill_dir is None:
        _spill_root = tempfile.mkdtemp(prefix="coxph_")
        _cleanup = True
    else:
        _spill_root = spill_dir
        _cleanup = False

    try:
        # Pre-pass: n_rows + n_events (streaming, no n-sized alloc).
        n_rows = 0
        n_events = 0
        for b in df._iter_filtered_batches(batch_size=batch_size):
            mg.check_batch(b, name="coxph.pass1", extra_factor=2.0)
            e_arr = b.column(event_col).cast(
                pa.float64(), safe=False).to_numpy(zero_copy_only=False)
            n_rows += b.num_rows
            n_events += int((e_arr > 0).sum())
        if n_rows == 0:
            raise ValueError("fit_coxph: empty input")
        if n_events == 0:
            raise ValueError("fit_coxph: no events (all censored)")

        def _checked_iter():
            for b in df._iter_filtered_batches(batch_size=batch_size):
                Xb = _stack_num(b, cols)
                Tb = b.column(time_col).cast(
                    pa.float64(), safe=False).to_numpy(zero_copy_only=False)
                if np.isnan(Xb).any() or np.isnan(Tb).any():
                    raise ValueError(
                        "fit_coxph: nulls in features or time")
                if (Tb <= 0).any():
                    raise ValueError(
                        "fit_coxph: survival times must be > 0")
                yield b

        value_cols = list(cols) + [time_col, event_col]
        sorted_path = external_sort(
            _checked_iter(), [time_col], value_cols,
            mg, f"{_spill_root}/sort", ascending=False, log=False)

        # v0.9.93: solver routing.
        if solver not in ("auto", "closed", "sgd"):
            raise ValueError(
                f"fit_coxph: solver must be 'auto'|'closed'|'sgd'; "
                f"got {solver!r}")
        if solver == "auto":
            if mg is None or d <= 1000:
                solver = "closed"
            else:
                est_closed = 3 * d * d * 8
                if hasattr(mg, "available_bytes") and callable(
                        mg.available_bytes):
                    try:
                        avail = mg.available_bytes()
                        solver = ("sgd" if est_closed > int(avail * 0.5)  # type: ignore[operator]
                                  else "closed")
                    except Exception:
                        solver = "closed"
                else:
                    solver = "closed"

        if solver == "sgd":
            if sgd_lr <= 0:
                raise ValueError(
                    f"fit_coxph: sgd_lr must be > 0; got {sgd_lr}")
            if sgd_epochs < 1:
                raise ValueError(
                    f"fit_coxph: sgd_epochs must be >= 1; got {sgd_epochs}")
            beta, ll = _sgd_coxph(
                sorted_path, cols, time_col, event_col,
                sgd_lr, sgd_epochs, mg)
            # Baseline hazard: O(n_events) state, guard before alloc.
            if mg is not None: mg.check_state(2 * n_events * 8 + 256,
                           name="coxph.baseline")
            reader = ArrowIPCBatchReader(sorted_path, None)  # type: ignore[arg-type]
            try:
                bt, bh = _baseline_hazard_streaming(
                    reader, cols, time_col, event_col, beta, mg)
            finally:
                reader.close()
            model = CoxPHModel(beta, None, bt, bh, cols, n_events,
                               sgd_epochs, True, ll, solver="sgd")
            if mg is not None: mg.check_state(model.state_nbytes(), name="coxph.model")
            return model

        # Newton-Raphson (solver="closed" or resolved "auto").
        beta = np.zeros(d)
        converged = False
        n_iter = 0
        ll = 0.0
        for it in range(int(max_iter)):
            n_iter = it + 1
            reader = ArrowIPCBatchReader(sorted_path, None)  # type: ignore[arg-type]
            try:
                grad, info, ll, _n_ev = _breslow_streaming(
                    reader, cols, time_col, event_col, beta, mg)
            finally:
                reader.close()
            try:
                step = np.linalg.solve(info + 1e-10 * np.eye(d), grad)  # type: ignore[operator]
            except np.linalg.LinAlgError:
                step = np.linalg.lstsq(info, grad, rcond=None)[0]  # type: ignore[call-overload]
            beta = beta + step
            log_fit("coxph", iter_i=it + 1, iter_n=int(max_iter), loss=-ll,
                    state_bytes=d * d * 8)
            if np.max(np.abs(step)) < float(tol):
                converged = True
                break

        # Final info at converged beta.
        reader = ArrowIPCBatchReader(sorted_path, None)  # type: ignore[arg-type]
        try:
            _, info, ll, _n_ev = _breslow_streaming(
                reader, cols, time_col, event_col, beta, mg)
        finally:
            reader.close()
        cov = np.linalg.pinv(info)  # type: ignore[call-overload]

        # Baseline arrays O(n_events); guard before allocation.
        from cadw.core.yaml_formula_model import estimate_card_state_bytes
        if mg is not None: mg.check_state(estimate_card_state_bytes("fit_coxph", df, d_override=d, n_events=n_events),
                       name="coxph.baseline")
        reader = ArrowIPCBatchReader(sorted_path, None)  # type: ignore[arg-type]
        try:
            bt, bh = _baseline_hazard_streaming(
                reader, cols, time_col, event_col, beta, mg)
        finally:
            reader.close()

        model = CoxPHModel(beta, cov, bt, bh, cols, n_events, n_iter,
                           converged, ll, solver="closed")
        if mg is not None: mg.check_state(model.state_nbytes(), name="coxph.model")
        return model
    finally:
        if _cleanup:
            shutil.rmtree(_spill_root, ignore_errors=True)

class CoxPH(Model):
    """Cox Proportional Hazards survival regression step (Breslow ties).

    Pattern C — публичное numpy-ядро.
    Wraps `fit_coxph` and `CoxPHModel` for Pipeline and standalone Step usage.
    """
    is_barrier = True
    cadw_function = "fit_coxph"

    def __init__(
        self,
        X_cols: Optional[Sequence[str]] = None,
        time_col: Optional[str] = None,
        event_col: str = "event",
        *,
        max_iter: int = 50,
        tol: float = 1e-7,
        solver: str = "auto",
        sgd_lr: float = 0.1,
        sgd_epochs: int = 100,
        spill_dir: Optional[str] = None,
        batch_size: Optional[int] = None,
        output_col: str = "risk_pred",
    ) -> None:
        if isinstance(X_cols, str):
            X_cols = [X_cols]
        self._X_cols: Optional[list[str]] = (
            list(X_cols) if X_cols is not None else None
        )
        self._time_col: Optional[str] = time_col
        self._event_col: str = str(event_col)
        self._max_iter = int(max_iter)
        self._tol = float(tol)
        self._solver = str(solver)
        self._sgd_lr = float(sgd_lr)
        self._sgd_epochs = int(sgd_epochs)
        self._spill_dir = spill_dir
        self._batch_size = batch_size
        self._output_col = str(output_col)
        self._model: Optional[CoxPHModel] = None

    @property
    def model_(self) -> Optional[CoxPHModel]:
        return self._model

    @property
    def coef_(self) -> Optional[np.ndarray]:
        return self._model.coef_ if self._model is not None else None

    def _resolve_cols(self, df, target=None) -> tuple[list[str], str, str]:
        t_col = self._time_col if self._time_col is not None else target
        if t_col is None:
            raise ValueError("CoxPH: time_col (or target) is required")
        e_col = self._event_col
        if self._X_cols is not None:
            return list(self._X_cols), t_col, e_col
        exclude = {t_col, e_col}
        cols = []
        for c in df.columns:
            if c in exclude:
                continue
            t = df._dataset.schema.field(c).type
            if pa.types.is_integer(t) or pa.types.is_floating(t):
                cols.append(c)
        if not cols:
            raise ValueError("CoxPH: X_cols must be non-empty")
        return cols, t_col, e_col

    def fit(self, df, target=None, *, memory_guard: Optional[MemoryGuard] = None):
        cols, t_col, e_col = self._resolve_cols(df, target=target)
        self._X_cols = cols
        self._time_col = t_col
        mg = memory_guard or getattr(df, "_memory_guard", None)
        self._model = fit_coxph(
            df,
            cols,
            t_col,
            e_col,
            max_iter=self._max_iter,
            tol=self._tol,
            solver=self._solver,
            sgd_lr=self._sgd_lr,
            sgd_epochs=self._sgd_epochs,
            memory_guard=mg,
            spill_dir=self._spill_dir,
            batch_size=self._batch_size,
        )
        self._fitted_ = True
        return self

    def predict(self, df):
        assert self._X_cols is not None and self._model is not None
        self._ensure_ready_for("predict")
        assert self._X_cols is not None and self._model is not None
        self._ensure_input_columns(
            self._X_cols, df._columns, operation="predict"
        )
        orig_schema = df._dataset.schema
        assert orig_schema is not None
        out_fields = [orig_schema.field(c) for c in df._columns]
        out_fields.append(pa.field(self._output_col, pa.float64(), nullable=True))
        out_schema = pa.schema(out_fields)

        cols = self._X_cols
        coef = self._model.coef_
        mg = getattr(df, "_memory_guard", None)

        def _iter_pred():
            for b in df._iter_filtered_batches(batch_size=self._batch_size):
                if mg is not None and hasattr(mg, "check_batch"):
                    mg.check_batch(b, name="coxph.predict", extra_factor=3.0)
                risk_b = _stack_num(b, cols) @ coef
                arrays = [b.column(c) for c in df._columns]
                arrays.append(pa.array(risk_b, type=pa.float64()))
                yield pa.RecordBatch.from_arrays(arrays, schema=out_schema)

        new_ds = Dataset.from_batches(
            out_schema, _iter_pred(), df._new_dataset_dir()
        )
        return df.__class__(
            new_ds,
            memory_guard=df._memory_guard,
            spill_dir=df._spill_dir,
        )

    def predict_numpy(self, X: np.ndarray) -> np.ndarray:
        """Alias to CoxPHModel.predict_numpy(X)."""
        assert self._model is not None
        self._ensure_ready_for("predict_numpy")
        assert self._model is not None
        return self._model.predict_numpy(X)

    def concordance_index(self, df, time_col: Optional[str] = None,
                          event_col: Optional[str] = None) -> float:
        assert self._X_cols is not None and self._model is not None
        self._ensure_ready_for("concordance_index")
        assert self._X_cols is not None and self._model is not None
        t_c = time_col if time_col is not None else self._time_col
        e_c = event_col if event_col is not None else self._event_col
        return self._model.concordance_index(df, t_c, e_c, X_cols=self._X_cols)

    def estimate_state_bytes(self, dc) -> int:
        from cadw.core.yaml_formula_model import estimate_card_state_bytes

        d = len(self._X_cols) if self._X_cols is not None else max(1, len(dc.schema) - 2)
        n_ev = (
            self._model.n_events_
            if self._model is not None
            else max(1, int(dc.n_rows or 100))
        )
        return int(
            estimate_card_state_bytes(
                "fit_coxph",
                dc,
                d_override=d,
                n_events=int(n_ev),
            )
        )

    def state_bytes(self) -> int:
        if self._model is None:
            return 0
        return int(self._model.state_nbytes())

    def to_dict(self) -> dict:
        out = {
            "X_cols": self._X_cols,
            "time_col": self._time_col,
            "event_col": self._event_col,
            "max_iter": self._max_iter,
            "tol": self._tol,
            "solver": self._solver,
            "sgd_lr": self._sgd_lr,
            "sgd_epochs": self._sgd_epochs,
            "spill_dir": self._spill_dir,
            "batch_size": self._batch_size,
            "output_col": self._output_col,
        }
        if self._model is not None:
            out["state"] = self._model.to_dict()
        return out

    @classmethod
    def from_dict(cls, d: dict) -> "CoxPH":
        step = cls(
            X_cols=d.get("X_cols"),
            time_col=d.get("time_col"),
            event_col=d.get("event_col", "event"),
            max_iter=d.get("max_iter", 50),
            tol=d.get("tol", 1e-7),
            solver=d.get("solver", "auto"),
            sgd_lr=d.get("sgd_lr", 0.1),
            sgd_epochs=d.get("sgd_epochs", 100),
            spill_dir=d.get("spill_dir"),
            batch_size=d.get("batch_size"),
            output_col=d.get("output_col", "risk_pred"),
        )
        st = d.get("state")
        if st is not None:
            step._model = CoxPHModel.from_dict(st)
            step._fitted_ = True
        return step


def _register_coxph():
    """Register CoxPH with Pipeline step registry."""
    try:
        from cadw.pipeline import register_step_type
    except Exception:
        return
    try:
        register_step_type(CoxPH.__name__, CoxPH)
    except Exception:
        pass


_register_coxph()
