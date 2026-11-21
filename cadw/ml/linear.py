
"""Linear/Ridge regression (v0.7.0a).

Composition: Reduce (XTXOp) → solve. Peak RAM = batch + O(d²).

Model:
    y = X · coef + intercept
    OLS: minimize ||X β - y||²
    Ridge: minimize ||X β - y||² + α ||β||² (intercept unpenalized)

XTXOp accumulates: n, X^T X (d×d), X^T y (d), sum_X (d), sum_y.
Augmented system for intercept:
    [n        sum_X^T] [b0   ]   [sum_y  ]
    [sum_X    X^T X  ] [beta ] = [X^T y  ]
    + α · diag(0, 1, ..., 1) on non-intercept.
"""
from __future__ import annotations

from cadw.ml._common import _numeric_to_f64, _stack_numeric

from dataclasses import dataclass, field
from typing import Iterable, Optional, Sequence

import numpy as np
import pyarrow as pa

from cadw.core.memory_guard import MemoryGuard
from cadw.ops.reduce import ReduceOp, reduce
from cadw.steps.base import Model


def _model_state_bytes(m):
    """v0.9.242: honest state size for LinearModel (numpy + list[str])."""
    import sys as _sys
    if m is None:
        return 0
    total = m.coef_.nbytes + 8  # coef_ ndarray + intercept_ float
    total += _sys.getsizeof(m.feature_names_)
    total += sum(_sys.getsizeof(n) for n in m.feature_names_)
    total += _sys.getsizeof(m.target_col_) if m.target_col_ else 0
    total += _sys.getsizeof(m)  # dataclass overhead
    return total

class XTXOp(ReduceOp):

    def batch_memory_factor(self) -> float:
        # upper bound: 2*batch (list+col_stack / X+X[mask])
        # + 1*batch (allocator worst-case); see DEC-018 planned
        return 3.0


    def __init__(
        self,
        feature_cols: Sequence[str],
        target_col: str,
    ) -> None:
        if not feature_cols:
            raise ValueError("XTXOp: feature_cols must be non-empty")
        self.feature_cols = list(feature_cols)
        self.target_col = target_col
        self.d = len(self.feature_cols)

    def init(self):
        return (
            0,
            np.zeros((self.d, self.d), dtype=np.float64),
            np.zeros(self.d, dtype=np.float64),
            np.zeros(self.d, dtype=np.float64),
            0.0,
        )

    def update(self, state, batch):
        n, xtx, xty, sx, sy = state
        X = _stack_numeric(batch, self.feature_cols)
        y = _numeric_to_f64(batch.column(self.target_col))
        mask = ~np.isnan(X).any(axis=1) & ~np.isnan(y)
        X = X[mask]
        y = y[mask]
        if X.shape[0] == 0:
            return state
        return (
            n + X.shape[0],
            xtx + X.T @ X,
            xty + X.T @ y,
            sx + X.sum(axis=0),
            sy + float(y.sum()),
        )

    def merge(self, a, b):
        return (
            a[0] + b[0],
            a[1] + b[1],
            a[2] + b[2],
            a[3] + b[3],
            a[4] + b[4],
        )

    def state_nbytes(self, state):
        n, xtx, xty, sx, sy = state
        return int(xtx.nbytes + xty.nbytes + sx.nbytes + 8 + 8)

    def estimate_state_nbytes(self):
        d = self.d
        return 8 + 8 * d * d + 8 * d + 8 * d + 8

    def finalize(self, state):
        n, xtx, xty, sx, sy = state
        return {
            "n": int(n), "xtx": xtx, "xty": xty,
            "sum_X": sx, "sum_y": float(sy),
        }


# v0.9.130 (DEC-054): _probe_memory_limit_mb -> 
# cadw.core.memory_guard.probe_limit_mb (single source of truth).
from cadw.core.memory_guard import probe_limit_mb as _probe_memory_limit_mb






@dataclass
class LinearModel:
    """Fitted linear model (OLS, Ridge, Lasso, ElasticNet)."""

    coef_: np.ndarray
    intercept_: float
    feature_names_: list[str]
    target_col_: str
    alpha_: float
    n_rows_: int
    penalty_: str = "l2"      # 'l2' | 'l1' | 'elasticnet'
    l1_ratio_: float = 0.0    # 0 for l2, 1 for l1, in (0,1) for elasticnet
    n_iter_cd_: int = 0       # coordinate descent iters (0 for closed-form)
    converged_: bool = True   # CD convergence flag (True for closed-form)
    fitted_: bool = True
    solver_: str = "closed"   # "closed" | "sgd" — v0.9.93

    def to_dict(self) -> dict:
        return {
            "coefficients": dict(zip(self.feature_names_, self.coef_.tolist())),
            "intercept": float(self.intercept_),
            "alpha": float(self.alpha_),
            "penalty": self.penalty_,
            "l1_ratio": float(self.l1_ratio_),
            "n_iter_cd": int(self.n_iter_cd_),
            "converged": bool(self.converged_),
            "n_rows": int(self.n_rows_),
            "solver": self.solver_,
        }

    @classmethod
    def from_dict(
        cls, d: dict, *, feature_names: list, target_col: str,
    ) -> "LinearModel":
        """v0.9.242: symmetric with to_dict; knowledge of fields stays here.

        to_dict omits feature_names_/target_col_ (they live in the
        LinearRegressor step context), so caller passes them explicitly.
        """
        coeffs = d["coefficients"]
        return cls(
            coef_=np.asarray(
                [coeffs[k] for k in feature_names], dtype=np.float64),
            intercept_=float(d["intercept"]),
            feature_names_=list(feature_names),
            target_col_=target_col,
            alpha_=float(d["alpha"]),
            n_rows_=int(d["n_rows"]),
            penalty_=d["penalty"],
            l1_ratio_=float(d["l1_ratio"]),
            n_iter_cd_=int(d["n_iter_cd"]),
            converged_=bool(d["converged"]),
            solver_=d["solver"],
        )

    def predict(self, X):
        """Predict.

        - np.ndarray (n, d) → np.ndarray (n,)
        - CadwDataFrame → CadwDataFrame with added `{target_col_}_pred`.
        """
        if isinstance(X, np.ndarray):
            if X.ndim == 1:
                X = X.reshape(1, -1)
            if X.shape[1] != len(self.coef_):
                raise ValueError(
                    f"predict: X has {X.shape[1]} features, "
                    f"expected {len(self.coef_)}"
                )
            return X @ self.coef_ + self.intercept_

        from cadw.dataframe import CadwDataFrame
        from cadw.dataset import Dataset
        if not isinstance(X, CadwDataFrame):
            raise TypeError(
                f"predict: X must be np.ndarray or CadwDataFrame; "
                f"got {type(X).__name__}"
            )
        for c in self.feature_names_:
            if c not in X.columns:
                raise KeyError(f"predict: column {c!r} not in df")

        out_col = f"{self.target_col_}_pred"
        orig_schema = X._dataset.schema
        out_fields = [orig_schema.field(c) for c in X._columns]
        out_fields.append(pa.field(out_col, pa.float64(), nullable=True))
        out_schema = pa.schema(out_fields)

        coef = self.coef_
        intercept = self.intercept_

        def _iter_pred():
            for b in X._iter_filtered_batches():
                Xm = _stack_numeric(b, self.feature_names_)
                pred = Xm @ coef + intercept
                arrays = [b.column(c) for c in X._columns]
                arrays.append(pa.array(pred, type=pa.float64()))
                yield pa.RecordBatch.from_arrays(arrays, schema=out_schema)

        new_ds = Dataset.from_batches(
            out_schema, _iter_pred(), X._new_dataset_dir()
        )
        return CadwDataFrame(
            new_ds,
            memory_guard=X._memory_guard,
            spill_dir=X._spill_dir,
        )


class _CenterReduceOp(ReduceOp):

    def batch_memory_factor(self) -> float:
        # same pattern as XTXOp: 2*batch + 1*batch allocator
        return 3.0


    def __init__(self, feature_cols, target_col):
        if not feature_cols:
            raise ValueError("_CenterReduceOp: feature_cols must be non-empty")
        self.feature_cols = list(feature_cols)
        self.target_col = target_col
        self.d = len(self.feature_cols)

    def init(self):
        return (0, np.zeros(self.d, dtype=np.float64), 0.0)

    def update(self, state, batch):
        n, sx, sy = state
        X = _stack_numeric(batch, self.feature_cols)
        y = _numeric_to_f64(batch.column(self.target_col))
        mask = ~np.isnan(X).any(axis=1) & ~np.isnan(y)
        X = X[mask]; y = y[mask]
        if X.shape[0] == 0:
            return state
        return (n + X.shape[0], sx + X.sum(axis=0), sy + float(y.sum()))

    def merge(self, a, b):
        return (a[0] + b[0], a[1] + b[1], a[2] + b[2])

    def state_nbytes(self, state):
        return int(state[1].nbytes + 8 + 8)

    def estimate_state_nbytes(self):
        return 8 * self.d + 16

    def finalize(self, state):
        n, sx, sy = state
        return {"n": int(n), "sum_x": sx, "sum_y": float(sy)}


def _resolve_solver(d: int, alpha: float, mg) -> str:
    """Choose solver for penalty='l2'.

    v0.9.242: budget check applies to all d (no shortcut). est_closed =
    3*(d+1)^2*8 > 50% available_bytes -> 'sgd'; else 'closed'.
    """
    # v0.9.242: removed d<=1000 shortcut — budget check applies to all d
    # (d=1000 needs 24 MB est; tiny budgets now correctly route to sgd).
    if mg is None:
        return "closed"
    est_closed = 3 * (d + 1) * (d + 1) * 8
    if hasattr(mg, "available_bytes") and callable(mg.available_bytes):
        try:
            avail = mg.available_bytes()
            return "sgd" if est_closed > int(avail * 0.5) else "closed"
        except Exception:
            pass
    limit_mb = _probe_memory_limit_mb(mg)
    if limit_mb is None:
        return "closed"
    avail_bytes = int(limit_mb * 1024 * 1024)
    return "sgd" if est_closed > int(avail_bytes * 0.5) else "closed"


def _fit_sgd_l2(df, X_cols, y_col, alpha, sgd_lr, sgd_epochs, mg,
                *, batch_size=None):
    """Ridge via streaming SGD on centered data (O(d) state).

    Objective match (lam = alpha/n):
      closed: sum||Xb-y||² + alpha*||b||²
      sgd:    0.5*mean||XW-Y||² + 0.5*lam*||W||²
      Multiply closed by 1/(2n): 0.5*mean + (alpha/(2n))*||b||²
      So lam = alpha/n (linear terms scale as 1/n * sum).
    Peak: O(d) coef/mu; O(batch*d) transient in sgd_streaming.
    """
    from cadw.ops.optim import sgd_streaming
    d = len(X_cols)
    has_check_state = (
        mg is not None and hasattr(mg, "check_state")
        and callable(mg.check_state)
    )

    center_op = _CenterReduceOp(X_cols, y_col)
    from cadw.ml._memory_estimate import derive_batch_size as _dbs
    _bs = _dbs(center_op, df, mg, batch_size)
    cs = reduce(df._iter_filtered_batches(batch_size=_bs), center_op, mg, log=False)
    n = cs["n"]
    if n == 0:
        raise ValueError("fit_linear: no valid (non-null) rows")
    mu_x = cs["sum_x"] / float(n)
    mu_y = float(cs["sum_y"] / float(n))

    sgd_lam = float(alpha) / float(n)

    if has_check_state:
        mg.check_state(3 * d * 8 + 64, name="linear.sgd.state")

    def batch_stream():
        for b in df._iter_filtered_batches(batch_size=_bs):
            X = _stack_numeric(b, X_cols)
            y = _numeric_to_f64(b.column(y_col))
            mask = ~np.isnan(X).any(axis=1) & ~np.isnan(y)
            X = X[mask]; y = y[mask]
            if X.shape[0] == 0:
                continue
            yield (X - mu_x), (y - mu_y).reshape(-1, 1)

    sgd_mg = mg if has_check_state else None
    W = sgd_streaming(
        batch_stream, n_features=d, n_outputs=1,
        lam=sgd_lam, lr=sgd_lr, epochs=sgd_epochs,
        mg=sgd_mg, name="linear.sgd")

    coef = np.ascontiguousarray(W[0])
    intercept = float(mu_y - mu_x @ coef)

    from cadw.ml._logging import log_fit
    log_fit("linear", iter_i=int(sgd_epochs), iter_n=int(sgd_epochs),
            state_bytes=int(coef.nbytes + 8))

    return LinearModel(
        coef_=coef, intercept_=intercept,
        feature_names_=list(X_cols), target_col_=y_col,
        alpha_=float(alpha), n_rows_=int(n),
        penalty_="l2", l1_ratio_=0.0,
        n_iter_cd_=0, converged_=True,
        solver_="sgd",
    )


def _soft_threshold(z: float, lambda_: float) -> float:
    """Soft-thresholding operator S(z, λ) = sign(z)·max(0, |z| - λ).

    λ ≤ 0 → identity. Cornerstone of coordinate descent for L1.
    """
    if lambda_ <= 0.0:
        return z
    if z > lambda_:
        return z - lambda_
    if z < -lambda_:
        return z + lambda_
    return 0.0


def _coordinate_descent(
    xtx_c: np.ndarray,   # (d, d) — centered X^T X
    xty_c: np.ndarray,   # (d,)   — centered X^T y
    lambda_l1: float,
    lambda_l2: float,
    *,
    max_iter: int = 1000,
    tol: float = 1e-6,
) -> tuple[np.ndarray, int, bool]:
    """Cyclic coordinate descent for Lasso/ElasticNet.

    Minimizes 0.5·bᵀ·XTX_c·b - bᵀ·XTy_c + λ₁·||b||₁ + 0.5·λ₂·||b||²₂.
    (Intercept not penalized — it's outside this function.)

    Returns (b, n_iter, converged).
    """
    d = len(xty_c)
    if d == 0:
        return np.zeros(0, dtype=np.float64), 0, True
    z = np.diag(xtx_c).copy()
    b = np.zeros(d, dtype=np.float64)
    n_iter = 0
    converged = False
    for it in range(max_iter):
        max_delta = 0.0
        for j in range(d):
            if z[j] <= 0.0:
                continue  # constant feature after centering
            # r_j = xty_c[j] - Σ_k XTX_c[j,k]·b_k + z_j·b_j
            r_j = float(xty_c[j] - xtx_c[j] @ b + z[j] * b[j])
            new_bj = _soft_threshold(r_j, lambda_l1) / (z[j] + lambda_l2)
            delta = abs(new_bj - b[j])
            if delta > max_delta:
                max_delta = delta
            b[j] = new_bj
        n_iter = it + 1
        if max_delta < tol:
            converged = True
            break
    return b, n_iter, converged


def fit_linear(
    df,
    X_cols: "str | Sequence[str]",
    y_col: str,
    *,
    alpha: float = 0.0,
    penalty: str = "l2",
    l1_ratio: float | None = None,
    solver: str = "auto",
    sgd_lr: float = 0.01,
    sgd_epochs: int = 100,
    max_iter: int = 1000,
    tol: float = 1e-6,
    memory_guard: Optional[MemoryGuard] = None,
    batch_size: "int | None" = None,
) -> LinearModel:
    """Fit Linear / Ridge / Lasso / ElasticNet via one Reduce + solve/CD.

    - X_cols: feature column names (numeric).
    - y_col: target column (numeric).
    - alpha: penalty strength (non-negative). Intercept not penalized.
    - penalty ∈ {'l2', 'l1', 'elasticnet'}:
        - 'l2'         : np.linalg.solve((XTX + alpha·I), XTy)  (closed form)
        - 'l1'         : coordinate descent, λ₁=alpha, λ₂=0
        - 'elasticnet' : coordinate descent, λ₁=alpha·l1_ratio,
                         λ₂=alpha·(1-l1_ratio)
    - l1_ratio: for penalty='elasticnet' (default 0.5); for 'l1' forced 1.0;
      for 'l2' ignored (must be None/0). ∈ [0, 1].
    - max_iter, tol: coordinate descent controls (ignored for 'l2').

    **Notation**: alpha is a **raw** additive penalty to X^T X (matching
    v0.7.0a Ridge). It is NOT sklearn-style alpha/n.

    Raises ValueError for empty df (all-null rows), negative alpha,
    X ∩ {y} non-empty, non-numeric columns, invalid penalty/l1_ratio.
    """
    if isinstance(X_cols, str):
        X_cols = [X_cols]
    else:
        X_cols = list(X_cols)
    if not X_cols:
        raise ValueError("fit_linear: X_cols must be non-empty")
    if y_col in X_cols:
        raise ValueError(
            f"fit_linear: target {y_col!r} must not be in X_cols"
        )
    if alpha < 0:
        raise ValueError(f"fit_linear: alpha must be >= 0; got {alpha}")
    if penalty not in ("l2", "l1", "elasticnet"):
        raise ValueError(
            f"fit_linear: penalty must be 'l2'|'l1'|'elasticnet'; "
            f"got {penalty!r}"
        )
    if penalty == "l1":
        # l1_ratio forced 1.0 (Lasso == ElasticNet with l1_ratio=1)
        l1_ratio = 1.0
    elif penalty == "elasticnet":
        if l1_ratio is None:
            l1_ratio = 0.5
        if not (0.0 <= l1_ratio <= 1.0):
            raise ValueError(
                f"fit_linear: l1_ratio must be in [0, 1]; got {l1_ratio}"
            )
    else:  # l2
        l1_ratio = 0.0
    if max_iter < 1:
        raise ValueError(f"fit_linear: max_iter must be >= 1; got {max_iter}")
    if tol <= 0:
        raise ValueError(f"fit_linear: tol must be > 0; got {tol}")
    for c in X_cols:
        if c not in df.columns:
            raise KeyError(f"fit_linear: column {c!r} not in df")
    if y_col not in df.columns:
        raise KeyError(f"fit_linear: target {y_col!r} not in df")

    # Validate numeric
    schema = df._dataset.schema
    for c in X_cols + [y_col]:
        t = schema.field(c).type
        if not (pa.types.is_integer(t) or pa.types.is_floating(t)):
            raise TypeError(
                f"fit_linear: column {c!r} has type {t}; "
                f"numeric required (use encode_categorical for strings)"
            )

    # v0.9.93: solver routing.
    if solver not in ("auto", "closed", "sgd"):
        raise ValueError(
            f"fit_linear: solver must be 'auto'|'closed'|'sgd'; "
            f"got {solver!r}")
    if penalty != "l2" and solver == "sgd":
        raise ValueError(
            f"fit_linear: solver='sgd' only supports penalty='l2'; "
            f"got penalty={penalty!r}")

    mg = memory_guard or df._memory_guard
    d_ = len(X_cols)
    if solver == "auto":
        solver = (_resolve_solver(d_, alpha, mg)
                  if penalty == "l2" else "closed")

    if solver == "sgd":
        if sgd_lr <= 0:
            raise ValueError(
                f"fit_linear: sgd_lr must be > 0; got {sgd_lr}")
        if sgd_epochs < 1:
            raise ValueError(
                f"fit_linear: sgd_epochs must be >= 1; got {sgd_epochs}")
        return _fit_sgd_l2(df, X_cols, y_col, alpha,
                           sgd_lr, sgd_epochs, mg, batch_size=batch_size)

    op = XTXOp(X_cols, y_col)
    from cadw.ml._memory_estimate import derive_batch_size
    bs = derive_batch_size(op, df, mg, batch_size)
    res = reduce(df._iter_filtered_batches(batch_size=bs), op, mg, log=False)

    if res["n"] == 0:
        raise ValueError("fit_linear: no valid (non-null) rows")

    d = len(X_cols)
    xtx = res["xtx"]
    xty = res["xty"]
    sum_x = res["sum_X"]
    sum_y = res["sum_y"]
    n = res["n"]

    if penalty == "l2":
        # ---------- OLS/Ridge: closed form (existing path) ----------
        xtx_aug = np.zeros((d + 1, d + 1), dtype=np.float64)
        xtx_aug[0, 0] = float(n)
        xtx_aug[0, 1:] = sum_x
        xtx_aug[1:, 0] = sum_x
        xtx_aug[1:, 1:] = xtx

        xty_aug = np.zeros(d + 1, dtype=np.float64)
        xty_aug[0] = sum_y
        xty_aug[1:] = xty

        reg = alpha * np.eye(d + 1, dtype=np.float64)
        reg[0, 0] = 0.0  # intercept not penalized
        xtx_reg = xtx_aug + reg

        try:
            beta = np.linalg.solve(xtx_reg, xty_aug)
        except np.linalg.LinAlgError:
            beta = np.linalg.lstsq(xtx_reg, xty_aug, rcond=None)[0]

        _model = LinearModel(
            coef_=beta[1:],
            intercept_=float(beta[0]),
            feature_names_=X_cols,
            target_col_=y_col,
            alpha_=float(alpha),
            n_rows_=int(n),
            penalty_="l2",
            l1_ratio_=0.0,
            n_iter_cd_=0,
            converged_=True,
            solver_="closed",
        )
        from cadw.ml._logging import log_fit
        log_fit("linear", state_bytes=int(_model.coef_.nbytes + 8))
        return _model

    # ---------- Lasso / ElasticNet: coordinate descent ----------
    lambda_l1 = float(alpha) * float(l1_ratio)
    lambda_l2 = float(alpha) * (1.0 - float(l1_ratio))

    # Center X and y (intercept will be added back after CD).
    mu_x = sum_x / n            # (d,)
    mu_y = sum_y / n            # scalar
    xtx_c = xtx - n * np.outer(mu_x, mu_x)
    xty_c = xty - n * mu_x * mu_y

    # Symmetrize XTX_c (numerical symmetry; vectorized compute already
    # symmetric, but np.linalg / matrix products may drift 1e-16).
    xtx_c = 0.5 * (xtx_c + xtx_c.T)

    b, n_iter, converged = _coordinate_descent(
        xtx_c, xty_c,
        lambda_l1=lambda_l1,
        lambda_l2=lambda_l2,
        max_iter=max_iter,
        tol=tol,
    )
    b0 = float(mu_y - mu_x @ b)

    _model = LinearModel(
        coef_=b,
        intercept_=b0,
        feature_names_=X_cols,
        target_col_=y_col,
        alpha_=float(alpha),
        n_rows_=int(n),
        penalty_=penalty,
        l1_ratio_=float(l1_ratio),
        n_iter_cd_=int(n_iter),
        converged_=bool(converged),
        solver_="closed",
    )
    from cadw.ml._logging import log_fit
    log_fit("linear", iter_i=int(n_iter), iter_n=int(max_iter),
            state_bytes=int(_model.coef_.nbytes + 8))
    return _model


def fit_lasso(
    df,
    X_cols: "str | Sequence[str]",
    y_col: str,
    *,
    alpha: float = 1.0,
    max_iter: int = 1000,
    tol: float = 1e-6,
    memory_guard: Optional[MemoryGuard] = None,
    batch_size: "int | None" = None,
) -> LinearModel:
    """Lasso regression (L1 penalty) — convenience wrapper.

    Equivalent to fit_linear(..., penalty='l1', alpha=alpha).
    alpha is raw (additive to X^T X), not sklearn-style alpha/n.
    """
    return fit_linear(
        df, X_cols, y_col,
        alpha=alpha, penalty="l1",
        max_iter=max_iter, tol=tol,
        memory_guard=memory_guard,
        batch_size=batch_size,
    )


def fit_elasticnet(
    df,
    X_cols: "str | Sequence[str]",
    y_col: str,
    *,
    alpha: float = 1.0,
    l1_ratio: float = 0.5,
    max_iter: int = 1000,
    tol: float = 1e-6,
    memory_guard: Optional[MemoryGuard] = None,
    batch_size: "int | None" = None,
) -> LinearModel:
    """ElasticNet regression (L1 + L2) — convenience wrapper.

    Equivalent to fit_linear(..., penalty='elasticnet', alpha=alpha,
    l1_ratio=l1_ratio).

    - l1_ratio=1.0 → Lasso
    - l1_ratio=0.0 → Ridge (same as fit_linear(penalty='l2', alpha=alpha))
    """
    return fit_linear(
        df, X_cols, y_col,
        alpha=alpha, penalty="elasticnet", l1_ratio=l1_ratio,
        max_iter=max_iter, tol=tol,
        memory_guard=memory_guard,
        batch_size=batch_size,
    )


class LinearRegressor(Model):
    """Barrier OLS/Ridge/Lasso predictor step.

    Standalone:
        m = LinearRegressor(["x1", "x2"]); m.fit(df, target="y"); m.predict(df)
    Pipeline:
        p.add_step("model", LinearRegressor(["x1", "x2"])); p.fit(train, target="y")

    Flat to_dict/from_dict format preserved for JSON compat (v0.9.x).
    """
    is_barrier = True
    cadw_function = "fit_linear"

    def __init__(self, X_cols=None, y_col=None, **kwargs):
        # X_cols: None | str (fnmatch) | list[str] | list[int]
        self._X_cols = X_cols
        self._y_col = y_col
        self._kwargs = dict(kwargs)
        self._model = None
        self._feature_names_ = None

    def _resolve_feature_names(self, names, target=None):
        effective_target = self._y_col if self._y_col is not None else target
        all_cols = list(names)
        if effective_target is not None:
            all_cols = [c for c in all_cols if c != effective_target]
        spec = self._X_cols
        if spec is None:
            return all_cols
        if isinstance(spec, str):
            import fnmatch
            return [c for c in all_cols if fnmatch.fnmatchcase(c, spec)]
        out = []
        for s in spec:
            if isinstance(s, int):
                out.append(all_cols[s])
            else:
                if s not in all_cols:
                    raise KeyError(f"LinearRegressor: {s!r} not in {all_cols}")
                out.append(s)
        return out

    def _resolve_features(self, df, target=None):
        return self._resolve_feature_names(list(df._columns), target=target)

    def _formula_extras(self):
        d = (len(self._feature_names_) if self._feature_names_
             else (len(self._X_cols) if isinstance(self._X_cols, list) else 1))
        return {"d": d, "alpha": float(self._kwargs.get("alpha", 0.0))}

    def fit(self, df, target=None):
        y = self._y_col if self._y_col is not None else target
        if y is None:
            raise ValueError("LinearRegressor.fit: target required")
        self._feature_names_ = self._resolve_features(df, target=y)
        _params = self._plan_batch(df)
        self._model = fit_linear(
            df, self._feature_names_, y,
            memory_guard=df._memory_guard, **self._kwargs)
        self._fitted_ = True
        return self

    def predict(self, df):
        self._ensure_ready_for("predict")
        self._ensure_input_columns(self._feature_names_, df._columns,
                                   operation="predict")
        return self._model.predict(df)

    def estimate_state_bytes(self, dc):
        d = (len(self._feature_names_) if self._feature_names_
             else (len(self._X_cols) if isinstance(self._X_cols, list) else 1))
        return 200 * d + 512  # v0.9.242: coef + feature_names_ + dataclass

    def state_bytes(self):
        if self._model is None:
            return 0
        return _model_state_bytes(self._model)

    def to_dict(self):
        out = {"X_cols": self._X_cols,
               "y_col": self._y_col,
               "kwargs": dict(self._kwargs),
               "feature_names_": self._feature_names_}
        if self._model is not None:
            out["state"] = self._model.to_dict()
        return out

    @classmethod
    def from_dict(cls, d):
        step = cls(d.get("X_cols"), d.get("y_col"), **d.get("kwargs", {}))
        step._feature_names_ = d.get("feature_names_")
        st = d.get("state")
        if st is not None:
            feature_names = (step._feature_names_
                             or (step._X_cols if isinstance(step._X_cols, list)
                                 else list(st.get("coefficients", {}).keys())))
            step._model = LinearModel.from_dict(
                st,
                feature_names=feature_names,
                target_col=step._y_col,
            )
            step._feature_names_ = list(feature_names)
            step._fitted_ = True
        return step
