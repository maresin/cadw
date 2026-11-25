
"""Logistic regression (v0.7.0b).

Composition: iter-Reduce Newton IRLS + solve. Peak RAM = batch + O(d²).

Model:
    P(y=1 | x) = sigmoid(x · coef + intercept)

Optimization (Newton-Raphson on log-likelihood):
    grad = X^T (p - y)                    # d
    hess = X^T diag(p*(1-p)) X            # d×d
    step = solve(hess + α·I, grad)        # α on non-intercept
    β ← β - step

    Each iteration: one Reduce pass over df.

Stopping: ||step||_inf < tol, or max_iter.
"""
from __future__ import annotations

from cadw.ml._common import _column_to_f64

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np
import pyarrow as pa

from cadw.core.memory_guard import MemoryGuard
from cadw.ops.reduce import ReduceOp, reduce
from cadw.ml.linear import _resolve_solver  # v0.9.93: shared threshold
from cadw.steps.base import Model
from cadw.ops.optim import LogisticGradOp


def _stack_and_validate(
    batch: pa.RecordBatch,
    feature_cols: Sequence[str],
    target_col: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract numeric X, y; mask rows with null or non-binary y."""
    X_parts = [_column_to_f64(batch.column(c)) for c in feature_cols]
    X = np.column_stack(X_parts)
    del X_parts  # O2 (DEC-019): free list of per-column arrays before X[mask];
                 # reduces 3x batch peak -> 2x batch peak (a: 3.05 -> ~2.0).
    y = _column_to_f64(batch.column(target_col))
    # Mask: no NaN in X or y; y in {0, 1}
    mask = (
        ~np.isnan(X).any(axis=1)
        & ~np.isnan(y)
        & ((y == 0.0) | (y == 1.0))
    )
    return X[mask], y[mask]




def _validate_binary_y(df, y_col: str) -> set:
    """Ensure y has exactly values in {0, 1}, both present. O(distinct)."""
    seen: set = set()
    for b in df._iter_filtered_batches():
        col = b.column(y_col)
        # ChunkedArray.unique returns Array
        try:
            uniq = col.unique()
        except Exception:
            uniq = None
        if uniq is not None:
            for v in uniq.to_pylist():
                if v is None:
                    continue
                fv = float(v)
                if fv != 0.0 and fv != 1.0:
                    raise ValueError(
                        f"fit_logistic: y must be binary (0/1); "
                        f"got {v!r}"
                    )
                seen.add(fv)
                if len(seen) == 2:
                    # Both classes present, but still scan rest for invalid
                    pass
        else:
            for v in col.to_pylist():
                if v is None:
                    continue
                fv = float(v)
                if fv != 0.0 and fv != 1.0:
                    raise ValueError(
                        f"fit_logistic: y must be binary (0/1); "
                        f"got {v!r}"
                    )
                seen.add(fv)
    if len(seen) < 2:
        raise ValueError(
            f"fit_logistic: y must have both classes 0 and 1; got {seen}"
        )
    return seen


@dataclass
class LogisticModel:
    """Fitted logistic regression model."""

    coef_: np.ndarray
    intercept_: float
    feature_names_: list[str]
    target_col_: str
    alpha_: float
    n_rows_: int
    n_iter_: int
    converged_: bool
    log_likelihood_: float
    fitted_: bool = True
    solver_: str = "closed"   # "closed" | "sgd" — v0.9.93

    def state_nbytes(self) -> int:
        if not self.fitted_:
            return 0
        cols_b = sum(len(c) + 56 for c in self.feature_names_) + 64
        return int(self.coef_.nbytes + cols_b + 256)

    def to_dict(self) -> dict:
        return {
            "coefficients": dict(zip(self.feature_names_, self.coef_.tolist())),
            "feature_names": list(self.feature_names_),
            "target_col": self.target_col_,
            "intercept": float(self.intercept_),
            "alpha": float(self.alpha_),
            "n_rows": int(self.n_rows_),
            "n_iter": int(self.n_iter_),
            "converged": bool(self.converged_),
            "log_likelihood": float(self.log_likelihood_),
            "solver": self.solver_,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "LogisticModel":
        coeffs_map = d.get("coefficients", {})
        feat_names = list(d.get("feature_names") or coeffs_map.keys())
        coef_arr = np.asarray([float(coeffs_map[c]) for c in feat_names], dtype=np.float64)
        return cls(
            coef_=coef_arr,
            intercept_=float(d.get("intercept", 0.0)),
            feature_names_=feat_names,
            target_col_=str(d.get("target_col", "y")),
            alpha_=float(d.get("alpha", 1.0)),
            n_rows_=int(d.get("n_rows", 0)),
            n_iter_=int(d.get("n_iter", 0)),
            converged_=bool(d.get("converged", True)),
            log_likelihood_=float(d.get("log_likelihood", 0.0)),
            fitted_=True,
            solver_=str(d.get("solver", "closed")),
        )

    def predict_proba_numpy(self, X: np.ndarray) -> np.ndarray:
        """Predict P(y=1|x) directly on a 2D numpy matrix."""
        arr = np.asarray(X, dtype=np.float64)
        return np.asarray(self.predict_proba(arr), dtype=np.float64)

    def predict_numpy(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        """Predict binary labels (0/1) directly on a 2D numpy matrix."""
        arr = np.asarray(X, dtype=np.float64)
        return np.asarray(self.predict(arr, threshold=threshold), dtype=np.int64)

    def predict_proba(self, X):
        """P(y=1|x). Returns np.ndarray for np.ndarray input; for
        CadwDataFrame adds `{target}_prob` column and returns CadwDataFrame.
        """
        if isinstance(X, np.ndarray):
            if X.ndim == 1:
                X = X.reshape(1, -1)
            if X.shape[1] != len(self.coef_):
                raise ValueError(
                    f"predict_proba: X has {X.shape[1]} features, "
                    f"expected {len(self.coef_)}"
                )
            z = X @ self.coef_ + self.intercept_
            return 0.5 * (1.0 + np.tanh(0.5 * z))

        return self._predict_df(X, proba_only=True)

    def predict(self, X, threshold: float = 0.5):
        """Binary prediction (>= threshold → 1).

        For CadwDataFrame: adds BOTH `{target}_prob` and `{target}_pred`.
        """
        if not (0.0 <= threshold <= 1.0):
            raise ValueError(
                f"predict: threshold must be in [0, 1]; got {threshold}"
            )
        if isinstance(X, np.ndarray):
            if X.ndim == 1:
                X = X.reshape(1, -1)
            proba = self.predict_proba(X)
            return (np.asarray(self.predict_proba(X), dtype=np.float64) >= threshold).astype(np.int64)
        return self._predict_df(X, proba_only=False, threshold=threshold)

    def _predict_df(self, X, *, proba_only: bool, threshold: float = 0.5):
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

        prob_col = f"{self.target_col_}_prob"
        pred_col = f"{self.target_col_}_pred"

        orig_schema = X._dataset.schema
        assert orig_schema is not None
        out_fields = [orig_schema.field(c) for c in X._columns]
        out_fields.append(pa.field(prob_col, pa.float64(), nullable=True))
        if not proba_only:
            out_fields.append(pa.field(pred_col, pa.int64(), nullable=True))
        out_schema = pa.schema(out_fields)

        coef = self.coef_
        intercept = self.intercept_

        def _iter_pred():
            for b in X._iter_filtered_batches():
                Xm = np.column_stack(
                    [_column_to_f64(b.column(c)) for c in self.feature_names_]
                )
                z = Xm @ coef + intercept
                prob = 0.5 * (1.0 + np.tanh(0.5 * z))
                arrays = [b.column(c) for c in X._columns]
                arrays.append(pa.array(prob, type=pa.float64()))
                if not proba_only:
                    pred = (prob >= threshold).astype(np.int64)
                    arrays.append(pa.array(pred, type=pa.int64()))
                yield pa.RecordBatch.from_arrays(arrays, schema=out_schema)

        new_ds = Dataset.from_batches(
            out_schema, _iter_pred(), X._new_dataset_dir()
        )
        return CadwDataFrame(
            new_ds,
            memory_guard=X._memory_guard,
            spill_dir=X._spill_dir,
        )


def _fit_sgd_logistic(df, X_cols, y_col, alpha, sgd_lr, sgd_epochs, mg,
                      *, batch_size=None):
    """Binary logistic via streaming SGD (O(d) state, ANY d).

    Augments X with intercept column (ones), W shape (1, d+1). Penalty
    on coef only (mask[0,0]=0), matching closed-form semantics.
    lam = alpha/n (same as Ridge; derivation in optim.py docstring).

    Caller has already validated: X_cols non-empty, y binary, both
    classes present, all columns numeric.
    """
    from cadw.ops.optim import sgd_streaming

    d = len(X_cols)
    has_check_state = (
        mg is not None and hasattr(mg, "check_state")
        and callable(mg.check_state)
    )

    if batch_size is None:
        # v0.9.106.3-fix: SGD path state is O(d) (W, A_diag, b in
        # sgd_streaming) — NOT O(d^2) like LogisticGradOp. Using
        # LogisticGradOp probe gives 32 MB at d=2000, exceeds small
        # budgets and raises before SGD runs. Honest bound: 8*d+256.
        # expansion_factor=3.0 covers _stack_and_validate (2x) +
        # sgd_streaming transients.
        _d_ = len(X_cols)
        if mg is not None:
            _row_size = mg.estimate_row_size_from_schema(df._dataset.schema)
            _bs = mg.get_batch_rows(
                row_size_bytes=_row_size,
                expansion_factor=3.0,
                state_bytes=8 * _d_ + 256,
            )
        else:
            _bs = 1000
    else:
        _bs = int(batch_size)
    # Count valid (non-null) rows — single pass for lam = alpha/n.
    n = 0
    for b in df._iter_filtered_batches(batch_size=_bs):
        X, y = _stack_and_validate(b, X_cols, y_col)
        n += X.shape[0]
    if n == 0:
        raise ValueError("fit_logistic: no valid (non-null, binary) rows")

    if mg is not None and has_check_state:
        mg.check_state(3 * (d + 1) * 8 + 64,
                       name="logistic.sgd.state")

    def batch_stream():
        for b in df._iter_filtered_batches(batch_size=_bs):
            X, y = _stack_and_validate(b, X_cols, y_col)
            if X.shape[0] == 0:
                continue
            X_aug = np.column_stack([np.ones(X.shape[0]), X])
            yield X_aug, y.reshape(-1, 1)

    penalty_mask = np.zeros((1, d + 1), dtype=np.float64)
    penalty_mask[0, 1:] = 1.0  # intercept not penalized
    lam = float(alpha) / float(n)

    W = sgd_streaming(
        batch_stream, n_features=d + 1, n_outputs=1,
        loss="logistic", lam=lam, lr=sgd_lr, epochs=sgd_epochs,
        penalty_mask=penalty_mask,
        use_rmsprop=False,   # plain GD: strong reg → RMSprop oscillates
        mg=mg if has_check_state else None, name="logistic.sgd")

    coef = np.ascontiguousarray(W[0, 1:])
    intercept = float(W[0, 0])

    # Final log-likelihood (one extra pass; matches closed-path metric).
    ll = 0.0
    for b in df._iter_filtered_batches(batch_size=_bs):
        X, y = _stack_and_validate(b, X_cols, y_col)
        if X.shape[0] == 0:
            continue
        z = X @ coef + intercept
        p = 0.5 * (1.0 + np.tanh(0.5 * z))
        p_clip = np.clip(p, 1e-15, 1.0 - 1e-15)
        ll += float((y * np.log(p_clip)
                     + (1.0 - y) * np.log(1.0 - p_clip)).sum())

    from cadw.ml._logging import log_fit
    log_fit("logistic", iter_i=int(sgd_epochs), iter_n=int(sgd_epochs),
            state_bytes=int((d + 1) * 8))

    return LogisticModel(
        coef_=coef, intercept_=intercept,
        feature_names_=list(X_cols), target_col_=y_col,
        alpha_=float(alpha), n_rows_=int(n),
        n_iter_=int(sgd_epochs), converged_=True,
        log_likelihood_=float(ll),
        solver_="sgd",
    )


def fit_logistic(
    df,
    X_cols,
    y_col: str,
    *,
    alpha: float = 1.0,
    solver: str = "auto",
    sgd_lr: float = 0.1,
    sgd_epochs: int = 200,
    max_iter: int = 100,
    tol: float = 1e-6,
    memory_guard: Optional[MemoryGuard] = None,
    batch_size: "int | None" = None,
) -> LogisticModel:
    """Fit binary logistic regression via Newton-Raphson IRLS.

    - X_cols: feature columns (numeric). Use encode_categorical() for strings.
    - y_col: target column, must be binary {0,1}, both classes required.
    - alpha: L2 penalty (non-intercept). Default 1.0 (stability).
    - max_iter, tol: stopping criteria.
    - memory_guard: default df._memory_guard.

    Iterations: typically 5-15; each is one full Reduce pass.
    Peak RAM = batch + O(d²). Independent of N.

    Raises:
        ValueError: empty X, target in X, negative alpha, all-null rows,
                    non-binary y, only one class in y.
        KeyError: missing column.
        TypeError: non-numeric column.
    """
    if isinstance(X_cols, str):
        X_cols = [X_cols]
    else:
        X_cols = list(X_cols)
    if not X_cols:
        raise ValueError("fit_logistic: X_cols must be non-empty")
    if y_col in X_cols:
        raise ValueError(
            f"fit_logistic: target {y_col!r} must not be in X_cols"
        )
    if alpha < 0:
        raise ValueError(f"fit_logistic: alpha must be >= 0; got {alpha}")
    if max_iter < 1:
        raise ValueError(f"fit_logistic: max_iter must be >= 1; got {max_iter}")
    if tol <= 0:
        raise ValueError(f"fit_logistic: tol must be > 0; got {tol}")
    for c in X_cols:
        if c not in df.columns:
            raise KeyError(f"fit_logistic: column {c!r} not in df")
    if y_col not in df.columns:
        raise KeyError(f"fit_logistic: target {y_col!r} not in df")

    schema = df._dataset.schema
    assert schema is not None
    for c in X_cols + [y_col]:
        t = schema.field(c).type
        if not (pa.types.is_integer(t) or pa.types.is_floating(t)):
            raise TypeError(
                f"fit_logistic: column {c!r} has type {t}; "
                f"numeric required (use encode_categorical for strings)"
            )

    # Validate binary y + both classes
    _validate_binary_y(df, y_col)

    # v0.9.93: solver routing.
    if solver not in ("auto", "closed", "sgd"):
        raise ValueError(
            f"fit_logistic: solver must be 'auto'|'closed'|'sgd'; "
            f"got {solver!r}")

    mg = memory_guard or df._memory_guard

    if solver == "auto":
        solver = _resolve_solver(len(X_cols), alpha, mg)

    if solver == "sgd":
        if sgd_lr <= 0:
            raise ValueError(
                f"fit_logistic: sgd_lr must be > 0; got {sgd_lr}")
        if sgd_epochs < 1:
            raise ValueError(
                f"fit_logistic: sgd_epochs must be >= 1; got {sgd_epochs}")
        return _fit_sgd_logistic(
            df, X_cols, y_col, alpha, sgd_lr, sgd_epochs, mg,
            batch_size=batch_size)

    d = len(X_cols) + 1  # + intercept
    beta = np.zeros(d, dtype=np.float64)
    ll_prev = -np.inf
    converged = False
    n_iter = 0
    n_valid = 0
    ll = 0.0

    if batch_size is None:
        _probe_op = LogisticGradOp(X_cols, y_col, np.zeros(d))
        from cadw.ml._memory_estimate import derive_batch_size as _dbs
        _bs = _dbs(_probe_op, df, mg, None)
    else:
        _bs = int(batch_size)

    for it in range(max_iter):
        n_iter = it + 1
        op = LogisticGradOp(X_cols, y_col, beta)
        res = reduce(df._iter_filtered_batches(batch_size=_bs), op, mg, log=False)
        n_valid = res["n"]
        if n_valid == 0:
            raise ValueError("fit_logistic: no valid (non-null, binary) rows")
        grad = res["grad"]
        hess = res["hess"]
        ll = res["ll"]

        reg = alpha * np.eye(d, dtype=np.float64)
        reg[0, 0] = 0.0  # intercept not penalized
        # v0.9.93-fix: IRLS step for PENALIZED logistic.
        #
        # Pre-fix bug: `step = solve(hess + reg, grad)` where grad is
        # the UNPENALIZED gradient grad_L = X^T(p-y). Fixed point:
        # solve(H_L + α·mask, grad_L) = 0 → grad_L = 0 → unregularized
        # MLE. Alpha affected trajectory and early-stopping but NOT the
        # optimum. At alpha=1000, n=1000, d=10 near-separable data:
        # closed |coef|=1.33 (near-MLE), SGD |coef|=0.35 (correct);
        # penalized objective 502 (closed) vs 44 (SGD). Closed was at
        # the wrong point.
        #
        # Correct: solve (H_L + α·mask) step = grad_L + α·β·mask.
        # Fixed point: grad_L + α·β·mask = 0 → true penalized optimum.
        # Reference: standard IRLS with ridge in the weighted LS step:
        #   z = Xβ + W^-1(y-p)
        #   β_new = (X^T W X + α·I)^-1 X^T W z
        #         = β - (H_L + α·mask)^-1 (grad_L + α·β·mask).
        mask = np.ones(d, dtype=np.float64)
        mask[0] = 0.0  # intercept not penalized
        grad_pen = grad + alpha * beta * mask
        try:
            step = np.linalg.solve(hess + reg, grad_pen)
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(hess + reg, grad_pen, rcond=None)[0]

        step_inf = float(np.max(np.abs(step)))
        beta = beta - step

        # v0.9.31: uniform training log (opt-in via CADW_LOG=1).
        try:
            from cadw.ml._logging import log_fit
            log_fit("logistic", iter_i=n_iter, iter_n=max_iter,
                    loss=-float(ll), state_bytes=int((d*d + d) * 8))
        except Exception:
            pass

        if step_inf < tol:
            converged = True
            break

        # Δll check — safety net if Newton oscillates
        if abs(ll - ll_prev) < tol * 0.1 and it >= 1:
            converged = True
            break
        ll_prev = ll

    return LogisticModel(
        coef_=beta[1:],
        intercept_=float(beta[0]),
        feature_names_=list(X_cols),
        target_col_=y_col,
        alpha_=float(alpha),
        n_rows_=int(n_valid),
        n_iter_=int(n_iter),
        converged_=bool(converged),
        log_likelihood_=float(ll),
        solver_="closed",
    )

class LogisticRegressor(Model):
    """Binary logistic regression step via Newton-Raphson IRLS or SGD.

    Pattern C — публичное numpy-ядро.
    Wraps `fit_logistic` and `LogisticModel` for Pipeline and standalone Step usage.
    """
    is_barrier = True
    cadw_function = "fit_logistic"

    def __init__(
        self,
        X_cols: Optional[Sequence[str] | str] = None,
        y_col: Optional[str] = None,
        *,
        alpha: float = 1.0,
        solver: str = "auto",
        sgd_lr: float = 0.1,
        sgd_epochs: int = 200,
        max_iter: int = 100,
        tol: float = 1e-6,
        threshold: float = 0.5,
        batch_size: Optional[int] = None,
    ) -> None:
        if isinstance(X_cols, str):
            self._X_cols: Optional[list[str]] = [X_cols]
        elif X_cols is not None:
            self._X_cols = list(X_cols)
        else:
            self._X_cols = None

        self._y_col: Optional[str] = str(y_col) if y_col is not None else None
        self._alpha = float(alpha)
        self._solver = str(solver)
        self._sgd_lr = float(sgd_lr)
        self._sgd_epochs = int(sgd_epochs)
        self._max_iter = int(max_iter)
        self._tol = float(tol)
        self._threshold = float(threshold)
        self._batch_size = batch_size
        self._model: Optional[LogisticModel] = None

    @property
    def model_(self) -> Optional[LogisticModel]:
        return self._model

    @property
    def coef_(self) -> Optional[np.ndarray]:
        return self._model.coef_ if self._model is not None else None

    @property
    def intercept_(self) -> float:
        return float(self._model.intercept_) if self._model is not None else 0.0

    def _resolve_cols(self, df, target=None) -> tuple[list[str], str]:
        y_c = self._y_col if self._y_col is not None else target
        if y_c is None:
            raise ValueError("LogisticRegressor: y_col (or target) is required")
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
            raise ValueError("LogisticRegressor: X_cols must be non-empty")
        return cols, str(y_c)

    def fit(self, df, target=None, *, memory_guard: Optional[MemoryGuard] = None):
        cols, y_c = self._resolve_cols(df, target=target)
        self._X_cols = cols
        self._y_col = y_c
        mg = memory_guard if memory_guard is not None else getattr(df, "_memory_guard", None)
        self._model = fit_logistic(
            df,
            cols,
            y_c,
            alpha=self._alpha,
            solver=self._solver,
            sgd_lr=self._sgd_lr,
            sgd_epochs=self._sgd_epochs,
            max_iter=self._max_iter,
            tol=self._tol,
            memory_guard=mg,
            batch_size=self._batch_size,
        )
        self._fitted_ = True
        return self

    def predict(self, df):
        self._ensure_ready_for("predict")
        assert self._model is not None and self._X_cols is not None
        self._ensure_input_columns(self._X_cols, df._columns, operation="predict")
        from cadw.dataframe import CadwDataFrame
        out = self._model.predict(df, threshold=self._threshold)
        assert isinstance(out, CadwDataFrame)
        return out

    def predict_proba(self, df):
        self._ensure_ready_for("predict_proba")
        assert self._model is not None and self._X_cols is not None
        self._ensure_input_columns(self._X_cols, df._columns, operation="predict_proba")
        from cadw.dataframe import CadwDataFrame
        out = self._model.predict_proba(df)
        assert isinstance(out, CadwDataFrame)
        return out

    def predict_numpy(self, X: np.ndarray, threshold: Optional[float] = None) -> np.ndarray:
        """Alias to LogisticModel.predict(X)."""
        self._ensure_ready_for("predict_numpy")
        assert self._model is not None
        thr = self._threshold if threshold is None else float(threshold)
        return np.asarray(self._model.predict(np.asarray(X, dtype=np.float64), threshold=thr), dtype=np.int64)

    def predict_proba_numpy(self, X: np.ndarray) -> np.ndarray:
        """Alias to LogisticModel.predict_proba(X)."""
        self._ensure_ready_for("predict_proba_numpy")
        assert self._model is not None
        return np.asarray(self._model.predict_proba(np.asarray(X, dtype=np.float64)), dtype=np.float64)

    def estimate_state_bytes(self, dc) -> int:
        from cadw.core.yaml_formula_model import estimate_card_state_bytes

        d = len(self._X_cols) if self._X_cols is not None else max(1, len(dc.schema) - 1)
        return int(
            estimate_card_state_bytes("fit_logistic", dc, d_override=d)
        )

    def state_bytes(self) -> int:
        if self._model is None:
            return 0
        return int(self._model.state_nbytes())

    def to_dict(self) -> dict:
        out = {
            "X_cols": self._X_cols,
            "y_col": self._y_col,
            "alpha": self._alpha,
            "solver": self._solver,
            "sgd_lr": self._sgd_lr,
            "sgd_epochs": self._sgd_epochs,
            "max_iter": self._max_iter,
            "tol": self._tol,
            "threshold": self._threshold,
            "batch_size": self._batch_size,
        }
        if self._model is not None:
            out["state"] = self._model.to_dict()
        return out

    @classmethod
    def from_dict(cls, d: dict) -> "LogisticRegressor":
        step = cls(
            X_cols=d.get("X_cols"),
            y_col=d.get("y_col"),
            alpha=d.get("alpha", 1.0),
            solver=d.get("solver", "auto"),
            sgd_lr=d.get("sgd_lr", 0.1),
            sgd_epochs=d.get("sgd_epochs", 200),
            max_iter=d.get("max_iter", 100),
            tol=d.get("tol", 1e-6),
            threshold=d.get("threshold", 0.5),
            batch_size=d.get("batch_size"),
        )
        st = d.get("state")
        if st is not None:
            step._model = LogisticModel.from_dict(st)
            step._fitted_ = True
        return step


def _register_logistic():
    """Register LogisticRegressor with Pipeline step registry."""
    try:
        from cadw.pipeline import register_step_type
    except Exception:
        return
    try:
        register_step_type(LogisticRegressor.__name__, LogisticRegressor)
    except Exception:
        pass


_register_logistic()
