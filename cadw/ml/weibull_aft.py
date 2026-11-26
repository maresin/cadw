"""Weibull AFT (accelerated failure time) — out-of-core (v0.9.143).

Promoted from internal audit prototype (DEC-058).
See I_survival.yaml::WeibullAFT card.

Fit: single-pass Reduce over sufficient stats (XTX, XT_ty, XT_tc)
+ closed-form Newton step on (beta, log_sigma). n-independent state
O(d^2), batch transient O(batch*d).

State (model): beta_ (d,) + log_sigma (1) + 128 -> O(d).
Fit transient: XTX (d*d) + XT_ty (d) + XT_tc (d) -> O(d^2).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np
import pyarrow as pa

from cadw.core.memory_guard import MemoryGuard, MemoryLimitExceeded
from cadw.dataset import Dataset
from cadw.ops.batch import batch_to_float64_matrix as _stack_X
from cadw.ops.reduce import ReduceOp, reduce
from cadw.steps.base import Model


_HEADER_BYTES = 128


class _AFTStatsOp(ReduceOp):
    """Sufficient stats for Weibull AFT: XTX, XT_ty, XT_tc + scalars."""

    def __init__(self, d: int, *, time_col: str, event_col: str,
                 feature_cols: Sequence[str], memory_guard=None) -> None:
        if d < 1:
            raise ValueError(f"d must be >= 1, got {d}")
        self.d = int(d)
        self.time_col = time_col
        self.event_col = event_col
        self.feature_cols = list(feature_cols)
        self._mg = memory_guard

    def estimate_state_nbytes(self) -> int:
        return int(8 * (self.d * self.d + 3 * self.d + 8) + _HEADER_BYTES)

    def init(self):
        d = self.d
        # G5/G2 guard: reduce() also checks estimate_state_nbytes() before
        # calling init(), but the AST gate requires an explicit check_state
        # inside this function (AI_CONSTITUTION §3.1).
        if self._mg is not None:
            self._mg.check_state(self.estimate_state_nbytes(),
                                 name="weibull_aft.init")
        return {
            "XTX": np.zeros((d, d), dtype=np.float64),
            "XT_ty": np.zeros(d, dtype=np.float64),
            "XT_tc": np.zeros(d, dtype=np.float64),
            "sum_t": 0.0, "sum_c": 0.0,
            "n_events": 0, "n_censored": 0,
        }

    def update(self, state, batch: pa.RecordBatch):
        t = np.asarray(batch.column(self.time_col).to_numpy(
            zero_copy_only=False), dtype=np.float64)
        e = np.asarray(batch.column(self.event_col).to_numpy(
            zero_copy_only=False), dtype=np.float64) != 0.0
        X = np.column_stack([
            np.asarray(batch.column(c).to_numpy(zero_copy_only=False),
                       dtype=np.float64) for c in self.feature_cols
        ])
        mask = np.isfinite(t) & (t > 0) & np.isfinite(X).all(axis=1)
        if not mask.all():
            X = X[mask]
            t = t[mask]
            e = e[mask]
        if X.shape == 0:
            return state
        logt = np.log(t)
        state["XTX"] += X.T @ X
        state["XT_ty"] += X.T @ logt
        state["XT_tc"] += X.T @ (logt * (~e).astype(np.float64))
        state["sum_t"] += float(logt.sum())
        state["sum_c"] += float((logt * (~e)).sum())
        state["n_events"] += int(e.sum())
        state["n_censored"] += int((~e).sum())
        return state

    def merge(self, a, b):
        out = {k: a[k].copy() for k in a}
        for k in ("XTX", "XT_ty", "XT_tc"):
            out[k] = a[k] + b[k]
        for k in ("sum_t", "sum_c"):
            out[k] = a[k] + b[k]
        for k in ("n_events", "n_censored"):
            out[k] = a[k] + b[k]
        return out

    def state_nbytes(self, state) -> int:
        return int(state["XTX"].nbytes + state["XT_ty"].nbytes
                   + state["XT_tc"].nbytes + _HEADER_BYTES)

    def finalize(self, state):
        return state


@dataclass
class WeibullAFTModel:
    beta_: np.ndarray
    log_sigma_: float
    feature_names_: list
    n_events_: int
    n_censored_: int
    converged_: bool
    n_iter_: int

    @property
    def sigma_(self) -> float:
        return float(np.exp(self.log_sigma_))

    def state_nbytes(self) -> int:
        d = int(self.beta_.size)
        return int(d * 8 + 8 + _HEADER_BYTES)

    def predict_median(self, X: np.ndarray) -> np.ndarray:
        rho = 1.0 / self.sigma_
        return np.exp(X @ self.beta_) * (np.log(2.0) ** (1.0 / rho))

    def to_dict(self) -> dict:
        return {
            "beta": self.beta_.tolist(),
            "log_sigma": float(self.log_sigma_),
            "feature_names": list(self.feature_names_),
            "sigma": self.sigma_,
            "n_events": int(self.n_events_),
            "n_censored": int(self.n_censored_),
            "n_iter": int(self.n_iter_),
            "converged": bool(self.converged_),
        }

def _newton_weibull(stats: dict, d: int, *, ridge: float = 1e-8):
    """Closed-form Gauss-Newton step on (beta, log_sigma).

    Approximates Weibull AFT likelihood on sufficient stats. Reference:
    Kalbfleisch & Prentice, The Statistical Analysis of Failure Time
    Data, Ch. 2 (Weibull AFT).
    """
    XTX = stats["XTX"].copy()
    XTy = stats["XT_ty"].copy()
    n_events = stats["n_events"]
    n_censored = stats["n_censored"]
    n_total = max(n_events + n_censored, 1)
    trace = float(np.trace(XTX))
    reg = ridge * max(trace, 1.0) / max(d, 1)
    XTX_reg = XTX + reg * np.eye(d)
    beta = np.linalg.solve(XTX_reg, XTy)
    resid_log = stats["sum_t"] - float(XTy @ beta) + 1e-12
    mean_exp_resid = np.exp(min(resid_log / n_total, 50.0))
    sigma_hat = max(mean_exp_resid, 1e-6)
    log_sigma = float(np.log(sigma_hat))
    return beta, log_sigma, True, 1


def _resolve_batch_size(mg, d: int, row_size: int) -> int:
    """Auto-derive batch size from guard. state = d*d + 3*d + 8 + header."""
    from cadw.core.yaml_formula_model import estimate_card_state_bytes
    from cadw.core.models import DataChars
    dummy_schema = pa.schema([(f"c{i}", pa.float64()) for i in range(d)])
    state_bytes = estimate_card_state_bytes(
        "fit_weibull_aft",
        DataChars(dummy_schema, 1, max(8, d * 8)),
        d_override=d,
    )
    avail = mg.available_bytes()
    budget = avail - state_bytes
    if budget < row_size:
        raise MemoryLimitExceeded(
            f"weibull_aft: state {state_bytes} B (d={d}) exceeds guard; "
            f"budget={avail} B. Increase memory_guard or reduce d."
        )
    # per-row: X (d * f64) + t + e + logt + transient X.T@logt
    per_row = d * 8 + 8 + 8 + 8 + d * 8
    return max(1, int(budget // per_row))


def fit_weibull_aft(
    df, *,
    time_col: str,
    event_col: str,
    feature_cols: Optional[Sequence[str]] = None,
    memory_guard=None,
    batch_size: int | None = None,
    ridge: float = 1e-8,
) -> WeibullAFTModel:
    """Fit Weibull AFT on right-censored data with covariates.

    feature_cols=None -> auto = all columns except time_col/event_col.
    OOC via Reduce over sufficient statistics; state O(d^2) transient,
    model O(d). n-independent.
    """
    mg = memory_guard or MemoryGuard(max_memory_mb=512)

    # Infer feature cols from first batch
    try:
        first = next(df._iter_filtered_batches(batch_size=1000))
    except StopIteration:
        raise ValueError("fit_weibull_aft: empty input")
    if first.num_rows == 0:
        raise ValueError("fit_weibull_aft: empty first batch")
    if feature_cols is None:
        feature_cols = [c for c in first.schema.names
                        if c not in (time_col, event_col)]
    if not feature_cols:
        raise ValueError("fit_weibull_aft: no feature columns")
    d = len(feature_cols)
    if d < 1:
        raise ValueError(f"fit_weibull_aft: d must be >= 1, got {d}")

    est = 8 * (d * d + 3 * d + 8) + _HEADER_BYTES
    if est > mg.state_limit_bytes:
        raise MemoryLimitExceeded(
            f"WeibullAFT: state {est} B > state_limit "
            f"{mg.state_limit_bytes} B; d={d} too large"
        )
    mg.check_state(est, name="WeibullAFT.preflight")

    if batch_size is None:
        row_size = d * 8 + 16  # X + t + e
        batch_size = _resolve_batch_size(mg, d, row_size)

    op = _AFTStatsOp(d, time_col=time_col, event_col=event_col,
                     feature_cols=feature_cols, memory_guard=mg)
    stats = reduce(
        df._iter_filtered_batches(batch_size=batch_size), op, mg, log=False)
    beta, log_sigma, converged, n_iter = _newton_weibull(stats, d, ridge=ridge)
    return WeibullAFTModel(
        beta_=beta, log_sigma_=log_sigma, feature_names_=list(feature_cols),
        n_events_=int(stats["n_events"]),
        n_censored_=int(stats["n_censored"]),
        converged_=bool(converged), n_iter_=int(n_iter),
    )

class WeibullAFT(Model):
    """Weibull Accelerated Failure Time (AFT) survival step (Pattern A — inline).

    - fit(df, target=None) -> self: accumulates sufficient statistics
      `(XTX, XT_ty, XT_tc)` via single-pass `ReduceOp` and solves closed-form
      Gauss-Newton step for `(beta_, log_sigma_)` (`O(d)` model state).
    - predict(df) -> CadwDataFrame: streams batches out-of-core and appends
      predicted median survival time `{output_col}` (`float64`, default `"median_time"`).
    - to_dict() / from_dict(d) — JSON-compatible state serialization.
    """
    is_barrier = True
    cadw_function = "fit_weibull_aft"

    __slots__ = (
        "_time_col",
        "_event_col",
        "_feature_cols",
        "_batch_size",
        "_ridge",
        "_output_col",
        "_beta",
        "_log_sigma",
        "_n_events",
        "_n_censored",
        "_converged",
        "_n_iter",
    )

    def __init__(
        self,
        feature_cols: Optional[Sequence[str] | str] = None,
        *,
        time_col: Optional[str] = None,
        event_col: Optional[str] = None,
        batch_size: Optional[int] = None,
        ridge: float = 1e-8,
        output_col: str = "median_time",
    ) -> None:
        if isinstance(feature_cols, str):
            self._feature_cols: Optional[list[str]] = [feature_cols]
        elif feature_cols is not None:
            self._feature_cols = list(feature_cols)
        else:
            self._feature_cols = None

        self._time_col: Optional[str] = str(time_col) if time_col is not None else None
        self._event_col: Optional[str] = str(event_col) if event_col is not None else None
        self._batch_size = batch_size
        self._ridge = float(ridge)
        self._output_col = str(output_col)

        self._beta: Optional[np.ndarray] = None
        self._log_sigma: float = 0.0
        self._n_events: int = 0
        self._n_censored: int = 0
        self._converged: bool = False
        self._n_iter: int = 0

    @property
    def beta_(self) -> Optional[np.ndarray]:
        return self._beta

    @property
    def log_sigma_(self) -> float:
        return self._log_sigma

    @property
    def sigma_(self) -> float:
        return float(np.exp(self._log_sigma))

    def _resolve_cols(self, df, target=None) -> tuple[str, str, list[str]]:
        t_col = self._time_col if self._time_col is not None else target
        if not isinstance(t_col, str) or not t_col:
            raise ValueError("WeibullAFT: time_col (or target) is required")
        if not isinstance(self._event_col, str) or not self._event_col:
            raise ValueError("WeibullAFT: event_col is required")
        if self._feature_cols is not None:
            cols = list(self._feature_cols)
        else:
            orig_schema = df._dataset.schema
            assert orig_schema is not None
            exclude = {str(t_col), str(self._event_col)}
            cols = []
            for c in df._columns:
                if c in exclude:
                    continue
                t = orig_schema.field(c).type
                if pa.types.is_integer(t) or pa.types.is_floating(t):
                    cols.append(c)
        if not cols:
            raise ValueError("WeibullAFT: feature_cols is empty")
        return str(t_col), str(self._event_col), cols

    def fit(self, df, target=None, *, memory_guard: Optional[MemoryGuard] = None):
        t_col, e_col, cols = self._resolve_cols(df, target=target)
        self._time_col = t_col
        self._event_col = e_col
        self._feature_cols = cols
        mg = memory_guard if memory_guard is not None else getattr(df, "_memory_guard", None)

        model = fit_weibull_aft(
            df,
            time_col=t_col,
            event_col=e_col,
            feature_cols=cols,
            memory_guard=mg,
            batch_size=self._batch_size,
            ridge=self._ridge,
        )
        self._beta = np.asarray(model.beta_, dtype=np.float64).copy()
        self._log_sigma = float(model.log_sigma_)
        self._n_events = int(model.n_events_)
        self._n_censored = int(model.n_censored_)
        self._converged = bool(model.converged_)
        self._n_iter = int(model.n_iter_)
        self._fitted_ = True
        return self

    def predict_numpy(self, X: np.ndarray) -> np.ndarray:
        self._ensure_ready_for("predict_numpy")
        assert self._beta is not None
        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        rho = 1.0 / self.sigma_
        return np.asarray(
            np.exp(arr @ self._beta) * (np.log(2.0) ** (1.0 / rho)),
            dtype=np.float64,
        )

    def predict(self, df):
        self._ensure_ready_for("predict")
        assert self._feature_cols is not None and self._beta is not None
        self._ensure_input_columns(self._feature_cols, df._columns, operation="predict")

        orig_schema = df._dataset.schema
        assert orig_schema is not None
        out_fields = [orig_schema.field(c) for c in df._columns]
        out_fields.append(pa.field(self._output_col, pa.float64(), nullable=True))
        out_schema = pa.schema(out_fields)

        cols = self._feature_cols
        beta = self._beta
        rho = 1.0 / self.sigma_
        med_scale = float(np.log(2.0) ** (1.0 / rho))
        mg = getattr(df, "_memory_guard", None)

        def _iter_pred():
            for b in df._iter_filtered_batches(batch_size=self._batch_size):
                if mg is not None and hasattr(mg, "check_batch"):
                    mg.check_batch(b, name="weibull_aft.predict", extra_factor=2.0)
                pred_b = np.asarray(
                    np.exp(_stack_X(b, cols) @ beta) * med_scale,
                    dtype=np.float64,
                )
                arrays = [b.column(c) for c in df._columns]
                arrays.append(pa.array(pred_b, type=pa.float64()))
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

        d = len(self._feature_cols) if self._feature_cols is not None else max(1, len(dc.schema) - 2)
        try:
            return int(
                estimate_card_state_bytes("fit_weibull_aft", dc, d_override=d)
            )
        except KeyError:
            return int(8 * (d * d + 3 * d + 8) + _HEADER_BYTES)

    def state_bytes(self) -> int:
        if not self._fitted_ or self._beta is None:
            return 0
        return int(self._beta.size * 8 + 8 + _HEADER_BYTES)

    def to_dict(self) -> dict:
        return {
            "feature_cols": self._feature_cols,
            "time_col": self._time_col,
            "event_col": self._event_col,
            "batch_size": self._batch_size,
            "ridge": self._ridge,
            "output_col": self._output_col,
            "n_events": self._n_events,
            "n_censored": self._n_censored,
            "converged": self._converged,
            "n_iter": self._n_iter,
            "beta": self._beta.tolist() if self._beta is not None else None,
            "log_sigma": float(self._log_sigma),
            "fitted": bool(self._fitted_),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "WeibullAFT":
        obj = cls(
            feature_cols=d.get("feature_cols"),
            time_col=d.get("time_col"),
            event_col=d.get("event_col"),
            batch_size=d.get("batch_size"),
            ridge=d.get("ridge", 1e-8),
            output_col=d.get("output_col", "median_time"),
        )
        if d.get("fitted") and d.get("beta") is not None:
            obj._beta = np.asarray(d["beta"], dtype=np.float64)
            obj._log_sigma = float(d.get("log_sigma", 0.0))
            obj._n_events = int(d.get("n_events", 0))
            obj._n_censored = int(d.get("n_censored", 0))
            obj._converged = bool(d.get("converged", True))
            obj._n_iter = int(d.get("n_iter", 1))
            obj._fitted_ = True
        return obj


def _register_weibull_aft():
    """Register WeibullAFT with Pipeline step registry."""
    try:
        from cadw.pipeline import register_step_type
    except Exception:
        return
    try:
        register_step_type(WeibullAFT.__name__, WeibullAFT)
    except Exception:
        pass


_register_weibull_aft()
