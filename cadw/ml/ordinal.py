"""Ordinal logistic regression, cumulative-link model (D.5.1, v0.9.39).

Reference: McCullagh, *Regression Models for Ordinal Data*, JRSS-B 42(2),
1980; Agresti, *Categorical Data Analysis*, 3rd ed., Wiley 2013, ch. 8
(cumulative logit model); Tutz, *Regression for Categorical Data*, CUP 2012.
See DECISION_LOG for algorithm reference.

Proportional-odds cumulative logit:
  P(Y <= k | x) = sigmoid(theta_k - x @ beta),  k = 1..K-1
with ordered thresholds theta_1 < ... < theta_{K-1}. Fitted by minimising the
negative multinomial log-likelihood with L-BFGS-B over [beta, theta_1,
log-gaps] so the thresholds stay ordered without a constrained solver. For
reference comparison we also expose the same likelihood so tests can pin it
against statsmodels OrderedModel (distr="logit"). RAM: O(n*d + d*K).
"""
from __future__ import annotations

from cadw.ml._common import _stack_numeric

from typing import Optional, Sequence

import numpy as np
import pyarrow as pa

from cadw.core.memory_guard import MemoryGuard
from cadw.core.spill import SpillArray
from cadw.dataset import Dataset
from cadw.ml._logging import log_fit
from cadw.ops.numeric import sigmoid as _sigmoid
from cadw.steps.base import Model


def _unpack(params, d, K):
    beta = params[:d]
    theta0 = params[d]
    gaps = np.exp(params[d + 1:])
    theta = theta0 + np.concatenate([[0.0], np.cumsum(gaps)])
    return beta, theta


def _pack(beta, theta):
    gaps = np.diff(theta)
    if np.any(gaps <= 0):
        raise ValueError("ordinal: thresholds must be strictly increasing")
    return np.concatenate([beta, theta[:1], np.log(gaps)])


def _nll_and_grad_batch(params, X, y_idx, d, K):
    beta, theta = _unpack(params, d, K)
    eta = X @ beta
    z = theta[None, :] - eta[:, None]
    P = _sigmoid(z)
    eps = 1e-12
    P_c = np.clip(P, eps, 1.0 - eps)
    n_rows = len(X)
    probs = np.empty((n_rows, K), dtype=np.float64)
    probs[:, 0] = P_c[:, 0]
    for k in range(1, K - 1):
        probs[:, k] = P_c[:, k] - P_c[:, k - 1]
    probs[:, K - 1] = 1.0 - P_c[:, K - 2]
    probs_c = np.clip(probs, eps, 1.0)
    rows = np.arange(n_rows)
    p_yi = probs_c[rows, y_idx]
    nll = -float(np.sum(np.log(p_yi)))

    inv_p = -1.0 / p_yi
    dP = np.zeros_like(P)
    m_le = y_idx < (K - 1)
    dP[rows[m_le], y_idx[m_le]] += inv_p[m_le]
    m_gt = y_idx > 0
    dP[rows[m_gt], y_idx[m_gt] - 1] -= inv_p[m_gt]

    dZ = dP * P * (1.0 - P)
    g_beta = -(X.T @ np.sum(dZ, axis=1))
    g_theta = np.sum(dZ, axis=0)
    g_theta0 = float(np.sum(g_theta))
    if K > 2:
        gaps = np.exp(params[d + 1:])
        g_log_gaps = gaps * np.cumsum(g_theta[1:][::-1])[::-1]
        grad = np.concatenate([g_beta, [g_theta0], g_log_gaps])
    else:
        grad = np.concatenate([g_beta, [g_theta0]])
    return nll, grad


def _predict_proba_np(X, beta, theta) -> np.ndarray:
    eta = X @ beta
    z = theta[None, :] - eta[:, None]
    P = _sigmoid(z)
    K = theta.size + 1
    probs = np.empty((len(X), K), dtype=np.float64)
    probs[:, 0] = P[:, 0]
    for k in range(1, K - 1):
        probs[:, k] = P[:, k] - P[:, k - 1]
    probs[:, K - 1] = 1.0 - P[:, K - 2]
    return np.clip(probs, 0.0, 1.0)


def _scan_classes(df, cols, y_col, mg, batch_size=None):
    n = 0
    uniq = set()
    for b in df._iter_filtered_batches(batch_size=batch_size):
        mg.check_batch(b, name="ordinal.scan", extra_factor=3.0)
        X_b = _stack_numeric(b, cols)
        y_b = b.column(y_col).cast(pa.float64(), safe=False).to_numpy(zero_copy_only=False)
        if np.isnan(X_b).any() or np.isnan(y_b).any():
            raise ValueError("fit_ordinal_logit: nulls in features or outcome")
        n += int(y_b.size)
        for v in np.unique(y_b):
            uniq.add(float(v))
    if n == 0:
        raise ValueError("ordinal: empty input")
    return n, np.array(sorted(uniq), dtype=np.float64)


class OrdinalLogitModel:
    """Proportional-odds cumulative-logit classifier."""

    def __init__(self, beta, theta, classes, feature_cols, params):
        self.beta_ = np.asarray(beta, dtype=np.float64)
        self.theta_ = np.asarray(theta, dtype=np.float64)
        self.classes_ = np.asarray(classes)
        self.feature_cols_ = list(feature_cols)
        self.params_ = dict(params)
        self.fitted_ = True

    def state_nbytes(self):
        return int(self.beta_.nbytes + self.theta_.nbytes + 256)

    def to_dict(self):
        return {
            "beta": self.beta_.tolist(),
            "theta": self.theta_.tolist(),
            "classes": [float(c) for c in self.classes_],
            "params": self.params_,
        }

    def predict_proba(self, df, memory_guard=None, *, output: str = "auto"):
        """v0.9.90-S4: output= for spill-on-demand (auto/disk)."""
        if output not in ("memory", "auto", "disk"):
            raise ValueError(
                f"ordinal.predict_proba: output must be 'memory', "
                f"'auto' or 'disk'; got {output!r}"
            )
        mg = memory_guard or df._memory_guard
        if mg is None:
            mg = MemoryGuard(max_memory_mb=64)
        K = int(self.classes_.size)
        chunks = []
        buf = None
        if output != "memory":
            buf = SpillArray(
                guard=mg,
                width=K,
                dtype=np.float64,
                name="ordinal.proba",
                spill_ratio=0.0 if output == "disk" else 0.5,
            )
        for b in df._iter_filtered_batches():
            mg.check_batch(b, name="ordinal.predict", extra_factor=3.0)
            p_b = _predict_proba_np(
                _stack_numeric(b, self.feature_cols_), self.beta_, self.theta_
            )
            if output == "memory":
                chunks.append(p_b)
            else:
                assert buf is not None
                buf.write_array(p_b)
        if output == "memory":
            raw = np.vstack(chunks) if chunks else np.zeros((0, K))
        else:
            assert buf is not None
            raw = buf.finalize()
        from cadw.dataframe import CadwDataFrame
        return CadwDataFrame.from_producer_result(
            raw, col_names=[f"prob_{i}" for i in range(K)], memory_guard=mg
        )

    def predict(self, df, memory_guard=None, *, output: str = "auto"):
        """v0.9.95 (BREAKING): unified CadwDataFrame return."""
        if output not in ("memory", "auto", "disk"):
            raise ValueError(
                f"ordinal.predict: output must be 'memory', 'auto' or "
                f"'disk'; got {output!r}"
            )
        mg = memory_guard or df._memory_guard
        if mg is None:
            mg = MemoryGuard(max_memory_mb=64)
        pred_pa_type = pa.array(self.classes_).type
        schema = pa.schema([("pred", pred_pa_type)])

        if output == "memory":
            chunk_cls = []
            for b in df._iter_filtered_batches():
                mg.check_batch(b, name="ordinal.predict", extra_factor=3.0)
                p_b = _predict_proba_np(
                    _stack_numeric(b, self.feature_cols_), self.beta_, self.theta_
                )
                chunk_cls.append(self.classes_[np.argmax(p_b, axis=1)])
            cls_arr = (
                np.concatenate(chunk_cls)
                if chunk_cls
                else np.zeros(0, dtype=self.classes_.dtype)
            )
            raw = pa.table({"pred": pa.array(cls_arr, type=pred_pa_type)})
        else:
            from cadw.core.spill import SpillBuffer
            buf = SpillBuffer(
                guard=mg,
                schema=schema,
                name="ordinal.predict",
                spill_ratio=0.0 if output == "disk" else 0.5,
            )
            for b in df._iter_filtered_batches():
                mg.check_batch(b, name="ordinal.predict", extra_factor=3.0)
                p_b = _predict_proba_np(
                    _stack_numeric(b, self.feature_cols_), self.beta_, self.theta_
                )
                cls_b = self.classes_[np.argmax(p_b, axis=1)]
                rb = pa.RecordBatch.from_arrays(
                    [pa.array(cls_b, type=pred_pa_type)], schema=schema
                )
                buf.write_batch(rb)
            raw = buf.finalize()

        from cadw.dataframe import CadwDataFrame
        return CadwDataFrame.from_producer_result(
            raw, col_names=["pred"], memory_guard=mg
        )


def fit_ordinal_logit(
    df,
    X_cols,
    y_col,
    *,
    max_iter=200,
    tol=1e-6,
    max_samples: Optional[int] = None,
    memory_guard: Optional[MemoryGuard] = None,
    batch_size=None,
    solver: str = "auto",
):
    """Fit a proportional-odds ordinal logit via streaming L-BFGS-B (OOC)."""
    cols = [X_cols] if isinstance(X_cols, str) else list(X_cols)
    if not cols:
        raise ValueError("fit_ordinal_logit: X_cols must be non-empty")
    for c in cols + [y_col]:
        if c not in df._columns:
            raise KeyError(f"fit_ordinal_logit: column {c!r} not in {df._columns}")
    mg = memory_guard or df._memory_guard
    if batch_size is None and hasattr(mg, "get_batch_rows"):
        row_size = mg.estimate_row_size_from_schema(df._dataset.schema)
        batch_size = mg.get_batch_rows(
            row_size_bytes=row_size,
            expansion_factor=4.0,
            state_bytes=len(cols) * 8 + 512,
        )
    n_total, classes = _scan_classes(df, cols, y_col, mg, batch_size=batch_size)
    if classes.size < 2:
        raise ValueError(f"fit_ordinal_logit: need >= 2 ordered classes; got {classes.size}")
    K = int(classes.size)
    d = len(cols)
    cap = int(max_samples) if max_samples is not None else None

    from cadw.ops.optim import minimize_lbfgs

    theta0 = np.linspace(-1.0, 1.0, K - 1) if K > 2 else np.array([0.0])
    params0 = _pack(np.zeros(d), theta0)

    # Fast single-batch cache when the entire dataset fits within one guarded batch
    single_batch_cache: Optional[tuple[np.ndarray, np.ndarray]] = None
    first_iter = df._iter_filtered_batches(batch_size=batch_size)
    b0 = next(first_iter, None)
    b1 = next(first_iter, None)
    if b0 is not None and b1 is None and (cap is None or b0.num_rows <= cap):
        mg.check_batch(b0, name="ordinal.step", extra_factor=4.0)
        X0 = _stack_numeric(b0, cols)
        y0 = b0.column(y_col).cast(pa.float64(), safe=False).to_numpy(zero_copy_only=False)
        single_batch_cache = (X0, np.searchsorted(classes, y0))

    def _loss_and_grad(params):
        if single_batch_cache is not None:
            Xc, yc = single_batch_cache
            return _nll_and_grad_batch(params, Xc, yc, d, K)
        tot_nll = 0.0
        tot_grad = np.zeros_like(params, dtype=np.float64)
        seen = 0
        for b in df._iter_filtered_batches(batch_size=batch_size):
            if cap is not None and seen >= cap:
                break
            if cap is not None and seen + b.num_rows > cap:
                b = b.slice(0, cap - seen)
            mg.check_batch(b, name="ordinal.step", extra_factor=4.0)
            X_b = _stack_numeric(b, cols)
            y_b = b.column(y_col).cast(pa.float64(), safe=False).to_numpy(zero_copy_only=False)
            y_idx = np.searchsorted(classes, y_b)
            nll_b, grad_b = _nll_and_grad_batch(params, X_b, y_idx, d, K)
            tot_nll += nll_b
            tot_grad += grad_b
            seen += int(b.num_rows)
        return tot_nll, tot_grad

    x_opt, f_opt, n_iter, ok = minimize_lbfgs(
        _loss_and_grad,
        params0,
        max_iter=int(max_iter),
        tol=float(tol),
    )
    beta, theta = _unpack(x_opt, d, K)
    model = OrdinalLogitModel(
        beta,
        theta,
        classes,
        cols,
        {
            "max_iter": max_iter,
            "tol": tol,
            "n_iter": int(n_iter),
            "success": bool(ok),
        },
    )
    log_fit("ordinal_logit", loss=float(f_opt), state_bytes=model.state_nbytes())
    if mg is not None and hasattr(mg, "check_state"):
        mg.check_state(model.state_nbytes(), name="ordinal.model")
    return model

class OrdinalLogit(Model):
    """Proportional-odds cumulative-logit ordinal classifier step (McCullagh 1980; Pattern A — inline).

    - fit(df, target=None) -> self: fits cumulative-logit coefficients `beta_` `(d,)`
      and strictly ordered cutpoints `theta_` `(K - 1,)` via streaming L-BFGS-B.
    - predict(df) -> CadwDataFrame: streams batches out-of-core and appends
      predicted class `{output_col}` (`float64`) and class probabilities
      `{proba_prefix}_{0..K-1}` (`float64`).
    - to_dict() / from_dict(d) — JSON-compatible state serialization.
    """
    is_barrier = True
    cadw_function = "fit_ordinal_logit"

    __slots__ = (
        "_X_cols",
        "_y_col",
        "_max_iter",
        "_tol",
        "_max_samples",
        "_batch_size",
        "_output_col",
        "_proba_prefix",
        "_beta",
        "_theta",
        "_classes",
    )

    def __init__(
        self,
        X_cols: Optional[Sequence[str] | str] = None,
        y_col: Optional[str] = None,
        *,
        max_iter: int = 200,
        tol: float = 1e-6,
        max_samples: Optional[int] = None,
        batch_size: Optional[int] = None,
        output_col: str = "pred",
        proba_prefix: str = "prob",
    ) -> None:
        if isinstance(X_cols, str):
            self._X_cols: Optional[list[str]] = [X_cols]
        elif X_cols is not None:
            self._X_cols = list(X_cols)
        else:
            self._X_cols = None

        self._y_col: Optional[str] = str(y_col) if y_col is not None else None
        self._max_iter = int(max_iter)
        self._tol = float(tol)
        self._max_samples: Optional[int] = (
            int(max_samples) if max_samples is not None else None
        )
        self._batch_size = batch_size
        self._output_col = str(output_col)
        self._proba_prefix = str(proba_prefix)

        self._beta: Optional[np.ndarray] = None
        self._theta: Optional[np.ndarray] = None
        self._classes: Optional[np.ndarray] = None

    @property
    def beta_(self) -> Optional[np.ndarray]:
        return self._beta

    @property
    def theta_(self) -> Optional[np.ndarray]:
        return self._theta

    @property
    def classes_(self) -> Optional[np.ndarray]:
        return self._classes

    def _resolve_cols(self, df, target=None) -> tuple[list[str], str]:
        y_c = self._y_col if self._y_col is not None else target
        if y_c is None:
            raise ValueError("OrdinalLogit: y_col (or target) is required")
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
            raise ValueError("OrdinalLogit: X_cols must be non-empty")
        return cols, str(y_c)

    def fit(self, df, target=None, *, memory_guard: Optional[MemoryGuard] = None):
        cols, y_c = self._resolve_cols(df, target=target)
        self._X_cols = cols
        self._y_col = y_c
        mg = memory_guard if memory_guard is not None else getattr(df, "_memory_guard", None)

        model = fit_ordinal_logit(
            df,
            cols,
            y_c,
            max_iter=self._max_iter,
            tol=self._tol,
            max_samples=self._max_samples,
            memory_guard=mg,
            batch_size=self._batch_size,
        )
        self._beta = np.asarray(model.beta_, dtype=np.float64).copy()
        self._theta = np.asarray(model.theta_, dtype=np.float64).copy()
        self._classes = np.asarray(model.classes_, dtype=np.float64).copy()
        self._fitted_ = True
        return self

    def predict_proba_numpy(self, X: np.ndarray) -> np.ndarray:
        self._ensure_ready_for("predict_proba_numpy")
        assert self._beta is not None and self._theta is not None
        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        return np.asarray(_predict_proba_np(arr, self._beta, self._theta), dtype=np.float64)

    def predict_numpy(self, X: np.ndarray) -> np.ndarray:
        self._ensure_ready_for("predict_numpy")
        assert self._classes is not None
        probs = self.predict_proba_numpy(X)
        return np.asarray(self._classes[np.argmax(probs, axis=1)], dtype=np.float64)

    def predict(self, df):
        self._ensure_ready_for("predict")
        assert (
            self._X_cols is not None
            and self._beta is not None
            and self._theta is not None
            and self._classes is not None
        )
        self._ensure_input_columns(self._X_cols, df._columns, operation="predict")

        K = int(self._classes.size)
        orig_schema = df._dataset.schema
        assert orig_schema is not None
        out_fields = [orig_schema.field(c) for c in df._columns]
        out_fields.append(pa.field(self._output_col, pa.float64(), nullable=True))
        for k in range(K):
            out_fields.append(
                pa.field(f"{self._proba_prefix}_{k}", pa.float64(), nullable=True)
            )
        out_schema = pa.schema(out_fields)

        cols = self._X_cols
        beta = self._beta
        theta = self._theta
        classes = self._classes
        mg = getattr(df, "_memory_guard", None)

        def _iter_pred():
            for b in df._iter_filtered_batches(batch_size=self._batch_size):
                if mg is not None and hasattr(mg, "check_batch"):
                    mg.check_batch(b, name="ordinal.predict", extra_factor=3.0)
                p_b = _predict_proba_np(_stack_numeric(b, cols), beta, theta)
                cls_b = np.asarray(classes[np.argmax(p_b, axis=1)], dtype=np.float64)
                arrays = [b.column(c) for c in df._columns]
                arrays.append(pa.array(cls_b, type=pa.float64()))
                for k in range(K):
                    arrays.append(pa.array(p_b[:, k], type=pa.float64()))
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
        K = int(self._classes.size) if self._classes is not None else 3
        try:
            return int(
                estimate_card_state_bytes(
                    "fit_ordinal_logit", dc, d_override=d, k=K
                )
            )
        except KeyError:
            return int(d * 8 + max(1, K - 1) * 8 + 256)

    def state_bytes(self) -> int:
        if not self._fitted_ or self._beta is None or self._theta is None:
            return 0
        return int(self._beta.nbytes + self._theta.nbytes + 256)

    def to_dict(self) -> dict:
        return {
            "X_cols": self._X_cols,
            "y_col": self._y_col,
            "max_iter": self._max_iter,
            "tol": self._tol,
            "max_samples": self._max_samples,
            "batch_size": self._batch_size,
            "output_col": self._output_col,
            "proba_prefix": self._proba_prefix,
            "beta": self._beta.tolist() if self._beta is not None else None,
            "theta": self._theta.tolist() if self._theta is not None else None,
            "classes": self._classes.tolist() if self._classes is not None else None,
            "fitted": bool(self._fitted_),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "OrdinalLogit":
        obj = cls(
            X_cols=d.get("X_cols"),
            y_col=d.get("y_col"),
            max_iter=d.get("max_iter", 200),
            tol=d.get("tol", 1e-6),
            max_samples=d.get("max_samples"),
            batch_size=d.get("batch_size"),
            output_col=d.get("output_col", "pred"),
            proba_prefix=d.get("proba_prefix", "prob"),
        )
        if d.get("fitted") and d.get("beta") is not None:
            obj._beta = np.asarray(d["beta"], dtype=np.float64)
            obj._theta = np.asarray(d["theta"], dtype=np.float64)
            obj._classes = np.asarray(d["classes"], dtype=np.float64)
            obj._fitted_ = True
        return obj


def _register_ordinal_logit():
    """Register OrdinalLogit with Pipeline step registry."""
    try:
        from cadw.pipeline import register_step_type
    except Exception:
        return
    try:
        register_step_type(OrdinalLogit.__name__, OrdinalLogit)
    except Exception:
        pass


_register_ordinal_logit()
