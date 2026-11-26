"""Naive Bayes (v0.7.6) — Gaussian, Multinomial, Bernoulli.

Composition: one Reduce (per-class stats) + streaming predict.
Peak RAM = batch + O(C×d) state. Independent of N.

y must be numeric (int/float). For categorical target — encode_categorical
first (documented §11.5).

Prior: empirical (n_c / n_total).

Multinomial: X >= 0 (counts). alpha (Laplace smoothing) >= 0.
Bernoulli: X in {0, 1}. alpha (Laplace smoothing) >= 0.
Gaussian: any continuous X. var_smoothing adds fraction of max variance
          to every variance (numerical stability for constant features).
"""
from __future__ import annotations

from cadw.ml._common import _column_to_f64, _stack_numeric

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np
import pyarrow as pa

from cadw.core.memory_guard import MemoryGuard
from cadw.ops.numeric import softmax as _softmax
from cadw.ops.reduce import ReduceOp, reduce
from cadw.steps.base import Model


_VARIANTS = ("gaussian", "multinomial", "bernoulli")


# ============ ReduceOps ============

class _GaussianStatsOp(ReduceOp):

    def batch_memory_factor(self) -> float:
        return 3.0

    def __init__(self, feature_cols: Sequence[str], target_col: str):
        self.feature_cols = list(feature_cols)
        self.target_col = target_col
        self.d = len(feature_cols)

    def estimate_state_nbytes(self) -> int:
        return 64 * (8 + 16 * self.d)

    def init(self):
        return {}

    def update(self, state, batch):
        X = _stack_numeric(batch, self.feature_cols)
        y = _column_to_f64(batch.column(self.target_col))
        valid = ~np.isnan(X).any(axis=1) & ~np.isnan(y)
        X = X[valid]
        y = y[valid]
        if X.shape[0] == 0:
            return state
        for cls in np.unique(y):
            m = y == cls
            Xc = X[m]
            key = float(cls)
            if key not in state:
                state[key] = [0, np.zeros(self.d), np.zeros(self.d)]
            state[key][0] += int(Xc.shape[0])
            state[key][1] += Xc.sum(axis=0)
            state[key][2] += np.einsum("ij,ij->j", Xc, Xc)
        return state

    def merge(self, a, b):
        for k, (n, s, ss) in b.items():
            if k in a:
                a[k][0] += n
                a[k][1] = a[k][1] + s
                a[k][2] = a[k][2] + ss
            else:
                a[k] = [n, s.copy(), ss.copy()]
        return a

    def state_nbytes(self, state):
        return sum(8 + 16 * self.d for _ in state.values())

    def finalize(self, state):
        classes = sorted(state.keys())
        C = len(classes)
        n_c = np.zeros(C, dtype=np.int64)
        mean = np.zeros((C, self.d), dtype=np.float64)
        var = np.zeros((C, self.d), dtype=np.float64)
        for i, k in enumerate(classes):
            n, s, ss = state[k]
            n_c[i] = n
            if n > 0:
                mean[i] = s / n
                var[i] = ss / n - mean[i] ** 2
        return {
            "classes": np.array(classes, dtype=np.float64),
            "n_c": n_c,
            "mean": mean,
            "var": var,
        }


class _MultinomialStatsOp(ReduceOp):

    def batch_memory_factor(self) -> float:
        return 3.0

    def __init__(self, feature_cols: Sequence[str], target_col: str):
        self.feature_cols = list(feature_cols)
        self.target_col = target_col
        self.d = len(feature_cols)

    def estimate_state_nbytes(self) -> int:
        return 64 * (8 + 8 * self.d)

    def init(self):
        return {}

    def update(self, state, batch):
        X = _stack_numeric(batch, self.feature_cols)
        y = _column_to_f64(batch.column(self.target_col))
        valid = ~np.isnan(X).any(axis=1) & ~np.isnan(y)
        X = X[valid]
        y = y[valid]
        if X.shape[0] == 0:
            return state
        for cls in np.unique(y):
            m = y == cls
            Xc = X[m]
            key = float(cls)
            if key not in state:
                state[key] = [0, np.zeros(self.d)]
            state[key][0] += int(Xc.shape[0])
            state[key][1] += Xc.sum(axis=0)
        return state

    def merge(self, a, b):
        for k, (n, s) in b.items():
            if k in a:
                a[k][0] += n
                a[k][1] = a[k][1] + s
            else:
                a[k] = [n, s.copy()]
        return a

    def state_nbytes(self, state):
        return sum(8 + 8 * self.d for _ in state.values())

    def finalize(self, state):
        classes = sorted(state.keys())
        C = len(classes)
        n_c = np.zeros(C, dtype=np.int64)
        feature_sum = np.zeros((C, self.d), dtype=np.float64)
        for i, k in enumerate(classes):
            n, s = state[k]
            n_c[i] = n
            feature_sum[i] = s
        return {
            "classes": np.array(classes, dtype=np.float64),
            "n_c": n_c,
            "feature_sum": feature_sum,
        }

class _BernoulliStatsOp(ReduceOp):

    def batch_memory_factor(self) -> float:
        return 3.0

    def __init__(self, feature_cols: Sequence[str], target_col: str):
        self.feature_cols = list(feature_cols)
        self.target_col = target_col
        self.d = len(feature_cols)

    def estimate_state_nbytes(self) -> int:
        return 64 * (8 + 8 * self.d)

    def init(self):
        return {}

    def update(self, state, batch):
        X = _stack_numeric(batch, self.feature_cols)
        y = _column_to_f64(batch.column(self.target_col))
        valid = ~np.isnan(X).any(axis=1) & ~np.isnan(y)
        X = X[valid]
        y = y[valid]
        if X.shape[0] == 0:
            return state
        Xb = X > 0.5
        for cls in np.unique(y):
            m = y == cls
            Xc = Xb[m]
            key = float(cls)
            if key not in state:
                state[key] = [0, np.zeros(self.d)]
            state[key][0] += int(Xc.shape[0])
            state[key][1] += Xc.sum(axis=0)
        return state

    def merge(self, a, b):
        for k, (n, c) in b.items():
            if k in a:
                a[k][0] += n
                a[k][1] = a[k][1] + c
            else:
                a[k] = [n, c.copy()]
        return a

    def state_nbytes(self, state):
        return sum(8 + 8 * self.d for _ in state.values())

    def finalize(self, state):
        classes = sorted(state.keys())
        C = len(classes)
        n_c = np.zeros(C, dtype=np.int64)
        count_ones = np.zeros((C, self.d), dtype=np.float64)
        for i, k in enumerate(classes):
            n, c = state[k]
            n_c[i] = n
            count_ones[i] = c
        return {
            "classes": np.array(classes, dtype=np.float64),
            "n_c": n_c,
            "count_ones": count_ones,
        }


# ============ models ============

@dataclass
class GaussianNB:
    """Gaussian Naive Bayes."""

    classes_: np.ndarray
    class_prior_: np.ndarray
    theta_: np.ndarray
    var_: np.ndarray
    feature_names_: list
    target_col_: str
    variant_: str = "gaussian"
    fitted_: bool = True

    def state_nbytes(self) -> int:
        if not self.fitted_:
            return 0
        cols_b = sum(len(c) + 56 for c in self.feature_names_) + 64
        return int(
            self.classes_.nbytes
            + self.class_prior_.nbytes
            + self.theta_.nbytes
            + self.var_.nbytes
            + cols_b
            + 256
        )

    def _log_joint_np(self, X: np.ndarray) -> np.ndarray:
        n = X.shape[0]
        C = len(self.classes_)
        log_prior = np.log(self.class_prior_ + 1e-300)
        log_joint = np.empty((n, C), dtype=np.float64)
        for c in range(C):
            theta = self.theta_[c]
            var = self.var_[c]
            diff = X - theta
            log_joint[:, c] = (
                log_prior[c]
                - 0.5 * np.sum(np.log(2.0 * np.pi * var))
                - 0.5 * np.sum(diff * diff / var, axis=1)
            )
        return log_joint

    def predict_proba_numpy(self, X: np.ndarray) -> np.ndarray:
        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        return np.asarray(_softmax(self._log_joint_np(arr)), dtype=np.float64)

    def predict_numpy(self, X: np.ndarray) -> np.ndarray:
        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        return np.asarray(self.classes_[self._log_joint_np(arr).argmax(axis=1)])

    def predict_proba(self, X):
        if isinstance(X, np.ndarray):
            return self.predict_proba_numpy(X)
        return self._predict_df(X, proba=True)

    def predict(self, X):
        if isinstance(X, np.ndarray):
            return self.predict_numpy(X)
        return self._predict_df(X, proba=False)

    def _predict_df(self, X, *, proba: bool, batch_size: Optional[int] = None):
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

        C = len(self.classes_)
        target = self.target_col_
        pred_col = f"{target}_pred"
        prob_cols = [f"{target}_prob_{i}" for i in range(C)]
        orig_schema = X._dataset.schema
        assert orig_schema is not None
        out_fields = [orig_schema.field(c) for c in X._columns]
        out_fields.append(pa.field(pred_col, pa.float64(), nullable=True))
        if proba:
            for pc in prob_cols:
                out_fields.append(pa.field(pc, pa.float64(), nullable=True))
        out_schema = pa.schema(out_fields)

        model = self

        def _iter_pred():
            for b in X._iter_filtered_batches(batch_size=batch_size):
                Xm = _stack_numeric(b, model.feature_names_)
                n = Xm.shape[0]
                nan_rows = np.isnan(Xm).any(axis=1)
                log_joint = np.full((n, C), -np.inf, dtype=np.float64)
                if (~nan_rows).any():
                    log_joint[~nan_rows] = model._log_joint_np(Xm[~nan_rows])
                idx = log_joint.argmax(axis=1).astype(np.int64)
                pred_vals = model.classes_[idx]
                arrays = [b.column(c) for c in X._columns]
                nan_mask = np.asarray(nan_rows, dtype=np.bool_)
                has_nan = bool(nan_mask.any())
                arrays.append(
                    pa.array(
                        pred_vals,
                        type=pa.float64(),
                        mask=nan_mask if has_nan else None,
                    )
                )
                if proba:
                    probs = np.zeros((n, C), dtype=np.float64)
                    if (~nan_mask).any():
                        probs[~nan_mask] = _softmax(log_joint[~nan_mask])
                    for i in range(C):
                        arrays.append(
                            pa.array(
                                probs[:, i],
                                type=pa.float64(),
                                mask=nan_mask if has_nan else None,
                            )
                        )
                yield pa.RecordBatch.from_arrays(arrays, schema=out_schema)

        new_ds = Dataset.from_batches(
            out_schema, _iter_pred(), X._new_dataset_dir()
        )
        return CadwDataFrame(
            new_ds,
            memory_guard=X._memory_guard,
            spill_dir=X._spill_dir,
        )

    def to_dict(self) -> dict:
        return {
            "variant": "gaussian",
            "classes": self.classes_.tolist(),
            "class_prior": self.class_prior_.tolist(),
            "theta": self.theta_.tolist(),
            "var": self.var_.tolist(),
            "feature_names": list(self.feature_names_),
            "target_col": self.target_col_,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "GaussianNB":
        return cls(
            classes_=np.asarray(d["classes"], dtype=np.float64),
            class_prior_=np.asarray(d["class_prior"], dtype=np.float64),
            theta_=np.asarray(d["theta"], dtype=np.float64),
            var_=np.asarray(d["var"], dtype=np.float64),
            feature_names_=list(d["feature_names"]),
            target_col_=str(d["target_col"]),
            fitted_=True,
        )


@dataclass
class MultinomialNB:
    """Multinomial Naive Bayes (for counts; e.g., bag-of-words)."""

    classes_: np.ndarray
    class_prior_: np.ndarray
    feature_log_prob_: np.ndarray
    feature_count_: np.ndarray
    feature_names_: list
    target_col_: str
    alpha_: float
    variant_: str = "multinomial"
    fitted_: bool = True

    def state_nbytes(self) -> int:
        if not self.fitted_:
            return 0
        cols_b = sum(len(c) + 56 for c in self.feature_names_) + 64
        return int(
            self.classes_.nbytes
            + self.class_prior_.nbytes
            + self.feature_log_prob_.nbytes
            + self.feature_count_.nbytes
            + cols_b
            + 256
        )

    def _log_joint_np(self, X: np.ndarray) -> np.ndarray:
        n = X.shape[0]
        C = len(self.classes_)
        log_prior = np.log(self.class_prior_ + 1e-300)
        log_joint = np.empty((n, C), dtype=np.float64)
        for c in range(C):
            log_joint[:, c] = log_prior[c] + X @ self.feature_log_prob_[c]
        return log_joint

    def predict_proba_numpy(self, X: np.ndarray) -> np.ndarray:
        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        return np.asarray(_softmax(self._log_joint_np(arr)), dtype=np.float64)

    def predict_numpy(self, X: np.ndarray) -> np.ndarray:
        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        return np.asarray(self.classes_[self._log_joint_np(arr).argmax(axis=1)])

    def predict_proba(self, X):
        if isinstance(X, np.ndarray):
            return self.predict_proba_numpy(X)
        return _MultinomialPredictMixin._predict_df(self, X, proba=True)

    def predict(self, X):
        if isinstance(X, np.ndarray):
            return self.predict_numpy(X)
        return _MultinomialPredictMixin._predict_df(self, X, proba=False)

    def to_dict(self) -> dict:
        return {
            "variant": "multinomial",
            "classes": self.classes_.tolist(),
            "class_prior": self.class_prior_.tolist(),
            "feature_log_prob": self.feature_log_prob_.tolist(),
            "feature_count": self.feature_count_.tolist(),
            "feature_names": list(self.feature_names_),
            "target_col": self.target_col_,
            "alpha": float(self.alpha_),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "MultinomialNB":
        return cls(
            classes_=np.asarray(d["classes"], dtype=np.float64),
            class_prior_=np.asarray(d["class_prior"], dtype=np.float64),
            feature_log_prob_=np.asarray(d["feature_log_prob"], dtype=np.float64),
            feature_count_=np.asarray(d["feature_count"], dtype=np.float64),
            feature_names_=list(d["feature_names"]),
            target_col_=str(d["target_col"]),
            alpha_=float(d["alpha"]),
            fitted_=True,
        )

@dataclass
class BernoulliNB:
    """Bernoulli Naive Bayes (for binary features)."""

    classes_: np.ndarray
    class_prior_: np.ndarray
    feature_log_prob_: np.ndarray
    feature_log_neg_prob_: np.ndarray
    feature_count_: np.ndarray
    feature_names_: list
    target_col_: str
    alpha_: float
    variant_: str = "bernoulli"
    fitted_: bool = True

    def state_nbytes(self) -> int:
        if not self.fitted_:
            return 0
        cols_b = sum(len(c) + 56 for c in self.feature_names_) + 64
        return int(
            self.classes_.nbytes
            + self.class_prior_.nbytes
            + self.feature_log_prob_.nbytes
            + self.feature_log_neg_prob_.nbytes
            + self.feature_count_.nbytes
            + cols_b
            + 256
        )

    def _log_joint_np(self, X: np.ndarray) -> np.ndarray:
        n = X.shape[0]
        C = len(self.classes_)
        log_prior = np.log(self.class_prior_ + 1e-300)
        Xb = (X > 0.5).astype(np.float64)
        log_joint = np.empty((n, C), dtype=np.float64)
        for c in range(C):
            log_joint[:, c] = (
                log_prior[c]
                + Xb @ self.feature_log_prob_[c]
                + (1.0 - Xb) @ self.feature_log_neg_prob_[c]
            )
        return log_joint

    def predict_proba_numpy(self, X: np.ndarray) -> np.ndarray:
        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        return np.asarray(_softmax(self._log_joint_np(arr)), dtype=np.float64)

    def predict_numpy(self, X: np.ndarray) -> np.ndarray:
        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        return np.asarray(self.classes_[self._log_joint_np(arr).argmax(axis=1)])

    def predict_proba(self, X):
        if isinstance(X, np.ndarray):
            return self.predict_proba_numpy(X)
        return _MultinomialPredictMixin._predict_df(self, X, proba=True)

    def predict(self, X):
        if isinstance(X, np.ndarray):
            return self.predict_numpy(X)
        return _MultinomialPredictMixin._predict_df(self, X, proba=False)

    def to_dict(self) -> dict:
        return {
            "variant": "bernoulli",
            "classes": self.classes_.tolist(),
            "class_prior": self.class_prior_.tolist(),
            "feature_log_prob": self.feature_log_prob_.tolist(),
            "feature_log_neg_prob": self.feature_log_neg_prob_.tolist(),
            "feature_count": self.feature_count_.tolist(),
            "feature_names": list(self.feature_names_),
            "target_col": self.target_col_,
            "alpha": float(self.alpha_),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "BernoulliNB":
        return cls(
            classes_=np.asarray(d["classes"], dtype=np.float64),
            class_prior_=np.asarray(d["class_prior"], dtype=np.float64),
            feature_log_prob_=np.asarray(d["feature_log_prob"], dtype=np.float64),
            feature_log_neg_prob_=np.asarray(
                d["feature_log_neg_prob"], dtype=np.float64
            ),
            feature_count_=np.asarray(d["feature_count"], dtype=np.float64),
            feature_names_=list(d["feature_names"]),
            target_col_=str(d["target_col"]),
            alpha_=float(d["alpha"]),
            fitted_=True,
        )


class _MultinomialPredictMixin:
    """Shared predict_df for Multinomial/Bernoulli."""

    @staticmethod
    def _predict_df(model, X, *, proba: bool, batch_size: Optional[int] = None):
        from cadw.dataframe import CadwDataFrame
        from cadw.dataset import Dataset

        if not isinstance(X, CadwDataFrame):
            raise TypeError(
                f"predict: X must be np.ndarray or CadwDataFrame; "
                f"got {type(X).__name__}"
            )
        for c in model.feature_names_:
            if c not in X.columns:
                raise KeyError(f"predict: column {c!r} not in df")

        C = len(model.classes_)
        target = model.target_col_
        pred_col = f"{target}_pred"
        prob_cols = [f"{target}_prob_{i}" for i in range(C)]
        orig_schema = X._dataset.schema
        assert orig_schema is not None
        out_fields = [orig_schema.field(c) for c in X._columns]
        out_fields.append(pa.field(pred_col, pa.float64(), nullable=True))
        if proba:
            for pc in prob_cols:
                out_fields.append(pa.field(pc, pa.float64(), nullable=True))
        out_schema = pa.schema(out_fields)

        def _iter_pred():
            for b in X._iter_filtered_batches(batch_size=batch_size):
                Xm = _stack_numeric(b, model.feature_names_)
                n = Xm.shape[0]
                nan_rows = np.isnan(Xm).any(axis=1)
                log_joint = np.full((n, C), -np.inf, dtype=np.float64)
                if (~nan_rows).any():
                    log_joint[~nan_rows] = model._log_joint_np(Xm[~nan_rows])
                idx = log_joint.argmax(axis=1).astype(np.int64)
                pred_vals = model.classes_[idx]
                arrays = [b.column(c) for c in X._columns]
                nan_mask = np.asarray(nan_rows, dtype=np.bool_)
                has_nan = bool(nan_mask.any())
                arrays.append(
                    pa.array(
                        pred_vals,
                        type=pa.float64(),
                        mask=nan_mask if has_nan else None,
                    )
                )
                if proba:
                    probs = np.zeros((n, C), dtype=np.float64)
                    if (~nan_mask).any():
                        probs[~nan_mask] = _softmax(log_joint[~nan_mask])
                    for i in range(C):
                        arrays.append(
                            pa.array(
                                probs[:, i],
                                type=pa.float64(),
                                mask=nan_mask if has_nan else None,
                            )
                        )
                yield pa.RecordBatch.from_arrays(arrays, schema=out_schema)

        new_ds = Dataset.from_batches(
            out_schema, _iter_pred(), X._new_dataset_dir()
        )
        return CadwDataFrame(
            new_ds,
            memory_guard=X._memory_guard,
            spill_dir=X._spill_dir,
        )

# ============ fit entry points ============

def _check_X_non_negative(df, X_cols) -> None:
    """Multinomial NB requires X >= 0 (counts). 1-pass, cheap."""
    import pyarrow.compute as pc

    for b in df._iter_filtered_batches():
        for c in X_cols:
            col = b.column(c)
            min_val = pc.min(col, skip_nulls=True).as_py()
            if min_val is not None and min_val < 0:
                raise ValueError(
                    f"fit_multinomial_nb: X column {c!r} has negative "
                    f"value {min_val}; counts must be >= 0"
                )


def _validate_common(df, X_cols, y_col):
    if isinstance(X_cols, str):
        X_cols = [X_cols]
    else:
        X_cols = list(X_cols)
    if not X_cols:
        raise ValueError("fit_naive_bayes: X_cols must be non-empty")
    if y_col in X_cols:
        raise ValueError(
            f"fit_naive_bayes: target {y_col!r} must not be in X_cols"
        )
    for c in X_cols + [y_col]:
        if c not in df.columns:
            raise KeyError(f"fit_naive_bayes: column {c!r} not in df")
    schema = df._dataset.schema
    assert schema is not None
    for c in X_cols + [y_col]:
        t = schema.field(c).type
        if not (pa.types.is_integer(t) or pa.types.is_floating(t)):
            raise TypeError(
                f"fit_naive_bayes: column {c!r} has type {t}; "
                f"numeric required (use encode_categorical for strings)"
            )
    return X_cols


def _class_prior(n_c: np.ndarray) -> np.ndarray:
    total = int(n_c.sum())
    if total == 0:
        raise ValueError("fit_naive_bayes: no valid rows")
    return n_c.astype(np.float64) / total


def fit_gaussian_nb(
    df,
    X_cols,
    y_col: str,
    *,
    var_smoothing: float = 1e-9,
    memory_guard: Optional[MemoryGuard] = None,
    batch_size: "int | None" = None,
) -> GaussianNB:
    """Gaussian Naive Bayes (continuous X)."""
    X_cols = _validate_common(df, X_cols, y_col)
    if var_smoothing < 0:
        raise ValueError(f"var_smoothing must be >= 0; got {var_smoothing}")
    mg = memory_guard or df._memory_guard
    op = _GaussianStatsOp(X_cols, y_col)
    from cadw.ml._memory_estimate import derive_batch_size

    bs = derive_batch_size(op, df, mg, batch_size)
    res = reduce(df._iter_filtered_batches(batch_size=bs), op, mg, log=False)
    classes = res["classes"]
    n_c = res["n_c"]
    mean = res["mean"]
    var = res["var"]
    if len(classes) == 0 or n_c.sum() == 0:
        raise ValueError("fit_gaussian_nb: no valid rows")
    max_var = float(var.max()) if var.size > 0 else 0.0
    epsilon = var_smoothing * (max_var if max_var > 0 else 1.0)
    var = var + epsilon
    from cadw.ml._logging import log_fit

    log_fit(
        "naive_bayes.gaussian",
        state_bytes=int(mean.nbytes + var.nbytes + n_c.nbytes),
    )
    return GaussianNB(
        classes_=classes,
        class_prior_=_class_prior(n_c),
        theta_=mean,
        var_=var,
        feature_names_=list(X_cols),
        target_col_=y_col,
    )


def fit_multinomial_nb(
    df,
    X_cols,
    y_col: str,
    *,
    alpha: float = 1.0,
    memory_guard: Optional[MemoryGuard] = None,
    batch_size: "int | None" = None,
) -> MultinomialNB:
    """Multinomial Naive Bayes (X >= 0 counts)."""
    X_cols = _validate_common(df, X_cols, y_col)
    if alpha < 0:
        raise ValueError(f"alpha must be >= 0; got {alpha}")
    mg = memory_guard or df._memory_guard
    _check_X_non_negative(df, X_cols)
    op = _MultinomialStatsOp(X_cols, y_col)
    from cadw.ml._memory_estimate import derive_batch_size

    bs = derive_batch_size(op, df, mg, batch_size)
    res = reduce(df._iter_filtered_batches(batch_size=bs), op, mg, log=False)
    classes = res["classes"]
    n_c = res["n_c"]
    feature_sum = res["feature_sum"]
    if len(classes) == 0 or n_c.sum() == 0:
        raise ValueError("fit_multinomial_nb: no valid rows")
    smoothed = feature_sum + alpha
    denom = smoothed.sum(axis=1, keepdims=True)
    feature_log_prob = np.log(smoothed / denom)
    from cadw.ml._logging import log_fit

    log_fit(
        "naive_bayes.multinomial",
        state_bytes=int(feature_sum.nbytes + n_c.nbytes),
    )
    return MultinomialNB(
        classes_=classes,
        class_prior_=_class_prior(n_c),
        feature_log_prob_=feature_log_prob,
        feature_count_=feature_sum,
        feature_names_=list(X_cols),
        target_col_=y_col,
        alpha_=float(alpha),
    )


def fit_bernoulli_nb(
    df,
    X_cols,
    y_col: str,
    *,
    alpha: float = 1.0,
    memory_guard: Optional[MemoryGuard] = None,
    batch_size: "int | None" = None,
) -> BernoulliNB:
    """Bernoulli Naive Bayes (X in {0,1}; X > 0.5 → 1)."""
    X_cols = _validate_common(df, X_cols, y_col)
    if alpha < 0:
        raise ValueError(f"alpha must be >= 0; got {alpha}")
    mg = memory_guard or df._memory_guard
    op = _BernoulliStatsOp(X_cols, y_col)
    from cadw.ml._memory_estimate import derive_batch_size

    bs = derive_batch_size(op, df, mg, batch_size)
    res = reduce(df._iter_filtered_batches(batch_size=bs), op, mg, log=False)
    classes = res["classes"]
    n_c = res["n_c"]
    count_ones = res["count_ones"]
    if len(classes) == 0 or n_c.sum() == 0:
        raise ValueError("fit_bernoulli_nb: no valid rows")
    denom = n_c[:, None] + 2.0 * alpha
    p = (count_ones + alpha) / denom
    feature_log_prob = np.log(p)
    feature_log_neg_prob = np.log(1.0 - p)
    from cadw.ml._logging import log_fit

    log_fit(
        "naive_bayes.bernoulli",
        state_bytes=int(count_ones.nbytes + n_c.nbytes),
    )
    return BernoulliNB(
        classes_=classes,
        class_prior_=_class_prior(n_c),
        feature_log_prob_=feature_log_prob,
        feature_log_neg_prob_=feature_log_neg_prob,
        feature_count_=count_ones,
        feature_names_=list(X_cols),
        target_col_=y_col,
        alpha_=float(alpha),
    )


# ============ Pipeline Model Steps (Pattern C) ============

class _BaseNBStep(Model):
    """Shared base for Naive Bayes Pipeline Model steps (Pattern C — публичное numpy-ядро)."""

    is_barrier = True

    def __init__(
        self,
        X_cols: Optional[Sequence[str] | str] = None,
        y_col: Optional[str] = None,
        *,
        batch_size: Optional[int] = None,
    ) -> None:
        if isinstance(X_cols, str):
            self._X_cols: Optional[list[str]] = [X_cols]
        elif X_cols is not None:
            self._X_cols = list(X_cols)
        else:
            self._X_cols = None
        self._y_col: Optional[str] = str(y_col) if y_col is not None else None
        self._batch_size = batch_size
        self._model = None

    @property
    def model_(self):
        return self._model

    def _resolve_cols(self, df, target=None) -> tuple[list[str], str]:
        y_c = self._y_col if self._y_col is not None else target
        if y_c is None:
            raise ValueError(f"{type(self).__name__}: y_col (or target) is required")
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
            raise ValueError(f"{type(self).__name__}: X_cols must be non-empty")
        return cols, str(y_c)

    def predict_numpy(self, X: np.ndarray) -> np.ndarray:
        self._ensure_ready_for("predict_numpy")
        assert self._model is not None
        return np.asarray(self._model.predict_numpy(X))

    def predict_proba_numpy(self, X: np.ndarray) -> np.ndarray:
        self._ensure_ready_for("predict_proba_numpy")
        assert self._model is not None
        return np.asarray(self._model.predict_proba_numpy(X), dtype=np.float64)

    def state_bytes(self) -> int:
        if self._model is None:
            return 0
        return int(self._model.state_nbytes())


class GaussianNBClassifier(_BaseNBStep):
    """Gaussian Naive Bayes classifier step.

    Pattern C — публичное numpy-ядро.
    Wraps `fit_gaussian_nb` and `GaussianNB` for Pipeline and standalone Step usage.
    """
    cadw_function = "fit_gaussian_nb"

    def __init__(
        self,
        X_cols: Optional[Sequence[str] | str] = None,
        y_col: Optional[str] = None,
        *,
        var_smoothing: float = 1e-9,
        batch_size: Optional[int] = None,
    ) -> None:
        super().__init__(X_cols, y_col, batch_size=batch_size)
        self._var_smoothing = float(var_smoothing)

    def fit(self, df, target=None, *, memory_guard: Optional[MemoryGuard] = None):
        cols, y_c = self._resolve_cols(df, target=target)
        self._X_cols = cols
        self._y_col = y_c
        mg = memory_guard if memory_guard is not None else getattr(df, "_memory_guard", None)
        self._model = fit_gaussian_nb(
            df,
            cols,
            y_c,
            var_smoothing=self._var_smoothing,
            memory_guard=mg,
            batch_size=self._batch_size,
        )
        self._fitted_ = True
        return self

    def predict(self, df):
        self._ensure_ready_for("predict")
        assert self._model is not None and self._X_cols is not None
        self._ensure_input_columns(self._X_cols, df._columns, operation="predict")
        return self._model._predict_df(df, proba=False, batch_size=self._batch_size)

    def to_dict(self) -> dict:
        out = {
            "X_cols": self._X_cols,
            "y_col": self._y_col,
            "var_smoothing": self._var_smoothing,
            "batch_size": self._batch_size,
        }
        if self._model is not None:
            out["state"] = self._model.to_dict()
        return out

    @classmethod
    def from_dict(cls, d: dict) -> "GaussianNBClassifier":
        step = cls(
            X_cols=d.get("X_cols"),
            y_col=d.get("y_col"),
            var_smoothing=d.get("var_smoothing", 1e-9),
            batch_size=d.get("batch_size"),
        )
        st = d.get("state")
        if st is not None:
            step._model = GaussianNB.from_dict(st)
            step._fitted_ = True
        return step


class MultinomialNBClassifier(_BaseNBStep):
    """Multinomial Naive Bayes classifier step.

    Pattern C — публичное numpy-ядро.
    Wraps `fit_multinomial_nb` and `MultinomialNB` for Pipeline and standalone Step usage.
    """
    cadw_function = "fit_multinomial_nb"

    def __init__(
        self,
        X_cols: Optional[Sequence[str] | str] = None,
        y_col: Optional[str] = None,
        *,
        alpha: float = 1.0,
        batch_size: Optional[int] = None,
    ) -> None:
        super().__init__(X_cols, y_col, batch_size=batch_size)
        self._alpha = float(alpha)

    def fit(self, df, target=None, *, memory_guard: Optional[MemoryGuard] = None):
        cols, y_c = self._resolve_cols(df, target=target)
        self._X_cols = cols
        self._y_col = y_c
        mg = memory_guard if memory_guard is not None else getattr(df, "_memory_guard", None)
        self._model = fit_multinomial_nb(
            df,
            cols,
            y_c,
            alpha=self._alpha,
            memory_guard=mg,
            batch_size=self._batch_size,
        )
        self._fitted_ = True
        return self

    def predict(self, df):
        self._ensure_ready_for("predict")
        assert self._model is not None and self._X_cols is not None
        self._ensure_input_columns(self._X_cols, df._columns, operation="predict")
        return _MultinomialPredictMixin._predict_df(
            self._model, df, proba=False, batch_size=self._batch_size
        )

    def predict_proba(self, df):
        self._ensure_ready_for("predict_proba")
        assert self._model is not None and self._X_cols is not None
        self._ensure_input_columns(self._X_cols, df._columns, operation="predict_proba")
        return _MultinomialPredictMixin._predict_df(
            self._model, df, proba=True, batch_size=self._batch_size
        )

    def estimate_state_bytes(self, dc) -> int:
        from cadw.core.yaml_formula_model import estimate_card_state_bytes

        d = len(self._X_cols) if self._X_cols is not None else max(1, len(dc.schema) - 1)
        return int(
            estimate_card_state_bytes("fit_multinomial_nb", dc, d_override=d, C=2)
        )

    def to_dict(self) -> dict:
        out = {
            "X_cols": self._X_cols,
            "y_col": self._y_col,
            "alpha": self._alpha,
            "batch_size": self._batch_size,
        }
        if self._model is not None:
            out["state"] = self._model.to_dict()
        return out

    @classmethod
    def from_dict(cls, d: dict) -> "MultinomialNBClassifier":
        step = cls(
            X_cols=d.get("X_cols"),
            y_col=d.get("y_col"),
            alpha=d.get("alpha", 1.0),
            batch_size=d.get("batch_size"),
        )
        st = d.get("state")
        if st is not None:
            step._model = MultinomialNB.from_dict(st)
            step._fitted_ = True
        return step


class BernoulliNBClassifier(_BaseNBStep):
    """Bernoulli Naive Bayes classifier step.

    Pattern C — публичное numpy-ядро.
    Wraps `fit_bernoulli_nb` and `BernoulliNB` for Pipeline and standalone Step usage.
    """
    cadw_function = "fit_bernoulli_nb"

    def __init__(
        self,
        X_cols: Optional[Sequence[str] | str] = None,
        y_col: Optional[str] = None,
        *,
        alpha: float = 1.0,
        batch_size: Optional[int] = None,
    ) -> None:
        super().__init__(X_cols, y_col, batch_size=batch_size)
        self._alpha = float(alpha)

    def fit(self, df, target=None, *, memory_guard: Optional[MemoryGuard] = None):
        cols, y_c = self._resolve_cols(df, target=target)
        self._X_cols = cols
        self._y_col = y_c
        mg = memory_guard if memory_guard is not None else getattr(df, "_memory_guard", None)
        self._model = fit_bernoulli_nb(
            df,
            cols,
            y_c,
            alpha=self._alpha,
            memory_guard=mg,
            batch_size=self._batch_size,
        )
        self._fitted_ = True
        return self

    def predict(self, df):
        self._ensure_ready_for("predict")
        assert self._model is not None and self._X_cols is not None
        self._ensure_input_columns(self._X_cols, df._columns, operation="predict")
        return _MultinomialPredictMixin._predict_df(
            self._model, df, proba=False, batch_size=self._batch_size
        )

    def predict_proba(self, df):
        self._ensure_ready_for("predict_proba")
        assert self._model is not None and self._X_cols is not None
        self._ensure_input_columns(self._X_cols, df._columns, operation="predict_proba")
        return _MultinomialPredictMixin._predict_df(
            self._model, df, proba=True, batch_size=self._batch_size
        )

    def estimate_state_bytes(self, dc) -> int:
        from cadw.core.yaml_formula_model import estimate_card_state_bytes

        d = len(self._X_cols) if self._X_cols is not None else max(1, len(dc.schema) - 1)
        return int(
            estimate_card_state_bytes("fit_bernoulli_nb", dc, d_override=d, C=2)
        )

    def to_dict(self) -> dict:
        out = {
            "X_cols": self._X_cols,
            "y_col": self._y_col,
            "alpha": self._alpha,
            "batch_size": self._batch_size,
        }
        if self._model is not None:
            out["state"] = self._model.to_dict()
        return out

    @classmethod
    def from_dict(cls, d: dict) -> "BernoulliNBClassifier":
        step = cls(
            X_cols=d.get("X_cols"),
            y_col=d.get("y_col"),
            alpha=d.get("alpha", 1.0),
            batch_size=d.get("batch_size"),
        )
        st = d.get("state")
        if st is not None:
            step._model = BernoulliNB.from_dict(st)
            step._fitted_ = True
        return step


def _register_naive_bayes():
    """Register Naive Bayes Model steps with Pipeline step registry."""
    try:
        from cadw.pipeline import register_step_type
    except Exception:
        return
    for cls in (GaussianNBClassifier, MultinomialNBClassifier, BernoulliNBClassifier):
        try:
            register_step_type(cls.__name__, cls)
        except Exception:
            pass


_register_naive_bayes()

