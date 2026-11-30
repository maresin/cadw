"""Permutation Feature Importance (D.6.3, Phase D, v0.9.31).

Reference: L. Breiman, *Random Forests*, Machine Learning 45, 2001,
    section "Variable importance". See sklearn.inspection.permutation_importance
    (BSD) for the modern reference implementation.
Design: docs/decisions/d6_3_permutation_importance.md.

Model-agnostic feature attribution. Samples `max_samples` rows via
reservoir sampling (state independent of N), shuffles one column at a
time and recomputes the score. Any model with `predict(np.ndarray)` works.
"""
from __future__ import annotations

import sys as _sys
from typing import Any, Optional, Sequence

import numpy as np
import pyarrow as pa

from cadw.core.memory_guard import MemoryGuard
from cadw.dataset import Dataset
from cadw.ml._logging import log_fit
from cadw.steps.base import StatefulTransformer


def _r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    if ss_tot == 0:
        return 0.0
    return 1.0 - ss_res / ss_tot


def _accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.asarray(y_true) == np.asarray(y_pred)))


def _sample_Xy(df, cols, y_col, S, rng, memory_guard, batch_size: Optional[int] = None):
    """Reservoir sample S rows of X (and y). Returns (X, y)."""
    mg = memory_guard or getattr(df, "_memory_guard", None) or MemoryGuard(max_memory_mb=64)
    mg.check_state(int(S) * (len(cols) + 1) * 8, name="permimp.sample_state")
    X = np.empty((S, len(cols)), dtype=np.float64)
    y = None if y_col is None else np.empty(S, dtype=np.float64)
    n_seen = 0
    n_filled = 0
    for b in df._iter_filtered_batches(batch_size=batch_size):
        mg.check_batch(b, name="permimp.sample", extra_factor=3.0)
        arrays = []
        for c in cols:
            arr = b.column(c)
            if not (pa.types.is_integer(arr.type) or pa.types.is_floating(arr.type)):
                raise TypeError(f"permutation_importance: X column {c!r} must be numeric")
            arrays.append(arr.cast(pa.float64(), safe=False).to_numpy(zero_copy_only=False))
        X_b = np.column_stack(arrays)
        mask = np.asarray(~np.isnan(X_b).any(axis=1), dtype=bool)
        y_b: Optional[np.ndarray] = None
        if y_col is not None:
            yarr = b.column(y_col)
            y_np = yarr.cast(pa.float64(), safe=False).to_numpy(zero_copy_only=False)
            y_b = y_np
            mask = mask & np.asarray(~np.isnan(y_np), dtype=bool)
        n_rows_b = int(X_b.shape[0])
        for i in range(n_rows_b):
            if not bool(mask[i]):
                continue
            if n_filled < S:
                X[n_filled] = X_b[i]
                if y is not None and y_b is not None:
                    y[n_filled] = y_b[i]
                n_filled += 1
            else:
                j = int(rng.randint(0, n_seen + 1))
                if j < S:
                    X[j] = X_b[i]
                    if y is not None and y_b is not None:
                        y[j] = y_b[i]
            n_seen += 1
    return X[:n_filled], (y[:n_filled] if y is not None else None)


def _resolve_predict_fn(estimator: Any):
    """Return a callable `X_ndarray -> y_pred_ndarray` from a Step or Model."""
    if estimator is None:
        raise ValueError("PermutationImportance: estimator is required for fit()")
    if hasattr(estimator, "predict_numpy") and callable(estimator.predict_numpy):
        return estimator.predict_numpy
    inner = getattr(estimator, "model_", None) or getattr(estimator, "_model", None)
    if inner is not None:
        if hasattr(inner, "predict_numpy") and callable(inner.predict_numpy):
            return inner.predict_numpy
        if hasattr(inner, "predict") and callable(inner.predict):
            return inner.predict
    if hasattr(estimator, "predict") and callable(estimator.predict):
        return estimator.predict
    raise TypeError(
        "PermutationImportance: estimator must expose predict_numpy(ndarray) or predict(ndarray)"
    )


def permutation_importance(
    model, df, X_cols: Sequence[str], *,
    y_col: Optional[str] = None,
    n_repeats: int = 5,
    max_samples: int = 1000,
    metric: str = "auto",
    random_state: Optional[int] = None,
    memory_guard: Optional[MemoryGuard] = None,
) -> pa.Table:
    """Model-agnostic permutation feature importance.

    Parameters
    ----------
    model          Any object with predict(np.ndarray) -> np.ndarray.
    df             CadwDataFrame (iterated in batches, bounded sample).
    X_cols         Columns fed to model.predict as a matrix.
    y_col          Target column, or None (prediction-shift mode).
    n_repeats      Shuffles per feature.
    max_samples    Sample cap (state is O(max_samples * (d + 1))).
    metric         "auto" | "r2" | "accuracy" | "shift" | None.
    """
    if not X_cols:
        raise ValueError("permutation_importance: X_cols must be non-empty")
    if max_samples < 2:
        raise ValueError("permutation_importance: max_samples must be >= 2")
    if n_repeats < 1:
        raise ValueError("permutation_importance: n_repeats must be >= 1")

    rng = np.random.RandomState(0 if random_state is None else int(random_state))
    X, y = _sample_Xy(df, list(X_cols), y_col, int(max_samples), rng, memory_guard)
    if int(X.shape[0]) < 2:
        raise ValueError("permutation_importance: fewer than 2 valid rows")

    # Metric selection
    if metric in ("auto", None):
        metric = "r2" if y is not None else "shift"
    if metric == "r2" and y is None:
        raise ValueError("permutation_importance: metric='r2' requires y_col")
    if metric == "accuracy" and y is None:
        raise ValueError("permutation_importance: metric='accuracy' requires y_col")

    def score_fn(Xm, y_m):
        pred = np.asarray(model.predict(Xm)).ravel()
        if metric == "r2":
            return _r2(y_m, pred)
        if metric == "accuracy":
            return _accuracy(y_m, pred)
        if metric == "shift":
            return 0.0
        raise ValueError(f"permutation_importance: unknown metric {metric!r}")

    base_pred = np.asarray(model.predict(X)).ravel()
    if metric in ("r2", "accuracy"):
        base = score_fn(X, y)
    else:
        base = 0.0
        base_pred = np.asarray(model.predict(X)).ravel()

    d = int(X.shape[1])
    means = np.zeros(d, dtype=np.float64)
    stds = np.zeros(d, dtype=np.float64)

    for j in range(d):
        drops = np.empty(n_repeats, dtype=np.float64)
        for r in range(n_repeats):
            Xp = X.copy()
            rng.shuffle(Xp[:, j])
            if metric == "shift":
                shifted_pred = np.asarray(model.predict(Xp)).ravel()
                drops[r] = float(np.mean(np.abs(shifted_pred - base_pred)))
            else:
                drops[r] = base - score_fn(Xp, y)
        means[j] = drops.mean()
        stds[j] = drops.std()

    return pa.table({
        "feature": pa.array(list(X_cols), type=pa.string()),
        "importance_mean": pa.array(means, type=pa.float64()),
        "importance_std": pa.array(stds, type=pa.float64()),
    })

class PermutationImportance(StatefulTransformer):
    """Model-agnostic permutation feature importance & selection step (Pattern A — inline).

    - fit(df, target=None) -> self: reservoir-samples up to `max_samples` rows,
      shuffles each column in `X_cols` `n_repeats` times against `estimator`
      (any Step/Model with `predict_numpy` or `predict(ndarray)`), and stores
      `importances_mean_`, `importances_std_`, and `selected_`.
    - transform(df) -> CadwDataFrame: streams batches out-of-core keeping
      `selected_` features (filtered by `top_k` / `threshold` if configured, or
      all `X_cols` otherwise) plus any non-feature columns (such as target).
    - to_dict() / from_dict(d) — JSON-compatible state serialization.
    """
    _layer = "intrinsic"   # (n_sampled, d) via reservoir; n bounded by max_samples
    cadw_function = "permutation_importance"

    __slots__ = (
        "_estimator",
        "_X_cols",
        "_y_col",
        "_n_repeats",
        "_max_samples",
        "_metric",
        "_top_k",
        "_threshold",
        "_random_state",
        "_batch_size",
        "_importances_mean",
        "_importances_std",
        "_selected",
    )

    def __init__(
        self,
        estimator: Any = None,
        X_cols: Optional[Sequence[str]] = None,
        y_col: Optional[str] = None,
        *,
        n_repeats: int = 5,
        max_samples: int = 1000,
        metric: str = "auto",
        top_k: Optional[int] = None,
        threshold: Optional[float] = None,
        random_state: Optional[int] = None,
        batch_size: Optional[int] = None,
    ) -> None:
        if int(max_samples) < 2:
            raise ValueError("PermutationImportance: max_samples must be >= 2")
        if int(n_repeats) < 1:
            raise ValueError("PermutationImportance: n_repeats must be >= 1")
        if isinstance(X_cols, str):
            X_cols = [X_cols]

        self._estimator: Any = estimator
        self._X_cols: Optional[list[str]] = (
            list(X_cols) if X_cols is not None else None
        )
        self._y_col: Optional[str] = y_col
        self._n_repeats = int(n_repeats)
        self._max_samples = int(max_samples)
        self._metric = str(metric)
        self._top_k: Optional[int] = int(top_k) if top_k is not None else None
        self._threshold: Optional[float] = (
            float(threshold) if threshold is not None else None
        )
        self._random_state = random_state
        self._batch_size = batch_size

        self._importances_mean: Optional[np.ndarray] = None
        self._importances_std: Optional[np.ndarray] = None
        self._selected: list[str] = []

    @property
    def importances_mean_(self) -> Optional[np.ndarray]:
        return self._importances_mean

    @property
    def importances_std_(self) -> Optional[np.ndarray]:
        return self._importances_std

    @property
    def selected_(self) -> list[str]:
        return list(self._selected)

    @property
    def feature_cols_(self) -> list[str]:
        return list(self._X_cols) if self._X_cols is not None else []

    def _resolve_cols(self, df, target=None) -> tuple[list[str], Optional[str]]:
        y_c = self._y_col if self._y_col is not None else target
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
            raise ValueError("PermutationImportance: X_cols must be non-empty")
        for c in cols:
            if c not in df._columns:
                raise KeyError(
                    f"PermutationImportance: column {c!r} not in {df._columns}"
                )
        if y_c is not None and y_c not in df._columns:
            raise KeyError(
                f"PermutationImportance: column {y_c!r} not in {df._columns}"
            )
        return cols, y_c

    def fit(self, df, target=None, *, memory_guard: Optional[MemoryGuard] = None):
        predict_fn = _resolve_predict_fn(self._estimator)
        cols, y_c = self._resolve_cols(df, target=target)
        self._X_cols = cols
        self._y_col = y_c

        mg = memory_guard if memory_guard is not None else getattr(df, "_memory_guard", None)
        rng = np.random.RandomState(
            0 if self._random_state is None else int(self._random_state)
        )
        X, y = _sample_Xy(
            df,
            cols,
            y_c,
            self._max_samples,
            rng,
            mg,
            batch_size=self._batch_size,
        )
        if int(X.shape[0]) < 2:
            raise ValueError("PermutationImportance: fewer than 2 valid rows")

        metric = self._metric
        if metric in ("auto", "None"):
            metric = "r2" if y is not None else "shift"
        if metric in ("r2", "accuracy") and y is None:
            raise ValueError(f"PermutationImportance: metric={metric!r} requires y_col")

        def score_fn(Xm: np.ndarray, y_m: Optional[np.ndarray]) -> float:
            pred = np.asarray(predict_fn(Xm)).ravel()
            if metric == "r2":
                assert y_m is not None
                return _r2(y_m, pred)
            if metric == "accuracy":
                assert y_m is not None
                return _accuracy(y_m, pred)
            if metric == "shift":
                return 0.0
            raise ValueError(f"PermutationImportance: unknown metric {metric!r}")

        base_pred = np.asarray(predict_fn(X)).ravel()
        base = score_fn(X, y) if metric in ("r2", "accuracy") else 0.0

        d = int(X.shape[1])
        means = np.zeros(d, dtype=np.float64)
        stds = np.zeros(d, dtype=np.float64)

        for j in range(d):
            drops = np.empty(self._n_repeats, dtype=np.float64)
            for r in range(self._n_repeats):
                Xp = X.copy()
                rng.shuffle(Xp[:, j])
                if metric == "shift":
                    shifted_pred = np.asarray(predict_fn(Xp)).ravel()
                    drops.put(r, float(np.mean(np.abs(shifted_pred - base_pred))))
                else:
                    drops.put(r, float(base - score_fn(Xp, y)))
            means.put(j, float(drops.mean()))
            stds.put(j, float(drops.std()))

        order = list(np.argsort(-means))
        if self._threshold is not None:
            selected = [cols[j] for j in order if float(means.take(j)) >= self._threshold]
            if not selected and order:
                selected = [cols[int(order.copy().pop(0))]]
        elif self._top_k is not None:
            selected = [cols[j] for j in order[: max(1, self._top_k)]]
        else:
            selected = list(cols)

        self._importances_mean = means
        self._importances_std = stds
        self._selected = selected
        self._fitted_ = True

        try:
            log_fit("permutation_importance", state_bytes=self.state_bytes())
        except Exception:
            pass
        return self

    def transform(self, df):
        self._ensure_ready_for("transform")
        assert self._X_cols is not None
        self._ensure_input_columns(
            self._selected, df._columns, operation="transform"
        )
        feat_set = set(self._X_cols)
        keep_cols: list[str] = []
        selected_inserted = False
        for c in df._columns:
            if c in feat_set:
                if not selected_inserted:
                    keep_cols.extend(self._selected)
                    selected_inserted = True
            else:
                keep_cols.append(c)
        if not selected_inserted:
            keep_cols.extend(self._selected)

        orig_schema = df._dataset.schema
        assert orig_schema is not None
        out_schema = pa.schema([orig_schema.field(c) for c in keep_cols])
        mg = getattr(df, "_memory_guard", None)

        def _iter_out():
            for b in df._iter_filtered_batches(batch_size=self._batch_size):
                if mg is not None and hasattr(mg, "check_batch"):
                    mg.check_batch(
                        b, name="permutation_importance.transform", extra_factor=3.0
                    )
                yield b.select(keep_cols)

        new_ds = Dataset.from_batches(
            out_schema, _iter_out(), df._new_dataset_dir()
        )
        return df.__class__(
            new_ds,
            memory_guard=df._memory_guard,
            spill_dir=df._spill_dir,
        )

    def estimate_state_bytes(self, dc) -> int:
        from cadw.core.yaml_formula_model import estimate_card_state_bytes

        d = len(self._X_cols) if self._X_cols is not None else max(1, len(dc.schema) - 1)
        try:
            return int(
                estimate_card_state_bytes(
                    "permutation_importance",
                    dc,
                    d_override=d,
                    max_samples=self._max_samples,
                )
            )
        except KeyError:
            return int(self._max_samples * (d + 1) * 8 + d * 16 + 128)

    def state_bytes(self) -> int:
        if not self._fitted_ or self._importances_mean is None or self._importances_std is None:
            return 0
        cols_b = sum(len(c) + 56 for c in (self._X_cols or ())) + 64
        sel_b = sum(len(c) + 56 for c in self._selected) + 64
        return int(
            cols_b
            + sel_b
            + self._importances_mean.nbytes
            + self._importances_std.nbytes
            + 64
        )

    def to_dict(self) -> dict:
        return {
            "X_cols": self._X_cols,
            "y_col": self._y_col,
            "n_repeats": self._n_repeats,
            "max_samples": self._max_samples,
            "metric": self._metric,
            "top_k": self._top_k,
            "threshold": self._threshold,
            "random_state": self._random_state,
            "batch_size": self._batch_size,
            "importances_mean": (
                self._importances_mean.tolist()
                if self._importances_mean is not None
                else None
            ),
            "importances_std": (
                self._importances_std.tolist()
                if self._importances_std is not None
                else None
            ),
            "selected": list(self._selected),
            "fitted": bool(self._fitted_),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "PermutationImportance":
        obj = cls(
            estimator=None,
            X_cols=d.get("X_cols"),
            y_col=d.get("y_col"),
            n_repeats=d.get("n_repeats", 5),
            max_samples=d.get("max_samples", 1000),
            metric=d.get("metric", "auto"),
            top_k=d.get("top_k"),
            threshold=d.get("threshold"),
            random_state=d.get("random_state"),
            batch_size=d.get("batch_size"),
        )
        if d.get("fitted") and d.get("importances_mean") is not None:
            obj._importances_mean = np.asarray(d["importances_mean"], dtype=np.float64)
            obj._importances_std = np.asarray(
                d.get("importances_std", d["importances_mean"]), dtype=np.float64
            )
            obj._selected = list(d.get("selected", []))
            obj._fitted_ = True
        return obj


def _register_permutation_importance():
    """Register PermutationImportance with Pipeline step registry."""
    try:
        from cadw.pipeline import register_step_type
    except Exception:
        return
    try:
        register_step_type(PermutationImportance.__name__, PermutationImportance)
    except Exception:
        pass


_register_permutation_importance()
