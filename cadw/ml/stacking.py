"""Stacking (k-fold OOC ensemble) infrastructure (v0.9.166, DEC-061).

Not a card — infrastructure function like `fit_ab_test`. Reused by
`ensemble_recommendation` recipes; do not duplicate per subtype
(DEC-050 level 3, DEC-052).

Algorithm (K-fold OOC stacking):
  Pass 1: KFold(stratify_by=y).split(df) -> for each fold, fit each
          base model on train, predict probability on test. Collect
          OOF predictions (n, n_base).
  Pass 2: fit meta-learner on OOF matrix + y (n, n_base+1).
  Pass 3: refit base models on full df (for downstream predict()).

OOC: pass 1 streams one fold at a time (O(n) filter per fold,
bounded by KFold). OOF matrix = n × n_base × f64 — bounded by n and
n_base (typical n_base <= 5, n=1e6 -> ~40 MB, fits weak machine).
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
import importlib
from typing import Any, Optional, Sequence

import numpy as np
import pyarrow as pa

from cadw.core.memory_guard import MemoryGuard, MemoryLimitExceeded
from cadw.core.spill import SpillDir
from cadw.cv import KFold
from cadw.dataset import Dataset
from cadw.steps.base import Model


_STACKING_HEADER = 256


@dataclass
class StackingModel:
    """Fitted k-fold stacker: base_models_ + meta_model_."""

    base_models_: list  # list[tuple[str, fitted_model]]
    meta_model_: Any
    feature_cols_: list
    meta_cols_: list
    y_col_: str
    task_: str
    n_folds_: int

    def state_nbytes(self) -> int:
        """Sum(base.state_nbytes) + meta.state_nbytes() + 256."""
        total = _STACKING_HEADER
        for _name, m in self.base_models_:
            fn_b = getattr(m, "state_nbytes", None)
            if callable(fn_b):
                try:
                    total += int(fn_b())  # type: ignore[arg-type]
                except Exception:
                    pass
        fn_m = getattr(self.meta_model_, "state_nbytes", None)
        if callable(fn_m):
            try:
                total += int(fn_m())  # type: ignore[arg-type]
            except Exception:
                pass
        return int(total)

    def _base_scores(self, df):
        """Score matrix (n, n_base) from base models on df."""
        cols = []
        for _name, m in self.base_models_:
            arr = _extract_scores(m, df, self.feature_cols_, self.task_)
            cols.append(np.asarray(arr, dtype=np.float64))
        if not cols:
            return np.zeros((0, 0))
        return np.column_stack(cols)

    def _meta_df(self, meta_X):
        tbl = {self.meta_cols_[i]: pa.array(meta_X[:, i], type=pa.float64())
               for i in range(len(self.meta_cols_))}
        from cadw import CadwDataFrame
        return CadwDataFrame.from_table(pa.table(tbl))

    def predict_proba(self, df, memory_guard=None) -> np.ndarray:
        """P(y=1|x) via stacked meta. task must be 'classification'."""
        if self.task_ != "classification":
            raise ValueError(
                "StackingModel.predict_proba requires task='classification'")
        meta_X = self._base_scores(df)
        meta_df = self._meta_df(meta_X)
        return _extract_scores(self.meta_model_, meta_df, self.meta_cols_,
                               self.task_)

    def predict(self, df, memory_guard=None) -> np.ndarray:
        """Stacked prediction (classification: 0/1 at 0.5 threshold;
        regression: point estimate)."""
        if self.task_ == "classification":
            return (self.predict_proba(df, memory_guard) >= 0.5).astype(np.int64)
        meta_X = self._base_scores(df)
        meta_df = self._meta_df(meta_X)
        return _extract_scores(self.meta_model_, meta_df, self.meta_cols_,
                               self.task_)


def _extract_scores(model, df, X_cols, task):
    """Get 1-D scores from model.predict_proba (classification) or
    model.predict (regression). Binary classification: P(y=1)."""
    if task == "classification":
        try:
            pred = model.predict_proba(df, X_cols=X_cols)
        except TypeError:
            pred = model.predict_proba(df)
    else:
        try:
            pred = model.predict(df, X_cols=X_cols)
        except TypeError:
            pred = model.predict(df)
    if isinstance(pred, np.ndarray):
        arr = np.asarray(pred, dtype=np.float64)
        if arr.ndim > 1 and arr.size > len(arr):
            arr = arr[:, -1]  # binary: take P(y=1) column (multiclass deferred)
        return arr
    # CadwDataFrame: last column holds score
    parts = []
    for b in pred._iter_filtered_batches():
        arr = b.column(b.num_columns - 1).to_numpy(zero_copy_only=False)
        parts.append(np.asarray(arr, dtype=np.float64))
    return np.concatenate(parts) if parts else np.zeros(0)

def _collect_target(df, y_col):
    parts = []
    for b in df._iter_filtered_batches():
        parts.append(np.asarray(
            b.column(y_col).to_numpy(zero_copy_only=False)))
    return np.concatenate(parts) if parts else np.zeros(0)


def _build_meta_df(oof_X, meta_cols, y, y_col, task, *, dataset_dir=None, memory_guard=None, batch_size: int = 10_000):
    from cadw import CadwDataFrame
    y_type = pa.int64() if task == "classification" else pa.float64()
    schema = pa.schema([
        *(pa.field(c, pa.float64()) for c in meta_cols),
        pa.field(y_col, y_type),
    ])
    n = len(y)
    if dataset_dir is not None:
        def _iter_meta():
            for start in range(0, n, batch_size):
                end = min(start + batch_size, n)
                arrays: list[pa.Array] = [
                    pa.array(np.asarray(oof_X[start:end, i], dtype=np.float64), type=pa.float64())
                    for i in range(len(meta_cols))
                ]
                y_slice = np.asarray(y[start:end], dtype=np.int64 if task == "classification" else np.float64)
                arrays.append(pa.array(y_slice, type=y_type))
                yield pa.RecordBatch.from_arrays(arrays, schema=schema)

        ds = Dataset.from_batches(schema, _iter_meta(), dataset_dir)
        return CadwDataFrame(ds, memory_guard=memory_guard)

    tbl: dict[str, pa.Array] = {
        meta_cols[i]: pa.array(np.asarray(oof_X[:, i], dtype=np.float64), type=pa.float64())
        for i in range(len(meta_cols))
    }
    tbl[y_col] = pa.array(np.asarray(y, dtype=np.int64 if task == "classification" else np.float64), type=y_type)
    return CadwDataFrame.from_table(pa.table(tbl), memory_guard=memory_guard)


def fit_stacking(
    df, X_cols, y_col, *,
    base_models,
    meta_learner,
    cv: int = 5,
    task: str = "classification",
    memory_guard=None,
    seed: int = 42,
) -> StackingModel:
    """K-fold out-of-core stacking."""
    cols = [X_cols] if isinstance(X_cols, str) else list(X_cols)
    if not cols:
        raise ValueError("fit_stacking: X_cols must be non-empty")
    if cv < 2:
        raise ValueError(f"fit_stacking: cv must be >= 2; got {cv}")
    if task not in ("classification", "regression"):
        raise ValueError(
            f"fit_stacking: task must be 'classification'|'regression'; "
            f"got {task!r}")
    if not base_models:
        raise ValueError("fit_stacking: base_models must be non-empty")
    for name, fn in base_models:
        if not callable(fn):
            raise ValueError(
                f"fit_stacking: base_models[{name}] is not callable")

    mg = memory_guard or getattr(df, "_memory_guard", None)
    if mg is None:
        mg = MemoryGuard(max_memory_mb=64)
    n = int(df.count())
    if n == 0:
        raise ValueError("fit_stacking: empty input")
    n_base = len(base_models)

    oof_bytes = n * (n_base + 1) * 8 + _STACKING_HEADER
    use_disk_oof = False
    try:
        mg.check_state(oof_bytes, name="stacking.oof")
    except MemoryLimitExceeded:
        use_disk_oof = True

    # KFold: materialize=False (streaming per fold); stratify classification.
    kf = KFold(
        cv,
        stratify_by=(y_col if task == "classification" else None),
        random_state=seed,
        materialize=False,
    )

    with SpillDir(guard=mg, name="stacking_oof") as spill:
        if use_disk_oof:
            oof_X: Any = np.memmap(str(spill.path("oof_X.bin")), dtype=np.float64, mode="w+", shape=(n, n_base))
            y_oof: Any = np.memmap(str(spill.path("y_oof.bin")), dtype=np.float64, mode="w+", shape=(n,))
        else:
            oof_X = np.zeros((n, n_base), dtype=np.float64)
            y_oof = np.zeros(n, dtype=np.float64)

        # Pass 1: OOF predictions in fold order (permutation-invariant meta fit).
        n_seen = 0
        for _fold_id, train_df, test_df in kf.split(df):
            test_n = int(test_df.count())
            if test_n == 0:
                continue
            y_test = _collect_target(test_df, y_col)
            y_oof[n_seen:n_seen + test_n] = y_test
            for bi, (name, fit_fn) in enumerate(base_models):
                try:
                    m = fit_fn(train_df, cols, y_col, memory_guard=mg)
                except TypeError:
                    m = fit_fn(train_df, cols, y_col)
                scores = _extract_scores(m, test_df, cols, task)
                if scores.size != test_n:
                    raise RuntimeError(
                        f"fit_stacking: base {name!r} returned {scores.size} "
                        f"scores, expected {test_n} (fold test rows)")
                oof_X[n_seen:n_seen + test_n, bi] = scores
            if use_disk_oof:
                oof_X.flush()
                y_oof.flush()
            n_seen += test_n

        if n_seen != n:
            raise RuntimeError(
                f"fit_stacking: fold coverage {n_seen} != n={n}")

        # Pass 2: fit meta on OOF (streamed via Dataset.from_batches).
        meta_cols = [f"base_{name}" for name, _ in base_models]
        meta_dir = df._new_dataset_dir() if hasattr(df, "_new_dataset_dir") else None
        meta_df = _build_meta_df(oof_X, meta_cols, y_oof, y_col, task, dataset_dir=meta_dir, memory_guard=mg)
        try:
            meta_model = meta_learner(meta_df, meta_cols, y_col, memory_guard=mg)
        except TypeError:
            meta_model = meta_learner(meta_df, meta_cols, y_col)

    # Pass 3: refit bases on full df (production model).
    fitted_bases = []
    for name, fit_fn in base_models:
        try:
            m = fit_fn(df, cols, y_col, memory_guard=mg)
        except TypeError:
            m = fit_fn(df, cols, y_col)
        fitted_bases.append((name, m))

    return StackingModel(
        base_models_=fitted_bases,
        meta_model_=meta_model,
        feature_cols_=cols,
        meta_cols_=meta_cols,
        y_col_=y_col,
        task_=task,
        n_folds_=cv,
    )

def _clone_unfitted_estimator(est: Any) -> Any:
    """Create a fresh unfitted copy of a Step estimator or wrap a fit callable."""
    if hasattr(est, "to_dict") and hasattr(type(est), "from_dict"):
        d = est.to_dict()
        d.pop("fitted", None)
        d.pop("state", None)
        return type(est).from_dict(d)
    return copy.deepcopy(est)


def _make_fit_callable(est: Any):
    """Normalize a Step instance or fit_fn(df, X_cols, y_col, memory_guard=...) into a fit_fn."""
    if hasattr(est, "fit") and callable(est.fit):
        def _fit_step(train_df, x_cols, y_col, memory_guard=None):
            clone = _clone_unfitted_estimator(est)
            if hasattr(clone, "_X_cols"):
                clone._X_cols = list(x_cols)
            if hasattr(clone, "_y_col"):
                clone._y_col = str(y_col)
            try:
                return clone.fit(train_df, target=y_col, memory_guard=memory_guard)
            except TypeError:
                return clone.fit(train_df, target=y_col)
        return _fit_step
    if callable(est):
        return est
    raise ValueError(f"Stacking: estimator {est!r} is neither a Step nor callable")


def _serialize_step_obj(obj: Any) -> dict:
    cls = type(obj)
    return {
        "module": cls.__module__,
        "qualname": cls.__name__,
        "state": obj.to_dict() if hasattr(obj, "to_dict") else {},
    }


def _deserialize_step_obj(payload: dict) -> Any:
    mod = importlib.import_module(payload["module"])
    cls = getattr(mod, payload["qualname"])
    return cls.from_dict(payload.get("state", {}))


class Stacking(Model):
    """K-fold out-of-core stacking ensemble step (DEC-061; Pattern A — inline).

    - fit(df, target=None) -> self: runs 3-pass K-fold OOC stacking over `base_models`
      and `meta_learner` (`Step` instances or fit callables), storing refitted
      `base_models_` and `meta_model_`.
    - predict(df) -> CadwDataFrame: streams batches out-of-core through `base_models_`
      and `meta_model_` and appends `{output_col}` (`int64` for classification,
      `float64` for regression).
    - to_dict() / from_dict(d) — JSON-compatible state serialization.
    """
    is_barrier = True
    cadw_function = "fit_stacking"

    __slots__ = (
        "_X_cols",
        "_y_col",
        "_base_specs",
        "_meta_spec",
        "_cv",
        "_task",
        "_seed",
        "_batch_size",
        "_output_col",
        "_base_models",
        "_meta_model",
        "_meta_cols",
    )

    def __init__(
        self,
        X_cols: Optional[Sequence[str] | str] = None,
        y_col: Optional[str] = None,
        *,
        base_models: Optional[Sequence[tuple[str, Any]]] = None,
        meta_learner: Any = None,
        cv: int = 5,
        task: str = "classification",
        seed: int = 42,
        batch_size: Optional[int] = None,
        output_col: str = "stacking_pred",
    ) -> None:
        if int(cv) < 2:
            raise ValueError(f"Stacking: cv must be >= 2; got {cv}")
        if task not in ("classification", "regression"):
            raise ValueError(
                f"Stacking: task must be 'classification'|'regression'; got {task!r}"
            )
        if isinstance(X_cols, str):
            self._X_cols: Optional[list[str]] = [X_cols]
        elif X_cols is not None:
            self._X_cols = list(X_cols)
        else:
            self._X_cols = None

        self._y_col: Optional[str] = str(y_col) if y_col is not None else None
        self._base_specs: list[tuple[str, Any]] = (
            [(str(name), est) for name, est in base_models]
            if base_models is not None
            else []
        )
        self._meta_spec: Any = meta_learner
        self._cv = int(cv)
        self._task = str(task)
        self._seed = int(seed)
        self._batch_size = batch_size
        self._output_col = str(output_col)

        self._base_models: list[tuple[str, Any]] = []
        self._meta_model: Any = None
        self._meta_cols: list[str] = []

    @property
    def base_models_(self) -> list[tuple[str, Any]]:
        return list(self._base_models)

    @property
    def meta_model_(self) -> Any:
        return self._meta_model

    def _resolve_cols(self, df, target=None) -> tuple[list[str], str]:
        y_c = self._y_col if self._y_col is not None else target
        if y_c is None:
            raise ValueError("Stacking: y_col (or target) is required")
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
            raise ValueError("Stacking: X_cols must be non-empty")
        return cols, str(y_c)

    def fit(self, df, target=None, *, memory_guard: Optional[MemoryGuard] = None):
        if not self._base_specs:
            raise ValueError("Stacking: base_models must be non-empty")
        if self._meta_spec is None:
            raise ValueError("Stacking: meta_learner is required")
        cols, y_c = self._resolve_cols(df, target=target)
        self._X_cols = cols
        self._y_col = y_c
        mg = memory_guard if memory_guard is not None else getattr(df, "_memory_guard", None)

        base_fns = [(name, _make_fit_callable(est)) for name, est in self._base_specs]
        meta_fn = _make_fit_callable(self._meta_spec)

        sm = fit_stacking(
            df,
            cols,
            y_c,
            base_models=base_fns,
            meta_learner=meta_fn,
            cv=self._cv,
            task=self._task,
            memory_guard=mg,
            seed=self._seed,
        )
        self._base_models = list(sm.base_models_)
        self._meta_model = sm.meta_model_
        self._meta_cols = list(sm.meta_cols_)
        self._fitted_ = True
        return self

    def _score_df_batch(self, batch_df) -> np.ndarray:
        assert self._X_cols is not None and self._meta_model is not None
        cols_scores = [
            np.asarray(_extract_scores(m, batch_df, self._X_cols, self._task), dtype=np.float64)
            for _name, m in self._base_models
        ]
        meta_X = np.column_stack(cols_scores)
        tbl = {
            self._meta_cols[i]: pa.array(meta_X[:, i], type=pa.float64())
            for i in range(len(self._meta_cols))
        }
        from cadw import CadwDataFrame
        meta_df = CadwDataFrame.from_table(pa.table(tbl))
        raw = np.asarray(
            _extract_scores(self._meta_model, meta_df, self._meta_cols, self._task),
            dtype=np.float64,
        )
        if self._task == "classification":
            return (raw >= 0.5).astype(np.int64)
        return raw

    def predict_numpy(self, X: np.ndarray) -> np.ndarray:
        self._ensure_ready_for("predict_numpy")
        assert self._X_cols is not None
        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        tbl = {
            self._X_cols[j]: pa.array(arr[:, j], type=pa.float64())
            for j in range(len(self._X_cols))
        }
        from cadw import CadwDataFrame
        tmp_df = CadwDataFrame.from_table(pa.table(tbl))
        return self._score_df_batch(tmp_df)

    def predict(self, df):
        self._ensure_ready_for("predict")
        assert self._X_cols is not None and self._meta_model is not None
        self._ensure_input_columns(self._X_cols, df._columns, operation="predict")

        orig_schema = df._dataset.schema
        assert orig_schema is not None
        out_dtype = pa.int64() if self._task == "classification" else pa.float64()
        out_fields = [orig_schema.field(c) for c in df._columns]
        out_fields.append(pa.field(self._output_col, out_dtype, nullable=True))
        out_schema = pa.schema(out_fields)

        mg = getattr(df, "_memory_guard", None)

        def _iter_pred():
            for b in df._iter_filtered_batches(batch_size=self._batch_size):
                if mg is not None and hasattr(mg, "check_batch"):
                    mg.check_batch(b, name="stacking.predict", extra_factor=2.0)
                sub_df = df.__class__.from_table(pa.table(b.to_pydict()), memory_guard=mg)
                pred_b = self._score_df_batch(sub_df)
                arrays = [b.column(c) for c in df._columns]
                arrays.append(pa.array(pred_b, type=out_dtype))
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

        n_base = max(1, len(self._base_specs) or len(self._base_models))
        try:
            return int(
                estimate_card_state_bytes("fit_stacking", dc, n_base=n_base)
            )
        except KeyError:
            total = _STACKING_HEADER + max(1, dc.n_rows) * n_base * 8
            for _name, m in self._base_models:
                fn_b = getattr(m, "state_bytes", None)
                if callable(fn_b):
                    total += int(fn_b())  # type: ignore[arg-type]
            fn_m = getattr(self._meta_model, "state_bytes", None)
            if callable(fn_m):
                total += int(fn_m())  # type: ignore[arg-type]
            return int(total)

    def state_bytes(self) -> int:
        if not self._fitted_ or self._meta_model is None:
            return 0
        total = _STACKING_HEADER
        for _name, m in self._base_models:
            fn_b = getattr(m, "state_bytes", None) or getattr(m, "state_nbytes", None)
            if callable(fn_b):
                total += int(fn_b())  # type: ignore[arg-type]
        fn_m = getattr(self._meta_model, "state_bytes", None) or getattr(
            self._meta_model, "state_nbytes", None
        )
        if callable(fn_m):
            total += int(fn_m())  # type: ignore[arg-type]
        return int(total)

    def to_dict(self) -> dict:
        return {
            "X_cols": self._X_cols,
            "y_col": self._y_col,
            "cv": self._cv,
            "task": self._task,
            "seed": self._seed,
            "batch_size": self._batch_size,
            "output_col": self._output_col,
            "meta_cols": self._meta_cols,
            "base_specs": [
                [name, _serialize_step_obj(est)] for name, est in self._base_specs
            ],
            "meta_spec": (
                _serialize_step_obj(self._meta_spec)
                if self._meta_spec is not None
                else None
            ),
            "base_models": [
                [name, _serialize_step_obj(m)] for name, m in self._base_models
            ],
            "meta_model": (
                _serialize_step_obj(self._meta_model)
                if self._meta_model is not None
                else None
            ),
            "fitted": bool(self._fitted_),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Stacking":
        base_specs = [
            (name, _deserialize_step_obj(spec))
            for name, spec in d.get("base_specs", [])
        ]
        meta_spec = (
            _deserialize_step_obj(d["meta_spec"])
            if d.get("meta_spec") is not None
            else None
        )
        obj = cls(
            X_cols=d.get("X_cols"),
            y_col=d.get("y_col"),
            base_models=base_specs,
            meta_learner=meta_spec,
            cv=d.get("cv", 5),
            task=d.get("task", "classification"),
            seed=d.get("seed", 42),
            batch_size=d.get("batch_size"),
            output_col=d.get("output_col", "stacking_pred"),
        )
        if d.get("fitted") and d.get("meta_model") is not None:
            obj._base_models = [
                (name, _deserialize_step_obj(m))
                for name, m in d.get("base_models", [])
            ]
            obj._meta_model = _deserialize_step_obj(d["meta_model"])
            obj._meta_cols = list(
                d.get("meta_cols") or [f"base_{name}" for name, _ in obj._base_models]
            )
            obj._fitted_ = True
        return obj


def _register_stacking():
    """Register Stacking with Pipeline step registry."""
    try:
        from cadw.pipeline import register_step_type
    except Exception:
        return
    try:
        register_step_type(Stacking.__name__, Stacking)
    except Exception:
        pass


_register_stacking()

