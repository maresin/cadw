"""Step-wise and panel time-series classifiers built on CADWBoost/GBDT with lag, rolling, and calendar features."""
from __future__ import annotations

import tempfile
from typing import Any, Optional

import numpy as np
import pyarrow as pa

from cadw.dataframe import CadwDataFrame
from cadw.dataset import Dataset
from cadw.steps.base import Model
from cadw.ts.forecaster_base import _BATCH, _bind_memory_guard, _check


class CADWBoostTSClassifier(Model):
    """Out-of-core step-wise & panel time-series classifier with lags, rolling windows, and feature_steps."""

    cadw_function = "CADWBoostTSClassifier"

    def __init__(
        self,
        lags: tuple[int, ...] | list[int] = (1, 2, 3),
        rolling_windows: Optional[tuple[int, ...] | list[int]] = None,
        feature_steps: Optional[list[Any]] = None,
        n_estimators: int = 50,
        max_depth: int = 3,
        learning_rate: float = 0.1,
        random_state: int = 42,
        output_col: str = "prediction",
    ) -> None:
        self.lags = tuple(int(k) for k in lags)
        self.rolling_windows = tuple(int(w) for w in rolling_windows) if rolling_windows else ()
        self.feature_steps = list(feature_steps) if feature_steps is not None else []
        self.n_estimators = int(n_estimators)
        self.max_depth = int(max_depth)
        self.learning_rate = float(learning_rate)
        self.random_state = int(random_state)
        self.output_col = str(output_col)

        self.classes_: Optional[np.ndarray] = None
        self.feature_cols_: list[str] = []
        self.time_col_: Optional[str] = None
        self.group_col_: Optional[str] = None
        self.models_: list[Any] = []
        self._fitted_: bool = False

    def _prepare_steps(self, df: CadwDataFrame, *, fit: bool, target: Optional[str] = None) -> CadwDataFrame:
        cur = df
        cur_cols = set(cur.columns)
        for step in self.feature_steps:
            out_cols = step.output_columns() if hasattr(step, "output_columns") else []
            if out_cols and all(c in cur_cols for c in out_cols):
                continue
            req_cols = [
                getattr(step, attr)
                for attr in ("ts_col", "time_col", "group_col", "target_col")
                if getattr(step, attr, None)
            ]
            if any(rc not in cur_cols for rc in req_cols):
                continue
            if fit and hasattr(step, "fit"):
                step.fit(cur, target=target)
            if hasattr(step, "transform"):
                cur = step.transform(cur)
                cur_cols = set(cur.columns)
        return cur

    def _build_panel_features(
        self,
        df: Any,
        *,
        target_col: Optional[str],
        time_col: Optional[str],
        group_col: Optional[str],
        fit: bool,
    ) -> tuple[np.ndarray, Optional[np.ndarray], CadwDataFrame]:
        cur = self._prepare_steps(df, fit=fit, target=target_col)
        keys = ([group_col] if group_col is not None else []) + ([time_col] if time_col is not None else [])
        if keys:
            cur = cur.sort_values(keys)
        mg = getattr(cur, "_memory_guard", None)

        if fit:
            skip = {target_col}
            if time_col:
                skip.add(time_col)
            if group_col:
                skip.add(group_col)
            self.feature_cols_ = [
                f.name
                for f in cur._dataset.schema
                if f.name not in skip and (pa.types.is_integer(f.type) or pa.types.is_floating(f.type))
            ]
        if not self.feature_cols_:
            raise ValueError("CADWBoostTSClassifier: no numeric feature columns available")

        sel = list(self.feature_cols_)
        if group_col is not None:
            sel.append(group_col)
        if target_col is not None and target_col in cur._columns:
            sel.append(target_col)

        n_total = int(cur.count())
        d_base = len(self.feature_cols_)
        max_lag = max(self.lags) if self.lags else 0
        max_win = max(self.rolling_windows) if self.rolling_windows else 0
        hist_len = max(max_lag, max_win)
        d_out = d_base * (1 + len(self.lags) + 2 * len(self.rolling_windows))

        if mg is not None:
            mg.check_state(n_total * d_out * 8 + 4096, name="CADWBoostTSClassifier.features")

        X_out = np.zeros((n_total, d_out), dtype=np.float64)
        y_list: list[Any] = []
        row_idx = 0
        prev_g = object()
        hist_buf: list[np.ndarray] = []

        for batch in cur.select(sel)._iter_arrow_batches(batch_size=_BATCH):
            _check(mg, batch, "ts_clf.build_features", 2.0)
            nb = batch.num_rows
            if nb == 0:
                continue
            mat_b = np.column_stack([
                batch.column(c).to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
                for c in self.feature_cols_
            ])
            g_vals = batch.column(group_col).to_pylist() if group_col is not None else [None] * nb
            has_y = target_col is not None and target_col in batch.schema.names
            y_vals = batch.column(str(target_col)).to_pylist() if (has_y and target_col is not None) else None

            for i in range(nb):
                gv = g_vals[i]
                if gv != prev_g:
                    prev_g = gv
                    hist_buf = []
                cur_x = mat_b[i]
                hist_buf.append(cur_x)
                if hist_len > 0 and len(hist_buf) > hist_len + 1:
                    hist_buf.pop(0)

                parts = [cur_x]
                h_n = len(hist_buf)
                for lag in self.lags:
                    parts.append(hist_buf[h_n - 1 - lag] if h_n > lag else hist_buf[0])
                if self.rolling_windows:
                    stack_h = np.asarray(hist_buf, dtype=np.float64)
                    for w in self.rolling_windows:
                        win = stack_h[max(0, h_n - w) : h_n]
                        parts.append(np.mean(win, axis=0))
                        parts.append(np.std(win, axis=0) if win.shape[0] > 1 else np.zeros(d_base, dtype=np.float64))
                X_out[row_idx] = np.concatenate(parts)
                row_idx += 1
                if y_vals is not None:
                    y_list.append(y_vals[i])

        y_arr = np.asarray(y_list) if (target_col is not None and len(y_list) == row_idx) else None
        return X_out[:row_idx], y_arr, cur

    def fit(self, df, target=None, *, target_col=None, time_col=None, group_col=None, memory_guard=None, **kwargs):
        from cadw.ml._cadwboost.model import CADWBoost

        t_col = target_col if target_col is not None else target
        if t_col is None:
            raise ValueError("CADWBoostTSClassifier.fit: target (or target_col) is required")
        df = _bind_memory_guard(df, memory_guard)
        self.time_col_ = time_col
        self.group_col_ = group_col

        X, y_raw, _ = self._build_panel_features(df, target_col=t_col, time_col=time_col, group_col=group_col, fit=True)
        assert y_raw is not None
        classes, y_idx = np.unique(y_raw, return_inverse=True)
        if classes.size < 2:
            raise ValueError("CADWBoostTSClassifier: target must contain at least 2 classes")
        self.classes_ = classes
        self.models_ = []

        if classes.size == 2:
            m = CADWBoost(
                n_estimators=self.n_estimators,
                max_depth=self.max_depth,
                learning_rate=self.learning_rate,
                loss="logloss",
                random_state=self.random_state,
            )
            m.fit(X, y_idx.astype(np.float64))
            self.models_.append(m)
        else:
            for c_i in range(classes.size):
                m = CADWBoost(
                    n_estimators=self.n_estimators,
                    max_depth=self.max_depth,
                    learning_rate=self.learning_rate,
                    loss="logloss",
                    random_state=self.random_state + c_i,
                )
                m.fit(X, (y_idx == c_i).astype(np.float64))
                self.models_.append(m)

        self._fitted_ = True
        return self

    def _predict_proba_matrix(self, X: np.ndarray) -> np.ndarray:
        assert self.classes_ is not None and self.models_
        if self.classes_.size == 2:
            p1 = np.clip(np.asarray(self.models_[0].predict_proba(X), dtype=np.float64).ravel(), 1e-7, 1.0 - 1e-7)
            return np.column_stack([1.0 - p1, p1])
        probs = np.column_stack([
            np.clip(np.asarray(m.predict_proba(X), dtype=np.float64).ravel(), 1e-7, 1.0 - 1e-7)
            for m in self.models_
        ])
        s = np.sum(probs, axis=1, keepdims=True)
        return probs / np.maximum(s, 1e-12)

    def _collect_group_col_array(self, cur: CadwDataFrame) -> pa.Array:
        assert self.group_col_ is not None
        chunks = [
            b.column(self.group_col_)
            for b in cur.select([self.group_col_])._iter_arrow_batches(batch_size=_BATCH)
            if b.num_rows > 0
        ]
        return pa.concat_arrays(chunks)

    def predict_proba(self, df: CadwDataFrame) -> CadwDataFrame:
        if not self._fitted_ or self.classes_ is None:
            raise RuntimeError("CADWBoostTSClassifier.predict_proba called before fit")
        X, _, cur = self._build_panel_features(df, target_col=None, time_col=self.time_col_, group_col=self.group_col_, fit=False)
        probs = self._predict_proba_matrix(X)
        cols: dict[str, pa.Array] = {}
        if self.group_col_ is not None and self.group_col_ in cur._columns:
            cols[self.group_col_] = self._collect_group_col_array(cur)
        for c_i, cls_val in enumerate(self.classes_):
            cols[f"proba_{cls_val}"] = pa.array(probs[:, c_i], type=pa.float64())
        out_tbl = pa.table(cols)
        ds = Dataset.from_batches(out_tbl.schema, out_tbl.to_batches(), tempfile.mkdtemp(prefix="cadw_ts_clf_p_"))
        return CadwDataFrame(ds, memory_guard=getattr(df, "_memory_guard", None))

    def predict(self, df: CadwDataFrame) -> CadwDataFrame:
        if not self._fitted_ or self.classes_ is None:
            raise RuntimeError("CADWBoostTSClassifier.predict called before fit")
        X, _, cur = self._build_panel_features(df, target_col=None, time_col=self.time_col_, group_col=self.group_col_, fit=False)
        probs = self._predict_proba_matrix(X)
        preds = self.classes_[np.argmax(probs, axis=1)]
        cols: dict[str, pa.Array] = {}
        if self.group_col_ is not None and self.group_col_ in cur._columns:
            cols[self.group_col_] = self._collect_group_col_array(cur)
        cols[self.output_col] = pa.array(preds)
        out_tbl = pa.table(cols)
        ds = Dataset.from_batches(out_tbl.schema, out_tbl.to_batches(), tempfile.mkdtemp(prefix="cadw_ts_clf_"))
        return CadwDataFrame(ds, memory_guard=getattr(df, "_memory_guard", None))

    def estimate_state_bytes(self, dc=None) -> int:
        n_trees = max(1, len(self.models_)) * self.n_estimators
        return int(n_trees * (2 ** (self.max_depth + 1) - 1) * 64 + 1024)

    def state_bytes(self) -> int:
        if not self._fitted_:
            return 0
        return int(sum(int(m.state_nbytes()) for m in self.models_) + 1024)

    def to_dict(self) -> dict[str, Any]:
        from cadw.ml._cadwboost._serialize import model_to_dict

        return {
            "type": type(self).__name__,
            "params": {
                "lags": list(self.lags),
                "rolling_windows": list(self.rolling_windows),
                "n_estimators": self.n_estimators,
                "max_depth": self.max_depth,
                "learning_rate": self.learning_rate,
                "random_state": self.random_state,
                "output_col": self.output_col,
            },
            "state": {
                "classes_": self.classes_.tolist() if self.classes_ is not None else None,
                "feature_cols_": list(self.feature_cols_),
                "time_col_": self.time_col_,
                "group_col_": self.group_col_,
                "models_": [model_to_dict(m) for m in self.models_],
                "feature_steps": [{"type": type(s).__name__, **s.to_dict()} for s in self.feature_steps],
            },
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "CADWBoostTSClassifier":
        from cadw.ml._cadwboost.model import CADWBoost
        from cadw.ml._cadwboost._serialize import dict_to_model

        obj = cls(**d.get("params", {}))
        st = d.get("state", {})
        cl = st.get("classes_")
        obj.classes_ = np.asarray(cl) if cl is not None else None
        obj.feature_cols_ = list(st.get("feature_cols_", []))
        obj.time_col_ = st.get("time_col_")
        obj.group_col_ = st.get("group_col_")
        from cadw.pipeline import _STEP_REGISTRY
        steps_restored: list[Any] = []
        for sd in st.get("feature_steps", []):
            stype = sd.get("type")
            if stype and stype in _STEP_REGISTRY:
                steps_restored.append(_STEP_REGISTRY[stype].from_dict(sd))
        obj.feature_steps = steps_restored
        obj.models_ = [dict_to_model(md, CADWBoost) for md in st.get("models_", [])]
        obj._fitted_ = obj.classes_ is not None
        return obj


class GBDTTSClassifier(CADWBoostTSClassifier):
    """Alias / GBDT-compatible interface for step-wise & panel time-series classification."""

    cadw_function = "GBDTTSClassifier"


from cadw.pipeline import register_step_type as _register_step_type

_register_step_type("CADWBoostTSClassifier", CADWBoostTSClassifier)
_register_step_type("GBDTTSClassifier", GBDTTSClassifier)

__all__ = ["CADWBoostTSClassifier", "GBDTTSClassifier"]
