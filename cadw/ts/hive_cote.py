"""HIVE-COTE 2.0 style heterogeneous ensemble classifier for whole time series (Middlehurst et al. 2021)."""
from __future__ import annotations

import tempfile
from typing import Any, Optional

import numpy as np
import pyarrow as pa

from cadw.dataframe import CadwDataFrame
from cadw.dataset import Dataset
from cadw.steps.base import Model
from cadw.ts.forecaster_base import _BATCH, _bind_memory_guard, _check


class HIVECOTEClassifier(Model):
    """Heterogeneous ensemble combining MiniRocket, ROCKET, and Interval representations via CAWPE weighting."""

    cadw_function = "HIVECOTEClassifier"

    def __init__(
        self,
        id_col: str = "series_id",
        time_col: str = "time",
        value_col: str = "value",
        num_kernels: int = 84,
        n_estimators: int = 30,
        max_depth: int = 3,
        alpha: float = 4.0,
        random_state: int = 42,
        output_col: str = "prediction",
    ) -> None:
        self.id_col = str(id_col)
        self.time_col = str(time_col)
        self.value_col = str(value_col)
        self.num_kernels = int(num_kernels)
        self.n_estimators = int(n_estimators)
        self.max_depth = int(max_depth)
        self.alpha = float(alpha)
        self.random_state = int(random_state)
        self.output_col = str(output_col)

        self.classes_: Optional[np.ndarray] = None
        self.weights_: np.ndarray = np.array([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0], dtype=np.float64)
        self._mr_step: Any = None
        self._rk_step: Any = None
        self._branch_models_: list[list[Any]] = []
        self._fitted_: bool = False

    def _extract_representations(self, df: Any, *, fit: bool) -> tuple[list[Any], list[np.ndarray]]:
        from cadw.ts.minirocket import MiniRocket

        mg = getattr(df, "_memory_guard", None)
        df_s = df.sort_values([self.id_col, self.time_col])

        if fit or self._mr_step is None or self._rk_step is None:
            self._mr_step = MiniRocket(
                value_col=self.value_col, id_col=self.id_col, num_kernels=self.num_kernels, seed=self.random_state
            )
            self._rk_step = MiniRocket(
                value_col=self.value_col,
                id_col=self.id_col,
                num_kernels=max(28, self.num_kernels // 2),
                max_dilation=16,
                output_prefix="rk",
                seed=self.random_state + 1,
            )
            self._mr_step.fit(df_s)
            self._rk_step.fit(df_s)

        mr_df = self._mr_step.transform(df_s)
        rk_df = self._rk_step.transform(df_s)

        mr_cols = [c for c in mr_df.columns if c != self.id_col]
        rk_cols = [c for c in rk_df.columns if c != self.id_col]

        sids: list[Any] = []
        X_mr_rows: list[np.ndarray] = []
        for b in mr_df.select([self.id_col] + mr_cols)._iter_arrow_batches(batch_size=_BATCH):
            _check(mg, b, "hivecote.mr", 2.0)
            if b.num_rows == 0:
                continue
            sids.extend(b.column(self.id_col).to_pylist())
            X_mr_rows.append(
                np.column_stack([b.column(c).to_numpy(zero_copy_only=False).astype(np.float64) for c in mr_cols])
            )
        X_mr = np.vstack(X_mr_rows) if X_mr_rows else np.zeros((0, len(mr_cols)), dtype=np.float64)

        X_rk_rows: list[np.ndarray] = []
        for b in rk_df.select(rk_cols)._iter_arrow_batches(batch_size=_BATCH):
            _check(mg, b, "hivecote.rk", 2.0)
            if b.num_rows == 0:
                continue
            X_rk_rows.append(
                np.column_stack([b.column(c).to_numpy(zero_copy_only=False).astype(np.float64) for c in rk_cols])
            )
        X_rk = np.vstack(X_rk_rows) if X_rk_rows else np.zeros((0, len(rk_cols)), dtype=np.float64)

        int_rows: list[np.ndarray] = []
        cur_id = object()
        cur_vals: list[float] = []

        def _summarize(arr_v: list[float]) -> np.ndarray:
            a = np.asarray(arr_v, dtype=np.float64)
            if a.size == 0:
                return np.zeros(12, dtype=np.float64)
            halves = np.array_split(a, 3)
            feats: list[float] = []
            for seg in halves:
                if seg.size == 0:
                    feats.extend([0.0, 0.0, 0.0, 0.0])
                else:
                    feats.extend([float(np.mean(seg)), float(np.std(seg)), float(np.min(seg)), float(np.max(seg))])
            return np.asarray(feats, dtype=np.float64)

        for b in df_s.select([self.id_col, self.value_col])._iter_arrow_batches(batch_size=_BATCH):
            _check(mg, b, "hivecote.intervals", 2.0)
            if b.num_rows == 0:
                continue
            ids_b = b.column(self.id_col).to_pylist()
            vals_b = b.column(self.value_col).to_numpy(zero_copy_only=False).astype(np.float64)
            for sid, v in zip(ids_b, vals_b):
                if sid != cur_id:
                    if cur_vals:
                        int_rows.append(_summarize(cur_vals))
                    cur_id = sid
                    cur_vals = []
                if np.isfinite(v):
                    cur_vals.append(float(v))
        if cur_vals:
            int_rows.append(_summarize(cur_vals))
        X_int = np.vstack(int_rows) if int_rows else np.zeros((0, 12), dtype=np.float64)

        return sids, [X_mr, X_rk, X_int]

    def _fit_branch(self, X: np.ndarray, y_idx: np.ndarray, n_classes: int, seed_offset: int) -> tuple[list[Any], float]:
        from cadw.ml._cadwboost.model import CADWBoost

        n = X.shape[0]
        split = max(2, int(0.8 * n))
        has_val = (n - split) >= 2 and np.unique(y_idx[:split]).size >= 2

        models: list[Any] = []
        if n_classes == 2:
            m = CADWBoost(
                n_estimators=self.n_estimators,
                max_depth=self.max_depth,
                loss="logloss",
                random_state=self.random_state + seed_offset,
            )
            m.fit(X, y_idx.astype(np.float64))
            models.append(m)
            if has_val:
                mv = CADWBoost(
                    n_estimators=max(10, self.n_estimators // 2),
                    max_depth=self.max_depth,
                    loss="logloss",
                    random_state=self.random_state + seed_offset,
                )
                mv.fit(X[:split], y_idx[:split].astype(np.float64))
                p = np.asarray(mv.predict_proba(X[split:]), dtype=np.float64).ravel() >= 0.5
                acc = float(np.mean(p == (y_idx[split:] == 1)))
            else:
                p = np.asarray(m.predict_proba(X), dtype=np.float64).ravel() >= 0.5
                acc = float(np.mean(p == (y_idx == 1)))
            return models, max(acc, 0.1)

        for c_i in range(n_classes):
            m = CADWBoost(
                n_estimators=self.n_estimators,
                max_depth=self.max_depth,
                loss="logloss",
                random_state=self.random_state + seed_offset + c_i,
            )
            m.fit(X, (y_idx == c_i).astype(np.float64))
            models.append(m)
        probs = np.column_stack([np.asarray(m.predict_proba(X), dtype=np.float64).ravel() for m in models])
        acc = float(np.mean(np.argmax(probs, axis=1) == y_idx))
        return models, max(acc, 0.1)

    def _branch_proba(self, models: list[Any], X: np.ndarray, n_classes: int) -> np.ndarray:
        if n_classes == 2:
            p1 = np.clip(np.asarray(models[0].predict_proba(X), dtype=np.float64).ravel(), 1e-7, 1.0 - 1e-7)
            return np.column_stack([1.0 - p1, p1])
        probs = np.column_stack([
            np.clip(np.asarray(m.predict_proba(X), dtype=np.float64).ravel(), 1e-7, 1.0 - 1e-7) for m in models
        ])
        return probs / np.maximum(np.sum(probs, axis=1, keepdims=True), 1e-12)

    def fit(self, df, target=None, *, target_col=None, memory_guard=None, **kwargs):
        t_col = target_col if target_col is not None else target
        if t_col is None:
            raise ValueError("HIVECOTEClassifier.fit: target (or target_col) is required")
        df = _bind_memory_guard(df, memory_guard)
        sids, reps = self._extract_representations(df, fit=True)

        label_by_id: dict[Any, Any] = {}
        for b in df.select([self.id_col, t_col])._iter_arrow_batches(batch_size=_BATCH):
            if b.num_rows == 0:
                continue
            for sid, lbl in zip(b.column(self.id_col).to_pylist(), b.column(t_col).to_pylist()):
                if sid not in label_by_id:
                    label_by_id[sid] = lbl

        y_raw = np.asarray([label_by_id[sid] for sid in sids])
        classes, y_idx = np.unique(y_raw, return_inverse=True)
        if classes.size < 2:
            raise ValueError("HIVECOTEClassifier: target must have at least 2 classes")
        self.classes_ = classes

        self._branch_models_ = []
        raw_w: list[float] = []
        for b_i, X_b in enumerate(reps):
            mods, acc = self._fit_branch(X_b, y_idx, classes.size, seed_offset=b_i * 100)
            self._branch_models_.append(mods)
            raw_w.append(acc ** self.alpha)
        w_arr = np.asarray(raw_w, dtype=np.float64)
        self.weights_ = w_arr / np.sum(w_arr)
        self._fitted_ = True
        return self

    def predict_proba(self, df: CadwDataFrame) -> CadwDataFrame:
        if not self._fitted_ or self.classes_ is None:
            raise RuntimeError("HIVECOTEClassifier.predict_proba called before fit")
        sids, reps = self._extract_representations(df, fit=False)
        n_classes = self.classes_.size
        total_p = np.zeros((len(sids), n_classes), dtype=np.float64)
        for w, mods, X_b in zip(self.weights_, self._branch_models_, reps):
            total_p += float(w) * self._branch_proba(mods, X_b, n_classes)
        cols: dict[str, pa.Array] = {self.id_col: pa.array(sids)}
        for c_i, cls_val in enumerate(self.classes_):
            cols[f"proba_{cls_val}"] = pa.array(total_p[:, c_i], type=pa.float64())
        out_tbl = pa.table(cols)
        ds = Dataset.from_batches(out_tbl.schema, out_tbl.to_batches(), tempfile.mkdtemp(prefix="cadw_hc_p_"))
        return CadwDataFrame(ds, memory_guard=getattr(df, "_memory_guard", None))

    def predict(self, df: CadwDataFrame) -> CadwDataFrame:
        if not self._fitted_ or self.classes_ is None:
            raise RuntimeError("HIVECOTEClassifier.predict called before fit")
        sids, reps = self._extract_representations(df, fit=False)
        n_classes = self.classes_.size
        total_p = np.zeros((len(sids), n_classes), dtype=np.float64)
        for w, mods, X_b in zip(self.weights_, self._branch_models_, reps):
            total_p += float(w) * self._branch_proba(mods, X_b, n_classes)
        preds = self.classes_[np.argmax(total_p, axis=1)]
        out_tbl = pa.table({self.id_col: pa.array(sids), self.output_col: pa.array(preds)})
        ds = Dataset.from_batches(out_tbl.schema, out_tbl.to_batches(), tempfile.mkdtemp(prefix="cadw_hc_"))
        return CadwDataFrame(ds, memory_guard=getattr(df, "_memory_guard", None))

    def estimate_state_bytes(self, dc=None) -> int:
        return int(self.num_kernels * 128 + 3 * self.n_estimators * (2 ** (self.max_depth + 1)) * 64 + 4096)

    def state_bytes(self) -> int:
        if not self._fitted_:
            return 0
        total = 4096 + self.num_kernels * 128
        for mods in self._branch_models_:
            total += sum(int(m.state_nbytes()) for m in mods)
        return int(total)

    def to_dict(self) -> dict[str, Any]:
        from cadw.ml._cadwboost._serialize import model_to_dict

        return {
            "type": type(self).__name__,
            "params": {
                "id_col": self.id_col,
                "time_col": self.time_col,
                "value_col": self.value_col,
                "num_kernels": self.num_kernels,
                "n_estimators": self.n_estimators,
                "max_depth": self.max_depth,
                "alpha": self.alpha,
                "random_state": self.random_state,
                "output_col": self.output_col,
            },
            "state": {
                "classes_": self.classes_.tolist() if self.classes_ is not None else None,
                "weights_": self.weights_.tolist(),
                "mr_step": self._mr_step.to_dict() if self._mr_step is not None else None,
                "rk_step": self._rk_step.to_dict() if self._rk_step is not None else None,
                "branch_models_": [[model_to_dict(m) for m in mods] for mods in self._branch_models_],
            },
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "HIVECOTEClassifier":
        from cadw.ml._cadwboost.model import CADWBoost
        from cadw.ml._cadwboost._serialize import dict_to_model
        from cadw.ts.minirocket import MiniRocket

        obj = cls(**d.get("params", {}))
        st = d.get("state", {})
        cl = st.get("classes_")
        obj.classes_ = np.asarray(cl) if cl is not None else None
        obj.weights_ = np.asarray(st.get("weights_", [1 / 3, 1 / 3, 1 / 3]), dtype=np.float64)
        if st.get("mr_step") is not None:
            obj._mr_step = MiniRocket.from_dict(st["mr_step"])
        if st.get("rk_step") is not None:
            obj._rk_step = MiniRocket.from_dict(st["rk_step"])
        obj._branch_models_ = [[dict_to_model(md, CADWBoost) for md in mods] for mods in st.get("branch_models_", [])]
        obj._fitted_ = obj.classes_ is not None
        return obj


from cadw.pipeline import register_step_type as _register_step_type

_register_step_type("HIVECOTEClassifier", HIVECOTEClassifier)

__all__ = ["HIVECOTEClassifier"]
