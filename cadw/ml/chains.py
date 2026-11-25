"""Classifier chains for multi-label classification (D.5.2, v0.9.39).

Reference: Read, Pfahringer, Holmes, Frank, *Classifier Chains for
Multi-label Classification*, ML 85(3), 2011; Tsoumakas, Katakis,
*Multi-Label Classification: An Overview*, IJDWM 3(3), 2007 (binary
relevance / one-vs-rest baseline).
See DECISION_LOG for algorithm reference.

Each label is modelled by an in-tree GBDT binary classifier. In the chain
variant the true previous labels are appended as features at fit time and the
predicted previous labels are appended at predict time; the independent
variant is the one-vs-rest baseline. RAM: O(K * model state); input is
materialised once (n x (d + K-1)).
"""
from __future__ import annotations

from cadw.ml._common import _stack_numeric as _stack_numeric_safe

from typing import Optional, Sequence

import numpy as np
import pyarrow as pa

from cadw.core.memory_guard import MemoryGuard
from cadw.core.spill import SpillArray, AutoArrayResult
from cadw.ml._logging import log_fit
import base64
import pickle
from cadw.dataset import Dataset
from cadw.steps.base import Model



def _scan_chains_labels(df, cols, label_cols, mg, batch_size=None):
    n = 0
    uniq_per_k = [set() for _ in label_cols]
    for b in df._iter_filtered_batches(batch_size=batch_size):
        mg.check_batch(b, name="chains.scan", extra_factor=3.0)
        X_b = _stack_numeric_safe(b, cols)
        if np.isnan(X_b).any():
            raise ValueError("fit_chains: nulls in features or labels")
        n += int(b.num_rows)
        for k, c in enumerate(label_cols):
            yv = b.column(c).cast(pa.float64(), safe=False).to_numpy(zero_copy_only=False)
            if np.isnan(yv).any():
                raise ValueError("fit_chains: nulls in features or labels")
            for v in np.unique(yv):
                vf = float(v)
                if vf not in (0.0, 1.0):
                    raise ValueError(f"fit_chains: labels must be binary 0/1; saw {vf!r}")
                uniq_per_k[k].add(vf)
    if n == 0:
        raise ValueError("chains: empty input")
    for k, lab in enumerate(label_cols):
        if len(uniq_per_k[k]) < 2:
            raise ValueError(f"fit_chains: label {lab!r} has a single class in data")
    return n


def _build_chain_step_df(df, cols, label_cols, k, prev_models, chain, mg, batch_size=None):
    from cadw.dataset.dataset import Dataset
    from cadw import CadwDataFrame
    n_prev = k if chain else 0
    feat_names = [f"__f{j}" for j in range(len(cols) + n_prev)]
    schema = pa.schema([pa.field(c, pa.float64()) for c in feat_names] + [pa.field("__y", pa.float64())])

    def _iter_step():
        for b in df._iter_filtered_batches(batch_size=batch_size):
            mg.check_batch(b, name="chains.step_stream", extra_factor=3.0)
            X_b = _stack_numeric_safe(b, cols)
            arrays = [pa.array(X_b[:, j], type=pa.float64()) for j in range(len(cols))]
            if chain and k > 0:
                for j in range(k):
                    yj = b.column(label_cols[j]).cast(pa.float64(), safe=False).to_numpy(zero_copy_only=False)
                    arrays.append(pa.array(yj, type=pa.float64()))
            yk = b.column(label_cols[k]).cast(pa.float64(), safe=False).to_numpy(zero_copy_only=False)
            arrays.append(pa.array(yk, type=pa.float64()))
            yield pa.RecordBatch.from_arrays(arrays, schema=schema)

    ds = Dataset.from_batches(schema, _iter_step(), df._new_dataset_dir())
    return CadwDataFrame(ds, memory_guard=mg, spill_dir=getattr(df, "_spill_dir", None)), feat_names


class ChainsModel:
    """Fitted classifier chain (or independent one-vs-rest) model."""

    def __init__(self, models, label_cols, feature_cols, chain, params):
        self.models_ = list(models)
        self.label_cols_ = list(label_cols)
        self.feature_cols_ = list(feature_cols)
        self.chain_ = bool(chain)
        self.params_ = dict(params)
        self.fitted_ = True

    def state_nbytes(self):
        return int(sum((m.state_nbytes() if hasattr(m, "state_nbytes") else 4096)
                       for m in self.models_) + 512)

    def to_dict(self):
        raw_models = pickle.dumps(self.models_)
        return {
            "label_cols": list(self.label_cols_),
            "feature_cols": list(self.feature_cols_),
            "chain": bool(self.chain_),
            "params": dict(self.params_),
            "models_b64": base64.b64encode(raw_models).decode("ascii"),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "ChainsModel":
        models = pickle.loads(base64.b64decode(d["models_b64"].encode("ascii")))
        return cls(
            models=models,
            label_cols=d["label_cols"],
            feature_cols=d["feature_cols"],
            chain=d["chain"],
            params=d.get("params", {}),
        )

    def predict_proba_numpy(self, X: np.ndarray) -> np.ndarray:
        """Predict multi-label probabilities directly on a 2D numpy feature matrix."""
        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        K = len(self.models_)
        preds = np.empty((len(arr), K), dtype=np.float64)
        prev = []
        for k, m in enumerate(self.models_):
            Xk = np.column_stack([arr] + prev) if (self.chain_ and prev) else arr
            p = m.predict_proba(Xk)
            preds[:, k] = p
            prev.append(p)
        return preds

    def predict_numpy(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        """Predict multi-label binary classes directly on a 2D numpy feature matrix."""
        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        return self._predict_hard_batched(arr, threshold)

    def predict_proba(self, df, memory_guard=None, *, output: str = "auto"):
        """v0.9.90-S4: output= for spill-on-demand (auto/disk)."""
        if output not in ("memory", "auto", "disk"):
            raise ValueError(
                f"chains.predict_proba: output must be 'memory', "
                f"'auto' or 'disk'; got {output!r}")
        mg = memory_guard or df._memory_guard
        K = len(self.models_)
        if output == "memory":
            outs = []
        else:
            buf = SpillArray(guard=mg, width=K, dtype=np.float64,
                             name="chains.proba",
                             spill_ratio=0.0 if output == "disk" else 0.5)
        for b in df._iter_filtered_batches():
            mg.check_batch(b, name="chains.predict", extra_factor=3.0)
            X = _stack_numeric_safe(b, self.feature_cols_)
            preds = np.empty((X.shape[0], K))
            prev = []
            for k, m in enumerate(self.models_):
                if self.chain_ and prev:
                    Xk = np.column_stack([X] + prev)
                else:
                    Xk = X
                p = m.predict_proba(Xk)
                preds[:, k] = p
                prev.append(p)
            if output == "memory":
                outs.append(preds)
            else:
                buf.write_array(preds)
        if output == "memory":
            raw = np.vstack(outs) if outs else np.zeros((0, K))
        else:
            raw = buf.finalize()
        # v0.9.95 (BREAKING): unified CadwDataFrame return.
        from cadw.dataframe import CadwDataFrame
        return CadwDataFrame.from_producer_result(
            raw, col_names=[f"prob_{i}" for i in range(K)],
            memory_guard=mg)

    def _predict_hard_batched(self, X, threshold):
        """Hard-label chaining: previous labels as 0/1 features."""
        n = X.shape[0]
        out = np.zeros((n, len(self.models_)), dtype=np.float64)
        prev = []
        for k, m in enumerate(self.models_):
            if self.chain_ and prev:
                Xk = np.column_stack([X] + prev)
            else:
                Xk = X
            p = m.predict_proba(Xk)
            lab = (p >= threshold).astype(np.float64)
            out[:, k] = (p >= threshold).astype(np.int64)
            prev.append(lab)
        return out

    def predict(self, df, memory_guard=None, threshold=0.5, *,
                output: str = "auto"):
        """v0.9.90-S4: output= for spill-on-demand (auto/disk)."""
        if output not in ("memory", "auto", "disk"):
            raise ValueError(
                f"chains.predict: output must be 'memory', 'auto' or "
                f"'disk'; got {output!r}")
        mg = memory_guard or df._memory_guard
        K = len(self.models_)
        if output == "memory":
            chunks = []
        else:
            buf = SpillArray(guard=mg, width=K, dtype=np.float64,
                             name="chains.predict",
                             spill_ratio=0.0 if output == "disk" else 0.5)
        for b in df._iter_filtered_batches():
            mg.check_batch(b, name="chains.predict", extra_factor=3.0)
            X = _stack_numeric_safe(b, self.feature_cols_)
            preds = self._predict_hard_batched(X, threshold)
            if output == "memory":
                chunks.append(preds)
            else:
                buf.write_array(preds)
        if output == "memory":
            raw = (np.vstack(chunks) if chunks
                   else np.zeros((0, K), dtype=np.float64))
        else:
            raw = buf.finalize()
        # v0.9.95 (BREAKING): unified CadwDataFrame return.
        from cadw.dataframe import CadwDataFrame
        return CadwDataFrame.from_producer_result(
            raw, col_names=[f"pred_{i}" for i in range(K)],
            memory_guard=mg)

    def subset_accuracy(self, df, memory_guard=None, threshold=0.5):
        mg = memory_guard or df._memory_guard
        Ys = []
        for b in df._iter_filtered_batches():
            mg.check_batch(b, name="chains.metric", extra_factor=3.0)
            Ys.append(np.column_stack([
                b.column(c).cast(pa.float64(), safe=False)
                 .to_numpy(zero_copy_only=False) for c in self.label_cols_]))
        Y = np.vstack(Ys)
        # v0.9.95: predict returns CadwDataFrame; extract via iter.
        P_df = self.predict(df, mg, threshold)
        P_cols = []
        for b in P_df._iter_filtered_batches():
            P_cols.append(np.column_stack([
                b.column(c).to_numpy(zero_copy_only=False)
                for c in P_df.columns]))
        P = (np.concatenate(P_cols, axis=0) if P_cols
             else np.zeros((0, len(P_df.columns)), dtype=np.float64))
        return float(np.mean(np.all(P == Y.astype(np.int64), axis=1)))


def fit_chains(df, X_cols, label_cols, *, chain=True, n_estimators=30,
               max_depth=3, learning_rate=0.1,
               max_samples: int | None = None,
               memory_guard: Optional[MemoryGuard] = None,
               batch_size=None):
    """Fit a classifier chain (chain=True) or one-vs-rest baseline (100% OOC streaming)."""
    cols = [X_cols] if isinstance(X_cols, str) else list(X_cols)
    labels = [label_cols] if isinstance(label_cols, str) else list(label_cols)
    if not cols:
        raise ValueError("fit_chains: X_cols must be non-empty")
    if not labels:
        raise ValueError("fit_chains: label_cols must be non-empty")
    for c in cols + labels:
        if c not in df._columns:
            raise KeyError(f"fit_chains: column {c!r} not in {df._columns}")
    mg = memory_guard or df._memory_guard
    if batch_size is None and mg is not None and hasattr(mg, "get_batch_rows"):
        row_size = mg.estimate_row_size_from_schema(df._dataset.schema)
        batch_size = mg.get_batch_rows(row_size_bytes=row_size, expansion_factor=3.0, state_bytes=4096)

    _scan_chains_labels(df, cols, labels, mg, batch_size=batch_size)
    from cadw.ml.gbdt import fit_gbdt_classifier
    models = []
    for k, lab in enumerate(labels):
        sub_df, cols_k = _build_chain_step_df(df, cols, labels, k, models, chain, mg, batch_size=batch_size)
        m = fit_gbdt_classifier(sub_df, cols_k, "__y", n_estimators=n_estimators,
                                max_depth=max_depth, learning_rate=learning_rate,
                                memory_guard=mg)
        models.append(m)
        log_fit(f"chains_{k}", state_bytes=(m.state_nbytes()
                                            if hasattr(m, "state_nbytes") else None))
    model = ChainsModel(models, labels, cols, chain,
                        {"n_estimators": n_estimators, "max_depth": max_depth,
                         "learning_rate": learning_rate})
    if mg is not None: mg.check_state(model.state_nbytes(), name="chains.model")
    return model

class ClassifierChains(Model):
    """Classifier Chains multi-label classification step.

    Pattern C — публичное numpy-ядро.
    Wraps `fit_chains` and `ChainsModel` for Pipeline and standalone Step usage.
    """
    is_barrier = True
    cadw_function = "fit_chains"

    def __init__(
        self,
        X_cols: Optional[Sequence[str]] = None,
        label_cols: Optional[Sequence[str]] = None,
        *,
        chain: bool = True,
        n_estimators: int = 30,
        max_depth: int = 3,
        learning_rate: float = 0.1,
        max_samples: Optional[int] = None,
        batch_size: Optional[int] = None,
        threshold: float = 0.5,
        output_prefix: str = "pred",
    ) -> None:
        if isinstance(X_cols, str):
            X_cols = [X_cols]
        if isinstance(label_cols, str):
            label_cols = [label_cols]
        self._X_cols: Optional[list[str]] = (
            list(X_cols) if X_cols is not None else None
        )
        self._label_cols: Optional[list[str]] = (
            list(label_cols) if label_cols is not None else None
        )
        self._chain = bool(chain)
        self._n_estimators = int(n_estimators)
        self._max_depth = int(max_depth)
        self._learning_rate = float(learning_rate)
        self._max_samples = max_samples
        self._batch_size = batch_size
        self._threshold = float(threshold)
        self._output_prefix = str(output_prefix)
        self._model: Optional[ChainsModel] = None

    @property
    def model_(self) -> Optional[ChainsModel]:
        return self._model

    def _resolve_cols(self, df, target=None) -> tuple[list[str], list[str]]:
        if self._label_cols is not None:
            y_cols = list(self._label_cols)
        elif target is not None:
            y_cols = [target] if isinstance(target, str) else list(target)
        else:
            raise ValueError("ClassifierChains: label_cols (or target) is required")
        if self._X_cols is not None:
            return list(self._X_cols), y_cols
        y_set = set(y_cols)
        cols = []
        for c in df.columns:
            if c in y_set:
                continue
            t = df._dataset.schema.field(c).type
            if pa.types.is_integer(t) or pa.types.is_floating(t):
                cols.append(c)
        if not cols:
            raise ValueError("ClassifierChains: X_cols must be non-empty")
        return cols, y_cols

    def fit(self, df, target=None, *, memory_guard: Optional[MemoryGuard] = None):
        cols, y_cols = self._resolve_cols(df, target=target)
        self._X_cols = cols
        self._label_cols = y_cols
        mg = memory_guard or getattr(df, "_memory_guard", None)
        self._model = fit_chains(
            df,
            cols,
            y_cols,
            chain=self._chain,
            n_estimators=self._n_estimators,
            max_depth=self._max_depth,
            learning_rate=self._learning_rate,
            max_samples=self._max_samples,
            memory_guard=mg,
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
        K = len(self._model.models_)
        pred_names = [f"{self._output_prefix}_{i}" for i in range(K)]
        orig_schema = df._dataset.schema
        assert orig_schema is not None
        out_fields = [orig_schema.field(c) for c in df._columns]
        for cname in pred_names:
            out_fields.append(pa.field(cname, pa.int64(), nullable=True))
        out_schema = pa.schema(out_fields)

        cols = self._X_cols
        model = self._model
        thresh = self._threshold
        mg = getattr(df, "_memory_guard", None)

        def _iter_pred():
            for b in df._iter_filtered_batches(batch_size=self._batch_size):
                if mg is not None and hasattr(mg, "check_batch"):
                    mg.check_batch(b, name="chains.predict", extra_factor=3.0)
                X_b = _stack_numeric_safe(b, cols)
                preds_b = model.predict_numpy(X_b, threshold=thresh)
                arrays = [b.column(c) for c in df._columns]
                for i in range(K):
                    arrays.append(pa.array(preds_b[:, i], type=pa.int64()))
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
        """Alias to ChainsModel.predict_numpy(X)."""
        assert self._model is not None
        self._ensure_ready_for("predict_numpy")
        assert self._model is not None
        return self._model.predict_numpy(X, threshold=self._threshold)

    def predict_proba_numpy(self, X: np.ndarray) -> np.ndarray:
        """Alias to ChainsModel.predict_proba_numpy(X)."""
        assert self._model is not None
        self._ensure_ready_for("predict_proba_numpy")
        assert self._model is not None
        return self._model.predict_proba_numpy(X)

    def estimate_state_bytes(self, dc) -> int:
        from cadw.core.yaml_formula_model import estimate_card_state_bytes

        n_labels = len(self._label_cols) if self._label_cols is not None else 2
        d = len(self._X_cols) if self._X_cols is not None else max(1, len(dc.schema) - n_labels)
        return int(
            estimate_card_state_bytes(
                "fit_chains",
                dc,
                d_override=d,
                n_labels=n_labels,
                n_estimators=self._n_estimators,
                max_depth=self._max_depth,
            )
        )

    def state_bytes(self) -> int:
        if self._model is None:
            return 0
        return int(self._model.state_nbytes())

    def to_dict(self) -> dict:
        out = {
            "X_cols": self._X_cols,
            "label_cols": self._label_cols,
            "chain": self._chain,
            "n_estimators": self._n_estimators,
            "max_depth": self._max_depth,
            "learning_rate": self._learning_rate,
            "max_samples": self._max_samples,
            "batch_size": self._batch_size,
            "threshold": self._threshold,
            "output_prefix": self._output_prefix,
        }
        if self._model is not None:
            out["state"] = self._model.to_dict()
        return out

    @classmethod
    def from_dict(cls, d: dict) -> "ClassifierChains":
        step = cls(
            X_cols=d.get("X_cols"),
            label_cols=d.get("label_cols"),
            chain=d.get("chain", True),
            n_estimators=d.get("n_estimators", 30),
            max_depth=d.get("max_depth", 3),
            learning_rate=d.get("learning_rate", 0.1),
            max_samples=d.get("max_samples"),
            batch_size=d.get("batch_size"),
            threshold=d.get("threshold", 0.5),
            output_prefix=d.get("output_prefix", "pred"),
        )
        st = d.get("state")
        if st is not None:
            step._model = ChainsModel.from_dict(st)
            step._fitted_ = True
        return step


def _register_chains():
    """Register ClassifierChains with Pipeline step registry."""
    try:
        from cadw.pipeline import register_step_type
    except Exception:
        return
    try:
        register_step_type(ClassifierChains.__name__, ClassifierChains)
    except Exception:
        pass


_register_chains()
