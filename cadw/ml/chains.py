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
        return {"label_cols": self.label_cols_, "chain": self.chain_,
                "params": self.params_}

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
        out = np.zeros((n, len(self.models_)), dtype=np.int64)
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
            buf = SpillArray(guard=mg, width=K, dtype=np.int64,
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
                   else np.zeros((0, K), dtype=np.int64))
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
             else np.zeros((0, len(P_df.columns)), dtype=np.int64))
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
    mg.check_state(model.state_nbytes(), name="chains.model")
    return model
