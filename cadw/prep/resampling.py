"""Out-of-core SMOTE oversampling and streaming WeightedSample for imbalanced datasets."""
from __future__ import annotations

from typing import Any, Optional, Sequence

import numpy as np
import pyarrow as pa

from cadw.core.memory_guard import MemoryGuard
from cadw.dataset import Dataset
from cadw.steps.base import StatefulTransformer

_HEADER_BYTES = 256

class SMOTE(StatefulTransformer):
    """Out-of-core Synthetic Minority Over-sampling Technique (Chawla et al. 2002, JAIR)."""

    is_barrier = True
    _streamable = False
    cadw_function = "SMOTE"

    def __init__(
        self,
        feature_cols: Optional[Sequence[str]] = None,
        *,
        y_col: str = "target",
        k_neighbors: int = 5,
        sampling_strategy: float = 1.0,
        random_state: int = 42,
    ) -> None:
        if int(k_neighbors) < 1:
            raise ValueError(f"SMOTE: k_neighbors must be >= 1; got {k_neighbors}")
        if not (0.0 < float(sampling_strategy) <= 1.0):
            raise ValueError(f"SMOTE: sampling_strategy must be in (0, 1]; got {sampling_strategy}")
        self.feature_cols: Optional[list[str]] = list(feature_cols) if feature_cols is not None else None
        self.y_col = str(y_col)
        self.k_neighbors = int(k_neighbors)
        self.sampling_strategy = float(sampling_strategy)
        self.random_state = int(random_state)
        self._minority_label_: Any = None
        self._majority_label_: Any = None
        self._n_synthetic_: int = 0

    def _resolve_features(self, df) -> list[str]:
        if self.feature_cols is not None:
            for c in self.feature_cols:
                if c not in df.columns:
                    raise KeyError(f"SMOTE: unknown feature column {c!r}")
            return list(self.feature_cols)
        schema = df._dataset.schema
        assert schema is not None
        return [
            c for c in df.columns
            if c != self.y_col and (pa.types.is_integer(schema.field(c).type) or pa.types.is_floating(schema.field(c).type))
        ]

    def fit(self, df, target=None, *, memory_guard: Optional[MemoryGuard] = None):
        if isinstance(target, str) and target:
            self.y_col = target
        if self.y_col not in df.columns:
            raise KeyError(f"SMOTE: target column {self.y_col!r} not found")
        self.feature_cols = self._resolve_features(df)

        cls_counts: dict[Any, int] = {}
        for b in df.select([self.y_col])._iter_filtered_batches():
            if b.num_rows == 0:
                continue
            for lbl in b.column(self.y_col).to_pylist():
                if lbl is not None:
                    cls_counts[lbl] = cls_counts.get(lbl, 0) + 1
        labels = list(cls_counts.keys())
        counts = list(cls_counts.values())
        if len(labels) < 2:
            raise ValueError("SMOTE: target column must contain at least 2 classes")

        pairs = sorted(zip(labels, counts), key=lambda kv: int(kv[1]))
        self._minority_label_, n_min = pairs[0][0], int(pairs[0][1])
        self._majority_label_, n_maj = pairs[-1][0], int(pairs[-1][1])
        target_min = int(np.ceil(n_maj * self.sampling_strategy))
        self._n_synthetic_ = max(0, target_min - n_min)
        self._fitted_ = True
        return self

    def fit_resample(self, df, target=None, *, memory_guard: Optional[MemoryGuard] = None):
        """Stream majority + original minority batches, then stream synthesized minority batches to disk."""
        from cadw import CadwDataFrame

        mg = memory_guard if memory_guard is not None else getattr(df, "_memory_guard", None) or MemoryGuard(max_memory_mb=64)
        self.fit(df, target=target, memory_guard=mg)
        f_cols = self.feature_cols or []
        d = len(f_cols)
        n_syn = self._n_synthetic_
        min_lbl = self._minority_label_
        rng = np.random.default_rng(self.random_state)

        # Collect compact minority feature pool (O(n_minority * d) RAM, guarded before allocation)
        min_df = df.select([*f_cols, self.y_col])[df[self.y_col] == min_lbl]
        n_min = int(min_df.count())
        pool_cap = min(max(1, n_min), 1024)
        mg.check_state(_HEADER_BYTES + pool_cap * max(1, d) * 8 * 2 + 512 * pool_cap * 8, name="smote.minority_pool")

        min_chunks: list[np.ndarray] = []
        for b in min_df._iter_filtered_batches():
            if b.num_rows == 0:
                continue
            mg.check_batch(b, name="smote.collect_minority", extra_factor=1.5)
            mat = np.column_stack([
                b.column(c).to_numpy(zero_copy_only=False).astype(np.float64, copy=False) for c in f_cols
            ])
            min_chunks.append(mat)
        X_min = np.vstack(min_chunks) if min_chunks else np.zeros((0, d), dtype=np.float64)

        out_schema = pa.schema([
            *[pa.field(c, pa.float64(), nullable=True) for c in f_cols],
            pa.field(self.y_col, df._dataset.schema.field(self.y_col).type, nullable=True),
        ])

        def _iter_resampled():
            # 1. Stream all original rows (only projected feature + target columns)
            for b in df.select([*f_cols, self.y_col])._iter_filtered_batches():
                if b.num_rows == 0:
                    continue
                mg.check_batch(b, name="smote.stream_orig", extra_factor=1.5)
                arrays = [
                    pa.array(b.column(c).to_numpy(zero_copy_only=False).astype(np.float64, copy=False), type=pa.float64())
                    for c in f_cols
                ]
                arrays.append(b.column(self.y_col))
                yield pa.RecordBatch.from_arrays(arrays, schema=out_schema)

            # 2. Synthesize minority points in bounded batches
            if n_syn > 0 and X_min.shape[0] >= 2:
                X_pool = X_min if X_min.shape[0] <= 1024 else X_min[rng.choice(X_min.shape[0], size=1024, replace=False)]
                p_n = X_pool.shape[0]
                k_eff = min(self.k_neighbors, p_n - 1)
                batch_cap = 512
                rem = n_syn
                while rem > 0:
                    cur = min(rem, batch_cap)
                    rem -= cur
                    base_i = rng.integers(0, p_n, size=cur)
                    _A = X_pool[base_i]; dists = np.sqrt(np.maximum(0.0, np.sum(_A * _A, axis=1, keepdims=True) + np.sum(X_pool * X_pool, axis=1)[None, :] - 2.0 * (_A @ X_pool.T)))
                    dists[np.arange(cur), base_i] = np.inf
                    nn_idx = np.argpartition(dists, kth=k_eff - 1, axis=1)[:, :k_eff]
                    nbr_i = nn_idx[np.arange(cur), rng.integers(0, k_eff, size=cur)]
                    alpha = rng.uniform(0.0, 1.0, size=(cur, 1))
                    syn_x = X_pool[base_i] + alpha * (X_pool[nbr_i] - X_pool[base_i])
                    arrays = [pa.array(syn_x[:, j], type=pa.float64()) for j in range(d)]
                    arrays.append(pa.array([min_lbl] * cur, type=out_schema.field(self.y_col).type))
                    yield pa.RecordBatch.from_arrays(arrays, schema=out_schema)

        ds = Dataset.from_batches(out_schema, _iter_resampled(), df._new_dataset_dir())
        return CadwDataFrame(ds, memory_guard=mg, spill_dir=getattr(df, "_spill_dir", None))

    def transform(self, df):
        return self.fit_resample(df)

    def state_bytes(self) -> int:
        return _HEADER_BYTES if getattr(self, "_fitted_", False) else 0

    def estimate_state_bytes(self, dc=None) -> int:
        d = len(self.feature_cols) if self.feature_cols else (len(getattr(dc, "columns", ())) or 4)
        return _HEADER_BYTES + 256 * d * 8

    def to_dict(self) -> dict[str, Any]:
        return {
            "feature_cols": list(self.feature_cols) if self.feature_cols is not None else None,
            "y_col": self.y_col, "k_neighbors": self.k_neighbors,
            "sampling_strategy": self.sampling_strategy, "random_state": self.random_state,
            "minority_label": self._minority_label_, "majority_label": self._majority_label_,
            "n_synthetic": self._n_synthetic_, "fitted": bool(getattr(self, "_fitted_", False)),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "SMOTE":
        if "state" in d and isinstance(d["state"], dict):
            d = {**d, **d["state"]}
        obj = cls(
            feature_cols=d.get("feature_cols"), y_col=d.get("y_col", "target"),
            k_neighbors=int(d.get("k_neighbors", 5)), sampling_strategy=float(d.get("sampling_strategy", 1.0)),
            random_state=int(d.get("random_state", 42)),
        )
        obj._minority_label_ = d.get("minority_label")
        obj._majority_label_ = d.get("majority_label")
        obj._n_synthetic_ = int(d.get("n_synthetic", 0))
        obj._fitted_ = bool(d.get("fitted", False))
        return obj

class WeightedSample(StatefulTransformer):
    """Streaming O(batch)-RAM importance-weighted row sampler with replacement or Poisson acceptance."""

    is_barrier = False
    _streamable = True
    cadw_function = "WeightedSample"

    def __init__(
        self,
        weight_col: str,
        *,
        frac: float = 1.0,
        replace: bool = True,
        random_state: int = 42,
    ) -> None:
        if float(frac) <= 0.0:
            raise ValueError(f"WeightedSample: frac must be > 0; got {frac}")
        self.weight_col = str(weight_col)
        self.frac = float(frac)
        self.replace = bool(replace)
        self.random_state = int(random_state)
        self._mean_weight_: float = 1.0

    def fit_iter(self, batches, schema: pa.Schema):
        tot_w = 0.0
        tot_n = 0
        for b in batches:
            if b.num_rows > 0 and self.weight_col in b.schema.names:
                w = b.column(self.weight_col).to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
                valid = w[~np.isnan(w) & (w > 0.0)]
                tot_w += float(np.sum(valid))
                tot_n += int(len(valid))
            yield b
        self._mean_weight_ = (tot_w / tot_n) if tot_n > 0 else 1.0
        self._fitted_ = True

    def fit(self, df, target=None, *, memory_guard: Optional[MemoryGuard] = None):
        if self.weight_col not in df.columns:
            raise KeyError(f"WeightedSample: weight column {self.weight_col!r} not found")
        mw = float(df[self.weight_col].mean())
        self._mean_weight_ = mw if (not np.isnan(mw) and mw > 0.0) else 1.0
        self._fitted_ = True
        return self

    def transform_batches(self, batches, schema: pa.Schema):
        if not getattr(self, "_fitted_", False):
            raise RuntimeError("WeightedSample: call fit() before transform()")
        rng = np.random.default_rng(self.random_state)
        out_schema = pa.schema([pa.field(f.name, f.type, nullable=True) for f in schema])
        scale = self.frac / max(self._mean_weight_, 1e-12)

        for b in batches:
            nb = b.num_rows
            if nb == 0:
                continue
            w = b.column(self.weight_col).to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
            w_clean = np.where(np.isnan(w) | (w < 0.0), 0.0, w)
            expected = w_clean * scale
            if self.replace:
                counts = rng.poisson(expected)
                idx = np.repeat(np.arange(nb, dtype=np.int64), counts)
            else:
                probs = np.clip(expected, 0.0, 1.0)
                idx = np.flatnonzero(rng.uniform(0.0, 1.0, size=nb) < probs).astype(np.int64)
            if len(idx) > 0:
                taken = b.take(pa.array(idx, type=pa.int64()))
                yield pa.RecordBatch.from_arrays([taken.column(f.name) for f in out_schema], schema=out_schema)

    def transform(self, df):
        from cadw import CadwDataFrame
        mg = getattr(df, "_memory_guard", None) or MemoryGuard(max_memory_mb=64)
        self.fit(df, memory_guard=mg)
        out_schema = pa.schema([pa.field(f.name, f.type, nullable=True) for f in df._dataset.schema])
        ds = Dataset.from_batches(out_schema, self.transform_batches(df._iter_filtered_batches(), df._dataset.schema), df._new_dataset_dir())
        return CadwDataFrame(ds, memory_guard=mg, spill_dir=getattr(df, "_spill_dir", None))

    def state_bytes(self) -> int:
        return 64 if getattr(self, "_fitted_", False) else 0

    def estimate_state_bytes(self, dc=None) -> int:
        return 128

    def to_dict(self) -> dict[str, Any]:
        return {
            "weight_col": self.weight_col, "frac": self.frac,
            "replace": self.replace, "random_state": self.random_state,
            "mean_weight": self._mean_weight_, "fitted": bool(getattr(self, "_fitted_", False)),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "WeightedSample":
        if "state" in d and isinstance(d["state"], dict):
            d = {**d, **d["state"]}
        obj = cls(
            weight_col=d["weight_col"], frac=float(d.get("frac", 1.0)),
            replace=bool(d.get("replace", True)), random_state=int(d.get("random_state", 42)),
        )
        obj._mean_weight_ = float(d.get("mean_weight", 1.0))
        obj._fitted_ = bool(d.get("fitted", False))
        return obj

from cadw.pipeline import register_step_type as _register_step_type
_register_step_type("SMOTE", SMOTE)
_register_step_type("WeightedSample", WeightedSample)

class RandomUnderSampler(StatefulTransformer):
    """Streaming O(batch)-RAM random majority undersampler supporting binary and multiclass targets."""

    is_barrier = True
    _streamable = False
    cadw_function = "RandomUnderSampler"

    def __init__(
        self,
        *,
        y_col: str = "target",
        sampling_strategy: float = 1.0,
        random_state: int = 42,
    ) -> None:
        if not (0.0 < float(sampling_strategy) <= 1.0):
            raise ValueError(f"RandomUnderSampler: sampling_strategy must be in (0, 1]; got {sampling_strategy}")
        self.y_col = str(y_col)
        self.sampling_strategy = float(sampling_strategy)
        self.random_state = int(random_state)
        self._keep_probs_: dict[Any, float] = {}

    def fit(self, df, target=None, *, memory_guard: Optional[MemoryGuard] = None):
        if isinstance(target, str) and target:
            self.y_col = target
        if self.y_col not in df.columns:
            raise KeyError(f"RandomUnderSampler: target column {self.y_col!r} not found")
        cls_counts: dict[Any, int] = {}
        for b in df.select([self.y_col])._iter_filtered_batches():
            if b.num_rows == 0:
                continue
            for lbl in b.column(self.y_col).to_pylist():
                if lbl is not None:
                    cls_counts[lbl] = cls_counts.get(lbl, 0) + 1
        if len(cls_counts) < 2:
            raise ValueError("RandomUnderSampler: target must have at least 2 classes")
        min_cnt = min(cls_counts.values())
        target_cnt = max(1.0, float(min_cnt) / self.sampling_strategy)
        self._keep_probs_ = {lbl: min(1.0, target_cnt / max(cnt, 1)) for lbl, cnt in cls_counts.items()}
        self._fitted_ = True
        return self

    def transform_batches(self, batches, schema: pa.Schema):
        if not getattr(self, "_fitted_", False):
            raise RuntimeError("RandomUnderSampler: call fit() before transform()")
        rng = np.random.default_rng(self.random_state)
        out_schema = pa.schema([pa.field(f.name, f.type, nullable=True) for f in schema])
        for b in batches:
            nb = b.num_rows
            if nb == 0:
                continue
            ys = b.column(self.y_col).to_pylist()
            probs = np.array([self._keep_probs_.get(lbl, 1.0) for lbl in ys], dtype=np.float64)
            idx = np.flatnonzero(rng.uniform(0.0, 1.0, size=nb) < probs).astype(np.int64)
            if len(idx) > 0:
                taken = b.take(pa.array(idx, type=pa.int64()))
                yield pa.RecordBatch.from_arrays([taken.column(f.name) for f in out_schema], schema=out_schema)

    def transform(self, df):
        from cadw import CadwDataFrame
        mg = getattr(df, "_memory_guard", None) or MemoryGuard(max_memory_mb=64)
        self.fit(df, memory_guard=mg)
        out_schema = pa.schema([pa.field(f.name, f.type, nullable=True) for f in df._dataset.schema])
        ds = Dataset.from_batches(out_schema, self.transform_batches(df._iter_filtered_batches(), df._dataset.schema), df._new_dataset_dir())
        return CadwDataFrame(ds, memory_guard=mg, spill_dir=getattr(df, "_spill_dir", None))

    def state_bytes(self) -> int:
        return 64 + len(self._keep_probs_) * 32 if self._keep_probs_ else 0

    def estimate_state_bytes(self, dc=None) -> int:
        return 256

    def to_dict(self) -> dict[str, Any]:
        return {
            "y_col": self.y_col, "sampling_strategy": self.sampling_strategy,
            "random_state": self.random_state,
            "keep_probs": [[k, v] for k, v in self._keep_probs_.items()],
            "fitted": bool(getattr(self, "_fitted_", False)),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "RandomUnderSampler":
        if "state" in d and isinstance(d["state"], dict):
            d = {**d, **d["state"]}
        obj = cls(y_col=d.get("y_col", "target"), sampling_strategy=float(d.get("sampling_strategy", 1.0)), random_state=int(d.get("random_state", 42)))
        obj._keep_probs_ = {k: float(v) for k, v in d.get("keep_probs", [])}
        obj._fitted_ = bool(d.get("fitted", False))
        return obj

class SMOTENC(StatefulTransformer):
    """Out-of-core SMOTE-NC (Chawla et al. 2002) for mixed numeric and categorical features."""

    is_barrier = True
    _streamable = False
    cadw_function = "SMOTENC"

    def __init__(
        self,
        num_cols: Sequence[str],
        cat_cols: Sequence[str],
        *,
        y_col: str = "target",
        k_neighbors: int = 5,
        sampling_strategy: float = 1.0,
        random_state: int = 42,
    ) -> None:
        self.num_cols = list(num_cols)
        self.cat_cols = list(cat_cols)
        self.y_col = str(y_col)
        self.k_neighbors = int(k_neighbors)
        self.sampling_strategy = float(sampling_strategy)
        self.random_state = int(random_state)
        self._minority_label_: Any = None
        self._n_synthetic_: int = 0

    def fit(self, df, target=None, *, memory_guard: Optional[MemoryGuard] = None):
        if isinstance(target, str) and target:
            self.y_col = target
        cls_counts: dict[Any, int] = {}
        for b in df.select([self.y_col])._iter_filtered_batches():
            for lbl in b.column(self.y_col).to_pylist():
                if lbl is not None:
                    cls_counts[lbl] = cls_counts.get(lbl, 0) + 1
        pairs = sorted(cls_counts.items(), key=lambda kv: kv[1])
        self._minority_label_, n_min = pairs[0][0], pairs[0][1]
        n_maj = pairs[-1][1]
        self._n_synthetic_ = max(0, int(np.ceil(n_maj * self.sampling_strategy)) - n_min)
        self._fitted_ = True
        return self

    def fit_resample(self, df, target=None, *, memory_guard: Optional[MemoryGuard] = None):
        from cadw import CadwDataFrame

        mg = memory_guard if memory_guard is not None else getattr(df, "_memory_guard", None) or MemoryGuard(max_memory_mb=64)
        self.fit(df, target=target, memory_guard=mg)
        min_lbl = self._minority_label_
        n_syn = self._n_synthetic_
        rng = np.random.default_rng(self.random_state)
        all_cols = [*self.num_cols, *self.cat_cols, self.y_col]

        min_df = df.select(all_cols)[df[self.y_col] == min_lbl]
        n_min = int(min_df.count())
        d_num = len(self.num_cols)
        pool_cap = min(max(1, n_min), 1024)
        mg.check_state(_HEADER_BYTES + pool_cap * max(1, d_num) * 8 * 2 + 512 * pool_cap * 8, name="smotenc.pool")

        num_chunks: list[np.ndarray] = []
        cat_lists: dict[str, list[Any]] = {c: [] for c in self.cat_cols}
        for b in min_df._iter_filtered_batches():
            if b.num_rows == 0:
                continue
            mg.check_batch(b, name="smotenc.collect", extra_factor=1.5)
            if d_num > 0:
                num_chunks.append(np.column_stack([b.column(c).to_numpy(zero_copy_only=False).astype(np.float64, copy=False) for c in self.num_cols]))
            for c in self.cat_cols:
                cat_lists[c].extend(b.column(c).to_pylist())
        X_num = np.vstack(num_chunks) if num_chunks else np.zeros((n_min, d_num), dtype=np.float64)

        out_schema = pa.schema([
            *[pa.field(c, pa.float64(), nullable=True) for c in self.num_cols],
            *[pa.field(c, df._dataset.schema.field(c).type, nullable=True) for c in self.cat_cols],
            pa.field(self.y_col, df._dataset.schema.field(self.y_col).type, nullable=True),
        ])

        def _iter_out():
            for b in df.select(all_cols)._iter_filtered_batches():
                if b.num_rows == 0:
                    continue
                mg.check_batch(b, name="smotenc.stream", extra_factor=1.5)
                arrays = [pa.array(b.column(c).to_numpy(zero_copy_only=False).astype(np.float64, copy=False), type=pa.float64()) for c in self.num_cols]
                arrays.extend([b.column(c) for c in self.cat_cols])
                arrays.append(b.column(self.y_col))
                yield pa.RecordBatch.from_arrays(arrays, schema=out_schema)

            if n_syn > 0 and n_min >= 2:
                sel_idx = np.arange(n_min) if n_min <= 1024 else rng.choice(n_min, size=1024, replace=False)
                p_n = len(sel_idx)
                X_pool = X_num[sel_idx]
                cat_pool = {c: [cat_lists[c][int(i)] for i in sel_idx] for c in self.cat_cols}
                k_eff = min(self.k_neighbors, p_n - 1)
                std_num = np.maximum(np.std(X_pool, axis=0), 1e-8) if d_num > 0 else np.ones(0)
                X_scaled = (X_pool / std_num) if d_num > 0 else X_pool

                rem = n_syn
                while rem > 0:
                    cur = min(rem, 512)
                    rem -= cur
                    base_i = rng.integers(0, p_n, size=cur)
                    if d_num > 0:
                        _A = X_scaled[base_i]; dists = np.sqrt(np.maximum(0.0, np.sum(_A * _A, axis=1, keepdims=True) + np.sum(X_scaled * X_scaled, axis=1)[None, :] - 2.0 * (_A @ X_scaled.T)))
                    else:
                        dists = np.zeros((cur, p_n), dtype=np.float64)
                    for c in self.cat_cols:
                        arr_c = np.asarray(cat_pool[c], dtype=object)
                        dists += (arr_c[base_i, None] != arr_c[None, :]).astype(np.float64)
                    dists[np.arange(cur), base_i] = np.inf
                    nn_idx = np.argpartition(dists, kth=k_eff - 1, axis=1)[:, :k_eff]
                    nbr_i = nn_idx[np.arange(cur), rng.integers(0, k_eff, size=cur)]
                    alpha = rng.uniform(0.0, 1.0, size=(cur, 1))
                    syn_num = X_pool[base_i] + alpha * (X_pool[nbr_i] - X_pool[base_i]) if d_num > 0 else np.zeros((cur, 0))
                    arrays = [pa.array(syn_num[:, j], type=pa.float64()) for j in range(d_num)]
                    for c in self.cat_cols:
                        arr_c = cat_pool[c]
                        syn_c = []
                        for row_k in range(cur):
                            votes: dict[Any, int] = {}
                            for ni in nn_idx[row_k]:
                                v = arr_c[int(ni)]
                                votes[v] = votes.get(v, 0) + 1
                            syn_c.append(max(votes.items(), key=lambda kv: kv[1])[0])
                        arrays.append(pa.array(syn_c, type=out_schema.field(c).type))
                    arrays.append(pa.array([min_lbl] * cur, type=out_schema.field(self.y_col).type))
                    yield pa.RecordBatch.from_arrays(arrays, schema=out_schema)

        ds = Dataset.from_batches(out_schema, _iter_out(), df._new_dataset_dir())
        return CadwDataFrame(ds, memory_guard=mg, spill_dir=getattr(df, "_spill_dir", None))

    def transform(self, df):
        return self.fit_resample(df)

    def state_bytes(self) -> int:
        return _HEADER_BYTES if getattr(self, "_fitted_", False) else 0

    def estimate_state_bytes(self, dc=None) -> int:
        return _HEADER_BYTES + 256 * max(1, len(self.num_cols) + len(self.cat_cols)) * 8

    def to_dict(self) -> dict[str, Any]:
        return {
            "num_cols": list(self.num_cols), "cat_cols": list(self.cat_cols),
            "y_col": self.y_col, "k_neighbors": self.k_neighbors,
            "sampling_strategy": self.sampling_strategy, "random_state": self.random_state,
            "fitted": bool(getattr(self, "_fitted_", False)),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "SMOTENC":
        if "state" in d and isinstance(d["state"], dict):
            d = {**d, **d["state"]}
        obj = cls(
            num_cols=d.get("num_cols", []), cat_cols=d.get("cat_cols", []),
            y_col=d.get("y_col", "target"), k_neighbors=int(d.get("k_neighbors", 5)),
            sampling_strategy=float(d.get("sampling_strategy", 1.0)), random_state=int(d.get("random_state", 42)),
        )
        obj._fitted_ = bool(d.get("fitted", False))
        return obj

_register_step_type("RandomUnderSampler", RandomUnderSampler)
_register_step_type("SMOTENC", SMOTENC)
