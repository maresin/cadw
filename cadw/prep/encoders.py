"""OneHotEncoder — out-of-core (v0.9.143-batch5, DEC-058).

Promoted from internal audit prototype.
See O_eda.yaml::OneHotEncoder card.

Fit: external_sort each categorical column -> stream unique categories
(spilled if large). State = sum(len(cats[c])) Python-object values +
per-column ndarray pointer arrays. bounded_state: true (total_categories
user param via data); refuses at guard if state_limit exceeded.

transform_batches: per-batch dense (n, total) f64, streaming. RAM
O(batch * total_categories).
"""
from __future__ import annotations

import sys as _sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator, Optional, Sequence

import numpy as np
import pyarrow as pa

from cadw.core.memory_guard import MemoryGuard, MemoryLimitExceeded
from cadw.core.spill import SpillDir
from cadw.ops.sort import external_sort, read_sorted


_HEADER_BYTES = 256


# v0.9.254: _collect_unique_column + _estimate_category_bytes moved to
# cadw.ops.dedup.unique_column_stream / estimate_category_bytes.
from cadw.ops.dedup import (  # noqa: E402
    estimate_category_bytes as _estimate_category_bytes,
    unique_column_stream,
)


def _collect_unique_column(df, col, mg, spill_dir, *, batch_size=None):
    """Backward-compat wrapper around ops.dedup.unique_column_stream."""
    return unique_column_stream(
        df._iter_filtered_batches(batch_size=batch_size),
        col, memory_guard=mg, spill_dir=spill_dir, batch_size=batch_size,
    )


@dataclass
class OneHotEncoderModel:
    categories_: dict
    feature_names_: list
    handle_unknown_: str = "ignore"
    dropped_categories_: dict = field(default_factory=dict)  # v0.9.242

    def state_nbytes(self) -> int:
        total = _sys.getsizeof(self.categories_)  # dict header
        for col, arr in self.categories_.items():
            total += _sys.getsizeof(arr)  # ndarray header + pointer array
            total += _sys.getsizeof(col)  # str key
            for v in arr:
                total += _sys.getsizeof(v)
        return int(total + _HEADER_BYTES)

    def transform_batches(
        self,
        df, *,
        batch_size: int | None = None,
        memory_guard=None,
    ) -> Iterator[pa.RecordBatch]:
        """Yield per-batch dense one-hot (n, total) f64 blocks.

        handle_unknown='ignore' -> extra unknown column per categorical col.
        handle_unknown='error'  -> raise ValueError on unseen value.
        """
        mg = memory_guard or df._memory_guard
        cols = list(self.categories_.keys())
        offsets = []
        total = 0
        for c in cols:
            offsets.append(total)
            total += len(self.categories_[c]) + (
                1 if self.handle_unknown_ == "ignore" else 0)
        cat_to_idx = [
            {v: i for i, v in enumerate(self.categories_[c])} for c in cols
        ]
        unk_idx = [len(self.categories_[c]) for c in cols]
        for batch in df._iter_filtered_batches(batch_size=batch_size):
            n = batch.num_rows
            if n == 0:
                continue
            # guard before np.zeros((n, total))
            mg.check_state(n * total * 8, name="one_hot_encoder.transform")
            out = np.zeros((n, total), dtype=np.float64)
            dropped = self.dropped_categories_ or {}
            for j, c in enumerate(cols):
                vals = batch.column(c).to_pylist()
                lookup = cat_to_idx[j]
                unk = unk_idx[j]
                start = offsets[j]
                dropped_set = dropped.get(c, set())
                for row_i, v in enumerate(vals):
                    if v in dropped_set:  # v0.9.242: reference level -> all zeros
                        continue
                    idx = lookup.get(v)
                    if idx is None:
                        if self.handle_unknown_ == "error":
                            raise ValueError(
                                f"unknown category {v!r} in column {c!r}")
                        idx = unk
                    out[row_i, start + idx] = 1.0
            yield pa.RecordBatch.from_arrays(
                [pa.array(out[:, j], type=pa.float64())
                 for j in range(total)],
                names=self.feature_names_,  # v0.9.242
            )


def fit_one_hot_encoder(
    df, *,
    categorical_cols: Sequence[str],
    handle_unknown: str = "ignore",
    drop_first: bool = False,
    memory_guard=None,
    batch_size: int | None = None,
) -> OneHotEncoderModel:
    """Fit OHE on categorical_cols (external_sort per column -> vocab).

    State = total_categories Python objects + per-column pointer arrays.
    Refuses at guard if vocab exceeds state_limit.
    """
    if handle_unknown not in ("ignore", "error"):
        raise ValueError(
            f"handle_unknown must be 'ignore'|'error', got {handle_unknown!r}")
    if not categorical_cols:
        raise ValueError("categorical_cols must be non-empty")
    mg = memory_guard or MemoryGuard(max_memory_mb=512)

    cats = {}
    dropped = {}
    feature_names = []
    with SpillDir(guard=mg, name="one_hot_vocab") as sdir:
        for c in categorical_cols:
            arr = _collect_unique_column(
                df, c, mg, sdir.root, batch_size=batch_size)
            if drop_first and len(arr) > 0:
                v0 = arr[0]
                if hasattr(v0, "item"):
                    try: v0 = v0.item()
                    except (AttributeError, ValueError): pass
                dropped[c] = {v0}  # v0.9.242: reference level
                arr = arr[1:]
            cats[c] = arr
            feature_names.extend([f"{c}_{v}" for v in arr])
            if handle_unknown == "ignore":
                feature_names.append(f"{c}__unknown")
    return OneHotEncoderModel(
        categories_=cats, feature_names_=feature_names,
        handle_unknown_=handle_unknown,
        dropped_categories_=dropped,
    )



# ====================================================================
# Step wrapper (v1.1): standalone + Pipeline identical behavior.
# Model class (OneHotEncoderModel) unchanged; wrapper composes on top.
# ====================================================================

from cadw.steps.base import Transformer  # noqa: E402


class OneHotEncoder(Transformer):
    """Barrier OHE step. Standalone:
        ohe = OneHotEncoder(["color"]); ohe.fit(df); out = ohe.transform(df)
    Pipeline: p.add_step("ohe", OneHotEncoder(["color"])).
    """
    is_barrier = True
    cadw_function = "fit_one_hot_encoder"

    def __init__(self, categorical_cols, handle_unknown="ignore",
                 drop_first=False, batch_size=None):
        self._categorical_cols = (
            [categorical_cols] if isinstance(categorical_cols, str)
            else list(categorical_cols))
        self._handle_unknown = handle_unknown
        self._drop_first = bool(drop_first)
        self._batch_size = batch_size
        self._model = None

    def _formula_extras(self):
        total = 0
        if self._model is not None:
            total = sum(len(v) for v in self._model.categories_.values())
            if self._handle_unknown == "ignore":
                total += len(self._categorical_cols)
        return {"n_cats_cols": len(self._categorical_cols),
                "total_categories": total}

    def fit(self, df, target=None):
        _params = self._plan_batch(df)
        self._model = fit_one_hot_encoder(
            df, categorical_cols=self._categorical_cols,
            handle_unknown=self._handle_unknown,
            drop_first=self._drop_first,
            memory_guard=df._memory_guard,
            batch_size=self._batch_size)
        self._fitted_ = True
        return self

    def transform(self, df):
        self._ensure_ready_for("transform")
        self._ensure_input_columns(self._categorical_cols, df._columns)
        from cadw.dataset import Dataset
        from cadw.dataframe import CadwDataFrame
        from itertools import zip_longest
        schema = self.output_schema(df._dataset.schema)
        cat_set = set(self._categorical_cols)
        passthrough = [c for c in df._columns if c not in cat_set]
        assert self._model is not None
        ohe_batches = iter(self._model.transform_batches(
            df, batch_size=self._batch_size,
            memory_guard=df._memory_guard))
        src_batches = iter(df._iter_filtered_batches(
            batch_size=self._batch_size))

        def _iter():
            for src, ohe in zip_longest(src_batches, ohe_batches):
                if src is None or ohe is None:
                    raise RuntimeError(
                        "OneHotEncoder.transform: batch count mismatch "
                        "between source and OHE batches")
                arrays = ([src.column(c) for c in passthrough]
                          + list(ohe.columns))
                yield pa.RecordBatch.from_arrays(arrays, schema=schema)

        new_ds = Dataset.from_batches(
            schema, _iter(), df._new_dataset_dir())
        return CadwDataFrame(
            new_ds, memory_guard=df._memory_guard,
            spill_dir=df._spill_dir)

    def output_schema(self, input_schema):
        cat_set = set(self._categorical_cols)
        pass_fields = [f for f in input_schema if f.name not in cat_set]
        if self._model is None:
            # Pre-fit: use compile() cache (sample-scan cardinality)
            pre = getattr(self, "_pre_fit_categories", None)
            if pre is None:
                raise RuntimeError(
                    "OneHotEncoder.output_schema: fit() not called and "
                    "no compile() cache (_pre_fit_categories)")
            ohe_fields = []
            for c in self._categorical_cols:
                for v in pre.get(c, []):
                    ohe_fields.append(
                        pa.field(f"{c}_{v}", pa.float64(), nullable=True))
                if self._handle_unknown == "ignore":
                    ohe_fields.append(
                        pa.field(f"{c}__unknown", pa.float64(), nullable=True))
            return pa.schema(pass_fields + ohe_fields)
        ohe_fields = [pa.field(n, pa.float64(), nullable=True)
                      for n in self._model.feature_names_]
        return pa.schema(pass_fields + ohe_fields)

    def estimate_output_cardinality(self, sample_df=None):
        if self._model is None:
            return None
        return len(self._model.feature_names_)

    def cardinality_columns(self):
        return list(self._categorical_cols)

    def state_bytes(self):
        if self._model is None:
            return 0
        n_cats = sum(len(v) for v in self._model.categories_.values())
        n_dropped = sum(len(s) for s in self._model.dropped_categories_.values())
        return (n_cats * 200 + n_dropped * 200
                + len(self._categorical_cols) * 128 + 256)

    def estimate_state_bytes(self, dc):
        from cadw.core.yaml_formula_model import estimate_card_state_bytes
        if self._model is not None:
            n_cats = sum(len(v) for v in self._model.categories_.values())
            d = len(self._model.categories_)
        else:
            pre = getattr(self, "_pre_fit_categories", None)
            d = (len(self._categorical_cols)
                 if self._categorical_cols is not None else len(dc.schema))
            n_cats = sum(len(v) for v in pre.values()) if pre is not None else 10 * d
        return estimate_card_state_bytes(
            "fit_one_hot_encoder", dc, d_override=d,
            total_categories=int(n_cats), n_cats_cols=int(d),
        )

    def to_dict(self):
        out = {"categorical_cols": self._categorical_cols,
               "handle_unknown": self._handle_unknown,
               "drop_first": self._drop_first,
               "batch_size": self._batch_size}
        if self._model is not None:
            out["state"] = {
                "categories_": {c: list(map(str, v))
                                for c, v in self._model.categories_.items()},
                "feature_names_": list(self._model.feature_names_),
                "handle_unknown_": self._model.handle_unknown_,
                "dropped_categories_": {
                    c: list(map(str, s))
                    for c, s in self._model.dropped_categories_.items()},
            }
        return out

    @classmethod
    def from_dict(cls, d):
        step = cls(d["categorical_cols"],
                   handle_unknown=d.get("handle_unknown", "ignore"),
                   drop_first=d.get("drop_first", False),
                   batch_size=d.get("batch_size"))
        st = d.get("state")
        if st is not None:
            cats = {c: np.asarray(v, dtype=object)
                    for c, v in st["categories_"].items()}
            dropped = {c: set(v) for c, v in
                       st.get("dropped_categories_", {}).items()}
            step._model = OneHotEncoderModel(
                categories_=cats,
                feature_names_=list(st["feature_names_"]),
                handle_unknown_=st["handle_unknown_"],
                dropped_categories_=dropped)
            step._fitted_ = True
        return step

# ==================== Categorical Encoders ====================

def _collect_category_stats(
    df,
    col: str,
    mg: MemoryGuard,
    *,
    target_col: Optional[str] = None,
    binary_target: bool = False,
    min_frequency: int = 1,
    max_categories: Optional[int] = None,
    step_name: str = "encoder",
) -> tuple[float, float, int, dict[Any, tuple[float, float, int]]]:
    """Streaming O(1)-per-category run-length aggregation over external_sort with live MemoryGuard checks."""
    cols = [col, target_col] if target_col is not None else [col]
    sub = df.select(cols)[df[target_col].notnull()] if target_col is not None else df.select(cols)[df[col].notnull()]
    sorted_df = sub.sort_values([col], ascending=True)

    stats: dict[Any, tuple[float, float, int]] = {}
    cur_cat: Any = object()
    c_sum = 0.0
    c_neg = 0.0
    c_cnt = 0
    tot_sum = 0.0
    tot_neg = 0.0
    tot_cnt = 0
    min_f = max(1, int(min_frequency))

    def _flush(cat_key: Any, s_v: float, n_v: float, cnt_v: int) -> None:
        if cnt_v >= min_f:
            stats[cat_key] = (s_v, n_v, cnt_v)
            if len(stats) % 1024 == 0:
                mg.check_state(_HEADER_BYTES + len(stats) * 128, name=f"{step_name}.vocab")

    for b in sorted_df._iter_filtered_batches():
        if b.num_rows == 0:
            continue
        mg.check_batch(b, name=f"{step_name}.fit", extra_factor=1.5)
        cats = b.column(col).to_pylist()
        if target_col is not None:
            ys = b.column(target_col).to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
            for cat, yv in zip(cats, ys):
                if cat is None or np.isnan(yv):
                    continue
                pos_v = (1.0 if yv > 0.5 else 0.0) if binary_target else float(yv)
                neg_v = (1.0 - pos_v) if binary_target else 0.0
                tot_sum += pos_v
                tot_neg += neg_v
                tot_cnt += 1
                if cat != cur_cat:
                    if c_cnt > 0:
                        _flush(cur_cat, c_sum, c_neg, c_cnt)
                    cur_cat = cat
                    c_sum = pos_v
                    c_neg = neg_v
                    c_cnt = 1
                else:
                    c_sum += pos_v
                    c_neg += neg_v
                    c_cnt += 1
        else:
            for cat in cats:
                if cat is None:
                    continue
                tot_cnt += 1
                if cat != cur_cat:
                    if c_cnt > 0:
                        _flush(cur_cat, 0.0, 0.0, c_cnt)
                    cur_cat = cat
                    c_cnt = 1
                else:
                    c_cnt += 1

    if c_cnt > 0:
        _flush(cur_cat, c_sum, c_neg, c_cnt)

    if max_categories is not None and len(stats) > int(max_categories):
        top_items = sorted(stats.items(), key=lambda kv: kv[1][2], reverse=True)[: int(max_categories)]
        stats = dict(top_items)

    mg.check_state(_HEADER_BYTES + len(stats) * 128, name=f"{step_name}.vocab_final")
    return tot_sum, tot_neg, tot_cnt, stats


"""Out-of-core TargetEncoder (with K-fold OOF fit_transform) and FrequencyEncoder."""

from typing import Any, Optional, Sequence

import numpy as np
import pyarrow as pa

from cadw.core.memory_guard import MemoryGuard
from cadw.dataset import Dataset
from cadw.steps.base import StatefulTransformer

_HEADER_BYTES = 256

class TargetEncoder(StatefulTransformer):
    """Out-of-core m-estimate TargetEncoder (Micci-Barreca 2001) with leakage-free K-fold fit_transform."""

    is_barrier = True
    _streamable = False
    cadw_function = "TargetEncoder"

    def __init__(
        self,
        columns: Optional[Sequence[str] | str] = None,
        *,
        y_col: Optional[str] = None,
        smoothing: float = 10.0,
        cv: int = 5,
        min_frequency: int = 1,
        max_categories: Optional[int] = None,
        random_state: int = 42,
    ) -> None:
        if float(smoothing) < 0.0:
            raise ValueError(f"TargetEncoder: smoothing must be >= 0; got {smoothing}")
        if int(cv) < 2:
            raise ValueError(f"TargetEncoder: cv must be >= 2; got {cv}")
        if isinstance(columns, str):
            self.columns: Optional[list[str]] = [columns]
        elif columns is not None:
            self.columns = list(columns)
        else:
            self.columns = None
        self.y_col = y_col
        self.smoothing = float(smoothing)
        self.cv = int(cv)
        self.min_frequency = max(1, int(min_frequency))
        self.max_categories = int(max_categories) if max_categories is not None else None
        self.random_state = int(random_state)
        self._prior_: float = 0.0
        self._encodings_: dict[str, dict[Any, float]] = {}

    def _resolve_cols(self, df, target_col: str) -> list[str]:
        if self.columns is not None:
            for c in self.columns:
                if c not in df.columns:
                    raise KeyError(f"TargetEncoder: unknown column {c!r}")
            return list(self.columns)
        schema = df._dataset.schema
        assert schema is not None
        return [
            c for c in df.columns
            if c != target_col and (pa.types.is_string(schema.field(c).type) or pa.types.is_large_string(schema.field(c).type) or pa.types.is_dictionary(schema.field(c).type))
        ]

    def _compute_col_stats(self, df, col: str, target_col: str, mg: MemoryGuard) -> tuple[float, dict[Any, tuple[float, int]]]:
        tot_sum, _tot_neg, tot_cnt, raw = _collect_category_stats(
            df, col, mg, target_col=target_col, min_frequency=self.min_frequency,
            max_categories=self.max_categories, step_name="target_encoder",
        )
        prior = (tot_sum / tot_cnt) if tot_cnt > 0 else 0.0
        return prior, {k: (s_v, cnt_v) for k, (s_v, _n_v, cnt_v) in raw.items()}

    def fit(self, df, target=None, *, memory_guard: Optional[MemoryGuard] = None):
        mg = memory_guard if memory_guard is not None else getattr(df, "_memory_guard", None) or MemoryGuard(max_memory_mb=64)
        t_col = target if isinstance(target, str) else self.y_col
        if not t_col or t_col not in df.columns:
            raise ValueError(f"TargetEncoder.fit requires target column name; got {t_col!r}")
        self.y_col = t_col
        cols = self._resolve_cols(df, t_col)
        self.columns = cols
        self._encodings_ = {}

        for c in cols:
            prior, stats = self._compute_col_stats(df, c, t_col, mg)
            self._prior_ = prior
            enc_map: dict[Any, float] = {}
            m = self.smoothing
            for cat, (s_y, cnt) in stats.items():
                enc_map[cat] = float((s_y + m * prior) / (cnt + m))
            self._encodings_[c] = enc_map

        mg.check_state(self.estimate_state_bytes(), name="target_encoder.state")
        self._fitted_ = True
        return self

    def transform_batches(self, batches, schema: pa.Schema):
        if not getattr(self, "_fitted_", False):
            raise RuntimeError("TargetEncoder: call fit() before transform()")
        cols = self.columns or []
        col_set = set(cols)
        out_schema = pa.schema([
            pa.field(f.name, pa.float64(), nullable=True) if f.name in col_set else pa.field(f.name, f.type, nullable=True)
            for f in schema
        ])
        prior = self._prior_
        for b in batches:
            out_arrays = []
            for name in out_schema.names:
                if name in col_set:
                    emap = self._encodings_.get(name, {})
                    vals = [emap.get(v, prior) for v in b.column(name).to_pylist()]
                    out_arrays.append(pa.array(vals, type=pa.float64()))
                else:
                    out_arrays.append(b.column(name))
            yield pa.RecordBatch.from_arrays(out_arrays, schema=out_schema)

    def transform(self, df):
        from cadw import CadwDataFrame
        mg = getattr(df, "_memory_guard", None) or MemoryGuard(max_memory_mb=64)
        cols = self._resolve_cols(df, self.y_col or "")
        self.columns = cols
        col_set = set(cols)
        out_schema = pa.schema([
            pa.field(f.name, pa.float64(), nullable=True) if f.name in col_set else pa.field(f.name, f.type, nullable=True)
            for f in df._dataset.schema
        ])
        ds = Dataset.from_batches(out_schema, self.transform_batches(df._iter_filtered_batches(), df._dataset.schema), df._new_dataset_dir())
        return CadwDataFrame(ds, memory_guard=mg, spill_dir=getattr(df, "_spill_dir", None))

    def fit_transform(self, df, target=None, *, memory_guard: Optional[MemoryGuard] = None):
        """Leakage-free out-of-fold target encoding on train data; fits full encoder for future test transforms."""
        from cadw import CadwDataFrame
        mg = memory_guard if memory_guard is not None else getattr(df, "_memory_guard", None) or MemoryGuard(max_memory_mb=64)
        t_col = target if isinstance(target, str) else self.y_col
        if not t_col or t_col not in df.columns:
            raise ValueError(f"TargetEncoder.fit_transform requires target column name; got {t_col!r}")
        self.fit(df, target=t_col, memory_guard=mg)
        cols = self.columns or []
        col_set = set(cols)

        # Compute per-fold (sum, count) per category via deterministic row hash fold assignment
        fold_stats: dict[str, list[dict[Any, tuple[float, int]]]] = {c: [{} for _ in range(self.cv)] for c in cols}
        row_idx = 0
        for b in df._iter_filtered_batches():
            nb = b.num_rows
            if nb == 0:
                continue
            mg.check_batch(b, name="target_encoder.oof_scan", extra_factor=1.5)
            ys = b.column(t_col).to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
            folds = (np.arange(row_idx, row_idx + nb) + self.random_state) % self.cv
            row_idx += nb
            for c in cols:
                cats = b.column(c).to_pylist()
                for f_id, cat, yv in zip(folds, cats, ys):
                    if np.isnan(yv):
                        continue
                    d_f = fold_stats[c][int(f_id)]
                    prev_s, prev_n = d_f.get(cat, (0.0, 0))
                    d_f[cat] = (prev_s + float(yv), prev_n + 1)

        # Full sums/counts from fitted encodings
        full_totals: dict[str, dict[Any, tuple[float, int]]] = {c: {} for c in cols}
        for c in cols:
            for f_id in range(self.cv):
                for cat, (fs, fn) in fold_stats[c][f_id].items():
                    ps, pn = full_totals[c].get(cat, (0.0, 0))
                    full_totals[c][cat] = (ps + fs, pn + fn)

        out_schema = pa.schema([
            pa.field(f.name, pa.float64(), nullable=True) if f.name in col_set else pa.field(f.name, f.type, nullable=True)
            for f in df._dataset.schema
        ])
        m = self.smoothing
        prior = self._prior_

        def _iter_oof():
            r_off = 0
            for b in df._iter_filtered_batches():
                nb = b.num_rows
                if nb == 0:
                    continue
                mg.check_batch(b, name="target_encoder.oof_emit", extra_factor=1.5)
                folds = (np.arange(r_off, r_off + nb) + self.random_state) % self.cv
                r_off += nb
                out_arrays = []
                for name in out_schema.names:
                    if name in col_set:
                        cats = b.column(name).to_pylist()
                        vals = []
                        for f_id, cat in zip(folds, cats):
                            tot_s, tot_n = full_totals[name].get(cat, (0.0, 0))
                            fld_s, fld_n = fold_stats[name][int(f_id)].get(cat, (0.0, 0))
                            rem_s = tot_s - fld_s
                            rem_n = tot_n - fld_n
                            vals.append(float((rem_s + m * prior) / (rem_n + m)) if rem_n > 0 else prior)
                        out_arrays.append(pa.array(vals, type=pa.float64()))
                    else:
                        out_arrays.append(b.column(name))
                yield pa.RecordBatch.from_arrays(out_arrays, schema=out_schema)

        ds = Dataset.from_batches(out_schema, _iter_oof(), df._new_dataset_dir())
        return CadwDataFrame(ds, memory_guard=mg, spill_dir=getattr(df, "_spill_dir", None))

    def state_bytes(self) -> int:
        if not self._encodings_:
            return 0
        return _HEADER_BYTES + sum(len(m) for m in self._encodings_.values()) * 64

    def estimate_state_bytes(self, dc=None) -> int:
        k_est = int(getattr(dc, "k_est", 0) or 100)
        d = len(self.columns) if self.columns else 2
        return _HEADER_BYTES + d * k_est * 64

    def to_dict(self) -> dict[str, Any]:
        return {
            "columns": list(self.columns) if self.columns is not None else None,
            "y_col": self.y_col, "smoothing": self.smoothing, "cv": self.cv,
            "random_state": self.random_state, "prior": self._prior_,
            "encodings": {c: [[k, v] for k, v in m.items()] for c, m in self._encodings_.items()},
            "fitted": bool(getattr(self, "_fitted_", False)),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "TargetEncoder":
        if "state" in d and isinstance(d["state"], dict):
            d = {**d, **d["state"]}
        obj = cls(
            columns=d.get("columns"), y_col=d.get("y_col"),
            smoothing=float(d.get("smoothing", 10.0)), cv=int(d.get("cv", 5)),
            random_state=int(d.get("random_state", 42)),
        )
        obj._prior_ = float(d.get("prior", 0.0))
        obj._encodings_ = {c: {k: float(v) for k, v in pairs} for c, pairs in d.get("encodings", {}).items()}
        obj._fitted_ = bool(d.get("fitted", False))
        return obj

class FrequencyEncoder(StatefulTransformer):
    """Out-of-core frequency / normalized-frequency categorical encoder via external_sort."""

    is_barrier = True
    _streamable = False
    cadw_function = "FrequencyEncoder"

    def __init__(self, columns: Optional[Sequence[str] | str] = None, *, normalize: bool = True, min_frequency: int = 1, max_categories: Optional[int] = None) -> None:
        if isinstance(columns, str):
            self.columns: Optional[list[str]] = [columns]
        elif columns is not None:
            self.columns = list(columns)
        else:
            self.columns = None
        self.normalize = bool(normalize)
        self.min_frequency = max(1, int(min_frequency))
        self.max_categories = int(max_categories) if max_categories is not None else None
        self._freq_: dict[str, dict[Any, float]] = {}

    def _resolve_cols(self, df) -> list[str]:
        if self.columns is not None:
            for c in self.columns:
                if c not in df.columns:
                    raise KeyError(f"FrequencyEncoder: unknown column {c!r}")
            return list(self.columns)
        schema = df._dataset.schema
        assert schema is not None
        return [
            c for c in df.columns
            if pa.types.is_string(schema.field(c).type) or pa.types.is_large_string(schema.field(c).type) or pa.types.is_dictionary(schema.field(c).type)
        ]

    def fit(self, df, target=None, *, memory_guard: Optional[MemoryGuard] = None):
        mg = memory_guard if memory_guard is not None else getattr(df, "_memory_guard", None) or MemoryGuard(max_memory_mb=64)
        cols = self._resolve_cols(df)
        self.columns = cols
        self._freq_ = {}

        for c in cols:
            _ts, _tn, tot_n, raw = _collect_category_stats(
                df, c, mg, min_frequency=self.min_frequency,
                max_categories=self.max_categories, step_name="frequency_encoder",
            )
            denom = float(tot_n) if (self.normalize and tot_n > 0) else 1.0
            self._freq_[c] = {k: float(cnt_v) / denom for k, (_s, _n, cnt_v) in raw.items()}

        mg.check_state(self.estimate_state_bytes(), name="frequency_encoder.state")
        self._fitted_ = True
        return self

    def transform_batches(self, batches, schema: pa.Schema):
        if not getattr(self, "_fitted_", False):
            raise RuntimeError("FrequencyEncoder: call fit() before transform()")
        cols = self.columns or []
        col_set = set(cols)
        out_schema = pa.schema([
            pa.field(f.name, pa.float64(), nullable=True) if f.name in col_set else pa.field(f.name, f.type, nullable=True)
            for f in schema
        ])
        for b in batches:
            out_arrays = []
            for name in out_schema.names:
                if name in col_set:
                    fmap = self._freq_.get(name, {})
                    vals = [fmap.get(v, 0.0) for v in b.column(name).to_pylist()]
                    out_arrays.append(pa.array(vals, type=pa.float64()))
                else:
                    out_arrays.append(b.column(name))
            yield pa.RecordBatch.from_arrays(out_arrays, schema=out_schema)

    def transform(self, df):
        from cadw import CadwDataFrame
        mg = getattr(df, "_memory_guard", None) or MemoryGuard(max_memory_mb=64)
        cols = self._resolve_cols(df)
        self.columns = cols
        col_set = set(cols)
        out_schema = pa.schema([
            pa.field(f.name, pa.float64(), nullable=True) if f.name in col_set else pa.field(f.name, f.type, nullable=True)
            for f in df._dataset.schema
        ])
        ds = Dataset.from_batches(out_schema, self.transform_batches(df._iter_filtered_batches(), df._dataset.schema), df._new_dataset_dir())
        return CadwDataFrame(ds, memory_guard=mg, spill_dir=getattr(df, "_spill_dir", None))

    def state_bytes(self) -> int:
        return _HEADER_BYTES + sum(len(m) for m in self._freq_.values()) * 64 if self._freq_ else 0

    def estimate_state_bytes(self, dc=None) -> int:
        k_est = int(getattr(dc, "k_est", 0) or 100)
        d = len(self.columns) if self.columns else 2
        return _HEADER_BYTES + d * k_est * 64

    def to_dict(self) -> dict[str, Any]:
        return {
            "columns": list(self.columns) if self.columns is not None else None,
            "normalize": self.normalize,
            "freq": {c: [[k, v] for k, v in m.items()] for c, m in self._freq_.items()},
            "fitted": bool(getattr(self, "_fitted_", False)),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "FrequencyEncoder":
        if "state" in d and isinstance(d["state"], dict):
            d = {**d, **d["state"]}
        obj = cls(columns=d.get("columns"), normalize=bool(d.get("normalize", True)))
        obj._freq_ = {c: {k: float(v) for k, v in pairs} for c, pairs in d.get("freq", {}).items()}
        obj._fitted_ = bool(d.get("fitted", False))
        return obj

from cadw.pipeline import register_step_type as _register_step_type
_register_step_type("TargetEncoder", TargetEncoder)
_register_step_type("FrequencyEncoder", FrequencyEncoder)

class OrdinalEncoder(StatefulTransformer):
    """Out-of-core deterministic ordinal category encoder (0..K-1) via external_sort."""

    is_barrier = True
    _streamable = False
    cadw_function = "OrdinalEncoder"

    def __init__(self, columns: Optional[Sequence[str] | str] = None, *, unknown_value: float = -1.0, min_frequency: int = 1, max_categories: Optional[int] = None) -> None:
        if isinstance(columns, str):
            self.columns: Optional[list[str]] = [columns]
        elif columns is not None:
            self.columns = list(columns)
        else:
            self.columns = None
        self.unknown_value = float(unknown_value)
        self.min_frequency = max(1, int(min_frequency))
        self.max_categories = int(max_categories) if max_categories is not None else None
        self._mapping_: dict[str, dict[Any, float]] = {}

    def _resolve_cols(self, df) -> list[str]:
        if self.columns is not None:
            for c in self.columns:
                if c not in df.columns:
                    raise KeyError(f"OrdinalEncoder: unknown column {c!r}")
            return list(self.columns)
        schema = df._dataset.schema
        assert schema is not None
        return [
            c for c in df.columns
            if pa.types.is_string(schema.field(c).type) or pa.types.is_large_string(schema.field(c).type) or pa.types.is_dictionary(schema.field(c).type)
        ]

    def fit(self, df, target=None, *, memory_guard: Optional[MemoryGuard] = None):
        mg = memory_guard if memory_guard is not None else getattr(df, "_memory_guard", None) or MemoryGuard(max_memory_mb=64)
        cols = self._resolve_cols(df)
        self.columns = cols
        self._mapping_ = {}
        for c in cols:
            _ts, _tn, _tot, raw = _collect_category_stats(
                df, c, mg, min_frequency=self.min_frequency,
                max_categories=self.max_categories, step_name="ordinal_encoder",
            )
            self._mapping_[c] = {k: float(i) for i, k in enumerate(sorted(raw.keys(), key=str))}
        mg.check_state(self.estimate_state_bytes(), name="ordinal_encoder.state")
        self._fitted_ = True
        return self

    def transform_batches(self, batches, schema: pa.Schema):
        if not getattr(self, "_fitted_", False):
            raise RuntimeError("OrdinalEncoder: call fit() before transform()")
        cols = self.columns or []
        col_set = set(cols)
        out_schema = pa.schema([
            pa.field(f.name, pa.float64(), nullable=True) if f.name in col_set else pa.field(f.name, f.type, nullable=True)
            for f in schema
        ])
        unk = self.unknown_value
        for b in batches:
            out_arrays = []
            for name in out_schema.names:
                if name in col_set:
                    cmap = self._mapping_.get(name, {})
                    vals = [cmap.get(v, unk) for v in b.column(name).to_pylist()]
                    out_arrays.append(pa.array(vals, type=pa.float64()))
                else:
                    out_arrays.append(b.column(name))
            yield pa.RecordBatch.from_arrays(out_arrays, schema=out_schema)

    def transform(self, df):
        from cadw import CadwDataFrame
        mg = getattr(df, "_memory_guard", None) or MemoryGuard(max_memory_mb=64)
        self.columns = self._resolve_cols(df)
        col_set = set(self.columns)
        out_schema = pa.schema([
            pa.field(f.name, pa.float64(), nullable=True) if f.name in col_set else pa.field(f.name, f.type, nullable=True)
            for f in df._dataset.schema
        ])
        ds = Dataset.from_batches(out_schema, self.transform_batches(df._iter_filtered_batches(), df._dataset.schema), df._new_dataset_dir())
        return CadwDataFrame(ds, memory_guard=mg, spill_dir=getattr(df, "_spill_dir", None))

    def state_bytes(self) -> int:
        return _HEADER_BYTES + sum(len(m) for m in self._mapping_.values()) * 64 if self._mapping_ else 0

    def estimate_state_bytes(self, dc=None) -> int:
        k_est = int(getattr(dc, "k_est", 0) or 100)
        d = len(self.columns) if self.columns else 2
        return _HEADER_BYTES + d * k_est * 64

    def to_dict(self) -> dict[str, Any]:
        return {
            "columns": list(self.columns) if self.columns is not None else None,
            "unknown_value": self.unknown_value,
            "mapping": {c: [[k, v] for k, v in m.items()] for c, m in self._mapping_.items()},
            "fitted": bool(getattr(self, "_fitted_", False)),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "OrdinalEncoder":
        if "state" in d and isinstance(d["state"], dict):
            d = {**d, **d["state"]}
        obj = cls(columns=d.get("columns"), unknown_value=float(d.get("unknown_value", -1.0)))
        obj._mapping_ = {c: {k: float(v) for k, v in pairs} for c, pairs in d.get("mapping", {}).items()}
        obj._fitted_ = bool(d.get("fitted", False))
        return obj

class WOEEncoder(StatefulTransformer):
    """Out-of-core Weight of Evidence (WoE) & Information Value (IV) binary target encoder (Siddiqi 2006)."""

    is_barrier = True
    _streamable = False
    cadw_function = "WOEEncoder"

    def __init__(
        self,
        columns: Optional[Sequence[str] | str] = None,
        *,
        y_col: Optional[str] = None,
        regularization: float = 1.0,
    ) -> None:
        if float(regularization) <= 0.0:
            raise ValueError(f"WOEEncoder: regularization must be > 0; got {regularization}")
        if isinstance(columns, str):
            self.columns: Optional[list[str]] = [columns]
        elif columns is not None:
            self.columns = list(columns)
        else:
            self.columns = None
        self.y_col = y_col
        self.regularization = float(regularization)
        self._woe_: dict[str, dict[Any, float]] = {}
        self.iv_: dict[str, float] = {}

    def _resolve_cols(self, df, target_col: str) -> list[str]:
        if self.columns is not None:
            for c in self.columns:
                if c not in df.columns:
                    raise KeyError(f"WOEEncoder: unknown column {c!r}")
            return list(self.columns)
        schema = df._dataset.schema
        assert schema is not None
        return [
            c for c in df.columns
            if c != target_col and (pa.types.is_string(schema.field(c).type) or pa.types.is_large_string(schema.field(c).type) or pa.types.is_dictionary(schema.field(c).type))
        ]

    def fit(self, df, target=None, *, memory_guard: Optional[MemoryGuard] = None):
        mg = memory_guard if memory_guard is not None else getattr(df, "_memory_guard", None) or MemoryGuard(max_memory_mb=64)
        t_col = target if isinstance(target, str) else self.y_col
        if not t_col or t_col not in df.columns:
            raise ValueError(f"WOEEncoder.fit requires binary target column; got {t_col!r}")
        self.y_col = t_col
        cols = self._resolve_cols(df, t_col)
        self.columns = cols
        self._woe_ = {}
        self.iv_ = {}
        reg = self.regularization

        for c in cols:
            sub = df.select([c, t_col])[df[t_col].notnull()]
            sorted_df = sub.sort_values([c], ascending=True)
            cat_pos_neg: dict[Any, tuple[float, float]] = {}
            cur_cat: Any = object()
            c_pos = 0.0
            c_neg = 0.0
            tot_pos = 0.0
            tot_neg = 0.0
            for b in sorted_df._iter_filtered_batches():
                if b.num_rows == 0:
                    continue
                mg.check_batch(b, name="woe_encoder.fit", extra_factor=1.5)
                cats = b.column(c).to_pylist()
                ys = b.column(t_col).to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
                for cat, yv in zip(cats, ys):
                    if np.isnan(yv):
                        continue
                    is_pos = 1.0 if yv > 0.5 else 0.0
                    is_neg = 1.0 - is_pos
                    tot_pos += is_pos
                    tot_neg += is_neg
                    if cat != cur_cat:
                        if cur_cat is not object() and (c_pos + c_neg) > 0:
                            cat_pos_neg[cur_cat] = (c_pos, c_neg)
                        cur_cat = cat
                        c_pos = is_pos
                        c_neg = is_neg
                    else:
                        c_pos += is_pos
                        c_neg += is_neg
            if (c_pos + c_neg) > 0:
                cat_pos_neg[cur_cat] = (c_pos, c_neg)

            wmap: dict[Any, float] = {}
            iv_sum = 0.0
            denom_pos = max(tot_pos + 2.0 * reg, 1e-12)
            denom_neg = max(tot_neg + 2.0 * reg, 1e-12)
            for cat, (p_c, n_c) in cat_pos_neg.items():
                dist_pos = (p_c + reg) / denom_pos
                dist_neg = (n_c + reg) / denom_neg
                woe_val = float(np.log(dist_pos / dist_neg))
                wmap[cat] = woe_val
                iv_sum += (dist_pos - dist_neg) * woe_val
            self._woe_[c] = wmap
            self.iv_[c] = float(iv_sum)

        mg.check_state(self.estimate_state_bytes(), name="woe_encoder.state")
        self._fitted_ = True
        return self

    def transform_batches(self, batches, schema: pa.Schema):
        if not getattr(self, "_fitted_", False):
            raise RuntimeError("WOEEncoder: call fit() before transform()")
        cols = self.columns or []
        col_set = set(cols)
        out_schema = pa.schema([
            pa.field(f.name, pa.float64(), nullable=True) if f.name in col_set else pa.field(f.name, f.type, nullable=True)
            for f in schema
        ])
        for b in batches:
            out_arrays = []
            for name in out_schema.names:
                if name in col_set:
                    wmap = self._woe_.get(name, {})
                    vals = [wmap.get(v, 0.0) for v in b.column(name).to_pylist()]
                    out_arrays.append(pa.array(vals, type=pa.float64()))
                else:
                    out_arrays.append(b.column(name))
            yield pa.RecordBatch.from_arrays(out_arrays, schema=out_schema)

    def transform(self, df):
        from cadw import CadwDataFrame
        mg = getattr(df, "_memory_guard", None) or MemoryGuard(max_memory_mb=64)
        self.columns = self._resolve_cols(df, self.y_col or "")
        col_set = set(self.columns)
        out_schema = pa.schema([
            pa.field(f.name, pa.float64(), nullable=True) if f.name in col_set else pa.field(f.name, f.type, nullable=True)
            for f in df._dataset.schema
        ])
        ds = Dataset.from_batches(out_schema, self.transform_batches(df._iter_filtered_batches(), df._dataset.schema), df._new_dataset_dir())
        return CadwDataFrame(ds, memory_guard=mg, spill_dir=getattr(df, "_spill_dir", None))

    def state_bytes(self) -> int:
        return _HEADER_BYTES + sum(len(m) for m in self._woe_.values()) * 64 if self._woe_ else 0

    def estimate_state_bytes(self, dc=None) -> int:
        k_est = int(getattr(dc, "k_est", 0) or 100)
        d = len(self.columns) if self.columns else 2
        return _HEADER_BYTES + d * k_est * 64

    def to_dict(self) -> dict[str, Any]:
        return {
            "columns": list(self.columns) if self.columns is not None else None,
            "y_col": self.y_col, "regularization": self.regularization,
            "woe": {c: [[k, v] for k, v in m.items()] for c, m in self._woe_.items()},
            "iv": dict(self.iv_), "fitted": bool(getattr(self, "_fitted_", False)),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "WOEEncoder":
        if "state" in d and isinstance(d["state"], dict):
            d = {**d, **d["state"]}
        obj = cls(columns=d.get("columns"), y_col=d.get("y_col"), regularization=float(d.get("regularization", 1.0)))
        obj._woe_ = {c: {k: float(v) for k, v in pairs} for c, pairs in d.get("woe", {}).items()}
        obj.iv_ = {k: float(v) for k, v in d.get("iv", {}).items()}
        obj._fitted_ = bool(d.get("fitted", False))
        return obj

class HashingEncoder(StatefulTransformer):
    """Stateless streaming Feature Hashing encoder (Weinberger et al. 2009) with O(1) state for K > RAM."""

    is_barrier = False
    _streamable = True
    cadw_function = "HashingEncoder"

    def __init__(self, columns: Optional[Sequence[str] | str] = None, *, n_components: int = 16) -> None:
        if int(n_components) < 2:
            raise ValueError(f"HashingEncoder: n_components must be >= 2; got {n_components}")
        if isinstance(columns, str):
            self.columns: Optional[list[str]] = [columns]
        elif columns is not None:
            self.columns = list(columns)
        else:
            self.columns = None
        self.n_components = int(n_components)

    def fit_iter(self, batches, schema: pa.Schema):
        if self.columns is None:
            self.columns = [
                f.name for f in schema
                if pa.types.is_string(f.type) or pa.types.is_large_string(f.type) or pa.types.is_dictionary(f.type)
            ]
        for b in batches:
            yield b
        self._fitted_ = True

    def fit(self, df, target=None, *, memory_guard: Optional[MemoryGuard] = None):
        schema = df._dataset.schema
        assert schema is not None
        if self.columns is None:
            self.columns = [
                c for c in df.columns
                if pa.types.is_string(schema.field(c).type) or pa.types.is_large_string(schema.field(c).type) or pa.types.is_dictionary(schema.field(c).type)
            ]
        self._fitted_ = True
        return self

    def _out_schema(self, schema: pa.Schema, col_set: set[str]) -> pa.Schema:
        fields = [pa.field(f.name, f.type, nullable=True) for f in schema if f.name not in col_set]
        for j in range(self.n_components):
            fields.append(pa.field(f"hash_{j}", pa.float64(), nullable=True))
        return pa.schema(fields)

    def transform_batches(self, batches, schema: pa.Schema):
        import hashlib

        cols = self.columns if self.columns is not None else [
            f.name for f in schema
            if pa.types.is_string(f.type) or pa.types.is_large_string(f.type) or pa.types.is_dictionary(f.type)
        ]
        col_set = set(cols)
        out_schema = self._out_schema(schema, col_set)
        m = self.n_components

        for b in batches:
            nb = b.num_rows
            mat = np.zeros((nb, m), dtype=np.float64)
            for c in cols:
                for row_i, val in enumerate(b.column(c).to_pylist()):
                    if val is None:
                        continue
                    token = f"{c}={val}".encode("utf-8")
                    digest = hashlib.blake2b(token, digest_size=8).digest()
                    h_int = int.from_bytes(digest, "little", signed=False)
                    bucket = h_int % m
                    sign = 1.0 if ((h_int >> 63) & 1) == 0 else -1.0
                    mat[row_i, bucket] += sign
            arrays = [b.column(f.name) for f in schema if f.name not in col_set]
            for j in range(m):
                arrays.append(pa.array(mat[:, j], type=pa.float64()))
            yield pa.RecordBatch.from_arrays(arrays, schema=out_schema)

    def transform(self, df):
        from cadw import CadwDataFrame
        mg = getattr(df, "_memory_guard", None) or MemoryGuard(max_memory_mb=64)
        self.fit(df, memory_guard=mg)
        cols = self.columns or []
        out_schema = self._out_schema(df._dataset.schema, set(cols))
        ds = Dataset.from_batches(out_schema, self.transform_batches(df._iter_filtered_batches(), df._dataset.schema), df._new_dataset_dir())
        return CadwDataFrame(ds, memory_guard=mg, spill_dir=getattr(df, "_spill_dir", None))

    def state_bytes(self) -> int:
        return 0

    def estimate_state_bytes(self, dc=None) -> int:
        return 128

    def to_dict(self) -> dict[str, Any]:
        return {"columns": list(self.columns) if self.columns is not None else None, "n_components": self.n_components, "fitted": bool(getattr(self, "_fitted_", False))}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "HashingEncoder":
        if "state" in d and isinstance(d["state"], dict):
            d = {**d, **d["state"]}
        obj = cls(columns=d.get("columns"), n_components=int(d.get("n_components", 16)))
        obj._fitted_ = bool(d.get("fitted", False))
        return obj

_register_step_type("OrdinalEncoder", OrdinalEncoder)
_register_step_type("WOEEncoder", WOEEncoder)
_register_step_type("HashingEncoder", HashingEncoder)

class CatBoostEncoder(StatefulTransformer):
    """Out-of-core ordered target encoder (Prokhorenkova et al., NeurIPS 2018) with online fit_transform."""

    is_barrier = True
    _streamable = False
    cadw_function = "CatBoostEncoder"

    def __init__(
        self,
        columns: Optional[Sequence[str] | str] = None,
        *,
        y_col: Optional[str] = None,
        a: float = 1.0,
        random_state: int = 42,
    ) -> None:
        if float(a) <= 0.0:
            raise ValueError(f"CatBoostEncoder: regularization 'a' must be > 0; got {a}")
        if isinstance(columns, str):
            self.columns: Optional[list[str]] = [columns]
        elif columns is not None:
            self.columns = list(columns)
        else:
            self.columns = None
        self.y_col = y_col
        self.a = float(a)
        self.random_state = int(random_state)
        self._prior_: float = 0.0
        self._encodings_: dict[str, dict[Any, float]] = {}

    def _resolve_cols(self, df, target_col: str) -> list[str]:
        if self.columns is not None:
            for c in self.columns:
                if c not in df.columns:
                    raise KeyError(f"CatBoostEncoder: unknown column {c!r}")
            return list(self.columns)
        schema = df._dataset.schema
        assert schema is not None
        return [
            c for c in df.columns
            if c != target_col and (pa.types.is_string(schema.field(c).type) or pa.types.is_large_string(schema.field(c).type) or pa.types.is_dictionary(schema.field(c).type))
        ]

    def fit(self, df, target=None, *, memory_guard: Optional[MemoryGuard] = None):
        mg = memory_guard if memory_guard is not None else getattr(df, "_memory_guard", None) or MemoryGuard(max_memory_mb=64)
        t_col = target if isinstance(target, str) else self.y_col
        if not t_col or t_col not in df.columns:
            raise ValueError(f"CatBoostEncoder.fit requires target column; got {t_col!r}")
        self.y_col = t_col
        cols = self._resolve_cols(df, t_col)
        self.columns = cols
        self._encodings_ = {}

        for c in cols:
            sub = df.select([c, t_col])[df[t_col].notnull()]
            sorted_df = sub.sort_values([c], ascending=True)
            stats: dict[Any, tuple[float, int]] = {}
            cur_cat: Any = object()
            cur_sum = 0.0
            cur_cnt = 0
            tot_sum = 0.0
            tot_cnt = 0
            for b in sorted_df._iter_filtered_batches():
                if b.num_rows == 0:
                    continue
                mg.check_batch(b, name="catboost_encoder.fit", extra_factor=1.5)
                cats = b.column(c).to_pylist()
                ys = b.column(t_col).to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
                for cat, yv in zip(cats, ys):
                    if np.isnan(yv):
                        continue
                    tot_sum += float(yv)
                    tot_cnt += 1
                    if cat != cur_cat:
                        if cur_cnt > 0:
                            stats[cur_cat] = (cur_sum, cur_cnt)
                        cur_cat = cat
                        cur_sum = float(yv)
                        cur_cnt = 1
                    else:
                        cur_sum += float(yv)
                        cur_cnt += 1
            if cur_cnt > 0:
                stats[cur_cat] = (cur_sum, cur_cnt)
            prior = (tot_sum / tot_cnt) if tot_cnt > 0 else 0.0
            self._prior_ = prior
            a_reg = self.a
            self._encodings_[c] = {k: float((s_y + a_reg * prior) / (cnt + a_reg)) for k, (s_y, cnt) in stats.items()}

        mg.check_state(self.estimate_state_bytes(), name="catboost_encoder.state")
        self._fitted_ = True
        return self

    def transform_batches(self, batches, schema: pa.Schema):
        if not getattr(self, "_fitted_", False):
            raise RuntimeError("CatBoostEncoder: call fit() before transform()")
        cols = self.columns or []
        col_set = set(cols)
        out_schema = pa.schema([
            pa.field(f.name, pa.float64(), nullable=True) if f.name in col_set else pa.field(f.name, f.type, nullable=True)
            for f in schema
        ])
        prior = self._prior_
        for b in batches:
            out_arrays = []
            for name in out_schema.names:
                if name in col_set:
                    emap = self._encodings_.get(name, {})
                    vals = [emap.get(v, prior) for v in b.column(name).to_pylist()]
                    out_arrays.append(pa.array(vals, type=pa.float64()))
                else:
                    out_arrays.append(b.column(name))
            yield pa.RecordBatch.from_arrays(out_arrays, schema=out_schema)

    def transform(self, df):
        from cadw import CadwDataFrame
        mg = getattr(df, "_memory_guard", None) or MemoryGuard(max_memory_mb=64)
        self.columns = self._resolve_cols(df, self.y_col or "")
        col_set = set(self.columns)
        out_schema = pa.schema([
            pa.field(f.name, pa.float64(), nullable=True) if f.name in col_set else pa.field(f.name, f.type, nullable=True)
            for f in df._dataset.schema
        ])
        ds = Dataset.from_batches(out_schema, self.transform_batches(df._iter_filtered_batches(), df._dataset.schema), df._new_dataset_dir())
        return CadwDataFrame(ds, memory_guard=mg, spill_dir=getattr(df, "_spill_dir", None))

    def fit_transform(self, df, target=None, *, memory_guard: Optional[MemoryGuard] = None):
        """Ordered online target encoding on train data (uses strictly preceding rows per category)."""
        from cadw import CadwDataFrame
        mg = memory_guard if memory_guard is not None else getattr(df, "_memory_guard", None) or MemoryGuard(max_memory_mb=64)
        t_col = target if isinstance(target, str) else self.y_col
        if not t_col or t_col not in df.columns:
            raise ValueError(f"CatBoostEncoder.fit_transform requires target column; got {t_col!r}")
        self.fit(df, target=t_col, memory_guard=mg)
        cols = self.columns or []
        col_set = set(cols)
        out_schema = pa.schema([
            pa.field(f.name, pa.float64(), nullable=True) if f.name in col_set else pa.field(f.name, f.type, nullable=True)
            for f in df._dataset.schema
        ])
        running: dict[str, dict[Any, list[float]]] = {c: {} for c in cols}
        prior = self._prior_
        a_reg = self.a

        def _iter_ordered():
            for b in df._iter_filtered_batches():
                if b.num_rows == 0:
                    continue
                mg.check_batch(b, name="catboost_encoder.online", extra_factor=1.5)
                ys = b.column(t_col).to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
                out_arrays = []
                for name in out_schema.names:
                    if name in col_set:
                        cats = b.column(name).to_pylist()
                        rmap = running[name]
                        vals = []
                        for cat, yv in zip(cats, ys):
                            st = rmap.get(cat)
                            if st is None:
                                vals.append(prior)
                                if not np.isnan(yv):
                                    rmap[cat] = [float(yv), 1.0]
                            else:
                                vals.append(float((st[0] + a_reg * prior) / (st[1] + a_reg)))
                                if not np.isnan(yv):
                                    st[0] += float(yv)
                                    st[1] += 1.0
                        out_arrays.append(pa.array(vals, type=pa.float64()))
                    else:
                        out_arrays.append(b.column(name))
                yield pa.RecordBatch.from_arrays(out_arrays, schema=out_schema)

        ds = Dataset.from_batches(out_schema, _iter_ordered(), df._new_dataset_dir())
        return CadwDataFrame(ds, memory_guard=mg, spill_dir=getattr(df, "_spill_dir", None))

    def state_bytes(self) -> int:
        return _HEADER_BYTES + sum(len(m) for m in self._encodings_.values()) * 64 if self._encodings_ else 0

    def estimate_state_bytes(self, dc=None) -> int:
        k_est = int(getattr(dc, "k_est", 0) or 100)
        d = len(self.columns) if self.columns else 2
        return _HEADER_BYTES + d * k_est * 64

    def to_dict(self) -> dict[str, Any]:
        return {
            "columns": list(self.columns) if self.columns is not None else None,
            "y_col": self.y_col, "a": self.a, "random_state": self.random_state,
            "prior": self._prior_,
            "encodings": {c: [[k, v] for k, v in m.items()] for c, m in self._encodings_.items()},
            "fitted": bool(getattr(self, "_fitted_", False)),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "CatBoostEncoder":
        if "state" in d and isinstance(d["state"], dict):
            d = {**d, **d["state"]}
        obj = cls(columns=d.get("columns"), y_col=d.get("y_col"), a=float(d.get("a", 1.0)), random_state=int(d.get("random_state", 42)))
        obj._prior_ = float(d.get("prior", 0.0))
        obj._encodings_ = {c: {k: float(v) for k, v in pairs} for c, pairs in d.get("encodings", {}).items()}
        obj._fitted_ = bool(d.get("fitted", False))
        return obj

class QuantileEncoder(StatefulTransformer):
    """Out-of-core conditional target quantile encoder (Mougan et al. 2021) via external_sort."""

    is_barrier = True
    _streamable = False
    cadw_function = "QuantileEncoder"

    def __init__(
        self,
        columns: Optional[Sequence[str] | str] = None,
        *,
        y_col: Optional[str] = None,
        quantile: float = 0.5,
        m: float = 1.0,
    ) -> None:
        if not (0.0 < float(quantile) < 1.0):
            raise ValueError(f"QuantileEncoder: quantile must be in (0, 1); got {quantile}")
        if float(m) < 0.0:
            raise ValueError(f"QuantileEncoder: m must be >= 0; got {m}")
        if isinstance(columns, str):
            self.columns: Optional[list[str]] = [columns]
        elif columns is not None:
            self.columns = list(columns)
        else:
            self.columns = None
        self.y_col = y_col
        self.quantile = float(quantile)
        self.m = float(m)
        self._prior_q_: float = 0.0
        self._encodings_: dict[str, dict[Any, float]] = {}

    def _resolve_cols(self, df, target_col: str) -> list[str]:
        if self.columns is not None:
            for c in self.columns:
                if c not in df.columns:
                    raise KeyError(f"QuantileEncoder: unknown column {c!r}")
            return list(self.columns)
        schema = df._dataset.schema
        assert schema is not None
        return [
            c for c in df.columns
            if c != target_col and (pa.types.is_string(schema.field(c).type) or pa.types.is_large_string(schema.field(c).type) or pa.types.is_dictionary(schema.field(c).type))
        ]

    def fit(self, df, target=None, *, memory_guard: Optional[MemoryGuard] = None):
        mg = memory_guard if memory_guard is not None else getattr(df, "_memory_guard", None) or MemoryGuard(max_memory_mb=64)
        t_col = target if isinstance(target, str) else self.y_col
        if not t_col or t_col not in df.columns:
            raise ValueError(f"QuantileEncoder.fit requires target column; got {t_col!r}")
        self.y_col = t_col
        cols = self._resolve_cols(df, t_col)
        self.columns = cols
        self._encodings_ = {}

        nn_y = df.select([t_col])[df[t_col].notnull()]
        if nn_y.count() > 0:
            qv = nn_y.quantile(t_col, self.quantile)
            self._prior_q_ = float(qv[0] if isinstance(qv, list) else qv)
        else:
            self._prior_q_ = 0.0

        prior = self._prior_q_
        tau = self.quantile
        m_reg = self.m

        for c in cols:
            sub = df.select([c, t_col])[df[t_col].notnull()]
            sorted_df = sub.sort_values([c, t_col], ascending=True)
            # Pass 1: streaming category counts (O(K) state)
            cat_counts: dict[Any, int] = {}
            cur_c: Any = object()
            cur_n = 0
            for b in sorted_df._iter_filtered_batches():
                if b.num_rows == 0:
                    continue
                mg.check_batch(b, name="quantile_encoder.cnt", extra_factor=1.5)
                for cat in b.column(c).to_pylist():
                    if cat != cur_c:
                        if cur_n > 0:
                            cat_counts[cur_c] = cur_n
                        cur_c = cat
                        cur_n = 1
                    else:
                        cur_n += 1
            if cur_n > 0:
                cat_counts[cur_c] = cur_n

            # Pass 2: O(1)-per-category streaming extraction of target quantile
            pos_map: dict[Any, int] = {}
            lo_map: dict[Any, float] = {}
            enc_map: dict[Any, float] = {}
            for b in sorted_df._iter_filtered_batches():
                if b.num_rows == 0:
                    continue
                mg.check_batch(b, name="quantile_encoder.fit", extra_factor=1.5)
                cats = b.column(c).to_pylist()
                ys = b.column(t_col).to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
                for cat, yv in zip(cats, ys):
                    if np.isnan(yv):
                        continue
                    sz = cat_counts.get(cat, 0)
                    if sz <= 0:
                        continue
                    idx = pos_map.get(cat, 0)
                    pos_map[cat] = idx + 1
                    rank_f = tau * (sz - 1)
                    i_lo = int(np.floor(rank_f))
                    i_hi = int(np.ceil(rank_f))
                    frac = rank_f - i_lo
                    if idx == i_lo:
                        lo_map[cat] = float(yv)
                    if idx == i_hi:
                        v_lo = lo_map.get(cat, float(yv))
                        q_cat = v_lo + frac * (float(yv) - v_lo)
                        enc_map[cat] = float((sz * q_cat + m_reg * prior) / (sz + m_reg))
            self._encodings_[c] = enc_map

        mg.check_state(self.estimate_state_bytes(), name="quantile_encoder.state")
        self._fitted_ = True
        return self

    def transform_batches(self, batches, schema: pa.Schema):
        if not getattr(self, "_fitted_", False):
            raise RuntimeError("QuantileEncoder: call fit() before transform()")
        cols = self.columns or []
        col_set = set(cols)
        out_schema = pa.schema([
            pa.field(f.name, pa.float64(), nullable=True) if f.name in col_set else pa.field(f.name, f.type, nullable=True)
            for f in schema
        ])
        prior = self._prior_q_
        for b in batches:
            out_arrays = []
            for name in out_schema.names:
                if name in col_set:
                    emap = self._encodings_.get(name, {})
                    vals = [emap.get(v, prior) for v in b.column(name).to_pylist()]
                    out_arrays.append(pa.array(vals, type=pa.float64()))
                else:
                    out_arrays.append(b.column(name))
            yield pa.RecordBatch.from_arrays(out_arrays, schema=out_schema)

    def transform(self, df):
        from cadw import CadwDataFrame
        mg = getattr(df, "_memory_guard", None) or MemoryGuard(max_memory_mb=64)
        self.columns = self._resolve_cols(df, self.y_col or "")
        col_set = set(self.columns)
        out_schema = pa.schema([
            pa.field(f.name, pa.float64(), nullable=True) if f.name in col_set else pa.field(f.name, f.type, nullable=True)
            for f in df._dataset.schema
        ])
        ds = Dataset.from_batches(out_schema, self.transform_batches(df._iter_filtered_batches(), df._dataset.schema), df._new_dataset_dir())
        return CadwDataFrame(ds, memory_guard=mg, spill_dir=getattr(df, "_spill_dir", None))

    def state_bytes(self) -> int:
        return _HEADER_BYTES + sum(len(m) for m in self._encodings_.values()) * 64 if self._encodings_ else 0

    def estimate_state_bytes(self, dc=None) -> int:
        k_est = int(getattr(dc, "k_est", 0) or 100)
        d = len(self.columns) if self.columns else 2
        return _HEADER_BYTES + d * k_est * 64

    def to_dict(self) -> dict[str, Any]:
        return {
            "columns": list(self.columns) if self.columns is not None else None,
            "y_col": self.y_col, "quantile": self.quantile, "m": self.m, "prior_q": self._prior_q_,
            "encodings": {c: [[k, v] for k, v in m.items()] for c, m in self._encodings_.items()},
            "fitted": bool(getattr(self, "_fitted_", False)),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "QuantileEncoder":
        if "state" in d and isinstance(d["state"], dict):
            d = {**d, **d["state"]}
        obj = cls(columns=d.get("columns"), y_col=d.get("y_col"), quantile=float(d.get("quantile", 0.5)), m=float(d.get("m", 1.0)))
        obj._prior_q_ = float(d.get("prior_q", 0.0))
        obj._encodings_ = {c: {k: float(v) for k, v in pairs} for c, pairs in d.get("encodings", {}).items()}
        obj._fitted_ = bool(d.get("fitted", False))
        return obj

class BinaryEncoder(StatefulTransformer):
    """Out-of-core base-2 binary categorical encoder (ceil(log2(K+1)) bits, collision-free)."""

    is_barrier = True
    _streamable = False
    cadw_function = "BinaryEncoder"

    def __init__(self, columns: Optional[Sequence[str] | str] = None) -> None:
        if isinstance(columns, str):
            self.columns: Optional[list[str]] = [columns]
        elif columns is not None:
            self.columns = list(columns)
        else:
            self.columns = None
        self._mapping_: dict[str, dict[Any, int]] = {}
        self._n_bits_: dict[str, int] = {}

    def _resolve_cols(self, df) -> list[str]:
        if self.columns is not None:
            for c in self.columns:
                if c not in df.columns:
                    raise KeyError(f"BinaryEncoder: unknown column {c!r}")
            return list(self.columns)
        schema = df._dataset.schema
        assert schema is not None
        return [
            c for c in df.columns
            if pa.types.is_string(schema.field(c).type) or pa.types.is_large_string(schema.field(c).type) or pa.types.is_dictionary(schema.field(c).type)
        ]

    def fit(self, df, target=None, *, memory_guard: Optional[MemoryGuard] = None):
        mg = memory_guard if memory_guard is not None else getattr(df, "_memory_guard", None) or MemoryGuard(max_memory_mb=64)
        cols = self._resolve_cols(df)
        self.columns = cols
        self._mapping_ = {}
        self._n_bits_ = {}
        for c in cols:
            sorted_df = df.select([c])[df[c].notnull()].sort_values([c], ascending=True)
            cmap: dict[Any, int] = {}
            cur_cat: Any = object()
            idx = 1  # reserve 0 for unseen / null categories
            for b in sorted_df._iter_filtered_batches():
                if b.num_rows == 0:
                    continue
                mg.check_batch(b, name="binary_encoder.fit", extra_factor=1.5)
                for cat in b.column(c).to_pylist():
                    if cat is not None and cat != cur_cat:
                        cur_cat = cat
                        cmap[cat] = idx
                        idx += 1
            self._mapping_[c] = cmap
            self._n_bits_[c] = max(1, int(np.ceil(np.log2(max(2, idx)))))
        mg.check_state(self.estimate_state_bytes(), name="binary_encoder.state")
        self._fitted_ = True
        return self

    def _out_schema(self, schema: pa.Schema, col_set: set[str]) -> pa.Schema:
        fields: list[pa.Field] = []
        for f in schema:
            if f.name in col_set:
                nbits = self._n_bits_.get(f.name, 1)
                for bit_i in range(nbits):
                    fields.append(pa.field(f"{f.name}_bit_{bit_i}", pa.float64(), nullable=True))
            else:
                fields.append(pa.field(f.name, f.type, nullable=True))
        return pa.schema(fields)

    def transform_batches(self, batches, schema: pa.Schema):
        if not getattr(self, "_fitted_", False):
            raise RuntimeError("BinaryEncoder: call fit() before transform()")
        cols = self.columns or []
        col_set = set(cols)
        out_schema = self._out_schema(schema, col_set)
        for b in batches:
            out_arrays: list[pa.Array] = []
            for f in schema:
                if f.name in col_set:
                    cmap = self._mapping_.get(f.name, {})
                    nbits = self._n_bits_.get(f.name, 1)
                    codes = np.array([cmap.get(v, 0) for v in b.column(f.name).to_pylist()], dtype=np.int64)
                    for bit_i in range(nbits):
                        out_arrays.append(pa.array(((codes >> bit_i) & 1).astype(np.float64), type=pa.float64()))
                else:
                    out_arrays.append(b.column(f.name))
            yield pa.RecordBatch.from_arrays(out_arrays, schema=out_schema)

    def transform(self, df):
        from cadw import CadwDataFrame
        mg = getattr(df, "_memory_guard", None) or MemoryGuard(max_memory_mb=64)
        self.columns = self._resolve_cols(df)
        out_schema = self._out_schema(df._dataset.schema, set(self.columns))
        ds = Dataset.from_batches(out_schema, self.transform_batches(df._iter_filtered_batches(), df._dataset.schema), df._new_dataset_dir())
        return CadwDataFrame(ds, memory_guard=mg, spill_dir=getattr(df, "_spill_dir", None))

    def state_bytes(self) -> int:
        return _HEADER_BYTES + sum(len(m) for m in self._mapping_.values()) * 64 if self._mapping_ else 0

    def estimate_state_bytes(self, dc=None) -> int:
        k_est = int(getattr(dc, "k_est", 0) or 100)
        d = len(self.columns) if self.columns else 2
        return _HEADER_BYTES + d * k_est * 64

    def to_dict(self) -> dict[str, Any]:
        return {
            "columns": list(self.columns) if self.columns is not None else None,
            "mapping": {c: [[k, v] for k, v in m.items()] for c, m in self._mapping_.items()},
            "n_bits": dict(self._n_bits_), "fitted": bool(getattr(self, "_fitted_", False)),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "BinaryEncoder":
        if "state" in d and isinstance(d["state"], dict):
            d = {**d, **d["state"]}
        obj = cls(columns=d.get("columns"))
        obj._mapping_ = {c: {k: int(v) for k, v in pairs} for c, pairs in d.get("mapping", {}).items()}
        obj._n_bits_ = {k: int(v) for k, v in d.get("n_bits", {}).items()}
        obj._fitted_ = bool(d.get("fitted", False))
        return obj

_register_step_type("CatBoostEncoder", CatBoostEncoder)
_register_step_type("QuantileEncoder", QuantileEncoder)
_register_step_type("BinaryEncoder", BinaryEncoder)
