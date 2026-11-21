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


def _estimate_category_bytes(v) -> int:
    """Conservative per-category bytes (numpy pointer + Python object)."""
    return 8 + _sys.getsizeof(v)


def _collect_unique_column(
    df,
    col: str,
    mg: MemoryGuard,
    spill_dir: Path,
    *,
    batch_size: Optional[int] = None,
) -> np.ndarray:
    """External sort by col, stream unique categories (O(1) RAM to spill)."""
    sorted_path = external_sort(
        df._iter_filtered_batches(batch_size=batch_size),
        key_columns=[col], value_columns=[col],
        memory_guard=mg, spill_dir=spill_dir, log=False,
    )
    uniques = []
    last = object()
    cumulative_bytes = 0
    for rb in read_sorted(sorted_path, columns=[col]):
        arr = rb.column(col).to_pylist()
        for v in arr:
            if v != last:
                # G2/G5: guard before list append (unbounded vocab)
                cumulative_bytes += _estimate_category_bytes(v)
                mg.check_state(cumulative_bytes + 8 * len(uniques),
                               name="one_hot_encoder.vocab")
                uniques.append(v)
                last = v
    if not uniques:
        return np.empty(0, dtype=object)
    return np.asarray(uniques, dtype=object)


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
            d = len(self._cols) if self._cols is not None else len(dc.schema)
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
