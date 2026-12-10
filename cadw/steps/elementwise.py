"""ElementwiseOp — wrap a pa.Array -> pa.Array function as a Step.

v0.9.255 (ARCH-03 style B-stateless): elementwise builtins in pipeline.

Public registry of available functions in cadw.ops.numeric. Add new
functions by registering via register_elementwise(name, fn).
"""
from __future__ import annotations

from typing import Any, cast, Callable, Optional, Sequence

import pyarrow as pa
import pyarrow.compute as pc

from cadw.dataset import Dataset
from cadw.steps.base import StatelessTransformer


# name -> fn(x: pa.Array) -> pa.Array
_ELEMENTWISE_REGISTRY: dict[str, Callable[[pa.Array], pa.Array]] = {}


def register_elementwise(name: str, fn: Callable[[pa.Array], pa.Array]) -> None:
    """Register arrow-native elementwise function (pa.Array -> pa.Array)."""
    if not callable(fn):
        raise TypeError(f"register_elementwise: {name!r} not callable")
    _ELEMENTWISE_REGISTRY[name] = fn


def register_elementwise_numpy(name: str, fn) -> None:
    """Register numpy elementwise function (np.ndarray -> np.ndarray).

    Wrapped as arrow-native: arr -> np -> fn -> pa.Array.
    """
    if not callable(fn):
        raise TypeError(f"register_elementwise_numpy: {name!r} not callable")
    import numpy as _np

    def _arrow_wrap(arr: pa.Array) -> pa.Array:
        np_arr = arr.to_numpy(zero_copy_only=False).astype(_np.float64)
        out: Any = fn(np_arr)
        return pa.array(out, type=pa.float64())

    _ELEMENTWISE_REGISTRY[name] = _arrow_wrap


def list_elementwise() -> list[str]:
    return sorted(_ELEMENTWISE_REGISTRY.keys())


def _bootstrap_builtins() -> None:
    """Register builtins: arrow-native from pyarrow.compute, sigmoid from numpy."""
    # arrow-native via pc.*
    for nm, pc_name in (
        ("log", "ln"), ("log1p", "log1p"), ("exp", "exp"),
        ("abs", "abs"), ("sqrt", "sqrt"), ("sign", "sign"),
        ("negate", "negate"),
    ):
        if nm in _ELEMENTWISE_REGISTRY:
            continue
        pc_fn = getattr(pc, pc_name, None)
        if pc_fn is None:
            continue
        _ELEMENTWISE_REGISTRY[nm] = pc_fn
    # square via multiply(x, x)
    if "square" not in _ELEMENTWISE_REGISTRY:
        _ELEMENTWISE_REGISTRY["square"] = lambda x: pc.multiply(x, x)
    # relu = max(x, 0)
    if "relu" not in _ELEMENTWISE_REGISTRY:
        _ELEMENTWISE_REGISTRY["relu"] = cast(Any, (
            lambda x: pc.max_element_wise(
                x, pa.scalar(0.0, type=pa.float64()))))
    # tanh via math — no native pc; use numpy wrapper
    try:
        import numpy as _np
        register_elementwise_numpy("tanh", _np.tanh)
    except Exception:
        pass
    # sigmoid from numeric (numpy)
    try:
        from cadw.ops.numeric import sigmoid as _sigmoid
        register_elementwise_numpy("sigmoid", _sigmoid)
    except Exception:
        pass


_bootstrap_builtins()


class ElementwiseOp(StatelessTransformer):
    """Apply fn elementwise to specified columns; pass-through others.

    Standalone:
        op = ElementwiseOp("sigmoid", cols=["score"])
        op.fit(df); out = op.transform(df)

    Pipeline:
        p.add_step("sig", ElementwiseOp("sigmoid", cols=["score"]))

    is_barrier=False: per-batch transform, streamable.
    """
    is_barrier = False

    def __init__(self, fn_name: str, cols: "str | Sequence[str] | None" = None,
                 *, out_col: "str | None" = None):
        if fn_name not in _ELEMENTWISE_REGISTRY:
            raise KeyError(
                f"ElementwiseOp: {fn_name!r} not registered. "
                f"Available: {list_elementwise()}"
            )
        if isinstance(cols, str):
            cols = [cols]
        self._fn_name = fn_name
        self._cols = list(cols) if cols is not None else None
        self._out_col = out_col
        self._fn = _ELEMENTWISE_REGISTRY[fn_name]
        self._streamable = True  # B6 fix: streaming API is implemented

    def _resolve(self, df) -> list[str]:
        if self._cols is not None:
            return self._cols
        # auto: numeric columns (use public .columns — works on _LazyView too)
        cols = []
        for c in df.columns:
            t = df._dataset.schema.field(c).type
            if pa.types.is_integer(t) or pa.types.is_floating(t):
                cols.append(c)
        return cols

    def transform(self, df):
        if self._out_col is not None and len(self._resolve(df)) != 1:
            raise ValueError(
                "ElementwiseOp: out_col only valid with a single column")
        cols = self._resolve(df)
        if not cols:
            return df
        cols_set = set(cols)

        # Use public .columns (works for _LazyView and CadwDataFrame).
        col_names = list(df.columns)
        out_schema = self._output_schema_for(col_names, df._dataset.schema)

        fn = self._fn
        out_col = self._out_col

        def _iter():
            for b in df._iter_filtered_batches():
                arrays = []
                for c in col_names:
                    if c in cols_set:
                        arr = pc.cast(b.column(c), pa.float64())
                        arr = fn(arr)
                    else:
                        arr = b.column(c)
                    arrays.append(arr)
                if out_col is not None:
                    src = pc.cast(b.column(cols[0]), pa.float64())
                    arrays.append(fn(src))
                yield pa.RecordBatch.from_arrays(arrays, schema=out_schema)

        from cadw.dataframe import CadwDataFrame
        from cadw.dataframe_helpers import (
            _can_add_column, _append_columns_via_add_column,
        )

        # Fast path: out_col mode appends one new column; originals
        # untouched. Use Dataset.add_column (no full rewrite).
        if (out_col is not None
                and _can_add_column(df._dataset)
                and len(cols) == 1):
            src_col = cols[0]

            def _factory():
                for b in df._iter_filtered_batches():
                    src = pc.cast(b.column(src_col), pa.float64())
                    out = fn(src)
                    yield pa.RecordBatch.from_arrays(
                        [out], names=[out_col])

            result = _append_columns_via_add_column(
                df, out_schema, _factory)
            if result is not None:
                return result

        new_ds = Dataset.from_batches(
            out_schema, _iter(), df._new_dataset_dir())
        return CadwDataFrame(
            new_ds, memory_guard=df._memory_guard, spill_dir=df._spill_dir)

    # ---- streaming API (B6 fix) ----

    def _output_schema_for(self, col_names, input_schema):
        if self._cols is not None:
            cols_set = set(self._cols)
        else:
            cols_set = {
                c for c in col_names
                if pa.types.is_integer(input_schema.field(c).type)
                or pa.types.is_floating(input_schema.field(c).type)
            }
        fields = []
        for c in col_names:
            if c in cols_set:
                fields.append(pa.field(c, pa.float64(), nullable=True))
            else:
                fields.append(pa.field(c, input_schema.field(c).type,
                                       nullable=True))
        if self._out_col is not None:
            fields.append(pa.field(self._out_col, pa.float64(),
                                   nullable=True))
        return pa.schema(fields)

    def output_schema(self, input_schema):
        col_names = list(input_schema.names)
        return self._output_schema_for(col_names, input_schema)

    def fit_iter(self, batch_factory, template_df):
        # No-op: stateless per-batch transform.
        return self

    def transform_batch(self, batch):
        if self._cols is not None:
            cols = list(self._cols)
        else:
            cols = [
                f.name for f in batch.schema
                if pa.types.is_integer(f.type) or pa.types.is_floating(f.type)
            ]
        cols_set = set(cols)
        fn = self._fn
        out_col = self._out_col
        out_schema = self.output_schema(batch.schema)
        arrays = []
        for f in batch.schema:
            arr = batch.column(f.name)
            if f.name in cols_set:
                arr = fn(pc.cast(arr, pa.float64()))
            arrays.append(arr)
        if out_col is not None:
            src = pc.cast(batch.column(cols[0]), pa.float64())
            arrays.append(fn(src))
        return pa.RecordBatch.from_arrays(arrays, schema=out_schema)

    def to_dict(self):
        return {"fn_name": self._fn_name,
                "cols": self._cols,
                "out_col": self._out_col}

    @classmethod
    def from_dict(cls, d):
        return cls(d["fn_name"], cols=d.get("cols"), out_col=d.get("out_col"))


def _register():
    try:
        from cadw.pipeline import register_step_type
        register_step_type("ElementwiseOp", ElementwiseOp)
    except Exception:
        pass


_register()


__all__ = [
    "ElementwiseOp", "register_elementwise", "list_elementwise",
    "_ELEMENTWISE_REGISTRY",
]
