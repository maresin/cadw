"""FrameMethod — wrap CadwDataFrame.<method>(**kwargs) as Transformer.

Single class, four internal modes:

1. Streamable narrow stateless (astype/fillna-scalar/drop/rename/select/dropna):
   is_barrier=False, per-batch transform_batch.

2. Streamable narrow stateful (shift/diff/cumsum/cumprod/cummax/cummin/
   ffill/ewm/expanding/rolling-on=None):
   is_barrier=False, per-batch transform_batch + _exec_state
   (reset per transform/fit_iter).

3. Barrier direct (any other existing df method: drop_duplicates,
   sort_values, rolling-with-on, bfill, pct_change, ...):
   is_barrier=True, eager transform via getattr(df, method).

4. apply (composition of df methods):
   FrameMethod("apply", fn=lambda df: df.dropna().assign(...))
   is_barrier=True; estimate_state_bytes via AST parser (apply_parser).

Stateful df-methods share one FrameMethod — no separate RollingStep etc.
"""
from __future__ import annotations

import logging
import math
from typing import Optional, Sequence

import pyarrow as pa
import pyarrow.compute as pc

from cadw.steps.base import Transformer
from cadw.dataframe_helpers import (
    _ArrowTail, _ExpandingState, _EwmState, _RollState,
)

_log = logging.getLogger("cadw.steps.frame_method")


_STREAMABLE_STATELESS = frozenset({
    "astype", "fillna", "drop", "rename", "select", "dropna",
})

_STREAMABLE_STATEFUL = frozenset({
    "shift", "diff",
    "cumsum", "cumprod", "cummax", "cummin",
    "ffill", "ewm", "expanding", "rolling",
})


class FrameMethod(Transformer):
    def __init__(self, method_name: str, *, fn=None, **kwargs) -> None:
        if not isinstance(method_name, str) or not method_name:
            raise ValueError(
                f"FrameMethod: method_name must be non-empty str; "
                f"got {method_name!r}")

        self._exec_state = {}

        if method_name == "apply":
            if fn is None or not callable(fn):
                raise TypeError("FrameMethod('apply'): fn must be callable")
            if kwargs:
                raise ValueError(
                    f"FrameMethod('apply'): no extra kwargs; "
                    f"got {sorted(kwargs)}")
            self.method_name = "apply"
            self.fn = fn
            self.kwargs = {}
            self._mode = "apply"
            self.is_barrier = True
            self._streamable = False
            from cadw.steps.apply_parser import analyze_apply
            self._plan_ops, self._plan_warnings = analyze_apply(fn)
            for w in self._plan_warnings:
                _log.warning("FrameMethod('apply'): %s", w)
            return

        if fn is not None:
            raise ValueError(
                f"FrameMethod: fn only valid with method_name='apply'; "
                f"got method_name={method_name!r}")

        self.method_name = method_name
        self.fn = None
        self.kwargs = dict(kwargs)

        if method_name in _STREAMABLE_STATELESS:
            if method_name == "fillna":
                v = self.kwargs.get("value")
                if not isinstance(v, (int, float, bool, str, type(None))):
                    self._mode = "barrier"
                    self.is_barrier = True
                    self._streamable = False
                    return
            self._mode = "narrow_stateless"
            self.is_barrier = False
            self._streamable = True
            return

        if method_name in _STREAMABLE_STATEFUL:
            if method_name == "rolling" and self.kwargs.get("on") is not None:
                self._mode = "barrier"
                self.is_barrier = True
                self._streamable = False
                return
            self._mode = "narrow_stateful"
            self.is_barrier = False
            self._streamable = True
            return

        self._mode = "barrier"
        self.is_barrier = True
        self._streamable = False

    # ---- fit / transform ----

    def fit(self, df, target=None):
        if self._mode == "apply":
            return self
        meth = getattr(type(df), self.method_name, None)
        if meth is None or not callable(meth):
            raise AttributeError(
                f"FrameMethod: CadwDataFrame has no method "
                f"{self.method_name!r}")
        return self

    def transform(self, df):
        if self._mode == "apply":
            assert self.fn is not None
            return self.fn(df)
        if self._mode == "barrier":
            return getattr(df, self.method_name)(**self.kwargs)
        # narrow_stateless / narrow_stateful: single batch loop; stateful
        # resets its exec state so eager path matches a fresh stream.
        from cadw.dataset import Dataset
        from cadw.dataframe import CadwDataFrame
        from cadw.dataframe_helpers import (
            _can_add_column, _append_columns_via_add_column,
            _drop_columns_via_hardlink,
            _modify_columns_via_partial_rewrite,
        )
        self._reset_exec_state()
        schema = self.output_schema(df._dataset.schema)

        # Fast path: drop() — hardlink kept columns, no read/write of data.
        if self.method_name == "drop":
            cols = self.kwargs.get("cols")
            if cols is None:
                cols = self.kwargs.get("columns") or []
            if isinstance(cols, str):
                cols = [cols]
            drop_set = set(cols)
            kept = [c for c in df._columns if c not in drop_set]
            if kept:  # not dropping all columns
                result = _drop_columns_via_hardlink(df, drop_set)
                if result is not None:
                    return result

        # Fast path: modify columns in-place (astype, fillna scalar) —
        # hardlink unchanged columns, rewrite only modified ones.
        _MODIFY_COLS = {"astype", "fillna"}
        if (self.method_name in _MODIFY_COLS
                and _can_add_column(df._dataset)):
            # Determine which columns are modified.
            if self.method_name == "astype":
                dtype_map = self.kwargs.get("dtype_map") or {}
                modify_cols = {c for c in dtype_map}
            else:  # fillna
                cols = self.kwargs.get("columns")
                if cols is None:
                    modify_cols = set(df._columns)
                elif isinstance(cols, str):
                    modify_cols = {cols}
                else:
                    modify_cols = set(cols)

            if modify_cols:  # at least one column to modify
                def _modify_fn(batch):
                    if self.method_name == "astype":
                        return self._apply_astype(batch)
                    else:
                        return self._apply_fillna(batch)

                result = _modify_columns_via_partial_rewrite(
                    df, schema, _modify_fn, modify_cols)
                if result is not None:
                    return result

        # Fast path: append-only stateful methods -> add_column.
        _APPEND_ONLY = {
            "cumsum", "cumprod", "cummax", "cummin",
            "ewm", "expanding", "rolling",
        }
        if (self.method_name in _APPEND_ONLY
                and _can_add_column(df._dataset)):
            orig = set(df._columns)

            def _factory():
                self._reset_exec_state()
                for b in df._iter_filtered_batches():
                    full = self.transform_batch(b)
                    keep = [n for n in full.schema.names
                            if n not in orig]
                    arrays = [full.column(n) for n in keep]
                    yield pa.RecordBatch.from_arrays(
                        arrays, names=keep)

            result = _append_columns_via_add_column(
                df, schema, _factory)
            if result is not None:
                return result

        def _iter():
            self._reset_exec_state()
            for b in df._iter_filtered_batches():
                yield self.transform_batch(b)

        new_ds = Dataset.from_batches(schema, _iter(), df._new_dataset_dir())
        return CadwDataFrame(
            new_ds, memory_guard=df._memory_guard, spill_dir=df._spill_dir)

    # ---- streaming API ----

    def _reset_exec_state(self):
        self._exec_state = {}

    def fit_iter(self, batch_factory, template_df):
        if not self._streamable:
            raise NotImplementedError(
                f"FrameMethod({self.method_name!r}): not streamable")
        self._reset_exec_state()
        return self

    def transform_batch(self, batch):
        if not self._streamable:
            raise NotImplementedError(
                f"FrameMethod({self.method_name!r}): not streamable")
        n = self.method_name
        if n == "astype":
            return self._apply_astype(batch)
        if n == "fillna":
            return self._apply_fillna(batch)
        if n == "drop":
            return self._apply_drop(batch)
        if n == "rename":
            return self._apply_rename(batch)
        if n == "select":
            return self._apply_select(batch)
        if n == "dropna":
            return self._apply_dropna(batch)
        if n == "shift":
            return self._apply_shift(batch)
        if n == "diff":
            return self._apply_diff(batch)
        if n in ("cumsum", "cumprod", "cummax", "cummin"):
            return self._apply_cumulative(batch)
        if n == "ffill":
            return self._apply_ffill(batch)
        if n == "ewm":
            return self._apply_ewm(batch)
        if n == "expanding":
            return self._apply_expanding(batch)
        if n == "rolling":
            return self._apply_rolling(batch)
        raise NotImplementedError(f"FrameMethod: {n!r}")

    # ---- output_schema ----

    def output_schema(self, input_schema):
        if not self._streamable:
            return input_schema
        n = self.method_name
        if n == "astype":
            dtype_map = self.kwargs.get("dtype_map") or {}
            fields = []
            for f in input_schema:
                nn = dtype_map.get(f.name)
                if nn is not None:
                    fields.append(pa.field(
                        f.name, pa.type_for_alias(nn), nullable=True))
                else:
                    fields.append(f)
            return pa.schema(fields)
        if n == "fillna":
            cols = self.kwargs.get("columns")
            if cols is None:
                cols_set = {f.name for f in input_schema}
            elif isinstance(cols, str):
                cols_set = {cols}
            else:
                cols_set = set(cols)
            return pa.schema([
                pa.field(f.name, f.type, nullable=True)
                if f.name in cols_set else f
                for f in input_schema
            ])
        if n == "drop":
            cols = self.kwargs.get("cols")
            if cols is None:
                cols = self.kwargs.get("columns") or []
            if isinstance(cols, str):
                cols = [cols]
            drop_set = set(cols)
            return pa.schema([f for f in input_schema
                              if f.name not in drop_set])
        if n == "rename":
            mapping = self.kwargs.get("mapping") or {}
            return pa.schema([
                pa.field(mapping.get(f.name, f.name), f.type,
                         nullable=f.nullable)
                for f in input_schema
            ])
        if n == "select":
            cols = self.kwargs.get("columns")
            if cols is None:
                cols = self.kwargs.get("cols") or []
            if isinstance(cols, str):
                cols = [cols]
            return pa.schema([input_schema.field(c) for c in cols])
        if n == "dropna":
            return input_schema
        if n in ("shift", "diff"):
            cols = self._resolve_cols(input_schema, numeric_only=False)
            col_set = set(cols)
            return pa.schema([
                pa.field(f.name, f.type, nullable=True)
                if f.name in col_set else f
                for f in input_schema
            ])
        if n in ("cumsum", "cumprod", "cummax", "cummin"):
            cols = self._resolve_cols(input_schema, numeric_only=True)
            suffix = {"cumsum": "cumsum", "cumprod": "cumprod",
                      "cummax": "cummax", "cummin": "cummin"}[n]
            fields = list(input_schema)
            for c in cols:
                in_t = input_schema.field(c).type
                fields.append(pa.field(f"{c}_{suffix}", in_t,
                                       nullable=True))
            return pa.schema(fields)
        if n == "ffill":
            cols = self.kwargs.get("columns")
            if cols is None:
                cols_set = {f.name for f in input_schema}
            elif isinstance(cols, str):
                cols_set = {cols}
            else:
                cols_set = set(cols)
            return pa.schema([
                pa.field(f.name, f.type, nullable=True)
                if f.name in cols_set else f
                for f in input_schema
            ])
        if n == "ewm":
            cols = self._resolve_cols(input_schema, numeric_only=True)
            fields = list(input_schema)
            for c in cols:
                fields.append(pa.field(f"{c}_ewm", pa.float64(),
                                       nullable=True))
            return pa.schema(fields)
        if n == "expanding":
            agg = str(self.kwargs.get("agg") or "")
            cols = self._resolve_cols(input_schema, numeric_only=True)
            fields = list(input_schema)
            for c in cols:
                in_t = input_schema.field(c).type
                ot = (pa.float64() if agg in ("sum", "mean")
                      else pa.int64() if agg == "count" else in_t)
                fields.append(pa.field(f"{c}_expanding_{agg}", ot,
                                       nullable=True))
            return pa.schema(fields)
        if n == "rolling":
            agg = str(self.kwargs.get("agg") or "")
            cols = self._resolve_cols(input_schema, numeric_only=True)
            fields = list(input_schema)
            for c in cols:
                in_t = input_schema.field(c).type
                ot = (pa.float64() if agg in ("sum", "mean")
                      else pa.int64() if agg == "count" else in_t)
                fields.append(pa.field(f"{c}_rolling_{agg}", ot,
                                       nullable=True))
            return pa.schema(fields)
        return input_schema

    # ---- helpers ----

    def _resolve_cols(self, schema, *, numeric_only: bool):
        cols = self.kwargs.get("columns")
        if cols is None:
            names = list(schema.names)
        elif isinstance(cols, str):
            names = [cols]
        else:
            names = list(cols)
        if not numeric_only:
            return names
        out = []
        for c in names:
            t = schema.field(c).type
            if pa.types.is_integer(t) or pa.types.is_floating(t):
                out.append(c)
        return out

    # ---- narrow stateless batch helpers ----

    def _apply_astype(self, batch):
        dtype_map = self.kwargs.get("dtype_map") or {}
        arrays = []
        for f in batch.schema:
            arr = batch.column(f.name)
            nn = dtype_map.get(f.name)
            if nn is not None:
                arr = pc.cast(arr, pa.type_for_alias(nn), safe=False)
            arrays.append(arr)
        return pa.RecordBatch.from_arrays(
            arrays, schema=self.output_schema(batch.schema))

    def _apply_fillna(self, batch):
        value = self.kwargs.get("value")
        cols = self.kwargs.get("columns")
        if cols is None:
            cols_set = {f.name for f in batch.schema}
        elif isinstance(cols, str):
            cols_set = {cols}
        else:
            cols_set = set(cols)
        arrays = []
        for f in batch.schema:
            arr = batch.column(f.name)
            if f.name in cols_set:
                scalar = pa.scalar(value, type=f.type)
                arr = pc.fill_null(arr, scalar)
            arrays.append(arr)
        return pa.RecordBatch.from_arrays(
            arrays, schema=self.output_schema(batch.schema))

    def _apply_drop(self, batch):
        cols = self.kwargs.get("cols")
        if cols is None:
            cols = self.kwargs.get("columns") or []
        if isinstance(cols, str):
            cols = [cols]
        drop_set = set(cols)
        keep = [f.name for f in batch.schema if f.name not in drop_set]
        return batch.select(keep)

    def _apply_rename(self, batch):
        mapping = self.kwargs.get("mapping") or {}
        arrays = list(batch.columns)
        names = [mapping.get(n, n) for n in batch.schema.names]
        return pa.RecordBatch.from_arrays(arrays, names=names)

    def _apply_select(self, batch):
        cols = self.kwargs.get("columns")
        if cols is None:
            cols = self.kwargs.get("cols") or []
        if isinstance(cols, str):
            cols = [cols]
        return batch.select(list(cols))

    def _apply_dropna(self, batch):
        how = self.kwargs.get("how", "any")
        subset = self.kwargs.get("subset")
        if subset is None:
            cols = list(batch.schema.names)
        elif isinstance(subset, str):
            cols = [subset]
        else:
            cols = list(subset)
        if how not in ("any", "all"):
            raise ValueError(
                f"FrameMethod('dropna'): how must be 'any' or 'all'; "
                f"got {how!r}")
        mask = None
        for c in cols:
            m = pc.is_valid(batch.column(c))
            if mask is None:
                mask = m
            elif how == "any":
                mask = pc.and_(mask, m)
            else:
                mask = pc.or_(mask, m)
        if mask is None:
            return batch
        return batch.filter(mask)

    # ---- narrow stateful batch helpers ----

    def _apply_shift(self, batch):
        k = int(self.kwargs.get("k", 1))
        fill_value = self.kwargs.get("fill_value")
        cols = self._resolve_cols(batch.schema, numeric_only=False)
        col_set = set(cols)
        tails = self._exec_state.setdefault("shift_tail", {})
        n = batch.num_rows
        out_schema = self.output_schema(batch.schema)
        arrays = []
        for f in batch.schema:
            arr = batch.column(f.name)
            if f.name not in col_set:
                arrays.append(arr)
                continue
            tail = tails.get(f.name)
            if tail is None:
                tail = _ArrowTail(k)
                tails[f.name] = tail
            prev_arr = tail.get()
            prev_len = len(prev_arr) if prev_arr is not None else 0
            fill_n = max(0, k - prev_len)
            parts = []
            if fill_n > 0:
                if fill_value is None:
                    parts.append(pa.nulls(fill_n, type=arr.type))
                else:
                    parts.append(pa.array([fill_value] * fill_n,
                                          type=arr.type))
            if prev_arr is not None:
                parts.append(prev_arr)
            if n > k:
                parts.append(arr.slice(0, n - k))
            out = (pa.concat_arrays(parts) if parts
                   else pa.array([], type=arr.type))
            if len(out) > n:
                out = out.slice(0, n)
            elif len(out) < n:
                out = pa.concat_arrays([
                    out, pa.nulls(n - len(out), type=arr.type)])
            arrays.append(out)
            tail.push(arr)
        return pa.RecordBatch.from_arrays(arrays, schema=out_schema)

    def _apply_diff(self, batch):
        k = int(self.kwargs.get("k", 1))
        cols = self._resolve_cols(batch.schema, numeric_only=True)
        col_set = set(cols)
        tails = self._exec_state.setdefault("diff_tail", {})
        n = batch.num_rows
        out_schema = self.output_schema(batch.schema)
        arrays = []
        for f in batch.schema:
            arr = batch.column(f.name)
            if f.name not in col_set:
                arrays.append(arr)
                continue
            tail = tails.get(f.name)
            if tail is None:
                tail = _ArrowTail(k)
                tails[f.name] = tail
            prev_arr = tail.get()
            prev_len = len(prev_arr) if prev_arr is not None else 0
            fill_n = max(0, k - prev_len)
            parts = []
            if fill_n > 0:
                parts.append(pa.nulls(fill_n, type=arr.type))
            if prev_arr is not None:
                parts.append(prev_arr)
            if n > k:
                parts.append(arr.slice(0, n - k))
            shifted = (pa.concat_arrays(parts) if parts
                       else pa.array([], type=arr.type))
            if len(shifted) > n:
                shifted = shifted.slice(0, n)
            elif len(shifted) < n:
                shifted = pa.concat_arrays([
                    shifted, pa.nulls(n - len(shifted), type=arr.type)])
            out = pc.subtract(arr, shifted)
            arrays.append(out)
            tail.push(arr)
        return pa.RecordBatch.from_arrays(arrays, schema=out_schema)

    def _apply_cumulative(self, batch):
        op = {"cumsum": "sum", "cumprod": "prod",
              "cummax": "max", "cummin": "min"}[self.method_name]
        suffix = self.method_name
        cols = self._resolve_cols(batch.schema, numeric_only=True)
        col_set = set(cols)
        states = self._exec_state.setdefault("cumulative", {})
        out_schema = self.output_schema(batch.schema)
        arrays = []
        for f in batch.schema:
            arrays.append(batch.column(f.name))
        for c in cols:
            st = states.get(c)
            if st is None:
                st = _ExpandingState(op, 1)
                states[c] = st
            vals = batch.column(c).to_pylist()
            out_vals = [st.push(v) for v in vals]
            arrays.append(pa.array(
                out_vals, type=out_schema.field(f"{c}_{suffix}").type))
        return pa.RecordBatch.from_arrays(arrays, schema=out_schema)

    def _apply_ffill(self, batch):
        cols = self.kwargs.get("columns")
        if cols is None:
            cols_set = {f.name for f in batch.schema}
        elif isinstance(cols, str):
            cols_set = {cols}
        else:
            cols_set = set(cols)
        out_schema = self.output_schema(batch.schema)
        carry = self._exec_state.setdefault("ffill_carry", {})
        n = batch.num_rows
        if n == 0:
            return batch.select(list(batch.schema.names))
        arrays = []
        for f in batch.schema:
            arr = batch.column(f.name)
            if f.name not in cols_set:
                arrays.append(arr)
                continue
            car = carry.get(f.name)
            if car is not None:
                extended = pa.concat_arrays([car, arr])
                filled = pc.fill_null_forward(extended).slice(1)
            else:
                filled = pc.fill_null_forward(arr)
            if len(filled) > 0:
                last_slice = filled.slice(len(filled) - 1, 1)
                if last_slice.null_count == 0:
                    carry[f.name] = last_slice
            arrays.append(filled)
        return pa.RecordBatch.from_arrays(arrays, schema=out_schema)

    def _resolve_ewm_alpha(self):
        alpha = self.kwargs.get("alpha")
        span = self.kwargs.get("span")
        halflife = self.kwargs.get("halflife")
        com = self.kwargs.get("com")
        given = sum(p is not None for p in (alpha, span, halflife, com))
        if given != 1:
            raise ValueError(
                f"ewm: exactly one of alpha/span/halflife/com required; "
                f"got {given}")
        if alpha is not None:
            return float(alpha)
        if span is not None:
            return 2.0 / (float(span) + 1.0)
        if halflife is not None:
            return 1.0 - math.exp(-math.log(2.0) / float(halflife))
        assert com is not None
        return 1.0 / (1.0 + float(com))

    def _apply_ewm(self, batch):
        a = self._resolve_ewm_alpha()
        adjust = bool(self.kwargs.get("adjust", True))
        mp = int(self.kwargs.get("min_periods", 0))
        cols = self._resolve_cols(batch.schema, numeric_only=True)
        states = self._exec_state.setdefault("ewm", {})
        out_schema = self.output_schema(batch.schema)
        arrays = [batch.column(f.name) for f in batch.schema]
        for c in cols:
            st = states.get(c)
            if st is None:
                st = _EwmState(a, adjust, mp)
                states[c] = st
            vals = batch.column(c).to_pylist()
            out_vals = [st.push(v) for v in vals]
            arrays.append(pa.array(out_vals, type=pa.float64()))
        return pa.RecordBatch.from_arrays(arrays, schema=out_schema)

    def _apply_expanding(self, batch):
        agg = str(self.kwargs.get("agg") or "")
        mp = int(self.kwargs.get("min_periods", 1))
        cols = self._resolve_cols(batch.schema, numeric_only=True)
        states = self._exec_state.setdefault("expanding", {})
        out_schema = self.output_schema(batch.schema)
        arrays = [batch.column(f.name) for f in batch.schema]
        for c in cols:
            st = states.get(c)
            if st is None:
                st = _ExpandingState(agg, mp)
                states[c] = st
            vals = batch.column(c).to_pylist()
            out_vals = [st.push(v) for v in vals]
            arrays.append(pa.array(
                out_vals,
                type=out_schema.field(f"{c}_expanding_{agg}").type))
        return pa.RecordBatch.from_arrays(arrays, schema=out_schema)

    def _apply_rolling(self, batch):
        w_raw = self.kwargs.get("window")
        assert w_raw is not None
        window = int(w_raw)
        agg = str(self.kwargs.get("agg") or "")
        mp_raw = self.kwargs.get("min_periods")
        mp = window if mp_raw is None else int(mp_raw)
        cols = self._resolve_cols(batch.schema, numeric_only=True)
        states = self._exec_state.setdefault("rolling", {})
        out_schema = self.output_schema(batch.schema)
        arrays = [batch.column(f.name) for f in batch.schema]
        for c in cols:
            st = states.get(c)
            if st is None:
                st = _RollState(window, mp, agg)
                states[c] = st
            vals = batch.column(c).to_pylist()
            out_vals = [st.push(v) for v in vals]
            arrays.append(pa.array(
                out_vals,
                type=out_schema.field(f"{c}_rolling_{agg}").type))
        return pa.RecordBatch.from_arrays(arrays, schema=out_schema)

    # ---- planning ----

    def estimate_state_bytes(self, dc):
        if not self._streamable:
            if self._mode == "apply":
                return self._estimate_apply_bytes(dc)
            return int(dc.n_rows) * max(1, int(dc.row_size_bytes))
        n_cols = len(dc.schema)
        n = self.method_name
        if n in ("shift", "diff"):
            k = int(self.kwargs.get("k", 1))
            return max(1, k) * n_cols * 8
        if n == "rolling":
            w = int(self.kwargs.get("window", 1))
            return max(1, w) * n_cols * 8
        if n in ("cumsum", "cumprod", "cummax", "cummin",
                 "expanding", "ewm", "ffill"):
            return n_cols * 16
        return 0

    def _estimate_apply_bytes(self, dc):
        full = int(dc.n_rows) * max(1, int(dc.row_size_bytes))
        if not self._plan_ops:
            return full * 2
        try:
            from cadw.core.planner import plan_pipeline
            plan = plan_pipeline(
                self._plan_ops, dc, available_bytes=full, safety=0.7)
            return max(int(plan.peak_bytes), full)
        except Exception as exc:
            _log.debug(
                "FrameMethod('apply'): plan_pipeline failed (%s); "
                "falling back", exc)
            return full * 2

    def state_bytes(self):
        return 0

    # ---- serialization ----

    def to_dict(self):
        if self._mode == "apply":
            raise NotImplementedError(
                "FrameMethod('apply'): fn is not serializable")
        return {"method_name": self.method_name, "kwargs": self.kwargs}

    @classmethod
    def from_dict(cls, d):
        inner = d.get("params", d) if isinstance(d, dict) else d
        return cls(inner["method_name"], **inner.get("kwargs", {}))

    def __repr__(self):
        if self._mode == "apply":
            return f"FrameMethod('apply', fn={self.fn!r})"
        kw = ", ".join(f"{k}={v!r}" for k, v in self.kwargs.items())
        return f"FrameMethod({self.method_name!r}, {kw})"

from cadw.pipeline import register_step_type as _register_step_type
_register_step_type("FrameMethod", FrameMethod)
