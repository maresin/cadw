"""_ApplyTransformMixin — column-efficient standalone transforms.

v0.9.25f: CadwDataFrame.apply_transform() for standalone (non-pipeline)
column-efficient operations. Uses hardlinks for unchanged columns,
add_column for new columns, partial rewrite for modified columns.

Public API:
    df.apply_transform(fn, mode="auto") -> CadwDataFrame

    mode:
        - "auto" (default): detect add/modify/drop from output schema.
        - "add": fn returns only new columns (same num_rows).
        - "modify": fn returns modified columns in-place.
        - "drop": fn returns set of columns to drop.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Sequence
from ._mixin_base import _DataFrameMixinBase
if TYPE_CHECKING:
    from ._core import CadwDataFrame

from typing import Callable, Optional, Sequence

import pyarrow as pa

from cadw.dataframe_helpers import (
    _can_add_column,
    _append_columns_via_add_column,
    _drop_columns_via_hardlink,
    _modify_columns_via_partial_rewrite,
)


class _ApplyTransformMixin(_DataFrameMixinBase):
    """Column-efficient standalone transforms (v0.9.25f)."""

    def apply_transform(
        self,
        fn: Callable[["CadwDataFrame", str], pa.Array],
        new_columns: "str | Sequence[str]",
        *,
        mode: str = "auto",
    ) -> "CadwDataFrame":
        """Apply transform column-efficiently (only new/modified columns written).

        Standalone equivalent of FrameMethod's column-efficient path.

        Parameters
        ----------
        fn : callable
            Function(df: CadwDataFrame, col_name: str) -> pa.Array.
            For each batch, yields the transformed array for col_name.
        new_columns : str or sequence of str
            Names of new columns to add (or modified columns in "modify" mode).
        mode : str, default "auto"
            - "auto": detect from new_columns vs existing columns.
            - "add": all new_columns are new (not in df.columns).
            - "modify": all new_columns replace existing columns.
            - "drop": new_columns are dropped.

        Returns
        -------
        CadwDataFrame
            New dataset with new/modified columns. Original columns
            hardlinked (zero I/O, copy-on-write).

        Examples
        --------
        >>> def sigmoid_fn(df, col):
        ...     import pyarrow.compute as pc
        ...     arr = pc.cast(df._dataset.column(col), pa.float64())
        ...     return pc.exp(arr) / (1 + pc.exp(arr))
        >>> result = df.apply_transform(sigmoid_fn, "score_sigmoid")
        """
        from cadw.dataframe import CadwDataFrame
        from cadw.dataset import Dataset

        if isinstance(new_columns, str):
            new_columns = [new_columns]

        existing_cols = set(self._columns)
        new_cols_set = set(new_columns)

        # Determine mode if auto.
        if mode == "auto":
            all_new = new_cols_set - existing_cols
            all_existing = new_cols_set & existing_cols
            if all_new and not all_existing:
                mode = "add"
            elif all_existing and not all_new:
                mode = "modify"
            elif all_existing and all_new:
                raise ValueError(
                    f"apply_transform: mixed new/existing columns "
                    f"{all_new} / {all_existing}; specify mode='add' or "
                    f"mode='modify' explicitly")
            else:
                mode = "drop"
        elif mode not in ("add", "modify", "drop"):
            raise ValueError(
                f"apply_transform: mode must be 'auto', 'add', 'modify', "
                f"or 'drop'; got {mode!r}")

        # Build output schema.
        if mode == "add":
            out_fields = list(self._dataset.schema)
            for c in new_columns:
                out_fields.append(pa.field(c, pa.float64(), nullable=True))
            out_schema = pa.schema(out_fields)
        elif mode == "modify":
            out_fields = []
            for f in self._dataset.schema:
                if f.name in new_cols_set:
                    out_fields.append(pa.field(f.name, pa.float64(),
                                               nullable=True))
                else:
                    out_fields.append(f)
            out_schema = pa.schema(out_fields)
        elif mode == "drop":
            drop_set = new_cols_set & existing_cols
            out_fields = [f for f in self._dataset.schema
                          if f.name not in drop_set]
            out_schema = pa.schema(out_fields)
        else:
            raise ValueError(f"apply_transform: unknown mode {mode!r}")

        # Execute the appropriate fast path.
        if mode == "drop":
            drop_set = new_cols_set & existing_cols
            result = _drop_columns_via_hardlink(self._as_df(), drop_set)
            if result is not None:
                return result
            # Fallback: full rewrite.
            return self._apply_transform_fallback(fn, out_schema)

        if mode == "add":
            def _factory():
                for b in self._iter_filtered_batches():
                    arrays = []
                    for c in new_columns:
                        arrays.append(fn(self._as_df(), c))
                    yield pa.RecordBatch.from_arrays(
                        arrays, names=list(new_columns))

            result = _append_columns_via_add_column(
                self, out_schema, _factory)
            if result is not None:
                return result
            return self._apply_transform_fallback(fn, out_schema)

        # mode == "modify"
        def _modify_fn(batch):
            arrays = []
            for c in new_columns:
                # batch is a single-column batch for c
                out = fn(self._as_df(), c)
                arrays.append(out)
            return pa.RecordBatch.from_arrays(
                arrays, names=list(new_columns))

        result = _modify_columns_via_partial_rewrite(
            self, out_schema, _modify_fn, new_cols_set)
        if result is not None:
            return result
        return self._apply_transform_fallback(fn, out_schema)

    def _apply_transform_fallback(
        self,
        fn: Callable[["CadwDataFrame", str], pa.Array],
        out_schema: pa.Schema,
    ) -> "CadwDataFrame":
        """Fallback: full rewrite via from_batches (no column efficiency)."""
        from cadw.dataframe import CadwDataFrame
        from cadw.dataset import Dataset

        def _iter():
            for b in self._iter_filtered_batches():
                arrays = []
                for f in out_schema:
                    if f.name in self._columns:
                        arrays.append(b.column(f.name))
                    else:
                        # New column: compute via fn
                        arrays.append(fn(self._as_df(), f.name))
                yield pa.RecordBatch.from_arrays(
                    arrays, schema=out_schema)

        new_ds = Dataset.from_batches(
            out_schema, _iter(), self._new_dataset_dir())
        return CadwDataFrame(
            new_ds,
            memory_guard=self._memory_guard,
            spill_dir=self._spill_dir,
        )
