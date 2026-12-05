# DataFrame Method Template

Generate a new `CadwDataFrame.<method>()` method.

## Structure

Methods live in **mixin files** under `cadw/dataframe/`. Each mixin handles a logical group:

| Mixin | Purpose |
|-------|---------|
| `_aggregations.py` | sum, mean, count, std, var, quantile |
| `_transformers_fill.py` | fillna, fill_forward, fill_backward |
| `_transformers_reshape.py` | cut, qcut, pct_change |
| `_rolling.py` | rolling window ops |
| `_cumulative.py` | cumsum, cumprod, cummax, cummin |
| `_per_group.py` | groupby apply |
| `_resample_reshape.py` | resample, pivot |
| `_join.py` | join, merge |
| `_ml_bindings.py` | fit, predict, transform (ML bindings) |
| `_columns.py` | column operations (add, drop, rename, astype) |
| `_misc.py` | head, tail, info, to_numpy, count |
| `_indexing.py` | loc, iloc, __getitem__ |
| `_iterators.py` | iter_batches, _iter_filtered_batches |
| `_exports.py` | concat, export |
| `_groupby.py` | _GroupBy class |
| `_column_proxy.py` | _ColumnProxy class |
| `_apply_transform.py` | apply_transform (column-efficient) |

## Template

```python
# In cadw/dataframe/_<mixin>.py

from __future__ import annotations

from typing import Optional, Sequence

import pyarrow as pa
import pyarrow.compute as pc

from cadw.core.memory_guard import MemoryGuard, MemoryLimitExceeded


class _<Name>Mixin:
    """Mixin for <method_name>() — <one-line purpose>.

    OOC: <achieved/achievable/debt>
    Pattern: <pattern>
    """

    def <method_name>(self, <params>, *, output="auto") -> "CadwDataFrame" | None:
        """<Docstring.>

        Args:
            <params>: <param descriptions>
            output: "auto" (default) → disk-backed CadwDataFrame
                   "memory" → in-memory result (testing only)

        Returns:
            CadwDataFrame with <what changes>, or None if no-op.

        OOC guarantee:
            RAM = O(batch) + O(<state>) regardless of row count.
        """
        # 1. Validate inputs
        if <invalid_input>:
            raise ValueError(...)

        # 2. Check column existence
        cols = list(self._columns)
        missing = [c for c in <required_cols> if c not in cols]
        if missing:
            raise RuntimeError(
                f"{self.__class__.__name__}.{self.<method_name>.__name__}: "
                f"missing columns {missing}")

        # 3. Estimate state
        est = self._estimate_<name>_state(<params>)
        mg = self._memory_guard
        if mg and hasattr(mg, "check_state"):
            mg.check_state(est, name=f"<name>.{self.<method_name>.__name__}")

        # 4. Choose path based on dataset type
        if self._is_in_memory:
            return self._<name>_in_memory(<params>)

        # 5. Column-efficient path (if applicable)
        #    Check if we can use hardlink/partial rewrite
        result = self._<name>_column_efficient(<params>)
        if result is not None:
            return result

        # 6. Fallback: full rewrite
        return self._<name>_full_rewrite(<params>)

    def _estimate_<name>_state(self, <params>) -> int:
        """Estimate peak memory for this operation."""
        return 0  # override

    def _<name>_in_memory(self, <params>) -> "CadwDataFrame":
        """In-memory path: use pa.Table directly."""
        table = self._dataset._table
        # ... pyarrow computation ...
        return CadwDataFrame.from_table(result_table, memory_guard=self._memory_guard)

    def _<name>_column_efficient(self, <params>) -> "CadwDataFrame" | None:
        """Column-efficient path: hardlink unchanged columns, write only new/modified."""
        from cadw.dataframe_helpers import (
            _append_columns_via_add_column,
            _drop_columns_via_hardlink,
            _modify_columns_via_partial_rewrite,
        )

        # Check if any columns are being added
        new_cols = <set of new column names>
        existing_cols = set(self._columns)
        added_cols = new_cols - existing_cols
        modified_cols = new_cols & existing_cols
        dropped_cols = existing_cols - new_cols

        if added_cols:
            # Build new column batches
            def _factory():
                for b in self._iter_filtered_batches():
                    yield <RecordBatch with new columns>
            new_schema = self._build_out_schema(<params>, added_cols)
            return _append_columns_via_add_column(self, new_schema, _factory)

        if modified_cols and not added_cols and not dropped_cols:
            def _modify_fn(batch):
                return <transformed batch>
            new_schema = self._dataset.schema
            return _modify_columns_via_partial_rewrite(
                self, new_schema, _modify_fn, modified_cols)

        return None  # not a column-efficient case

    def _<name>_full_rewrite(self, <params>) -> "CadwDataFrame":
        """Full rewrite fallback: read all batches, write new dataset."""
        from cadw.dataset import Dataset
        new_schema = self._build_out_schema(<params>)
        new_ds_dir = self._new_dataset_dir()
        batches = []
        for b in self._iter_filtered_batches():
            mg = self._memory_guard
            if mg and hasattr(mg, "check_batch"):
                mg.check_batch(b, name="<name>.rewrite")
            out_batch = self._transform_batch(b, <params>)
            batches.append(out_batch)
        return CadwDataFrame(
            Dataset.from_batches(new_schema, iter(batches), new_ds_dir),
            memory_guard=self._memory_guard,
            spill_dir=self._spill_dir,
        )

    def _build_out_schema(self, <params>, extra_cols: Optional[Sequence[str]] = None) -> pa.Schema:
        """Build output schema from current schema + extra columns."""
        fields = list(self._dataset.schema)
        if extra_cols:
            for col in extra_cols:
                # Infer type or use explicit
                fields.append(pa.field(col, pa.float64(), nullable=True))
        return pa.schema(fields)

    def _transform_batch(self, batch: pa.RecordBatch, <params>) -> pa.RecordBatch:
        """Transform a single batch. Called by full_rewrite path."""
        # ... pyarrow compute ...
        return batch
```

## Adding the mixin to CadwDataFrame

In `cadw/dataframe/_core.py`, add the mixin to the inheritance chain:

```python
class CadwDataFrame(
    _ExportsMixin,
    _IteratorsMixin,
    _ColumnProxy,
    _GroupBy,
    _MiscMixin,
    _IndexingMixin,
    _AggregationsMixin,
    _TransformersFillMixin,
    _TransformersReshapeMixin,
    _RollingMixin,
    _CumulativeMixin,
    _PerGroupMixin,
    _ResampleReshapeMixin,
    _JoinMixin,
    _MLBindingsMixin,
    _ColumnsMixin,
    _ApplyTransformMixin,
    _<Name>Mixin,  # <-- add here
):
    """..."""
```

## Test template

```python
"""Tests for CadwDataFrame.<method_name>() (v0.9.X)."""
import pytest
import numpy as np
import pyarrow as pa

from cadw.dataframe import CadwDataFrame
from cadw.core.memory_guard import MemoryGuard
from cadw.dataset import Dataset


@pytest.fixture
def df_disk(tmp_path):
    """Disk-backed CadwDataFrame."""
    np.random.seed(42)
    n = 100
    schema = pa.schema([
        pa.field("x1", pa.float64()),
        pa.field("x2", pa.float64()),
        pa.field("y", pa.float64()),
    ])
    batch = pa.RecordBatch.from_arrays(
        [pa.array(np.random.randn(n)),
         pa.array(np.random.randn(n)),
         pa.array(np.random.randn(n))],
        schema=schema)
    ds = Dataset.from_batches(schema, [batch], tmp_path / "ds")
    mg = MemoryGuard(max_memory_mb=100)
    return CadwDataFrame(ds, memory_guard=mg, spill_dir=tmp_path)


@pytest.fixture
def df_in_memory():
    """In-memory CadwDataFrame."""
    table = pa.table({
        "x1": pa.array([1.0, 2.0, 3.0]),
        "x2": pa.array([4.0, 5.0, 6.0]),
    })
    mg = MemoryGuard(max_memory_mb=100)
    return CadwDataFrame.from_table(table, memory_guard=mg)


def _col(df, name):
    """Extract column values."""
    return [v for b in df._iter_filtered_batches()
            for v in b.column(name).to_pylist()]


class Test<MethodName>:
    def test_basic_output(self, df_disk):
        """Basic call returns CadwDataFrame with expected columns."""
        result = df_disk.<method_name>(<params>)
        assert result is not None
        assert <expected_columns>

    def test_column_efficient_hardlink(self, df_disk):
        """Unchanged columns are hardlinked (zero I/O)."""
        ds = df_disk._dataset
        original_inode = ds._column_paths["x1"].stat().st_ino
        result = df_disk.<method_name>(<params>)
        if result is not None:
            result_inode = result._dataset._column_paths["x1"].stat().st_ino
            assert original_inode == result_inode

    def test_in_memory_path(self, df_in_memory):
        """In-memory DataFrame uses pyarrow path."""
        result = df_in_memory.<method_name>(<params>)
        assert result is not None
        assert <expected_values>

    def test_guard_refuses_tight_budget(self, df_disk, tmp_path):
        """MemoryLimitExceeded with tight budget."""
        tight_df = CadwDataFrame(
            df_disk._dataset,
            memory_guard=MemoryGuard(max_memory_mb=0.001),
            spill_dir=tmp_path)
        with pytest.raises(MemoryLimitExceeded):
            tight_df.<method_name>(<params>)

    def test_missing_column_raises(self, df_disk):
        """Missing required column raises RuntimeError."""
        with pytest.raises(RuntimeError):
            df_disk.<method_name>(<params requiring_missing_col>)

    def test_data_correctness(self, df_disk):
        """Output data matches expected values."""
        result = df_disk.<method_name>(<params>)
        if result is not None:
            vals = _col(result, "x1")
            assert vals == <expected_values>

    def test_output_schema(self, df_disk):
        """Output schema has correct types."""
        result = df_disk.<method_name>(<params>)
        if result is not None:
            schema = result._dataset.schema
            for field in schema:
                assert field.type in <expected_types>

    def test_empty_input(self, tmp_path):
        """Empty DataFrame handled gracefully."""
        schema = pa.schema([
            pa.field("x1", pa.float64()),
        ])
        ds = Dataset.from_batches(schema, [], tmp_path / "ds")
        mg = MemoryGuard(max_memory_mb=100)
        df = CadwDataFrame(ds, memory_guard=mg, spill_dir=tmp_path)
        result = df.<method_name>(<params>)
        assert result is not None
        assert result.count() == 0
```

## Column-efficient checklist

For any new DataFrame method, determine:

| Scenario | Path | I/O |
|----------|------|-----|
| Adding new columns | `_append_columns_via_add_column` | New columns only |
| Dropping columns | `_drop_columns_via_hardlink` | Zero I/O |
| Modifying existing columns | `_modify_columns_via_partial_rewrite` | Modified columns only |
| Full reshape (join, pivot, groupby) | Full rewrite | All columns |
| In-memory DataFrame | `from_table` fallback | Full rewrite |
