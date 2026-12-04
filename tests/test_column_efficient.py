"""Tests for column-efficient dataset writes (v0.9.25f).

Verifies:
- _append_columns_via_add_column: only new columns written, originals hardlinked
- _drop_columns_via_hardlink: only kept columns hardlinked, dropped columns absent
- _modify_columns_via_partial_rewrite: only modified columns rewritten
- CadwDataFrame.apply_transform: column-efficient standalone path
"""
from __future__ import annotations

import os
import stat
import tempfile
from pathlib import Path

import pytest

import pyarrow as pa
import pyarrow.compute as pc

from cadw.dataframe import CadwDataFrame
from cadw.dataframe_helpers import (
    _append_columns_via_add_column,
    _drop_columns_via_hardlink,
    _modify_columns_via_partial_rewrite,
)
from cadw.dataset import Dataset
from cadw.core.memory_guard import MemoryGuard


# ==================== fixtures ====================

def _make_dataset(n_rows: int = 100, n_cols: int = 3, tmp_path: Path = None):
    """Create a test CadwDataFrame with n_cols numeric columns."""
    import numpy as np
    np.random.seed(42)
    arrays = []
    names = []
    for i in range(n_cols):
        arr = pa.array(np.random.randn(n_rows).astype(np.float64))
        arrays.append(arr)
        names.append(f"col_{i}")
    schema = pa.schema([pa.field(n, pa.float64(), nullable=True) for n in names])
    batch = pa.RecordBatch.from_arrays(arrays, names=names)
    ds = Dataset.from_batches(schema, [batch], tmp_path)
    mg = MemoryGuard(max_memory_mb=100)
    return CadwDataFrame(ds, memory_guard=mg, spill_dir=tmp_path)


@pytest.fixture
def df_disk(tmp_path):
    """Disk-based CadwDataFrame with 3 columns."""
    return _make_dataset(n_rows=100, n_cols=3, tmp_path=tmp_path / "ds")


def _col_values(df, name):
    """Extract column values from df as a list."""
    return [v for b in df._iter_filtered_batches()
            for v in b.column(name).to_pylist()]


# ==================== _append_columns_via_add_column ====================

class TestAppendColumnsViaAddColumn:
    def test_only_new_columns_written(self, df_disk):
        """Original columns should be hardlinked, only new column written."""
        ds = df_disk._dataset
        original_inode = ds._column_paths["col_0"].stat().st_ino

        new_schema = pa.schema([
            pa.field("col_0", pa.float64(), nullable=True),
            pa.field("col_1", pa.float64(), nullable=True),
            pa.field("col_2", pa.float64(), nullable=True),
            pa.field("col_3", pa.float64(), nullable=True),
        ])

        def _factory():
            for b in df_disk._iter_filtered_batches():
                yield pa.RecordBatch.from_arrays(
                    [pa.array([float(i) for i in range(b.num_rows)])],
                    names=["col_3"])

        result = _append_columns_via_add_column(df_disk, new_schema, _factory)
        assert result is not None

        # Original column should be hardlinked (same inode).
        result_ds = result._dataset
        result_inode = result_ds._column_paths["col_0"].stat().st_ino
        assert original_inode == result_inode, \
            "Original column should be hardlinked (zero I/O)"

        # New column should exist.
        assert "col_3" in result_ds.columns
        assert result_ds._column_paths["col_3"].exists()

        # Verify data.
        result_list = _col_values(result, "col_3")
        assert result_list == [float(i) for i in range(100)]

    def test_fallback_for_in_memory(self, tmp_path):
        """Should return None for in-memory datasets."""
        import pyarrow as pa
        table = pa.table({
            "col_0": pa.array([1.0, 2.0, 3.0]),
            "col_1": pa.array([4.0, 5.0, 6.0]),
        })
        mg = MemoryGuard(max_memory_mb=100)
        df = CadwDataFrame.from_table(table, memory_guard=mg)
        # In-memory dataset -> _can_add_column returns False
        new_schema = pa.schema([
            pa.field("col_0", pa.float64(), nullable=True),
            pa.field("col_1", pa.float64(), nullable=True),
            pa.field("col_2", pa.float64(), nullable=True),
        ])
        def _factory():
            yield pa.RecordBatch.from_arrays(
                [pa.array([0.0, 1.0, 2.0])], names=["col_2"])
        result = _append_columns_via_add_column(df, new_schema, _factory)
        assert result is None, "Should return None for in-memory dataset"

class TestDropColumnsViaHardlink:
    def test_only_kept_columns_hardlinked(self, df_disk):
        """Kept columns should be hardlinked, dropped columns absent."""
        ds = df_disk._dataset
        original_inodes = {
            c: ds._column_paths[c].stat().st_ino for c in df_disk._columns
        }

        result = _drop_columns_via_hardlink(df_disk, {"col_1"})
        assert result is not None

        result_ds = result._dataset
        # Dropped column should not exist.
        assert "col_1" not in result_ds.columns

        # Kept columns should be hardlinked.
        for c in ["col_0", "col_2"]:
            result_inode = result_ds._column_paths[c].stat().st_ino
            assert original_inodes[c] == result_inode, \
                f"Kept column {c} should be hardlinked"

        # Verify column count.
        assert len(result_ds.columns) == 2

    def test_fallback_for_in_memory(self, tmp_path):
        """Should return None for in-memory datasets."""
        import pyarrow as pa
        table = pa.table({
            "col_0": pa.array([1.0, 2.0, 3.0]),
            "col_1": pa.array([4.0, 5.0, 6.0]),
        })
        mg = MemoryGuard(max_memory_mb=100)
        df = CadwDataFrame.from_table(table, memory_guard=mg)
        # In-memory dataset -> _can_add_column returns False
        new_schema = pa.schema([
            pa.field("col_0", pa.float64(), nullable=True),
            pa.field("col_1", pa.float64(), nullable=True),
            pa.field("col_2", pa.float64(), nullable=True),
        ])
        def _factory():
            yield pa.RecordBatch.from_arrays(
                [pa.array([0.0, 1.0, 2.0])], names=["col_2"])
        result = _append_columns_via_add_column(df, new_schema, _factory)
        assert result is None, "Should return None for in-memory dataset"

class TestModifyColumnsViaPartialRewrite:
    def test_only_modified_columns_rewritten(self, df_disk):
        """Modified columns should be rewritten, unchanged columns hardlinked."""
        ds = df_disk._dataset
        original_inodes = {
            c: ds._column_paths[c].stat().st_ino for c in df_disk._columns
        }

        # Modify col_0 only (negate).
        def _modify_fn(batch):
            col = batch.column(0)
            negated = pc.negate(pc.cast(col, pa.float64()))
            return pa.RecordBatch.from_arrays(
                [negated], names=["col_0"])

        new_schema = pa.schema([
            pa.field("col_0", pa.float64(), nullable=True),
            pa.field("col_1", pa.float64(), nullable=True),
            pa.field("col_2", pa.float64(), nullable=True),
        ])

        result = _modify_columns_via_partial_rewrite(
            df_disk, new_schema, _modify_fn, {"col_0"})
        assert result is not None

        result_ds = result._dataset
        # Unchanged columns should be hardlinked.
        for c in ["col_1", "col_2"]:
            result_inode = result_ds._column_paths[c].stat().st_ino
            assert original_inodes[c] == result_inode, \
                f"Unchanged column {c} should be hardlinked"

        # Modified column should exist (different inode).
        result_col0_inode = result_ds._column_paths["col_0"].stat().st_ino
        assert original_inodes["col_0"] != result_col0_inode, \
            "Modified column should be rewritten (different inode)"

        # Verify data: col_0 should be negated.
        result_col0 = _col_values(result, "col_0")
        original_col0 = _col_values(df_disk, "col_0")
        assert result_col0 == [-x for x in original_col0]

    def test_fallback_for_in_memory(self, tmp_path):
        """Should return None for in-memory datasets."""
        import pyarrow as pa
        table = pa.table({
            "col_0": pa.array([1.0, 2.0, 3.0]),
            "col_1": pa.array([4.0, 5.0, 6.0]),
        })
        mg = MemoryGuard(max_memory_mb=100)
        df = CadwDataFrame.from_table(table, memory_guard=mg)
        # In-memory dataset -> _can_add_column returns False
        new_schema = pa.schema([
            pa.field("col_0", pa.float64(), nullable=True),
            pa.field("col_1", pa.float64(), nullable=True),
            pa.field("col_2", pa.float64(), nullable=True),
        ])
        def _factory():
            yield pa.RecordBatch.from_arrays(
                [pa.array([0.0, 1.0, 2.0])], names=["col_2"])
        result = _append_columns_via_add_column(df, new_schema, _factory)
        assert result is None, "Should return None for in-memory dataset"

class TestApplyTransform:
    def test_add_mode(self, df_disk):
        """New column should be added via add_column."""
        # The apply_transform add mode calls fn per column, but fn receives
        # the full df. We test via the helper directly.
        new_schema = pa.schema([
            pa.field("col_0", pa.float64(), nullable=True),
            pa.field("col_1", pa.float64(), nullable=True),
            pa.field("col_2", pa.float64(), nullable=True),
            pa.field("new_col", pa.float64(), nullable=True),
        ])
        def _factory():
            for b in df_disk._iter_filtered_batches():
                yield pa.RecordBatch.from_arrays(
                    [pa.array([float(i * 2) for i in range(b.num_rows)])],
                    names=["new_col"])
        result = _append_columns_via_add_column(df_disk, new_schema, _factory)
        assert result is not None
        assert "new_col" in result.columns
        assert len(result.columns) == 4
        new_vals = _col_values(result, "new_col")
        assert new_vals == [float(i * 2) for i in range(100)]

    def test_modify_mode(self, df_disk):
        """Modified column should be rewritten, others hardlinked."""
        ds = df_disk._dataset
        original_inode = ds._column_paths["col_1"].stat().st_ino

        def negate_fn(df, col):
            vals = []
            for b in df._iter_filtered_batches():
                vals.append(pc.negate(pc.cast(b.column(col), pa.float64())))
            return pa.concat_arrays(vals)

        result = df_disk.apply_transform(negate_fn, "col_0", mode="modify")
        assert result is not None

        result_ds = result._dataset
        # col_1 should be hardlinked.
        result_inode = result_ds._column_paths["col_1"].stat().st_ino
        assert original_inode == result_inode

        # col_0 should be negated.
        result_col0 = _col_values(result, "col_0")
        original_col0 = _col_values(df_disk, "col_0")
        assert result_col0 == [-x for x in original_col0]

    def test_drop_mode(self, df_disk):
        """Dropped columns should be absent, others hardlinked."""
        ds = df_disk._dataset
        original_inode = ds._column_paths["col_0"].stat().st_ino

        result = df_disk.apply_transform(lambda df, col: pa.array([]), "col_2", mode="drop")
        assert result is not None

        result_ds = result._dataset
        assert "col_2" not in result_ds.columns
        assert len(result_ds.columns) == 2

        # col_0 should be hardlinked.
        result_inode = result_ds._column_paths["col_0"].stat().st_ino
        assert original_inode == result_inode

    def test_auto_mode_detect_add(self, df_disk):
        """Auto mode should detect new column as 'add'."""
        def add_fn(df, col):
            return pa.array([1.0] * df.count())

        result = df_disk.apply_transform(add_fn, "new_col")  # mode="auto"
        assert result is not None
        assert "new_col" in result.columns
        # Result has 3 original + 1 new = 4 columns
        assert len(result.columns) == 4

    def test_auto_mode_detect_modify(self, df_disk):
        """Auto mode should detect existing column as 'modify'."""
        def negate_fn(df, col):
            vals = []
            for b in df._iter_filtered_batches():
                vals.append(pc.negate(pc.cast(b.column(col), pa.float64())))
            return pa.concat_arrays(vals)

        result = df_disk.apply_transform(negate_fn, "col_0")  # mode="auto"
        assert result is not None
        result_col0 = _col_values(result, "col_0")
        original_col0 = _col_values(df_disk, "col_0")
        assert result_col0 == [-x for x in original_col0]


# ==================== Integration: pipeline + column-efficient ====================

class TestPipelineColumnEfficient:
    def test_elementwise_out_col_uses_add_column(self, df_disk):
        """ElementwiseOp with out_col should use add_column path."""
        from cadw.steps.elementwise import ElementwiseOp

        op = ElementwiseOp("sigmoid", cols=["col_0"], out_col="sig")

        result = op.transform(df_disk)
        assert result is not None
        assert "sig" in result.columns
        # Result has 3 original + 1 new = 4 columns
        assert len(result.columns) == 4

        # Verify sigmoid values.
        sig_vals = _col_values(result, "sig")
        assert all(0 < v < 1 for v in sig_vals)

    def test_frame_method_drop_uses_hardlink(self, df_disk):
        """FrameMethod drop should use hardlink path."""
        from cadw.steps.frame_method import FrameMethod

        ds = df_disk._dataset
        original_inode = ds._column_paths["col_0"].stat().st_ino

        step = FrameMethod("drop", cols=["col_2"])
        result = step.transform(df_disk)
        assert result is not None

        result_ds = result._dataset
        assert "col_2" not in result_ds.columns
        assert len(result_ds.columns) == 2

        # col_0 should be hardlinked.
        result_inode = result_ds._column_paths["col_0"].stat().st_ino
        assert original_inode == result_inode

    def test_frame_method_astype_partial_rewrite(self, df_disk):
        """FrameMethod astype should use partial rewrite path."""
        from cadw.steps.frame_method import FrameMethod

        ds = df_disk._dataset
        original_inodes = {
            c: ds._column_paths[c].stat().st_ino for c in df_disk._columns
        }

        step = FrameMethod("astype", dtype_map={"col_1": "int32"})
        result = step.transform(df_disk)
        assert result is not None

        result_ds = result._dataset
        # col_1 should be rewritten (different inode).
        result_inode = result_ds._column_paths["col_1"].stat().st_ino
        assert original_inodes["col_1"] != result_inode

        # col_0 and col_2 should be hardlinked.
        for c in ["col_0", "col_2"]:
            result_inode = result_ds._column_paths[c].stat().st_ino
            assert original_inodes[c] == result_inode, \
                f"Unchanged column {c} should be hardlinked"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
