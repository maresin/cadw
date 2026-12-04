"""Tests for add_column fast path (patch 12)."""
import pytest
import pyarrow as pa

from cadw.dataframe import CadwDataFrame
from cadw.core.memory_guard import MemoryGuard
from cadw.steps.frame_method import FrameMethod
from cadw.steps.elementwise import ElementwiseOp
from cadw.dataset import Dataset


@pytest.fixture
def df_disk(tmp_path):
    base = tmp_path / "ds"
    schema = pa.schema([
        pa.field("x", pa.float64()),
        pa.field("y", pa.float64()),
    ])
    batches = [pa.RecordBatch.from_arrays(
        [pa.array([1.0, 2.0, 3.0]), pa.array([10.0, 20.0, 30.0])],
        schema=schema)]
    ds = Dataset.from_batches(schema, iter(batches), base)
    mg = MemoryGuard(max_memory_mb=100)
    return CadwDataFrame(ds, memory_guard=mg, spill_dir=tmp_path)


def _col(out, name):
    return [v for b in out._iter_filtered_batches()
            for v in b.column(name).to_pylist()]


def test_cumsum_uses_add_column(df_disk):
    orig_x_path = df_disk._dataset._column_paths["x"]
    orig_bytes = orig_x_path.read_bytes()

    fm = FrameMethod("cumsum", columns=["x"])
    out = fm.transform(df_disk)
    assert _col(out, "x") == [1.0, 2.0, 3.0]
    assert _col(out, "x_cumsum") == [1.0, 3.0, 6.0]

    new_x_path = out._dataset._column_paths["x"]
    assert new_x_path.read_bytes() == orig_bytes, (
        "original 'x' column file was rewritten (should be copied)")


def test_ewm_uses_add_column(df_disk):
    fm = FrameMethod("ewm", span=2, columns=["x"])
    out = fm.transform(df_disk)
    assert "x_ewm" in out.columns
    assert _col(out, "x") == [1.0, 2.0, 3.0]


def test_elementwise_out_col_uses_add_column(df_disk):
    op = ElementwiseOp("square", cols=["x"], out_col="x_sq")
    out = op.transform(df_disk)
    assert _col(out, "x_sq") == [1.0, 4.0, 9.0]
    assert _col(out, "x") == [1.0, 2.0, 3.0]


def test_cut_uses_add_column(df_disk):
    out, edges = df_disk.cut("x", bins=2)
    assert len(edges) == 3
    assert "x_bin" in out.columns
    assert _col(out, "x") == [1.0, 2.0, 3.0]


def test_qcut_uses_add_column(df_disk):
    out, edges = df_disk.qcut("x", q=2)
    assert len(edges) >= 2
    assert "x_bin" in out.columns
    assert _col(out, "x") == [1.0, 2.0, 3.0]


def test_in_memory_falls_back(tmp_path):
    table = pa.table({
        "x": pa.array([1.0, 2.0, 3.0], type=pa.float64()),
    })
    mg = MemoryGuard(max_memory_mb=100)
    df = CadwDataFrame.from_table(table, memory_guard=mg)
    fm = FrameMethod("cumsum", columns=["x"])
    out = fm.transform(df)
    assert _col(out, "x_cumsum") == [1.0, 3.0, 6.0]
