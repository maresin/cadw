"""Verify CadwDataFrame.fillna stat support (patch 7)."""
import pytest
import pyarrow as pa
from pathlib import Path

from cadw.dataframe import CadwDataFrame
from cadw.core.memory_guard import MemoryGuard


@pytest.fixture
def df_with_nulls(tmp_path):
    table = pa.table({
        "a": pa.array([1.0, None, 3.0, 5.0, None], type=pa.float64()),
        "b": pa.array([10, 20, None, 40, 50], type=pa.int64()),
    })
    mg = MemoryGuard(max_memory_mb=100)
    return CadwDataFrame.from_table(table, memory_guard=mg, spill_dir=tmp_path)


def _col(out, name):
    return [v for b in out._iter_filtered_batches()
            for v in b.column(name).to_pylist()]


def test_fillna_scalar(df_with_nulls):
    out = df_with_nulls.fillna(0.0, columns=["a"])
    assert _col(out, "a") == [1.0, 0.0, 3.0, 5.0, 0.0]


def test_fillna_mean(df_with_nulls):
    out = df_with_nulls.fillna("mean", columns=["a"])
    # mean of [1,3,5] = 3.0
    assert _col(out, "a") == [1.0, 3.0, 3.0, 5.0, 3.0]


def test_fillna_median(df_with_nulls):
    out = df_with_nulls.fillna("median", columns=["a"])
    assert _col(out, "a") == [1.0, 3.0, 3.0, 5.0, 3.0]


def test_fillna_invalid_stat_string(df_with_nulls):
    with pytest.raises(ValueError, match="must be 'median', 'mean' or 'mode'"):
        df_with_nulls.fillna("garbage", columns=["a"])
