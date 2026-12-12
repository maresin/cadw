"""Tests for zero-I/O CadwDataFrame.assign, clip, and replace."""
from __future__ import annotations

import numpy as np
import pyarrow as pa

from cadw import CadwDataFrame
from cadw.core.memory_guard import MemoryGuard

def _collect_table(df: CadwDataFrame) -> pa.Table:
    return pa.Table.from_batches(list(df._iter_filtered_batches()))

def test_clip_and_replace_zero_io():
    tbl = pa.table({
        "a": pa.array([-5.0, 0.0, 2.0, 10.0], type=pa.float64()),
        "b": pa.array([1.0, 2.0, 1.0, 4.0], type=pa.float64()),
    })
    df = CadwDataFrame.from_table(tbl, memory_guard=MemoryGuard(max_memory_mb=64.0))

    clipped = df.clip(lower=0.0, upper=5.0, columns=["a"])
    res_c = _collect_table(clipped)
    np.testing.assert_allclose(res_c.column("a").to_numpy(), [0.0, 0.0, 2.0, 5.0])
    np.testing.assert_allclose(res_c.column("b").to_numpy(), [1.0, 2.0, 1.0, 4.0])

    replaced = df.replace({1.0: 99.0}, columns=["b"])
    res_r = _collect_table(replaced)
    np.testing.assert_allclose(res_r.column("b").to_numpy(), [99.0, 2.0, 99.0, 4.0])
    np.testing.assert_allclose(res_r.column("a").to_numpy(), [-5.0, 0.0, 2.0, 10.0])

def test_assign_new_and_overwrite_columns():
    tbl = pa.table({
        "x": pa.array([1.0, 2.0, 3.0], type=pa.float64()),
        "y": pa.array([10.0, 20.0, 30.0], type=pa.float64()),
    })
    df = CadwDataFrame.from_table(tbl, memory_guard=MemoryGuard(max_memory_mb=64.0))

    # 1. Append new columns via zero-I/O add_column
    df2 = df.assign(
        z=lambda bdf: bdf["x"].to_numpy() + bdf["y"].to_numpy(),
        const_col=7.0,
    )
    t2 = _collect_table(df2)
    np.testing.assert_allclose(t2.column("z").to_numpy(), [11.0, 22.0, 33.0])
    np.testing.assert_allclose(t2.column("const_col").to_numpy(), [7.0, 7.0, 7.0])

    # 2. Overwrite existing column via zero-I/O partial rewrite
    df3 = df.assign(x=lambda bdf: bdf["x"].to_numpy() * 10.0)
    t3 = _collect_table(df3)
    np.testing.assert_allclose(t3.column("x").to_numpy(), [10.0, 20.0, 30.0])
    np.testing.assert_allclose(t3.column("y").to_numpy(), [10.0, 20.0, 30.0])
