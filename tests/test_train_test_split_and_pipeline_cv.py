"""Tests for OOC train_test_split (tabular + panel time-series) and Pipeline.cross_validate."""
from __future__ import annotations

import numpy as np
import pyarrow as pa

from cadw import CadwDataFrame, Pipeline
from cadw.cv import KFold, TimeSeriesSplit, train_test_split
from cadw.core.memory_guard import MemoryGuard
from cadw.ml.linear import LinearRegressor
from cadw.prep.scalers import StandardScaler

def _collect_table(df: CadwDataFrame) -> pa.Table:
    return pa.Table.from_batches(list(df._iter_filtered_batches()))

def test_train_test_split_tabular_and_temporal():
    # 1. Tabular random & group split
    tbl = pa.table({
        "g": pa.array(["A"] * 10 + ["B"] * 10 + ["C"] * 10 + ["D"] * 10),
        "x": pa.array(np.arange(40, dtype=np.float64)),
        "y": pa.array(np.arange(40, dtype=np.float64) * 2.0),
    })
    df = CadwDataFrame.from_table(tbl, memory_guard=MemoryGuard(max_memory_mb=64.0))

    tr_g, te_g = train_test_split(df, test_size=0.25, group_col="g", random_state=7)
    tr_groups = set(_collect_table(tr_g).column("g").to_pylist())
    te_groups = set(_collect_table(te_g).column("g").to_pylist())
    assert tr_groups.isdisjoint(te_groups)
    assert len(tr_groups | te_groups) == 4

    # 2. Panel time-series split with gap
    ts_tbl = pa.table({
        "series": pa.array(["s1"] * 6 + ["s2"] * 6),
        "t": pa.array([1, 2, 3, 4, 5, 6] * 2, type=pa.int64()),
        "val": pa.array(np.arange(12, dtype=np.float64)),
    })
    ts_df = CadwDataFrame.from_table(ts_tbl, memory_guard=MemoryGuard(max_memory_mb=64.0))
    tr_ts, te_ts = train_test_split(ts_df, test_size=2, time_col="t", group_col="series", gap=1)
    tr_t = _collect_table(tr_ts)
    te_t = _collect_table(te_ts)
    # 6 rows per series, test_size=2, gap=1 -> train gets t in {1,2,3}, gap t=4, test gets t in {5,6}
    assert set(tr_t.column("t").to_pylist()) == {1, 2, 3}
    assert set(te_t.column("t").to_pylist()) == {5, 6}

def test_panel_timeseries_split_and_pipeline_cross_validate():
    rng = np.random.default_rng(42)
    n = 60
    x = np.linspace(0, 5, n)
    y = 3.0 * x + 1.0 + rng.normal(0, 0.05, n)
    tbl = pa.table({
        "t": pa.array(np.arange(n, dtype=np.int64)),
        "x": pa.array(x, type=pa.float64()),
        "y": pa.array(y, type=pa.float64()),
    })
    df = CadwDataFrame.from_table(tbl, memory_guard=MemoryGuard(max_memory_mb=64.0))

    pipe = Pipeline(memory_guard=MemoryGuard(max_memory_mb=64.0))
    pipe.add_step("scaler", StandardScaler(["x"]))
    pipe.add_step("reg", LinearRegressor(["x"], y_col="y"))

    res = pipe.cross_validate(df, TimeSeriesSplit(n_splits=3, time_col="t", gap=1), y_col="y", metrics=["rmse"])
    assert len(res["fold_scores"]) == 3
    assert res["mean"]["rmse"] < 0.2
