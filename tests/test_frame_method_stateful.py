"""Tests for stateful narrow FrameMethod (patch 11)."""
import pytest
import pyarrow as pa
from pathlib import Path

from cadw.dataframe import CadwDataFrame
from cadw.core.memory_guard import MemoryGuard
from cadw.steps.frame_method import FrameMethod


@pytest.fixture
def df_ts(tmp_path):
    table = pa.table({
        "ts": pa.array([1, 2, 3, 4, 5], type=pa.int64()),
        "x": pa.array([1.0, 2.0, None, 4.0, 5.0], type=pa.float64()),
    })
    mg = MemoryGuard(max_memory_mb=100)
    return CadwDataFrame.from_table(table, memory_guard=mg, spill_dir=tmp_path)


def _col(out, name):
    return [v for b in out._iter_filtered_batches()
            for v in b.column(name).to_pylist()]


# ---- classification ----

def test_shift_is_streamable_stateful():
    fm = FrameMethod("shift", k=1)
    assert fm.is_barrier is False
    assert fm._mode == "narrow_stateful"


def test_rolling_with_on_is_barrier():
    fm = FrameMethod("rolling", window=2, agg="mean", on="ts")
    assert fm.is_barrier is True
    assert fm._mode == "barrier"


def test_rolling_without_on_is_streamable():
    fm = FrameMethod("rolling", window=2, agg="mean")
    assert fm.is_barrier is False


def test_bfill_is_barrier():
    assert FrameMethod("bfill").is_barrier is True


def test_pct_change_is_barrier():
    assert FrameMethod("pct_change").is_barrier is True


# ---- equivalence with df methods ----

def _assert_cols_equal(a, b, name):
    assert _col(a, name) == _col(b, name)


def test_shift_matches_df(df_ts):
    fm = FrameMethod("shift", k=2, columns=["x"])
    out = fm.transform(df_ts)
    ref = df_ts.shift(2, columns=["x"])
    _assert_cols_equal(out, ref, "x")


def test_diff_matches_df(df_ts):
    fm = FrameMethod("diff", k=1, columns=["x"])
    out = fm.transform(df_ts)
    ref = df_ts.diff(1, columns=["x"])
    _assert_cols_equal(out, ref, "x")


def test_cumsum_matches_df(df_ts):
    fm = FrameMethod("cumsum", columns=["x"])
    out = fm.transform(df_ts)
    ref = df_ts.cumsum(columns=["x"])
    _assert_cols_equal(out, ref, "x_cumsum")


def test_ewm_matches_df(df_ts):
    fm = FrameMethod("ewm", span=3, columns=["x"])
    out = fm.transform(df_ts)
    ref = df_ts.ewm(span=3, columns=["x"])
    _assert_cols_equal(out, ref, "x_ewm")


def test_expanding_matches_df(df_ts):
    fm = FrameMethod("expanding", agg="sum", columns=["x"])
    out = fm.transform(df_ts)
    ref = df_ts.expanding("sum", columns=["x"])
    _assert_cols_equal(out, ref, "x_expanding_sum")


def test_rolling_matches_df(df_ts):
    fm = FrameMethod("rolling", window=2, agg="sum", columns=["x"])
    out = fm.transform(df_ts)
    ref = df_ts.rolling(2, "sum", columns=["x"])
    _assert_cols_equal(out, ref, "x_rolling_sum")


# ---- streaming path via Pipeline ----

def test_pipeline_streaming_shift(df_ts):
    from cadw.pipeline import Pipeline
    p = Pipeline(memory_guard=MemoryGuard(max_memory_mb=100))
    p.add_step("s", FrameMethod("shift", k=1, columns=["x"]))
    out = p.fit_transform(df_ts)
    assert out.count() == 5
    assert "x" in out.columns


def test_pipeline_streaming_ewm(df_ts):
    from cadw.pipeline import Pipeline
    p = Pipeline(memory_guard=MemoryGuard(max_memory_mb=100))
    p.add_step("e", FrameMethod("ewm", span=2, columns=["x"]))
    out = p.fit_transform(df_ts)
    assert "x_ewm" in out.columns


# ---- state bytes ----

def test_shift_estimate_state_bytes():
    fm = FrameMethod("shift", k=3)

    class DC:
        n_rows = 1000
        row_size_bytes = 16
        schema = pa.schema([
            pa.field("a", pa.float64()),
            pa.field("b", pa.float64()),
        ])

    b = fm.estimate_state_bytes(DC())
    # k=3, 2 cols -> 3*2*8 = 48
    assert b == 48


def test_rolling_estimate_state_bytes():
    fm = FrameMethod("rolling", window=5, agg="mean")

    class DC:
        n_rows = 1000
        row_size_bytes = 16
        schema = pa.schema([pa.field("a", pa.float64())])

    b = fm.estimate_state_bytes(DC())
    assert b == 5 * 1 * 8
