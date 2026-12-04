"""Tests for FrameMethod('apply') + AST parser (Patch 8)."""
import pyarrow as pa
import pytest

from cadw.dataframe import CadwDataFrame
from cadw.core.memory_guard import MemoryGuard
from cadw.steps.frame_method import FrameMethod
from cadw.steps.apply_parser import analyze_apply


@pytest.fixture
def small_df():
    table = pa.table({
        "g": pa.array(["a", "a", "b", "b", "c"], type=pa.string()),
        "x": pa.array([1.0, 2.0, 3.0, None, 5.0], type=pa.float64()),
    })
    mg = MemoryGuard(max_memory_mb=100)
    return CadwDataFrame.from_table(table, memory_guard=mg, spill_dir=None)


# ---- analyze_apply tests ----

def _fn_dropna(df):
    return df.dropna()


def _fn_unknown(df):
    return df.melt()


def _fn_assign(df):
    return df.assign(y=1)


def _fn_subscript(df):
    return df[df.x.notnull()]


def test_analyze_apply_dropna():
    ops, warns = analyze_apply(_fn_dropna)
    assert len(ops) == 1
    assert ops[0].name == "filter"
    assert warns == []


def test_analyze_apply_assign():
    ops, warns = analyze_apply(_fn_assign)
    assert any(o.name == "with_column" for o in ops)
    assert warns == []


def test_analyze_apply_unknown_melt():
    ops, warns = analyze_apply(_fn_unknown)
    assert any("melt" in w for w in warns)


def test_analyze_apply_subscript():
    ops, warns = analyze_apply(_fn_subscript)
    assert any(o.name == "filter" for o in ops)


# ---- FrameMethod('apply') tests ----

def test_frame_method_apply_is_barrier():
    fm = FrameMethod("apply", fn=lambda df: df)
    assert fm.is_barrier is True
    assert fm._streamable is False


def test_frame_method_apply_estimate_positive():
    fm = FrameMethod("apply", fn=_fn_dropna)

    class FakeDC:
        n_rows = 10000
        row_size_bytes = 16

    b = fm.estimate_state_bytes(FakeDC())
    assert b > 0


def test_frame_method_apply_unknown_fallback():
    fm = FrameMethod("apply", fn=_fn_unknown)

    class FakeDC:
        n_rows = 1000
        row_size_bytes = 16

    b = fm.estimate_state_bytes(FakeDC())
    # fallback = full * 2
    assert b == 1000 * 16 * 2


def test_frame_method_apply_to_dict_raises():
    fm = FrameMethod("apply", fn=lambda df: df)
    with pytest.raises(NotImplementedError):
        fm.to_dict()


def test_frame_method_apply_runs(small_df):
    fm = FrameMethod("apply", fn=_fn_dropna)
    fm.fit(small_df)
    out = fm.transform(small_df)
    assert out.count() == 4  # one null dropped


def test_frame_method_requires_callable_for_apply():
    with pytest.raises(TypeError):
        FrameMethod("apply", fn="not_callable")


def test_frame_method_rejects_fn_for_non_apply():
    with pytest.raises(ValueError):
        FrameMethod("dropna", fn=lambda df: df)
