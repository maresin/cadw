"""Tests for SimpleImputer Step."""
import pytest
import pyarrow as pa
from pathlib import Path

from cadw.dataframe import CadwDataFrame
from cadw.core.memory_guard import MemoryGuard
from cadw.prep.simple_imputer import SimpleImputer


@pytest.fixture
def df_with_nulls(tmp_path):
    table = pa.table({
        "a": pa.array([1.0, None, 3.0, 5.0, None], type=pa.float64()),
        "b": pa.array([10, 20, None, 40, 50], type=pa.int64()),
        "c": pa.array(["x", None, "x", "y", "x"], type=pa.string()),
    })
    mg = MemoryGuard(max_memory_mb=100)
    return CadwDataFrame.from_table(table, memory_guard=mg, spill_dir=tmp_path)


def _col(out, name):
    return [v for b in out._iter_filtered_batches()
            for v in b.column(name).to_pylist()]


def test_simple_imputer_mean(df_with_nulls):
    imp = SimpleImputer(columns=["a"], strategy="mean")
    imp.fit(df_with_nulls)
    out = imp.transform(df_with_nulls)
    # mean of [1,3,5] = 3.0
    assert _col(out, "a") == [1.0, 3.0, 3.0, 5.0, 3.0]


def test_simple_imputer_median(df_with_nulls):
    imp = SimpleImputer(columns=["a"], strategy="median")
    imp.fit(df_with_nulls)
    out = imp.transform(df_with_nulls)
    # median of [1,3,5] = 3.0
    assert _col(out, "a") == [1.0, 3.0, 3.0, 5.0, 3.0]


def test_simple_imputer_most_frequent(df_with_nulls):
    imp = SimpleImputer(columns=["c"], strategy="most_frequent")
    imp.fit(df_with_nulls)
    out = imp.transform(df_with_nulls)
    # most frequent in [x, x, y, x] = "x"
    assert _col(out, "c") == ["x", "x", "x", "y", "x"]


def test_simple_imputer_constant(df_with_nulls):
    imp = SimpleImputer(columns=["a"], strategy="constant", fill_value=99.0)
    imp.fit(df_with_nulls)
    out = imp.transform(df_with_nulls)
    assert _col(out, "a") == [1.0, 99.0, 3.0, 5.0, 99.0]


def test_simple_imputer_columns_subset(df_with_nulls):
    imp = SimpleImputer(columns=["a"], strategy="mean")
    imp.fit(df_with_nulls)
    out = imp.transform(df_with_nulls)
    # b's null is untouched
    b_vals = _col(out, "b")
    assert None in b_vals


def test_simple_imputer_not_fitted_raises(df_with_nulls):
    imp = SimpleImputer(columns=["a"], strategy="mean")
    with pytest.raises(RuntimeError, match="not fitted"):
        imp.transform(df_with_nulls)


def test_simple_imputer_serialization(df_with_nulls):
    imp = SimpleImputer(columns=["a"], strategy="mean")
    imp.fit(df_with_nulls)
    d = imp.to_dict()
    imp2 = SimpleImputer.from_dict(d)
    out = imp2.transform(df_with_nulls)
    assert _col(out, "a") == [1.0, 3.0, 3.0, 5.0, 3.0]


def test_simple_imputer_fit_iter_mean(df_with_nulls):
    imp = SimpleImputer(columns=["a"], strategy="mean")
    imp.fit_iter(
        lambda: df_with_nulls._iter_filtered_batches(),
        df_with_nulls,
    )
    out = imp.transform(df_with_nulls)
    assert _col(out, "a") == [1.0, 3.0, 3.0, 5.0, 3.0]


def test_simple_imputer_fit_iter_median_raises(df_with_nulls):
    imp = SimpleImputer(columns=["a"], strategy="median")
    with pytest.raises(NotImplementedError, match="streaming fit"):
        imp.fit_iter(
            lambda: df_with_nulls._iter_filtered_batches(),
            df_with_nulls,
        )


def test_simple_imputer_invalid_strategy():
    with pytest.raises(ValueError, match="strategy must be"):
        SimpleImputer(strategy="bad")


def test_simple_imputer_constant_requires_fill_value():
    with pytest.raises(ValueError, match="requires fill_value"):
        SimpleImputer(strategy="constant")


def test_simple_imputer_fill_value_only_for_constant():
    with pytest.raises(ValueError, match="only for strategy='constant'"):
        SimpleImputer(strategy="mean", fill_value=1.0)
