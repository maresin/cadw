"""Tests for new methods added in v1.1 auto-wire refactor."""
import pytest
from cadw.ml.linear import LinearRegressor
from cadw.ml.pca import PCAProjector


def test_linear_resolve_none(sample_df):
    lin = LinearRegressor(y_col="y")
    assert lin._resolve_features(sample_df, target="y") == ["x1", "x2"]

def test_linear_resolve_pattern(sample_df):
    lin = LinearRegressor("x*", y_col="y")
    assert lin._resolve_features(sample_df, target="y") == ["x1", "x2"]

def test_linear_resolve_empty_pattern(sample_df):
    lin = LinearRegressor("nope*", y_col="y")
    with pytest.raises(ValueError, match="matched 0"):
        lin._resolve_features(sample_df, target="y")

def test_pca_output_schema(sample_df):
    pca = PCAProjector(["x1", "x2"], n_components=2)
    out = pca.output_schema(sample_df._dataset.schema)
    assert list(out.names) == ["y", "pc0", "pc1"]

def test_plan_batch_returns_params(sample_df):
    from cadw.core.memory_guard import MemoryGuard
    from cadw.dataframe import CadwDataFrame
    df = CadwDataFrame(sample_df._dataset,
                       memory_guard=MemoryGuard(max_memory_mb=3000/1e6,
                                                min_batch_rows=1))
    lin = LinearRegressor("x*", y_col="y")
    lin._feature_names_ = ["x1", "x2"]
    p = lin._plan_batch(df)
    assert p is not None
    assert p.batch_size > 0
