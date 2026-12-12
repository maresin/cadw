"""Tests for streaming SelectKBest, CorrelationFilter, and SelectFromModel."""
from __future__ import annotations

import numpy as np
import pyarrow as pa

from cadw import CadwDataFrame, Pipeline
from cadw.core.memory_guard import MemoryGuard
from cadw.ml.linear import LinearRegressor
from cadw.prep import CorrelationFilter, SelectFromModel, SelectKBest

def _collect_table(df: CadwDataFrame) -> pa.Table:
    return pa.Table.from_batches(list(df._iter_filtered_batches()))

def test_select_k_best_f_regression_f_classif_and_chi2():
    rng = np.random.default_rng(7)
    n = 120
    x_strong = rng.uniform(1.0, 5.0, n)
    x_noise = rng.uniform(1.0, 5.0, n)
    y_reg = 4.0 * x_strong + rng.normal(0.0, 0.2, n)
    y_cls = (x_strong > 3.0).astype(np.int64)
    df = CadwDataFrame.from_table(
        pa.table({
            "x_strong": pa.array(x_strong, type=pa.float64()),
            "x_noise": pa.array(x_noise, type=pa.float64()),
            "y_reg": pa.array(y_reg, type=pa.float64()),
            "y_cls": pa.array(y_cls, type=pa.int64()),
        }),
        memory_guard=MemoryGuard(max_memory_mb=64.0),
    )

    skb_reg = SelectKBest(["x_strong", "x_noise"], y_col="y_reg", score_func="f_regression", k=1).fit(df, target="y_reg")
    assert skb_reg.selected_features_ == ["x_strong"]
    out_reg = _collect_table(skb_reg.transform(df))
    assert "x_strong" in out_reg.column_names and "x_noise" not in out_reg.column_names

    skb_cls = SelectKBest(["x_strong", "x_noise"], y_col="y_cls", score_func="f_classif", k=1).fit(df, target="y_cls")
    assert skb_cls.selected_features_ == ["x_strong"]

    skb_chi2 = SelectKBest(["x_strong", "x_noise"], y_col="y_cls", score_func="chi2", k=1).fit(df, target="y_cls")
    assert skb_chi2.selected_features_ == ["x_strong"]

def test_correlation_filter_and_select_from_model_pipeline(tmp_path):
    rng = np.random.default_rng(11)
    n = 100
    f0 = rng.normal(0.0, 1.0, n)
    f1 = f0 * 0.995 + rng.normal(0.0, 0.01, n)  # redundant collinear copy of f0
    f2 = rng.normal(0.0, 1.0, n)
    y = 5.0 * f0 + 0.1 * f2
    df = CadwDataFrame.from_table(
        pa.table({
            "f0": pa.array(f0, type=pa.float64()),
            "f1": pa.array(f1, type=pa.float64()),
            "f2": pa.array(f2, type=pa.float64()),
            "y": pa.array(y, type=pa.float64()),
        }),
        memory_guard=MemoryGuard(max_memory_mb=64.0),
    )

    cf = CorrelationFilter(["f0", "f1", "f2"], threshold=0.95).fit(df)
    assert cf.dropped_features_ == ["f1"]
    assert cf.selected_features_ == ["f0", "f2"]

    sfm = SelectFromModel(LinearRegressor(["f0", "f2"], y_col="y"), feature_cols=["f0", "f2"], max_features=1)
    pipe = Pipeline(memory_guard=MemoryGuard(max_memory_mb=64.0))
    pipe.add_step("corr", cf)
    pipe.add_step("sfm", sfm)
    pipe.fit(df, target="y")

    pdir = tmp_path / "sel_pipe"
    pipe.to_json(pdir)
    restored = Pipeline.from_json(pdir)
    out = _collect_table(restored.transform(df))
    assert "f0" in out.column_names and "f1" not in out.column_names and "f2" not in out.column_names

def test_rfe_and_mrmr_selector():
    from cadw.prep import MRMRSelector, RFE

    rng = np.random.default_rng(23)
    n = 120
    x0 = rng.normal(0.0, 1.0, n)
    x1 = x0 * 0.98 + rng.normal(0.0, 0.05, n)  # redundant copy of x0
    x2 = rng.normal(0.0, 1.0, n)  # orthogonal signal
    x3 = rng.normal(0.0, 1.0, n)  # pure noise
    y = 4.0 * x0 + 2.5 * x2 + rng.normal(0.0, 0.2, n)
    df = CadwDataFrame.from_table(
        pa.table({
            "x0": pa.array(x0, type=pa.float64()),
            "x1": pa.array(x1, type=pa.float64()),
            "x2": pa.array(x2, type=pa.float64()),
            "x3": pa.array(x3, type=pa.float64()),
            "y": pa.array(y, type=pa.float64()),
        }),
        memory_guard=MemoryGuard(max_memory_mb=64.0),
    )

    mrmr = MRMRSelector(["x0", "x1", "x2", "x3"], y_col="y", k=2).fit(df, target="y")
    assert len(mrmr.selected_features_) == 2 and "x2" in mrmr.selected_features_ and "x3" not in mrmr.selected_features_

    rfe = RFE(LinearRegressor(["x0", "x1", "x2", "x3"], y_col="y"), feature_cols=["x0", "x1", "x2", "x3"], y_col="y", n_features_to_select=2, step=1).fit(df, target="y")
    assert len(rfe.selected_features_) == 2
    assert "x3" not in rfe.selected_features_
