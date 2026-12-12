"""Tests for OOC SMOTE and streaming WeightedSample."""
from __future__ import annotations

import numpy as np
import pyarrow as pa

from cadw import CadwDataFrame, Pipeline
from cadw.core.memory_guard import MemoryGuard
from cadw.prep import SMOTE, WeightedSample

def _collect_table(df: CadwDataFrame) -> pa.Table:
    return pa.Table.from_batches(list(df._iter_filtered_batches()))

def test_smote_balances_minority_class():
    rng = np.random.default_rng(17)
    n_maj, n_min = 80, 20
    x0 = np.concatenate([rng.normal(0.0, 0.5, n_maj), rng.normal(4.0, 0.5, n_min)])
    x1 = np.concatenate([rng.normal(0.0, 0.5, n_maj), rng.normal(4.0, 0.5, n_min)])
    y = np.array([0] * n_maj + [1] * n_min, dtype=np.int64)
    df = CadwDataFrame.from_table(
        pa.table({"x0": pa.array(x0, type=pa.float64()), "x1": pa.array(x1, type=pa.float64()), "y": pa.array(y, type=pa.int64())}),
        memory_guard=MemoryGuard(max_memory_mb=64.0),
    )

    sm = SMOTE(["x0", "x1"], y_col="y", k_neighbors=3, sampling_strategy=1.0, random_state=42)
    out = _collect_table(sm.fit_resample(df))
    ys = out.column("y").to_numpy()
    assert int(np.sum(ys == 0)) == 80
    assert int(np.sum(ys == 1)) == 80

def test_weighted_sample_streaming_and_pipeline_roundtrip(tmp_path):
    tbl = pa.table({
        "x": pa.array([1.0, 2.0, 3.0, 4.0], type=pa.float64()),
        "w": pa.array([0.0, 0.0, 10.0, 10.0], type=pa.float64()),
    })
    df = CadwDataFrame.from_table(tbl, memory_guard=MemoryGuard(max_memory_mb=64.0))
    pipe = Pipeline(memory_guard=MemoryGuard(max_memory_mb=64.0))
    pipe.add_step("ws", WeightedSample("w", frac=1.0, replace=False, random_state=7))
    pipe.fit(df)

    pdir = tmp_path / "ws_pipe"
    pipe.to_json(pdir)
    restored = Pipeline.from_json(pdir)
    out = _collect_table(restored.transform(df))
    xs = out.column("x").to_numpy()
    assert len(xs) >= 1
    assert np.all(xs >= 3.0)

def test_random_under_sampler_and_smotenc():
    from cadw.prep import RandomUnderSampler, SMOTENC

    rng = np.random.default_rng(31)
    n_maj, n_min = 80, 20
    x = np.concatenate([rng.normal(0.0, 0.5, n_maj), rng.normal(3.0, 0.5, n_min)])
    cat = ["maj_cat"] * n_maj + ["min_cat"] * n_min
    y = np.array([0] * n_maj + [1] * n_min, dtype=np.int64)
    df = CadwDataFrame.from_table(
        pa.table({"x": pa.array(x, type=pa.float64()), "cat": pa.array(cat), "y": pa.array(y, type=pa.int64())}),
        memory_guard=MemoryGuard(max_memory_mb=64.0),
    )

    rus = RandomUnderSampler(y_col="y", sampling_strategy=1.0, random_state=42).fit(df, target="y")
    rus_out = _collect_table(rus.transform(df)).column("y").to_numpy()
    assert abs(int(np.sum(rus_out == 0)) - int(np.sum(rus_out == 1))) <= 12

    snc = SMOTENC(["x"], ["cat"], y_col="y", k_neighbors=3, sampling_strategy=1.0, random_state=42)
    snc_out = _collect_table(snc.fit_resample(df, target="y"))
    ys = snc_out.column("y").to_numpy()
    assert int(np.sum(ys == 0)) == 80 and int(np.sum(ys == 1)) == 80
    syn_cats = snc_out.column("cat").to_pylist()[100:]
    assert all(c == "min_cat" for c in syn_cats)
