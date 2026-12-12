"""Tests for OOC QuantileTransformer, PowerTransformer, and streaming Normalizer."""
from __future__ import annotations

import numpy as np
import pyarrow as pa

from cadw import CadwDataFrame, Pipeline
from cadw.core.memory_guard import MemoryGuard
from cadw.prep.scalers import Normalizer, PowerTransformer, QuantileTransformer

def _collect_table(df: CadwDataFrame) -> pa.Table:
    return pa.Table.from_batches(list(df._iter_filtered_batches()))

def test_quantile_and_power_transformers_roundtrip(tmp_path):
    rng = np.random.default_rng(31)
    n = 300
    x_skew = rng.exponential(scale=2.0, size=n)
    x_neg = rng.normal(-3.0, 4.0, size=n)
    df = CadwDataFrame.from_table(
        pa.table({"x_skew": pa.array(x_skew, type=pa.float64()), "x_neg": pa.array(x_neg, type=pa.float64())}),
        memory_guard=MemoryGuard(max_memory_mb=64.0),
    )

    pipe = Pipeline(memory_guard=MemoryGuard(max_memory_mb=64.0))
    pipe.add_step("qt", QuantileTransformer(["x_skew"], n_quantiles=100, output_distribution="uniform"))
    pipe.add_step("pt", PowerTransformer(["x_neg"], method="yeo-johnson", standardize=True))
    pipe.fit(df)

    pdir = tmp_path / "nl_scalers_pipe"
    pipe.to_json(pdir)
    restored = Pipeline.from_json(pdir)
    out = _collect_table(restored.transform(df))

    u = out.column("x_skew").to_numpy()
    assert float(np.min(u)) >= 0.0 and float(np.max(u)) <= 1.0
    assert abs(float(np.mean(u)) - 0.5) < 0.06

    z = out.column("x_neg").to_numpy()
    assert abs(float(np.mean(z))) < 0.1
    assert abs(float(np.std(z)) - 1.0) < 0.1

def test_row_normalizer_streaming():
    tbl = pa.table({
        "a": pa.array([3.0, 0.0], type=pa.float64()),
        "b": pa.array([4.0, 5.0], type=pa.float64()),
    })
    df = CadwDataFrame.from_table(tbl, memory_guard=MemoryGuard(max_memory_mb=64.0))
    norm2 = Normalizer(["a", "b"], norm="l2").fit(df)
    out2 = _collect_table(norm2.transform(df))
    np.testing.assert_allclose(out2.column("a").to_numpy(), [0.6, 0.0])
    np.testing.assert_allclose(out2.column("b").to_numpy(), [0.8, 1.0])
