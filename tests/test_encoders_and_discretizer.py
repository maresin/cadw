"""Tests for OOC categorical encoders, KBinsDiscretizer, and PolynomialFeatures."""
from __future__ import annotations

import numpy as np
import pyarrow as pa

from cadw import CadwDataFrame, Pipeline
from cadw.core.memory_guard import MemoryGuard
from cadw.prep import (
    BinaryEncoder,
    CatBoostEncoder,
    FrequencyEncoder,
    HashingEncoder,
    KBinsDiscretizer,
    OrdinalEncoder,
    PolynomialFeatures,
    QuantileEncoder,
    TargetEncoder,
    WOEEncoder,
)

def _collect_table(df: CadwDataFrame) -> pa.Table:
    return pa.Table.from_batches(list(df._iter_filtered_batches()))

def test_target_catboost_woe_quantile_encoders():
    tbl = pa.table({
        "cat": pa.array(["A", "A", "A", "B", "B", "B"]),
        "y_bin": pa.array([1.0, 1.0, 0.0, 0.0, 0.0, 1.0], type=pa.float64()),
        "y_reg": pa.array([10.0, 12.0, 100.0, 1.0, 2.0, 3.0], type=pa.float64()),
    })
    df = CadwDataFrame.from_table(tbl, memory_guard=MemoryGuard(max_memory_mb=64.0))

    te = TargetEncoder(["cat"], y_col="y_bin", smoothing=0.0, cv=3)
    oof_df = te.fit_transform(df, target="y_bin")
    assert oof_df.count() == 6

    cbe = CatBoostEncoder(["cat"], y_col="y_bin", a=1.0)
    cb_train = _collect_table(cbe.fit_transform(df, target="y_bin")).column("cat").to_numpy()
    assert np.isclose(cb_train[0], 0.5)  # first row sees global prior 3/6 = 0.5

    woe = WOEEncoder(["cat"], y_col="y_bin", regularization=0.5).fit(df, target="y_bin")
    assert woe.iv_["cat"] > 0.0
    woe_out = _collect_table(woe.transform(df)).column("cat").to_numpy()
    assert woe_out[0] > 0.0 and woe_out[3] < 0.0

    qe = QuantileEncoder(["cat"], y_col="y_reg", quantile=0.5, m=0.0).fit(df, target="y_reg")
    qe_out = _collect_table(qe.transform(df)).column("cat").to_numpy()
    np.testing.assert_allclose(qe_out[:3], 12.0)  # median of [10, 12, 100] is 12.0 (robust to 100.0)

def test_frequency_ordinal_binary_hashing_and_pipeline_roundtrip(tmp_path):
    tbl = pa.table({
        "c": pa.array(["x", "x", "y", "z"]),
        "num": pa.array([1.0, 2.0, 3.0, 4.0], type=pa.float64()),
    })
    df = CadwDataFrame.from_table(tbl, memory_guard=MemoryGuard(max_memory_mb=64.0))

    fe = FrequencyEncoder(["c"], normalize=True).fit(df)
    np.testing.assert_allclose(_collect_table(fe.transform(df)).column("c").to_numpy(), [0.5, 0.5, 0.25, 0.25])

    oe = OrdinalEncoder(["c"], unknown_value=-1.0).fit(df)
    np.testing.assert_allclose(_collect_table(oe.transform(df)).column("c").to_numpy(), [0.0, 0.0, 1.0, 2.0])

    be = BinaryEncoder(["c"]).fit(df)
    be_tbl = _collect_table(be.transform(df))
    assert "c_bit_0" in be_tbl.column_names and "c_bit_1" in be_tbl.column_names

    he = HashingEncoder(["c"], n_components=8).fit(df)
    he_tbl = _collect_table(he.transform(df))
    assert len([col for col in he_tbl.column_names if col.startswith("hash_")]) == 8

    pipe = Pipeline(memory_guard=MemoryGuard(max_memory_mb=64.0))
    pipe.add_step("bins", KBinsDiscretizer(["num"], n_bins=2, encode="ordinal", strategy="uniform"))
    pipe.add_step("poly", PolynomialFeatures(["num"], degree=2))
    pipe.fit(df)
    pdir = tmp_path / "enc_disc_pipe"
    pipe.to_json(pdir)
    restored = Pipeline.from_json(pdir)
    out = _collect_table(restored.transform(df))
    assert "num^2" in out.column_names
    np.testing.assert_allclose(out.column("num^2").to_numpy(), [0.0, 0.0, 1.0, 1.0])
