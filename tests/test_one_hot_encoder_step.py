"""OneHotEncoder step wrapper: standalone + pipeline parity."""
import tempfile
import numpy as np
import pyarrow as pa
import pytest

from cadw.core.memory_guard import MemoryGuard
from cadw.dataset import Dataset
from cadw.dataframe import CadwDataFrame
from cadw.prep.one_hot_encoder import OneHotEncoder
from cadw.pipeline import Pipeline


@pytest.fixture
def cat_df():
    # 3 categories red/green/blue, 20 rows
    colors = ["red", "green", "blue"] * 6 + ["red", "green"]
    xs = np.arange(20, dtype=np.float64)
    y = np.where([c == "red" for c in colors], 1.0, 0.0)
    b = pa.RecordBatch.from_arrays(
        [pa.array(colors), pa.array(xs), pa.array(y)],
        names=["color", "x", "y"])
    def _it(): yield b
    ds = Dataset.from_batches(b.schema, _it(), tempfile.mkdtemp())
    return CadwDataFrame(ds,
        memory_guard=MemoryGuard(max_memory_mb=10, min_batch_rows=1))


def test_ohe_fit_transform_standalone(cat_df):
    ohe = OneHotEncoder(["color"])
    ohe.fit(cat_df)
    out = ohe.transform(cat_df)
    names = list(out._columns)
    print(f"[standalone] out cols={names}")
    assert "color_red" in names
    assert "color_green" in names
    assert "color_blue" in names
    assert "color__unknown" in names
    assert "color" not in names  # drop_original
    assert "x" in names  # passthrough
    assert out.count() == 20


def test_ohe_output_schema(cat_df):
    ohe = OneHotEncoder(["color"])
    ohe.fit(cat_df)
    schema = ohe.output_schema(cat_df._dataset.schema)
    print(f"[schema] {schema.names}")
    assert "color_red" in schema.names
    assert "color" not in schema.names


def test_ohe_estimate_output_cardinality(cat_df):
    ohe = OneHotEncoder(["color"])
    ohe.fit(cat_df)
    # 3 known + 1 unknown = 4
    assert ohe.estimate_output_cardinality() == 4
    assert ohe.cardinality_columns() == ["color"]


def test_ohe_standalone_equals_pipeline(cat_df):
    # Standalone
    ohe_s = OneHotEncoder(["color"])
    ohe_s.fit(cat_df)
    out_s = ohe_s.transform(cat_df)

    # Pipeline
    p = Pipeline(memory_guard=cat_df._memory_guard)
    p.add_step("ohe", OneHotEncoder(["color"]))
    p.fit(cat_df)
    out_p = p.transform(cat_df)

    print(f"[eq] standalone cols={list(out_s._columns)}")
    print(f"[eq] pipeline   cols={list(out_p._columns)}")
    assert list(out_s._columns) == list(out_p._columns)
    for c in out_s._columns:
        np.testing.assert_array_equal(
            out_s[c].to_numpy(), out_p[c].to_numpy(),
            err_msg=f"col {c}")


def test_ohe_save_load(cat_df):
    ohe = OneHotEncoder(["color"])
    ohe.fit(cat_df)
    out1 = ohe.transform(cat_df)

    ohe2 = OneHotEncoder.from_dict(ohe.to_dict())
    out2 = ohe2.transform(cat_df)

    assert list(out1._columns) == list(out2._columns)
    for c in out1._columns:
        np.testing.assert_array_equal(out1[c].to_numpy(),
                                      out2[c].to_numpy())


def test_ohe_registered():
    from cadw.pipeline import list_step_types
    assert "OneHotEncoder" in list_step_types()



def test_ohe_drop_first(cat_df):
    """drop_first=True drops one reference category per column."""
    ohe = OneHotEncoder(["color"], drop_first=True)
    ohe.fit(cat_df)
    out = ohe.transform(cat_df)
    names = list(out._columns)
    print(f"[drop_first] out cols={names}")

    # 3 known cats - 1 dropped = 2 indicators + 1 unknown
    n_color_ind = sum(1 for c in names
                      if c.startswith("color_") and c != "color__unknown")
    assert n_color_ind == 2, f"expected 2, got {n_color_ind} in {names}"
    assert "color__unknown" in names
    # Reference category (smallest: 'blue') dropped
    assert "color_blue" not in names


def test_ohe_drop_first_roundtrip(cat_df):
    ohe = OneHotEncoder(["color"], drop_first=True)
    ohe.fit(cat_df)
    ohe2 = OneHotEncoder.from_dict(ohe.to_dict())
    assert ohe2._drop_first is True
    out1 = ohe.transform(cat_df)
    out2 = ohe2.transform(cat_df)
    assert list(out1._columns) == list(out2._columns)


def test_scalers_are_steps():
    """Unification: scalers now inherit steps.base.Step."""
    from cadw.prep.scalers import (StandardScaler, MinMaxScaler,
                              MaxAbsScaler, RobustScaler)
    from cadw.steps.base import Step
    for c in (StandardScaler, MinMaxScaler, MaxAbsScaler, RobustScaler):
        assert issubclass(c, Step), c.__name__
