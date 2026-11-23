"""v0.9.255: ElementwiseOp — standalone + pipeline."""
import numpy as np
import pyarrow as pa
import pytest

from cadw.core.memory_guard import MemoryGuard
from cadw.dataset import Dataset
from cadw.dataframe import CadwDataFrame
from cadw.steps.elementwise import (
    ElementwiseOp, list_elementwise, register_elementwise,
    _ELEMENTWISE_REGISTRY,
)


@pytest.fixture
def df(tmp_path):
    schema = pa.schema([
        pa.field("x", pa.float64()),
        pa.field("y", pa.float64()),
        pa.field("s", pa.string()),
    ])
    b = pa.RecordBatch.from_arrays(
        [pa.array([1.0, 2.0, 3.0]),
         pa.array([-1.0, 0.0, 1.0]),
         pa.array(["a", "b", "c"])],
        schema=schema)
    ds = Dataset.from_batches(schema, iter([b]), tmp_path)
    return CadwDataFrame.from_dataset(ds, memory_guard=MemoryGuard(max_memory_mb=200))


def _collect(df, col):
    out = []
    for b in df._iter_filtered_batches():
        out.extend(b.column(col).to_pylist())
    return out


def test_registry_has_builtins():
    names = list_elementwise()
    assert "sigmoid" in names
    assert "log" in names
    assert len(names) >= 3


def test_register_custom():
    def double(x):
        import pyarrow.compute as pc
        return pc.multiply(x, pa.scalar(2.0, pa.float64()))
    register_elementwise("_test_double", double)
    assert "_test_double" in list_elementwise()
    # cleanup
    _ELEMENTWISE_REGISTRY.pop("_test_double", None)


def test_elementwise_sigmoid_standalone(df):
    op = ElementwiseOp("sigmoid", cols=["x"])
    out = op.transform(df)
    vals = _collect(out, "x")
    expected = [1/(1+np.exp(-v)) for v in [1.0, 2.0, 3.0]]
    np.testing.assert_allclose(vals, expected, rtol=1e-9)
    # passthrough y, s unchanged
    assert _collect(out, "y") == [-1.0, 0.0, 1.0]
    assert _collect(out, "s") == ["a", "b", "c"]


def test_elementwise_out_col(df):
    op = ElementwiseOp("sigmoid", cols=["x"], out_col="x_sig")
    out = op.transform(df)
    assert "x_sig" in out.columns
    assert "x" in out.columns  # original preserved
    vals = _collect(out, "x_sig")
    expected = [1/(1+np.exp(-v)) for v in [1.0, 2.0, 3.0]]
    np.testing.assert_allclose(vals, expected, rtol=1e-9)


def test_elementwise_roundtrip(df):
    op = ElementwiseOp("sigmoid", cols=["x"], out_col="x_sig")
    d = op.to_dict()
    op2 = ElementwiseOp.from_dict(d)
    v1 = _collect(op.transform(df), "x_sig")
    v2 = _collect(op2.transform(df), "x_sig")
    np.testing.assert_allclose(v1, v2, rtol=1e-9)


def test_elementwise_state_bytes_zero(df):
    op = ElementwiseOp("sigmoid", cols=["x"])
    op.fit(df)
    assert op.state_bytes() == 0
    assert not op.is_barrier
