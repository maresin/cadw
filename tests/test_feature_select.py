"""FeatureSelect — spec forms + edge cases."""
import pytest
import pyarrow as pa
from cadw.dataset import Dataset
from cadw.dataframe import CadwDataFrame
from cadw.core.memory_guard import MemoryGuard
from cadw.steps.feature_select import FeatureSelect


def _df(n=5):
    b = pa.RecordBatch.from_arrays([
        pa.array(range(n), type=pa.float64()),
        pa.array([10+i for i in range(n)], type=pa.float64()),
        pa.array([100+i for i in range(n)], type=pa.float64()),
    ], names=["x1", "x2", "y"])
    def _iter(): yield b
    import tempfile
    ds = Dataset.from_batches(b.schema, _iter(), tempfile.mkdtemp())
    return CadwDataFrame(ds, memory_guard=MemoryGuard(max_memory_mb=10))


def test_select_by_pattern():
    s = FeatureSelect("x*"); s.fit(_df())
    assert s._resolved_ == ["x1", "x2"]


def test_select_by_name_and_index():
    s = FeatureSelect(["x1", 1]); s.fit(_df())
    assert s._resolved_ == ["x1", "x2"]


def test_select_preserves_target():
    s = FeatureSelect("x*"); s.fit(_df(), target="y")
    assert "y" in s._resolved_


def test_select_empty_pattern_raises():
    s = FeatureSelect("nope*")
    with pytest.raises(ValueError, match="matched 0 columns"):
        s.fit(_df())


def test_select_index_oob_raises():
    s = FeatureSelect([10])
    with pytest.raises(IndexError, match="out of range"):
        s.fit(_df())


def test_select_missing_in_transform():
    s = FeatureSelect(["x1"]); s.fit(_df())
    df2 = _df()
    df2 = df2[["x2", "y"]]
    with pytest.raises(RuntimeError, match="missing input columns"):
        s.transform(df2)


def test_select_from_dict_roundtrip():
    s = FeatureSelect("x*"); s.fit(_df(), target="y")
    s2 = FeatureSelect.from_dict(s.to_dict())
    assert s2._resolved_ == s._resolved_
    assert s2._target_ == s._target_
