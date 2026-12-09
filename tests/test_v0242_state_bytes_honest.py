"""v0.9.242: state_bytes() honest (>= actual*0.9, <= actual*3)."""
import sys, numpy as np, pyarrow as pa, pytest
from cadw.core.memory_guard import MemoryGuard
from cadw.dataset import Dataset
from cadw.dataframe import CadwDataFrame
from cadw.prep.scalers import StandardScaler, MinMaxScaler, MaxAbsScaler, RobustScaler


def _actual(obj, seen=None):
    if seen is None: seen = set()
    if id(obj) in seen: return 0
    seen.add(id(obj))
    if isinstance(obj, dict):
        return sys.getsizeof(obj) + sum(sys.getsizeof(k) + _actual(v, seen)
                                        for k, v in obj.items())
    if isinstance(obj, (list, tuple)):
        return sys.getsizeof(obj) + sum(_actual(v, seen) for v in obj)
    if isinstance(obj, np.ndarray):
        return obj.nbytes
    return sys.getsizeof(obj)


@pytest.fixture
def df(tmp_path):
    rng = np.random.default_rng(0)
    schema = pa.schema([pa.field(f"x{i}", pa.float64()) for i in range(10)])
    arrs = [pa.array(rng.normal(size=100)) for _ in range(10)]
    b = pa.RecordBatch.from_arrays(arrs, schema=schema)
    ds = Dataset.from_batches(schema, iter([b]), tmp_path)
    return CadwDataFrame.from_dataset(ds, memory_guard=MemoryGuard(max_memory_mb=200))


@pytest.mark.parametrize("cls,attrs", [
    (StandardScaler, ("_mean", "_std")),
    (MinMaxScaler,   ("_min", "_max", "_scale", "_min_adj")),
    (MaxAbsScaler,   ("_max_abs",)),
    (RobustScaler,   ("_median", "_iqr")),
])
def test_state_bytes_close_to_actual(cls, attrs, df):
    s = cls(); s.fit(df)
    reported = s.state_bytes()
    actual = sum(_actual(getattr(s, a)) for a in attrs)
    ratio = reported / actual
    print(f"  {cls.__name__}: reported={reported} actual={actual} ratio={ratio:.2f}")
    # honest: within 20% of actual (not 1/12th as before)
    assert 0.9 <= ratio <= 1.1, (
        f"{cls.__name__}: state_bytes {reported} vs actual {actual} "
        f"(ratio {ratio:.2f}); expected 0.9-1.1"
    )
