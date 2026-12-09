import json
import numpy as np
import pyarrow as pa
import pytest

from cadw.core.memory_guard import MemoryGuard, MemoryLimitExceeded
from cadw.core.models import DataChars
from cadw.dataframe import CadwDataFrame
from cadw.dataset import Dataset
from cadw.prep.stratified_split import StratifiedSplit
from cadw.pipeline import Pipeline


def _mk_ss_df(
    X: np.ndarray,
    y: np.ndarray,
    tmp_path,
    name: str = "ds",
    batch_size: int = 8,
) -> CadwDataFrame:
    schema = pa.schema([
        pa.field("x0", pa.float64(), nullable=True),
        pa.field("y", pa.int64(), nullable=True),
    ])
    batches = [
        pa.RecordBatch.from_arrays(
            [
                pa.array(X[i:i + batch_size], type=pa.float64()),
                pa.array(y[i:i + batch_size], type=pa.int64()),
            ],
            schema=schema,
        )
        for i in range(0, len(y), batch_size)
    ]
    ds = Dataset.from_batches(schema, batches, str(tmp_path / name))
    return CadwDataFrame(ds)


def _col_to_numpy(df: CadwDataFrame, col: str) -> np.ndarray:
    parts = [b.column(col).to_numpy() for b in df._iter_filtered_batches()]
    return np.concatenate(parts) if parts else np.array([], dtype=np.int64)


def test_stratified_split_step_full_contract(tmp_path):
    rng = np.random.default_rng(42)
    n = 40
    X = rng.normal(0.0, 1.0, size=n)
    y = np.array([0, 1] * 20, dtype=np.int64)

    df_single = _mk_ss_df(X, y, tmp_path, "single", batch_size=n)
    df_multi = _mk_ss_df(X, y, tmp_path, "multi", batch_size=8)

    # 1. Standalone + JSON roundtrip
    step = StratifiedSplit("y", n_splits=4, seed=42, batch_size=8)
    assert step.state_bytes() == 0

    step.fit(df_multi)
    sb = step.state_bytes()
    assert sb > 0

    # 3. Multi-batch parity (batch_size=8 vs single batch) + стратификация
    folds_multi = _col_to_numpy(step.transform(df_multi), "fold")
    folds_single = _col_to_numpy(
        StratifiedSplit("y", n_splits=4, seed=42).fit(df_single).transform(df_single),
        "fold",
    )
    np.testing.assert_array_equal(folds_multi, folds_single)
    np.testing.assert_array_equal(folds_multi, step.transform_numpy(y))
    for f in range(4):
        assert int((folds_multi == f).sum()) == 10
        assert int(((folds_multi == f) & (y == 1)).sum()) == 5
    assert step.state_bytes() == sb

    payload = json.loads(json.dumps(step.to_dict()))
    restored = StratifiedSplit.from_dict(payload)
    assert restored.state_bytes() == sb
    np.testing.assert_array_equal(
        folds_multi, _col_to_numpy(restored.transform(df_multi), "fold")
    )

    # 2. Pipeline + JSON serialization (to_json / from_json)
    pipe = Pipeline()
    pipe.add_step("ss", StratifiedSplit(None, n_splits=4, seed=42))
    pipe.fit(df_multi, target="y")
    pipe_folds = _col_to_numpy(pipe.transform(df_multi), "fold")
    np.testing.assert_array_equal(folds_multi, pipe_folds)

    pipe_dir = tmp_path / "saved_ss_pipe"
    pipe.to_json(pipe_dir)
    pipe_restored = Pipeline.from_json(pipe_dir)
    np.testing.assert_array_equal(
        pipe_folds, _col_to_numpy(pipe_restored.transform(df_multi), "fold")
    )

    # 4. MemoryGuard enforcement on Step
    tight_mg = MemoryGuard(max_memory_mb=0.0001)
    with pytest.raises(MemoryLimitExceeded):
        StratifiedSplit("y", n_splits=4).fit(df_multi, memory_guard=tight_mg)

    # 5. YAML card estimate_state_bytes
    schema = df_multi._dataset.schema
    assert schema is not None
    dc = DataChars(schema, n, 16)
    est = step.estimate_state_bytes(dc)
    assert isinstance(est, int) and est >= 0
