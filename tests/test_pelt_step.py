import json
import numpy as np
import pyarrow as pa
import pytest

from cadw.core.memory_guard import MemoryGuard, MemoryLimitExceeded
from cadw.core.models import DataChars
from cadw.dataframe import CadwDataFrame
from cadw.dataset import Dataset
from cadw.ml.pelt import PELT
from cadw.pipeline import Pipeline


def _mk_pelt_df(y: np.ndarray, tmp_path, name: str = "ds", batch_size: int = 12) -> CadwDataFrame:
    schema = pa.schema([pa.field("v", pa.float64(), nullable=True)])
    batches = [
        pa.RecordBatch.from_arrays(
            [pa.array(y[i:i + batch_size], type=pa.float64())],
            schema=schema,
        )
        for i in range(0, len(y), batch_size)
    ]
    ds = Dataset.from_batches(schema, batches, str(tmp_path / name))
    return CadwDataFrame(ds)


def _col_to_numpy(df: CadwDataFrame, col: str) -> np.ndarray:
    parts = [b.column(col).to_numpy() for b in df._iter_filtered_batches()]
    return np.concatenate(parts) if parts else np.array([], dtype=np.int64)


def test_pelt_step_full_contract(tmp_path):
    rng = np.random.default_rng(42)
    y = np.concatenate([
        rng.normal(0.0, 0.2, size=30),
        rng.normal(5.0, 0.2, size=30),
    ])
    n = len(y)

    df_single = _mk_pelt_df(y, tmp_path, "single", batch_size=n)
    df_multi = _mk_pelt_df(y, tmp_path, "multi", batch_size=12)

    # 1. Standalone + JSON roundtrip
    step = PELT("v", penalty=10.0, min_size=2, max_window="auto", batch_size=12)
    assert step.state_bytes() == 0

    step.fit(df_multi)
    sb = step.state_bytes()
    assert sb > 0

    # 3. Multi-batch parity (batch_size=12 vs single batch)
    cp_multi = _col_to_numpy(step.predict(df_multi), "is_changepoint")
    cp_single = _col_to_numpy(
        PELT("v", penalty=10.0, min_size=2, max_window="auto")
        .fit(df_single)
        .predict(df_single),
        "is_changepoint",
    )
    np.testing.assert_array_equal(cp_multi, cp_single)
    assert int(cp_multi.item(30)) == 1
    assert step.state_bytes() == sb

    payload = json.loads(json.dumps(step.to_dict()))
    restored = PELT.from_dict(payload)
    assert restored.state_bytes() == sb
    np.testing.assert_array_equal(
        cp_multi, _col_to_numpy(restored.predict(df_multi), "is_changepoint")
    )

    # 2. Pipeline + JSON serialization (to_json / from_json)
    pipe = Pipeline()
    pipe.add_step("pelt", PELT(None, penalty=10.0, min_size=2, max_window="auto"))
    pipe.fit(df_multi, target="v")
    pipe_cp = _col_to_numpy(pipe.predict(df_multi), "is_changepoint")
    np.testing.assert_array_equal(cp_multi, pipe_cp)

    pipe_dir = tmp_path / "saved_pelt_pipe"
    pipe.to_json(pipe_dir)
    pipe_restored = Pipeline.from_json(pipe_dir)
    np.testing.assert_array_equal(
        pipe_cp, _col_to_numpy(pipe_restored.predict(df_multi), "is_changepoint")
    )

    # 4. MemoryGuard enforcement on Step
    tight_mg = MemoryGuard(max_memory_mb=0.0001)
    with pytest.raises(MemoryLimitExceeded):
        PELT("v", penalty=10.0, min_size=50).fit(df_multi, memory_guard=tight_mg)

    # 5. YAML card estimate_state_bytes
    schema = df_multi._dataset.schema
    assert schema is not None
    dc = DataChars(n_rows=n, row_size_bytes=8, schema=schema)
    est = step.estimate_state_bytes(dc)
    assert isinstance(est, int) and est >= 0
