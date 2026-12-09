"""5-point Step contract test passport for NaiveForecaster."""
from __future__ import annotations

import json
import numpy as np
import pyarrow as pa
import pytest

from cadw.core.memory_guard import MemoryGuard, MemoryLimitExceeded
from cadw.core.models import DataChars
from cadw.dataframe import CadwDataFrame
from cadw.dataset import Dataset
from cadw.pipeline import Pipeline
from cadw.ts.naive import NaiveForecaster


def _mk_df(y: np.ndarray, tmp_path, name: str = "ds", batch_size: int = 10) -> CadwDataFrame:
    schema = pa.schema([pa.field("y", pa.float64(), nullable=True)])
    batches = [
        pa.RecordBatch.from_arrays([pa.array(y[i : i + batch_size], type=pa.float64())], schema=schema)
        for i in range(0, len(y), batch_size)
    ]
    ds = Dataset.from_batches(schema, batches, str(tmp_path / name))
    return CadwDataFrame(ds)


def _col_to_numpy(df: CadwDataFrame, col: str) -> np.ndarray:
    parts = [b.column(col).to_numpy() for b in df._iter_filtered_batches()]
    return np.concatenate(parts) if parts else np.array([], dtype=np.float64)


def test_naive_forecaster_full_contract(tmp_path):
    y = np.arange(1.0, 31.0, dtype=np.float64)
    df_single = _mk_df(y, tmp_path, "single", batch_size=30)
    df_multi = _mk_df(y, tmp_path, "multi", batch_size=5)

    # 1. Standalone + JSON roundtrip
    step = NaiveForecaster(strategy="seasonal", period=4)
    assert step.state_bytes() == 0
    step.fit(df_multi, "y")
    sb = step.state_bytes()
    assert sb > 0

    preds_arr = step.predict(6)
    assert step.state_bytes() == sb
    np.testing.assert_array_equal(preds_arr, np.array([27.0, 28.0, 29.0, 30.0, 27.0, 28.0]))

    payload = json.loads(json.dumps(step.to_dict()))
    restored = NaiveForecaster.from_dict(payload)
    assert isinstance(restored, NaiveForecaster)
    assert restored.state_bytes() == sb
    np.testing.assert_array_equal(preds_arr, restored.predict(6))

    # 2. Pipeline + JSON serialization (to_json / from_json)
    df_hor = _mk_df(np.zeros(6, dtype=np.float64), tmp_path, "hor", batch_size=6)
    pipe = Pipeline()
    pipe.add_step("naive", NaiveForecaster(strategy="seasonal", period=4))
    pipe.fit(df_multi, target="y")
    pipe_preds = _col_to_numpy(pipe.predict(df_hor), "forecast")
    np.testing.assert_array_equal(preds_arr, pipe_preds)

    pipe_dir = tmp_path / "saved_pipe"
    pipe.to_json(pipe_dir)
    pipe_restored = Pipeline.from_json(pipe_dir)
    np.testing.assert_array_equal(
        pipe_preds, _col_to_numpy(pipe_restored.predict(df_hor), "forecast")
    )

    # 3. Multi-batch parity (batch_size=5 vs batch_size=30)
    preds_single = NaiveForecaster(strategy="seasonal", period=4).fit(df_single, "y").predict(6)
    np.testing.assert_array_equal(preds_arr, preds_single)

    # 4. MemoryGuard enforcement
    tight_mg = MemoryGuard(max_memory_mb=0.0001)
    with pytest.raises(MemoryLimitExceeded):
        NaiveForecaster(strategy="drift").fit(df_multi, "y", memory_guard=tight_mg)

    # 5. YAML card estimate_state_bytes
    orig_schema = df_multi._dataset.schema
    assert orig_schema is not None
    dc = DataChars(schema=orig_schema, n_rows=30, row_size_bytes=8)
    est = step.estimate_state_bytes(dc)
    assert isinstance(est, int) and est >= 0
