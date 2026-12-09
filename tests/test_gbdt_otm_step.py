"""5-point Step contract test passport for GBDTForecaster and OTMThetaForecaster."""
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
from cadw.ts.gbdt_forecaster import GBDTForecaster
from cadw.ts.otm import OTMThetaForecaster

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

@pytest.mark.parametrize(
    "factory",
    [
        lambda: GBDTForecaster(mode="recursive", lags=(1, 2, 3), n_estimators=10, max_depth=2),
        lambda: OTMThetaForecaster(seasonal_period=1, n_iter=2),
    ],
    ids=["gbdt_forecaster", "otm_theta"],
)
def test_gbdt_and_otm_step_contract(tmp_path, factory):
    t = np.arange(40, dtype=np.float64)
    y = 5.0 + 0.3 * t + np.cos(t * 0.5)
    df_single = _mk_df(y, tmp_path, "single", batch_size=40)
    df_multi = _mk_df(y, tmp_path, "multi", batch_size=8)

    # 1. Standalone + JSON roundtrip
    step = factory()
    assert step.state_bytes() == 0
    step.fit(df_multi, "y")
    sb = step.state_bytes()
    assert sb > 0

    preds_arr = step.predict(4)
    assert step.state_bytes() == sb
    assert preds_arr.shape == (4,)

    payload = json.loads(json.dumps(step.to_dict()))
    restored = type(step).from_dict(payload)
    assert restored.state_bytes() > 0
    np.testing.assert_allclose(preds_arr, restored.predict(4), rtol=1e-10, atol=1e-10)

    # 2. Pipeline + JSON serialization (to_json / from_json)
    df_hor = _mk_df(np.zeros(4, dtype=np.float64), tmp_path, "hor", batch_size=4)
    pipe = Pipeline()
    pipe.add_step("fc", factory())
    pipe.fit(df_multi, target="y")
    pipe_preds = _col_to_numpy(pipe.predict(df_hor), "forecast")
    np.testing.assert_allclose(preds_arr, pipe_preds, rtol=1e-10, atol=1e-10)

    pipe_dir = tmp_path / "saved_pipe"
    pipe.to_json(pipe_dir)
    pipe_restored = Pipeline.from_json(pipe_dir)
    np.testing.assert_allclose(
        pipe_preds, _col_to_numpy(pipe_restored.predict(df_hor), "forecast"), rtol=1e-10, atol=1e-10
    )

    # 3. Multi-batch parity (batch_size=8 vs batch_size=40)
    preds_single = factory().fit(df_single, "y").predict(4)
    np.testing.assert_allclose(preds_arr, preds_single, rtol=1e-10, atol=1e-10)

    # 4. MemoryGuard enforcement
    tight_mg = MemoryGuard(max_memory_mb=0.0001)
    with pytest.raises(MemoryLimitExceeded):
        factory().fit(df_multi, "y", memory_guard=tight_mg)

    # 5. YAML card estimate_state_bytes
    orig_schema = df_multi._dataset.schema
    assert orig_schema is not None
    dc = DataChars(schema=orig_schema, n_rows=40, row_size_bytes=8)
    est = step.estimate_state_bytes(dc)
    assert isinstance(est, int) and est >= 0
