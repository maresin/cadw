"""5-point Step contract test passport for VARModel, BVARModel, and VECMModel."""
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
from cadw.ts.bvar import BVARModel
from cadw.ts.var import VARModel
from cadw.ts.vecm import VECMModel

def _mk_mv_df(y1: np.ndarray, y2: np.ndarray, tmp_path, name: str = "ds", batch_size: int = 10) -> CadwDataFrame:
    schema = pa.schema([
        pa.field("y1", pa.float64(), nullable=True),
        pa.field("y2", pa.float64(), nullable=True),
    ])
    batches = [
        pa.RecordBatch.from_arrays(
            [
                pa.array(y1[i : i + batch_size], type=pa.float64()),
                pa.array(y2[i : i + batch_size], type=pa.float64()),
            ],
            schema=schema,
        )
        for i in range(0, len(y1), batch_size)
    ]
    ds = Dataset.from_batches(schema, batches, str(tmp_path / name))
    return CadwDataFrame(ds)

def _extract_pipe_preds(out_df: CadwDataFrame, is_2d: bool) -> np.ndarray:
    if is_2d:
        c1 = np.concatenate([b.column("forecast_y1").to_numpy() for b in out_df._iter_filtered_batches()])
        c2 = np.concatenate([b.column("forecast_y2").to_numpy() for b in out_df._iter_filtered_batches()])
        return np.column_stack([c1, c2])
    return np.concatenate([b.column("forecast").to_numpy() for b in out_df._iter_filtered_batches()])

@pytest.mark.parametrize(
    "factory",
    [
        lambda: VARModel(p=1, columns=["y1", "y2"]),
        lambda: BVARModel(p=1, columns=["y1", "y2"]),
        lambda: VECMModel(k_ar_diff=1, coint_rank=1, columns=["y1", "y2"]),
    ],
    ids=["var", "bvar", "vecm"],
)
def test_multivariate_forecaster_step_contract(tmp_path, factory):
    t = np.arange(45, dtype=np.float64)
    y1 = 2.0 + 0.2 * t + np.sin(t * 0.3)
    y2 = 1.0 + 0.4 * t + np.cos(t * 0.3)
    df_single = _mk_mv_df(y1, y2, tmp_path, "single", batch_size=45)
    df_multi = _mk_mv_df(y1, y2, tmp_path, "multi", batch_size=9)

    # 1. Standalone + JSON roundtrip
    step = factory()
    assert step.state_bytes() == 0
    step.fit(df_multi, ["y1", "y2"])
    sb = step.state_bytes()
    assert sb > 0

    preds_arr = step.predict(4)
    assert step.state_bytes() == sb
    is_2d = preds_arr.ndim == 2
    assert preds_arr.shape == ((4, 2) if is_2d else (4,))

    payload = json.loads(json.dumps(step.to_dict()))
    restored = type(step).from_dict(payload)
    assert restored.state_bytes() > 0
    np.testing.assert_allclose(preds_arr, restored.predict(4), rtol=1e-10, atol=1e-10)

    # 2. Pipeline + JSON serialization (to_json / from_json)
    df_hor = _mk_mv_df(np.zeros(4), np.zeros(4), tmp_path, "hor", batch_size=4)
    pipe = Pipeline()
    pipe.add_step("mv", factory())
    pipe.fit(df_multi, target="y1")
    pipe_preds = _extract_pipe_preds(pipe.predict(df_hor), is_2d)
    np.testing.assert_allclose(preds_arr, pipe_preds, rtol=1e-10, atol=1e-10)

    pipe_dir = tmp_path / "saved_pipe"
    pipe.to_json(pipe_dir)
    pipe_restored = Pipeline.from_json(pipe_dir)
    np.testing.assert_allclose(
        preds_arr, _extract_pipe_preds(pipe_restored.predict(df_hor), is_2d), rtol=1e-10, atol=1e-10
    )

    # 3. Multi-batch parity (batch_size=9 vs batch_size=45)
    preds_single = factory().fit(df_single, ["y1", "y2"]).predict(4)
    np.testing.assert_allclose(preds_arr, preds_single, rtol=1e-10, atol=1e-10)

    # 4. MemoryGuard enforcement
    tight_mg = MemoryGuard(max_memory_mb=0.0001)
    with pytest.raises(MemoryLimitExceeded):
        factory().fit(df_multi, ["y1", "y2"], memory_guard=tight_mg)

    # 5. YAML card estimate_state_bytes
    orig_schema = df_multi._dataset.schema
    assert orig_schema is not None
    dc = DataChars(schema=orig_schema, n_rows=45, row_size_bytes=16)
    est = step.estimate_state_bytes(dc)
    assert isinstance(est, int) and est >= 0
