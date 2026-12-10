"""5-point Step contract test passport for CADWBoost and CADWBoostForecaster."""
from __future__ import annotations

import json
import numpy as np
import pyarrow as pa
import pytest

from cadw.core.memory_guard import MemoryGuard, MemoryLimitExceeded
from cadw.core.models import DataChars
from cadw.dataframe import CadwDataFrame
from cadw.dataset import Dataset
from cadw.ml._cadwboost.model import CADWBoost
from cadw.pipeline import Pipeline
from cadw.ts.cadwboost_forecaster import CADWBoostForecaster


def _mk_tab_df(X: np.ndarray, y: np.ndarray, tmp_path, name: str = "tab", batch_size: int = 10) -> CadwDataFrame:
    schema = pa.schema([
        pa.field("x0", pa.float64(), nullable=True),
        pa.field("x1", pa.float64(), nullable=True),
        pa.field("y", pa.float64(), nullable=True),
    ])
    batches = [
        pa.RecordBatch.from_arrays(
            [
                pa.array(X[i : i + batch_size, 0], type=pa.float64()),
                pa.array(X[i : i + batch_size, 1], type=pa.float64()),
                pa.array(y[i : i + batch_size], type=pa.float64()),
            ],
            schema=schema,
        )
        for i in range(0, len(y), batch_size)
    ]
    ds = Dataset.from_batches(schema, batches, str(tmp_path / name))
    return CadwDataFrame(ds)


def _mk_ts_df(y: np.ndarray, tmp_path, name: str = "ts", batch_size: int = 10) -> CadwDataFrame:
    schema = pa.schema([pa.field("y", pa.float64(), nullable=True)])
    batches = [
        pa.RecordBatch.from_arrays([pa.array(y[i : i + batch_size], type=pa.float64())], schema=schema)
        for i in range(0, len(y), batch_size)
    ]
    ds = Dataset.from_batches(schema, batches, str(tmp_path / name))
    return CadwDataFrame(ds)


def test_cadwboost_tabular_step_contract(tmp_path):
    rng = np.random.default_rng(42)
    X = rng.normal(size=(40, 2))
    y = 2.5 * X[:, 0] - 1.5 * X[:, 1] + 0.1
    df_multi = _mk_tab_df(X, y, tmp_path, "tab_multi", batch_size=10)

    step = CADWBoost(n_estimators=15, max_depth=3, random_state=0)
    assert step.state_bytes() == 0
    step.fit(df_multi, target="y")
    sb = step.state_bytes()
    assert sb > 0

    preds_np = step.predict(X)
    payload = json.loads(json.dumps(step.to_dict()))
    restored = CADWBoost.from_dict(payload)
    assert restored.state_bytes() == sb
    np.testing.assert_allclose(preds_np, restored.predict(X), rtol=1e-10, atol=1e-10)

    pipe = Pipeline()
    pipe.add_step("cb", CADWBoost(n_estimators=15, max_depth=3, random_state=0))
    pipe.fit(df_multi, target="y")
    out_df = pipe.predict(df_multi)
    pipe_preds = np.concatenate([b.column("prediction").to_numpy() for b in out_df._iter_filtered_batches()])
    np.testing.assert_allclose(preds_np, pipe_preds, rtol=1e-10, atol=1e-10)

    pipe_dir = tmp_path / "saved_cb_pipe"
    pipe.to_json(pipe_dir)
    pipe_restored = Pipeline.from_json(pipe_dir)
    out_df2 = pipe_restored.predict(df_multi)
    pipe_preds2 = np.concatenate([b.column("prediction").to_numpy() for b in out_df2._iter_filtered_batches()])
    np.testing.assert_allclose(preds_np, pipe_preds2, rtol=1e-10, atol=1e-10)


def test_cadwboost_forecaster_step_contract(tmp_path):
    t = np.arange(40, dtype=np.float64)
    y = 5.0 + 0.25 * t + np.sin(t * 0.5)
    df_single = _mk_ts_df(y, tmp_path, "ts_single", batch_size=40)
    df_multi = _mk_ts_df(y, tmp_path, "ts_multi", batch_size=8)

    step = CADWBoostForecaster(lags=(1, 2, 3), mode="recursive", n_estimators=15, max_depth=3, random_state=0)
    assert step.state_bytes() == 0
    step.fit(df_multi, "y")
    sb = step.state_bytes()
    assert sb > 0

    preds_arr = step.predict(4)
    assert step.state_bytes() == sb
    assert preds_arr.shape == (4,)

    payload = json.loads(json.dumps(step.to_dict()))
    restored = CADWBoostForecaster.from_dict(payload)
    assert restored.state_bytes() == sb
    np.testing.assert_allclose(preds_arr, restored.predict(4), rtol=1e-10, atol=1e-10)

    df_hor = _mk_ts_df(np.zeros(4, dtype=np.float64), tmp_path, "hor", batch_size=4)
    pipe = Pipeline()
    pipe.add_step("cbf", CADWBoostForecaster(lags=(1, 2, 3), mode="recursive", n_estimators=15, max_depth=3, random_state=0))
    pipe.fit(df_multi, target="y")
    pipe_preds = np.concatenate([b.column("forecast").to_numpy() for b in pipe.predict(df_hor)._iter_filtered_batches()])
    np.testing.assert_allclose(preds_arr, pipe_preds, rtol=1e-10, atol=1e-10)

    pipe_dir = tmp_path / "saved_cbf_pipe"
    pipe.to_json(pipe_dir)
    pipe_restored = Pipeline.from_json(pipe_dir)
    pipe_preds2 = np.concatenate([b.column("forecast").to_numpy() for b in pipe_restored.predict(df_hor)._iter_filtered_batches()])
    np.testing.assert_allclose(preds_arr, pipe_preds2, rtol=1e-10, atol=1e-10)

    preds_single = CADWBoostForecaster(lags=(1, 2, 3), mode="recursive", n_estimators=15, max_depth=3, random_state=0).fit(df_single, "y").predict(4)
    np.testing.assert_allclose(preds_arr, preds_single, rtol=1e-10, atol=1e-10)

    tight_mg = MemoryGuard(max_memory_mb=0.0001)
    with pytest.raises(MemoryLimitExceeded):
        CADWBoostForecaster(lags=(1, 2, 3), n_estimators=15).fit(df_multi, "y", memory_guard=tight_mg)

    orig_schema = df_multi._dataset.schema
    assert orig_schema is not None
    dc = DataChars(schema=orig_schema, n_rows=40, row_size_bytes=8)
    est = step.estimate_state_bytes(dc)
    assert isinstance(est, int) and est >= 0
