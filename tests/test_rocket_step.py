import json
import numpy as np
import pyarrow as pa
import pytest

from cadw.core.memory_guard import MemoryGuard, MemoryLimitExceeded
from cadw.core.models import DataChars
from cadw.dataframe import CadwDataFrame
from cadw.dataset import Dataset
from cadw.ts.rocket import ROCKET
from cadw.pipeline import Pipeline


def _mk_rocket_df(
    sids: np.ndarray,
    vals: np.ndarray,
    targets: np.ndarray,
    tmp_path,
    name: str = "ds",
    batch_size: int = 12,
) -> CadwDataFrame:
    schema = pa.schema([
        pa.field("sid", pa.int64(), nullable=True),
        pa.field("v", pa.float64(), nullable=True),
        pa.field("y", pa.int64(), nullable=True),
    ])
    batches = [
        pa.RecordBatch.from_arrays(
            [
                pa.array(sids[i:i + batch_size], type=pa.int64()),
                pa.array(vals[i:i + batch_size], type=pa.float64()),
                pa.array(targets[i:i + batch_size], type=pa.int64()),
            ],
            schema=schema,
        )
        for i in range(0, len(vals), batch_size)
    ]
    ds = Dataset.from_batches(schema, batches, str(tmp_path / name))
    return CadwDataFrame(ds)


def _col_to_numpy(df: CadwDataFrame, col: str) -> np.ndarray:
    parts = [b.column(col).to_numpy() for b in df._iter_filtered_batches()]
    return np.concatenate(parts) if parts else np.array([], dtype=np.int64)


def test_rocket_step_full_contract(tmp_path):
    rng = np.random.default_rng(42)
    n_series = 6
    series_len = 24
    sids = np.repeat(np.arange(n_series, dtype=np.int64), series_len)
    vals_list: list[np.ndarray] = []
    targets_list: list[np.ndarray] = []
    for sid in range(n_series):
        cls = sid % 2
        base = -2.0 if cls == 0 else 2.0
        vals_list.append(rng.normal(base, 0.2, size=series_len))
        targets_list.append(np.full(series_len, cls, dtype=np.int64))
    vals = np.concatenate(vals_list)
    targets = np.concatenate(targets_list)

    df_single = _mk_rocket_df(sids, vals, targets, tmp_path, "single", batch_size=len(vals))
    df_multi = _mk_rocket_df(sids, vals, targets, tmp_path, "multi", batch_size=14)

    # 1. Standalone + JSON roundtrip
    step = ROCKET("v", "y", id_col="sid", num_kernels=20, seed=42, max_dilation=8, sgd_epochs=25)
    assert step.state_bytes() == 0

    step.fit(df_multi)
    sb = step.state_bytes()
    assert sb > 0

    # 3. Multi-batch parity (batch_size=14 vs single batch)
    pred_multi = _col_to_numpy(step.predict(df_multi), "class_pred")
    pred_single = _col_to_numpy(
        ROCKET("v", "y", id_col="sid", num_kernels=20, seed=42, max_dilation=8, sgd_epochs=25)
        .fit(df_single)
        .predict(df_single),
        "class_pred",
    )
    np.testing.assert_array_equal(pred_multi, pred_single)
    np.testing.assert_array_equal(pred_multi, np.array([i % 2 for i in range(n_series)]))
    assert step.state_bytes() == sb

    payload = json.loads(json.dumps(step.to_dict()))
    restored = ROCKET.from_dict(payload)
    assert restored.state_bytes() == sb
    np.testing.assert_array_equal(
        pred_multi, _col_to_numpy(restored.predict(df_multi), "class_pred")
    )

    # 2. Pipeline + JSON serialization (to_json / from_json)
    pipe = Pipeline()
    pipe.add_step(
        "rocket",
        ROCKET("v", None, id_col="sid", num_kernels=20, seed=42, max_dilation=8, sgd_epochs=25),
    )
    pipe.fit(df_multi, target="y")
    pipe_pred = _col_to_numpy(pipe.predict(df_multi), "class_pred")
    np.testing.assert_array_equal(pred_multi, pipe_pred)

    pipe_dir = tmp_path / "saved_rocket_pipe"
    pipe.to_json(pipe_dir)
    pipe_restored = Pipeline.from_json(pipe_dir)
    np.testing.assert_array_equal(
        pipe_pred, _col_to_numpy(pipe_restored.predict(df_multi), "class_pred")
    )

    # 4. MemoryGuard enforcement on Step
    tight_mg = MemoryGuard(max_memory_mb=0.0001)
    with pytest.raises(MemoryLimitExceeded):
        ROCKET("v", "y", id_col="sid", num_kernels=1000).fit(df_multi, memory_guard=tight_mg)

    # 5. YAML card estimate_state_bytes
    schema = df_multi._dataset.schema
    assert schema is not None
    dc = DataChars(schema, len(vals), 24)
    est = step.estimate_state_bytes(dc)
    assert isinstance(est, int) and est >= 0
