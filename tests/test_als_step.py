import json
import numpy as np
import pyarrow as pa
import pytest

from cadw.core.memory_guard import MemoryGuard, MemoryLimitExceeded
from cadw.core.models import DataChars
from cadw.dataframe import CadwDataFrame
from cadw.dataset import Dataset
from cadw.ml.als import ALS
from cadw.pipeline import Pipeline


def _mk_interactions_df(
    users: np.ndarray,
    items: np.ndarray,
    weights: np.ndarray,
    tmp_path,
    name: str = "ds",
    batch_size: int = 10,
) -> CadwDataFrame:
    schema = pa.schema([
        pa.field("u", pa.int64(), nullable=True),
        pa.field("i", pa.int64(), nullable=True),
        pa.field("w", pa.float64(), nullable=True),
    ])
    batches = [
        pa.RecordBatch.from_arrays(
            [
                pa.array(users[idx:idx + batch_size]),
                pa.array(items[idx:idx + batch_size]),
                pa.array(weights[idx:idx + batch_size]),
            ],
            schema=schema,
        )
        for idx in range(0, len(users), batch_size)
    ]
    ds = Dataset.from_batches(schema, batches, str(tmp_path / name))
    return CadwDataFrame(ds)


def _col_to_numpy(df: CadwDataFrame, col: str) -> np.ndarray:
    parts = [b.column(col).to_numpy() for b in df._iter_filtered_batches()]
    return np.concatenate(parts) if parts else np.array([], dtype=np.float64)


def test_als_step_full_contract(tmp_path):
    users = np.array([0, 0, 1, 1, 2, 2, 0, 1, 2, 0, 1, 2], dtype=np.int64)
    items = np.array([10, 11, 10, 12, 11, 12, 10, 12, 11, 11, 10, 12], dtype=np.int64)
    weights = np.ones(len(users), dtype=np.float64)

    df_single = _mk_interactions_df(users, items, weights, tmp_path, "single", batch_size=len(users))
    df_multi = _mk_interactions_df(users, items, weights, tmp_path, "multi", batch_size=3)

    # 1. Standalone + JSON roundtrip + Pattern C predict_numpy
    step = ALS("u", "i", weight_col="w", n_factors=4, n_iter=3, seed=42, batch_size=3)
    assert step.state_bytes() == 0

    step.fit(df_multi)
    sb = step.state_bytes()
    assert sb > 0

    # Pattern C: predict_numpy == ALSModel.predict
    pairs = np.array([[0, 10], [1, 12], [999, 10]], dtype=np.int64)
    np_preds = step.predict_numpy(pairs)
    np.testing.assert_allclose(np_preds, step.model_.predict(pairs))
    assert np.isfinite(np_preds[0]) and np.isfinite(np_preds[1])
    assert np_preds[2] == -np.inf

    # 3. Multi-batch parity (batch_size=3 vs single batch)
    preds_multi = _col_to_numpy(step.predict(df_multi), "score_pred")
    preds_single = _col_to_numpy(
        ALS("u", "i", weight_col="w", n_factors=4, n_iter=3, seed=42).fit(df_single).predict(df_single),
        "score_pred",
    )
    np.testing.assert_allclose(preds_multi, preds_single, rtol=1e-10, atol=1e-10)
    assert step.state_bytes() == sb

    payload = json.loads(json.dumps(step.to_dict()))
    restored = ALS.from_dict(payload)
    assert restored.state_bytes() == sb
    np.testing.assert_allclose(
        preds_multi, _col_to_numpy(restored.predict(df_multi), "score_pred")
    )

    # 2. Pipeline + JSON serialization (to_json / from_json)
    pipe = Pipeline()
    pipe.add_step("als", ALS("u", "i", n_factors=4, n_iter=3, seed=42))
    pipe.fit(df_multi, target="w")
    pipe_preds = _col_to_numpy(pipe.predict(df_multi), "score_pred")
    np.testing.assert_allclose(preds_multi, pipe_preds, rtol=1e-10, atol=1e-10)

    pipe_dir = tmp_path / "saved_als_pipe"
    pipe.to_json(pipe_dir)
    pipe_restored = Pipeline.from_json(pipe_dir)
    np.testing.assert_allclose(
        pipe_preds, _col_to_numpy(pipe_restored.predict(df_multi), "score_pred")
    )

    # 4. MemoryGuard enforcement on Step
    tight_mg = MemoryGuard(max_memory_mb=0.001)
    with pytest.raises(MemoryLimitExceeded):
        ALS("u", "i", n_factors=128, n_iter=2).fit(df_multi, memory_guard=tight_mg)

    # 5. YAML card estimate_state_bytes
    dc = DataChars(schema=df_multi._dataset.schema, n_rows=len(users), row_size_bytes=24)
    est = step.estimate_state_bytes(dc)
    assert isinstance(est, int) and est > 0
