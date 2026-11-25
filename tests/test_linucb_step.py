import json
import numpy as np
import pyarrow as pa
import pytest

from cadw.core.memory_guard import MemoryGuard, MemoryLimitExceeded
from cadw.core.models import DataChars
from cadw.dataframe import CadwDataFrame
from cadw.dataset import Dataset
from cadw.ml.linucb import LinUCB
from cadw.pipeline import Pipeline


def _mk_bandit_df(
    X: np.ndarray,
    arms: np.ndarray,
    rewards: np.ndarray,
    tmp_path,
    name: str = "ds",
    batch_size: int = 10,
) -> CadwDataFrame:
    schema = pa.schema([
        pa.field("x0", pa.float64(), nullable=True),
        pa.field("x1", pa.float64(), nullable=True),
        pa.field("arm", pa.int64(), nullable=True),
        pa.field("r", pa.float64(), nullable=True),
    ])
    batches = [
        pa.RecordBatch.from_arrays(
            [
                pa.array(X[i:i + batch_size, 0], type=pa.float64()),
                pa.array(X[i:i + batch_size, 1], type=pa.float64()),
                pa.array(arms[i:i + batch_size], type=pa.int64()),
                pa.array(rewards[i:i + batch_size], type=pa.float64()),
            ],
            schema=schema,
        )
        for i in range(0, len(X), batch_size)
    ]
    ds = Dataset.from_batches(schema, batches, str(tmp_path / name))
    return CadwDataFrame(ds)


def _col_to_numpy(df: CadwDataFrame, col: str) -> np.ndarray:
    parts = [b.column(col).to_numpy() for b in df._iter_filtered_batches()]
    return np.concatenate(parts) if parts else np.array([], dtype=np.float64)


def test_linucb_step_full_contract(tmp_path):
    rng = np.random.default_rng(42)
    n = 60
    X = rng.normal(0.0, 1.0, size=(n, 2))
    arms = np.arange(n, dtype=np.int64) % 3
    true_theta = np.array([
        [2.0, 0.0],
        [0.0, 2.0],
        [-2.0, -2.0],
    ], dtype=np.float64)
    rewards = np.array(
        [float(X[i] @ true_theta[arms[i]]) for i in range(n)], dtype=np.float64
    )
    cols = ["x0", "x1"]

    df_single = _mk_bandit_df(X, arms, rewards, tmp_path, "single", batch_size=n)
    df_multi = _mk_bandit_df(X, arms, rewards, tmp_path, "multi", batch_size=12)

    # 1. Standalone + JSON roundtrip
    step = LinUCB(cols, arm_col="arm", reward_col="r", alpha=0.5, l2=1.0, batch_size=12)
    assert step.state_bytes() == 0

    step.fit(df_multi)
    sb = step.state_bytes()
    assert sb > 0
    assert step.n_arms_ == 3

    # 3. Multi-batch parity (batch_size=12 vs single batch)
    pred_multi = step.predict(df_multi)
    arms_multi = _col_to_numpy(pred_multi, "arm_pred")
    scores_multi = _col_to_numpy(pred_multi, "ucb_score")

    pred_single = (
        LinUCB(cols, arm_col="arm", reward_col="r", alpha=0.5, l2=1.0)
        .fit(df_single)
        .predict(df_single)
    )
    np.testing.assert_array_equal(arms_multi, _col_to_numpy(pred_single, "arm_pred"))
    np.testing.assert_allclose(
        scores_multi, _col_to_numpy(pred_single, "ucb_score"), rtol=1e-12, atol=1e-12
    )
    assert step.state_bytes() == sb

    payload = json.loads(json.dumps(step.to_dict()))
    restored = LinUCB.from_dict(payload)
    assert restored.state_bytes() == sb
    np.testing.assert_array_equal(
        arms_multi, _col_to_numpy(restored.predict(df_multi), "arm_pred")
    )

    # 2. Pipeline + JSON serialization (to_json / from_json)
    pipe = Pipeline()
    pipe.add_step(
        "linucb",
        LinUCB(cols, arm_col="arm", reward_col=None, alpha=0.5, l2=1.0),
    )
    pipe.fit(df_multi, target="r")
    pipe_arms = _col_to_numpy(pipe.predict(df_multi), "arm_pred")
    np.testing.assert_array_equal(arms_multi, pipe_arms)

    pipe_dir = tmp_path / "saved_linucb_pipe"
    pipe.to_json(pipe_dir)
    pipe_restored = Pipeline.from_json(pipe_dir)
    np.testing.assert_array_equal(
        pipe_arms, _col_to_numpy(pipe_restored.predict(df_multi), "arm_pred")
    )

    # 4. MemoryGuard enforcement on Step
    tight_mg = MemoryGuard(max_memory_mb=0.0005)
    with pytest.raises(MemoryLimitExceeded):
        LinUCB(cols, arm_col="arm", reward_col="r", k_max_hint=100).fit(
            df_multi, memory_guard=tight_mg
        )

    # 5. YAML card estimate_state_bytes
    schema = df_multi._dataset.schema
    assert schema is not None
    dc = DataChars(n_rows=n, row_size_bytes=32, schema=schema)
    est = step.estimate_state_bytes(dc)
    assert isinstance(est, int) and est >= 0
