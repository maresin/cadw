import json
import numpy as np
import pyarrow as pa
import pytest

from cadw.core.memory_guard import MemoryGuard, MemoryLimitExceeded
from cadw.core.models import DataChars
from cadw.dataframe import CadwDataFrame
from cadw.dataset import Dataset
from cadw.ml.bandits import EpsilonGreedy, ThompsonSampling, UCB1
from cadw.pipeline import Pipeline


def _mk_bandit_df(
    arms: np.ndarray,
    rewards: np.ndarray,
    tmp_path,
    name: str = "ds",
    batch_size: int = 10,
) -> CadwDataFrame:
    schema = pa.schema([
        pa.field("arm", pa.int64(), nullable=True),
        pa.field("reward", pa.float64(), nullable=True),
    ])
    batches = [
        pa.RecordBatch.from_arrays(
            [
                pa.array(arms[i:i + batch_size]),
                pa.array(rewards[i:i + batch_size]),
            ],
            schema=schema,
        )
        for i in range(0, len(arms), batch_size)
    ]
    ds = Dataset.from_batches(schema, batches, str(tmp_path / name))
    return CadwDataFrame(ds)


def _col_to_numpy(df: CadwDataFrame, col: str) -> np.ndarray:
    parts = [b.column(col).to_numpy() for b in df._iter_filtered_batches()]
    return np.concatenate(parts) if parts else np.array([], dtype=np.int64)


@pytest.mark.parametrize(
    "step_cls,extra_kwargs",
    [
        (EpsilonGreedy, {"eps0": 0.0, "decay": 1.0}),
        (UCB1, {"c": 1.0}),
        (ThompsonSampling, {}),
    ],
)
def test_bandits_step_full_contract(tmp_path, step_cls, extra_kwargs):
    # Arm 0 -> reward 0.1, Arm 1 -> reward 0.9, Arm 2 -> reward 0.2
    arms = np.repeat(np.array([0, 1, 2], dtype=np.int64), 10)
    rewards = np.concatenate([
        np.full(10, 0.1, dtype=np.float64),
        np.full(10, 0.9, dtype=np.float64),
        np.full(10, 0.2, dtype=np.float64),
    ])
    tag = step_cls.__name__
    df_single = _mk_bandit_df(arms, rewards, tmp_path, f"{tag}_single", batch_size=30)
    df_multi = _mk_bandit_df(arms, rewards, tmp_path, f"{tag}_multi", batch_size=5)

    # 1. Standalone + JSON roundtrip
    step = step_cls("arm", "reward", n_arms=3, batch_size=5, seed=42, **extra_kwargs)
    assert step.state_bytes() == 0

    step.fit(df_multi)
    sb = step.state_bytes()
    assert sb > 0
    assert step.n_arms_ == 3
    np.testing.assert_allclose(step.q_, np.array([0.1, 0.9, 0.2]), atol=1e-12)

    # 3. Multi-batch parity (batch_size=5 vs single batch)
    preds_multi = _col_to_numpy(step.predict(df_multi), "arm_pred")
    step_single = step_cls("arm", "reward", n_arms=3, seed=42, **extra_kwargs).fit(df_single)
    np.testing.assert_allclose(step.q_, step_single.q_, atol=1e-12)
    np.testing.assert_array_equal(step.n_, step_single.n_)
    assert step.state_bytes() == sb

    payload = json.loads(json.dumps(step.to_dict()))
    restored = step_cls.from_dict(payload)
    assert restored.state_bytes() == sb
    np.testing.assert_allclose(restored.q_, step.q_, atol=1e-12)
    np.testing.assert_array_equal(restored.n_, step.n_)
    assert preds_multi.shape == (30,)

    # 2. Pipeline + JSON serialization (to_json / from_json)
    pipe = Pipeline()
    pipe.add_step("bandit", step_cls("arm", None, n_arms=3, seed=42, **extra_kwargs))
    pipe.fit(df_multi, target="reward")
    pipe_preds = _col_to_numpy(pipe.predict(df_multi), "arm_pred")
    assert pipe_preds.shape == (30,)

    pipe_dir = tmp_path / f"{tag}_pipe"
    pipe.to_json(pipe_dir)
    pipe_restored = Pipeline.from_json(pipe_dir)
    restored_preds = _col_to_numpy(pipe_restored.predict(df_multi), "arm_pred")
    assert restored_preds.shape == (30,)

    # 4. MemoryGuard enforcement on Step
    tight_mg = MemoryGuard(max_memory_mb=0.0005)
    with pytest.raises(MemoryLimitExceeded):
        step_cls("arm", "reward", n_arms=500, **extra_kwargs).fit(
            df_multi, memory_guard=tight_mg
        )

    # 5. YAML card estimate_state_bytes
    schema = df_multi._dataset.schema
    assert schema is not None
    dc = DataChars(schema=schema, n_rows=30, row_size_bytes=16)
    est = step.estimate_state_bytes(dc)
    assert isinstance(est, int) and est >= 0
