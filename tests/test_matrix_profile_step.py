import json
import numpy as np
import pyarrow as pa
import pytest

from cadw.core.memory_guard import MemoryGuard, MemoryLimitExceeded
from cadw.core.models import DataChars
from cadw.dataframe import CadwDataFrame
from cadw.dataset import Dataset
from cadw.ts.matrix_profile import MatrixProfile
from cadw.pipeline import Pipeline


def _mk_mp_df(y: np.ndarray, tmp_path, name: str = "ds", batch_size: int = 12) -> CadwDataFrame:
    schema = pa.schema([pa.field("v", pa.float64(), nullable=True)])
    batches = [
        pa.RecordBatch.from_arrays([pa.array(y[i:i + batch_size])], schema=schema)
        for i in range(0, len(y), batch_size)
    ]
    ds = Dataset.from_batches(schema, batches, str(tmp_path / name))
    return CadwDataFrame(ds)


def _col_to_numpy(df: CadwDataFrame, col: str) -> np.ndarray:
    parts = [b.column(col).to_numpy() for b in df._iter_filtered_batches()]
    return np.concatenate(parts) if parts else np.array([], dtype=np.float64)


def test_matrix_profile_step_full_contract(tmp_path):
    n = 64
    t = np.linspace(0.0, 4.0 * np.pi, n)
    y = np.sin(t)
    # Вставляем резкий дискорд в конце ряда
    y[50:58] = np.array([4.0, -4.0, 4.0, -4.0, 4.0, -4.0, 4.0, -4.0])

    df_single = _mk_mp_df(y, tmp_path, "single", batch_size=n)
    df_multi = _mk_mp_df(y, tmp_path, "multi", batch_size=16)

    # 1. Standalone + JSON roundtrip
    step = MatrixProfile("v", window=8, max_samples=64, random_state=42, batch_size=16)
    assert step.state_bytes() == 0

    step.fit(df_multi)
    sb = step.state_bytes()
    assert sb > 0

    # 3. Multi-batch parity (batch_size=16 vs single batch)
    pred_multi = step.predict(df_multi)
    mp_multi = _col_to_numpy(pred_multi, "matrix_profile")
    sc_multi = _col_to_numpy(pred_multi, "discord_score")

    pred_single = (
        MatrixProfile("v", window=8, max_samples=64, random_state=42)
        .fit(df_single)
        .predict(df_single)
    )
    mp_single = _col_to_numpy(pred_single, "matrix_profile")
    np.testing.assert_allclose(mp_multi, mp_single, rtol=1e-12, atol=1e-12)
    # Внутриобучающий discord_scores() находит аномальный сегмент (исключая самосовпадение)
    disc_scores = step.discord_scores()
    assert float(disc_scores.max()) > float(np.median(disc_scores))
    assert float(sc_multi.min()) >= 0.0
    assert step.state_bytes() == sb

    payload = json.loads(json.dumps(step.to_dict()))
    restored = MatrixProfile.from_dict(payload)
    assert restored.state_bytes() == sb
    np.testing.assert_allclose(
        mp_multi, _col_to_numpy(restored.predict(df_multi), "matrix_profile")
    )

    # 2. Pipeline + JSON serialization (to_json / from_json)
    pipe = Pipeline()
    pipe.add_step(
        "mp",
        MatrixProfile(None, window=8, max_samples=64, random_state=42),
    )
    pipe.fit(df_multi, target="v")
    pipe_mp = _col_to_numpy(pipe.predict(df_multi), "matrix_profile")
    np.testing.assert_allclose(mp_multi, pipe_mp, rtol=1e-12, atol=1e-12)

    pipe_dir = tmp_path / "saved_mp_pipe"
    pipe.to_json(pipe_dir)
    pipe_restored = Pipeline.from_json(pipe_dir)
    np.testing.assert_allclose(
        pipe_mp, _col_to_numpy(pipe_restored.predict(df_multi), "matrix_profile")
    )

    # 4. MemoryGuard enforcement on Step
    tight_mg = MemoryGuard(max_memory_mb=0.0001)
    with pytest.raises(MemoryLimitExceeded):
        MatrixProfile("v", window=32, max_samples=4096).fit(df_multi, memory_guard=tight_mg)

    # 5. YAML card estimate_state_bytes
    schema = df_multi._dataset.schema
    assert schema is not None
    dc = DataChars(n_rows=n, row_size_bytes=8, schema=schema)
    est = step.estimate_state_bytes(dc)
    assert isinstance(est, int) and est >= 0
