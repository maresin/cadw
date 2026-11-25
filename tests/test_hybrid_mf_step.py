import json
import numpy as np
import pyarrow as pa
import pytest

from cadw.core.memory_guard import MemoryGuard, MemoryLimitExceeded
from cadw.core.models import DataChars
from cadw.dataframe import CadwDataFrame
from cadw.dataset import Dataset
from cadw.ml.hybrid_mf import HybridMF
from cadw.pipeline import Pipeline


def _mk_hybrid_df(tmp_path, name: str = "ds", batch_size: int = 10) -> CadwDataFrame:
    rng = np.random.default_rng(42)
    n_users, n_items = 6, 8
    item_c0 = np.linspace(-1.0, 1.0, n_items)
    item_c1 = np.cos(np.linspace(0.0, np.pi, n_items))

    rows_u: list[int] = []
    rows_i: list[int] = []
    rows_c0: list[float] = []
    rows_c1: list[float] = []
    for _ in range(40):
        u = int(rng.integers(0, n_users))
        it = int(rng.integers(0, n_items))
        rows_u.append(u)
        rows_i.append(it)
        rows_c0.append(float(item_c0[it]))
        rows_c1.append(float(item_c1[it]))

    schema = pa.schema([
        pa.field("u", pa.int64(), nullable=True),
        pa.field("i", pa.int64(), nullable=True),
        pa.field("c0", pa.float64(), nullable=True),
        pa.field("c1", pa.float64(), nullable=True),
    ])
    batches = [
        pa.RecordBatch.from_arrays(
            [
                pa.array(rows_u[k:k + batch_size], type=pa.int64()),
                pa.array(rows_i[k:k + batch_size], type=pa.int64()),
                pa.array(rows_c0[k:k + batch_size], type=pa.float64()),
                pa.array(rows_c1[k:k + batch_size], type=pa.float64()),
            ],
            schema=schema,
        )
        for k in range(0, len(rows_u), batch_size)
    ]
    ds = Dataset.from_batches(schema, batches, str(tmp_path / name))
    return CadwDataFrame(ds)


def _col_to_numpy(df: CadwDataFrame, col: str) -> np.ndarray:
    parts = [b.column(col).to_numpy() for b in df._iter_filtered_batches()]
    return np.concatenate(parts) if parts else np.array([], dtype=np.float64)


def test_hybrid_mf_step_full_contract(tmp_path):
    df_single = _mk_hybrid_df(tmp_path, "single", batch_size=40)
    df_multi = _mk_hybrid_df(tmp_path, "multi", batch_size=8)

    # 1. Standalone + JSON roundtrip
    step = HybridMF("u", "i", ["c0", "c1"], n_factors=4, n_iter=4, seed=42, batch_size=8)
    assert step.state_bytes() == 0

    step.fit(df_multi)
    sb = step.state_bytes()
    assert sb > 0

    # 3. Multi-batch parity (batch_size=8 vs single batch)
    scores_multi = _col_to_numpy(step.predict(df_multi), "score")
    scores_single = _col_to_numpy(
        HybridMF("u", "i", ["c0", "c1"], n_factors=4, n_iter=4, seed=42)
        .fit(df_single)
        .predict(df_single),
        "score",
    )
    np.testing.assert_allclose(scores_multi, scores_single, rtol=1e-10, atol=1e-10)
    assert step.state_bytes() == sb

    payload = json.loads(json.dumps(step.to_dict()))
    restored = HybridMF.from_dict(payload)
    assert restored.state_bytes() == sb
    np.testing.assert_allclose(
        scores_multi, _col_to_numpy(restored.predict(df_multi), "score")
    )

    # 2. Pipeline + JSON serialization (to_json / from_json)
    pipe = Pipeline()
    pipe.add_step("hmf", HybridMF("u", "i", ["c0", "c1"], n_factors=4, n_iter=4, seed=42))
    pipe.fit(df_multi, target="i")
    pipe_scores = _col_to_numpy(pipe.predict(df_multi), "score")
    np.testing.assert_allclose(scores_multi, pipe_scores, rtol=1e-10, atol=1e-10)

    pipe_dir = tmp_path / "saved_hmf_pipe"
    pipe.to_json(pipe_dir)
    pipe_restored = Pipeline.from_json(pipe_dir)
    np.testing.assert_allclose(
        pipe_scores, _col_to_numpy(pipe_restored.predict(df_multi), "score")
    )

    # 4. MemoryGuard enforcement on Step
    tight_mg = MemoryGuard(max_memory_mb=0.0005)
    with pytest.raises(MemoryLimitExceeded):
        HybridMF("u", "i", ["c0", "c1"], n_factors=128, n_iter=4).fit(
            df_multi, memory_guard=tight_mg
        )

    # 5. YAML card estimate_state_bytes
    schema = df_multi._dataset.schema
    assert schema is not None
    dc = DataChars(schema=schema, n_rows=40, row_size_bytes=32)
    est = step.estimate_state_bytes(dc)
    assert isinstance(est, int) and est >= 0
