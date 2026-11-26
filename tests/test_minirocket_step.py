import json
import numpy as np
import pyarrow as pa
import pytest

from cadw.core.memory_guard import MemoryGuard, MemoryLimitExceeded
from cadw.core.models import DataChars
from cadw.dataframe import CadwDataFrame
from cadw.dataset import Dataset
from cadw.ml.minirocket import MiniRocket
from cadw.pipeline import Pipeline


def _mk_rocket_df(
    sids: np.ndarray,
    vals: np.ndarray,
    tmp_path,
    name: str = "ds",
    batch_size: int = 12,
) -> CadwDataFrame:
    schema = pa.schema([
        pa.field("sid", pa.int64(), nullable=True),
        pa.field("v", pa.float64(), nullable=True),
    ])
    batches = [
        pa.RecordBatch.from_arrays(
            [
                pa.array(sids[i:i + batch_size], type=pa.int64()),
                pa.array(vals[i:i + batch_size], type=pa.float64()),
            ],
            schema=schema,
        )
        for i in range(0, len(vals), batch_size)
    ]
    ds = Dataset.from_batches(schema, batches, str(tmp_path / name))
    return CadwDataFrame(ds)


def _df_to_matrix(df: CadwDataFrame, cols: list[str]) -> np.ndarray:
    parts = [
        np.column_stack([b.column(c).to_numpy() for c in cols])
        for b in df._iter_filtered_batches()
    ]
    return np.vstack(parts) if parts else np.empty((0, len(cols)), dtype=np.float64)


def test_minirocket_step_full_contract(tmp_path):
    rng = np.random.default_rng(42)
    n_series = 3
    series_len = 24
    sids = np.repeat(np.arange(n_series, dtype=np.int64), series_len)
    vals = rng.normal(0.0, 1.0, size=n_series * series_len)
    feat_cols = [f"minirocket_{j}" for j in range(6)]

    df_single = _mk_rocket_df(sids, vals, tmp_path, "single", batch_size=len(vals))
    df_multi = _mk_rocket_df(sids, vals, tmp_path, "multi", batch_size=10)

    # 1. Standalone + JSON roundtrip
    step = MiniRocket("v", id_col="sid", num_kernels=6, seed=42, max_dilation=8)
    assert step.state_bytes() == 0

    step.fit(df_multi)
    sb = step.state_bytes()
    assert sb > 0
    assert step.num_kernels_ == 6

    # 3. Multi-batch parity (batch_size=10 vs single batch)
    mat_multi = _df_to_matrix(step.transform(df_multi), feat_cols)
    mat_single = _df_to_matrix(
        MiniRocket("v", id_col="sid", num_kernels=6, seed=42, max_dilation=8)
        .fit(df_single)
        .transform(df_single),
        feat_cols,
    )
    assert mat_multi.shape == (n_series, 6)
    np.testing.assert_allclose(mat_multi, mat_single, rtol=1e-12, atol=1e-12)
    assert np.all((mat_multi >= 0.0) & (mat_multi <= 1.0))
    assert step.state_bytes() == sb

    payload = json.loads(json.dumps(step.to_dict()))
    restored = MiniRocket.from_dict(payload)
    assert restored.state_bytes() == sb
    np.testing.assert_allclose(
        mat_multi, _df_to_matrix(restored.transform(df_multi), feat_cols), rtol=1e-12, atol=1e-12
    )

    # 2. Pipeline + JSON serialization (to_json / from_json)
    pipe = Pipeline()
    pipe.add_step(
        "minirocket",
        MiniRocket("v", id_col="sid", num_kernels=6, seed=42, max_dilation=8),
    )
    pipe.fit(df_multi)
    pipe_mat = _df_to_matrix(pipe.transform(df_multi), feat_cols)
    np.testing.assert_allclose(mat_multi, pipe_mat, rtol=1e-12, atol=1e-12)

    pipe_dir = tmp_path / "saved_minirocket_pipe"
    pipe.to_json(pipe_dir)
    pipe_restored = Pipeline.from_json(pipe_dir)
    np.testing.assert_allclose(
        pipe_mat, _df_to_matrix(pipe_restored.transform(df_multi), feat_cols), rtol=1e-12, atol=1e-12
    )

    # 4. MemoryGuard enforcement on Step
    tight_mg = MemoryGuard(max_memory_mb=0.0001)
    with pytest.raises(MemoryLimitExceeded):
        MiniRocket("v", id_col="sid", num_kernels=5000).fit(df_multi, memory_guard=tight_mg)

    # 5. YAML card estimate_state_bytes
    schema = df_multi._dataset.schema
    assert schema is not None
    dc = DataChars(n_rows=len(vals), row_size_bytes=16, schema=schema)
    est = step.estimate_state_bytes(dc)
    assert isinstance(est, int) and est >= 0
