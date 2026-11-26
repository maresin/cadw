import json
import numpy as np
import pyarrow as pa
import pytest

from cadw.core.memory_guard import MemoryGuard, MemoryLimitExceeded
from cadw.core.models import DataChars
from cadw.dataframe import CadwDataFrame
from cadw.dataset import Dataset
from cadw.ml.randsvd import RandomizedSVD
from cadw.pipeline import Pipeline


def _mk_rsvd_df(X: np.ndarray, tmp_path, name: str = "ds", batch_size: int = 8) -> CadwDataFrame:
    schema = pa.schema([
        pa.field("x0", pa.float64(), nullable=True),
        pa.field("x1", pa.float64(), nullable=True),
        pa.field("x2", pa.float64(), nullable=True),
    ])
    batches = [
        pa.RecordBatch.from_arrays(
            [
                pa.array(X[i:i + batch_size, 0], type=pa.float64()),
                pa.array(X[i:i + batch_size, 1], type=pa.float64()),
                pa.array(X[i:i + batch_size, 2], type=pa.float64()),
            ],
            schema=schema,
        )
        for i in range(0, len(X), batch_size)
    ]
    ds = Dataset.from_batches(schema, batches, str(tmp_path / name))
    return CadwDataFrame(ds)


def _df_to_matrix(df: CadwDataFrame, cols: list[str]) -> np.ndarray:
    parts = [
        np.column_stack([b.column(c).to_numpy() for c in cols])
        for b in df._iter_filtered_batches()
    ]
    return np.vstack(parts) if parts else np.empty((0, len(cols)), dtype=np.float64)


def test_randomized_svd_step_full_contract(tmp_path):
    rng = np.random.default_rng(42)
    X = rng.normal(0.0, 1.0, size=(32, 3))
    X[:, 2] = X[:, 0] * 0.5 - X[:, 1] * 0.3
    in_cols = ["x0", "x1", "x2"]
    pc_cols = ["pc0", "pc1"]

    df_single = _mk_rsvd_df(X, tmp_path, "single", batch_size=len(X))
    df_multi = _mk_rsvd_df(X, tmp_path, "multi", batch_size=8)

    # 1. Standalone + JSON roundtrip
    step = RandomizedSVD(in_cols, n_components=2, n_oversamples=2, n_power_iter=1, seed=42, batch_size=8)
    assert step.state_bytes() == 0

    step.fit(df_multi)
    sb = step.state_bytes()
    assert sb > 0
    assert step.n_components_ == 2

    # 3. Multi-batch parity (batch_size=8 vs single batch)
    proj_multi = _df_to_matrix(step.transform(df_multi), pc_cols)
    proj_single = _df_to_matrix(
        RandomizedSVD(in_cols, n_components=2, n_oversamples=2, n_power_iter=1, seed=42)
        .fit(df_single)
        .transform(df_single),
        pc_cols,
    )
    np.testing.assert_allclose(proj_multi, proj_single, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(proj_multi, step.transform_numpy(X), rtol=1e-12, atol=1e-12)
    assert step.state_bytes() == sb

    payload = json.loads(json.dumps(step.to_dict()))
    restored = RandomizedSVD.from_dict(payload)
    assert restored.state_bytes() == sb
    np.testing.assert_allclose(
        proj_multi, _df_to_matrix(restored.transform(df_multi), pc_cols), rtol=1e-12, atol=1e-12
    )

    # 2. Pipeline + JSON serialization (to_json / from_json)
    pipe = Pipeline()
    pipe.add_step(
        "rsvd",
        RandomizedSVD(in_cols, n_components=2, n_oversamples=2, n_power_iter=1, seed=42),
    )
    pipe.fit(df_multi)
    pipe_proj = _df_to_matrix(pipe.transform(df_multi), pc_cols)
    np.testing.assert_allclose(proj_multi, pipe_proj, rtol=1e-12, atol=1e-12)

    pipe_dir = tmp_path / "saved_rsvd_pipe"
    pipe.to_json(pipe_dir)
    pipe_restored = Pipeline.from_json(pipe_dir)
    np.testing.assert_allclose(
        pipe_proj, _df_to_matrix(pipe_restored.transform(df_multi), pc_cols), rtol=1e-12, atol=1e-12
    )

    # 4. MemoryGuard enforcement on Step
    tight_mg = MemoryGuard(max_memory_mb=0.0001)
    with pytest.raises(MemoryLimitExceeded):
        RandomizedSVD(in_cols, n_components=2, seed=42).fit(df_multi, memory_guard=tight_mg)

    # 5. YAML card estimate_state_bytes
    schema = df_multi._dataset.schema
    assert schema is not None
    dc = DataChars(schema, len(X), 24)
    est = step.estimate_state_bytes(dc)
    assert isinstance(est, int) and est >= 0
