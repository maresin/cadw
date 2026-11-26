import json
import numpy as np
import pyarrow as pa
import pytest

from cadw.core.memory_guard import MemoryGuard, MemoryLimitExceeded
from cadw.core.models import DataChars
from cadw.dataframe import CadwDataFrame
from cadw.dataset import Dataset
from cadw.ml.nystroem import Nystroem
from cadw.pipeline import Pipeline


def _mk_nys_df(X: np.ndarray, tmp_path, name: str = "ds", batch_size: int = 8) -> CadwDataFrame:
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


def test_nystroem_step_full_contract(tmp_path):
    rng = np.random.default_rng(42)
    X = rng.normal(0.0, 1.0, size=(32, 3))
    in_cols = ["x0", "x1", "x2"]
    out_cols = ["nys_0", "nys_1", "nys_2", "nys_3"]

    df_single = _mk_nys_df(X, tmp_path, "single", batch_size=len(X))
    df_multi = _mk_nys_df(X, tmp_path, "multi", batch_size=8)

    # 1. Standalone + JSON roundtrip
    step = Nystroem(in_cols, n_components=4, kernel="rbf", gamma=0.5, random_state=42, batch_size=8)
    assert step.state_bytes() == 0

    step.fit(df_multi)
    sb = step.state_bytes()
    assert sb > 0
    assert step.n_components_ == 4

    # 3. Multi-batch parity (batch_size=8 vs single batch)
    Z_multi = _df_to_matrix(step.transform(df_multi), out_cols)
    Z_single = _df_to_matrix(
        Nystroem(in_cols, n_components=4, kernel="rbf", gamma=0.5, random_state=42)
        .fit(df_single)
        .transform(df_single),
        out_cols,
    )
    assert Z_multi.shape == (len(X), 4)
    np.testing.assert_allclose(Z_multi, Z_single, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(Z_multi, step.transform_numpy(X), rtol=1e-12, atol=1e-12)
    assert step.state_bytes() == sb

    payload = json.loads(json.dumps(step.to_dict()))
    restored = Nystroem.from_dict(payload)
    assert restored.state_bytes() == sb
    np.testing.assert_allclose(
        Z_multi, _df_to_matrix(restored.transform(df_multi), out_cols), rtol=1e-12, atol=1e-12
    )

    # 2. Pipeline + JSON serialization (to_json / from_json)
    pipe = Pipeline()
    pipe.add_step(
        "nys",
        Nystroem(in_cols, n_components=4, kernel="rbf", gamma=0.5, random_state=42),
    )
    pipe.fit(df_multi)
    pipe_Z = _df_to_matrix(pipe.transform(df_multi), out_cols)
    np.testing.assert_allclose(Z_multi, pipe_Z, rtol=1e-12, atol=1e-12)

    pipe_dir = tmp_path / "saved_nys_pipe"
    pipe.to_json(pipe_dir)
    pipe_restored = Pipeline.from_json(pipe_dir)
    np.testing.assert_allclose(
        pipe_Z, _df_to_matrix(pipe_restored.transform(df_multi), out_cols), rtol=1e-12, atol=1e-12
    )

    # 4. MemoryGuard enforcement on Step
    tight_mg = MemoryGuard(max_memory_mb=0.0001)
    with pytest.raises(MemoryLimitExceeded):
        Nystroem(in_cols, n_components=30, random_state=42).fit(df_multi, memory_guard=tight_mg)

    # 5. YAML card estimate_state_bytes
    schema = df_multi._dataset.schema
    assert schema is not None
    dc = DataChars(n_rows=len(X), row_size_bytes=24, schema=schema)
    est = step.estimate_state_bytes(dc)
    assert isinstance(est, int) and est >= 0