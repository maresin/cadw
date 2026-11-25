import json
import numpy as np
import pyarrow as pa
import pytest

from cadw.core.memory_guard import MemoryGuard, MemoryLimitExceeded
from cadw.core.models import DataChars
from cadw.dataframe import CadwDataFrame
from cadw.dataset import Dataset
from cadw.ml.kernel_pca import KernelPCA
from cadw.pipeline import Pipeline


def _mk_kpca_df(X: np.ndarray, tmp_path, name: str = "ds", batch_size: int = 8) -> CadwDataFrame:
    schema = pa.schema([
        pa.field("x0", pa.float64(), nullable=True),
        pa.field("x1", pa.float64(), nullable=True),
        pa.field("x2", pa.float64(), nullable=True),
    ])
    batches = [
        pa.RecordBatch.from_arrays(
            [
                pa.array(X[i:i + batch_size, 0]),
                pa.array(X[i:i + batch_size, 1]),
                pa.array(X[i:i + batch_size, 2]),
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


def test_kernel_pca_step_full_contract(tmp_path):
    rng = np.random.default_rng(42)
    t = np.linspace(0.0, 2.0 * np.pi, 32)
    X = np.column_stack([
        np.cos(t) + rng.normal(0.0, 0.05, size=32),
        np.sin(t) + rng.normal(0.0, 0.05, size=32),
        0.5 * np.cos(2.0 * t) + rng.normal(0.0, 0.05, size=32),
    ])
    cols = ["x0", "x1", "x2"]

    df_single = _mk_kpca_df(X, tmp_path, "single", batch_size=32)
    df_multi = _mk_kpca_df(X, tmp_path, "multi", batch_size=8)

    # 1. Standalone + JSON roundtrip
    step = KernelPCA(cols, n_components=2, kernel="rbf", gamma=0.5, batch_size=8)
    assert step.state_bytes() == 0

    step.fit(df_multi)
    sb = step.state_bytes()
    assert sb > 0
    assert step.n_components_ == 2

    # 3. Multi-batch parity (batch_size=8 vs single batch)
    out_multi = step.transform(df_multi)
    kp0_multi = _col_to_numpy(out_multi, "kp_0")
    kp1_multi = _col_to_numpy(out_multi, "kp_1")

    out_single = (
        KernelPCA(cols, n_components=2, kernel="rbf", gamma=0.5)
        .fit(df_single)
        .transform(df_single)
    )
    np.testing.assert_allclose(kp0_multi, _col_to_numpy(out_single, "kp_0"), rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(kp1_multi, _col_to_numpy(out_single, "kp_1"), rtol=1e-10, atol=1e-10)
    assert step.state_bytes() == sb

    payload = json.loads(json.dumps(step.to_dict()))
    restored = KernelPCA.from_dict(payload)
    assert restored.state_bytes() == sb
    np.testing.assert_allclose(
        kp0_multi, _col_to_numpy(restored.transform(df_multi), "kp_0"), rtol=1e-10, atol=1e-10
    )

    # 2. Pipeline + JSON serialization (to_json / from_json)
    pipe = Pipeline()
    pipe.add_step("kpca", KernelPCA(cols, n_components=2, kernel="rbf", gamma=0.5))
    pipe.fit(df_multi)
    pipe_kp0 = _col_to_numpy(pipe.transform(df_multi), "kp_0")
    np.testing.assert_allclose(kp0_multi, pipe_kp0, rtol=1e-10, atol=1e-10)

    pipe_dir = tmp_path / "saved_kpca_pipe"
    pipe.to_json(pipe_dir)
    pipe_restored = Pipeline.from_json(pipe_dir)
    np.testing.assert_allclose(
        pipe_kp0, _col_to_numpy(pipe_restored.transform(df_multi), "kp_0"), rtol=1e-10, atol=1e-10
    )

    # 4. MemoryGuard enforcement on Step
    tight_mg = MemoryGuard(max_memory_mb=0.0005)
    with pytest.raises(MemoryLimitExceeded):
        KernelPCA(cols, n_components=2, kernel="rbf").fit(df_multi, memory_guard=tight_mg)

    # 5. YAML card estimate_state_bytes
    schema = df_multi._dataset.schema
    assert schema is not None
    dc = DataChars(n_rows=32, row_size_bytes=24, schema=schema)
    est = step.estimate_state_bytes(dc)
    assert isinstance(est, int) and est >= 0
