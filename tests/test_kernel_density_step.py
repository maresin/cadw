import json
import numpy as np
import pyarrow as pa
import pytest

from cadw.core.memory_guard import MemoryGuard, MemoryLimitExceeded
from cadw.core.models import DataChars
from cadw.dataframe import CadwDataFrame
from cadw.dataset import Dataset
from cadw.ml.kernel_density import KernelDensity
from cadw.pipeline import Pipeline


def _mk_kde_df(X: np.ndarray, tmp_path, name: str = "ds", batch_size: int = 10) -> CadwDataFrame:
    schema = pa.schema([
        pa.field("x0", pa.float64(), nullable=True),
        pa.field("x1", pa.float64(), nullable=True),
    ])
    batches = [
        pa.RecordBatch.from_arrays(
            [pa.array(X[i:i + batch_size, 0]), pa.array(X[i:i + batch_size, 1])],
            schema=schema,
        )
        for i in range(0, len(X), batch_size)
    ]
    ds = Dataset.from_batches(schema, batches, str(tmp_path / name))
    return CadwDataFrame(ds)


def _col_to_numpy(df: CadwDataFrame, col: str) -> np.ndarray:
    parts = [b.column(col).to_numpy() for b in df._iter_filtered_batches()]
    return np.concatenate(parts) if parts else np.array([], dtype=np.float64)


def test_kernel_density_step_full_contract(tmp_path):
    rng = np.random.default_rng(42)
    X = np.vstack([
        rng.normal(loc=0.0, scale=0.4, size=(35, 2)),
        np.array([[10.0, 10.0]] * 5, dtype=np.float64),
    ])
    cols = ["x0", "x1"]

    df_single = _mk_kde_df(X, tmp_path, "single", batch_size=len(X))
    df_multi = _mk_kde_df(X, tmp_path, "multi", batch_size=8)

    # 1. Standalone + JSON roundtrip
    step = KernelDensity(cols, n_centers=40, bandwidth=0.5, seed=42, batch_size=8)
    assert step.state_bytes() == 0

    step.fit(df_multi)
    sb = step.state_bytes()
    assert sb > 0

    # 3. Multi-batch parity (batch_size=8 vs single batch when n_centers >= n)
    ll_multi = _col_to_numpy(step.predict(df_multi), "log_density")
    ll_single = _col_to_numpy(
        KernelDensity(cols, n_centers=40, bandwidth=0.5, seed=42)
        .fit(df_single)
        .predict(df_single),
        "log_density",
    )
    np.testing.assert_allclose(ll_multi, ll_single, rtol=1e-12, atol=1e-12)
    assert float(ll_multi[:35].mean()) > float(ll_multi[35:].mean())
    assert step.state_bytes() == sb

    payload = json.loads(json.dumps(step.to_dict()))
    restored = KernelDensity.from_dict(payload)
    assert restored.state_bytes() == sb
    np.testing.assert_allclose(
        ll_multi, _col_to_numpy(restored.predict(df_multi), "log_density")
    )

    # 2. Pipeline + JSON serialization (to_json / from_json)
    pipe = Pipeline()
    pipe.add_step("kde", KernelDensity(cols, n_centers=40, bandwidth=0.5, seed=42))
    pipe.fit(df_multi, target="x0")
    pipe_ll = _col_to_numpy(pipe.predict(df_multi), "log_density")
    np.testing.assert_allclose(ll_multi, pipe_ll, rtol=1e-12, atol=1e-12)

    pipe_dir = tmp_path / "saved_kde_pipe"
    pipe.to_json(pipe_dir)
    pipe_restored = Pipeline.from_json(pipe_dir)
    np.testing.assert_allclose(
        pipe_ll, _col_to_numpy(pipe_restored.predict(df_multi), "log_density")
    )

    # 4. MemoryGuard enforcement on Step
    tight_mg = MemoryGuard(max_memory_mb=0.0005)
    with pytest.raises(MemoryLimitExceeded):
        KernelDensity(cols, n_centers=256).fit(df_multi, memory_guard=tight_mg)

    # 5. YAML card estimate_state_bytes
    schema = df_multi._dataset.schema
    assert schema is not None
    dc = DataChars(n_rows=len(X), row_size_bytes=16, schema=schema)
    est = step.estimate_state_bytes(dc)
    assert isinstance(est, int) and est >= 0
