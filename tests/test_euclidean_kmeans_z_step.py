import json
import numpy as np
import pyarrow as pa
import pytest

from cadw.core.memory_guard import MemoryGuard, MemoryLimitExceeded
from cadw.core.models import DataChars
from cadw.dataframe import CadwDataFrame
from cadw.dataset import Dataset
from cadw.ml.euclidean_kmeans_z import EuclideanKMeansZ
from cadw.pipeline import Pipeline


def _mk_series_matrix_df(
    X: np.ndarray, tmp_path, name: str = "ds", batch_size: int = 10
) -> CadwDataFrame:
    _, d = X.shape
    cols = [f"t{j}" for j in range(d)]
    schema = pa.schema([pa.field(c, pa.float64(), nullable=True) for c in cols])
    batches = [
        pa.RecordBatch.from_arrays(
            [pa.array(X[i:i + batch_size, j], type=pa.float64()) for j in range(d)],
            schema=schema,
        )
        for i in range(0, len(X), batch_size)
    ]
    ds = Dataset.from_batches(schema, batches, str(tmp_path / name))
    return CadwDataFrame(ds)


def _col_to_numpy(df: CadwDataFrame, col: str) -> np.ndarray:
    parts = [b.column(col).to_numpy() for b in df._iter_filtered_batches()]
    return np.concatenate(parts) if parts else np.array([], dtype=np.int64)


def test_euclidean_kmeans_z_step_full_contract(tmp_path):
    rng = np.random.default_rng(42)
    t = np.linspace(0, 2 * np.pi, 8)
    # Cluster 0: sine shapes with varying offsets/scales
    c0 = np.vstack([
        (1.0 + 0.5 * i) * np.sin(t) + 10.0 * i + rng.normal(0, 0.02, size=8)
        for i in range(12)
    ])
    # Cluster 1: cosine shapes with varying offsets/scales
    c1 = np.vstack([
        (1.0 + 0.5 * i) * np.cos(t) - 5.0 * i + rng.normal(0, 0.02, size=8)
        for i in range(12)
    ])
    X = np.vstack([c0, c1])
    cols = [f"t{j}" for j in range(8)]

    df_single = _mk_series_matrix_df(X, tmp_path, "single", batch_size=24)
    df_multi = _mk_series_matrix_df(X, tmp_path, "multi", batch_size=6)

    # 1. Standalone + JSON roundtrip
    step = EuclideanKMeansZ(cols, k=2, n_init=5, seed=42, batch_size=6)
    assert step.state_bytes() == 0

    step.fit(df_multi)
    sb = step.state_bytes()
    assert sb > 0
    assert step.cluster_centers_.shape == (2, 8)

    # 3. Multi-batch parity (batch_size=6 vs single batch)
    preds_multi = _col_to_numpy(step.predict(df_multi), "cluster")
    preds_single = _col_to_numpy(
        EuclideanKMeansZ(cols, k=2, n_init=5, seed=42)
        .fit(df_single)
        .predict(df_single),
        "cluster",
    )
    assert len(set(preds_multi[:12].tolist())) == 1
    assert len(set(preds_multi[12:].tolist())) == 1
    assert int(preds_multi.take(0)) != int(preds_multi.take(12))
    assert len(set(preds_single[:12].tolist())) == 1
    assert len(set(preds_single[12:].tolist())) == 1
    assert int(preds_single.take(0)) != int(preds_single.take(12))
    assert step.state_bytes() == sb

    payload = json.loads(json.dumps(step.to_dict()))
    restored = EuclideanKMeansZ.from_dict(payload)
    assert restored.state_bytes() == sb
    np.testing.assert_allclose(restored.cluster_centers_, step.cluster_centers_)
    np.testing.assert_array_equal(
        preds_multi, _col_to_numpy(restored.predict(df_multi), "cluster")
    )

    # 2. Pipeline + JSON serialization (to_json / from_json)
    pipe = Pipeline()
    pipe.add_step("ekz", EuclideanKMeansZ(cols, k=2, n_init=5, seed=42, batch_size=6))
    pipe.fit(df_multi, target="t0")
    pipe_preds = _col_to_numpy(pipe.predict(df_multi), "cluster")
    np.testing.assert_array_equal(preds_multi, pipe_preds)

    pipe_dir = tmp_path / "saved_ekz_pipe"
    pipe.to_json(pipe_dir)
    pipe_restored = Pipeline.from_json(pipe_dir)
    np.testing.assert_array_equal(
        pipe_preds, _col_to_numpy(pipe_restored.predict(df_multi), "cluster")
    )

    # 4. MemoryGuard enforcement on Step
    tight_mg = MemoryGuard(max_memory_mb=0.0005)
    with pytest.raises(MemoryLimitExceeded):
        EuclideanKMeansZ(cols, k=2, n_init=5, seed=42).fit(
            df_multi, memory_guard=tight_mg
        )

    # 5. YAML card estimate_state_bytes
    dc = DataChars(schema=df_multi._dataset.schema, n_rows=24, row_size_bytes=64)
    est = step.estimate_state_bytes(dc)
    assert isinstance(est, int) and est > 0
