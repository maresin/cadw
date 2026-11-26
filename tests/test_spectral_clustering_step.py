import json
import numpy as np
import pyarrow as pa
import pytest

from cadw.core.memory_guard import MemoryGuard, MemoryLimitExceeded
from cadw.core.models import DataChars
from cadw.dataframe import CadwDataFrame
from cadw.dataset import Dataset
from cadw.ml.spectral_clustering import SpectralClustering
from cadw.pipeline import Pipeline


def _mk_sc_df(X: np.ndarray, tmp_path, name: str = "ds", batch_size: int = 8) -> CadwDataFrame:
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


def _col_to_numpy(df: CadwDataFrame, col: str) -> np.ndarray:
    parts = [b.column(col).to_numpy() for b in df._iter_filtered_batches()]
    return np.concatenate(parts) if parts else np.array([], dtype=np.int64)


def test_spectral_clustering_step_full_contract(tmp_path):
    rng = np.random.default_rng(42)
    X = np.vstack([
        rng.normal(loc=[-3.0, -3.0, 0.0], scale=0.25, size=(16, 3)),
        rng.normal(loc=[3.0, 3.0, 0.0], scale=0.25, size=(16, 3)),
    ])
    cols = ["x0", "x1", "x2"]

    df_single = _mk_sc_df(X, tmp_path, "single", batch_size=len(X))
    df_multi = _mk_sc_df(X, tmp_path, "multi", batch_size=8)

    # 1. Standalone + JSON roundtrip
    step = SpectralClustering(
        cols,
        n_clusters=2,
        affinity="nearest_neighbors",
        n_neighbors=6,
        random_state=42,
        batch_size=8,
    )
    assert step.state_bytes() == 0

    step.fit(df_multi)
    sb = step.state_bytes()
    assert sb > 0

    # 3. Multi-batch parity (batch_size=8 vs single batch)
    lbl_multi = _col_to_numpy(step.predict(df_multi), "cluster")
    lbl_single = _col_to_numpy(
        SpectralClustering(
            cols,
            n_clusters=2,
            affinity="nearest_neighbors",
            n_neighbors=6,
            random_state=42,
        )
        .fit(df_single)
        .predict(df_single),
        "cluster",
    )
    # Кластеры могут быть пронумерованы (0,1) или (1,0) — сравниваем разбиение
    assert np.array_equal(lbl_multi, lbl_single) or np.array_equal(lbl_multi, 1 - lbl_single)
    np.testing.assert_array_equal(lbl_multi, step.predict_numpy(X))
    assert len(np.unique(lbl_multi)) == 2
    assert step.state_bytes() == sb

    payload = json.loads(json.dumps(step.to_dict()))
    restored = SpectralClustering.from_dict(payload)
    assert restored.state_bytes() == sb
    np.testing.assert_array_equal(
        lbl_multi, _col_to_numpy(restored.predict(df_multi), "cluster")
    )

    # 2. Pipeline + JSON serialization (to_json / from_json)
    pipe = Pipeline()
    pipe.add_step(
        "sc",
        SpectralClustering(
            cols,
            n_clusters=2,
            affinity="nearest_neighbors",
            n_neighbors=6,
            random_state=42,
        ),
    )
    pipe.fit(df_multi, target="x0")
    pipe_lbl = _col_to_numpy(pipe.predict(df_multi), "cluster")
    assert np.array_equal(lbl_multi, pipe_lbl) or np.array_equal(lbl_multi, 1 - pipe_lbl)

    pipe_dir = tmp_path / "saved_sc_pipe"
    pipe.to_json(pipe_dir)
    pipe_restored = Pipeline.from_json(pipe_dir)
    np.testing.assert_array_equal(
        pipe_lbl, _col_to_numpy(pipe_restored.predict(df_multi), "cluster")
    )

    # 4. MemoryGuard enforcement on Step
    tight_mg = MemoryGuard(max_memory_mb=0.0001)
    with pytest.raises(MemoryLimitExceeded):
        SpectralClustering(cols, n_clusters=2, random_state=42).fit(
            df_multi, memory_guard=tight_mg
        )

    # 5. YAML card estimate_state_bytes
    schema = df_multi._dataset.schema
    assert schema is not None
    dc = DataChars(schema, len(X), 24)
    est = step.estimate_state_bytes(dc)
    assert isinstance(est, int) and est >= 0
