import json
import numpy as np
import pyarrow as pa
import pytest

from cadw.core.memory_guard import MemoryGuard, MemoryLimitExceeded
from cadw.core.models import DataChars
from cadw.dataframe import CadwDataFrame
from cadw.dataset import Dataset
from cadw.ml.spectral_biclustering import SpectralBiclustering
from cadw.pipeline import Pipeline


def _mk_sb_df(A: np.ndarray, tmp_path, name: str = "ds", batch_size: int = 8) -> CadwDataFrame:
    n_cols = A.shape[1]
    schema = pa.schema([
        pa.field(f"x{j}", pa.float64(), nullable=True) for j in range(n_cols)
    ])
    batches = [
        pa.RecordBatch.from_arrays(
            [pa.array(A[i:i + batch_size, j], type=pa.float64()) for j in range(n_cols)],
            schema=schema,
        )
        for i in range(0, len(A), batch_size)
    ]
    ds = Dataset.from_batches(schema, batches, str(tmp_path / name))
    return CadwDataFrame(ds)


def _col_to_numpy(df: CadwDataFrame, col: str) -> np.ndarray:
    parts = [b.column(col).to_numpy() for b in df._iter_filtered_batches()]
    return np.concatenate(parts) if parts else np.array([], dtype=np.int64)


def test_spectral_biclustering_step_full_contract(tmp_path):
    # Блочная матрица 24x8 с 2x2 бикластерами
    A = np.full((24, 8), 1.0, dtype=np.float64)
    A[0:12, 0:4] = 8.0
    A[12:24, 4:8] = 8.0
    cols = [f"x{j}" for j in range(8)]

    df_single = _mk_sb_df(A, tmp_path, "single", batch_size=len(A))
    df_multi = _mk_sb_df(A, tmp_path, "multi", batch_size=6)

    # 1. Standalone + JSON roundtrip
    step = SpectralBiclustering(
        cols,
        n_clusters=2,
        method="bistochastic",
        n_components=4,
        n_best=2,
        random_state=42,
        batch_size=6,
    )
    assert step.state_bytes() == 0

    step.fit(df_multi)
    sb = step.state_bytes()
    assert sb > 0

    # 3. Multi-batch parity (batch_size=6 vs single batch)
    lbl_multi = _col_to_numpy(step.predict(df_multi), "row_cluster")
    lbl_single = _col_to_numpy(
        SpectralBiclustering(
            cols,
            n_clusters=2,
            method="bistochastic",
            n_components=4,
            n_best=2,
            random_state=42,
        )
        .fit(df_single)
        .predict(df_single),
        "row_cluster",
    )
    np.testing.assert_array_equal(lbl_multi, lbl_single)
    np.testing.assert_array_equal(lbl_multi, step.predict_numpy(A))
    assert len(np.unique(lbl_multi)) == 2
    assert step.state_bytes() == sb

    payload = json.loads(json.dumps(step.to_dict()))
    restored = SpectralBiclustering.from_dict(payload)
    assert restored.state_bytes() == sb
    np.testing.assert_array_equal(
        lbl_multi, _col_to_numpy(restored.predict(df_multi), "row_cluster")
    )

    # 2. Pipeline + JSON serialization (to_json / from_json)
    pipe = Pipeline()
    pipe.add_step(
        "sb",
        SpectralBiclustering(
            cols,
            n_clusters=2,
            method="bistochastic",
            n_components=4,
            n_best=2,
            random_state=42,
        ),
    )
    pipe.fit(df_multi, target="x0")
    pipe_lbl = _col_to_numpy(pipe.predict(df_multi), "row_cluster")
    np.testing.assert_array_equal(lbl_multi, pipe_lbl)

    pipe_dir = tmp_path / "saved_sb_pipe"
    pipe.to_json(pipe_dir)
    pipe_restored = Pipeline.from_json(pipe_dir)
    np.testing.assert_array_equal(
        pipe_lbl, _col_to_numpy(pipe_restored.predict(df_multi), "row_cluster")
    )

    # 4. MemoryGuard enforcement on Step
    tight_mg = MemoryGuard(max_memory_mb=0.0001)
    with pytest.raises(MemoryLimitExceeded):
        SpectralBiclustering(cols, n_clusters=2).fit(df_multi, memory_guard=tight_mg)

    # 5. YAML card estimate_state_bytes
    schema = df_multi._dataset.schema
    assert schema is not None
    dc = DataChars(schema, len(A), 64)
    est = step.estimate_state_bytes(dc)
    assert isinstance(est, int) and est >= 0
