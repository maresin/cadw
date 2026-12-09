import json
import numpy as np
import pyarrow as pa
import pytest

from cadw.core.memory_guard import MemoryGuard, MemoryLimitExceeded
from cadw.core.models import DataChars
from cadw.dataframe import CadwDataFrame
from cadw.dataset import Dataset
from cadw.prep.knn_imputer import KNNImputer
from cadw.pipeline import Pipeline


def _mk_knn_df(X: np.ndarray, tmp_path, name: str = "ds", batch_size: int = 8) -> CadwDataFrame:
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


def _df_to_matrix(df: CadwDataFrame, cols: list[str]) -> np.ndarray:
    parts = []
    for b in df._iter_filtered_batches():
        parts.append(np.column_stack([b.column(c).to_numpy() for c in cols]))
    return np.vstack(parts) if parts else np.empty((0, len(cols)), dtype=np.float64)


def test_knn_imputer_step_full_contract(tmp_path):
    X = np.array([
        [1.0, 2.0, 3.0],
        [1.1, 2.1, 3.1],
        [10.0, 20.0, 30.0],
        [10.2, 20.2, 30.2],
        [1.0, np.nan, 3.0],
        [10.1, 20.1, np.nan],
        [5.0, 10.0, 15.0],
        [5.2, 10.2, 15.2],
        [np.nan, 2.0, 3.0],
        [10.0, np.nan, 30.0],
        [1.2, 2.2, np.nan],
        [5.1, 10.1, 15.1],
    ], dtype=np.float64)
    cols = ["x0", "x1", "x2"]

    df_single = _mk_knn_df(X, tmp_path, "single", batch_size=len(X))
    df_multi = _mk_knn_df(X, tmp_path, "multi", batch_size=4)

    # 1. Standalone + JSON roundtrip
    step = KNNImputer(cols, k=2, weights="distance", batch_size=4)
    assert step.state_bytes() == 0

    step.fit(df_multi)
    sb = step.state_bytes()
    assert sb > 0
    assert step.X_cols_kept_ == cols
    assert step.X_cols_dropped_ == []

    # 3. Multi-batch parity (batch_size=4 vs single batch)
    imp_multi = _df_to_matrix(step.transform(df_multi), cols)
    imp_single = _df_to_matrix(
        KNNImputer(cols, k=2, weights="distance").fit(df_single).transform(df_single),
        cols,
    )
    assert not np.isnan(imp_multi).any()
    np.testing.assert_allclose(imp_multi, imp_single, rtol=1e-12, atol=1e-12)
    assert step.state_bytes() == sb

    payload = json.loads(json.dumps(step.to_dict()))
    restored = KNNImputer.from_dict(payload)
    assert restored.state_bytes() == sb
    np.testing.assert_allclose(
        imp_multi, _df_to_matrix(restored.transform(df_multi), cols), rtol=1e-12, atol=1e-12
    )

    # 2. Pipeline + JSON serialization (to_json / from_json)
    pipe = Pipeline()
    pipe.add_step("knn_imp", KNNImputer(cols, k=2, weights="distance"))
    pipe.fit(df_multi)
    pipe_imp = _df_to_matrix(pipe.transform(df_multi), cols)
    np.testing.assert_allclose(imp_multi, pipe_imp, rtol=1e-12, atol=1e-12)

    pipe_dir = tmp_path / "saved_knn_imp_pipe"
    pipe.to_json(pipe_dir)
    pipe_restored = Pipeline.from_json(pipe_dir)
    np.testing.assert_allclose(
        pipe_imp, _df_to_matrix(pipe_restored.transform(df_multi), cols), rtol=1e-12, atol=1e-12
    )

    # 4. MemoryGuard enforcement on Step
    tight_mg = MemoryGuard(max_memory_mb=0.0001)
    with pytest.raises(MemoryLimitExceeded):
        KNNImputer(cols, k=2).fit(df_multi, memory_guard=tight_mg)

    # 5. YAML card estimate_state_bytes
    schema = df_multi._dataset.schema
    assert schema is not None
    dc = DataChars(n_rows=len(X), row_size_bytes=24, schema=schema)
    est = step.estimate_state_bytes(dc)
    assert isinstance(est, int) and est >= 0
