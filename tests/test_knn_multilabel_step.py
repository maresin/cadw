import json
import numpy as np
import pyarrow as pa
import pytest

from cadw.core.memory_guard import MemoryGuard, MemoryLimitExceeded
from cadw.core.models import DataChars
from cadw.dataframe import CadwDataFrame
from cadw.dataset import Dataset
from cadw.ml.knn_multilabel import MLkNN
from cadw.pipeline import Pipeline


def _mk_mlknn_df(
    X: np.ndarray,
    Y: np.ndarray,
    tmp_path,
    name: str = "ds",
    batch_size: int = 10,
) -> CadwDataFrame:
    schema = pa.schema([
        pa.field("x0", pa.float64(), nullable=True),
        pa.field("x1", pa.float64(), nullable=True),
        pa.field("y0", pa.int64(), nullable=True),
        pa.field("y1", pa.int64(), nullable=True),
    ])
    batches = [
        pa.RecordBatch.from_arrays(
            [
                pa.array(X[i:i + batch_size, 0], type=pa.float64()),
                pa.array(X[i:i + batch_size, 1], type=pa.float64()),
                pa.array(Y[i:i + batch_size, 0], type=pa.int64()),
                pa.array(Y[i:i + batch_size, 1], type=pa.int64()),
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


def test_mlknn_step_full_contract(tmp_path):
    rng = np.random.default_rng(42)
    X = np.vstack([
        rng.normal(loc=[-3.0, -3.0], scale=0.2, size=(12, 2)),
        rng.normal(loc=[3.0, 3.0], scale=0.2, size=(12, 2)),
        rng.normal(loc=[-3.0, 3.0], scale=0.2, size=(12, 2)),
    ])
    Y = np.vstack([
        np.tile([1, 0], (12, 1)),
        np.tile([0, 1], (12, 1)),
        np.tile([1, 1], (12, 1)),
    ]).astype(np.int64)
    x_cols = ["x0", "x1"]
    y_cols = ["y0", "y1"]

    df_single = _mk_mlknn_df(X, Y, tmp_path, "single", batch_size=len(X))
    df_multi = _mk_mlknn_df(X, Y, tmp_path, "multi", batch_size=9)

    # 1. Standalone + JSON roundtrip
    step = MLkNN(x_cols, y_cols, k=3, max_samples=36, seed=42, batch_size=9)
    assert step.state_bytes() == 0

    step.fit(df_multi)
    sb = step.state_bytes()
    assert sb > 0

    # 3. Multi-batch parity (batch_size=9 vs single batch when max_samples >= n)
    pred_multi = step.predict(df_multi)
    y0_multi = _col_to_numpy(pred_multi, "y0_pred")
    y1_multi = _col_to_numpy(pred_multi, "y1_pred")

    pred_single = (
        MLkNN(x_cols, y_cols, k=3, max_samples=36, seed=42)
        .fit(df_single)
        .predict(df_single)
    )
    np.testing.assert_array_equal(y0_multi, _col_to_numpy(pred_single, "y0_pred"))
    np.testing.assert_array_equal(y1_multi, _col_to_numpy(pred_single, "y1_pred"))
    np.testing.assert_array_equal(y0_multi, Y[:, 0])
    np.testing.assert_array_equal(y1_multi, Y[:, 1])
    assert step.state_bytes() == sb

    payload = json.loads(json.dumps(step.to_dict()))
    restored = MLkNN.from_dict(payload)
    assert restored.state_bytes() == sb
    np.testing.assert_array_equal(
        y0_multi, _col_to_numpy(restored.predict(df_multi), "y0_pred")
    )

    # 2. Pipeline + JSON serialization (to_json / from_json)
    pipe = Pipeline()
    pipe.add_step("mlknn", MLkNN(x_cols, y_cols, k=3, max_samples=36, seed=42))
    pipe.fit(df_multi, target="y0")
    pipe_y0 = _col_to_numpy(pipe.predict(df_multi), "y0_pred")
    np.testing.assert_array_equal(y0_multi, pipe_y0)

    pipe_dir = tmp_path / "saved_mlknn_pipe"
    pipe.to_json(pipe_dir)
    pipe_restored = Pipeline.from_json(pipe_dir)
    np.testing.assert_array_equal(
        pipe_y0, _col_to_numpy(pipe_restored.predict(df_multi), "y0_pred")
    )

    # 4. MemoryGuard enforcement on Step
    tight_mg = MemoryGuard(max_memory_mb=0.0005)
    with pytest.raises(MemoryLimitExceeded):
        MLkNN(x_cols, y_cols, k=3, max_samples=500).fit(
            df_multi, memory_guard=tight_mg
        )

    # 5. YAML card estimate_state_bytes
    schema = df_multi._dataset.schema
    assert schema is not None
    dc = DataChars(n_rows=len(X), row_size_bytes=32, schema=schema)
    est = step.estimate_state_bytes(dc)
    assert isinstance(est, int) and est >= 0
