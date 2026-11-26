import json
import numpy as np
import pyarrow as pa
import pytest

from cadw.core.memory_guard import MemoryGuard, MemoryLimitExceeded
from cadw.core.models import DataChars
from cadw.dataframe import CadwDataFrame
from cadw.dataset import Dataset
from cadw.ml.plaid_model import Plaid
from cadw.pipeline import Pipeline


def _mk_plaid_df(A: np.ndarray, tmp_path, name: str = "ds", batch_size: int = 8) -> CadwDataFrame:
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


def test_plaid_step_full_contract(tmp_path):
    A = np.zeros((24, 6), dtype=np.float64)
    A[2:10, 0:3] = 4.0
    A[14:22, 3:6] = 3.5
    cols = [f"x{j}" for j in range(6)]

    df_single = _mk_plaid_df(A, tmp_path, "single", batch_size=len(A))
    df_multi = _mk_plaid_df(A, tmp_path, "multi", batch_size=6)

    # 1. Standalone + JSON roundtrip
    step = Plaid(cols, max_layers=4, min_rows=3, min_cols=2, threshold=0.5, batch_size=6)
    assert step.state_bytes() == 0

    step.fit(df_multi)
    sb = step.state_bytes()
    assert sb > 0
    assert step.n_layers_ >= 2

    # 3. Multi-batch parity (batch_size=6 vs single batch)
    pred_multi = step.predict(df_multi)
    bic_multi = _col_to_numpy(pred_multi, "bicluster")
    s0_multi = _col_to_numpy(pred_multi, "plaid_layer_0")

    pred_single = (
        Plaid(cols, max_layers=4, min_rows=3, min_cols=2, threshold=0.5)
        .fit(df_single)
        .predict(df_single)
    )
    np.testing.assert_array_equal(bic_multi, _col_to_numpy(pred_single, "bicluster"))
    np.testing.assert_allclose(
        s0_multi, _col_to_numpy(pred_single, "plaid_layer_0"), rtol=1e-12, atol=1e-12
    )
    np.testing.assert_array_equal(bic_multi, step.predict_numpy(A))
    assert step.state_bytes() == sb

    payload = json.loads(json.dumps(step.to_dict()))
    restored = Plaid.from_dict(payload)
    assert restored.state_bytes() == sb
    np.testing.assert_array_equal(
        bic_multi, _col_to_numpy(restored.predict(df_multi), "bicluster")
    )

    # 2. Pipeline + JSON serialization (to_json / from_json)
    pipe = Pipeline()
    pipe.add_step(
        "plaid",
        Plaid(cols, max_layers=4, min_rows=3, min_cols=2, threshold=0.5),
    )
    pipe.fit(df_multi, target="x0")
    pipe_bic = _col_to_numpy(pipe.predict(df_multi), "bicluster")
    np.testing.assert_array_equal(bic_multi, pipe_bic)

    pipe_dir = tmp_path / "saved_plaid_pipe"
    pipe.to_json(pipe_dir)
    pipe_restored = Pipeline.from_json(pipe_dir)
    np.testing.assert_array_equal(
        pipe_bic, _col_to_numpy(pipe_restored.predict(df_multi), "bicluster")
    )

    # 4. MemoryGuard enforcement on Step
    tight_mg = MemoryGuard(max_memory_mb=0.0001)
    with pytest.raises(MemoryLimitExceeded):
        Plaid(cols, max_layers=2).fit(df_multi, memory_guard=tight_mg)

    # 5. YAML card estimate_state_bytes
    schema = df_multi._dataset.schema
    assert schema is not None
    dc = DataChars(n_rows=len(A), row_size_bytes=48, schema=schema)
    est = step.estimate_state_bytes(dc)
    assert isinstance(est, int) and est >= 0
