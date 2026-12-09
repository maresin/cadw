import json
import numpy as np
import pyarrow as pa
import pytest

from cadw.core.memory_guard import MemoryGuard, MemoryLimitExceeded
from cadw.core.models import DataChars
from cadw.dataframe import CadwDataFrame
from cadw.dataset import Dataset
from cadw.ts.tspq import TSPQ
from cadw.pipeline import Pipeline


def _mk_tspq_df(X: np.ndarray, tmp_path, name: str = "ds", batch_size: int = 12) -> CadwDataFrame:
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
    return np.concatenate(parts) if parts else np.array([], dtype=np.float64)


def test_tspq_step_full_contract(tmp_path):
    rng = np.random.default_rng(42)
    n = 60
    X = rng.normal(0.0, 0.2, size=(n, 3))
    X[:, 2] = 0.5 * X[:, 0] - 0.5 * X[:, 1] + rng.normal(0.0, 0.02, size=n)
    X[30] = [5.0, -5.0, 8.0]
    cols = ["x0", "x1", "x2"]

    df_single = _mk_tspq_df(X, tmp_path, "single", batch_size=n)
    df_multi = _mk_tspq_df(X, tmp_path, "multi", batch_size=12)

    # 1. Standalone + JSON roundtrip
    step = TSPQ(cols, window_size=1, n_components=2, contamination=0.1, batch_size=12)
    assert step.state_bytes() == 0

    step.fit(df_multi)
    sb = step.state_bytes()
    assert sb > 0

    # 3. Multi-batch parity (batch_size=12 vs single batch)
    pred_multi = step.predict(df_multi)
    sc_multi = _col_to_numpy(pred_multi, "anomaly_score")
    lab_multi = _col_to_numpy(pred_multi, "anomaly_label")

    pred_single = (
        TSPQ(cols, window_size=1, n_components=2, contamination=0.1)
        .fit(df_single)
        .predict(df_single)
    )
    sc_single = _col_to_numpy(pred_single, "anomaly_score")
    np.testing.assert_allclose(sc_multi, sc_single, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(sc_multi, step.predict_numpy(X), rtol=1e-12, atol=1e-12)
    assert int(lab_multi.item(30)) == 1
    assert step.state_bytes() == sb

    payload = json.loads(json.dumps(step.to_dict()))
    restored = TSPQ.from_dict(payload)
    assert restored.state_bytes() == sb
    np.testing.assert_allclose(
        sc_multi, _col_to_numpy(restored.predict(df_multi), "anomaly_score"), rtol=1e-12, atol=1e-12
    )

    # 2. Pipeline + JSON serialization (to_json / from_json)
    pipe = Pipeline()
    pipe.add_step("tspq", TSPQ(cols, window_size=1, n_components=2, contamination=0.1))
    pipe.fit(df_multi, target="x0")
    pipe_sc = _col_to_numpy(pipe.predict(df_multi), "anomaly_score")
    np.testing.assert_allclose(sc_multi, pipe_sc, rtol=1e-12, atol=1e-12)

    pipe_dir = tmp_path / "saved_tspq_pipe"
    pipe.to_json(pipe_dir)
    pipe_restored = Pipeline.from_json(pipe_dir)
    np.testing.assert_allclose(
        pipe_sc, _col_to_numpy(pipe_restored.predict(df_multi), "anomaly_score"), rtol=1e-12, atol=1e-12
    )

    # 4. MemoryGuard enforcement on Step
    tight_mg = MemoryGuard(max_memory_mb=0.0001)
    with pytest.raises(MemoryLimitExceeded):
        TSPQ(cols, window_size=10, n_components=2).fit(df_multi, memory_guard=tight_mg)

    # 5. YAML card estimate_state_bytes
    schema = df_multi._dataset.schema
    assert schema is not None
    dc = DataChars(schema, n, 24)
    est = step.estimate_state_bytes(dc)
    assert isinstance(est, int) and est >= 0