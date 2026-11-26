import json
import numpy as np
import pyarrow as pa
import pytest

from cadw.core.memory_guard import MemoryGuard, MemoryLimitExceeded
from cadw.core.models import DataChars
from cadw.dataframe import CadwDataFrame
from cadw.dataset import Dataset
from cadw.ml.s2g import S2G
from cadw.pipeline import Pipeline


def _mk_s2g_df(y: np.ndarray, tmp_path, name: str = "ds", batch_size: int = 20) -> CadwDataFrame:
    schema = pa.schema([pa.field("v", pa.float64(), nullable=True)])
    batches = [
        pa.RecordBatch.from_arrays(
            [pa.array(y[i:i + batch_size], type=pa.float64())],
            schema=schema,
        )
        for i in range(0, len(y), batch_size)
    ]
    ds = Dataset.from_batches(schema, batches, str(tmp_path / name))
    return CadwDataFrame(ds)


def _col_to_numpy(df: CadwDataFrame, col: str) -> np.ndarray:
    parts = [b.column(col).to_numpy() for b in df._iter_filtered_batches()]
    return np.concatenate(parts) if parts else np.array([], dtype=np.float64)


def test_s2g_step_full_contract(tmp_path):
    n = 120
    t = np.linspace(0.0, 10.0 * np.pi, n)
    y = np.sin(t)
    y.put(60, 8.0)

    df_single = _mk_s2g_df(y, tmp_path, "single", batch_size=n)
    df_multi = _mk_s2g_df(y, tmp_path, "multi", batch_size=30)

    # 1. Standalone + JSON roundtrip
    step = S2G(
        "v",
        window_size=12,
        query_window_size=18,
        n_nodes=12,
        contamination=0.15,
        io_batch_size=30,
    )
    assert step.state_bytes() == 0

    step.fit(df_multi)
    sb = step.state_bytes()
    assert sb > 0

    # 3. Multi-batch parity (batch_size=30 vs single batch)
    pred_multi = step.predict(df_multi)
    sc_multi = _col_to_numpy(pred_multi, "anomaly_score")
    lab_multi = _col_to_numpy(pred_multi, "anomaly_label")

    pred_single = (
        S2G(
            "v",
            window_size=12,
            query_window_size=18,
            n_nodes=12,
            contamination=0.15,
        )
        .fit(df_single)
        .predict(df_single)
    )
    sc_single = _col_to_numpy(pred_single, "anomaly_score")
    np.testing.assert_allclose(sc_multi, sc_single, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(sc_multi, step.predict_numpy(y), rtol=1e-12, atol=1e-12)
    assert int(lab_multi.max()) == 1
    assert step.state_bytes() == sb

    payload = json.loads(json.dumps(step.to_dict()))
    restored = S2G.from_dict(payload)
    assert restored.state_bytes() == sb
    np.testing.assert_allclose(
        sc_multi, _col_to_numpy(restored.predict(df_multi), "anomaly_score"), rtol=1e-12, atol=1e-12
    )

    # 2. Pipeline + JSON serialization (to_json / from_json)
    pipe = Pipeline()
    pipe.add_step(
        "s2g",
        S2G(
            None,
            window_size=12,
            query_window_size=18,
            n_nodes=12,
            contamination=0.15,
            io_batch_size=30,
        ),
    )
    pipe.fit(df_multi, target="v")
    pipe_sc = _col_to_numpy(pipe.predict(df_multi), "anomaly_score")
    np.testing.assert_allclose(sc_multi, pipe_sc, rtol=1e-12, atol=1e-12)

    pipe_dir = tmp_path / "saved_s2g_pipe"
    pipe.to_json(pipe_dir)
    pipe_restored = Pipeline.from_json(pipe_dir)
    np.testing.assert_allclose(
        pipe_sc, _col_to_numpy(pipe_restored.predict(df_multi), "anomaly_score"), rtol=1e-12, atol=1e-12
    )

    # 4. MemoryGuard enforcement on Step
    tight_mg = MemoryGuard(max_memory_mb=0.0001)
    with pytest.raises(MemoryLimitExceeded):
        S2G("v", window_size=50, query_window_size=75, n_nodes=50).fit(
            df_multi, memory_guard=tight_mg
        )

    # 5. YAML card estimate_state_bytes
    schema = df_multi._dataset.schema
    assert schema is not None
    dc = DataChars(schema, n, 8)
    est = step.estimate_state_bytes(dc)
    assert isinstance(est, int) and est >= 0
