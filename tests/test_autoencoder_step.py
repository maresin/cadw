import json
import numpy as np
import pyarrow as pa
import pytest

from cadw.core.memory_guard import MemoryGuard, MemoryLimitExceeded
from cadw.core.models import DataChars
from cadw.dataframe import CadwDataFrame
from cadw.dataset import Dataset
from cadw.ml.autoencoder import Autoencoder
from cadw.pipeline import Pipeline


def _mk_series_df(y: np.ndarray, tmp_path, name: str = "ds", batch_size: int = 20) -> CadwDataFrame:
    schema = pa.schema([pa.field("y", pa.float64(), nullable=True)])
    batches = [
        pa.RecordBatch.from_arrays([pa.array(y[i:i + batch_size])], schema=schema)
        for i in range(0, len(y), batch_size)
    ]
    ds = Dataset.from_batches(schema, batches, str(tmp_path / name))
    return CadwDataFrame(ds)


def _col_to_numpy(df: CadwDataFrame, col: str) -> np.ndarray:
    parts = [b.column(col).to_numpy() for b in df._iter_filtered_batches()]
    return np.concatenate(parts) if parts else np.array([], dtype=np.float64)


def test_autoencoder_step_full_contract(tmp_path):
    rng = np.random.default_rng(7)
    t = np.linspace(0, 8 * np.pi, 120)
    y = np.sin(t) + rng.normal(0.0, 0.05, size=120)
    y = y + np.where(np.arange(120) == 72, 12.0, 0.0)  # clear spike anomaly
    
    df_single = _mk_series_df(y, tmp_path, "single", batch_size=120)
    df_multi = _mk_series_df(y, tmp_path, "multi", batch_size=15)

    # 1. Standalone + JSON roundtrip
    step = Autoencoder(
        "y",
        window_size=16,
        hidden_size=12,
        latent_size=4,
        n_epochs=5,
        batch_size=16,
        random_state=42,
        io_batch_size=15,
    )
    assert step.state_bytes() == 0

    step.fit(df_multi)
    sb = step.state_bytes()
    assert sb > 0

    # 3. Multi-batch parity (batch_size=15 vs single batch)
    pred_multi = step.predict(df_multi)
    scores_multi = _col_to_numpy(pred_multi, "anomaly_score")
    labels_multi = _col_to_numpy(pred_multi, "anomaly_label")

    pred_single = (
        Autoencoder(
            "y",
            window_size=16,
            hidden_size=12,
            latent_size=4,
            n_epochs=5,
            batch_size=16,
            random_state=42,
        )
        .fit(df_single)
        .predict(df_single)
    )
    scores_single = _col_to_numpy(pred_single, "anomaly_score")
    np.testing.assert_allclose(scores_multi, scores_single, rtol=1e-10, atol=1e-10)
    assert float(scores_multi.take(72)) > float(np.median(scores_multi)) * 5.0
    assert set(labels_multi.tolist()).issubset({0, 1})
    assert step.state_bytes() == sb

    payload = json.loads(json.dumps(step.to_dict()))
    restored = Autoencoder.from_dict(payload)
    assert restored.state_bytes() == sb
    np.testing.assert_allclose(
        scores_multi, _col_to_numpy(restored.predict(df_multi), "anomaly_score")
    )

    # 2. Pipeline + JSON serialization (to_json / from_json)
    pipe = Pipeline()
    pipe.add_step(
        "ae",
        Autoencoder(
            "y",
            window_size=16,
            hidden_size=12,
            latent_size=4,
            n_epochs=5,
            batch_size=16,
            random_state=42,
        ),
    )
    pipe.fit(df_multi, target="y")
    pipe_scores = _col_to_numpy(pipe.predict(df_multi), "anomaly_score")
    np.testing.assert_allclose(scores_multi, pipe_scores, rtol=1e-10, atol=1e-10)

    pipe_dir = tmp_path / "saved_ae_pipe"
    pipe.to_json(pipe_dir)
    pipe_restored = Pipeline.from_json(pipe_dir)
    np.testing.assert_allclose(
        pipe_scores, _col_to_numpy(pipe_restored.predict(df_multi), "anomaly_score")
    )

    # 4. MemoryGuard enforcement on Step
    tight_mg = MemoryGuard(max_memory_mb=0.001)
    with pytest.raises(MemoryLimitExceeded):
        Autoencoder("y", window_size=16, hidden_size=32, latent_size=8, n_epochs=2).fit(
            df_multi, memory_guard=tight_mg
        )

    # 5. YAML card estimate_state_bytes
    dc = DataChars(schema=df_multi._dataset.schema, n_rows=120, row_size_bytes=8)
    est = step.estimate_state_bytes(dc)
    assert isinstance(est, int) and est >= 0