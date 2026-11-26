import json
import numpy as np
import pyarrow as pa
import pytest

from cadw.core.memory_guard import MemoryGuard, MemoryLimitExceeded
from cadw.core.models import DataChars
from cadw.dataframe import CadwDataFrame
from cadw.dataset import Dataset
from cadw.ml.patch_memory_ad import PatchMemoryAD
from cadw.pipeline import Pipeline


def _mk_pma_df(y: np.ndarray, tmp_path, name: str = "ds", batch_size: int = 16) -> CadwDataFrame:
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


def test_patch_memory_ad_step_full_contract(tmp_path):
    rng = np.random.default_rng(42)
    n = 100
    y = np.sin(np.linspace(0.0, 6.0 * np.pi, n)) + rng.normal(0.0, 0.05, size=n)
    y.put(50, 25.0)

    df_single = _mk_pma_df(y, tmp_path, "single", batch_size=n)
    df_multi = _mk_pma_df(y, tmp_path, "multi", batch_size=20)

    # 1. Standalone + JSON roundtrip
    step = PatchMemoryAD(
        "v",
        window_size=12,
        patch_len=4,
        hidden_size=16,
        latent_size=8,
        n_memory=8,
        n_epochs=4,
        contamination=0.15,
        random_state=42,
        batch_size=20,
    )
    assert step.state_bytes() == 0

    step.fit(df_multi)
    sb = step.state_bytes()
    assert sb > 0

    # 3. Multi-batch parity (batch_size=20 vs single batch)
    pred_multi = step.predict(df_multi)
    sc_multi = _col_to_numpy(pred_multi, "anomaly_score")
    lab_multi = _col_to_numpy(pred_multi, "anomaly_label")

    pred_single = (
        PatchMemoryAD(
            "v",
            window_size=12,
            patch_len=4,
            hidden_size=16,
            latent_size=8,
            n_memory=8,
            n_epochs=4,
            contamination=0.15,
            random_state=42,
        )
        .fit(df_single)
        .predict(df_single)
    )
    sc_single = _col_to_numpy(pred_single, "anomaly_score")
    np.testing.assert_allclose(sc_multi, sc_single, rtol=1e-12, atol=1e-12)
    assert int(lab_multi[50]) == 1
    assert step.state_bytes() == sb

    payload = json.loads(json.dumps(step.to_dict()))
    restored = PatchMemoryAD.from_dict(payload)
    assert restored.state_bytes() == sb
    np.testing.assert_allclose(
        sc_multi, _col_to_numpy(restored.predict(df_multi), "anomaly_score"), rtol=1e-12, atol=1e-12
    )

    # 2. Pipeline + JSON serialization (to_json / from_json)
    pipe = Pipeline()
    pipe.add_step(
        "pma",
        PatchMemoryAD(
            None,
            window_size=12,
            patch_len=4,
            hidden_size=16,
            latent_size=8,
            n_memory=8,
            n_epochs=4,
            contamination=0.15,
            random_state=42,
            batch_size=20,
        ),
    )
    pipe.fit(df_multi, target="v")
    pipe_sc = _col_to_numpy(pipe.predict(df_multi), "anomaly_score")
    np.testing.assert_allclose(sc_multi, pipe_sc, rtol=1e-12, atol=1e-12)

    pipe_dir = tmp_path / "saved_pma_pipe"
    pipe.to_json(pipe_dir)
    pipe_restored = Pipeline.from_json(pipe_dir)
    np.testing.assert_allclose(
        pipe_sc, _col_to_numpy(pipe_restored.predict(df_multi), "anomaly_score"), rtol=1e-12, atol=1e-12
    )

    # 4. MemoryGuard enforcement on Step
    tight_mg = MemoryGuard(max_memory_mb=0.0001)
    with pytest.raises(MemoryLimitExceeded):
        PatchMemoryAD("v", window_size=50, patch_len=10, n_memory=100).fit(
            df_multi, memory_guard=tight_mg
        )

    # 5. YAML card estimate_state_bytes
    schema = df_multi._dataset.schema
    assert schema is not None
    dc = DataChars(n_rows=n, row_size_bytes=8, schema=schema)
    est = step.estimate_state_bytes(dc)
    assert isinstance(est, int) and est >= 0
