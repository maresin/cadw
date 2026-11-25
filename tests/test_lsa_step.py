import json
import numpy as np
import pyarrow as pa
import pytest

from cadw.core.memory_guard import MemoryGuard, MemoryLimitExceeded
from cadw.core.models import DataChars
from cadw.dataframe import CadwDataFrame
from cadw.dataset import Dataset
from cadw.ml.lsa import LSA
from cadw.pipeline import Pipeline


def _mk_lsa_df(texts: list[str], tmp_path, name: str = "ds", batch_size: int = 6) -> CadwDataFrame:
    schema = pa.schema([pa.field("text", pa.string(), nullable=True)])
    batches = [
        pa.RecordBatch.from_arrays(
            [pa.array(texts[i:i + batch_size], type=pa.string())],
            schema=schema,
        )
        for i in range(0, len(texts), batch_size)
    ]
    ds = Dataset.from_batches(schema, batches, str(tmp_path / name))
    return CadwDataFrame(ds)


def _col_to_numpy(df: CadwDataFrame, col: str) -> np.ndarray:
    parts = [b.column(col).to_numpy() for b in df._iter_filtered_batches()]
    return np.concatenate(parts) if parts else np.array([], dtype=np.float64)


def test_lsa_step_full_contract(tmp_path):
    docs = (
        ["matrix vector algebra eigenvalue linear solver"] * 12
        + ["kernel memory buffer stream batch disk"] * 8
        + ["graph cluster distance metric tree node"] * 4
    )

    df_single = _mk_lsa_df(docs, tmp_path, "single", batch_size=len(docs))
    df_multi = _mk_lsa_df(docs, tmp_path, "multi", batch_size=6)

    # 1. Standalone + JSON roundtrip
    step = LSA("text", n_components=2, vocab_size=20, seed=42, batch_size=6)
    assert step.state_bytes() == 0

    step.fit(df_multi)
    sb = step.state_bytes()
    assert sb > 0
    assert step.n_components_ == 2

    # 3. Multi-batch parity (batch_size=6 vs single batch, up to SVD sign)
    out_multi = step.transform(df_multi)
    z0_multi = _col_to_numpy(out_multi, "lsa_0")
    z1_multi = _col_to_numpy(out_multi, "lsa_1")

    single_step = LSA("text", n_components=2, vocab_size=20, seed=42).fit(df_single)
    out_single = single_step.transform(df_single)
    assert step.singular_values_ is not None and single_step.singular_values_ is not None
    np.testing.assert_allclose(step.singular_values_, single_step.singular_values_, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(np.abs(z0_multi), np.abs(_col_to_numpy(out_single, "lsa_0")), rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(np.abs(z1_multi), np.abs(_col_to_numpy(out_single, "lsa_1")), rtol=1e-10, atol=1e-10)
    assert step.state_bytes() == sb

    payload = json.loads(json.dumps(step.to_dict()))
    restored = LSA.from_dict(payload)
    assert restored.state_bytes() == sb
    np.testing.assert_allclose(
        z0_multi, _col_to_numpy(restored.transform(df_multi), "lsa_0"), rtol=1e-10, atol=1e-10
    )

    # 2. Pipeline + JSON serialization (to_json / from_json)
    pipe = Pipeline()
    pipe.add_step("lsa", LSA("text", n_components=2, vocab_size=20, seed=42))
    pipe.fit(df_multi)
    pipe_z0 = _col_to_numpy(pipe.transform(df_multi), "lsa_0")
    np.testing.assert_allclose(z0_multi, pipe_z0, rtol=1e-10, atol=1e-10)

    pipe_dir = tmp_path / "saved_lsa_pipe"
    pipe.to_json(pipe_dir)
    pipe_restored = Pipeline.from_json(pipe_dir)
    np.testing.assert_allclose(
        pipe_z0, _col_to_numpy(pipe_restored.transform(df_multi), "lsa_0"), rtol=1e-10, atol=1e-10
    )

    # 4. MemoryGuard enforcement on Step
    tight_mg = MemoryGuard(max_memory_mb=0.0005)
    with pytest.raises(MemoryLimitExceeded):
        LSA("text", n_components=5, vocab_size=500).fit(df_multi, memory_guard=tight_mg)

    # 5. YAML card estimate_state_bytes
    schema = df_multi._dataset.schema
    assert schema is not None
    dc = DataChars(n_rows=len(docs), row_size_bytes=48, schema=schema)
    est = step.estimate_state_bytes(dc)
    assert isinstance(est, int) and est >= 0
