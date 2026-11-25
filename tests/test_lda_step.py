import json
import numpy as np
import pyarrow as pa
import pytest

from cadw.core.memory_guard import MemoryGuard, MemoryLimitExceeded
from cadw.core.models import DataChars
from cadw.dataframe import CadwDataFrame
from cadw.dataset import Dataset
from cadw.ml.lda import LDA
from cadw.pipeline import Pipeline


def _mk_text_df(texts: list[str], tmp_path, name: str = "ds", batch_size: int = 8) -> CadwDataFrame:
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


def test_lda_step_full_contract(tmp_path):
    t0 = ["matrix vector algebra eigenvalue linear solver"] * 12
    t1 = ["kernel memory buffer stream batch disk"] * 12
    texts = t0 + t1

    df_single = _mk_text_df(texts, tmp_path, "single", batch_size=len(texts))
    df_multi = _mk_text_df(texts, tmp_path, "multi", batch_size=6)

    # 1. Standalone + JSON roundtrip
    step = LDA(
        "text",
        n_topics=2,
        vocab_size=20,
        max_iter=5,
        n_restarts=3,
        seed=42,
        batch_size=6,
    )
    assert step.state_bytes() == 0

    step.fit(df_multi)
    sb = step.state_bytes()
    assert sb > 0

    # 3. Multi-batch parity (batch_size=6 vs single batch)
    out_multi = step.transform(df_multi)
    p0_multi = _col_to_numpy(out_multi, "topic_0")
    p1_multi = _col_to_numpy(out_multi, "topic_1")

    out_single = (
        LDA("text", n_topics=2, vocab_size=20, max_iter=5, n_restarts=3, seed=42)
        .fit(df_single)
        .transform(df_single)
    )
    np.testing.assert_allclose(p0_multi, _col_to_numpy(out_single, "topic_0"), rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(p1_multi, _col_to_numpy(out_single, "topic_1"), rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(p0_multi + p1_multi, np.ones(len(texts)), rtol=1e-10, atol=1e-10)
    assert step.state_bytes() == sb

    payload = json.loads(json.dumps(step.to_dict()))
    restored = LDA.from_dict(payload)
    assert restored.state_bytes() == sb
    np.testing.assert_allclose(
        p0_multi, _col_to_numpy(restored.transform(df_multi), "topic_0"), rtol=1e-10, atol=1e-10
    )

    # 2. Pipeline + JSON serialization (to_json / from_json)
    pipe = Pipeline()
    pipe.add_step(
        "lda",
        LDA("text", n_topics=2, vocab_size=20, max_iter=5, n_restarts=3, seed=42),
    )
    pipe.fit(df_multi)
    pipe_p0 = _col_to_numpy(pipe.transform(df_multi), "topic_0")
    np.testing.assert_allclose(p0_multi, pipe_p0, rtol=1e-10, atol=1e-10)

    pipe_dir = tmp_path / "saved_lda_pipe"
    pipe.to_json(pipe_dir)
    pipe_restored = Pipeline.from_json(pipe_dir)
    np.testing.assert_allclose(
        pipe_p0, _col_to_numpy(pipe_restored.transform(df_multi), "topic_0"), rtol=1e-10, atol=1e-10
    )

    # 4. MemoryGuard enforcement on Step
    tight_mg = MemoryGuard(max_memory_mb=0.0005)
    with pytest.raises(MemoryLimitExceeded):
        LDA("text", n_topics=10, vocab_size=500).fit(df_multi, memory_guard=tight_mg)

    # 5. YAML card estimate_state_bytes
    schema = df_multi._dataset.schema
    assert schema is not None
    dc = DataChars(n_rows=len(texts), row_size_bytes=48, schema=schema)
    est = step.estimate_state_bytes(dc)
    assert isinstance(est, int) and est >= 0
