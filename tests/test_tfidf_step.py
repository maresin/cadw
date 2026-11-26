import json
import numpy as np
import pyarrow as pa
import pytest

from cadw.core.memory_guard import MemoryGuard, MemoryLimitExceeded
from cadw.core.models import DataChars
from cadw.dataframe import CadwDataFrame
from cadw.dataset import Dataset
from cadw.ml.tfidf import TfidfVectorizer
from cadw.pipeline import Pipeline


def _mk_tfidf_df(docs: list[str], tmp_path, name: str = "ds", batch_size: int = 3) -> CadwDataFrame:
    schema = pa.schema([pa.field("text", pa.string(), nullable=True)])
    batches = [
        pa.RecordBatch.from_arrays(
            [pa.array(docs[i:i + batch_size], type=pa.string())],
            schema=schema,
        )
        for i in range(0, len(docs), batch_size)
    ]
    ds = Dataset.from_batches(schema, batches, str(tmp_path / name))
    return CadwDataFrame(ds)


def _df_to_matrix(df: CadwDataFrame, cols: list[str]) -> np.ndarray:
    parts = [
        np.column_stack([b.column(c).to_numpy() for c in cols])
        for b in df._iter_filtered_batches()
    ]
    return np.vstack(parts) if parts else np.empty((0, len(cols)), dtype=np.float64)


def test_tfidf_vectorizer_step_full_contract(tmp_path):
    docs = [
        "machine learning streaming out of core",
        "streaming data processing pipelines",
        "out of core matrix factorization",
        "machine learning algorithms scale",
        "data pipelines and streaming analytics",
        "scalable out of core models",
    ]
    df_single = _mk_tfidf_df(docs, tmp_path, "single", batch_size=len(docs))
    df_multi = _mk_tfidf_df(docs, tmp_path, "multi", batch_size=2)

    # 1. Standalone + JSON roundtrip
    step = TfidfVectorizer("text", vocab_size=6, sublinear_tf=True, norm="l2", batch_size=2)
    assert step.state_bytes() == 0

    step.fit(df_multi)
    sb = step.state_bytes()
    assert sb > 0
    assert step.vocab_ is not None
    V = len(step.vocab_)
    out_cols = [f"c{j}" for j in range(V)]

    # 3. Multi-batch parity (batch_size=2 vs single batch)
    mat_multi = _df_to_matrix(step.transform(df_multi), out_cols)
    mat_single = _df_to_matrix(
        TfidfVectorizer("text", vocab_size=6, sublinear_tf=True, norm="l2")
        .fit(df_single)
        .transform(df_single),
        out_cols,
    )
    np.testing.assert_allclose(mat_multi, mat_single, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(mat_multi, step.transform_numpy(docs), rtol=1e-12, atol=1e-12)
    assert step.state_bytes() == sb

    payload = json.loads(json.dumps(step.to_dict()))
    restored = TfidfVectorizer.from_dict(payload)
    assert restored.state_bytes() == sb
    np.testing.assert_allclose(
        mat_multi, _df_to_matrix(restored.transform(df_multi), out_cols), rtol=1e-12, atol=1e-12
    )

    # 2. Pipeline + JSON serialization (to_json / from_json)
    pipe = Pipeline()
    pipe.add_step("tfidf", TfidfVectorizer("text", vocab_size=6, sublinear_tf=True, norm="l2"))
    pipe.fit(df_multi)
    pipe_mat = _df_to_matrix(pipe.transform(df_multi), out_cols)
    np.testing.assert_allclose(mat_multi, pipe_mat, rtol=1e-12, atol=1e-12)

    pipe_dir = tmp_path / "saved_tfidf_pipe"
    pipe.to_json(pipe_dir)
    pipe_restored = Pipeline.from_json(pipe_dir)
    np.testing.assert_allclose(
        pipe_mat, _df_to_matrix(pipe_restored.transform(df_multi), out_cols), rtol=1e-12, atol=1e-12
    )

    # 4. MemoryGuard enforcement on Step
    tight_mg = MemoryGuard(max_memory_mb=0.0001)
    with pytest.raises(MemoryLimitExceeded):
        TfidfVectorizer("text", vocab_size=100).fit(df_multi, memory_guard=tight_mg)

    # 5. YAML card estimate_state_bytes
    schema = df_multi._dataset.schema
    assert schema is not None
    dc = DataChars(schema, len(docs), 40)
    est = step.estimate_state_bytes(dc)
    assert isinstance(est, int) and est >= 0
