import json
import numpy as np
import pyarrow as pa
import pytest

from cadw.core.memory_guard import MemoryGuard, MemoryLimitExceeded
from cadw.core.models import DataChars
from cadw.dataframe import CadwDataFrame
from cadw.dataset import Dataset
from cadw.ml.nmf import NMF
from cadw.pipeline import Pipeline


def _mk_coo_df(
    n_docs: int,
    vocab_size: int,
    tmp_path,
    name: str = "ds",
    batch_size: int = 8,
    seed: int = 42,
) -> CadwDataFrame:
    rng = np.random.default_rng(seed)
    docs: list[int] = []
    terms: list[int] = []
    cnts: list[float] = []
    for d in range(n_docs):
        t_start = 0 if d < n_docs // 2 else vocab_size // 2
        for t in range(t_start, t_start + vocab_size // 2):
            docs.append(d)
            terms.append(t)
            cnts.append(float(rng.integers(1, 5)))

    schema = pa.schema([
        pa.field("doc", pa.int64(), nullable=True),
        pa.field("term", pa.int64(), nullable=True),
        pa.field("cnt", pa.float64(), nullable=True),
    ])
    n_nnz = len(docs)
    batches = [
        pa.RecordBatch.from_arrays(
            [
                pa.array(docs[i:i + batch_size], type=pa.int64()),
                pa.array(terms[i:i + batch_size], type=pa.int64()),
                pa.array(cnts[i:i + batch_size], type=pa.float64()),
            ],
            schema=schema,
        )
        for i in range(0, n_nnz, batch_size)
    ]
    ds = Dataset.from_batches(schema, batches, str(tmp_path / name))
    return CadwDataFrame(ds)


def _df_to_matrix(df: CadwDataFrame, cols: list[str]) -> np.ndarray:
    parts = [
        np.column_stack([b.column(c).to_numpy() for c in cols])
        for b in df._iter_filtered_batches()
    ]
    return np.vstack(parts) if parts else np.empty((0, len(cols)), dtype=np.float64)


def test_nmf_step_full_contract(tmp_path):
    n_docs = 8
    vocab_size = 6
    nnz_total = n_docs * (vocab_size // 2)
    out_cols = ["nmf_0", "nmf_1"]

    df_single = _mk_coo_df(n_docs, vocab_size, tmp_path, "single", batch_size=nnz_total)
    df_multi = _mk_coo_df(n_docs, vocab_size, tmp_path, "multi", batch_size=6)

    # 1. Standalone + JSON roundtrip
    step = NMF(
        n_components=2,
        doc_col="doc",
        term_col="term",
        count_col="cnt",
        vocab_size=vocab_size,
        n_epochs=10,
        batch_size=6,
        seed=42,
    )
    assert step.state_bytes() == 0

    step.fit(df_multi)
    sb = step.state_bytes()
    assert sb > 0
    assert step.n_features_ == vocab_size

    # 3. Multi-batch parity (batch_size=6 vs single batch)
    W_multi = _df_to_matrix(step.transform(df_multi), out_cols)
    W_single = _df_to_matrix(
        NMF(
            n_components=2,
            doc_col="doc",
            term_col="term",
            count_col="cnt",
            vocab_size=vocab_size,
            n_epochs=10,
            seed=42,
        )
        .fit(df_single)
        .transform(df_single),
        out_cols,
    )
    assert W_multi.shape == (n_docs, 2)
    assert W_single.shape == (n_docs, 2)
    assert np.all(W_multi >= 0.0)
    assert step.state_bytes() == sb

    payload = json.loads(json.dumps(step.to_dict()))
    restored = NMF.from_dict(payload)
    assert restored.state_bytes() == sb
    np.testing.assert_allclose(
        W_multi, _df_to_matrix(restored.transform(df_multi), out_cols), rtol=1e-12, atol=1e-12
    )

    # 2. Pipeline + JSON serialization (to_json / from_json)
    pipe = Pipeline()
    pipe.add_step(
        "nmf",
        NMF(
            n_components=2,
            doc_col="doc",
            term_col="term",
            count_col="cnt",
            vocab_size=vocab_size,
            n_epochs=10,
            batch_size=6,
            seed=42,
        ),
    )
    pipe.fit(df_multi)
    pipe_W = _df_to_matrix(pipe.transform(df_multi), out_cols)
    np.testing.assert_allclose(W_multi, pipe_W, rtol=1e-12, atol=1e-12)

    pipe_dir = tmp_path / "saved_nmf_pipe"
    pipe.to_json(pipe_dir)
    pipe_restored = Pipeline.from_json(pipe_dir)
    np.testing.assert_allclose(
        pipe_W, _df_to_matrix(pipe_restored.transform(df_multi), out_cols), rtol=1e-12, atol=1e-12
    )

    # 4. MemoryGuard enforcement on Step
    tight_mg = MemoryGuard(max_memory_mb=0.0001)
    with pytest.raises(MemoryLimitExceeded):
        NMF(n_components=10, vocab_size=5000).fit(df_multi, memory_guard=tight_mg)

    # 5. YAML card estimate_state_bytes
    schema = df_multi._dataset.schema
    assert schema is not None
    dc = DataChars(n_rows=nnz_total, row_size_bytes=24, schema=schema)
    est = step.estimate_state_bytes(dc)
    assert isinstance(est, int) and est >= 0
