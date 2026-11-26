import json
import numpy as np
import pyarrow as pa
import pytest

from cadw.core.memory_guard import MemoryGuard, MemoryLimitExceeded
from cadw.core.models import DataChars
from cadw.dataframe import CadwDataFrame
from cadw.dataset import Dataset
from cadw.ml.pairwise_logistic import PairwiseLogistic
from cadw.pipeline import Pipeline


def _mk_ltr_df(
    qid: np.ndarray,
    X: np.ndarray,
    rel: np.ndarray,
    tmp_path,
    name: str = "ds",
    batch_size: int = 8,
) -> CadwDataFrame:
    schema = pa.schema([
        pa.field("qid", pa.int64(), nullable=True),
        pa.field("x0", pa.float64(), nullable=True),
        pa.field("x1", pa.float64(), nullable=True),
        pa.field("rel", pa.float64(), nullable=True),
    ])
    batches = [
        pa.RecordBatch.from_arrays(
            [
                pa.array(qid[i:i + batch_size], type=pa.int64()),
                pa.array(X[i:i + batch_size, 0], type=pa.float64()),
                pa.array(X[i:i + batch_size, 1], type=pa.float64()),
                pa.array(rel[i:i + batch_size], type=pa.float64()),
            ],
            schema=schema,
        )
        for i in range(0, len(rel), batch_size)
    ]
    ds = Dataset.from_batches(schema, batches, str(tmp_path / name))
    return CadwDataFrame(ds)


def _col_to_numpy(df: CadwDataFrame, col: str) -> np.ndarray:
    parts = [b.column(col).to_numpy() for b in df._iter_filtered_batches()]
    return np.concatenate(parts) if parts else np.array([], dtype=np.float64)


def test_pairwise_logistic_step_full_contract(tmp_path):
    rng = np.random.default_rng(42)
    n_queries = 6
    per_q = 5
    n = n_queries * per_q
    qid = np.repeat(np.arange(n_queries, dtype=np.int64), per_q)
    X = rng.normal(0.0, 1.0, size=(n, 2))
    rel = np.round(2.0 * X[:, 0] - 1.5 * X[:, 1], 2)
    cols = ["x0", "x1"]

    df_single = _mk_ltr_df(qid, X, rel, tmp_path, "single", batch_size=n)
    df_multi = _mk_ltr_df(qid, X, rel, tmp_path, "multi", batch_size=7)

    # 1. Standalone + JSON roundtrip
    step = PairwiseLogistic(
        cols, "qid", "rel", sigma=1.0, n_epochs=15, lr=0.1, batch_size=7
    )
    assert step.state_bytes() == 0

    step.fit(df_multi)
    sb = step.state_bytes()
    assert sb > 0
    assert step.n_queries_ == n_queries

    # 3. Multi-batch parity (batch_size=7 vs single batch)
    scores_multi = _col_to_numpy(step.predict(df_multi), "rel_score")
    scores_single = _col_to_numpy(
        PairwiseLogistic(cols, "qid", "rel", sigma=1.0, n_epochs=15, lr=0.1)
        .fit(df_single)
        .predict(df_single),
        "rel_score",
    )
    np.testing.assert_allclose(scores_multi, scores_single, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(scores_multi, step.predict_numpy(X), rtol=1e-12, atol=1e-12)
    assert step.state_bytes() == sb

    payload = json.loads(json.dumps(step.to_dict()))
    restored = PairwiseLogistic.from_dict(payload)
    assert restored.state_bytes() == sb
    np.testing.assert_allclose(
        scores_multi, _col_to_numpy(restored.predict(df_multi), "rel_score")
    )

    # 2. Pipeline + JSON serialization (to_json / from_json)
    pipe = Pipeline()
    pipe.add_step(
        "ranknet",
        PairwiseLogistic(cols, "qid", None, sigma=1.0, n_epochs=15, lr=0.1),
    )
    pipe.fit(df_multi, target="rel")
    pipe_scores = _col_to_numpy(pipe.predict(df_multi), "rel_score")
    np.testing.assert_allclose(scores_multi, pipe_scores, rtol=1e-12, atol=1e-12)

    pipe_dir = tmp_path / "saved_ranknet_pipe"
    pipe.to_json(pipe_dir)
    pipe_restored = Pipeline.from_json(pipe_dir)
    np.testing.assert_allclose(
        pipe_scores, _col_to_numpy(pipe_restored.predict(df_multi), "rel_score")
    )

    # 4. MemoryGuard enforcement on Step
    tight_mg = MemoryGuard(max_memory_mb=0.0001)
    with pytest.raises(MemoryLimitExceeded):
        PairwiseLogistic(cols, "qid", "rel", max_query_size=2000).fit(
            df_multi, memory_guard=tight_mg
        )

    # 5. YAML card estimate_state_bytes
    schema = df_multi._dataset.schema
    assert schema is not None
    dc = DataChars(n_rows=n, row_size_bytes=32, schema=schema)
    est = step.estimate_state_bytes(dc)
    assert isinstance(est, int) and est >= 0
