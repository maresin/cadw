import json
import numpy as np
import pyarrow as pa
import pytest

from cadw.core.memory_guard import MemoryGuard, MemoryLimitExceeded
from cadw.core.models import DataChars
from cadw.dataframe import CadwDataFrame
from cadw.dataset import Dataset
from cadw.ml.lambdamart import LambdaMART, ndcg_at_k
from cadw.pipeline import Pipeline


def _mk_ltr_df(tmp_path, name: str = "ds", batch_size: int = 8) -> tuple[CadwDataFrame, np.ndarray]:
    rng = np.random.default_rng(42)
    n_q = 6
    docs_per_q = 6
    q_list: list[int] = []
    f0_list: list[float] = []
    f1_list: list[float] = []
    y_list: list[int] = []
    for q in range(n_q):
        rels = np.array([3, 2, 2, 1, 1, 0], dtype=np.int64)
        for d_idx in range(docs_per_q):
            rel = int(rels[d_idx])
            q_list.append(q)
            f0_list.append(float(rel) + float(rng.normal(0.0, 0.1)))
            f1_list.append(0.5 * float(rel) + float(rng.normal(0.0, 0.1)))
            y_list.append(rel)

    schema = pa.schema([
        pa.field("q", pa.int64(), nullable=True),
        pa.field("f0", pa.float64(), nullable=True),
        pa.field("f1", pa.float64(), nullable=True),
        pa.field("y", pa.int64(), nullable=True),
    ])
    n = len(q_list)
    batches = [
        pa.RecordBatch.from_arrays(
            [
                pa.array(q_list[i:i + batch_size], type=pa.int64()),
                pa.array(f0_list[i:i + batch_size], type=pa.float64()),
                pa.array(f1_list[i:i + batch_size], type=pa.float64()),
                pa.array(y_list[i:i + batch_size], type=pa.int64()),
            ],
            schema=schema,
        )
        for i in range(0, n, batch_size)
    ]
    ds = Dataset.from_batches(schema, batches, str(tmp_path / name))
    X_mat = np.column_stack([f0_list, f1_list])
    return CadwDataFrame(ds), X_mat


def _col_to_numpy(df: CadwDataFrame, col: str) -> np.ndarray:
    parts = [b.column(col).to_numpy() for b in df._iter_filtered_batches()]
    return np.concatenate(parts) if parts else np.array([], dtype=np.float64)


def test_lambdamart_step_full_contract(tmp_path):
    df_single, X = _mk_ltr_df(tmp_path, "single", batch_size=36)
    df_multi, _ = _mk_ltr_df(tmp_path, "multi", batch_size=9)
    cols = ["f0", "f1"]

    # 1. Standalone + JSON roundtrip + Pattern C predict_numpy
    step = LambdaMART(cols, "y", "q", n_estimators=5, max_depth=2, bins=8, batch_size=9)
    assert step.state_bytes() == 0

    step.fit(df_multi)
    sb = step.state_bytes()
    assert sb > 0
    assert step.model_ is not None

    # Pattern C: predict_numpy == LambdaMARTModel.predict_numpy
    np_preds = step.predict_numpy(X)
    np.testing.assert_allclose(np_preds, step.model_.predict_numpy(X))

    # 3. Multi-batch parity (batch_size=9 vs single batch)
    scores_multi = _col_to_numpy(step.predict(df_multi), "score")
    scores_single = _col_to_numpy(
        LambdaMART(cols, "y", "q", n_estimators=5, max_depth=2, bins=8)
        .fit(df_single)
        .predict(df_single),
        "score",
    )
    np.testing.assert_allclose(scores_multi, scores_single, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(scores_multi, np_preds, rtol=1e-12, atol=1e-12)
    y_all = _col_to_numpy(df_multi, "y")
    assert ndcg_at_k(y_all[:6], scores_multi[:6], k=6) > 0.85
    assert step.state_bytes() == sb

    payload = json.loads(json.dumps(step.to_dict()))
    restored = LambdaMART.from_dict(payload)
    assert restored.state_bytes() == sb
    np.testing.assert_allclose(
        scores_multi, _col_to_numpy(restored.predict(df_multi), "score")
    )

    # 2. Pipeline + JSON serialization (to_json / from_json)
    pipe = Pipeline()
    pipe.add_step(
        "lm",
        LambdaMART(cols, None, "q", n_estimators=5, max_depth=2, bins=8),
    )
    pipe.fit(df_multi, target="y")
    pipe_scores = _col_to_numpy(pipe.predict(df_multi), "score")
    np.testing.assert_allclose(scores_multi, pipe_scores, rtol=1e-12, atol=1e-12)

    pipe_dir = tmp_path / "saved_lm_pipe"
    pipe.to_json(pipe_dir)
    pipe_restored = Pipeline.from_json(pipe_dir)
    np.testing.assert_allclose(
        pipe_scores, _col_to_numpy(pipe_restored.predict(df_multi), "score")
    )

    # 4. MemoryGuard enforcement on Step
    tight_mg = MemoryGuard(max_memory_mb=0.0001)
    with pytest.raises(MemoryLimitExceeded):
        LambdaMART(cols, "y", "q", n_estimators=5, bins=16).fit(
            df_multi, memory_guard=tight_mg
        )

    # 5. YAML card estimate_state_bytes
    schema = df_multi._dataset.schema
    assert schema is not None
    dc = DataChars(n_rows=36, row_size_bytes=32, schema=schema)
    est = step.estimate_state_bytes(dc)
    assert isinstance(est, int) and est >= 0
