import json
import numpy as np
import pyarrow as pa
import pytest

from cadw.core.memory_guard import MemoryGuard, MemoryLimitExceeded
from cadw.core.models import DataChars
from cadw.dataframe import CadwDataFrame
from cadw.dataset import Dataset
from cadw.ml.lof import LOF
from cadw.pipeline import Pipeline


def _mk_lof_df(X: np.ndarray, tmp_path, name: str = "ds", batch_size: int = 8) -> CadwDataFrame:
    schema = pa.schema([
        pa.field("x0", pa.float64(), nullable=True),
        pa.field("x1", pa.float64(), nullable=True),
    ])
    batches = [
        pa.RecordBatch.from_arrays(
            [pa.array(X[i:i + batch_size, 0]), pa.array(X[i:i + batch_size, 1])],
            schema=schema,
        )
        for i in range(0, len(X), batch_size)
    ]
    ds = Dataset.from_batches(schema, batches, str(tmp_path / name))
    return CadwDataFrame(ds)


def _col_to_numpy(df: CadwDataFrame, col: str) -> np.ndarray:
    parts = [b.column(col).to_numpy() for b in df._iter_filtered_batches()]
    return np.concatenate(parts) if parts else np.array([], dtype=np.float64)


def test_lof_step_full_contract(tmp_path):
    rng = np.random.default_rng(42)
    X_in = rng.normal(loc=0.0, scale=0.2, size=(24, 2))
    X_out = np.array([[8.0, 8.0], [-8.0, -8.0]], dtype=np.float64)
    X_all = np.vstack([X_in, X_out])
    cols = ["x0", "x1"]

    df_train_single = _mk_lof_df(X_in, tmp_path, "tr_single", batch_size=24)
    df_train_multi = _mk_lof_df(X_in, tmp_path, "tr_multi", batch_size=6)
    df_query_single = _mk_lof_df(X_all, tmp_path, "q_single", batch_size=26)
    df_query_multi = _mk_lof_df(X_all, tmp_path, "q_multi", batch_size=6)

    # 1. Standalone + JSON roundtrip
    step = LOF(cols, k=5, contamination="auto", batch_size=6)
    assert step.state_bytes() == 0

    step.fit(df_train_multi)
    sb = step.state_bytes()
    assert sb > 0

    # 3. Multi-batch parity (batch_size=6 vs single batch)
    pred_multi = step.predict(df_query_multi)
    scores_multi = _col_to_numpy(pred_multi, "lof_score")
    labels_multi = _col_to_numpy(pred_multi, "is_outlier")

    pred_single = (
        LOF(cols, k=5, contamination="auto")
        .fit(df_train_single)
        .predict(df_query_single)
    )
    scores_single = _col_to_numpy(pred_single, "lof_score")
    np.testing.assert_allclose(scores_multi, scores_single, rtol=1e-10, atol=1e-10)
    assert int(labels_multi.take(24)) == 1
    assert int(labels_multi.take(25)) == 1
    assert step.state_bytes() == sb

    payload = json.loads(json.dumps(step.to_dict()))
    restored = LOF.from_dict(payload)
    assert restored.state_bytes() == sb
    np.testing.assert_allclose(
        scores_multi, _col_to_numpy(restored.predict(df_query_multi), "lof_score")
    )

    # 2. Pipeline + JSON serialization (to_json / from_json)
    pipe = Pipeline()
    pipe.add_step("lof", LOF(cols, k=5, contamination="auto"))
    pipe.fit(df_train_multi, target="x0")
    pipe_scores = _col_to_numpy(pipe.predict(df_query_multi), "lof_score")
    np.testing.assert_allclose(scores_multi, pipe_scores, rtol=1e-10, atol=1e-10)

    pipe_dir = tmp_path / "saved_lof_pipe"
    pipe.to_json(pipe_dir)
    pipe_restored = Pipeline.from_json(pipe_dir)
    np.testing.assert_allclose(
        pipe_scores, _col_to_numpy(pipe_restored.predict(df_query_multi), "lof_score")
    )

    # 4. MemoryGuard enforcement on Step
    tight_mg = MemoryGuard(max_memory_mb=0.0001)
    with pytest.raises(MemoryLimitExceeded):
        LOF(cols, k=5).fit(df_train_multi, memory_guard=tight_mg)

    # 5. YAML card estimate_state_bytes
    schema = df_train_multi._dataset.schema
    assert schema is not None
    dc = DataChars(n_rows=24, row_size_bytes=16, schema=schema)
    est = step.estimate_state_bytes(dc)
    assert isinstance(est, int) and est >= 0
