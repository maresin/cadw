import json
import numpy as np
import pyarrow as pa
import pytest

from cadw.core.memory_guard import MemoryGuard, MemoryLimitExceeded
from cadw.core.models import DataChars
from cadw.dataframe import CadwDataFrame
from cadw.dataset import Dataset
from cadw.ml.listnet import ListNet
from cadw.pipeline import Pipeline


def _mk_listnet_df(tmp_path, name: str = "ds", batch_size: int = 8) -> CadwDataFrame:
    rng = np.random.default_rng(42)
    qids: list[int] = []
    f0: list[float] = []
    f1: list[float] = []
    rel: list[float] = []
    rels_tpl = (3.0, 2.0, 1.0, 0.0)
    for q in range(6):
        for r_val in rels_tpl:
            qids.append(q)
            f0.append(r_val + float(rng.normal(0.0, 0.05)))
            f1.append(0.5 * r_val + float(rng.normal(0.0, 0.05)))
            rel.append(r_val)

    schema = pa.schema([
        pa.field("qid", pa.int64(), nullable=True),
        pa.field("f0", pa.float64(), nullable=True),
        pa.field("f1", pa.float64(), nullable=True),
        pa.field("rel", pa.float64(), nullable=True),
    ])
    n = len(qids)
    batches = [
        pa.RecordBatch.from_arrays(
            [
                pa.array(qids[i:i + batch_size], type=pa.int64()),
                pa.array(f0[i:i + batch_size], type=pa.float64()),
                pa.array(f1[i:i + batch_size], type=pa.float64()),
                pa.array(rel[i:i + batch_size], type=pa.float64()),
            ],
            schema=schema,
        )
        for i in range(0, n, batch_size)
    ]
    ds = Dataset.from_batches(schema, batches, str(tmp_path / name))
    return CadwDataFrame(ds)


def _col_to_numpy(df: CadwDataFrame, col: str) -> np.ndarray:
    parts = [b.column(col).to_numpy() for b in df._iter_filtered_batches()]
    return np.concatenate(parts) if parts else np.array([], dtype=np.float64)


def test_listnet_step_full_contract(tmp_path):
    df_single = _mk_listnet_df(tmp_path, "single", batch_size=24)
    df_multi = _mk_listnet_df(tmp_path, "multi", batch_size=6)
    cols = ["f0", "f1"]

    # 1. Standalone + JSON roundtrip
    step = ListNet(cols, "qid", "rel", n_epochs=15, lr=0.1, batch_size=6)
    assert step.state_bytes() == 0

    step.fit(df_multi)
    sb = step.state_bytes()
    assert sb > 0

    # 3. Multi-batch parity (batch_size=6 vs single batch)
    scores_multi = _col_to_numpy(step.predict(df_multi), "score")
    scores_single = _col_to_numpy(
        ListNet(cols, "qid", "rel", n_epochs=15, lr=0.1)
        .fit(df_single)
        .predict(df_single),
        "score",
    )
    np.testing.assert_allclose(scores_multi, scores_single, rtol=1e-12, atol=1e-12)
    assert float(scores_multi.take(0)) > float(scores_multi.take(3))
    assert step.state_bytes() == sb

    payload = json.loads(json.dumps(step.to_dict()))
    restored = ListNet.from_dict(payload)
    assert restored.state_bytes() == sb
    np.testing.assert_allclose(
        scores_multi, _col_to_numpy(restored.predict(df_multi), "score")
    )

    # 2. Pipeline + JSON serialization (to_json / from_json)
    pipe = Pipeline()
    pipe.add_step(
        "listnet",
        ListNet(cols, "qid", None, n_epochs=15, lr=0.1),
    )
    pipe.fit(df_multi, target="rel")
    pipe_scores = _col_to_numpy(pipe.predict(df_multi), "score")
    np.testing.assert_allclose(scores_multi, pipe_scores, rtol=1e-12, atol=1e-12)

    pipe_dir = tmp_path / "saved_listnet_pipe"
    pipe.to_json(pipe_dir)
    pipe_restored = Pipeline.from_json(pipe_dir)
    np.testing.assert_allclose(
        pipe_scores, _col_to_numpy(pipe_restored.predict(df_multi), "score")
    )

    # 4. MemoryGuard enforcement on Step
    tight_mg = MemoryGuard(max_memory_mb=0.0001)
    with pytest.raises(MemoryLimitExceeded):
        ListNet(cols, "qid", "rel", n_epochs=5).fit(df_multi, memory_guard=tight_mg)

    # 5. YAML card estimate_state_bytes
    schema = df_multi._dataset.schema
    assert schema is not None
    dc = DataChars(n_rows=24, row_size_bytes=32, schema=schema)
    est = step.estimate_state_bytes(dc)
    assert isinstance(est, int) and est >= 0
