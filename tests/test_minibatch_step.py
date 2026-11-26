import json
import numpy as np
import pyarrow as pa
import pytest

from cadw.core.memory_guard import MemoryGuard, MemoryLimitExceeded
from cadw.core.models import DataChars
from cadw.dataframe import CadwDataFrame
from cadw.dataset import Dataset
from cadw.ml.minibatch import MiniBatchGMM, MiniBatchKMeans
from cadw.pipeline import Pipeline


def _mk_mb_df(X: np.ndarray, tmp_path, name: str = "ds", batch_size: int = 10) -> CadwDataFrame:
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
    return np.concatenate(parts) if parts else np.array([], dtype=np.int64)


@pytest.mark.parametrize("cls_name", ["MiniBatchKMeans", "MiniBatchGMM"])
def test_minibatch_steps_full_contract(tmp_path, cls_name: str):
    rng = np.random.default_rng(42)
    X = np.vstack([
        rng.normal(loc=-4.0, scale=0.2, size=(24, 2)),
        rng.normal(loc=4.0, scale=0.2, size=(24, 2)),
    ])
    cols = ["x0", "x1"]

    df_single = _mk_mb_df(X, tmp_path, f"single_{cls_name}", batch_size=len(X))
    df_multi = _mk_mb_df(X, tmp_path, f"multi_{cls_name}", batch_size=12)

    if cls_name == "MiniBatchKMeans":
        step = MiniBatchKMeans(cols, n_clusters=2, batch_size=16, max_iter=20, seed=42, io_batch_size=12)
        single_step = MiniBatchKMeans(cols, n_clusters=2, batch_size=16, max_iter=20, seed=42)
    else:
        step = MiniBatchGMM(cols, n_components=2, batch_size=16, max_iter=20, seed=42, io_batch_size=12)
        single_step = MiniBatchGMM(cols, n_components=2, batch_size=16, max_iter=20, seed=42)

    # 1. Standalone + JSON roundtrip
    assert step.state_bytes() == 0
    step.fit(df_multi)
    sb = step.state_bytes()
    assert sb > 0

    # 3. Multi-batch parity (io_batch_size=12 vs single batch, up to label permutation)
    preds_multi = _col_to_numpy(step.predict(df_multi), "cluster")
    single_step.fit(df_single)
    preds_single = _col_to_numpy(single_step.predict(df_single), "cluster")
    assert np.array_equal(preds_multi, preds_single) or np.array_equal(
        preds_multi, 1 - preds_single
    )
    assert step.state_bytes() == sb

    payload = json.loads(json.dumps(step.to_dict()))
    restored = type(step).from_dict(payload)
    assert restored.state_bytes() == sb
    np.testing.assert_array_equal(
        preds_multi, _col_to_numpy(restored.predict(df_multi), "cluster")
    )

    # 2. Pipeline + JSON serialization (to_json / from_json)
    pipe = Pipeline()
    if cls_name == "MiniBatchKMeans":
        pipe.add_step("mb", MiniBatchKMeans(cols, n_clusters=2, batch_size=16, max_iter=20, seed=42))
    else:
        pipe.add_step("mb", MiniBatchGMM(cols, n_components=2, batch_size=16, max_iter=20, seed=42))
    pipe.fit(df_multi, target="x0")
    pipe_preds = _col_to_numpy(pipe.predict(df_multi), "cluster")
    np.testing.assert_array_equal(preds_multi, pipe_preds)

    pipe_dir = tmp_path / f"saved_{cls_name}_pipe"
    pipe.to_json(pipe_dir)
    pipe_restored = Pipeline.from_json(pipe_dir)
    np.testing.assert_array_equal(
        pipe_preds, _col_to_numpy(pipe_restored.predict(df_multi), "cluster")
    )

    # 4. MemoryGuard enforcement on Step
    tight_mg = MemoryGuard(max_memory_mb=0.0005)
    with pytest.raises(MemoryLimitExceeded):
        if cls_name == "MiniBatchKMeans":
            MiniBatchKMeans(cols, n_clusters=8, batch_size=256).fit(df_multi, memory_guard=tight_mg)
        else:
            MiniBatchGMM(cols, n_components=8, batch_size=256).fit(df_multi, memory_guard=tight_mg)

    # 5. YAML card estimate_state_bytes
    schema = df_multi._dataset.schema
    assert schema is not None
    dc = DataChars(n_rows=len(X), row_size_bytes=16, schema=schema)
    est = step.estimate_state_bytes(dc)
    assert isinstance(est, int) and est >= 0
