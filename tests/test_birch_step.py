import json
import numpy as np
import pyarrow as pa
import pytest

from cadw.core.memory_guard import MemoryGuard, MemoryLimitExceeded
from cadw.core.models import DataChars
from cadw.dataframe import CadwDataFrame
from cadw.dataset import Dataset
from cadw.ml.birch import BIRCH
from cadw.pipeline import Pipeline


def _mk_df(X: np.ndarray, tmp_path, name: str = "ds", batch_size: int = 10) -> CadwDataFrame:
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


def test_birch_step_full_contract(tmp_path):
    rng = np.random.default_rng(42)
    X = np.vstack([
        rng.normal(loc=0.0, scale=0.05, size=(15, 2)),
        rng.normal(loc=10.0, scale=0.05, size=(15, 2)),
    ])
    df_single = _mk_df(X, tmp_path, "single", batch_size=30)
    df_multi = _mk_df(X, tmp_path, "multi", batch_size=5)

    # 1. Standalone + JSON roundtrip + Pattern C predict_numpy
    step = BIRCH(["x0", "x1"], n_clusters=2, threshold=0.5, branching_factor=20, batch_size=5)
    assert step.state_bytes() == 0

    step.fit(df_multi)
    sb = step.state_bytes()
    assert sb > 0
    assert step.n_clusters_ == 2

    # Pattern C: predict_numpy == BIRCHModel.predict_numpy
    np_preds = step.predict_numpy(X)
    np.testing.assert_array_equal(np_preds, step.model_.predict_numpy(X))

    # 3. Multi-batch parity (batch_size=5 vs single batch)
    preds_multi = _col_to_numpy(step.predict(df_multi), "cluster")
    preds_single = _col_to_numpy(
        BIRCH(["x0", "x1"], n_clusters=2, threshold=0.5, branching_factor=20)
        .fit(df_single)
        .predict(df_single),
        "cluster",
    )
    np.testing.assert_array_equal(preds_multi, preds_single)
    np.testing.assert_array_equal(preds_multi, np_preds)
    assert len(set(preds_multi[:15].tolist())) == 1
    assert len(set(preds_multi[15:].tolist())) == 1
    assert int(preds_multi.take(0)) != int(preds_multi.take(15))
    assert step.state_bytes() == sb

    payload = json.loads(json.dumps(step.to_dict()))
    restored = BIRCH.from_dict(payload)
    assert restored.state_bytes() == sb
    np.testing.assert_array_equal(
        preds_multi, _col_to_numpy(restored.predict(df_multi), "cluster")
    )

    # 2. Pipeline + JSON serialization (to_json / from_json)
    pipe = Pipeline()
    pipe.add_step("birch", BIRCH(["x0", "x1"], n_clusters=2, threshold=0.5, branching_factor=20))
    pipe.fit(df_multi, target="x0")
    pipe_preds = _col_to_numpy(pipe.predict(df_multi), "cluster")
    np.testing.assert_array_equal(preds_multi, pipe_preds)

    pipe_dir = tmp_path / "saved_birch_pipe"
    pipe.to_json(pipe_dir)
    pipe_restored = Pipeline.from_json(pipe_dir)
    np.testing.assert_array_equal(
        pipe_preds, _col_to_numpy(pipe_restored.predict(df_multi), "cluster")
    )

    # 4. MemoryGuard enforcement on Step
    tight_mg = MemoryGuard(max_memory_mb=0.0005)
    with pytest.raises(MemoryLimitExceeded):
        BIRCH(["x0", "x1"], n_clusters=2, branching_factor=200).fit(
            df_multi, memory_guard=tight_mg
        )

    # 5. YAML card estimate_state_bytes
    dc = DataChars(schema=df_multi._dataset.schema, n_rows=30, row_size_bytes=16)
    est = step.estimate_state_bytes(dc)
    assert isinstance(est, int) and est >= 0