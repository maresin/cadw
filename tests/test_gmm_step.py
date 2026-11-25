import json
import numpy as np
import pyarrow as pa
import pytest

from cadw.core.memory_guard import MemoryGuard, MemoryLimitExceeded
from cadw.core.models import DataChars
from cadw.dataframe import CadwDataFrame
from cadw.dataset import Dataset
from cadw.ml.gmm import GMM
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
    return np.concatenate(parts) if parts else np.array([], dtype=np.float64)


def test_gmm_step_full_contract(tmp_path):
    rng = np.random.default_rng(42)
    X = np.vstack([
        rng.normal(loc=-4.0, scale=0.3, size=(20, 2)),
        rng.normal(loc=4.0, scale=0.3, size=(20, 2)),
    ])
    df_single = _mk_df(X, tmp_path, "single", batch_size=40)
    df_multi = _mk_df(X, tmp_path, "multi", batch_size=8)

    # 1. Standalone + JSON roundtrip + Pattern C predict_numpy
    step = GMM(["x0", "x1"], n_components=2, max_samples=40, random_state=42, batch_size=8)
    assert step.state_bytes() == 0

    step.fit(df_multi)
    sb = step.state_bytes()
    assert sb > 0

    # Pattern C: predict_numpy == GMMModel.predict_numpy
    np_preds = step.predict_numpy(X)
    np.testing.assert_array_equal(np_preds, step.model_.predict_numpy(X))
    np.testing.assert_allclose(
        step.score_samples_numpy(X), step.model_.score_samples_numpy(X)
    )

    # 3. Multi-batch parity (batch_size=8 vs single batch)
    pred_multi_df = step.predict(df_multi)
    preds_multi = _col_to_numpy(pred_multi_df, "cluster")
    ll_multi = _col_to_numpy(pred_multi_df, "log_likelihood")

    pred_single_df = (
        GMM(["x0", "x1"], n_components=2, max_samples=40, random_state=42)
        .fit(df_single)
        .predict(df_single)
    )
    preds_single = _col_to_numpy(pred_single_df, "cluster")
    ll_single = _col_to_numpy(pred_single_df, "log_likelihood")
    np.testing.assert_array_equal(preds_multi, preds_single)
    np.testing.assert_allclose(ll_multi, ll_single, rtol=1e-12, atol=1e-12)
    np.testing.assert_array_equal(preds_multi, np_preds)
    assert len(set(preds_multi[:20].tolist())) == 1
    assert len(set(preds_multi[20:].tolist())) == 1
    assert int(preds_multi.take(0)) != int(preds_multi.take(20))
    assert step.state_bytes() == sb

    payload = json.loads(json.dumps(step.to_dict()))
    restored = GMM.from_dict(payload)
    assert restored.state_bytes() == sb
    np.testing.assert_array_equal(
        preds_multi, _col_to_numpy(restored.predict(df_multi), "cluster")
    )

    # 2. Pipeline + JSON serialization (to_json / from_json)
    pipe = Pipeline()
    pipe.add_step("gmm", GMM(["x0", "x1"], n_components=2, max_samples=40, random_state=42))
    pipe.fit(df_multi, target="x0")
    pipe_preds = _col_to_numpy(pipe.predict(df_multi), "cluster")
    np.testing.assert_array_equal(preds_multi, pipe_preds)

    pipe_dir = tmp_path / "saved_gmm_pipe"
    pipe.to_json(pipe_dir)
    pipe_restored = Pipeline.from_json(pipe_dir)
    np.testing.assert_array_equal(
        pipe_preds, _col_to_numpy(pipe_restored.predict(df_multi), "cluster")
    )

    # 4. MemoryGuard enforcement on Step
    tight_mg = MemoryGuard(max_memory_mb=0.0005)
    with pytest.raises(MemoryLimitExceeded):
        GMM(["x0", "x1"], n_components=2, max_samples=100).fit(
            df_multi, memory_guard=tight_mg
        )

    # 5. YAML card estimate_state_bytes
    dc = DataChars(schema=df_multi._dataset.schema, n_rows=40, row_size_bytes=16)
    est = step.estimate_state_bytes(dc)
    assert isinstance(est, int) and est > 0
