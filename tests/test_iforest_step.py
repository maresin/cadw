import json
import numpy as np
import pyarrow as pa
import pytest

from cadw.core.memory_guard import MemoryGuard, MemoryLimitExceeded
from cadw.core.models import DataChars
from cadw.dataframe import CadwDataFrame
from cadw.dataset import Dataset
from cadw.ml.iforest import IsolationForest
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


def test_iforest_step_full_contract(tmp_path):
    rng = np.random.default_rng(42)
    X_inliers = rng.normal(loc=0.0, scale=0.3, size=(38, 2))
    X_outliers = np.array([[8.0, 8.0], [-8.0, -8.0]], dtype=np.float64)
    X = np.vstack([X_inliers, X_outliers])

    df_single = _mk_df(X, tmp_path, "single", batch_size=40)
    df_multi = _mk_df(X, tmp_path, "multi", batch_size=8)

    # 1. Standalone + JSON roundtrip + Pattern C predict_numpy
    step = IsolationForest(
        ["x0", "x1"],
        n_trees=25,
        subsample_size=32,
        random_state=42,
        contamination=0.05,
        batch_size=8,
    )
    assert step.state_bytes() == 0

    step.fit(df_multi)
    sb = step.state_bytes()
    assert sb > 0
    assert step.model_ is not None

    # Pattern C: predict_numpy == IsolationForestModel.predict_numpy
    np_preds = step.predict_numpy(X)
    np.testing.assert_array_equal(np_preds, step.model_.predict_numpy(X))
    np.testing.assert_allclose(
        step.score_samples_numpy(X), step.model_.score_samples_numpy(X)
    )

    # 3. Multi-batch parity (batch_size=8 vs single batch)
    pred_multi_df = step.predict(df_multi)
    scores_multi = _col_to_numpy(pred_multi_df, "anomaly_score")
    labels_multi = _col_to_numpy(pred_multi_df, "is_outlier")

    pred_single_df = (
        IsolationForest(
            ["x0", "x1"],
            n_trees=25,
            subsample_size=32,
            random_state=42,
            contamination=0.05,
        )
        .fit(df_single)
        .predict(df_single)
    )
    scores_single = _col_to_numpy(pred_single_df, "anomaly_score")
    np.testing.assert_allclose(scores_multi, scores_single, rtol=1e-12, atol=1e-12)
    np.testing.assert_array_equal(labels_multi, np_preds)
    assert int(labels_multi.take(38)) == 1
    assert int(labels_multi.take(39)) == 1
    assert step.state_bytes() == sb

    payload = json.loads(json.dumps(step.to_dict()))
    restored = IsolationForest.from_dict(payload)
    assert restored.state_bytes() == sb
    np.testing.assert_allclose(
        scores_multi, _col_to_numpy(restored.predict(df_multi), "anomaly_score")
    )

    # 2. Pipeline + JSON serialization (to_json / from_json)
    pipe = Pipeline()
    pipe.add_step(
        "iforest",
        IsolationForest(
            ["x0", "x1"],
            n_trees=25,
            subsample_size=32,
            random_state=42,
            contamination=0.05,
        ),
    )
    pipe.fit(df_multi, target="x0")
    pipe_scores = _col_to_numpy(pipe.predict(df_multi), "anomaly_score")
    np.testing.assert_allclose(scores_multi, pipe_scores, rtol=1e-12, atol=1e-12)

    pipe_dir = tmp_path / "saved_iforest_pipe"
    pipe.to_json(pipe_dir)
    pipe_restored = Pipeline.from_json(pipe_dir)
    np.testing.assert_allclose(
        pipe_scores, _col_to_numpy(pipe_restored.predict(df_multi), "anomaly_score")
    )

    # 4. MemoryGuard enforcement on Step
    tight_mg = MemoryGuard(max_memory_mb=0.0005)
    with pytest.raises(MemoryLimitExceeded):
        IsolationForest(["x0", "x1"], n_trees=50, subsample_size=64).fit(
            df_multi, memory_guard=tight_mg
        )

    # 5. YAML card estimate_state_bytes
    schema = df_multi._dataset.schema
    assert schema is not None
    dc = DataChars(schema=schema, n_rows=40, row_size_bytes=16)
    est = step.estimate_state_bytes(dc)
    assert isinstance(est, int) and est > 0
