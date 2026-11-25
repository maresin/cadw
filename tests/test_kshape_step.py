import json
import numpy as np
import pyarrow as pa
import pytest

from cadw.core.memory_guard import MemoryGuard, MemoryLimitExceeded
from cadw.core.models import DataChars
from cadw.dataframe import CadwDataFrame
from cadw.dataset import Dataset
from cadw.ml.kshape import KShapeAD
from cadw.pipeline import Pipeline


def _mk_series_df(y: np.ndarray, tmp_path, name: str = "ds", batch_size: int = 20) -> CadwDataFrame:
    schema = pa.schema([pa.field("y", pa.float64(), nullable=True)])
    batches = [
        pa.RecordBatch.from_arrays([pa.array(y[i:i + batch_size])], schema=schema)
        for i in range(0, len(y), batch_size)
    ]
    ds = Dataset.from_batches(schema, batches, str(tmp_path / name))
    return CadwDataFrame(ds)


def _col_to_numpy(df: CadwDataFrame, col: str) -> np.ndarray:
    parts = [b.column(col).to_numpy() for b in df._iter_filtered_batches()]
    return np.concatenate(parts) if parts else np.array([], dtype=np.float64)


def test_kshape_ad_step_full_contract(tmp_path):
    rng = np.random.default_rng(42)
    n = 120
    t = np.linspace(0.0, 6.0 * np.pi, n)
    y = np.sin(t) + rng.normal(0.0, 0.05, size=n)
    # Резкий высокочастотный выброс формы, нарушающий гладкую синусоиду
    y[60:64] = np.array([5.0, -5.0, 5.0, -5.0])

    df_single = _mk_series_df(y, tmp_path, "single", batch_size=n)
    df_multi = _mk_series_df(y, tmp_path, "multi", batch_size=30)

    # 1. Standalone + JSON roundtrip
    step = KShapeAD(
        "y",
        n_clusters=1,
        window_size=12,
        max_iter=15,
        contamination=0.15,
        random_state=42,
        batch_size=30,
    )
    assert step.state_bytes() == 0

    step.fit(df_multi)
    sb = step.state_bytes()
    assert sb > 0

    # 3. Multi-batch parity (batch_size=30 vs single batch)
    pred_multi = step.predict(df_multi)
    scores_multi = _col_to_numpy(pred_multi, "kshape_score")
    labels_multi = _col_to_numpy(pred_multi, "kshape_label")

    pred_single = (
        KShapeAD(
            "y",
            n_clusters=1,
            window_size=12,
            max_iter=15,
            contamination=0.15,
            random_state=42,
        )
        .fit(df_single)
        .predict(df_single)
    )
    scores_single = _col_to_numpy(pred_single, "kshape_score")
    np.testing.assert_allclose(scores_multi, scores_single, rtol=1e-10, atol=1e-10)
    assert float(scores_multi[60:64].mean()) > float(scores_multi[:45].mean())
    assert int(labels_multi[60:64].sum()) >= 2
    assert step.state_bytes() == sb

    payload = json.loads(json.dumps(step.to_dict()))
    restored = KShapeAD.from_dict(payload)
    assert restored.state_bytes() == sb
    np.testing.assert_allclose(
        scores_multi, _col_to_numpy(restored.predict(df_multi), "kshape_score")
    )

    # 2. Pipeline + JSON serialization (to_json / from_json)
    pipe = Pipeline()
    pipe.add_step(
        "kshape",
        KShapeAD(
            None,
            n_clusters=1,
            window_size=12,
            max_iter=15,
            contamination=0.15,
            random_state=42,
        ),
    )
    pipe.fit(df_multi, target="y")
    pipe_scores = _col_to_numpy(pipe.predict(df_multi), "kshape_score")
    np.testing.assert_allclose(scores_multi, pipe_scores, rtol=1e-10, atol=1e-10)

    pipe_dir = tmp_path / "saved_kshape_pipe"
    pipe.to_json(pipe_dir)
    pipe_restored = Pipeline.from_json(pipe_dir)
    np.testing.assert_allclose(
        pipe_scores, _col_to_numpy(pipe_restored.predict(df_multi), "kshape_score")
    )

    # 4. MemoryGuard enforcement on Step
    tight_mg = MemoryGuard(max_memory_mb=0.0001)
    with pytest.raises(MemoryLimitExceeded):
        KShapeAD("y", n_clusters=2, window_size=24).fit(df_multi, memory_guard=tight_mg)

    # 5. YAML card estimate_state_bytes
    schema = df_multi._dataset.schema
    assert schema is not None
    dc = DataChars(n_rows=n, row_size_bytes=8, schema=schema)
    est = step.estimate_state_bytes(dc)
    assert isinstance(est, int) and est >= 0
