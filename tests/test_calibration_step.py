import json
import numpy as np
import pyarrow as pa
import pytest

from cadw.core.memory_guard import MemoryGuard, MemoryLimitExceeded
from cadw.core.models import DataChars
from cadw.dataframe import CadwDataFrame
from cadw.dataset import Dataset
from cadw.prep.calibration import ProbabilityCalibrator
from cadw.pipeline import Pipeline


def _mk_cls_df(
    X: np.ndarray,
    y: np.ndarray,
    tmp_path,
    name: str = "ds",
    batch_size: int = 20,
) -> CadwDataFrame:
    schema = pa.schema([
        pa.field("x0", pa.float64(), nullable=True),
        pa.field("x1", pa.float64(), nullable=True),
        pa.field("y", pa.float64(), nullable=True),
    ])
    batches = [
        pa.RecordBatch.from_arrays(
            [
                pa.array(X[i:i + batch_size, 0]),
                pa.array(X[i:i + batch_size, 1]),
                pa.array(y[i:i + batch_size]),
            ],
            schema=schema,
        )
        for i in range(0, len(y), batch_size)
    ]
    ds = Dataset.from_batches(schema, batches, str(tmp_path / name))
    return CadwDataFrame(ds)


def _col_to_numpy(df: CadwDataFrame, col: str) -> np.ndarray:
    parts = [b.column(col).to_numpy() for b in df._iter_filtered_batches()]
    return np.concatenate(parts) if parts else np.array([], dtype=np.float64)


@pytest.mark.parametrize("method", ["platt", "isotonic"])
def test_calibration_step_full_contract(tmp_path, method):
    rng = np.random.default_rng(42)
    X0 = rng.normal(-2.0, 0.5, size=(40, 2))
    X1 = rng.normal(2.0, 0.5, size=(40, 2))
    X = np.vstack([X0, X1])
    y = np.concatenate([np.zeros(40, dtype=np.float64), np.ones(40, dtype=np.float64)])

    df_single = _mk_cls_df(X, y, tmp_path, f"{method}_single", batch_size=80)
    df_multi = _mk_cls_df(X, y, tmp_path, f"{method}_multi", batch_size=16)

    # 1. Standalone + JSON roundtrip + Pattern C predict_numpy
    step = ProbabilityCalibrator(
        ["x0", "x1"],
        "y",
        method=method,
        n_estimators=10,
        max_depth=2,
        n_bins=16,
        batch_size=16,
    )
    assert step.state_bytes() == 0

    step.fit(df_multi)
    sb = step.state_bytes()
    assert sb > 0

    # Pattern C: predict_numpy == CalibratedModel.predict_numpy
    np_preds = step.predict_numpy(X)
    np_proba = step.predict_proba_numpy(X)
    np.testing.assert_array_equal(np_preds, step.model_.predict_numpy(X))
    np.testing.assert_allclose(np_proba, step.model_.predict_proba_numpy(X))

    # 3. Multi-batch parity (batch_size=16 vs single batch)
    pred_multi_df = step.predict(df_multi)
    preds_multi = _col_to_numpy(pred_multi_df, "pred")
    proba_multi = _col_to_numpy(pred_multi_df, "proba")

    pred_single_df = (
        ProbabilityCalibrator(
            ["x0", "x1"],
            "y",
            method=method,
            n_estimators=10,
            max_depth=2,
            n_bins=16,
        )
        .fit(df_single)
        .predict(df_single)
    )
    proba_single = _col_to_numpy(pred_single_df, "proba")
    np.testing.assert_allclose(proba_multi, proba_single, rtol=1e-10, atol=1e-10)
    np.testing.assert_array_equal(preds_multi, np_preds)
    assert step.state_bytes() == sb

    payload = json.loads(json.dumps(step.to_dict()))
    restored = ProbabilityCalibrator.from_dict(payload)
    assert restored.state_bytes() == sb
    np.testing.assert_allclose(
        proba_multi, _col_to_numpy(restored.predict(df_multi), "proba")
    )

    # 2. Pipeline + JSON serialization (to_json / from_json)
    pipe = Pipeline()
    pipe.add_step(
        "cal",
        ProbabilityCalibrator(
            ["x0", "x1"],
            None,
            method=method,
            n_estimators=10,
            max_depth=2,
            n_bins=16,
        ),
    )
    pipe.fit(df_multi, target="y")
    pipe_proba = _col_to_numpy(pipe.predict(df_multi), "proba")
    np.testing.assert_allclose(proba_multi, pipe_proba, rtol=1e-10, atol=1e-10)

    pipe_dir = tmp_path / f"saved_cal_{method}_pipe"
    pipe.to_json(pipe_dir)
    pipe_restored = Pipeline.from_json(pipe_dir)
    np.testing.assert_allclose(
        pipe_proba, _col_to_numpy(pipe_restored.predict(df_multi), "proba")
    )

    # 4. MemoryGuard enforcement on Step
    tight_mg = MemoryGuard(max_memory_mb=0.0005)
    with pytest.raises(MemoryLimitExceeded):
        ProbabilityCalibrator(["x0", "x1"], "y", method=method, n_estimators=20).fit(
            df_multi, memory_guard=tight_mg
        )

    # 5. YAML card estimate_state_bytes
    dc = DataChars(schema=df_multi._dataset.schema, n_rows=80, row_size_bytes=24)
    est = step.estimate_state_bytes(dc)
    assert isinstance(est, int) and est >= 0
