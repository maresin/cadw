import json
import numpy as np
import pyarrow as pa
import pytest

from cadw.core.memory_guard import MemoryGuard, MemoryLimitExceeded
from cadw.core.models import DataChars
from cadw.dataframe import CadwDataFrame
from cadw.dataset import Dataset
from cadw.ops.drift import ABTest, DriftDetector
from cadw.pipeline import Pipeline


def _mk_ab_df(
    y: np.ndarray,
    x: np.ndarray,
    t: np.ndarray,
    tmp_path,
    name: str = "ds",
    batch_size: int = 20,
) -> CadwDataFrame:
    schema = pa.schema([
        pa.field("y", pa.float64(), nullable=True),
        pa.field("x", pa.float64(), nullable=True),
        pa.field("t", pa.float64(), nullable=True),
    ])
    batches = [
        pa.RecordBatch.from_arrays(
            [
                pa.array(y[i:i + batch_size]),
                pa.array(x[i:i + batch_size]),
                pa.array(t[i:i + batch_size]),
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


@pytest.mark.parametrize("method", ["ks", "psi"])
def test_drift_detector_step_full_contract(tmp_path, method):
    rng = np.random.default_rng(42)
    n = 80
    cur = rng.normal(1.5, 1.0, size=n)
    ref = rng.normal(0.0, 1.0, size=n)
    t = np.zeros(n, dtype=np.float64)

    df_single = _mk_ab_df(cur, ref, t, tmp_path, f"drift_{method}_single", batch_size=n)
    df_multi = _mk_ab_df(cur, ref, t, tmp_path, f"drift_{method}_multi", batch_size=16)

    # 1. Standalone + JSON roundtrip
    step = DriftDetector("y", "x", method=method, n_bins=8, batch_size=16)
    assert step.state_bytes() == 0

    step.fit(df_multi)
    sb = step.state_bytes()
    assert sb > 0
    assert step.statistic_ > 0.0

    # 3. Multi-batch parity (batch_size=16 vs single batch)
    preds_multi = _col_to_numpy(step.predict(df_multi), "drift_stat")
    preds_single = _col_to_numpy(
        DriftDetector("y", "x", method=method, n_bins=8).fit(df_single).predict(df_single),
        "drift_stat",
    )
    np.testing.assert_allclose(preds_multi, preds_single, rtol=1e-12, atol=1e-12)
    assert step.state_bytes() == sb

    payload = json.loads(json.dumps(step.to_dict()))
    restored = DriftDetector.from_dict(payload)
    assert restored.state_bytes() == sb
    assert restored.statistic_ == pytest.approx(step.statistic_)
    np.testing.assert_allclose(
        preds_multi, _col_to_numpy(restored.predict(df_multi), "drift_stat")
    )

    # 2. Pipeline + JSON serialization (to_json / from_json)
    pipe = Pipeline()
    pipe.add_step("drift", DriftDetector(None, "x", method=method, n_bins=8))
    pipe.fit(df_multi, target="y")
    pipe_preds = _col_to_numpy(pipe.predict(df_multi), "drift_stat")
    np.testing.assert_allclose(preds_multi, pipe_preds, rtol=1e-12, atol=1e-12)

    pipe_dir = tmp_path / f"saved_drift_{method}_pipe"
    pipe.to_json(pipe_dir)
    pipe_restored = Pipeline.from_json(pipe_dir)
    np.testing.assert_allclose(
        pipe_preds, _col_to_numpy(pipe_restored.predict(df_multi), "drift_stat")
    )

    # 4. MemoryGuard enforcement on Step
    tight_mg = MemoryGuard(max_memory_mb=0.0001)
    with pytest.raises(MemoryLimitExceeded):
        DriftDetector("y", "x", method=method).fit(df_multi, memory_guard=tight_mg)

    # 5. YAML card estimate_state_bytes
    dc = DataChars(schema=df_multi._dataset.schema, n_rows=n, row_size_bytes=24)
    est = step.estimate_state_bytes(dc)
    assert isinstance(est, int) and est > 0


@pytest.mark.parametrize("method", ["t", "mw", "cuped"])
def test_ab_test_step_full_contract(tmp_path, method):
    rng = np.random.default_rng(7)
    n = 80
    x = rng.normal(0.0, 1.0, size=n)
    t = np.tile(np.arange(2, dtype=np.float64), n // 2)
    y = 1.5 * x + 2.0 * t + rng.normal(0.0, 0.3, size=n)

    df_single = _mk_ab_df(y, x, t, tmp_path, f"ab_{method}_single", batch_size=n)
    df_multi = _mk_ab_df(y, x, t, tmp_path, f"ab_{method}_multi", batch_size=16)

    cov = "x" if method == "cuped" else None

    # 1. Standalone + JSON roundtrip
    step = ABTest("y", "t", covariate_col=cov, method=method, batch_size=16)
    assert step.state_bytes() == 0

    step.fit(df_multi)
    sb = step.state_bytes()
    assert sb > 0
    assert step.result_ is not None

    # 3. Multi-batch parity (batch_size=16 vs single batch)
    preds_multi = _col_to_numpy(step.predict(df_multi), "ab_effect")
    preds_single = _col_to_numpy(
        ABTest("y", "t", covariate_col=cov, method=method).fit(df_single).predict(df_single),
        "ab_effect",
    )
    np.testing.assert_allclose(preds_multi, preds_single, rtol=1e-12, atol=1e-12)
    assert step.state_bytes() == sb

    payload = json.loads(json.dumps(step.to_dict()))
    restored = ABTest.from_dict(payload)
    assert restored.state_bytes() == sb
    np.testing.assert_allclose(
        preds_multi, _col_to_numpy(restored.predict(df_multi), "ab_effect")
    )

    # 2. Pipeline + JSON serialization (to_json / from_json)
    pipe = Pipeline()
    pipe.add_step("ab", ABTest(None, "t", covariate_col=cov, method=method))
    pipe.fit(df_multi, target="y")
    pipe_preds = _col_to_numpy(pipe.predict(df_multi), "ab_effect")
    np.testing.assert_allclose(preds_multi, pipe_preds, rtol=1e-12, atol=1e-12)

    pipe_dir = tmp_path / f"saved_ab_{method}_pipe"
    pipe.to_json(pipe_dir)
    pipe_restored = Pipeline.from_json(pipe_dir)
    np.testing.assert_allclose(
        pipe_preds, _col_to_numpy(pipe_restored.predict(df_multi), "ab_effect")
    )

    # 4. MemoryGuard enforcement on Step
    tight_mg = MemoryGuard(max_memory_mb=0.0005)
    with pytest.raises(MemoryLimitExceeded):
        ABTest("y", "t", covariate_col=cov, method=method).fit(
            df_multi, memory_guard=tight_mg
        )

    # 5. YAML card estimate_state_bytes
    dc = DataChars(schema=df_multi._dataset.schema, n_rows=n, row_size_bytes=24)
    est = step.estimate_state_bytes(dc)
    assert isinstance(est, int) and est > 0
