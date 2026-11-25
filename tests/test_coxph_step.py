import json
import numpy as np
import pyarrow as pa
import pytest

from cadw.core.memory_guard import MemoryGuard, MemoryLimitExceeded
from cadw.core.models import DataChars
from cadw.dataframe import CadwDataFrame
from cadw.dataset import Dataset
from cadw.ml.coxph import CoxPH
from cadw.pipeline import Pipeline


def _mk_survival_df(
    X: np.ndarray,
    T: np.ndarray,
    E: np.ndarray,
    tmp_path,
    name: str = "ds",
    batch_size: int = 20,
) -> CadwDataFrame:
    schema = pa.schema([
        pa.field("x0", pa.float64(), nullable=True),
        pa.field("x1", pa.float64(), nullable=True),
        pa.field("T", pa.float64(), nullable=True),
        pa.field("E", pa.int64(), nullable=True),
    ])
    batches = [
        pa.RecordBatch.from_arrays(
            [
                pa.array(X[i:i + batch_size, 0]),
                pa.array(X[i:i + batch_size, 1]),
                pa.array(T[i:i + batch_size]),
                pa.array(E[i:i + batch_size]),
            ],
            schema=schema,
        )
        for i in range(0, len(T), batch_size)
    ]
    ds = Dataset.from_batches(schema, batches, str(tmp_path / name))
    return CadwDataFrame(ds)


def _col_to_numpy(df: CadwDataFrame, col: str) -> np.ndarray:
    parts = [b.column(col).to_numpy() for b in df._iter_filtered_batches()]
    return np.concatenate(parts) if parts else np.array([], dtype=np.float64)


def test_coxph_step_full_contract(tmp_path):
    rng = np.random.default_rng(42)
    n = 80
    X = rng.normal(0.0, 1.0, size=(n, 2))
    rate = np.exp(1.2 * X[:, 0] - 0.8 * X[:, 1])
    T = rng.exponential(1.0 / rate) + 0.05
    E = rng.binomial(1, 0.8, size=n).astype(np.int64)
    E.put(0, 1)

    df_single = _mk_survival_df(X, T, E, tmp_path, "single", batch_size=n)
    df_multi = _mk_survival_df(X, T, E, tmp_path, "multi", batch_size=16)

    # 1. Standalone + JSON roundtrip + Pattern C predict_numpy
    step = CoxPH(["x0", "x1"], "T", "E", max_iter=30, batch_size=16)
    assert step.state_bytes() == 0

    step.fit(df_multi)
    sb = step.state_bytes()
    assert sb > 0

    # Pattern C: predict_numpy == CoxPHModel.predict_numpy
    np_risk = step.predict_numpy(X)
    np.testing.assert_allclose(np_risk, step.model_.predict_numpy(X))

    # 3. Multi-batch parity (batch_size=16 vs single batch)
    risk_multi = _col_to_numpy(step.predict(df_multi), "risk_pred")
    risk_single = _col_to_numpy(
        CoxPH(["x0", "x1"], "T", "E", max_iter=30).fit(df_single).predict(df_single),
        "risk_pred",
    )
    np.testing.assert_allclose(risk_multi, risk_single, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(risk_multi, np_risk, rtol=1e-12, atol=1e-12)
    assert step.state_bytes() == sb

    payload = json.loads(json.dumps(step.to_dict()))
    restored = CoxPH.from_dict(payload)
    assert restored.state_bytes() == sb
    np.testing.assert_allclose(restored.coef_, step.coef_)
    np.testing.assert_allclose(
        risk_multi, _col_to_numpy(restored.predict(df_multi), "risk_pred")
    )

    # 2. Pipeline + JSON serialization (to_json / from_json)
    pipe = Pipeline()
    pipe.add_step("cox", CoxPH(["x0", "x1"], None, "E", max_iter=30))
    pipe.fit(df_multi, target="T")
    pipe_risk = _col_to_numpy(pipe.predict(df_multi), "risk_pred")
    np.testing.assert_allclose(risk_multi, pipe_risk, rtol=1e-10, atol=1e-10)

    pipe_dir = tmp_path / "saved_coxph_pipe"
    pipe.to_json(pipe_dir)
    pipe_restored = Pipeline.from_json(pipe_dir)
    np.testing.assert_allclose(
        pipe_risk, _col_to_numpy(pipe_restored.predict(df_multi), "risk_pred")
    )

    # 4. MemoryGuard enforcement on Step
    tight_mg = MemoryGuard(max_memory_mb=0.0005)
    with pytest.raises(MemoryLimitExceeded):
        CoxPH(["x0", "x1"], "T", "E", max_iter=10).fit(
            df_multi, memory_guard=tight_mg
        )

    # 5. YAML card estimate_state_bytes
    dc = DataChars(schema=df_multi._dataset.schema, n_rows=n, row_size_bytes=32)
    est = step.estimate_state_bytes(dc)
    assert isinstance(est, int) and est > 0
