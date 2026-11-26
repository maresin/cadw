import json
import numpy as np
import pyarrow as pa
import pytest

from cadw.core.memory_guard import MemoryGuard, MemoryLimitExceeded
from cadw.core.models import DataChars
from cadw.dataframe import CadwDataFrame
from cadw.dataset import Dataset
from cadw.ml.ordered_probit import OrderedProbit
from cadw.pipeline import Pipeline


def _mk_op_df(
    X: np.ndarray,
    y: np.ndarray,
    tmp_path,
    name: str = "ds",
    batch_size: int = 12,
) -> CadwDataFrame:
    schema = pa.schema([
        pa.field("x0", pa.float64(), nullable=True),
        pa.field("x1", pa.float64(), nullable=True),
        pa.field("y", pa.int64(), nullable=True),
    ])
    batches = [
        pa.RecordBatch.from_arrays(
            [
                pa.array(X[i:i + batch_size, 0], type=pa.float64()),
                pa.array(X[i:i + batch_size, 1], type=pa.float64()),
                pa.array(y[i:i + batch_size], type=pa.int64()),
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


def test_ordered_probit_step_full_contract(tmp_path):
    rng = np.random.default_rng(42)
    n = 60
    X = np.vstack([
        rng.normal(loc=[-2.0, -2.0], scale=0.3, size=(20, 2)),
        rng.normal(loc=[0.0, 0.0], scale=0.3, size=(20, 2)),
        rng.normal(loc=[2.0, 2.0], scale=0.3, size=(20, 2)),
    ])
    y = np.array([0] * 20 + [1] * 20 + [2] * 20, dtype=np.int64)
    cols = ["x0", "x1"]

    df_single = _mk_op_df(X, y, tmp_path, "single", batch_size=n)
    df_multi = _mk_op_df(X, y, tmp_path, "multi", batch_size=15)

    # 1. Standalone + JSON roundtrip
    step = OrderedProbit(
        cols,
        "y",
        method="gibbs",
        n_samples=30,
        n_burnin=30,
        n_draws=20,
        seed=42,
        batch_size=15,
    )
    assert step.state_bytes() == 0

    step.fit(df_multi)
    sb = step.state_bytes()
    assert sb > 0
    assert step.n_classes_ == 3

    # 3. Multi-batch parity (batch_size=15 vs single batch)
    pred_multi = step.predict(df_multi)
    cls_multi = _col_to_numpy(pred_multi, "class_pred")
    p0_multi = _col_to_numpy(pred_multi, "class_0_proba")

    pred_single = (
        OrderedProbit(
            cols,
            "y",
            method="gibbs",
            n_samples=30,
            n_burnin=30,
            n_draws=20,
            seed=42,
        )
        .fit(df_single)
        .predict(df_single)
    )
    np.testing.assert_array_equal(cls_multi, _col_to_numpy(pred_single, "class_pred"))
    np.testing.assert_allclose(
        p0_multi, _col_to_numpy(pred_single, "class_0_proba"), rtol=1e-12, atol=1e-12
    )
    assert float(np.mean(cls_multi == y)) >= 0.85
    assert step.state_bytes() == sb

    payload = json.loads(json.dumps(step.to_dict()))
    restored = OrderedProbit.from_dict(payload)
    assert restored.state_bytes() == sb
    np.testing.assert_array_equal(
        cls_multi, _col_to_numpy(restored.predict(df_multi), "class_pred")
    )

    # 2. Pipeline + JSON serialization (to_json / from_json)
    pipe = Pipeline()
    pipe.add_step(
        "ordered_probit",
        OrderedProbit(
            cols,
            None,
            method="gibbs",
            n_samples=30,
            n_burnin=30,
            n_draws=20,
            seed=42,
        ),
    )
    pipe.fit(df_multi, target="y")
    pipe_cls = _col_to_numpy(pipe.predict(df_multi), "class_pred")
    np.testing.assert_array_equal(cls_multi, pipe_cls)

    pipe_dir = tmp_path / "saved_op_pipe"
    pipe.to_json(pipe_dir)
    pipe_restored = Pipeline.from_json(pipe_dir)
    np.testing.assert_array_equal(
        pipe_cls, _col_to_numpy(pipe_restored.predict(df_multi), "class_pred")
    )

    # 4. MemoryGuard enforcement on Step
    tight_mg = MemoryGuard(max_memory_mb=0.0001)
    with pytest.raises(MemoryLimitExceeded):
        OrderedProbit(cols, "y", method="gibbs", n_samples=500, n_burnin=10).fit(
            df_multi, memory_guard=tight_mg
        )

    # 5. YAML card estimate_state_bytes
    schema = df_multi._dataset.schema
    assert schema is not None
    dc = DataChars(n_rows=n, row_size_bytes=24, schema=schema)
    est = step.estimate_state_bytes(dc)
    assert isinstance(est, int) and est >= 0