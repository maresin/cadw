import json
import numpy as np
import pyarrow as pa
import pytest

from cadw.core.memory_guard import MemoryGuard, MemoryLimitExceeded
from cadw.core.models import DataChars
from cadw.dataframe import CadwDataFrame
from cadw.dataset import Dataset
from cadw.prep.importance import PermutationImportance
from cadw.ml.linear import LinearRegressor
from cadw.pipeline import Pipeline


def _mk_imp_df(
    X: np.ndarray,
    y: np.ndarray,
    tmp_path,
    name: str = "ds",
    batch_size: int = 16,
) -> CadwDataFrame:
    schema = pa.schema([
        pa.field("x_signal", pa.float64(), nullable=True),
        pa.field("x_noise", pa.float64(), nullable=True),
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


def test_permutation_importance_step_full_contract(tmp_path):
    rng = np.random.default_rng(42)
    n = 80
    x_signal = rng.normal(0.0, 1.0, size=n)
    x_noise = rng.normal(0.0, 1.0, size=n)
    y = 4.0 * x_signal + rng.normal(0.0, 0.1, size=n)
    X = np.column_stack([x_signal, x_noise])
    cols = ["x_signal", "x_noise"]

    df_single = _mk_imp_df(X, y, tmp_path, "single", batch_size=n)
    df_multi = _mk_imp_df(X, y, tmp_path, "multi", batch_size=16)

    base_model = LinearRegressor(cols, "y").fit(df_single)

    # 1. Standalone + JSON roundtrip
    step = PermutationImportance(
        base_model,
        cols,
        "y",
        n_repeats=5,
        max_samples=80,
        top_k=1,
        random_state=42,
        batch_size=16,
    )
    assert step.state_bytes() == 0

    step.fit(df_multi)
    sb = step.state_bytes()
    assert sb > 0
    assert step.selected_ == ["x_signal"]
    assert step.importances_mean_ is not None
    assert float(step.importances_mean_.take(0)) > float(step.importances_mean_.take(1))

    # 3. Multi-batch parity & streaming transform
    out_multi = step.transform(df_multi)
    assert out_multi._columns == ["x_signal", "y"]
    out_single = (
        PermutationImportance(
            base_model, cols, "y", n_repeats=5, max_samples=80, top_k=1, random_state=42
        )
        .fit(df_single)
        .transform(df_single)
    )
    assert out_single._columns == ["x_signal", "y"]
    assert step.state_bytes() == sb

    payload = json.loads(json.dumps(step.to_dict()))
    restored = PermutationImportance.from_dict(payload)
    assert restored.state_bytes() == sb
    assert restored.selected_ == ["x_signal"]
    assert restored.transform(df_multi)._columns == ["x_signal", "y"]

    # 2. Pipeline + JSON serialization (to_json / from_json)
    pipe = Pipeline()
    pipe.add_step(
        "perm_imp",
        PermutationImportance(
            base_model, cols, "y", n_repeats=5, max_samples=80, top_k=1, random_state=42
        ),
    )
    pipe.fit(df_multi)
    assert pipe.transform(df_multi)._columns == ["x_signal", "y"]

    pipe_dir = tmp_path / "saved_perm_imp_pipe"
    pipe.to_json(pipe_dir)
    pipe_restored = Pipeline.from_json(pipe_dir)
    assert pipe_restored.transform(df_multi)._columns == ["x_signal", "y"]

    # 4. MemoryGuard enforcement on Step
    tight_mg = MemoryGuard(max_memory_mb=0.0001)
    with pytest.raises(MemoryLimitExceeded):
        PermutationImportance(base_model, cols, "y", max_samples=100).fit(
            df_multi, memory_guard=tight_mg
        )

    # 5. YAML card estimate_state_bytes
    schema = df_multi._dataset.schema
    assert schema is not None
    dc = DataChars(schema=schema, n_rows=n, row_size_bytes=24)
    est = step.estimate_state_bytes(dc)
    assert isinstance(est, int) and est > 0