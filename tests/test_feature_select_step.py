import json
import numpy as np
import pyarrow as pa
import pytest

from cadw.core.memory_guard import MemoryGuard, MemoryLimitExceeded
from cadw.core.models import DataChars
from cadw.dataframe import CadwDataFrame
from cadw.dataset import Dataset
from cadw.prep.feature_select import FeatureSelector
from cadw.pipeline import Pipeline


def _mk_fs_df(
    X: np.ndarray,
    y: np.ndarray,
    tmp_path,
    name: str = "ds",
    batch_size: int = 20,
) -> CadwDataFrame:
    schema = pa.schema([
        pa.field("f_good", pa.float64(), nullable=True),
        pa.field("f_noise", pa.float64(), nullable=True),
        pa.field("f_const", pa.float64(), nullable=True),
        pa.field("y", pa.float64(), nullable=True),
    ])
    batches = [
        pa.RecordBatch.from_arrays(
            [
                pa.array(X[i:i + batch_size, 0]),
                pa.array(X[i:i + batch_size, 1]),
                pa.array(X[i:i + batch_size, 2]),
                pa.array(y[i:i + batch_size]),
            ],
            schema=schema,
        )
        for i in range(0, len(y), batch_size)
    ]
    ds = Dataset.from_batches(schema, batches, str(tmp_path / name))
    return CadwDataFrame(ds)


@pytest.mark.parametrize("method", ["mutual_info", "variance", "boruta"])
def test_feature_selector_step_full_contract(tmp_path, method):
    rng = np.random.default_rng(42)
    n = 80
    y = rng.binomial(1, 0.5, size=n).astype(np.float64)
    f_good = y * 3.0 + rng.normal(0.0, 0.2, size=n)
    f_noise = rng.normal(0.0, 0.05, size=n)
    f_const = np.ones(n, dtype=np.float64)
    X = np.column_stack([f_good, f_noise, f_const])
    cols = ["f_good", "f_noise", "f_const"]

    df_single = _mk_fs_df(X, y, tmp_path, f"{method}_single", batch_size=n)
    df_multi = _mk_fs_df(X, y, tmp_path, f"{method}_multi", batch_size=16)

    kw = (
        {"top_k": 1}
        if method == "mutual_info"
        else (
            {"variance_threshold": 0.1}
            if method == "variance"
            else {"n_estimators": 10, "max_iter": 5, "seed": 42}
        )
    )

    # 1. Standalone + JSON roundtrip
    step = FeatureSelector(cols, "y", method=method, batch_size=16, **kw)
    assert step.state_bytes() == 0

    step.fit(df_multi)
    sb = step.state_bytes()
    assert sb > 0
    assert step.selected_ == ["f_good"]

    # 3. Multi-batch parity & streaming transform
    out_multi = step.transform(df_multi)
    assert out_multi._columns == ["f_good", "y"]
    out_single = FeatureSelector(cols, "y", method=method, **kw).fit(df_single).transform(df_single)
    assert out_single._columns == ["f_good", "y"]
    assert step.state_bytes() == sb

    payload = json.loads(json.dumps(step.to_dict()))
    restored = FeatureSelector.from_dict(payload)
    assert restored.state_bytes() == sb
    assert restored.selected_ == step.selected_
    assert restored.transform(df_multi)._columns == ["f_good", "y"]

    # 2. Pipeline + JSON serialization (to_json / from_json)
    pipe = Pipeline()
    pipe.add_step("fs", FeatureSelector(cols, "y", method=method, **kw))
    pipe.fit(df_multi)
    assert pipe.transform(df_multi)._columns == ["f_good", "y"]

    pipe_dir = tmp_path / f"saved_fs_{method}_pipe"
    pipe.to_json(pipe_dir)
    pipe_restored = Pipeline.from_json(pipe_dir)
    assert pipe_restored.transform(df_multi)._columns == ["f_good", "y"]

    # 4. MemoryGuard enforcement on Step
    tight_mg = MemoryGuard(max_memory_mb=0.0001)
    with pytest.raises(MemoryLimitExceeded):
        FeatureSelector(cols, "y", method=method, **kw).fit(
            df_multi, memory_guard=tight_mg
        )

    # 5. YAML card estimate_state_bytes
    dc = DataChars(schema=df_multi._dataset.schema, n_rows=n, row_size_bytes=32)
    est = step.estimate_state_bytes(dc)
    assert isinstance(est, int) and est > 0
