import json
import numpy as np
import pyarrow as pa
import pytest

from cadw.core.memory_guard import MemoryGuard, MemoryLimitExceeded
from cadw.core.models import DataChars
from cadw.dataframe import CadwDataFrame
from cadw.dataset import Dataset
from cadw.ml.chains import ClassifierChains
from cadw.pipeline import Pipeline


def _mk_multilabel_df(
    X: np.ndarray,
    Y: np.ndarray,
    tmp_path,
    name: str = "ds",
    batch_size: int = 20,
) -> CadwDataFrame:
    schema = pa.schema([
        pa.field("x0", pa.float64(), nullable=True),
        pa.field("x1", pa.float64(), nullable=True),
        pa.field("a", pa.float64(), nullable=True),
        pa.field("b", pa.float64(), nullable=True),
    ])
    batches = [
        pa.RecordBatch.from_arrays(
            [
                pa.array(X[i:i + batch_size, 0]),
                pa.array(X[i:i + batch_size, 1]),
                pa.array(Y[i:i + batch_size, 0]),
                pa.array(Y[i:i + batch_size, 1]),
            ],
            schema=schema,
        )
        for i in range(0, len(X), batch_size)
    ]
    ds = Dataset.from_batches(schema, batches, str(tmp_path / name))
    return CadwDataFrame(ds)


def _col_to_numpy(df: CadwDataFrame, col: str) -> np.ndarray:
    parts = [b.column(col).to_numpy() for b in df._iter_filtered_batches()]
    return np.concatenate(parts) if parts else np.array([], dtype=np.int64)


@pytest.mark.parametrize("chain_flag", [True, False])
def test_chains_step_full_contract(tmp_path, chain_flag):
    rng = np.random.default_rng(42)
    X = rng.normal(0.0, 1.0, size=(80, 2))
    ya = (X[:, 0] > 0.0).astype(np.float64)
    yb = ((X[:, 1] + 0.5 * ya) > 0.2).astype(np.float64)
    Y = np.column_stack([ya, yb])

    tag = "chain" if chain_flag else "ovr"
    df_single = _mk_multilabel_df(X, Y, tmp_path, f"{tag}_single", batch_size=80)
    df_multi = _mk_multilabel_df(X, Y, tmp_path, f"{tag}_multi", batch_size=16)

    # 1. Standalone + JSON roundtrip + Pattern C predict_numpy
    step = ClassifierChains(
        ["x0", "x1"],
        ["a", "b"],
        chain=chain_flag,
        n_estimators=10,
        max_depth=2,
        batch_size=16,
    )
    assert step.state_bytes() == 0

    step.fit(df_multi)
    sb = step.state_bytes()
    assert sb > 0

    # Pattern C: predict_numpy == ChainsModel.predict_numpy
    np_preds = step.predict_numpy(X)
    np_proba = step.predict_proba_numpy(X)
    np.testing.assert_array_equal(np_preds, step.model_.predict_numpy(X))
    np.testing.assert_allclose(np_proba, step.model_.predict_proba_numpy(X))

    # 3. Multi-batch parity (batch_size=16 vs single batch)
    pred_multi_df = step.predict(df_multi)
    p0_multi = _col_to_numpy(pred_multi_df, "pred_0")
    p1_multi = _col_to_numpy(pred_multi_df, "pred_1")

    pred_single_df = (
        ClassifierChains(
            ["x0", "x1"],
            ["a", "b"],
            chain=chain_flag,
            n_estimators=10,
            max_depth=2,
        )
        .fit(df_single)
        .predict(df_single)
    )
    p0_single = _col_to_numpy(pred_single_df, "pred_0")
    p1_single = _col_to_numpy(pred_single_df, "pred_1")
    np.testing.assert_array_equal(p0_multi, p0_single)
    np.testing.assert_array_equal(p1_multi, p1_single)
    np.testing.assert_array_equal(np.column_stack([p0_multi, p1_multi]), np_preds)
    assert step.state_bytes() == sb

    payload = json.loads(json.dumps(step.to_dict()))
    restored = ClassifierChains.from_dict(payload)
    assert restored.state_bytes() == sb
    np.testing.assert_array_equal(
        p0_multi, _col_to_numpy(restored.predict(df_multi), "pred_0")
    )

    # 2. Pipeline + JSON serialization (to_json / from_json)
    pipe = Pipeline()
    pipe.add_step(
        "chains",
        ClassifierChains(
            ["x0", "x1"],
            ["a", "b"],
            chain=chain_flag,
            n_estimators=10,
            max_depth=2,
        ),
    )
    pipe.fit(df_multi, target="a")
    pipe_p0 = _col_to_numpy(pipe.predict(df_multi), "pred_0")
    np.testing.assert_array_equal(p0_multi, pipe_p0)

    pipe_dir = tmp_path / f"saved_chains_{tag}_pipe"
    pipe.to_json(pipe_dir)
    pipe_restored = Pipeline.from_json(pipe_dir)
    np.testing.assert_array_equal(
        pipe_p0, _col_to_numpy(pipe_restored.predict(df_multi), "pred_0")
    )

    # 4. MemoryGuard enforcement on Step
    tight_mg = MemoryGuard(max_memory_mb=0.0005)
    with pytest.raises(MemoryLimitExceeded):
        ClassifierChains(["x0", "x1"], ["a", "b"], n_estimators=20).fit(
            df_multi, memory_guard=tight_mg
        )

    # 5. YAML card estimate_state_bytes
    dc = DataChars(schema=df_multi._dataset.schema, n_rows=80, row_size_bytes=32)
    est = step.estimate_state_bytes(dc)
    assert isinstance(est, int) and est >= 0
