"""Tests for cadw.adapters (MiniBatchNeuralAdapter & ONNXPredictor)."""
from __future__ import annotations

import numpy as np
import pyarrow as pa
import pytest

from cadw import CadwDataFrame
from cadw.adapters import MiniBatchNeuralAdapter, ONNXPredictor
from cadw.core.memory_guard import MemoryGuard, MemoryLimitExceeded
from cadw.pipeline import Pipeline


def _collect_table(df: CadwDataFrame) -> pa.Table:
    return pa.Table.from_batches(list(df._iter_filtered_batches()))


def _make_df(n: int = 120, budget_mb: float = 64.0) -> CadwDataFrame:
    rng = np.random.default_rng(7)
    x0 = rng.normal(0.0, 1.0, n)
    x1 = rng.normal(0.0, 1.0, n)
    y = 2.0 * x0 - 3.0 * x1 + 0.5
    tbl = pa.table({
        "x0": pa.array(x0, type=pa.float64()),
        "x1": pa.array(x1, type=pa.float64()),
        "y": pa.array(y, type=pa.float64()),
    })
    return CadwDataFrame.from_table(tbl, memory_guard=MemoryGuard(max_memory_mb=budget_mb))


def test_minibatch_neural_adapter_sgd_in_pipeline():
    df = _make_df(n=120, budget_mb=64.0)
    w = np.zeros(2, dtype=np.float32)
    b_val = np.zeros(1, dtype=np.float32)
    lr = 0.1

    def _train_step(X_b: np.ndarray, y_b: np.ndarray | None) -> None:
        assert y_b is not None
        y32 = y_b.astype(np.float32)
        pred = X_b @ w + b_val[0]
        err = pred - y32
        w[:] -= lr * (X_b.T @ err) / len(X_b)
        b_val[0] -= lr * float(np.mean(err))

    def _predict_step(X_b: np.ndarray) -> np.ndarray:
        return X_b @ w + b_val[0]

    nn_step = MiniBatchNeuralAdapter(
        train_batch_fn=_train_step,
        predict_batch_fn=_predict_step,
        X_cols=["x0", "x1"],
        y_col="y",
        epochs=150,
        output_col="nn_pred",
        model_state_bytes=4096,
    )
    pipe = Pipeline(memory_guard=MemoryGuard(max_memory_mb=64.0))
    pipe.add_step("mlp", nn_step)
    pipe.fit(df, target="y")

    out = _collect_table(pipe.predict(df))
    preds = out.column("nn_pred").to_numpy()
    y_true = out.column("y").to_numpy()
    np.testing.assert_allclose(preds, y_true, rtol=1e-2, atol=1e-2)


def test_neural_adapters_memory_guard_and_onnx_roundtrip(tmp_path):
    tiny_df = _make_df(n=120, budget_mb=0.001)
    with pytest.raises(MemoryLimitExceeded):
        MiniBatchNeuralAdapter(
            train_batch_fn=lambda X, y: None,
            predict_batch_fn=lambda X: np.zeros(len(X)),
            X_cols=["x0", "x1"],
            y_col="y",
            model_state_bytes=65_536,
        ).fit(tiny_df)

    fake_onnx = tmp_path / "compact_mlp.onnx"
    fake_onnx.write_bytes(b"ONNX_DUMMY_HEADER" * 100)
    onnx_step = ONNXPredictor(fake_onnx, X_cols=["x0", "x1"], output_col="mlp_out")
    assert onnx_step.estimate_state_bytes() > 1_048_576
    restored = ONNXPredictor.from_dict(onnx_step.to_dict())
    assert restored.to_dict() == onnx_step.to_dict()

    with pytest.raises(MemoryLimitExceeded):
        onnx_step.predict(tiny_df)
