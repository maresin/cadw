"""Strictly mini-batch neural network adapter (zero full-dataset materialization)."""
from __future__ import annotations

from typing import Callable, Optional, Sequence

import numpy as np
import pyarrow as pa

from cadw.core.memory_guard import MemoryGuard
from cadw.dataset import Dataset
from cadw.steps.base import Model

_HEADER_BYTES = 512


class MiniBatchNeuralAdapter(Model):
    """Mini-batch neural network step with guaranteed O(batch + weights) RAM."""

    is_barrier = True
    cadw_function = "MiniBatchNeuralAdapter"

    __slots__ = (
        "_train_batch_fn",
        "_predict_batch_fn",
        "_X_cols",
        "_y_col",
        "_epochs",
        "_output_col",
        "_batch_size",
        "_model_state_bytes",
    )

    def __init__(
        self,
        *,
        train_batch_fn: Optional[Callable[[np.ndarray, Optional[np.ndarray]], None]] = None,
        predict_batch_fn: Callable[[np.ndarray], np.ndarray],
        X_cols: Optional[Sequence[str] | str] = None,
        y_col: Optional[str] = None,
        epochs: int = 1,
        output_col: str = "nn_pred",
        batch_size: Optional[int] = None,
        model_state_bytes: int = 262_144,
    ) -> None:
        if int(epochs) < 1:
            raise ValueError(f"MiniBatchNeuralAdapter: epochs must be >= 1; got {epochs}")
        if int(model_state_bytes) < 0:
            raise ValueError("MiniBatchNeuralAdapter: model_state_bytes must be >= 0")

        if isinstance(X_cols, str):
            self._X_cols: Optional[list[str]] = [X_cols]
        elif X_cols is not None:
            self._X_cols = list(X_cols)
        else:
            self._X_cols = None

        self._train_batch_fn = train_batch_fn
        self._predict_batch_fn = predict_batch_fn
        self._y_col: Optional[str] = str(y_col) if y_col is not None else None
        self._epochs = int(epochs)
        self._output_col = str(output_col)
        self._batch_size = batch_size
        self._model_state_bytes = int(model_state_bytes)
        if train_batch_fn is None:
            self._fitted_ = True

    def _resolve_cols(self, df, y_col: Optional[str]) -> list[str]:
        if self._X_cols is not None:
            return list(self._X_cols)
        schema = df._dataset.schema
        assert schema is not None
        cols = [
            c for c in df._columns
            if c != y_col
            and (pa.types.is_integer(schema.field(c).type) or pa.types.is_floating(schema.field(c).type))
        ]
        if not cols:
            raise ValueError("MiniBatchNeuralAdapter: no numeric feature columns found")
        return cols

    def fit(self, df, target=None, *, memory_guard: Optional[MemoryGuard] = None):
        y_c = self._y_col if self._y_col is not None else target
        if y_c is not None:
            self._y_col = str(y_c)
        cols = self._resolve_cols(df, self._y_col)
        self._X_cols = cols
        mg = memory_guard if memory_guard is not None else getattr(df, "_memory_guard", None)
        if mg is None:
            mg = MemoryGuard(max_memory_mb=64)

        mg.check_state(self.estimate_state_bytes(), name="neural_adapter.weights")

        if self._train_batch_fn is not None:
            for _epoch in range(self._epochs):
                for b in df._iter_filtered_batches():
                    if b.num_rows == 0:
                        continue
                    mg.check_batch(b, name="neural_adapter.train_batch", extra_factor=3.0)
                    X_b = np.column_stack(
                        [b.column(c).to_numpy(zero_copy_only=False) for c in cols]
                    ).astype(np.float32)
                    y_b = (
                        b.column(self._y_col).to_numpy(zero_copy_only=False)
                        if (self._y_col is not None and self._y_col in b.schema.names)
                        else None
                    )
                    self._train_batch_fn(X_b, y_b)

        self._fitted_ = True
        return self

    def predict(self, df):
        if not getattr(self, "_fitted_", False):
            raise RuntimeError("MiniBatchNeuralAdapter: call fit() before predict()")
        from cadw import CadwDataFrame
        mg = getattr(df, "_memory_guard", None) or MemoryGuard(max_memory_mb=64)
        mg.check_state(self.estimate_state_bytes(), name="neural_adapter.weights")
        cols = self._resolve_cols(df, self._y_col)

        out_schema = pa.schema([
            *list(df._dataset.schema),
            pa.field(self._output_col, pa.float64()),
        ])

        def _iter_out():
            for b in df._iter_filtered_batches():
                if b.num_rows == 0:
                    continue
                mg.check_batch(b, name="neural_adapter.predict_batch", extra_factor=2.5)
                X_b = np.column_stack(
                    [b.column(c).to_numpy(zero_copy_only=False) for c in cols]
                ).astype(np.float32)
                preds = np.asarray(self._predict_batch_fn(X_b), dtype=np.float64).reshape(-1)
                arrays = [b.column(c) for c in df._columns]
                arrays.append(pa.array(preds, type=pa.float64()))
                yield pa.RecordBatch.from_arrays(arrays, schema=out_schema)

        ds = Dataset.from_batches(out_schema, _iter_out(), df._new_dataset_dir())
        return CadwDataFrame(ds, memory_guard=mg, spill_dir=getattr(df, "_spill_dir", None))

    def estimate_state_bytes(self, dc=None) -> int:
        return _HEADER_BYTES + self._model_state_bytes
