"""Batched CPU-inference predictor for pre-trained compact ONNX neural models."""
from __future__ import annotations

import pathlib
from typing import Any, Optional, Sequence

import numpy as np
import pyarrow as pa

from cadw.core.memory_guard import MemoryGuard
from cadw.dataset import Dataset
from cadw.steps.base import Model

_SESSION_OVERHEAD_BYTES = 1_048_576


class ONNXPredictor(Model):
    """Streaming batched CPU inference step for a pre-trained `.onnx` model."""

    is_barrier = False
    requires_target = False
    cadw_function = "ONNXPredictor"

    __slots__ = (
        "_model_path",
        "_X_cols",
        "_input_name",
        "_output_name",
        "_output_col",
        "_batch_size",
        "_session",
    )

    def __init__(
        self,
        model_path: str | pathlib.Path,
        X_cols: Optional[Sequence[str] | str] = None,
        *,
        input_name: Optional[str] = None,
        output_name: Optional[str] = None,
        output_col: str = "onnx_pred",
        batch_size: Optional[int] = None,
    ) -> None:
        self._model_path = str(model_path)
        if isinstance(X_cols, str):
            self._X_cols: Optional[list[str]] = [X_cols]
        elif X_cols is not None:
            self._X_cols = list(X_cols)
        else:
            self._X_cols = None
        self._input_name = input_name
        self._output_name = output_name
        self._output_col = str(output_col)
        self._batch_size = batch_size
        self._session: Any = None
        self._fitted_ = True

    def _ensure_session(self) -> Any:
        if self._session is not None:
            return self._session
        try:
            import onnxruntime as ort  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "ONNXPredictor requires optional `onnxruntime` (pip install onnxruntime)"
            ) from exc
        p = pathlib.Path(self._model_path)
        if not p.is_file():
            raise FileNotFoundError(f"ONNXPredictor: model file not found: {p}")
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        self._session = ort.InferenceSession(
            str(p), sess_options=opts, providers=["CPUExecutionProvider"]
        )
        if self._input_name is None:
            self._input_name = str(self._session.get_inputs()[0].name)
        if self._output_name is None:
            self._output_name = str(self._session.get_outputs()[0].name)
        return self._session

    def _resolve_cols(self, df) -> list[str]:
        if self._X_cols is not None:
            return list(self._X_cols)
        schema = df._dataset.schema
        assert schema is not None
        cols = [
            c for c in df._columns
            if pa.types.is_integer(schema.field(c).type)
            or pa.types.is_floating(schema.field(c).type)
        ]
        if not cols:
            raise ValueError("ONNXPredictor: no numeric feature columns found")
        return cols

    def fit(self, df, target=None, *, memory_guard: Optional[MemoryGuard] = None):
        cols = self._resolve_cols(df)
        self._X_cols = cols
        mg = memory_guard if memory_guard is not None else getattr(df, "_memory_guard", None)
        if mg is not None:
            mg.check_state(self.estimate_state_bytes(), name="onnx_predictor.state")
        self._ensure_session()
        self._fitted_ = True
        return self

    def predict(self, df):
        from cadw import CadwDataFrame
        mg = getattr(df, "_memory_guard", None) or MemoryGuard(max_memory_mb=64)
        mg.check_state(self.estimate_state_bytes(), name="onnx_predictor.state")
        sess = self._ensure_session()
        cols = self._resolve_cols(df)
        in_name = self._input_name or str(sess.get_inputs()[0].name)
        out_name = self._output_name or str(sess.get_outputs()[0].name)

        out_schema = pa.schema([
            *list(df._dataset.schema),
            pa.field(self._output_col, pa.float64()),
        ])

        def _iter_out():
            for b in df._iter_filtered_batches():
                if b.num_rows == 0:
                    continue
                mg.check_batch(b, name="onnx_predictor.predict", extra_factor=2.5)
                X_b = np.column_stack(
                    [b.column(c).to_numpy(zero_copy_only=False) for c in cols]
                ).astype(np.float32)
                raw_out = sess.run([out_name], {in_name: X_b})[0]
                preds = np.asarray(raw_out, dtype=np.float64).reshape(b.num_rows, -1)[:, 0]
                arrays = [b.column(c) for c in df._columns]
                arrays.append(pa.array(preds, type=pa.float64()))
                yield pa.RecordBatch.from_arrays(arrays, schema=out_schema)

        ds = Dataset.from_batches(out_schema, _iter_out(), df._new_dataset_dir())
        return CadwDataFrame(ds, memory_guard=mg, spill_dir=getattr(df, "_spill_dir", None))

    def estimate_state_bytes(self, dc=None) -> int:
        p = pathlib.Path(self._model_path)
        file_bytes = int(p.stat().st_size) if p.is_file() else 0
        return _SESSION_OVERHEAD_BYTES + file_bytes * 2

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_path": self._model_path,
            "X_cols": list(self._X_cols) if self._X_cols is not None else None,
            "input_name": self._input_name,
            "output_name": self._output_name,
            "output_col": self._output_col,
            "batch_size": self._batch_size,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "ONNXPredictor":
        if "state" in d and isinstance(d["state"], dict):
            merged = dict(d)
            merged.update(d["state"])
            d = merged
        return cls(
            model_path=d["model_path"],
            X_cols=d.get("X_cols"),
            input_name=d.get("input_name"),
            output_name=d.get("output_name"),
            output_col=d.get("output_col", "onnx_pred"),
            batch_size=d.get("batch_size"),
        )


from cadw.pipeline import register_step_type as _register_step_type
_register_step_type("ONNXPredictor", ONNXPredictor)
