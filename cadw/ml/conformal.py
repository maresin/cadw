"""Out-of-core Split Conformal Prediction wrapper for distribution-free intervals."""
from __future__ import annotations

import copy
import importlib
import math
from typing import Any, Optional

import numpy as np
import pyarrow as pa

from cadw.core.memory_guard import MemoryGuard
from cadw.dataset import Dataset
from cadw.steps.base import Model

_HEADER_BYTES = 256

class SplitConformal(Model):
    """Inductive Split Conformal regressor producing `[y_lower, y_upper]` intervals."""

    is_barrier = True
    cadw_function = "SplitConformal"

    __slots__ = (
        "_estimator",
        "_y_col",
        "_alpha",
        "_cal_fraction",
        "_output_col",
        "_lower_col",
        "_upper_col",
        "_q_hat",
    )

    def __init__(
        self,
        estimator: Any,
        *,
        y_col: Optional[str] = None,
        alpha: float = 0.1,
        cal_fraction: float = 0.25,
        output_col: Optional[str] = None,
        lower_col: Optional[str] = None,
        upper_col: Optional[str] = None,
    ) -> None:
        if not (0.0 < float(alpha) < 1.0):
            raise ValueError(f"SplitConformal: alpha must be in (0, 1); got {alpha}")
        if not (0.05 <= float(cal_fraction) <= 0.5):
            raise ValueError(f"SplitConformal: cal_fraction must be in [0.05, 0.5]; got {cal_fraction}")
        self._estimator = estimator
        self._y_col = y_col
        self._alpha = float(alpha)
        self._cal_fraction = float(cal_fraction)
        self._output_col = output_col
        self._lower_col = lower_col
        self._upper_col = upper_col
        self._q_hat: float = 0.0

    def fit(self, df, target=None, *, memory_guard: Optional[MemoryGuard] = None):
        from cadw.cv import train_test_split

        y_c = self._y_col if self._y_col is not None else target
        if y_c is None:
            y_c = getattr(self._estimator, "_y_col", None)
        if y_c is None:
            raise ValueError("SplitConformal: y_col / target is required")
        self._y_col = str(y_c)

        mg = memory_guard if memory_guard is not None else getattr(df, "_memory_guard", None) or MemoryGuard(max_memory_mb=64)

        tr_df, cal_df = train_test_split(df, test_size=self._cal_fraction, random_state=42)
        est = copy.deepcopy(self._estimator)
        try:
            est.fit(tr_df, target=self._y_col, memory_guard=mg)
        except TypeError:
            est.fit(tr_df)
        self._estimator = est

        pred_col = getattr(est, "_output_col", None) or getattr(est, "output_col", None) or f"{self._y_col}_pred"
        if self._output_col is None:
            self._output_col = str(pred_col)
        if self._lower_col is None:
            self._lower_col = f"{self._y_col}_lower"
        if self._upper_col is None:
            self._upper_col = f"{self._y_col}_upper"

        cal_preds_df = est.predict(cal_df)
        res_df = cal_preds_df.assign(
            __abs_err=lambda bdf: np.abs(
                bdf[self._y_col].to_numpy() - bdf[str(pred_col)].to_numpy()
            )
        )
        n_cal = max(1, int(res_df.count()))
        q_level = min(1.0, math.ceil((n_cal + 1) * (1.0 - self._alpha)) / n_cal)
        q_val = res_df.quantile("__abs_err", q_level)
        self._q_hat = float(q_val[0] if isinstance(q_val, list) else q_val)
        self._fitted_ = True
        return self

    def predict(self, df):
        if not getattr(self, "_fitted_", False):
            raise RuntimeError("SplitConformal: call fit() before predict()")
        from cadw import CadwDataFrame

        mg = getattr(df, "_memory_guard", None) or MemoryGuard(max_memory_mb=64)
        pred_df = self._estimator.predict(df)
        pcol = str(self._output_col)
        lcol = str(self._lower_col)
        ucol = str(self._upper_col)
        q = self._q_hat

        out_schema = pa.schema([
            *list(pred_df._dataset.schema),
            pa.field(lcol, pa.float64()),
            pa.field(ucol, pa.float64()),
        ])

        def _iter_out():
            for b in pred_df._iter_filtered_batches():
                if b.num_rows == 0:
                    continue
                mg.check_batch(b, name="split_conformal.predict", extra_factor=1.5)
                yhat = b.column(pcol).to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
                arrays = [b.column(c) for c in pred_df._columns]
                arrays.append(pa.array(yhat - q, type=pa.float64()))
                arrays.append(pa.array(yhat + q, type=pa.float64()))
                yield pa.RecordBatch.from_arrays(arrays, schema=out_schema)

        ds = Dataset.from_batches(out_schema, _iter_out(), df._new_dataset_dir())
        return CadwDataFrame(ds, memory_guard=mg, spill_dir=getattr(df, "_spill_dir", None))

    def estimate_state_bytes(self, dc=None) -> int:
        base = 0
        fn = getattr(self._estimator, "estimate_state_bytes", None)
        if callable(fn):
            try:
                base = int(fn(dc))  # type: ignore[arg-type]
            except TypeError:
                base = int(fn())  # type: ignore[arg-type]
        return _HEADER_BYTES + base

    def to_dict(self) -> dict[str, Any]:
        cls = type(self._estimator)
        return {
            "estimator": {
                "module": cls.__module__,
                "qualname": cls.__name__,
                "state": self._estimator.to_dict() if hasattr(self._estimator, "to_dict") else {},
            },
            "y_col": self._y_col,
            "alpha": self._alpha,
            "cal_fraction": self._cal_fraction,
            "output_col": self._output_col,
            "lower_col": self._lower_col,
            "upper_col": self._upper_col,
            "q_hat": self._q_hat,
            "fitted": bool(getattr(self, "_fitted_", False)),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "SplitConformal":
        if "state" in d and isinstance(d["state"], dict):
            d = {**d, **d["state"]}
        est_info = d["estimator"]
        mod = importlib.import_module(est_info["module"])
        est_cls = getattr(mod, est_info["qualname"])
        est = est_cls.from_dict(est_info.get("state", {}))
        obj = cls(
            est,
            y_col=d.get("y_col"),
            alpha=float(d.get("alpha", 0.1)),
            cal_fraction=float(d.get("cal_fraction", 0.25)),
            output_col=d.get("output_col"),
            lower_col=d.get("lower_col"),
            upper_col=d.get("upper_col"),
        )
        obj._q_hat = float(d.get("q_hat", 0.0))
        obj._fitted_ = bool(d.get("fitted", False))
        return obj

from cadw.pipeline import register_step_type as _register_step_type
_register_step_type("SplitConformal", SplitConformal)
