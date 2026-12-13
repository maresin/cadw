"""Out-of-core outlier capping transformers: Winsorizer and IQRClipper."""
from __future__ import annotations

from typing import Any, Optional, Sequence

import numpy as np
import pyarrow as pa

from cadw.core.memory_guard import MemoryGuard
from cadw.dataset import Dataset
from cadw.steps.base import StatefulTransformer

_HEADER_BYTES = 256

class _BaseClipper(StatefulTransformer):
    """Base class for out-of-core column-wise bound clipping with optional outlier flags."""

    is_barrier = True
    _streamable = False

    def __init__(
        self,
        columns: Optional[Sequence[str] | str] = None,
        *,
        add_indicator: bool = False,
    ) -> None:
        if isinstance(columns, str):
            self.columns: Optional[list[str]] = [columns]
        elif columns is not None:
            self.columns = list(columns)
        else:
            self.columns = None
        self.add_indicator = bool(add_indicator)
        self._bounds_: dict[str, tuple[float, float]] = {}

    def _resolve_cols(self, df) -> list[str]:
        if self.columns is not None:
            for c in self.columns:
                if c not in df.columns:
                    raise KeyError(f"{self.__class__.__name__}: unknown column {c!r}")
            return list(self.columns)
        schema = df._dataset.schema
        assert schema is not None
        return [
            c for c in df.columns
            if pa.types.is_integer(schema.field(c).type) or pa.types.is_floating(schema.field(c).type)
        ]

    def _out_schema(self, schema: pa.Schema) -> pa.Schema:
        cols = self.columns or []
        col_set = set(cols)
        fields = [
            pa.field(f.name, pa.float64(), nullable=True) if f.name in col_set else pa.field(f.name, f.type, nullable=True)
            for f in schema
        ]
        if self.add_indicator:
            for c in cols:
                fields.append(pa.field(f"{c}_is_outlier", pa.float64(), nullable=True))
        return pa.schema(fields)

    def transform_batches(self, batches, schema: pa.Schema):
        if not getattr(self, "_fitted_", False):
            raise RuntimeError(f"{self.__class__.__name__}: call fit() before transform()")
        cols = self.columns or []
        col_set = set(cols)
        out_schema = self._out_schema(schema)
        for b in batches:
            arrays: list[pa.Array] = []
            ind_arrays: list[pa.Array] = []
            for f in schema:
                if f.name in col_set:
                    arr = b.column(f.name).to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
                    lo, hi = self._bounds_[f.name]
                    arrays.append(pa.array(np.clip(arr, lo, hi), type=pa.float64()))
                    if self.add_indicator:
                        ind_arrays.append(pa.array((~np.isnan(arr) & ((arr < lo) | (arr > hi))).astype(np.float64), type=pa.float64()))
                else:
                    arrays.append(b.column(f.name))
            arrays.extend(ind_arrays)
            yield pa.RecordBatch.from_arrays(arrays, schema=out_schema)

    def transform(self, df):
        from cadw import CadwDataFrame
        mg = getattr(df, "_memory_guard", None) or MemoryGuard(max_memory_mb=64)
        self.columns = self._resolve_cols(df)
        out_schema = self._out_schema(df._dataset.schema)
        ds = Dataset.from_batches(out_schema, self.transform_batches(df._iter_filtered_batches(), df._dataset.schema), df._new_dataset_dir())
        return CadwDataFrame(ds, memory_guard=mg, spill_dir=getattr(df, "_spill_dir", None))

    def state_bytes(self) -> int:
        return _HEADER_BYTES + len(self._bounds_) * 32 if self._bounds_ else 0

    def estimate_state_bytes(self, dc=None) -> int:
        d = len(self.columns) if self.columns else (len(getattr(dc, "columns", ())) or 8)
        return _HEADER_BYTES + d * 32

class Winsorizer(_BaseClipper):
    """Out-of-core quantile tail clipper (capping values at [lower_q, upper_q])."""

    cadw_function = "Winsorizer"

    def __init__(self, columns: Optional[Sequence[str] | str] = None, *, limits: tuple[float, float] = (0.01, 0.01), add_indicator: bool = False) -> None:
        super().__init__(columns=columns, add_indicator=add_indicator)
        lo_l, hi_l = float(limits[0]), float(limits[1])
        if not (0.0 <= lo_l < 0.5 and 0.0 <= hi_l < 0.5):
            raise ValueError(f"Winsorizer: limits must be in [0, 0.5); got {limits}")
        self.limits = (lo_l, hi_l)

    def fit(self, df, target=None, *, memory_guard: Optional[MemoryGuard] = None):
        mg = memory_guard if memory_guard is not None else getattr(df, "_memory_guard", None) or MemoryGuard(max_memory_mb=64)
        cols = self._resolve_cols(df)
        self.columns = cols
        self._bounds_ = {}
        q_lo, q_hi = self.limits[0], 1.0 - self.limits[1]
        for c in cols:
            nn = df.select([c])[df[c].notnull()]
            if nn.count() == 0:
                self._bounds_[c] = (-np.inf, np.inf)
            else:
                res = nn.quantile(c, [q_lo, q_hi])
                vals = res if isinstance(res, list) else [res, res]
                self._bounds_[c] = (float(vals[0]), float(vals[1]))
        mg.check_state(self.estimate_state_bytes(), name="winsorizer.state")
        self._fitted_ = True
        return self

    def to_dict(self) -> dict[str, Any]:
        return {
            "columns": list(self.columns) if self.columns is not None else None,
            "limits": list(self.limits), "add_indicator": self.add_indicator,
            "bounds": {k: list(v) for k, v in self._bounds_.items()},
            "fitted": bool(getattr(self, "_fitted_", False)),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Winsorizer":
        if "state" in d and isinstance(d["state"], dict):
            d = {**d, **d["state"]}
        lims = d.get("limits", [0.01, 0.01])
        obj = cls(columns=d.get("columns"), limits=(float(lims[0]), float(lims[1])), add_indicator=bool(d.get("add_indicator", False)))
        obj._bounds_ = {k: (float(v[0]), float(v[1])) for k, v in d.get("bounds", {}).items()}
        obj._fitted_ = bool(d.get("fitted", False))
        return obj

class IQRClipper(_BaseClipper):
    """Out-of-core Tukey fence outlier clipper [Q1 - factor * IQR, Q3 + factor * IQR]."""

    cadw_function = "IQRClipper"

    def __init__(self, columns: Optional[Sequence[str] | str] = None, *, factor: float = 1.5, add_indicator: bool = False) -> None:
        super().__init__(columns=columns, add_indicator=add_indicator)
        if float(factor) <= 0.0:
            raise ValueError(f"IQRClipper: factor must be > 0; got {factor}")
        self.factor = float(factor)

    def fit(self, df, target=None, *, memory_guard: Optional[MemoryGuard] = None):
        mg = memory_guard if memory_guard is not None else getattr(df, "_memory_guard", None) or MemoryGuard(max_memory_mb=64)
        cols = self._resolve_cols(df)
        self.columns = cols
        self._bounds_ = {}
        k = self.factor
        for c in cols:
            nn = df.select([c])[df[c].notnull()]
            if nn.count() == 0:
                self._bounds_[c] = (-np.inf, np.inf)
            else:
                res = nn.quantile(c, [0.25, 0.75])
                q1, q3 = (float(res[0]), float(res[1])) if isinstance(res, list) else (float(res), float(res))
                iqr = max(q3 - q1, 0.0)
                self._bounds_[c] = (q1 - k * iqr, q3 + k * iqr)
        mg.check_state(self.estimate_state_bytes(), name="iqr_clipper.state")
        self._fitted_ = True
        return self

    def to_dict(self) -> dict[str, Any]:
        return {
            "columns": list(self.columns) if self.columns is not None else None,
            "factor": self.factor, "add_indicator": self.add_indicator,
            "bounds": {k: list(v) for k, v in self._bounds_.items()},
            "fitted": bool(getattr(self, "_fitted_", False)),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "IQRClipper":
        if "state" in d and isinstance(d["state"], dict):
            d = {**d, **d["state"]}
        obj = cls(columns=d.get("columns"), factor=float(d.get("factor", 1.5)), add_indicator=bool(d.get("add_indicator", False)))
        obj._bounds_ = {k: (float(v[0]), float(v[1])) for k, v in d.get("bounds", {}).items()}
        obj._fitted_ = bool(d.get("fitted", False))
        return obj

from cadw.pipeline import register_step_type as _register_step_type
_register_step_type("Winsorizer", Winsorizer)
_register_step_type("IQRClipper", IQRClipper)
