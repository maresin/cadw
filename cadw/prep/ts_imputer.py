"""TimeSeriesImputer — out-of-core single and panel time-series gap imputation."""
from __future__ import annotations

from typing import Any, Optional, Sequence

import numpy as np
import pyarrow as pa

from cadw.core.memory_guard import MemoryGuard
from cadw.dataset import Dataset
from cadw.steps.base import StatefulTransformer

_HEADER_BYTES = 256
_VALID_TS_METHODS = frozenset({"linear", "time_aware", "pchip", "cubic", "nearest", "seasonal", "ffill", "bfill"})

class TimeSeriesImputer(StatefulTransformer):
    """Time-series & panel imputer supporting linear interpolation, ffill, bfill, and max gap `limit`."""

    is_barrier = True
    _streamable = False
    cadw_function = "TimeSeriesImputer"

    def __init__(
        self,
        columns: Optional[Sequence[str] | str] = None,
        *,
        time_col: str,
        group_col: Optional[str] = None,
        method: str = "linear",
        limit: Optional[int] = None,
        period: int = 1,
        fallback_fill: bool = True,
    ) -> None:
        if method not in _VALID_TS_METHODS:
            raise ValueError(f"TimeSeriesImputer: method must be one of {sorted(_VALID_TS_METHODS)}; got {method!r}")
        if not time_col or not isinstance(time_col, str):
            raise ValueError("TimeSeriesImputer: time_col must be a non-empty string")
        if limit is not None and int(limit) < 1:
            raise ValueError(f"TimeSeriesImputer: limit must be >= 1; got {limit}")
        if isinstance(columns, str):
            self.columns: Optional[list[str]] = [columns]
        elif columns is not None:
            self.columns = list(columns)
        else:
            self.columns = None
        self.time_col = str(time_col)
        self.group_col = group_col
        self.method = str(method)
        self.limit = int(limit) if limit is not None else None
        self.period = max(1, int(period))
        self.fallback_fill = bool(fallback_fill)
        self._col_medians_: dict[str, float] = {}

    def _resolve_cols(self, df) -> list[str]:
        skip = {self.time_col}
        if self.group_col is not None:
            skip.add(self.group_col)
        if self.columns is not None:
            for c in self.columns:
                if c not in df.columns:
                    raise KeyError(f"TimeSeriesImputer: unknown column {c!r}")
            return list(self.columns)
        schema = df._dataset.schema
        assert schema is not None
        return [
            c for c in df.columns
            if c not in skip and (pa.types.is_integer(schema.field(c).type) or pa.types.is_floating(schema.field(c).type))
        ]

    def fit(self, df, target=None, *, memory_guard: Optional[MemoryGuard] = None):
        if self.time_col not in df.columns:
            raise KeyError(f"TimeSeriesImputer: time_col {self.time_col!r} not in {df.columns}")
        if self.group_col is not None and self.group_col not in df.columns:
            raise KeyError(f"TimeSeriesImputer: group_col {self.group_col!r} not in {df.columns}")
        cols = self._resolve_cols(df)
        self.columns = cols
        self._col_medians_ = {}
        for c in cols:
            nn = df[df[c].notnull()]
            if nn.count() > 0:
                qv = nn.quantile(c, 0.5)
                self._col_medians_[c] = float(qv[0] if isinstance(qv, list) else qv)
            else:
                self._col_medians_[c] = 0.0
        self._fitted_ = True
        return self

    def _fill_1d_series(self, arr: np.ndarray, fallback: float, t_axis: Optional[np.ndarray] = None) -> np.ndarray:
        from scipy.interpolate import CubicSpline, PchipInterpolator, interp1d

        n = len(arr)
        out = arr.astype(np.float64, copy=True)
        isna = np.isnan(out)
        if not np.any(isna):
            return out
        if np.all(isna):
            return np.full(n, fallback, dtype=np.float64) if self.fallback_fill else out

        valid_idx = np.flatnonzero(~isna)
        x_all = t_axis if (t_axis is not None and len(t_axis) == n) else np.arange(n, dtype=np.float64)
        x_val = x_all[valid_idx]
        y_val = out[valid_idx]

        if self.method == "ffill":
            last_i = -1
            for i in range(n):
                if not isna[i]:
                    last_i = i
                elif last_i >= 0 and (self.limit is None or (i - last_i) <= self.limit):
                    out[i] = out[last_i]
        elif self.method == "bfill":
            next_i = -1
            for i in range(n - 1, -1, -1):
                if not isna[i]:
                    next_i = i
                elif next_i >= 0 and (self.limit is None or (next_i - i) <= self.limit):
                    out[i] = out[next_i]
        elif self.method == "seasonal":
            p = self.period
            for i in range(n):
                if not isna[i]:
                    continue
                if i - p >= 0 and not np.isnan(out[i - p]):
                    out[i] = out[i - p]
                elif i + p < n and not np.isnan(out[i + p]):
                    out[i] = out[i + p]
        else:
            if len(valid_idx) < 2 or self.method in ("linear", "time_aware"):
                xs = x_val if self.method == "time_aware" else valid_idx.astype(np.float64)
                xq = x_all if self.method == "time_aware" else np.arange(n, dtype=np.float64)
                interp_vals = np.interp(xq, xs, y_val)
            elif self.method == "pchip":
                interp_vals = PchipInterpolator(x_val, y_val, extrapolate=False)(x_all)
            elif self.method == "cubic" and len(valid_idx) >= 4:
                interp_vals = CubicSpline(x_val, y_val, extrapolate=False)(x_all)
            else:
                interp_vals = interp1d(x_val, y_val, kind="nearest", bounds_error=False)(x_all)

            if self.limit is None:
                out[isna] = interp_vals[isna]
            else:
                i = 0
                while i < n:
                    if not isna[i]:
                        i += 1
                        continue
                    j = i
                    while j < n and isna[j]:
                        j += 1
                    if i > 0 and j < n and (j - i) <= self.limit:
                        out[i:j] = interp_vals[i:j]
                    i = j

        if self.fallback_fill:
            rem = np.isnan(out)
            if np.any(rem):
                out[rem] = fallback
        return out

    def transform(self, df):
        if not getattr(self, "_fitted_", False):
            raise RuntimeError("TimeSeriesImputer: call fit() before transform()")
        from cadw import CadwDataFrame

        mg = getattr(df, "_memory_guard", None) or MemoryGuard(max_memory_mb=64)
        cols = self._resolve_cols(df)
        target_set = set(cols)

        sort_keys = [self.group_col, self.time_col] if self.group_col is not None else [self.time_col]
        sorted_df = df.sort_values(sort_keys, ascending=True)
        out_schema = pa.schema([
            pa.field(c, pa.float64(), nullable=True) if c in target_set else sorted_df._dataset.schema.field(c)
            for c in sorted_df._columns
        ])

        # Group-aware streaming state across batches
        carry: dict[Any, dict[str, list[float]]] = {}
        carry_t: dict[Any, list[float]] = {}
        carry_meta: dict[Any, list[pa.RecordBatch]] = {}

        def _flush_group(g_key: Any):
            batches_g = carry_meta.pop(g_key, [])
            cols_g = carry.pop(g_key, {})
            t_g = np.asarray(carry_t.pop(g_key, []), dtype=np.float64)
            if not batches_g:
                return
            filled_cols = {
                c: self._fill_1d_series(np.asarray(cols_g[c], dtype=np.float64), self._col_medians_.get(c, 0.0), t_axis=t_g)
                for c in cols
            }
            pos = 0
            for b in batches_g:
                nb = b.num_rows
                arrays = [
                    pa.array(filled_cols[c][pos : pos + nb], type=pa.float64()) if c in target_set else b.column(c)
                    for c in sorted_df._columns
                ]
                pos += nb
                yield pa.RecordBatch.from_arrays(arrays, schema=out_schema)

        def _iter_out():
            active_g: Any = object()
            for b in sorted_df._iter_filtered_batches():
                if b.num_rows == 0:
                    continue
                mg.check_batch(b, name="ts_imputer.transform", extra_factor=2.5)
                if self.group_col is None:
                    g_key = "__single__"
                    if active_g != g_key:
                        active_g = g_key
                        carry[g_key] = {c: [] for c in cols}
                        carry_t[g_key] = []
                        carry_meta[g_key] = []
                    for c in cols:
                        carry[g_key][c].extend(b.column(c).to_numpy(zero_copy_only=False).astype(np.float64).tolist())
                    carry_t[g_key].extend(b.column(self.time_col).to_numpy(zero_copy_only=False).astype(np.float64).tolist())
                    carry_meta[g_key].append(b)
                else:
                    g_vals = b.column(self.group_col).to_pylist()
                    uniq_ordered = list(dict.fromkeys(g_vals))
                    for gk in uniq_ordered:
                        if active_g != gk and active_g in carry:
                            yield from _flush_group(active_g)
                        active_g = gk
                        if gk not in carry:
                            carry[gk] = {c: [] for c in cols}
                            carry_t[gk] = []
                            carry_meta[gk] = []
                        mask = pa.array([v == gk for v in g_vals], type=pa.bool_())
                        sub_b = b.filter(mask)
                        for c in cols:
                            carry[gk][c].extend(sub_b.column(c).to_numpy(zero_copy_only=False).astype(np.float64).tolist())
                        carry_t[gk].extend(sub_b.column(self.time_col).to_numpy(zero_copy_only=False).astype(np.float64).tolist())
                        carry_meta[gk].append(sub_b)
            if active_g in carry:
                yield from _flush_group(active_g)

        ds = Dataset.from_batches(out_schema, _iter_out(), df._new_dataset_dir())
        return CadwDataFrame(ds, memory_guard=mg, spill_dir=getattr(df, "_spill_dir", None))

    def estimate_state_bytes(self, dc=None) -> int:
        return _HEADER_BYTES + len(self._col_medians_) * 32

    def to_dict(self) -> dict[str, Any]:
        return {
            "columns": list(self.columns) if self.columns is not None else None,
            "time_col": self.time_col, "group_col": self.group_col, "method": self.method,
            "limit": self.limit, "fallback_fill": self.fallback_fill,
            "col_medians": dict(self._col_medians_), "fitted": bool(getattr(self, "_fitted_", False)),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "TimeSeriesImputer":
        if "state" in d and isinstance(d["state"], dict):
            d = {**d, **d["state"]}
        obj = cls(
            columns=d.get("columns"), time_col=d["time_col"], group_col=d.get("group_col"),
            method=d.get("method", "linear"), limit=d.get("limit"), fallback_fill=bool(d.get("fallback_fill", True)),
        )
        obj._col_medians_ = dict(d.get("col_medians", {}))
        obj._fitted_ = bool(d.get("fitted", False))
        return obj

from cadw.pipeline import register_step_type as _register_step_type
_register_step_type("TimeSeriesImputer", TimeSeriesImputer)
