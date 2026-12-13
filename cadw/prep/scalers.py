"""Scalers for feature normalization (v0.9.2f).

Four Transformer-compatible scalers:
  - StandardScaler: (x - mean) / std  (population std, ddof=0, sklearn)
  - MinMaxScaler:   (x - min) * range / (max - min) + low
  - MaxAbsScaler:   x / max(|min|, |max|)
  - RobustScaler:   (x - median) / IQR  (Sort-based, per-column)

All are fitting-state Transformers:
  - fit(df, target=None) -> self
  - transform(df) -> CadwDataFrame
  - to_dict() / from_dict(d) — JSON-compatible (state embedded)
  - estimate_state_bytes(dc) -> int  (planner pre-fit)
  - state_bytes() -> int  (0 if unfit)

Memory: fit peak = batch + O(d). transform peak = batch + O(d).
Independent of N. See §9.2.1 (Reduce model).

Nullability (§13.4/169): all output fields nullable=True. Scaled
columns change dtype to float64; pass-through columns keep original
type but nullable forced True (Dataset.from_batches singleton rebuild
convention).
"""
from __future__ import annotations

import math
from typing import TYPE_CHECKING, Optional, Sequence

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from cadw.core.memory_guard import MemoryGuard
from cadw.dataset import Dataset
from cadw.ops.reduce import ReduceOp, reduce
from cadw.ops.reduce import NumericStatsOp as _NumericStatsOp  # v0.9.242
from cadw.steps.base import StatefulTransformer

if TYPE_CHECKING:
    from cadw.dataframe import CadwDataFrame
    from cadw.core.models import DataChars


from cadw.ml._common import _column_to_f64


from cadw.ml._common import _state_bytes_recursive


def _resolve_columns(
    columns: Optional[Sequence[str]], df: "CadwDataFrame",
) -> list[str]:
    if columns is not None:
        if isinstance(columns, str):
            columns = [columns]
        cols = list(columns)
        for c in cols:
            if c not in df.columns:
                raise KeyError(
                    f"scaler: column {c!r} not in {df.columns}"
                )
        return cols
    # Numeric-only auto-detect
    schema = df._dataset.schema
    assert schema is not None
    cols = []
    for c in df.columns:
        t = schema.field(c).type
        if pa.types.is_integer(t) or pa.types.is_floating(t):
            cols.append(c)
    return cols


def _output_schema(
    df: "CadwDataFrame", scaled_cols: set[str],
) -> pa.Schema:
    """All fields nullable=True (§13.4/169); scaled cols → float64."""
    schema = df._dataset.schema
    assert schema is not None
    fields = []
    for c in df._columns:
        if c in scaled_cols:
            fields.append(pa.field(c, pa.float64(), nullable=True))
        else:
            orig = schema.field(c)
            fields.append(pa.field(c, orig.type, nullable=True))
    return pa.schema(fields)


def _iter_transformed(
    df: "CadwDataFrame",
    scaled_cols: set[str],
    out_schema: pa.Schema,
    transform_fn,
):
    """Yield transformed batches. transform_fn(col, array) → array."""
    for b in df._iter_filtered_batches():
        arrays = []
        for c in df._columns:
            if c in scaled_cols:
                arr = pc.cast(b.column(c), pa.float64())
                arr = transform_fn(c, arr)
            else:
                arr = b.column(c)
            arrays.append(arr)
        yield pa.RecordBatch.from_arrays(arrays, schema=out_schema)


def _wrap_transformed(
    df: "CadwDataFrame", scaled_cols: set[str], transform_fn,
) -> "CadwDataFrame":
    from cadw.dataframe import CadwDataFrame
    out_schema = _output_schema(df, scaled_cols)
    new_ds = Dataset.from_batches(
        out_schema,
        _iter_transformed(df, scaled_cols, out_schema, transform_fn),
        df._new_dataset_dir(),
    )
    return CadwDataFrame(
        new_ds,
        memory_guard=df._memory_guard,
        spill_dir=df._spill_dir,
    )


# ============ StandardScaler ============

class StandardScaler(StatefulTransformer):
    """Standardize features: (x - mean) / std.

    - StandardScaler uses POPULATION std (ddof=0), matches sklearn.
    - Degenerate column (std=0, e.g. constant) → scale=1.0 (sklearn).
    - Nulls skipped in fit (nanmean/nanstd); nulls preserved in transform.
    - Output dtype float64 for scaled columns.
    """
    # v0.9.235: narrow step (per-batch transform, small state)
    is_barrier = False

    __slots__ = ("_columns", "_with_mean", "_with_std", "_mean", "_std")

    def __init__(
        self,
        columns: "str | Sequence[str] | None" = None,
        *,
        with_mean: bool = True,
        with_std: bool = True,
    ) -> None:
        if isinstance(columns, str):
            columns = [columns]
        self._columns = list(columns) if columns is not None else None
        self._with_mean = bool(with_mean)
        self._with_std = bool(with_std)
        self._mean: Optional[dict[str, float]] = None
        self._std: Optional[dict[str, float]] = None

    def fit(self, df, target=None):
        cols = _resolve_columns(self._columns, df)
        if not cols:
            raise ValueError("StandardScaler: no numeric columns to fit")
        self._columns = cols
        op = _NumericStatsOp(cols)
        result = reduce(df._iter_filtered_batches(), op, df._memory_guard,
                        log=False)
        n = result["n"].astype(np.float64)
        M2 = result["M2"]
        mean = result["mean"]
        var = np.where(n > 0, M2 / np.where(n > 0, n, 1.0), 0.0)
        std = np.sqrt(var)
        std = np.where(std > 0, std, 1.0)  # degenerate → 1.0
        self._mean = dict(zip(cols, mean.tolist()))
        self._std = dict(zip(cols, std.tolist()))
        self._fitted_ = True
        return self

    def transform(self, df):
        self._ensure_ready_for("transform")
        self._ensure_input_columns(self._columns, df._columns)
        assert self._columns is not None and self._mean is not None and self._std is not None
        cols_set = set(self._columns)
        mean = self._mean
        std = self._std
        wm = self._with_mean
        ws = self._with_std

        def _fn(c, arr):
            if wm:
                arr = pc.subtract(arr, pa.scalar(mean[c], type=pa.float64()))
            if ws:
                arr = pc.divide(arr, pa.scalar(std[c], type=pa.float64()))
            return arr

        return _wrap_transformed(df, cols_set, _fn)

    def fit_transform(self, df, target=None):
        self.fit(df, target=target)
        return self.transform(df)

    def estimate_state_bytes(self, dc):
        from cadw.core.yaml_formula_model import estimate_card_state_bytes
        d = len(self._columns) if self._columns is not None else len(dc.schema)
        return estimate_card_state_bytes('StandardScaler', dc, d_override=d)

    def state_bytes(self):
        if self._mean is None:
            return 0
        return (_state_bytes_recursive(self._mean)
                + _state_bytes_recursive(self._std))

    def to_dict(self):
        return {
            "columns": self._columns,
            "with_mean": self._with_mean,
            "with_std": self._with_std,
            "mean": self._mean,
            "std": self._std,
        }

    @classmethod
    def from_dict(cls, d):
        s = cls(
            columns=d.get("columns"),
            with_mean=d.get("with_mean", True),
            with_std=d.get("with_std", True),
        )
        if d.get("mean") is not None:
            s._mean = dict(d["mean"])
            s._std = dict(d["std"])
        s._fitted_ = True
        return s


# ============ MinMaxScaler ============

class MinMaxScaler(StatefulTransformer):
    """Scale features to [low, high] (default [0, 1]).

    - Degenerate (min==max) → constant output feature_range[0] (sklearn).
    - Nulls skipped in fit; preserved in transform.
    """
    # v0.9.235: narrow step (per-batch transform, small state)
    is_barrier = False

    __slots__ = (
        "_columns", "_feature_range", "_min", "_max", "_scale", "_min_adj",
    )

    def __init__(
        self,
        columns: "str | Sequence[str] | None" = None,
        *,
        feature_range: tuple[float, float] = (0.0, 1.0),
    ) -> None:
        if isinstance(columns, str):
            columns = [columns]
        if feature_range[0] >= feature_range[1]:
            raise ValueError(
                f"MinMaxScaler: feature_range must be (low, high) with "
                f"low < high; got {feature_range}"
            )
        self._columns = list(columns) if columns is not None else None
        self._feature_range = (float(feature_range[0]),
                               float(feature_range[1]))
        self._min: Optional[dict[str, float]] = None
        self._max: Optional[dict[str, float]] = None
        self._scale: Optional[dict[str, float]] = None
        self._min_adj: Optional[dict[str, float]] = None

    def fit(self, df, target=None):
        cols = _resolve_columns(self._columns, df)
        if not cols:
            raise ValueError("MinMaxScaler: no numeric columns to fit")
        self._columns = cols
        op = _NumericStatsOp(cols)
        result = reduce(df._iter_filtered_batches(), op, df._memory_guard,
                        log=False)
        n = result["n"]
        mn = result["min"]
        mx = result["max"]

        low, high = self._feature_range
        span = high - low
        self._min = {}
        self._max = {}
        self._scale = {}
        self._min_adj = {}
        for j, c in enumerate(cols):
            if int(n[j]) == 0:
                # All-null column: no-op (scale=1, min=0)
                self._min[c] = 0.0
                self._max[c] = 0.0
                self._scale[c] = 1.0
                self._min_adj[c] = 0.0
            else:
                mn_j = float(mn[j])
                mx_j = float(mx[j])
                data_range = mx_j - mn_j
                self._min[c] = mn_j
                self._max[c] = mx_j
                if data_range > 0:
                    scale = span / data_range
                    self._scale[c] = scale
                    self._min_adj[c] = low - mn_j * scale
                else:
                    # Constant column → scale=0 → output = low
                    self._scale[c] = 0.0
                    self._min_adj[c] = low
        self._fitted_ = True
        return self

    def transform(self, df):
        self._ensure_ready_for("transform")
        self._ensure_input_columns(self._columns, df._columns)
        assert self._columns is not None and self._scale is not None and self._min_adj is not None
        cols_set = set(self._columns)
        scale = self._scale
        min_adj = self._min_adj

        def _fn(c, arr):
            arr = pc.multiply(arr, pa.scalar(scale[c], type=pa.float64()))
            arr = pc.add(arr, pa.scalar(min_adj[c], type=pa.float64()))
            return arr

        return _wrap_transformed(df, cols_set, _fn)

    def fit_transform(self, df, target=None):
        self.fit(df, target=target)
        return self.transform(df)

    def estimate_state_bytes(self, dc):
        from cadw.core.yaml_formula_model import estimate_card_state_bytes
        d = len(self._columns) if self._columns is not None else len(dc.schema)
        return estimate_card_state_bytes('MinMaxScaler', dc, d_override=d)

    def state_bytes(self):
        if self._scale is None:
            return 0
        return (_state_bytes_recursive(self._min)
                + _state_bytes_recursive(self._max)
                + _state_bytes_recursive(self._scale)
                + _state_bytes_recursive(self._min_adj))

    def to_dict(self):
        return {
            "columns": self._columns,
            "feature_range": list(self._feature_range),
            "min": self._min,
            "max": self._max,
            "scale": self._scale,
            "min_adj": self._min_adj,
        }

    @classmethod
    def from_dict(cls, d):
        s = cls(
            columns=d.get("columns"),
            feature_range=tuple(d.get("feature_range", [0.0, 1.0])),
        )
        if d.get("scale") is not None:
            s._min = dict(d["min"])
            s._max = dict(d["max"])
            s._scale = dict(d["scale"])
            s._min_adj = dict(d["min_adj"])
            s._fitted_ = True
        return s


# ============ MaxAbsScaler ============

class MaxAbsScaler(StatefulTransformer):
    """Scale to [-1, 1] by dividing by max(|min|, |max|) per feature.

    - All-zero column → scale=1 (avoid division by zero).
    - Nulls skipped in fit; preserved in transform.
    """
    # v0.9.235: narrow step (per-batch transform, small state)
    is_barrier = False

    __slots__ = ("_columns", "_max_abs")

    def __init__(self, columns: "str | Sequence[str] | None" = None) -> None:
        if isinstance(columns, str):
            columns = [columns]
        self._columns = list(columns) if columns is not None else None
        self._max_abs: Optional[dict[str, float]] = None

    def fit(self, df, target=None):
        cols = _resolve_columns(self._columns, df)
        if not cols:
            raise ValueError("MaxAbsScaler: no numeric columns to fit")
        self._columns = cols
        op = _NumericStatsOp(cols)
        result = reduce(df._iter_filtered_batches(), op, df._memory_guard,
                        log=False)
        n = result["n"]
        mn = result["min"]
        mx = result["max"]
        self._max_abs = {}
        for j, c in enumerate(cols):
            if int(n[j]) == 0:
                self._max_abs[c] = 1.0
            else:
                mx_abs = max(abs(float(mn[j])), abs(float(mx[j])))
                self._max_abs[c] = mx_abs if mx_abs > 0 else 1.0
        self._fitted_ = True
        return self

    def transform(self, df):
        self._ensure_ready_for("transform")
        self._ensure_input_columns(self._columns, df._columns)
        assert self._columns is not None and self._max_abs is not None
        cols_set = set(self._columns)
        max_abs = self._max_abs

        def _fn(c, arr):
            return pc.divide(arr, pa.scalar(max_abs[c], type=pa.float64()))

        return _wrap_transformed(df, cols_set, _fn)

    def fit_transform(self, df, target=None):
        self.fit(df, target=target)
        return self.transform(df)

    def estimate_state_bytes(self, dc):
        from cadw.core.yaml_formula_model import estimate_card_state_bytes
        d = len(self._columns) if self._columns is not None else len(dc.schema)
        return estimate_card_state_bytes('MaxAbsScaler', dc, d_override=d)

    def state_bytes(self):
        if self._max_abs is None:
            return 0
        return _state_bytes_recursive(self._max_abs)

    def to_dict(self):
        return {
            "columns": self._columns,
            "max_abs": self._max_abs,
        }

    @classmethod
    def from_dict(cls, d):
        s = cls(columns=d.get("columns"))
        if d.get("max_abs") is not None:
            s._max_abs = dict(d["max_abs"])
            s._fitted_ = True
        return s


# ============ RobustScaler ============

class RobustScaler(StatefulTransformer):
    """Scale features using median and IQR (robust to outliers).

    - median = q50, IQR = q75 - q25.
    - IQR=0 (degenerate) → scale=1.
    - Nulls skipped in fit (df.quantile skipna=True); preserved in transform.
    - Wide data: per-column external_sort → O(d) sorts per fit.
      For d > 100, prefer StandardScaler (see §11.6).
    """
    # v0.9.235: narrow step (per-batch transform, small state)
    is_barrier = False

    __slots__ = ("_columns", "_median", "_iqr")

    def __init__(self, columns: "str | Sequence[str] | None" = None) -> None:
        if isinstance(columns, str):
            columns = [columns]
        self._columns = list(columns) if columns is not None else None
        self._median: Optional[dict[str, float]] = None
        self._iqr: Optional[dict[str, float]] = None

    def fit(self, df, target=None):
        cols = _resolve_columns(self._columns, df)
        if not cols:
            raise ValueError("RobustScaler: no numeric columns to fit")
        self._columns = cols
        median: dict[str, float] = {}
        iqr: dict[str, float] = {}
        for c in cols:
            q = df.quantile(c, [0.25, 0.5, 0.75])
            assert isinstance(q, list)
            q25, q50, q75 = q[0], q[1], q[2]
            if q50 != q50:  # NaN check
                median[c] = 0.0
                iqr[c] = 1.0
            else:
                median[c] = float(q50)
                iqr_val = float(q75 - q25)
                iqr[c] = iqr_val if iqr_val > 0 else 1.0
        self._median = median
        self._iqr = iqr
        self._fitted_ = True
        return self

    def transform(self, df):
        self._ensure_ready_for("transform")
        self._ensure_input_columns(self._columns, df._columns)
        assert self._columns is not None and self._median is not None and self._iqr is not None
        cols_set = set(self._columns)
        median = self._median
        iqr = self._iqr

        def _fn(c, arr):
            arr = pc.subtract(arr, pa.scalar(median[c], type=pa.float64()))
            arr = pc.divide(arr, pa.scalar(iqr[c], type=pa.float64()))
            return arr

        return _wrap_transformed(df, cols_set, _fn)

    def fit_transform(self, df, target=None):
        self.fit(df, target=target)
        return self.transform(df)

    def estimate_state_bytes(self, dc):
        from cadw.core.yaml_formula_model import estimate_card_state_bytes
        d = len(self._columns) if self._columns is not None else len(dc.schema)
        return estimate_card_state_bytes('RobustScaler', dc, d_override=d)

    def state_bytes(self):
        if self._median is None:
            return 0
        return (_state_bytes_recursive(self._median)
                + _state_bytes_recursive(self._iqr))

    def to_dict(self):
        return {
            "columns": self._columns,
            "median": self._median,
            "iqr": self._iqr,
        }

    @classmethod
    def from_dict(cls, d):
        s = cls(columns=d.get("columns"))
        if d.get("median") is not None:
            s._median = dict(d["median"])
            s._iqr = dict(d["iqr"])
            s._fitted_ = True
        return s



class QuantileTransformer(StatefulTransformer):
    """Out-of-core rank-based non-linear quantile transformer (uniform or normal output)."""

    is_barrier = True
    _streamable = False
    cadw_function = "QuantileTransformer"

    def __init__(
        self,
        columns: Optional[Sequence[str]] = None,
        *,
        n_quantiles: int = 1000,
        output_distribution: str = "uniform",
        subsample: int = 2000,
        random_state: int = 42,
    ) -> None:
        if output_distribution not in ("uniform", "normal"):
            raise ValueError(f"QuantileTransformer: output_distribution must be 'uniform' or 'normal'; got {output_distribution!r}")
        if int(n_quantiles) < 2:
            raise ValueError(f"QuantileTransformer: n_quantiles must be >= 2; got {n_quantiles}")
        self._columns = list(columns) if columns is not None else None
        self.n_quantiles = int(n_quantiles)
        self.output_distribution = str(output_distribution)
        self.subsample = int(subsample)
        self.random_state = int(random_state)
        self._quantiles_: dict[str, list[float]] = {}
        self._references_: list[float] = []

    def fit(self, df, target=None, *, memory_guard=None):
        from cadw.ops.sampling import reservoir_sample

        cols = _resolve_columns(self._columns, df)
        self._columns = cols
        refs = np.linspace(0.0, 1.0, self.n_quantiles)
        self._references_ = refs.tolist()
        self._quantiles_ = {}

        if cols:
            mg = memory_guard if memory_guard is not None else getattr(df, "_memory_guard", None)
            sub_df = df.select(cols)
            mat, _ = reservoir_sample(sub_df._iter_filtered_batches(), cols, k=self.subsample, seed=self.random_state, memory_guard=mg)
            for j, c in enumerate(cols):
                col_vals = mat[:, j] if mat.ndim == 2 and mat.shape[0] > 0 else np.asarray([], dtype=np.float64)
                col_vals = col_vals[~np.isnan(col_vals)]
                if len(col_vals) == 0:
                    self._quantiles_[c] = np.zeros(self.n_quantiles, dtype=np.float64).tolist()
                else:
                    self._quantiles_[c] = np.quantile(col_vals, refs).tolist()

        self._fitted_ = True
        return self

    def transform_batches(self, batches, schema: pa.Schema):
        if not getattr(self, "_fitted_", False):
            raise RuntimeError("QuantileTransformer: call fit() before transform()")
        from cadw.ops.stats import norm_ppf

        refs = np.asarray(self._references_, dtype=np.float64)
        cols = self._columns or []
        col_set = set(cols)
        out_schema = pa.schema([
            pa.field(f.name, pa.float64(), nullable=True) if f.name in col_set else pa.field(f.name, f.type, nullable=True)
            for f in schema
        ])
        for b in batches:
            out_arrays = []
            for name in out_schema.names:
                if name in col_set:
                    x = _column_to_f64(b.column(name))
                    qv = np.asarray(self._quantiles_[name], dtype=np.float64)
                    u = 0.5 * (np.interp(x, qv, refs) + (1.0 - np.interp(-x, -qv[::-1], 1.0 - refs[::-1])))
                    if self.output_distribution == "normal":
                        u_clip = np.clip(u, 1e-7, 1.0 - 1e-7)
                        u = np.array([norm_ppf(float(p)) for p in u_clip], dtype=np.float64)
                    out_arrays.append(pa.array(u, type=pa.float64()))
                else:
                    out_arrays.append(b.column(name))
            yield pa.RecordBatch.from_arrays(out_arrays, schema=out_schema)

    def transform(self, df):
        from cadw import CadwDataFrame
        cols = _resolve_columns(self._columns, df)
        out_schema = _output_schema(df, set(cols))
        ds = Dataset.from_batches(out_schema, self.transform_batches(df._iter_filtered_batches(), df._dataset.schema), df._new_dataset_dir())
        return CadwDataFrame(ds, memory_guard=df._memory_guard, spill_dir=getattr(df, "_spill_dir", None))

    def state_bytes(self) -> int:
        if not self._quantiles_:
            return 0
        return _state_bytes_recursive(self._quantiles_) + _state_bytes_recursive(self._references_)

    def estimate_state_bytes(self, dc=None) -> int:
        d = len(self._columns) if self._columns else ((len(getattr(dc, 'columns', ())) or 4) if dc is not None else 4)
        return 256 + d * self.n_quantiles * 8 + self.n_quantiles * 8

    def to_dict(self):
        return {
            "columns": self._columns, "n_quantiles": self.n_quantiles,
            "output_distribution": self.output_distribution, "subsample": self.subsample,
            "random_state": self.random_state, "quantiles": self._quantiles_,
            "references": self._references_, "fitted": bool(getattr(self, "_fitted_", False)),
        }

    @classmethod
    def from_dict(cls, d):
        if "state" in d and isinstance(d["state"], dict):
            d = {**d, **d["state"]}
        obj = cls(
            columns=d.get("columns"), n_quantiles=int(d.get("n_quantiles", 1000)),
            output_distribution=d.get("output_distribution", "uniform"),
            subsample=int(d.get("subsample", 100_000)), random_state=int(d.get("random_state", 42)),
        )
        obj._quantiles_ = dict(d.get("quantiles", {}))
        obj._references_ = list(d.get("references", []))
        obj._fitted_ = bool(d.get("fitted", False))
        return obj



class PowerTransformer(StatefulTransformer):
    """Out-of-core Yeo-Johnson or Box-Cox power transformation with optional standardization."""

    is_barrier = True
    _streamable = False
    cadw_function = "PowerTransformer"

    def __init__(
        self,
        columns: Optional[Sequence[str]] = None,
        *,
        method: str = "yeo-johnson",
        standardize: bool = True,
        subsample: int = 2000,
        random_state: int = 42,
    ) -> None:
        if method not in ("yeo-johnson", "box-cox"):
            raise ValueError(f"PowerTransformer: method must be 'yeo-johnson' or 'box-cox'; got {method!r}")
        self._columns = list(columns) if columns is not None else None
        self.method = str(method)
        self.standardize = bool(standardize)
        self.subsample = int(subsample)
        self.random_state = int(random_state)
        self._lambdas_: dict[str, float] = {}
        self._means_: dict[str, float] = {}
        self._stds_: dict[str, float] = {}

    @staticmethod
    def _apply_power(x: np.ndarray, lmbda: float, method: str) -> np.ndarray:
        xf = np.asarray(x, dtype=np.float64)
        if method == "box-cox":
            if np.any(xf <= 0.0):
                raise ValueError("PowerTransformer(method='box-cox'): input values must be strictly positive")
            return np.asarray(np.log(xf) if abs(lmbda) < 1e-12 else (np.power(xf, lmbda) - 1.0) / lmbda, dtype=np.float64)
        out = np.empty_like(xf, dtype=np.float64)
        pos = xf >= 0.0
        if np.any(pos):
            xp = xf[pos]
            out[pos] = np.log1p(xp) if abs(lmbda) < 1e-12 else (np.power(xp + 1.0, lmbda) - 1.0) / lmbda
        if np.any(~pos):
            xn = -xf[~pos]
            out[~pos] = -np.log1p(xn) if abs(lmbda - 2.0) < 1e-12 else -(np.power(xn + 1.0, 2.0 - lmbda) - 1.0) / (2.0 - lmbda)
        return out

    @staticmethod
    def _opt_power_lambda(sample: np.ndarray, method: str) -> float:
        """Maximize Gaussian log-likelihood over [-3, 3] via golden-section search (zero scipy)."""
        x = np.asarray(sample, dtype=np.float64)
        n = float(x.size)
        if method == "box-cox":
            log_jac = float(np.sum(np.log(x)))
        else:
            sgn = np.where(x >= 0.0, 1.0, -1.0)
            log_jac = float(np.sum(sgn * np.log1p(np.abs(x))))

        def _neg_ll(lmb: float) -> float:
            tx = PowerTransformer._apply_power(x, lmb, method)
            var = float(np.var(tx))
            if not np.isfinite(var) or var <= 1e-18:
                return float("inf")
            return 0.5 * n * float(np.log(var)) - (lmb - 1.0) * log_jac

        a, b = -3.0, 3.0
        gr = (np.sqrt(5.0) + 1.0) / 2.0
        c = b - (b - a) / gr
        d = a + (b - a) / gr
        fc, fd = _neg_ll(c), _neg_ll(d)
        for _ in range(45):
            if fc < fd:
                b, d, fd = d, c, fc
                c = b - (b - a) / gr
                fc = _neg_ll(c)
            else:
                a, c, fc = c, d, fd
                d = a + (b - a) / gr
                fd = _neg_ll(d)
        return float(0.5 * (a + b))
        out = np.empty_like(x, dtype=np.float64)
        pos = x >= 0.0
        if np.any(pos):
            xp = x[pos]
            out[pos] = np.log1p(xp) if abs(lmbda) < 1e-12 else (np.power(xp + 1.0, lmbda) - 1.0) / lmbda
        if np.any(~pos):
            xn = -x[~pos]
            out[~pos] = -np.log1p(xn) if abs(lmbda - 2.0) < 1e-12 else -(np.power(xn + 1.0, 2.0 - lmbda) - 1.0) / (2.0 - lmbda)
        return out

    def fit(self, df, target=None, *, memory_guard=None):
        from cadw.ops.sampling import reservoir_sample

        cols = _resolve_columns(self._columns, df)
        self._columns = cols
        self._lambdas_, self._means_, self._stds_ = {}, {}, {}

        if cols:
            mg = memory_guard if memory_guard is not None else getattr(df, "_memory_guard", None)
            sub_df = df.select(cols)
            mat, _ = reservoir_sample(sub_df._iter_filtered_batches(), cols, k=self.subsample, seed=self.random_state, memory_guard=mg)
            for j, c in enumerate(cols):
                sample = mat[:, j] if mat.ndim == 2 and mat.shape[0] > 0 else np.asarray([], dtype=np.float64)
                sample = sample[~np.isnan(sample)]
                if len(sample) < 3:
                    lmb = 1.0
                elif self.method == "box-cox":
                    if np.any(sample <= 0.0):
                        raise ValueError(f"PowerTransformer(method='box-cox'): column {c!r} has non-positive values")
                    lmb_bc: float = self._opt_power_lambda(sample, 'box-cox')
                    lmb = lmb_bc
                else:
                    lmb_yj: float = self._opt_power_lambda(sample, 'yeo-johnson')
                    lmb = lmb_yj
                self._lambdas_[c] = lmb
                if len(sample) > 0:
                    tx = self._apply_power(sample, lmb, self.method)
                    self._means_[c] = float(np.mean(tx))
                    sd = float(np.std(tx))
                    self._stds_[c] = sd if sd > 1e-12 else 1.0
                else:
                    self._means_[c] = 0.0
                    self._stds_[c] = 1.0

        self._fitted_ = True
        return self

    def transform_batches(self, batches, schema: pa.Schema):
        if not getattr(self, "_fitted_", False):
            raise RuntimeError("PowerTransformer: call fit() before transform()")
        cols = self._columns or []
        col_set = set(cols)
        out_schema = pa.schema([
            pa.field(f.name, pa.float64(), nullable=True) if f.name in col_set else pa.field(f.name, f.type, nullable=True)
            for f in schema
        ])
        for b in batches:
            out_arrays = []
            for name in out_schema.names:
                if name in col_set:
                    arr = _column_to_f64(b.column(name))
                    tx = self._apply_power(arr, self._lambdas_[name], self.method)
                    if self.standardize:
                        tx = (tx - self._means_[name]) / self._stds_[name]
                    out_arrays.append(pa.array(tx, type=pa.float64()))
                else:
                    out_arrays.append(b.column(name))
            yield pa.RecordBatch.from_arrays(out_arrays, schema=out_schema)

    def transform(self, df):
        from cadw import CadwDataFrame
        cols = _resolve_columns(self._columns, df)
        out_schema = _output_schema(df, set(cols))
        ds = Dataset.from_batches(out_schema, self.transform_batches(df._iter_filtered_batches(), df._dataset.schema), df._new_dataset_dir())
        return CadwDataFrame(ds, memory_guard=df._memory_guard, spill_dir=getattr(df, "_spill_dir", None))

    def state_bytes(self) -> int:
        if not self._lambdas_:
            return 0
        return _state_bytes_recursive(self._lambdas_) + _state_bytes_recursive(self._means_) + _state_bytes_recursive(self._stds_)

    def estimate_state_bytes(self, dc=None) -> int:
        d = len(self._columns) if self._columns else ((len(getattr(dc, 'columns', ())) or 4) if dc is not None else 4)
        return 256 + d * 24

    def to_dict(self):
        return {
            "columns": self._columns, "method": self.method, "standardize": self.standardize,
            "subsample": self.subsample, "random_state": self.random_state,
            "lambdas": self._lambdas_, "means": self._means_, "stds": self._stds_,
            "fitted": bool(getattr(self, "_fitted_", False)),
        }

    @classmethod
    def from_dict(cls, d):
        if "state" in d and isinstance(d["state"], dict):
            d = {**d, **d["state"]}
        obj = cls(
            columns=d.get("columns"), method=d.get("method", "yeo-johnson"),
            standardize=bool(d.get("standardize", True)), subsample=int(d.get("subsample", 100_000)),
            random_state=int(d.get("random_state", 42)),
        )
        obj._lambdas_ = dict(d.get("lambdas", {}))
        obj._means_ = dict(d.get("means", {}))
        obj._stds_ = dict(d.get("stds", {}))
        obj._fitted_ = bool(d.get("fitted", False))
        return obj



class Normalizer(StatefulTransformer):
    """Stateless streaming row-wise vector normalizer (L2, L1, or Max norm)."""

    is_barrier = False
    _streamable = True
    cadw_function = "Normalizer"

    def __init__(self, columns: Optional[Sequence[str]] = None, *, norm: str = "l2") -> None:
        if norm not in ("l2", "l1", "max"):
            raise ValueError(f"Normalizer: norm must be 'l2', 'l1', or 'max'; got {norm!r}")
        self._columns = list(columns) if columns is not None else None
        self.norm = str(norm)

    def fit_iter(self, batches, schema: pa.Schema):
        if self._columns is None:
            self._columns = [
                f.name for f in schema
                if pa.types.is_integer(f.type) or pa.types.is_floating(f.type)
            ]
        for b in batches:
            yield b
        self._fitted_ = True

    def fit(self, df, target=None, *, memory_guard=None):
        self._columns = _resolve_columns(self._columns, df)
        self._fitted_ = True
        return self

    def transform_batches(self, batches, schema: pa.Schema):
        from cadw.ops.batch import batch_to_float64_matrix

        cols = self._columns if self._columns is not None else [
            f.name for f in schema
            if pa.types.is_integer(f.type) or pa.types.is_floating(f.type)
        ]
        col_set = set(cols)
        out_schema = pa.schema([
            pa.field(f.name, pa.float64(), nullable=True) if f.name in col_set else pa.field(f.name, f.type, nullable=True)
            for f in schema
        ])
        for b in batches:
            if not cols or b.num_rows == 0:
                yield pa.RecordBatch.from_arrays([b.column(n) for n in out_schema.names], schema=out_schema)
                continue
            mat = batch_to_float64_matrix(b, cols)
            if self.norm == "l2":
                denom = np.linalg.norm(mat, ord=2, axis=1, keepdims=True)
            elif self.norm == "l1":
                denom = np.sum(np.abs(mat), axis=1, keepdims=True)
            else:
                denom = np.max(np.abs(mat), axis=1, keepdims=True)
            denom = np.where(denom > 1e-12, denom, 1.0)
            mat_n = mat / denom
            col_map = {c: pa.array(mat_n[:, idx], type=pa.float64()) for idx, c in enumerate(cols)}
            yield pa.RecordBatch.from_arrays([col_map[n] if n in col_set else b.column(n) for n in out_schema.names], schema=out_schema)

    def transform(self, df):
        from cadw import CadwDataFrame
        cols = _resolve_columns(self._columns, df)
        self._columns = cols
        out_schema = _output_schema(df, set(cols))
        ds = Dataset.from_batches(out_schema, self.transform_batches(df._iter_filtered_batches(), df._dataset.schema), df._new_dataset_dir())
        return CadwDataFrame(ds, memory_guard=df._memory_guard, spill_dir=getattr(df, "_spill_dir", None))

    def state_bytes(self) -> int:
        return 0

    def estimate_state_bytes(self, dc=None) -> int:
        return 128

    def to_dict(self):
        return {"columns": self._columns, "norm": self.norm, "fitted": bool(getattr(self, "_fitted_", False))}

    @classmethod
    def from_dict(cls, d):
        if "state" in d and isinstance(d["state"], dict):
            d = {**d, **d["state"]}
        obj = cls(columns=d.get("columns"), norm=d.get("norm", "l2"))
        obj._fitted_ = bool(d.get("fitted", False))
        return obj


# ============ Registration (Pipeline.from_json) ============

def _register_scalers():
    """Register scalers with Pipeline step registry (for from_json)."""
    try:
        from cadw.pipeline import register_step_type
    except Exception:
        return
    for cls in (StandardScaler, MinMaxScaler, MaxAbsScaler, RobustScaler, QuantileTransformer, PowerTransformer, Normalizer):
        try:
            register_step_type(cls.__name__, cls)
        except Exception:
            pass  # already registered


_register_scalers()
