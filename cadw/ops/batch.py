"""Shared batch conversion and batch-size derivation leaf primitives."""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
import pyarrow as pa


def column_to_float64(batch: pa.RecordBatch, col: str) -> np.ndarray:
    """Extract a single RecordBatch column as contiguous float64 numpy array."""
    c = batch.column(col)
    if not pa.types.is_floating(c.type) and not pa.types.is_integer(c.type):
        c = c.cast(pa.float64(), safe=False)
    return np.asarray(c.to_numpy(zero_copy_only=False), dtype=np.float64)


def batch_to_float64_matrix(
    batch: pa.RecordBatch,
    cols: Sequence[str],
    *,
    allow_nan: bool = True,
    err_prefix: str = "",
) -> np.ndarray:
    """Convert selected RecordBatch columns into a (n_rows, d) float64 matrix."""
    cols = list(cols)
    if not cols:
        return np.empty((batch.num_rows, 0), dtype=np.float64)
    arrs = [column_to_float64(batch, c) for c in cols]
    X = np.column_stack(arrs)
    if not allow_nan and np.isnan(X).any():
        prefix = f"{err_prefix}: " if err_prefix else ""
        raise ValueError(f"{prefix}NaN/null values in features")
    return X


def resolve_batch_size(
    df,
    mg,
    batch_size: Optional[int],
    *,
    expansion_factor: float = 3.0,
    state_bytes: int = 256,
) -> Optional[int]:
    """Derive safe batch_size from MemoryGuard if not explicitly provided."""
    if batch_size is not None:
        return int(batch_size)
    if mg is not None and hasattr(mg, "get_batch_rows"):
        row_size = mg.estimate_row_size_from_schema(df._dataset.schema)
        return int(mg.get_batch_rows(
            row_size_bytes=row_size,
            expansion_factor=float(expansion_factor),
            state_bytes=int(state_bytes),
        ))
    return None


def validate_temporal_columns(
    df, time_col: str, label_col: str, feature_cols: Optional[Sequence[str]], fn_name: str
) -> list[str]:
    """Validate temporal, target, and feature columns on a CadwDataFrame."""
    cols = df.columns
    if time_col not in cols:
        raise KeyError(f"{fn_name}: time_col={time_col!r} not in df")
    if label_col not in cols:
        raise KeyError(f"{fn_name}: label_col={label_col!r} not in df")
    if feature_cols is None:
        exclude = {time_col, label_col}
        fcols = [c for c in cols if c not in exclude]
    else:
        fcols = list(feature_cols)
        for c in fcols:
            if c not in cols:
                raise KeyError(f"{fn_name}: feature_col={c!r} not in df")
    if not fcols:
        raise ValueError(f"{fn_name}: no feature columns available")
    return fcols


def sliding_windows_1d(x: np.ndarray, w: int) -> np.ndarray:
    """Contiguous overlapping 1D windows of length `w` -> shape (n - w + 1, w)."""
    from numpy.lib.stride_tricks import sliding_window_view
    arr = np.asarray(x, dtype=np.float64)
    return np.ascontiguousarray(sliding_window_view(arr, int(w)), dtype=np.float64)


def validate_temporal_column(df, column: str, *, prefix: str = "") -> None:
    """Validate that `column` has Arrow timestamp or date type."""
    t = df._dataset.schema.field(column).type
    if not (pa.types.is_timestamp(t) or pa.types.is_date(t)):
        p = f"{prefix}: " if prefix else ""
        raise TypeError(f"{p}column {column!r} has type {t}; expected timestamp or date")
