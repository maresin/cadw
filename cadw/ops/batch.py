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
