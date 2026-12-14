"""Aggregate layer for viz (v0.7.4a).

Pure functions: input = CadwDataFrame, output = small numpy/Table.
No matplotlib dependency.

- hist     : Reduce(HistogramOp)     → (counts_np, edges_np)
- hist2d   : Reduce(Histogram2DOp)   → (counts_2d, x_edges, y_edges)
- box_stats: df.quantile             → dict
- line_agg : df.groupby().agg        → pa.Table (K rows)
- sample   : df.head(n)              → CadwDataFrame

Peak RAM: bounded by Reduce state (bins, k×d) or by sample size n.
Independent of N (for hist/hist2d), or O(n) small (for sample).
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
import pyarrow as pa

from cadw.core.memory_guard import MemoryGuard
from cadw.ops.histogram import Histogram2DOp
from cadw.ops.reduce import HistogramOp, reduce


def _minmax_exact(
    df, column: str, memory_guard: MemoryGuard,
) -> tuple[float, float]:
    """Exact min/max via Reduce(MinMaxOp). One pass, O(1) state.

    v0.7.4a-fix: previous sample-based min/max lost out-of-range points
    (HistogramOp uses np.histogram(range=(lo,hi)) — discards them).
    For viz layer, exact is cheap (~one pass, same cost as histogram) and
    preserves `counts.sum() == non-null rows` invariant.
    """
    from cadw.ops.reduce import MinMaxOp
    if column not in df.columns:
        raise KeyError(f"_minmax_exact: column {column!r} not in df")
    mn = reduce(df._iter_filtered_batches(), MinMaxOp(column, "min"),
                memory_guard, log=False)
    mx = reduce(df._iter_filtered_batches(), MinMaxOp(column, "max"),
                memory_guard, log=False)
    if mn is None or mx is None:
        raise ValueError(
            f"_minmax_exact: no valid values in column {column!r} "
            f"(all null?)"
        )
    lo = float(mn)
    hi = float(mx)
    if hi == lo:
        hi = lo + 1.0
    return lo, hi


def hist(
    df,
    column: str,
    bins: int = 50,
    *,
    memory_guard: MemoryGuard | None = None,
):
    """1D histogram → (counts: np.ndarray, edges: np.ndarray)."""
    if column not in df.columns:
        raise KeyError(f"hist: column {column!r} not in df")
    if bins < 1:
        raise ValueError(f"hist: bins must be >= 1; got {bins}")
    mg = memory_guard or df._memory_guard
    lo, hi = _minmax_exact(df, column, mg)
    op = HistogramOp(column, bins=bins, min_val=lo, max_val=hi)
    counts = reduce(df._iter_filtered_batches(), op, mg, log=False)
    edges = np.linspace(lo, hi, bins + 1)
    return counts.astype(np.int64), edges


def hist2d(
    df,
    x: str,
    y: str,
    bins: tuple[int, int] = (200, 200),
    *,
    memory_guard: MemoryGuard | None = None,
):
    """2D histogram → (counts: (bx, by) np.ndarray, x_edges, y_edges)."""
    for c in (x, y):
        if c not in df.columns:
            raise KeyError(f"hist2d: column {c!r} not in df")
    bx, by = int(bins[0]), int(bins[1])
    if bx < 1 or by < 1:
        raise ValueError(f"hist2d: bins must be >= 1; got {bins}")
    mg = memory_guard or df._memory_guard
    x_lo, x_hi = _minmax_exact(df, x, mg)
    y_lo, y_hi = _minmax_exact(df, y, mg)
    op = Histogram2DOp(
        x, y,
        bins_x=bx, bins_y=by,
        x_min=x_lo, x_max=x_hi, y_min=y_lo, y_max=y_hi,
    )
    result = reduce(df._iter_filtered_batches(), op, mg, log=False)
    return result["counts"], result["x_edges"], result["y_edges"]


def box_stats(
    df,
    column: str,
    *,
    quantiles: Sequence[float] = (0.0, 0.25, 0.5, 0.75, 1.0),
) -> dict:
    """Boxplot stats via df.quantile. Returns dict {min, q1, median, q3, max}."""
    if column not in df.columns:
        raise KeyError(f"box_stats: column {column!r} not in df")
    if tuple(quantiles) != (0.0, 0.25, 0.5, 0.75, 1.0):
        raise ValueError(
            f"box_stats: quantiles must be exactly (0, .25, .5, .75, 1); "
            f"got {tuple(quantiles)}"
        )
    q = df.quantile(column, [0.0, 0.25, 0.5, 0.75, 1.0])
    return {
        "min": float(q[0]),
        "q1": float(q[1]),
        "median": float(q[2]),
        "q3": float(q[3]),
        "max": float(q[4]),
    }


def line_agg(
    df,
    by: str,
    agg_col: str,
    agg: str = "mean",
) -> pa.Table:
    """Groupby aggregate for line plot, SORTED by `by` ascending.

    v0.7.4b-fix: df.groupby().agg() returns rows in hash-partition order,
    not sorted. Line renderers (plotly Scatter, sns.lineplot,
    matplotlib plot) draw line segments in given x-order — unsorted
    "zig-zag" segments. We sort here (K rows, safe — direct sort).

    Returns small Table (K rows), sorted by `by`.
    """
    for c in (by, agg_col):
        if c not in df.columns:
            raise KeyError(f"line_agg: column {c!r} not in df")
    if agg not in {"mean", "sum", "count", "min", "max"}:
        raise ValueError(f"line_agg: agg must be sum/mean/count/min/max; got {agg}")
    result_df = df.groupby(by).agg(agg_col, agg)
    batches = list(result_df._iter_filtered_batches())
    if not batches:
        return pa.Table.from_batches([], schema=result_df._dataset.schema)
    table = pa.Table.from_batches(batches)
    # Sort by `by` ascending (K rows — small, safe in-memory sort)
    order = table.sort_by([(by, "ascending")])
    return order


def sample(df, n: int = 10_000, *, random: bool = False):
    """Bounded sample (v0.7.4c: +random).

    - random=False (default, fast): df.head(n). Bounded I/O (first n).
      **May be biased** if data is ordered (e.g. time-sorted parquet) —
      samples only prefix. Use for quick preview.
    - random=True: uniform random sample of n rows. Full O(N) scan
      (count + iloc[random_indices] → reads to max position). O(n) memory.
      Use for viz correctness on arbitrary/ordered data.

    Returns CadwDataFrame either way (count() <= n → returns df unchanged).
    """
    if n < 1:
        raise ValueError(f"sample: n must be >= 1; got {n}")
    cnt = df.count()
    if cnt <= n:
        return df
    if random:
        import numpy as _np
        rng = _np.random.default_rng(42)
        idx = _np.sort(rng.choice(cnt, size=n, replace=False))
        # df.iloc[list] → CadwDataFrame (v0.4.0b, filter-compat v0.4.0d)
        return df.iloc[idx.tolist()]
    # head (fast, may be biased)
    from cadw.dataframe import CadwDataFrame
    from cadw.dataset import Dataset
    table = df.head(n)
    new_ds = Dataset.from_batches(
        table.schema, iter(table.to_batches()), df._new_dataset_dir(),
    )
    return CadwDataFrame(
        new_ds,
        memory_guard=df._memory_guard,
        spill_dir=df._spill_dir,
    )

def lttb_downsample(x: np.ndarray, y: np.ndarray, max_points: int = 2000) -> tuple[np.ndarray, np.ndarray]:
    """Largest-Triangle-Three-Buckets (Steinarsson 2013) visual downsampling in O(N) time."""
    x_arr = np.asarray(x)
    y_arr = np.asarray(y, dtype=np.float64)
    n = y_arr.size
    m = int(max_points)
    if m < 3 or n <= m:
        return x_arr, y_arr

    # Numeric x coordinate for triangle area calculation
    if np.issubdtype(x_arr.dtype, np.number):
        x_num = x_arr.astype(np.float64, copy=False)
    else:
        x_num = np.arange(n, dtype=np.float64)

    sampled_idx = np.empty(m, dtype=np.int64)
    sampled_idx[0] = 0
    sampled_idx[m - 1] = n - 1
    bucket_size = (n - 2) / float(m - 2)
    a_idx = 0

    for i in range(m - 2):
        avg_start = int(np.floor((i + 1) * bucket_size)) + 1
        avg_end = min(n, int(np.floor((i + 2) * bucket_size)) + 1)
        if avg_start >= avg_end:
            avg_start = min(n - 1, avg_end - 1)
            avg_end = avg_start + 1
        avg_x = float(np.mean(x_num[avg_start:avg_end]))
        avg_y = float(np.mean(y_arr[avg_start:avg_end]))

        range_start = int(np.floor(i * bucket_size)) + 1
        range_end = min(n - 1, int(np.floor((i + 1) * bucket_size)) + 1)
        if range_start >= range_end:
            range_end = range_start + 1

        ax_v = float(x_num[a_idx])
        ay_v = float(y_arr[a_idx])
        bx = x_num[range_start:range_end]
        by = y_arr[range_start:range_end]
        areas = np.abs((ax_v - avg_x) * (by - ay_v) - (ax_v - bx) * (avg_y - ay_v))
        best_offset = int(np.argmax(areas))
        a_idx = range_start + best_offset
        sampled_idx[i + 1] = a_idx

    return x_arr[sampled_idx], y_arr[sampled_idx]

def bar_agg(
    df,
    category_col: str,
    value_col: str | None = None,
    agg: str = "count",
    *,
    top_n: int = 25,
    memory_guard: MemoryGuard | None = None,
) -> tuple[list[str], np.ndarray]:
    """Streaming categorical bar aggregation returning top_n (labels, values)."""
    if category_col not in df.columns:
        raise KeyError(f"bar_agg: column {category_col!r} not in df")
    if value_col is not None and value_col not in df.columns:
        raise KeyError(f"bar_agg: column {value_col!r} not in df")
    if agg not in {"count", "sum", "mean", "min", "max"}:
        raise ValueError(f"bar_agg: unsupported agg={agg!r}")

    mg = memory_guard or df._memory_guard
    if value_col is None or agg == "count":
        res_df = df.groupby(category_col).agg(category_col, "count")
        val_name = res_df.columns[-1]
    else:
        res_df = df.groupby(category_col).agg(value_col, agg)
        val_name = res_df.columns[-1]

    batches = list(res_df._iter_filtered_batches())
    if not batches:
        return [], np.empty(0, dtype=np.float64)
    tbl = pa.Table.from_batches(batches)
    mg.check_state(tbl.num_rows * 32 + 1024, name="viz.bar_agg")
    tbl_sorted = tbl.sort_by([(val_name, "descending")]).slice(0, max(1, int(top_n)))
    labels = [str(v) for v in tbl_sorted.column(category_col).to_pylist()]
    vals = tbl_sorted.column(val_name).to_numpy(zero_copy_only=False).astype(np.float64)
    return labels, vals

def corr_matrix(
    df,
    columns: Sequence[str] | None = None,
    *,
    memory_guard: MemoryGuard | None = None,
) -> tuple[list[str], np.ndarray]:
    """Single-pass streaming Pearson correlation matrix in O(d^2) RAM."""
    if columns is None:
        num_cols = [
            f.name for f in df._dataset.schema
            if pa.types.is_integer(f.type) or pa.types.is_floating(f.type)
        ]
    else:
        num_cols = list(columns)
        for c in num_cols:
            if c not in df.columns:
                raise KeyError(f"corr_matrix: column {c!r} not in df")
    d = len(num_cols)
    if d == 0:
        raise ValueError("corr_matrix: no numeric columns found")

    mg = memory_guard or df._memory_guard
    mg.check_state((3 * d * d + 4 * d) * 8 + 1024, name="viz.corr_matrix")

    n_valid = np.zeros((d, d), dtype=np.float64)
    sum_x = np.zeros((d, d), dtype=np.float64)
    sum_y = np.zeros((d, d), dtype=np.float64)
    sum_xx = np.zeros((d, d), dtype=np.float64)
    sum_yy = np.zeros((d, d), dtype=np.float64)
    sum_xy = np.zeros((d, d), dtype=np.float64)

    for b in df.select(num_cols)._iter_filtered_batches():
        if b.num_rows == 0:
            continue
        mat = np.column_stack([
            b.column(c).cast(pa.float64(), safe=False).to_numpy(zero_copy_only=False)
            for c in num_cols
        ])
        valid = np.isfinite(mat).astype(np.float64)
        clean = np.where(np.isfinite(mat), mat, 0.0)
        n_valid += valid.T @ valid
        sum_x += clean.T @ valid
        sum_y += valid.T @ clean
        sum_xx += (clean * clean).T @ valid
        sum_yy += valid.T @ (clean * clean)
        sum_xy += clean.T @ clean

    denom_n = np.maximum(n_valid, 1.0)
    cov = sum_xy - (sum_x * sum_y) / denom_n
    var_x = np.maximum(0.0, sum_xx - (sum_x * sum_x) / denom_n)
    var_y = np.maximum(0.0, sum_yy - (sum_y * sum_y) / denom_n)
    denom = np.sqrt(var_x * var_y)
    corr = np.where((n_valid >= 2) & (denom > 1e-15), cov / np.where(denom > 1e-15, denom, 1.0), 0.0)
    np.fill_diagonal(corr, 1.0)
    return num_cols, np.clip(corr, -1.0, 1.0)

def residuals_agg(
    df,
    y_true_col: str,
    y_pred_col: str,
    *,
    n_sample: int = 5000,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """Bounded sample + exact RMSE/MAE summary of regression residuals (y_true - y_pred)."""
    for c in (y_true_col, y_pred_col):
        if c not in df.columns:
            raise KeyError(f"residuals_agg: column {c!r} not in df")

    sq_sum = 0.0
    abs_sum = 0.0
    n_tot = 0
    for b in df.select([y_true_col, y_pred_col])._iter_filtered_batches():
        if b.num_rows == 0:
            continue
        yt = b.column(y_true_col).cast(pa.float64(), safe=False).to_numpy(zero_copy_only=False)
        yp = b.column(y_pred_col).cast(pa.float64(), safe=False).to_numpy(zero_copy_only=False)
        mask = np.isfinite(yt) & np.isfinite(yp)
        err = yt[mask] - yp[mask]
        n_tot += int(err.size)
        sq_sum += float(np.dot(err, err))
        abs_sum += float(np.sum(np.abs(err)))

    rmse = float(np.sqrt(sq_sum / max(1, n_tot)))
    mae = float(abs_sum / max(1, n_tot))

    smp = sample(df.select([y_true_col, y_pred_col]), n=n_sample, random=False)
    yp_list: list[np.ndarray] = []
    res_list: list[np.ndarray] = []
    for b in smp._iter_filtered_batches():
        yt = b.column(y_true_col).cast(pa.float64(), safe=False).to_numpy(zero_copy_only=False)
        yp = b.column(y_pred_col).cast(pa.float64(), safe=False).to_numpy(zero_copy_only=False)
        mask = np.isfinite(yt) & np.isfinite(yp)
        yp_list.append(yp[mask])
        res_list.append(yt[mask] - yp[mask])

    yp_arr = np.concatenate(yp_list) if yp_list else np.empty(0, dtype=np.float64)
    res_arr = np.concatenate(res_list) if res_list else np.empty(0, dtype=np.float64)
    return yp_arr, res_arr, {"rmse": rmse, "mae": mae, "n": float(n_tot)}
