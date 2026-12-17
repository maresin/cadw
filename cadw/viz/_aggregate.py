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

from typing import Any, Sequence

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
    *,
    max_points: int | None = 2000,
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
    if max_points is not None and order.num_rows > int(max_points):
        val_col = order.column_names[-1]
        x_np = order.column(by).to_numpy(zero_copy_only=False)
        y_np = order.column(val_col).to_numpy(zero_copy_only=False)
        xd, yd = lttb_downsample(x_np, y_np, max_points=int(max_points), memory_guard=df._memory_guard)
        return pa.table({by: pa.array(xd), val_col: pa.array(yd)})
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

from cadw.ops.resample import lttb_downsample

def bar_agg(
    df,
    category_col: str,
    value_col: str | None = None,
    agg: str = "count",
    *,
    top_n: int | str = "auto",
    other_label: str | None = None,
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
    if top_n == "auto":
        from cadw.viz._base import compute_auto_top_n
        k_top = compute_auto_top_n()
    else:
        k_top = max(1, int(top_n))
    tbl_sorted = tbl.sort_by([(val_name, "descending")])
    all_labels = [str(v) for v in tbl_sorted.column(category_col).to_pylist()]
    all_vals = tbl_sorted.column(val_name).to_numpy(zero_copy_only=False).astype(np.float64)
    if other_label is not None and len(all_labels) > k_top:
        keep_n = max(1, k_top - 1)
        head_labels = all_labels[:keep_n] + [str(other_label)]
        tail_vals = all_vals[keep_n:]
        tail_agg = float(np.mean(tail_vals)) if agg == "mean" else (float(np.min(tail_vals)) if agg == "min" else (float(np.max(tail_vals)) if agg == "max" else float(np.sum(tail_vals))))
        head_vals = np.append(all_vals[:keep_n], tail_agg)
        return head_labels, head_vals
    return all_labels[:k_top], all_vals[:k_top]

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

def roc_pr_agg(
    df,
    y_true_col: str,
    y_score_col: str,
    *,
    bins: int = 200,
    memory_guard: MemoryGuard | None = None,
) -> dict[str, np.ndarray | float]:
    """Single-pass O(bins) binned ROC and Precision-Recall curves with exact trapezoid AUC."""
    for c in (y_true_col, y_score_col):
        if c not in df.columns:
            raise KeyError(f"roc_pr_agg: column {c!r} not in df")
    b_cnt = max(10, int(bins))
    mg = memory_guard or df._memory_guard
    mg.check_state(b_cnt * 4 * 8 + 1024, name="viz.roc_pr_agg")

    pos_hist = np.zeros(b_cnt, dtype=np.int64)
    neg_hist = np.zeros(b_cnt, dtype=np.int64)
    edges = np.linspace(0.0, 1.0, b_cnt + 1)

    for b in df.select([y_true_col, y_score_col])._iter_filtered_batches():
        if b.num_rows == 0:
            continue
        yt = b.column(y_true_col).cast(pa.float64(), safe=False).to_numpy(zero_copy_only=False)
        ys = b.column(y_score_col).cast(pa.float64(), safe=False).to_numpy(zero_copy_only=False)
        mask = np.isfinite(yt) & np.isfinite(ys)
        yt_v = yt[mask] > 0.5
        ys_v = np.clip(ys[mask], 0.0, 1.0)
        if yt_v.size == 0:
            continue
        if np.any(yt_v):
            h_p, _ = np.histogram(ys_v[yt_v], bins=edges)
            pos_hist += h_p
        if np.any(~yt_v):
            h_n, _ = np.histogram(ys_v[~yt_v], bins=edges)
            neg_hist += h_n

    tot_pos = int(np.sum(pos_hist))
    tot_neg = int(np.sum(neg_hist))
    if tot_pos == 0 or tot_neg == 0:
        raise ValueError("roc_pr_agg: both positive and negative classes must be present")

    # Sweep thresholds from 1.0 down to 0.0
    tp = np.concatenate([[0], np.cumsum(pos_hist[::-1])])
    fp = np.concatenate([[0], np.cumsum(neg_hist[::-1])])
    tpr = tp / float(tot_pos)
    fpr = fp / float(tot_neg)
    roc_auc = float(np.trapezoid(tpr, fpr))

    precision = np.where((tp + fp) > 0, tp / np.maximum(1, tp + fp), 1.0)
    recall = tpr
    pr_auc = float(np.trapezoid(precision, recall))
    pos_rate = float(tot_pos) / float(tot_pos + tot_neg)

    return {
        "fpr": fpr,
        "tpr": tpr,
        "roc_auc": roc_auc,
        "precision": precision,
        "recall": recall,
        "pr_auc": pr_auc,
        "pos_rate": pos_rate,
    }

def calibration_agg(
    df,
    y_true_col: str,
    y_prob_col: str,
    *,
    bins: int = 10,
    memory_guard: MemoryGuard | None = None,
) -> dict[str, np.ndarray | float]:
    """Single-pass O(bins) probability calibration reliability curve + Expected Calibration Error (ECE)."""
    for c in (y_true_col, y_prob_col):
        if c not in df.columns:
            raise KeyError(f"calibration_agg: column {c!r} not in df")
    b_cnt = max(2, int(bins))
    mg = memory_guard or df._memory_guard
    mg.check_state(b_cnt * 4 * 8 + 1024, name="viz.calibration_agg")

    bin_counts = np.zeros(b_cnt, dtype=np.int64)
    bin_prob_sum = np.zeros(b_cnt, dtype=np.float64)
    bin_pos_sum = np.zeros(b_cnt, dtype=np.float64)

    for b in df.select([y_true_col, y_prob_col])._iter_filtered_batches():
        if b.num_rows == 0:
            continue
        yt = b.column(y_true_col).cast(pa.float64(), safe=False).to_numpy(zero_copy_only=False)
        yp = b.column(y_prob_col).cast(pa.float64(), safe=False).to_numpy(zero_copy_only=False)
        mask = np.isfinite(yt) & np.isfinite(yp)
        yt_v = (yt[mask] > 0.5).astype(np.float64)
        yp_v = np.clip(yp[mask], 0.0, 1.0)
        if yp_v.size == 0:
            continue
        idx = np.minimum(b_cnt - 1, np.floor(yp_v * b_cnt).astype(np.int64))
        bin_counts += np.bincount(idx, minlength=b_cnt)
        bin_prob_sum += np.bincount(idx, weights=yp_v, minlength=b_cnt)
        bin_pos_sum += np.bincount(idx, weights=yt_v, minlength=b_cnt)

    non_empty = bin_counts > 0
    mean_pred = bin_prob_sum[non_empty] / bin_counts[non_empty]
    frac_pos = bin_pos_sum[non_empty] / bin_counts[non_empty]
    weights = bin_counts[non_empty] / max(1.0, float(np.sum(bin_counts)))
    ece = float(np.sum(weights * np.abs(frac_pos - mean_pred)))
    return {"mean_pred": mean_pred, "frac_pos": frac_pos, "ece": ece}

def grouped_box_agg(
    df,
    category_col: str,
    value_col: str,
    *,
    top_n: int = 12,
) -> list[dict[str, Any]]:
    """Compute boxplot five-number summaries per top_n category."""
    for c in (category_col, value_col):
        if c not in df.columns:
            raise KeyError(f"grouped_box_agg: column {c!r} not in df")
    labels, _ = bar_agg(df, category_col, agg="count", top_n=top_n)
    stats_list: list[dict[str, Any]] = []
    for lbl in labels:
        sub = df[df[category_col] == lbl]
        st = box_stats(sub, value_col)
        st["label"] = lbl
        stats_list.append(st)
    return stats_list
