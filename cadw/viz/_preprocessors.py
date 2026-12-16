"""Unified Out-of-Core Data Preprocessors for CADW Visualizations.

All streaming O(N) -> O(bins) data reductions, structural shape builders,
and RunLog telemetry extractors live here, completely decoupled from rendering backends.
"""
from __future__ import annotations

from typing import Any, Optional, Sequence

import numpy as np

from cadw.core.run_log import RunLog
from cadw.viz import _aggregate
from cadw.viz._business_ts_plots import _compute_acf_pacf, _prepare_forecast_arrays
from cadw.viz._eda_plots import ecdf_agg, kde_agg
from cadw.viz._ml_survival_plots import _extract_learning_data, _km_curves, confusion_matrix_agg
from cadw.viz._shapes import (
    build_flow_graph,
    build_hierarchy_tree,
    build_pivot_grid,
    build_polar_radar,
    build_vector_field,
    detect_structural_shape,
)

# 1. Core streaming reductions (O(N) -> O(bins / sample))
prepare_hist = _aggregate.hist
prepare_hist2d = _aggregate.hist2d
prepare_sample = _aggregate.sample
prepare_line = _aggregate.line_agg
prepare_box = _aggregate.box_stats
prepare_grouped_box = _aggregate.grouped_box_agg
prepare_bar = _aggregate.bar_agg
prepare_corr = _aggregate.corr_matrix
prepare_residuals = _aggregate.residuals_agg
prepare_roc_pr = _aggregate.roc_pr_agg
prepare_calibration = _aggregate.calibration_agg

# 2. Distribution & multivariate preprocessors
prepare_kde = kde_agg
prepare_ecdf = ecdf_agg

# 3. Time-series preprocessors
prepare_forecast = _prepare_forecast_arrays
prepare_acf_pacf = _compute_acf_pacf

# 4. ML & survival preprocessors
prepare_confusion_matrix = confusion_matrix_agg
prepare_kaplan_meier = _km_curves

# 5. Structural topology preprocessors
prepare_flow_graph = build_flow_graph
prepare_pivot_grid = build_pivot_grid
prepare_hierarchy_tree = build_hierarchy_tree
prepare_polar_radar = build_polar_radar
prepare_vector_field = build_vector_field

def prepare_training_telemetry(
    df=None,
    estimator=None,
    *,
    train_sizes=None,
    train_scores=None,
    val_scores=None,
    data=None,
) -> dict[str, Any]:
    """Extract learning curve, loss iterations, feature importances, and step timings from RunLog."""
    rl = RunLog.from_object(estimator) or RunLog.from_object(data) or RunLog.from_object(df)
    out: dict[str, Any] = {
        "run_log": rl,
        "iterations": rl.iterations if rl is not None else [],
        "steps": rl.steps if rl is not None else [],
        "feature_importances": rl.feature_importances if rl is not None else {},
    }
    try:
        ts, tr_m, tr_s, va_m, va_s = _extract_learning_data(
            df, train_sizes, train_scores, val_scores, data, estimator=estimator
        )
        out["learning_curve"] = {
            "train_sizes": ts,
            "train_mean": tr_m,
            "train_std": tr_s,
            "val_mean": va_m,
            "val_std": va_s,
        }
    except ValueError:
        out["learning_curve"] = None
    return out

__all__ = [
    "detect_structural_shape",
    "prepare_hist",
    "prepare_hist2d",
    "prepare_sample",
    "prepare_line",
    "prepare_box",
    "prepare_grouped_box",
    "prepare_bar",
    "prepare_corr",
    "prepare_residuals",
    "prepare_roc_pr",
    "prepare_calibration",
    "prepare_kde",
    "prepare_ecdf",
    "prepare_forecast",
    "prepare_acf_pacf",
    "prepare_confusion_matrix",
    "prepare_kaplan_meier",
    "prepare_flow_graph",
    "prepare_pivot_grid",
    "prepare_hierarchy_tree",
    "prepare_polar_radar",
    "prepare_vector_field",
    "prepare_training_telemetry",
]

def prepare_joint(df, x_col: str, y_col: str, *, bins: int = 30, sample_n: int = 4000) -> dict[str, Any]:
    """Compute 2D sample/grid + 1D marginal histograms for joint_plot in O(bins) RAM."""
    hx, ex = prepare_hist(df, x_col, bins=bins)
    hy, ey = prepare_hist(df, y_col, bins=bins)
    smp = prepare_sample(df.select([x_col, y_col]), n=sample_n, random=False)
    xs: list[float] = []
    ys: list[float] = []
    for b in smp._iter_filtered_batches():
        for vx, vy in zip(b.column(x_col).to_pylist(), b.column(y_col).to_pylist()):
            if vx is not None and vy is not None:
                xs.append(float(vx))
                ys.append(float(vy))
    return {
        "x": np.asarray(xs, dtype=np.float64),
        "y": np.asarray(ys, dtype=np.float64),
        "hist_x": hx,
        "edges_x": ex,
        "hist_y": hy,
        "edges_y": ey,
    }

def prepare_missing_matrix(df, columns: Optional[Sequence[str]] = None, *, n_segments: int = 40) -> dict[str, Any]:
    """Compute streaming block-wise completeness matrix [n_segments, n_cols] in O(1) memory."""
    cols = list(columns) if columns is not None else list(df.columns)
    for c in cols:
        if c not in df.columns:
            raise KeyError(f"missing_matrix: column {c!r} not in df")
    total_rows = max(1, int(df.count()))
    segs = max(4, min(int(n_segments), total_rows))
    seg_size = max(1, (total_rows + segs - 1) // segs)

    valid_counts = np.zeros((segs, len(cols)), dtype=np.float64)
    total_counts = np.zeros(segs, dtype=np.float64)
    row_offset = 0

    for b in df.select(cols)._iter_filtered_batches():
        n = b.num_rows
        if n == 0:
            continue
        seg_idx = np.minimum(segs - 1, (np.arange(row_offset, row_offset + n) // seg_size))
        np.add.at(total_counts, seg_idx, 1.0)
        for j, c in enumerate(cols):
            arr = b.column(c)
            is_valid = np.asarray(arr.is_valid().to_pylist(), dtype=np.float64)
            np.add.at(valid_counts[:, j], seg_idx, is_valid)
        row_offset += n

    completeness = np.where(total_counts[:, None] > 0, valid_counts / np.maximum(1.0, total_counts[:, None]), 1.0)
    missing_pct = [round(float((1.0 - np.mean(completeness[:, j])) * 100.0), 2) for j in range(len(cols))]
    return {
        "columns": cols,
        "completeness": completeness,
        "missing_pct": missing_pct,
        "segments": [f"B{i + 1}" for i in range(segs)],
    }

def prepare_cohort(
    df,
    cohort_col: str,
    period_col: str,
    value_col: Optional[str] = None,
    *,
    agg: str = "mean",
    max_cohorts: int = 12,
    max_periods: int = 12,
) -> dict[str, Any]:
    """Aggregate cohort x period matrix in O(cohorts * periods) memory for any column dtypes."""
    cols = [cohort_col, period_col] + ([value_col] if value_col is not None else [])
    for c in cols:
        if c not in df.columns:
            raise KeyError(f"cohort_heatmap: column {c!r} not in df")

    sums: dict[tuple[str, str], float] = {}
    cnts: dict[tuple[str, str], int] = {}
    cohorts_set: set[str] = set()
    periods_set: set[str] = set()

    for b in df.select(cols)._iter_filtered_batches():
        if b.num_rows == 0:
            continue
        c_list = b.column(cohort_col).to_pylist()
        p_list = b.column(period_col).to_pylist()
        v_list = b.column(value_col).to_pylist() if value_col is not None else [1.0] * b.num_rows
        for cv, pv, vv in zip(c_list, p_list, v_list):
            if cv is None or pv is None:
                continue
            cs, ps_str = str(cv), str(pv)
            cohorts_set.add(cs)
            periods_set.add(ps_str)
            key = (cs, ps_str)
            cnts[key] = cnts.get(key, 0) + 1
            if vv is not None and np.isfinite(float(vv)):
                sums[key] = sums.get(key, 0.0) + float(vv)

    if not cohorts_set or not periods_set:
        return {"cohorts": [], "periods": [], "matrix": np.zeros((0, 0))}

    cohorts = sorted(cohorts_set)[:max_cohorts]
    periods = sorted(periods_set, key=lambda s: (0, float(s)) if s.replace(".", "", 1).isdigit() else (1, s))[:max_periods]
    mat = np.full((len(cohorts), len(periods)), np.nan, dtype=np.float64)
    for i, c_v in enumerate(cohorts):
        for j, p_v in enumerate(periods):
            key = (c_v, p_v)
            n_obs = cnts.get(key, 0)
            if n_obs > 0:
                if agg == "count" or value_col is None:
                    mat[i, j] = float(n_obs)
                elif agg == "sum":
                    mat[i, j] = sums.get(key, 0.0)
                else:
                    mat[i, j] = sums.get(key, 0.0) / float(n_obs)
    return {"cohorts": cohorts, "periods": periods, "matrix": mat}

def prepare_qq(df, column: str, *, n_quantiles: int = 100) -> dict[str, Any]:
    """Compute theoretical normal quantiles vs empirical quantiles via streaming reservoir."""
    from scipy.stats import norm
    q_grid = np.linspace(0.01, 0.99, max(20, int(n_quantiles)))
    smp = prepare_sample(df.select([column]), n=50_000, random=False)
    vals: list[float] = []
    for b in smp._iter_filtered_batches():
        vals.extend(float(v) for v in b.column(column).to_pylist() if v is not None and np.isfinite(float(v)))
    if not vals:
        return {"theoretical": np.zeros(0), "empirical": np.zeros(0), "slope": 1.0, "intercept": 0.0}
    arr = np.asarray(vals, dtype=np.float64)
    emp_q = np.quantile(arr, q_grid)
    theo_q = norm.ppf(q_grid)
    slope = float(np.std(arr)) or 1.0
    intercept = float(np.mean(arr))
    return {"theoretical": theo_q, "empirical": emp_q, "slope": slope, "intercept": intercept}
