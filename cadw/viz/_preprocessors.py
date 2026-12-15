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
