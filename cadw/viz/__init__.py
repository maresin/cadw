"""CADW viz layer (v0.7.4a): aggregate-first plotting.

Public API:
    cadw.viz.hist          — 1D histogram (Reduce -> counts, edges)
    cadw.viz.hist2d        — 2D histogram (Reduce -> counts_2d, edges)
    cadw.viz.box_stats     — {min, q1, median, q3, max} via quantile
    cadw.viz.line_agg      — groupby aggregate (K rows)
    cadw.viz.sample        — bounded df.head(n)

matplotlib adapter (requires matplotlib):
    from cadw.viz.matplotlib_adapter import (
        hist_plot, hist2d_plot, box_plot, line_plot, scatter,
        feature_importance,
    )

Rule: renderers never receive raw CadwDataFrame; only aggregates
from _aggregate. See docs in DECISIONS §13.4/92.
"""
from ._aggregate import (
    hist,
    hist2d,
    box_stats,
    line_agg,
    sample,
)

__all__ = [
    "hist", "hist2d", "box_stats", "line_agg", "sample",
]

from cadw.viz._theme import CADW_DARK, CADW_LIGHT, CadwPlotTheme, get_theme, set_theme
from cadw.viz._base import BasePlotBuilder
from cadw.viz._jupyter import CadwFigure
from cadw.viz._base import get_registered_plot, register_plot
from cadw.viz import _eda_plots as _eda_plots  # registers kde, violin, ecdf, parallel_coords
from cadw.viz import _business_ts_plots as _business_ts_plots  # registers waterfall, funnel, pareto, forecast, acf_pacf
from cadw.viz import _ml_survival_plots as _ml_survival_plots
from cadw.viz import _advanced_plots as _advanced_plots  # registers confusion_matrix, lift_gain, learning_curve, kaplan_meier

from cadw.viz._jupyter import get_render_mode, install_echarts_js, set_render_mode  # noqa: E402,F401
