"""Plot accessor for CadwDataFrame (v0.9.0c).

`df.plot.hist(col)` — matplotlib default.
`df.plot.plotly.hist(col)` — plotly explicit.
`df.plot.seaborn.hist(col)` — seaborn explicit.

All methods delegate to `cadw.viz.*` adapters (aggregate-first: adapters
receive small pre-computed aggregates, not raw data — see §7.4 discipline).
"""
from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from cadw.dataframe import CadwDataFrame


class _MatplotlibAccessor:
    """`df.plot.*` — matplotlib backend (default)."""

    __slots__ = ("_df",)

    def __init__(self, df: "CadwDataFrame") -> None:
        self._df = df

    def hist(self, column: str, bins: int = 50, **kw):
        from cadw.viz.matplotlib_adapter import hist_plot
        return hist_plot(self._df, column, bins=bins, **kw)

    def hist2d(self, x: str, y: str, bins=(200, 200), **kw):
        from cadw.viz.matplotlib_adapter import hist2d_plot
        return hist2d_plot(self._df, x, y, bins=bins, **kw)

    def line(self, by, agg_col, agg: str = "mean", max_points: int | None = 150, *, group_col: str | None = None, **kw):
        from cadw.viz.matplotlib_adapter import line_plot
        return line_plot(self._df, by, agg_col, agg=agg, max_points=max_points, group_col=group_col, **kw)

    def box(self, column: str, **kw):
        from cadw.viz.matplotlib_adapter import box_plot
        return box_plot(self._df, column, **kw)

    def scatter(self, x: str, y: str, n: int = 10_000, **kw):
        from cadw.viz.matplotlib_adapter import scatter
        return scatter(self._df, x, y, n=n, **kw)

    def hexbin(self, x: str, y: str, gridsize: int = 30,
               n: int = 10_000, **kw):
        from cadw.viz.matplotlib_adapter import hexbin_plot
        return hexbin_plot(self._df, x, y, gridsize=gridsize, n=n, **kw)

    def bar(self, category_col, value_col=None, agg: str = "count", *, top_n: int | str = "auto", other_label: str | None = "Other", **kw):
        from cadw.viz.matplotlib_adapter import bar_plot
        return bar_plot(self._df, category_col, value_col=value_col, agg=agg, top_n=top_n, other_label=other_label, **kw)

    def corr(self, columns=None, **kw):
        from cadw.viz.matplotlib_adapter import corr_plot
        return corr_plot(self._df, columns=columns, **kw)

    def residuals(self, y_true_col: str, y_pred_col: str, *, n_sample: int = 5000, **kw):
        from cadw.viz.matplotlib_adapter import residuals_plot
        return residuals_plot(self._df, y_true_col, y_pred_col, n_sample=n_sample, **kw)

    def roc(self, y_true_col: str, y_score_col: str, *, bins: int = 200, **kw):
        from cadw.viz.matplotlib_adapter import roc_plot
        return roc_plot(self._df, y_true_col, y_score_col, bins=bins, **kw)

    def pr(self, y_true_col: str, y_score_col: str, *, bins: int = 200, **kw):
        from cadw.viz.matplotlib_adapter import pr_plot
        return pr_plot(self._df, y_true_col, y_score_col, bins=bins, **kw)

    def calibration(self, y_true_col: str, y_prob_col: str, *, bins: int = 10, **kw):
        from cadw.viz.matplotlib_adapter import calibration_plot
        return calibration_plot(self._df, y_true_col, y_prob_col, bins=bins, **kw)

    def grouped_box(self, category_col: str, value_col: str, *, top_n: int = 12, **kw):
        from cadw.viz.matplotlib_adapter import grouped_box_plot
        return grouped_box_plot(self._df, category_col, value_col, top_n=top_n, **kw)

    def kde(self, column: str, *, by: str | None = None, bw: float | None = None, grid_size: int = 128, **kw):
        from cadw.viz._eda_plots import kde_mpl
        return kde_mpl(self._df, column, by=by, bw=bw, grid_size=grid_size, **kw)

    def violin(self, category_col: str, value_col: str, *, top_n: int = 10, **kw):
        from cadw.viz._eda_plots import violin_mpl
        return violin_mpl(self._df, category_col, value_col, top_n=top_n, **kw)

    def ecdf(self, column: str, *, by: str | None = None, n_quantiles: int = 100, **kw):
        from cadw.viz._eda_plots import ecdf_mpl
        return ecdf_mpl(self._df, column, by=by, n_quantiles=n_quantiles, **kw)

    def parallel_coords(self, columns, *, color_col: str | None = None, n_sample: int = 500, **kw):
        from cadw.viz._eda_plots import parallel_coords_mpl
        return parallel_coords_mpl(self._df, columns, color_col=color_col, n_sample=n_sample, **kw)

    def waterfall(self, category_col: str, value_col: str, *, agg: str = "sum", top_n: int = 12, total_label: str = "Total", **kw):
        from cadw.viz._business_ts_plots import waterfall_mpl
        return waterfall_mpl(self._df, category_col, value_col, agg=agg, top_n=top_n, total_label=total_label, **kw)

    def funnel(self, stage_col: str, value_col: str | None = None, *, agg: str = "count", stages=None, **kw):
        from cadw.viz._business_ts_plots import funnel_mpl
        return funnel_mpl(self._df, stage_col, value_col=value_col, agg=agg, stages=stages, **kw)

    def pareto(self, category_col: str, value_col: str | None = None, *, agg: str = "sum", top_n: int = 20, **kw):
        from cadw.viz._business_ts_plots import pareto_mpl
        return pareto_mpl(self._df, category_col, value_col=value_col, agg=agg, top_n=top_n, **kw)

    def forecast(self, time_col: str, *, actual_col: str | None = None, pred_col: str = "y_pred", lower_col: str | None = None, upper_col: str | None = None, max_points: int = 2000, **kw):
        from cadw.viz._business_ts_plots import forecast_mpl
        return forecast_mpl(self._df, time_col, actual_col=actual_col, pred_col=pred_col, lower_col=lower_col, upper_col=upper_col, max_points=max_points, **kw)

    def acf_pacf(self, column: str, *, nlags: int = 30, max_rows: int = 50_000, **kw):
        from cadw.viz._business_ts_plots import acf_pacf_mpl
        return acf_pacf_mpl(self._df, column, nlags=nlags, max_rows=max_rows, **kw)

    def confusion_matrix(self, y_true_col: str, y_pred_col: str, *, labels=None, normalize: bool = True, **kw):
        from cadw.viz._ml_survival_plots import confusion_matrix_mpl
        return confusion_matrix_mpl(self._df, y_true_col, y_pred_col, labels=labels, normalize=normalize, **kw)

    def lift_gain(self, y_true_col: str, y_score_col: str, *, bins: int = 20, **kw):
        from cadw.viz._ml_survival_plots import lift_gain_mpl
        return lift_gain_mpl(self._df, y_true_col, y_score_col, bins=bins, **kw)

    def learning_curve(self, estimator=None, *, train_sizes=None, train_scores=None, val_scores=None, data=None, **kw):
        from cadw.viz._ml_survival_plots import learning_curve_mpl
        return learning_curve_mpl(self._df, estimator=estimator, train_sizes=train_sizes, train_scores=train_scores, val_scores=val_scores, data=data, **kw)

    def kaplan_meier(self, time_col: str, event_col: str, *, group_col: str | None = None, **kw):
        from cadw.viz._ml_survival_plots import kaplan_meier_mpl
        return kaplan_meier_mpl(self._df, time_col, event_col, group_col=group_col, **kw)

    def joint_plot(self, x, y, *, bins: int = 28, sample_n: int = 3000, **kw):
        from cadw.viz._advanced_plots import joint_plot_mpl
        return joint_plot_mpl(self._df, x, y, bins=bins, sample_n=sample_n, **kw)

    def missing_matrix(self, columns=None, *, n_segments: int = 40, **kw):
        from cadw.viz._advanced_plots import missing_matrix_mpl
        return missing_matrix_mpl(self._df, columns=columns, n_segments=n_segments, **kw)

    def cohort_heatmap(self, cohort_col, period_col, value_col=None, *, agg: str = "mean", **kw):
        from cadw.viz._advanced_plots import cohort_heatmap_mpl
        return cohort_heatmap_mpl(self._df, cohort_col, period_col, value_col=value_col, agg=agg, **kw)

    def qq_plot(self, column, *, n_quantiles: int = 100, **kw):
        from cadw.viz._advanced_plots import qq_plot_mpl
        return qq_plot_mpl(self._df, column, n_quantiles=n_quantiles, **kw)

    def loss_curve(self, estimator=None, **kw):
        from cadw.viz._ml_survival_plots import loss_curve_mpl
        return loss_curve_mpl(self._df, estimator=estimator, **kw)

    def pipeline_profile(self, source=None, **kw):
        from cadw.viz._ml_survival_plots import pipeline_profile_mpl
        return pipeline_profile_mpl(self._df, source=source, **kw)

    def __getattr__(self, name: str):
        import cadw.viz
        from cadw.viz._base import get_registered_plot
        from cadw.viz._passthrough import dispatch_matplotlib_passthrough
        fn = get_registered_plot(name, "matplotlib")
        if fn is not None:
            return lambda *args, **kwargs: fn(self._df, *args, **kwargs)
        return lambda *args, **kwargs: dispatch_matplotlib_passthrough(self._df, name, *args, **kwargs)


class _PlotlyAccessor:
    """`df.plot.plotly.*` — plotly backend."""

    __slots__ = ("_df",)

    def __init__(self, df: "CadwDataFrame") -> None:
        self._df = df

    def hist(self, column: str, bins: int = 50, **kw):
        from cadw.viz.plotly_adapter import hist_plot
        return hist_plot(self._df, column, bins=bins, **kw)

    def hist2d(self, x: str, y: str, bins=(200, 200), **kw):
        from cadw.viz.plotly_adapter import hist2d_plot
        return hist2d_plot(self._df, x, y, bins=bins, **kw)

    def line(self, by: str, agg_col: str, agg: str = "mean", **kw):
        from cadw.viz.plotly_adapter import line_plot
        return line_plot(self._df, by, agg_col, agg=agg, **kw)

    def box(self, column: str, **kw):
        from cadw.viz.plotly_adapter import box_plot
        return box_plot(self._df, column, **kw)

    def scatter(self, x: str, y: str, n: int = 10_000, **kw):
        from cadw.viz.plotly_adapter import scatter
        return scatter(self._df, x, y, n=n, **kw)

    def bar(self, category_col: str, value_col: str | None = None, agg: str = "count", *, top_n: int = 25, **kw):
        from cadw.viz.plotly_adapter import bar_plot
        return bar_plot(self._df, category_col, value_col=value_col, agg=agg, top_n=top_n, **kw)

    def corr(self, columns=None, **kw):
        from cadw.viz.plotly_adapter import corr_plot
        return corr_plot(self._df, columns=columns, **kw)

    def residuals(self, y_true_col: str, y_pred_col: str, *, n_sample: int = 5000, **kw):
        from cadw.viz.plotly_adapter import residuals_plot
        return residuals_plot(self._df, y_true_col, y_pred_col, n_sample=n_sample, **kw)

    def roc(self, y_true_col: str, y_score_col: str, *, bins: int = 200, **kw):
        from cadw.viz.plotly_adapter import roc_plot
        return roc_plot(self._df, y_true_col, y_score_col, bins=bins, **kw)

    def pr(self, y_true_col: str, y_score_col: str, *, bins: int = 200, **kw):
        from cadw.viz.plotly_adapter import pr_plot
        return pr_plot(self._df, y_true_col, y_score_col, bins=bins, **kw)

    def calibration(self, y_true_col: str, y_prob_col: str, *, bins: int = 10, **kw):
        from cadw.viz.plotly_adapter import calibration_plot
        return calibration_plot(self._df, y_true_col, y_prob_col, bins=bins, **kw)

    def grouped_box(self, category_col: str, value_col: str, *, top_n: int = 12, **kw):
        from cadw.viz.plotly_adapter import grouped_box_plot
        return grouped_box_plot(self._df, category_col, value_col, top_n=top_n, **kw)

    def kde(self, column: str, *, by: str | None = None, bw: float | None = None, grid_size: int = 128, **kw):
        from cadw.viz._eda_plots import kde_plotly
        return kde_plotly(self._df, column, by=by, bw=bw, grid_size=grid_size, **kw)

    def violin(self, category_col: str, value_col: str, *, top_n: int = 10, **kw):
        from cadw.viz._eda_plots import violin_plotly
        return violin_plotly(self._df, category_col, value_col, top_n=top_n, **kw)

    def ecdf(self, column: str, *, by: str | None = None, n_quantiles: int = 100, **kw):
        from cadw.viz._eda_plots import ecdf_plotly
        return ecdf_plotly(self._df, column, by=by, n_quantiles=n_quantiles, **kw)

    def parallel_coords(self, columns, *, color_col: str | None = None, n_sample: int = 500, **kw):
        from cadw.viz._eda_plots import parallel_coords_plotly
        return parallel_coords_plotly(self._df, columns, color_col=color_col, n_sample=n_sample, **kw)

    def waterfall(self, category_col: str, value_col: str, *, agg: str = "sum", top_n: int = 12, total_label: str = "Total", **kw):
        from cadw.viz._business_ts_plots import waterfall_plotly
        return waterfall_plotly(self._df, category_col, value_col, agg=agg, top_n=top_n, total_label=total_label, **kw)

    def funnel(self, stage_col: str, value_col: str | None = None, *, agg: str = "count", stages=None, **kw):
        from cadw.viz._business_ts_plots import funnel_plotly
        return funnel_plotly(self._df, stage_col, value_col=value_col, agg=agg, stages=stages, **kw)

    def pareto(self, category_col: str, value_col: str | None = None, *, agg: str = "sum", top_n: int = 20, **kw):
        from cadw.viz._business_ts_plots import pareto_plotly
        return pareto_plotly(self._df, category_col, value_col=value_col, agg=agg, top_n=top_n, **kw)

    def forecast(self, time_col: str, *, actual_col: str | None = None, pred_col: str = "y_pred", lower_col: str | None = None, upper_col: str | None = None, max_points: int = 2000, **kw):
        from cadw.viz._business_ts_plots import forecast_plotly
        return forecast_plotly(self._df, time_col, actual_col=actual_col, pred_col=pred_col, lower_col=lower_col, upper_col=upper_col, max_points=max_points, **kw)

    def acf_pacf(self, column: str, *, nlags: int = 30, max_rows: int = 50_000, **kw):
        from cadw.viz._business_ts_plots import acf_pacf_plotly
        return acf_pacf_plotly(self._df, column, nlags=nlags, max_rows=max_rows, **kw)

    def confusion_matrix(self, y_true_col: str, y_pred_col: str, *, labels=None, normalize: bool = True, **kw):
        from cadw.viz._ml_survival_plots import confusion_matrix_plotly
        return confusion_matrix_plotly(self._df, y_true_col, y_pred_col, labels=labels, normalize=normalize, **kw)

    def lift_gain(self, y_true_col: str, y_score_col: str, *, bins: int = 20, **kw):
        from cadw.viz._ml_survival_plots import lift_gain_plotly
        return lift_gain_plotly(self._df, y_true_col, y_score_col, bins=bins, **kw)

    def learning_curve(self, estimator=None, *, train_sizes=None, train_scores=None, val_scores=None, data=None, **kw):
        from cadw.viz._ml_survival_plots import learning_curve_plotly
        return learning_curve_plotly(self._df, estimator=estimator, train_sizes=train_sizes, train_scores=train_scores, val_scores=val_scores, data=data, **kw)

    def kaplan_meier(self, time_col: str, event_col: str, *, group_col: str | None = None, **kw):
        from cadw.viz._ml_survival_plots import kaplan_meier_plotly
        return kaplan_meier_plotly(self._df, time_col, event_col, group_col=group_col, **kw)

    def joint_plot(self, x, y, *, bins: int = 28, sample_n: int = 3000, **kw):
        from cadw.viz._advanced_plots import joint_plot_plotly
        return joint_plot_plotly(self._df, x, y, bins=bins, sample_n=sample_n, **kw)

    def missing_matrix(self, columns=None, *, n_segments: int = 40, **kw):
        from cadw.viz._advanced_plots import missing_matrix_plotly
        return missing_matrix_plotly(self._df, columns=columns, n_segments=n_segments, **kw)

    def cohort_heatmap(self, cohort_col, period_col, value_col=None, *, agg: str = "mean", **kw):
        from cadw.viz._advanced_plots import cohort_heatmap_plotly
        return cohort_heatmap_plotly(self._df, cohort_col, period_col, value_col=value_col, agg=agg, **kw)

    def qq_plot(self, column, *, n_quantiles: int = 100, **kw):
        from cadw.viz._advanced_plots import qq_plot_plotly
        return qq_plot_plotly(self._df, column, n_quantiles=n_quantiles, **kw)

    def loss_curve(self, estimator=None, **kw):
        from cadw.viz._ml_survival_plots import loss_curve_plotly
        return loss_curve_plotly(self._df, estimator=estimator, **kw)

    def pipeline_profile(self, source=None, **kw):
        from cadw.viz._ml_survival_plots import pipeline_profile_plotly
        return pipeline_profile_plotly(self._df, source=source, **kw)

    def __getattr__(self, name: str):
        import cadw.viz
        from cadw.viz._base import get_registered_plot
        from cadw.viz._passthrough import dispatch_plotly_passthrough
        fn = get_registered_plot(name, "plotly")
        if fn is not None:
            return lambda *args, **kwargs: fn(self._df, *args, **kwargs)
        return lambda *args, **kwargs: dispatch_plotly_passthrough(self._df, name, *args, **kwargs)


class _SeabornAccessor:
    """`df.plot.seaborn.*` — theme-aware seaborn backend with universal passthrough."""

    __slots__ = ("_df",)

    def __init__(self, df: "CadwDataFrame") -> None:
        self._df = df

    def hist(self, column, bins: int = 50, **kw):
        from cadw.viz.seaborn_adapter import hist_plot
        return hist_plot(self._df, column, bins=bins, **kw)

    def bar(self, category_col, value_col=None, agg: str = "count", *, top_n: int | str = "auto", other_label: str | None = "Other", **kw):
        from cadw.viz.seaborn_adapter import bar_plot
        return bar_plot(self._df, category_col, value_col=value_col, agg=agg, top_n=top_n, other_label=other_label, **kw)

    def heatmap(self, x, y, bins=(40, 40), **kw):
        from cadw.viz.seaborn_adapter import heatmap_plot
        return heatmap_plot(self._df, x, y, bins=bins, **kw)

    def corr(self, columns=None, *, annot: bool = True, **kw):
        from cadw.viz.seaborn_adapter import corr_plot
        return corr_plot(self._df, columns=columns, annot=annot, **kw)

    def line(self, by, agg_col, agg: str = "mean", max_points: int | None = 150, **kw):
        from cadw.viz.seaborn_adapter import line_plot
        return line_plot(self._df, by, agg_col, agg=agg, max_points=max_points, **kw)

    def box(self, column, n: int = 2000, **kw):
        from cadw.viz.seaborn_adapter import box_plot
        return box_plot(self._df, column, n=n, **kw)

    def grouped_box(self, category_col, value_col, n: int = 3000, **kw):
        from cadw.viz.seaborn_adapter import grouped_box_plot
        return grouped_box_plot(self._df, category_col, value_col, n=n, **kw)

    def scatter(self, x, y, *, by=None, n: int = 2000, **kw):
        from cadw.viz.seaborn_adapter import scatter
        return scatter(self._df, x, y, by=by, n=n, **kw)

    def __getattr__(self, name: str):
        if name.startswith("_"):
            raise AttributeError(name)
        from cadw.viz.seaborn_adapter import passthrough_seaborn
        def _method(*args, **kwargs):
            return passthrough_seaborn(self._df, name, *args, **kwargs)
        _method.__name__ = name
        return _method


class _EChartsAccessor:
    """df.plot.echarts.<kind>(...) — Apache ECharts 5 interactive plots (zero Python deps)."""

    def __init__(self, df: "CadwDataFrame") -> None:
        self._df = df

    def hist(self, column: str, bins: int = 50, **kw):
        from cadw.viz.echarts_adapter import hist_plot
        return hist_plot(self._df, column, bins=bins, **kw)

    def bar(self, category_col: str, value_col: str | None = None, agg: str = "count", *, top_n: int = 25, **kw):
        from cadw.viz.echarts_adapter import bar_plot
        return bar_plot(self._df, category_col, value_col=value_col, agg=agg, top_n=top_n, **kw)

    def line(self, by: str, agg_col: str, agg: str = "mean", **kw):
        from cadw.viz.echarts_adapter import line_plot
        return line_plot(self._df, by, agg_col, agg=agg, **kw)

    def scatter(self, x: str, y: str, n: int = 5000, **kw):
        from cadw.viz.echarts_adapter import scatter_plot
        return scatter_plot(self._df, x, y, n=n, **kw)

    def grouped_box(self, category_col: str, value_col: str, *, top_n: int = 12, **kw):
        from cadw.viz.echarts_adapter import grouped_box_plot
        return grouped_box_plot(self._df, category_col, value_col, top_n=top_n, **kw)

    def kde(self, column: str, *, by: str | None = None, bw: float | None = None, grid_size: int = 128, **kw):
        from cadw.viz.echarts_adapter import kde_plot
        return kde_plot(self._df, column, by=by, bw=bw, grid_size=grid_size, **kw)

    def ecdf(self, column: str, *, by: str | None = None, n_quantiles: int = 100, **kw):
        from cadw.viz.echarts_adapter import ecdf_plot
        return ecdf_plot(self._df, column, by=by, n_quantiles=n_quantiles, **kw)

    def corr(self, columns=None, **kw):
        from cadw.viz.echarts_adapter import corr_plot
        return corr_plot(self._df, columns=columns, **kw)

    def waterfall(self, category_col: str, value_col: str, *, agg: str = "sum", top_n: int = 12, total_label: str = "Total", **kw):
        from cadw.viz.echarts_adapter import waterfall_plot
        return waterfall_plot(self._df, category_col, value_col, agg=agg, top_n=top_n, total_label=total_label, **kw)

    def funnel(self, stage_col: str, value_col: str | None = None, *, agg: str = "count", stages=None, **kw):
        from cadw.viz.echarts_adapter import funnel_plot
        return funnel_plot(self._df, stage_col, value_col=value_col, agg=agg, stages=stages, **kw)

    def pareto(self, category_col: str, value_col: str | None = None, *, agg: str = "sum", top_n: int = 20, **kw):
        from cadw.viz.echarts_adapter import pareto_plot
        return pareto_plot(self._df, category_col, value_col=value_col, agg=agg, top_n=top_n, **kw)

    def forecast(self, time_col: str, *, actual_col: str | None = None, pred_col: str = "y_pred", lower_col: str | None = None, upper_col: str | None = None, max_points: int = 2000, **kw):
        from cadw.viz.echarts_adapter import forecast_plot
        return forecast_plot(self._df, time_col, actual_col=actual_col, pred_col=pred_col, lower_col=lower_col, upper_col=upper_col, max_points=max_points, **kw)

    def residuals(self, y_true_col: str, y_pred_col: str, *, n_sample: int = 5000, **kw):
        from cadw.viz.echarts_adapter import residuals_plot
        return residuals_plot(self._df, y_true_col, y_pred_col, n_sample=n_sample, **kw)

    def roc(self, y_true_col: str, y_score_col: str, *, bins: int = 200, **kw):
        from cadw.viz.echarts_adapter import roc_plot
        return roc_plot(self._df, y_true_col, y_score_col, bins=bins, **kw)

    def pr(self, y_true_col: str, y_score_col: str, *, bins: int = 200, **kw):
        from cadw.viz.echarts_adapter import pr_plot
        return pr_plot(self._df, y_true_col, y_score_col, bins=bins, **kw)

    def calibration(self, y_true_col: str, y_prob_col: str, *, bins: int = 10, **kw):
        from cadw.viz.echarts_adapter import calibration_plot
        return calibration_plot(self._df, y_true_col, y_prob_col, bins=bins, **kw)

    def confusion_matrix(self, y_true_col: str, y_pred_col: str, *, labels=None, normalize: bool = True, **kw):
        from cadw.viz.echarts_adapter import confusion_matrix_plot
        return confusion_matrix_plot(self._df, y_true_col, y_pred_col, labels=labels, normalize=normalize, **kw)

    def kaplan_meier(self, time_col: str, event_col: str, *, group_col: str | None = None, **kw):
        from cadw.viz.echarts_adapter import kaplan_meier_plot
        return kaplan_meier_plot(self._df, time_col, event_col, group_col=group_col, **kw)

    def joint_plot(self, x, y, *, bins: int = 28, sample_n: int = 3000, **kw):
        from cadw.viz._advanced_plots import joint_plot_echarts
        return joint_plot_echarts(self._df, x, y, bins=bins, sample_n=sample_n, **kw)

    def missing_matrix(self, columns=None, *, n_segments: int = 40, **kw):
        from cadw.viz._advanced_plots import missing_matrix_echarts
        return missing_matrix_echarts(self._df, columns=columns, n_segments=n_segments, **kw)

    def cohort_heatmap(self, cohort_col, period_col, value_col=None, *, agg: str = "mean", **kw):
        from cadw.viz._advanced_plots import cohort_heatmap_echarts
        return cohort_heatmap_echarts(self._df, cohort_col, period_col, value_col=value_col, agg=agg, **kw)

    def qq_plot(self, column, *, n_quantiles: int = 100, **kw):
        from cadw.viz._advanced_plots import qq_plot_echarts
        return qq_plot_echarts(self._df, column, n_quantiles=n_quantiles, **kw)

    def __getattr__(self, name: str):
        import cadw.viz
        from cadw.viz._base import get_registered_plot
        from cadw.viz._passthrough import dispatch_echarts_passthrough
        fn = get_registered_plot(name, "echarts")
        if fn is not None:
            return lambda *args, **kwargs: fn(self._df, *args, **kwargs)
        return lambda *args, **kwargs: dispatch_echarts_passthrough(self._df, name, *args, **kwargs)


class _PlotAccessor(_MatplotlibAccessor):
    """`df.plot.*` — matplotlib by default; `.plotly`, `.seaborn` explicit."""

    __slots__ = ("_df",)

    @property
    def plotly(self) -> _PlotlyAccessor:
        return _PlotlyAccessor(self._df)

    @property
    def seaborn(self) -> _SeabornAccessor:
        return _SeabornAccessor(self._df)

    @property
    def echarts(self) -> _EChartsAccessor:
        return _EChartsAccessor(self._df)
