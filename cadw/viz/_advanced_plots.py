"""Advanced analytical visualizations (joint_plot, missing_matrix, cohort_heatmap, qq_plot)."""
from __future__ import annotations

from typing import Any, Optional, Sequence

import numpy as np

from cadw.viz import _preprocessors as prep
from cadw.viz._base import BasePlotBuilder, register_plot
from cadw.viz._jupyter import CadwFigure
from cadw.viz._lazy import lazy_plt
from cadw.viz._theme import resolve_col_and_label
from cadw.viz.echarts_adapter import _base_option

def _go():
    import plotly.graph_objects as go
    return go

def joint_plot_mpl(df, x: Any, y: Any, *, bins: int = 28, sample_n: int = 3000, **kwargs) -> CadwFigure:
    xc, xl = resolve_col_and_label(x)
    yc, yl = resolve_col_and_label(y)
    builder = BasePlotBuilder()
    meta = builder.pop_common_kwargs(kwargs, default_title=f"Joint Distribution: {yl} vs {xl}", default_xlabel=xl, default_ylabel=yl)
    jd = prep.prepare_joint(df, xc, yc, bins=bins, sample_n=sample_n)

    plt = lazy_plt("cadw.viz._advanced_plots")
    fig = plt.figure(figsize=(7.6, 5.4))
    gs = fig.add_gridspec(2, 2, width_ratios=(4, 1), height_ratios=(1, 4), hspace=0.08, wspace=0.08)
    ax_main = fig.add_subplot(gs[1, 0])
    ax_top = fig.add_subplot(gs[0, 0], sharex=ax_main)
    ax_right = fig.add_subplot(gs[1, 1], sharey=ax_main)

    ax_main.scatter(jd["x"], jd["y"], alpha=0.45, s=14, color=meta["color"])
    ax_top.bar(jd["edges_x"][:-1], jd["hist_x"], width=np.diff(jd["edges_x"]), align="edge", color=meta["color"], alpha=0.75)
    ax_right.barh(jd["edges_y"][:-1], jd["hist_y"], height=np.diff(jd["edges_y"]), align="edge", color=builder.theme.secondary, alpha=0.75)

    ax_top.axis("off")
    ax_right.axis("off")
    ax_top.set_title(meta["title"], fontsize=builder.theme.title_size, fontweight="bold", color=builder.theme.text_color, pad=10)
    return builder.style_matplotlib(fig, ax_main, title="", xlabel=meta["xlabel"], ylabel=meta["ylabel"])

def joint_plot_plotly(df, x: Any, y: Any, *, bins: int = 28, sample_n: int = 3000, **kwargs) -> CadwFigure:
    from plotly.subplots import make_subplots
    xc, xl = resolve_col_and_label(x)
    yc, yl = resolve_col_and_label(y)
    builder = BasePlotBuilder()
    meta = builder.pop_common_kwargs(kwargs, default_title=f"Joint Distribution: {yl} vs {xl}", default_xlabel=xl, default_ylabel=yl)
    jd = prep.prepare_joint(df, xc, yc, bins=bins, sample_n=sample_n)

    go = _go()
    fig = make_subplots(rows=2, cols=2, column_widths=[0.8, 0.2], row_heights=[0.2, 0.8], shared_xaxes=True, shared_yaxes=True, horizontal_spacing=0.03, vertical_spacing=0.03)
    fig.add_trace(go.Bar(x=0.5 * (jd["edges_x"][:-1] + jd["edges_x"][1:]), y=jd["hist_x"], marker_color=meta["color"], showlegend=False), row=1, col=1)
    fig.add_trace(go.Scattergl(x=jd["x"], y=jd["y"], mode="markers", marker=dict(size=5, opacity=0.5, color=meta["color"]), showlegend=False), row=2, col=1)
    fig.add_trace(go.Bar(y=0.5 * (jd["edges_y"][:-1] + jd["edges_y"][1:]), x=jd["hist_y"], orientation="h", marker_color=builder.theme.secondary, showlegend=False), row=2, col=2)
    return builder.style_plotly(fig, title=meta["title"], extra_layout=kwargs)

def joint_plot_echarts(df, x: Any, y: Any, *, bins: int = 28, sample_n: int = 3000, **kwargs) -> CadwFigure:
    xc, xl = resolve_col_and_label(x)
    yc, yl = resolve_col_and_label(y)
    builder = BasePlotBuilder()
    meta = builder.pop_common_kwargs(kwargs, default_title=f"Joint Scatter: {yl} vs {xl}", default_xlabel=xl, default_ylabel=yl)
    jd = prep.prepare_joint(df, xc, yc, bins=bins, sample_n=sample_n)
    opt = _base_option(builder, title=meta["title"], xlabel=meta["xlabel"], ylabel=meta["ylabel"])
    opt["xAxis"]["type"] = "value"
    opt["series"] = [{
        "name": f"{yl} vs {xl}",
        "type": "scatter",
        "symbolSize": 5,
        "itemStyle": {"color": meta["color"], "opacity": 0.55},
        "data": [[round(float(xi), 4), round(float(yi), 4)] for xi, yi in zip(jd["x"], jd["y"])],
    }]
    return CadwFigure(backend="echarts", fig=opt)

def missing_matrix_mpl(df, columns: Optional[Sequence[str]] = None, *, n_segments: int = 40, ax=None, **kwargs) -> CadwFigure:
    builder = BasePlotBuilder()
    meta = builder.pop_common_kwargs(kwargs, default_title="Data Completeness Matrix (by Row Blocks)", default_xlabel="Columns", default_ylabel="Row Blocks")
    mm = prep.prepare_missing_matrix(df, columns=columns, n_segments=n_segments)
    plt = lazy_plt("cadw.viz._advanced_plots")
    if ax is None:
        fig, ax = plt.subplots(figsize=meta["figsize"])
    else:
        fig = ax.figure
    im = ax.imshow(mm["completeness"], aspect="auto", vmin=0.0, vmax=1.0, cmap=builder.theme.mpl_sequential_cmap())
    builder.style_colorbar(fig.colorbar(im, ax=ax), label="Completeness Ratio")
    x_lbls = [f"{c} ({mp:.1f}% null)" for c, mp in zip(mm["columns"], mm["missing_pct"])]
    ax.set_xticks(range(len(x_lbls)))
    ax.set_xticklabels(x_lbls, rotation=28, ha="right")
    return builder.style_matplotlib(fig, ax, title=meta["title"], xlabel=meta["xlabel"], ylabel=meta["ylabel"], grid=False)

def missing_matrix_plotly(df, columns: Optional[Sequence[str]] = None, *, n_segments: int = 40, **kwargs) -> CadwFigure:
    builder = BasePlotBuilder()
    meta = builder.pop_common_kwargs(kwargs, default_title="Data Completeness Matrix (by Row Blocks)", default_xlabel="Columns", default_ylabel="Row Blocks")
    mm = prep.prepare_missing_matrix(df, columns=columns, n_segments=n_segments)
    go = _go()
    fig = go.Figure(go.Heatmap(x=mm["columns"], y=mm["segments"], z=mm["completeness"], zmin=0.0, zmax=1.0, colorscale=builder.theme.plotly_sequential_scale()))
    return builder.style_plotly(fig, title=meta["title"], xlabel=meta["xlabel"], ylabel=meta["ylabel"], extra_layout=kwargs)

def missing_matrix_echarts(df, columns: Optional[Sequence[str]] = None, *, n_segments: int = 40, **kwargs) -> CadwFigure:
    builder = BasePlotBuilder()
    meta = builder.pop_common_kwargs(kwargs, default_title="Missing Rate by Column (%)", default_xlabel="Column", default_ylabel="Missing %")
    mm = prep.prepare_missing_matrix(df, columns=columns, n_segments=n_segments)
    opt = _base_option(builder, title=meta["title"], xlabel=meta["xlabel"], ylabel=meta["ylabel"])
    opt["xAxis"]["data"] = mm["columns"]
    opt["series"] = [{"name": "Missing %", "type": "bar", "itemStyle": {"color": builder.theme.danger}, "data": mm["missing_pct"]}]
    return CadwFigure(backend="echarts", fig=opt)

def cohort_heatmap_mpl(df, cohort_col: Any, period_col: Any, value_col: Any = None, *, agg: str = "mean", ax=None, **kwargs) -> CadwFigure:
    cc, cl = resolve_col_and_label(cohort_col)
    pc, pl = resolve_col_and_label(period_col)
    vc, vl = resolve_col_and_label(value_col) if value_col is not None else (None, "Count")
    builder = BasePlotBuilder()
    meta = builder.pop_common_kwargs(kwargs, default_title=f"Cohort Analysis: {vl}", default_xlabel=pl, default_ylabel=cl)
    ch = prep.prepare_cohort(df, cc, pc, value_col=vc, agg=agg)
    plt = lazy_plt("cadw.viz._advanced_plots")
    if ax is None:
        fig, ax = plt.subplots(figsize=meta["figsize"])
    else:
        fig = ax.figure
    im = ax.imshow(ch["matrix"], aspect="auto", cmap=builder.theme.mpl_sequential_cmap())
    builder.style_colorbar(fig.colorbar(im, ax=ax))
    ax.set_xticks(range(len(ch["periods"])))
    ax.set_xticklabels(ch["periods"])
    ax.set_yticks(range(len(ch["cohorts"])))
    ax.set_yticklabels(ch["cohorts"])
    return builder.style_matplotlib(fig, ax, title=meta["title"], xlabel=meta["xlabel"], ylabel=meta["ylabel"], grid=False)

def cohort_heatmap_plotly(df, cohort_col: Any, period_col: Any, value_col: Any = None, *, agg: str = "mean", **kwargs) -> CadwFigure:
    cc, cl = resolve_col_and_label(cohort_col)
    pc, pl = resolve_col_and_label(period_col)
    vc, vl = resolve_col_and_label(value_col) if value_col is not None else (None, "Count")
    builder = BasePlotBuilder()
    meta = builder.pop_common_kwargs(kwargs, default_title=f"Cohort Analysis: {vl}", default_xlabel=pl, default_ylabel=cl)
    ch = prep.prepare_cohort(df, cc, pc, value_col=vc, agg=agg)
    go = _go()
    fig = go.Figure(go.Heatmap(x=ch["periods"], y=ch["cohorts"], z=ch["matrix"], colorscale=builder.theme.plotly_sequential_scale()))
    return builder.style_plotly(fig, title=meta["title"], xlabel=meta["xlabel"], ylabel=meta["ylabel"], extra_layout=kwargs)

def cohort_heatmap_echarts(df, cohort_col: Any, period_col: Any, value_col: Any = None, *, agg: str = "mean", **kwargs) -> CadwFigure:
    cc, cl = resolve_col_and_label(cohort_col)
    pc, pl = resolve_col_and_label(period_col)
    vc, vl = resolve_col_and_label(value_col) if value_col is not None else (None, "Count")
    builder = BasePlotBuilder()
    meta = builder.pop_common_kwargs(kwargs, default_title=f"Cohort Analysis: {vl}", default_xlabel=pl, default_ylabel=cl)
    ch = prep.prepare_cohort(df, cc, pc, value_col=vc, agg=agg)
    mat = ch["matrix"]
    heat = [
        [j, i, round(float(mat[i, j]), 2)]
        for i in range(len(ch["cohorts"]))
        for j in range(len(ch["periods"]))
        if np.isfinite(mat[i, j])
    ]
    opt = _base_option(builder, title=meta["title"], xlabel=meta["xlabel"], ylabel=meta["ylabel"])
    opt["xAxis"]["data"] = ch["periods"]
    opt["yAxis"] = {"type": "category", "data": ch["cohorts"], "inverse": True}
    opt["series"] = [{"name": vl, "type": "heatmap", "data": heat}]
    return CadwFigure(backend="echarts", fig=opt)

def qq_plot_mpl(df, column: Any, *, n_quantiles: int = 100, ax=None, **kwargs) -> CadwFigure:
    col, col_lbl = resolve_col_and_label(column)
    builder = BasePlotBuilder()
    meta = builder.pop_common_kwargs(kwargs, default_title=f"Normal Q-Q Plot: {col_lbl}", default_xlabel="Theoretical Quantiles", default_ylabel=f"Sample Quantiles ({col_lbl})")
    qq = prep.prepare_qq(df, col, n_quantiles=n_quantiles)
    plt = lazy_plt("cadw.viz._advanced_plots")
    if ax is None:
        fig, ax = plt.subplots(figsize=meta["figsize"])
    else:
        fig = ax.figure
    theo = qq["theoretical"]
    ax.scatter(theo, qq["empirical"], color=meta["color"], s=18, alpha=0.75, label="Sample Quantiles")
    ax.plot(theo, qq["intercept"] + qq["slope"] * theo, color=builder.theme.danger, linestyle="--", linewidth=1.4, label="Normal Reference")
    ax.legend(loc="upper left")
    return builder.style_matplotlib(fig, ax, title=meta["title"], xlabel=meta["xlabel"], ylabel=meta["ylabel"])

def qq_plot_plotly(df, column: Any, *, n_quantiles: int = 100, **kwargs) -> CadwFigure:
    col, col_lbl = resolve_col_and_label(column)
    builder = BasePlotBuilder()
    meta = builder.pop_common_kwargs(kwargs, default_title=f"Normal Q-Q Plot: {col_lbl}", default_xlabel="Theoretical Quantiles", default_ylabel=f"Sample Quantiles ({col_lbl})")
    qq = prep.prepare_qq(df, col, n_quantiles=n_quantiles)
    theo = qq["theoretical"]
    go = _go()
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=theo, y=qq["empirical"], mode="markers", marker=dict(color=meta["color"], size=6), name="Quantiles"))
    fig.add_trace(go.Scatter(x=theo, y=qq["intercept"] + qq["slope"] * theo, mode="lines", line=dict(color=builder.theme.danger, dash="dash"), name="Reference"))
    return builder.style_plotly(fig, title=meta["title"], xlabel=meta["xlabel"], ylabel=meta["ylabel"], extra_layout=kwargs)

def qq_plot_echarts(df, column: Any, *, n_quantiles: int = 100, **kwargs) -> CadwFigure:
    col, col_lbl = resolve_col_and_label(column)
    builder = BasePlotBuilder()
    meta = builder.pop_common_kwargs(kwargs, default_title=f"Normal Q-Q Plot: {col_lbl}", default_xlabel="Theoretical Quantiles", default_ylabel=col_lbl)
    qq = prep.prepare_qq(df, col, n_quantiles=n_quantiles)
    opt = _base_option(builder, title=meta["title"], xlabel=meta["xlabel"], ylabel=meta["ylabel"])
    opt["xAxis"]["type"] = "value"
    opt["series"] = [{
        "name": "Q-Q",
        "type": "scatter",
        "symbolSize": 6,
        "itemStyle": {"color": meta["color"]},
        "data": [[round(float(x), 4), round(float(y), 4)] for x, y in zip(qq["theoretical"], qq["empirical"])],
    }]
    return CadwFigure(backend="echarts", fig=opt)

register_plot("joint_plot", matplotlib_fn=joint_plot_mpl, plotly_fn=joint_plot_plotly, echarts_fn=joint_plot_echarts)
register_plot("missing_matrix", matplotlib_fn=missing_matrix_mpl, plotly_fn=missing_matrix_plotly, echarts_fn=missing_matrix_echarts)
register_plot("cohort_heatmap", matplotlib_fn=cohort_heatmap_mpl, plotly_fn=cohort_heatmap_plotly, echarts_fn=cohort_heatmap_echarts)
register_plot("qq_plot", matplotlib_fn=qq_plot_mpl, plotly_fn=qq_plot_plotly, echarts_fn=qq_plot_echarts)
