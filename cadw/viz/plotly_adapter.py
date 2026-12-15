"""Plotly adapter for CADW (unified BasePlotBuilder, dict column aliases, CadwFigure)."""
from __future__ import annotations

from typing import Any, Optional, Sequence

import numpy as np

from cadw.viz import _preprocessors as prep
from cadw.viz._base import BasePlotBuilder
from cadw.viz._jupyter import CadwFigure
from cadw.viz._theme import resolve_col_and_label

def _go():
    import plotly.graph_objects as go
    return go

def hist_plot(df, column: Any, bins: int = 50, **kwargs) -> CadwFigure:
    col, col_lbl = resolve_col_and_label(column)
    builder = BasePlotBuilder()
    meta = builder.pop_common_kwargs(kwargs, default_title=f"Distribution: {col_lbl}", default_xlabel=col_lbl, default_ylabel="Count")
    counts, edges = prep.prepare_hist(df, col, bins=bins)
    centers = 0.5 * (edges[:-1] + edges[1:])
    go = _go()
    fig = go.Figure(go.Bar(x=centers, y=counts, marker_color=meta["color"], name=col_lbl))
    return builder.style_plotly(fig, title=meta["title"], xlabel=meta["xlabel"], ylabel=meta["ylabel"], extra_layout=kwargs)

def hist2d_plot(df, x: Any, y: Any, bins: int | tuple[int, int] = 40, **kwargs) -> CadwFigure:
    xc, xl = resolve_col_and_label(x)
    yc, yl = resolve_col_and_label(y)
    builder = BasePlotBuilder()
    meta = builder.pop_common_kwargs(kwargs, default_title=f"{yl} vs {xl}", default_xlabel=xl, default_ylabel=yl)
    b_tup = (int(bins), int(bins)) if isinstance(bins, int) else (int(bins[0]), int(bins[1]))
    H, xe, ye = prep.prepare_hist2d(df, xc, yc, bins=b_tup)
    go = _go()
    fig = go.Figure(go.Heatmap(x=0.5 * (xe[:-1] + xe[1:]), y=0.5 * (ye[:-1] + ye[1:]), z=H.T, colorscale=builder.theme.plotly_sequential_scale()))
    return builder.style_plotly(fig, title=meta["title"], xlabel=meta["xlabel"], ylabel=meta["ylabel"], extra_layout=kwargs)

def line_plot(df, by: Any, agg_col: Any, agg: str = "mean", max_points: int | None = 2000, **kwargs) -> CadwFigure:
    bc, bl = resolve_col_and_label(by)
    ac, al = resolve_col_and_label(agg_col)
    builder = BasePlotBuilder()
    meta = builder.pop_common_kwargs(kwargs, default_title=f"{agg.capitalize()}({al}) over {bl}", default_xlabel=bl, default_ylabel=al)
    tbl = prep.prepare_line(df, bc, ac, agg=agg, max_points=max_points)
    val_col = tbl.column_names[-1]
    go = _go()
    fig = go.Figure(go.Scatter(x=tbl.column(bc).to_pylist(), y=tbl.column(val_col).to_pylist(), mode="lines", line=dict(color=meta["color"], width=2.4), name=al))
    return builder.style_plotly(fig, title=meta["title"], xlabel=meta["xlabel"], ylabel=meta["ylabel"], extra_layout=kwargs)

def box_plot(df, columns: Any = None, **kwargs) -> CadwFigure:
    aliases: dict[str, str] = {}
    raw_cols: Optional[list[str]] = None
    if isinstance(columns, dict):
        raw_cols = [str(k) for k in columns.keys()]
        aliases = {str(k): str(v) for k, v in columns.items()}
    elif columns is not None:
        raw_cols = [columns] if isinstance(columns, str) else list(columns)
    builder = BasePlotBuilder()
    meta = builder.pop_common_kwargs(kwargs, default_title="Box Summary", default_ylabel="Value")
    target_cols = raw_cols if raw_cols is not None else [c for c in df.columns if df._dataset.schema.field(c).type.id in (2,3,4,5,6,7,8,9,11,12)]
    stats = [dict(prep.prepare_box(df, c), col=c) for c in target_cols]
    go = _go()
    fig = go.Figure()
    for idx, s in enumerate(stats):
        lbl = aliases.get(s["col"], s["col"])
        fig.add_trace(go.Box(
            name=lbl,
            q1=[s["q1"]], median=[s["median"]], q3=[s["q3"]],
            lowerfence=[s["min"]], upperfence=[s["max"]],
            marker_color=builder.theme.palette[idx % len(builder.theme.palette)],
        ))
    return builder.style_plotly(fig, title=meta["title"], xlabel=meta["xlabel"], ylabel=meta["ylabel"], extra_layout=kwargs)

def grouped_box_plot(df, category_col: Any, value_col: Any, *, top_n: int = 12, **kwargs) -> CadwFigure:
    cc, cl = resolve_col_and_label(category_col)
    vc, vl = resolve_col_and_label(value_col)
    builder = BasePlotBuilder()
    meta = builder.pop_common_kwargs(kwargs, default_title=f"{vl} by {cl}", default_xlabel=cl, default_ylabel=vl)
    groups = prep.prepare_grouped_box(df, cc, vc, top_n=top_n)
    go = _go()
    fig = go.Figure()
    for idx, g in enumerate(groups):
        fig.add_trace(go.Box(
            name=g["label"],
            q1=[g["q1"]], median=[g["median"]], q3=[g["q3"]],
            lowerfence=[g["min"]], upperfence=[g["max"]],
            marker_color=builder.theme.palette[idx % len(builder.theme.palette)],
        ))
    return builder.style_plotly(fig, title=meta["title"], xlabel=meta["xlabel"], ylabel=meta["ylabel"], extra_layout=kwargs)

def bar_plot(df, category_col: Any, value_col: Any = None, agg: str = "count", *, top_n: int = 25, **kwargs) -> CadwFigure:
    cc, cl = resolve_col_and_label(category_col)
    vc, vl = resolve_col_and_label(value_col) if value_col is not None else (None, "Count")
    builder = BasePlotBuilder()
    meta = builder.pop_common_kwargs(kwargs, default_title=f"{agg.capitalize()} by {cl}", default_xlabel=cl, default_ylabel=vl)
    labels, vals = prep.prepare_bar(df, cc, value_col=vc, agg=agg, top_n=top_n)
    go = _go()
    fig = go.Figure(go.Bar(x=labels, y=vals, marker_color=meta["color"], name=vl))
    return builder.style_plotly(fig, title=meta["title"], xlabel=meta["xlabel"], ylabel=meta["ylabel"], extra_layout=kwargs)

def corr_plot(df, columns: Any = None, **kwargs) -> CadwFigure:
    aliases: dict[str, str] = {}
    raw_cols: Optional[list[str]] = None
    if isinstance(columns, dict):
        raw_cols = [str(k) for k in columns.keys()]
        aliases = {str(k): str(v) for k, v in columns.items()}
    elif columns is not None:
        raw_cols = list(columns)
    builder = BasePlotBuilder()
    meta = builder.pop_common_kwargs(kwargs, default_title="Correlation Matrix")
    cols, mat = prep.prepare_corr(df, columns=raw_cols)
    disp_cols = [aliases.get(c, c) for c in cols]
    go = _go()
    fig = go.Figure(go.Heatmap(x=disp_cols, y=disp_cols, z=mat, zmin=-1, zmax=1, colorscale=builder.theme.plotly_diverging_scale()))
    return builder.style_plotly(fig, title=meta["title"], extra_layout=kwargs)

def scatter_plot(df, x: Any, y: Any, n: int = 5000, **kwargs) -> CadwFigure:
    bins = kwargs.pop("bins", None)
    if df.count() > int(n):
        return hist2d_plot(df, x, y, bins=(bins if bins is not None else 50), **kwargs)
    xc, xl = resolve_col_and_label(x)
    yc, yl = resolve_col_and_label(y)
    builder = BasePlotBuilder()
    meta = builder.pop_common_kwargs(kwargs, default_title=f"{yl} vs {xl}", default_xlabel=xl, default_ylabel=yl)
    smp = prep.prepare_sample(df.select([xc, yc]), n=n, random=False)
    xs: list[float] = []
    ys: list[float] = []
    for b in smp._iter_filtered_batches():
        xs.extend(float(v) for v in b.column(xc).to_pylist() if v is not None)
        ys.extend(float(v) for v in b.column(yc).to_pylist() if v is not None)
    go = _go()
    fig = go.Figure(go.Scattergl(x=xs, y=ys, mode="markers", marker=dict(size=5, opacity=0.6, color=meta["color"])))
    return builder.style_plotly(fig, title=meta["title"], xlabel=meta["xlabel"], ylabel=meta["ylabel"], extra_layout=kwargs)

def residuals_plot(df, y_true_col: Any, y_pred_col: Any, *, n_sample: int = 5000, **kwargs) -> CadwFigure:
    tc, tl = resolve_col_and_label(y_true_col)
    pc, pl = resolve_col_and_label(y_pred_col)
    builder = BasePlotBuilder()
    meta = builder.pop_common_kwargs(kwargs, default_title="Residuals Diagnostic", default_xlabel=pl, default_ylabel=f"{tl} - {pl}")
    yp, res, stats = prep.prepare_residuals(df, tc, pc, n_sample=n_sample)
    go = _go()
    fig = go.Figure()
    fig.add_trace(go.Scattergl(x=yp, y=res, mode="markers", marker=dict(size=5, opacity=0.55, color=meta["color"]), name="Residuals"))
    fig.add_hline(y=0.0, line_dash="dash", line_color=builder.theme.danger)
    full_t = f"{meta['title']} (RMSE={stats['rmse']:.4g}, MAE={stats['mae']:.4g})"
    return builder.style_plotly(fig, title=full_t, xlabel=meta["xlabel"], ylabel=meta["ylabel"], extra_layout=kwargs)

def roc_plot(df, y_true_col: Any, y_score_col: Any, *, bins: int = 200, **kwargs) -> CadwFigure:
    tc, _ = resolve_col_and_label(y_true_col)
    sc, _ = resolve_col_and_label(y_score_col)
    builder = BasePlotBuilder()
    meta = builder.pop_common_kwargs(kwargs, default_title="ROC Curve", default_xlabel="False Positive Rate", default_ylabel="True Positive Rate")
    res = prep.prepare_roc_pr(df, tc, sc, bins=bins)
    go = _go()
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=res["fpr"], y=res["tpr"], mode="lines", line=dict(color=meta["color"], width=2.4), name=f"ROC (AUC={res['roc_auc']:.4f})"))
    fig.add_trace(go.Scatter(x=[0.0, 1.0], y=[0.0, 1.0], mode="lines", line=dict(color=builder.theme.muted, dash="dash"), name="Random"))
    return builder.style_plotly(fig, title=f"{meta['title']} (AUC={res['roc_auc']:.4f})", xlabel=meta["xlabel"], ylabel=meta["ylabel"], extra_layout=kwargs)

def pr_plot(df, y_true_col: Any, y_score_col: Any, *, bins: int = 200, **kwargs) -> CadwFigure:
    tc, _ = resolve_col_and_label(y_true_col)
    sc, _ = resolve_col_and_label(y_score_col)
    builder = BasePlotBuilder()
    meta = builder.pop_common_kwargs(kwargs, default_title="Precision-Recall Curve", default_xlabel="Recall", default_ylabel="Precision")
    res = prep.prepare_roc_pr(df, tc, sc, bins=bins)
    go = _go()
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=res["recall"], y=res["precision"], mode="lines", line=dict(color=builder.theme.secondary, width=2.4), name=f"PR (AUC={res['pr_auc']:.4f})"))
    fig.add_hline(y=float(res["pos_rate"]), line_dash="dash", line_color=builder.theme.muted)
    return builder.style_plotly(fig, title=f"{meta['title']} (PR-AUC={res['pr_auc']:.4f})", xlabel=meta["xlabel"], ylabel=meta["ylabel"], extra_layout=kwargs)

def calibration_plot(df, y_true_col: Any, y_prob_col: Any, *, bins: int = 10, **kwargs) -> CadwFigure:
    tc, _ = resolve_col_and_label(y_true_col)
    pc, _ = resolve_col_and_label(y_prob_col)
    builder = BasePlotBuilder()
    meta = builder.pop_common_kwargs(kwargs, default_title="Calibration Curve", default_xlabel="Mean Predicted Probability", default_ylabel="Fraction of Positives")
    res = prep.prepare_calibration(df, tc, pc, bins=bins)
    go = _go()
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=res["mean_pred"], y=res["frac_pos"], mode="lines+markers", line=dict(color=meta["color"], width=2.4), name=f"Model (ECE={res['ece']:.4f})"))
    fig.add_trace(go.Scatter(x=[0.0, 1.0], y=[0.0, 1.0], mode="lines", line=dict(color=builder.theme.muted, dash="dash"), name="Perfect"))
    return builder.style_plotly(fig, title=f"{meta['title']} (ECE={res['ece']:.4f})", xlabel=meta["xlabel"], ylabel=meta["ylabel"], extra_layout=kwargs)

def feature_importance_plot(
    names_or_model: Any,
    values: Optional[Sequence[float]] = None,
    *,
    importance_type: str = "gain",
    top_k: Optional[int] = None,
    top_n: int = 20,
    **kwargs,
) -> CadwFigure:
    from cadw.viz.matplotlib_adapter import _extract_fi_pairs
    builder = BasePlotBuilder()
    meta = builder.pop_common_kwargs(kwargs, default_title=f"Feature Importance ({importance_type})", default_xlabel="Importance")
    limit = top_k if top_k is not None else top_n
    pairs = sorted(
        _extract_fi_pairs(names_or_model, values, importance_type=importance_type, top_k=limit),
        key=lambda kv: abs(kv[1]),
        reverse=True,
    )[:limit]
    pairs = list(reversed(pairs))
    go = _go()
    fig = go.Figure(go.Bar(x=[p[1] for p in pairs], y=[p[0] for p in pairs], orientation="h", marker_color=meta["color"]))
    return builder.style_plotly(fig, title=meta["title"], xlabel=meta["xlabel"], extra_layout=kwargs)

hist = hist_plot
hist2d = hist2d_plot
line = line_plot
box = box_plot
grouped_box = grouped_box_plot
bar = bar_plot
corr = corr_plot
scatter = scatter_plot
residuals = residuals_plot
roc = roc_plot
pr = pr_plot
calibration = calibration_plot
feature_importance = feature_importance_plot
