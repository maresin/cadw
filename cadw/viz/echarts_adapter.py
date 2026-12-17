"""Apache ECharts 5 adapter for CADW (zero Python dependencies, clean modern defaults)."""
from __future__ import annotations

from typing import Any, Optional, Sequence

import numpy as np

from cadw.viz import _aggregate
from cadw.viz._base import BasePlotBuilder
from cadw.viz._theme import resolve_col_and_label
from cadw.viz._business_ts_plots import _prepare_forecast_arrays
from cadw.viz._eda_plots import ecdf_agg, kde_agg
from cadw.viz._jupyter import CadwFigure
from cadw.viz._ml_survival_plots import _extract_learning_data, _km_curves, confusion_matrix_agg

def _base_option(
    builder: BasePlotBuilder,
    *,
    title: str,
    xlabel: str = "",
    ylabel: str = "",
    legend: bool = False,
) -> dict[str, Any]:
    th = builder.theme
    opt: dict[str, Any] = {
        "backgroundColor": ("rgba(0,0,0,0)" if getattr(th, "transparent_bg", False) else th.bg_color),
        "color": list(th.palette),
        "textStyle": {"fontFamily": th.font_family, "color": th.text_color, "fontSize": th.label_size + 1},
        "title": {
            "text": title,
            "left": "3%",
            "top": 12,
            "textStyle": {"fontSize": th.title_size + 2, "fontWeight": 600, "color": th.text_color},
        },
        "tooltip": {
            "trigger": "axis",
            "backgroundColor": th.card_color,
            "borderColor": th.grid_color,
            "borderWidth": 1,
            "textStyle": {"color": th.text_color, "fontSize": 12},
        },
        "toolbox": {
            "right": "3%",
            "top": 10,
            "feature": {
                "saveAsImage": {"title": "PNG"},
                "dataZoom": {"yAxisIndex": "none"},
                "restore": {"title": "Reset"},
            },
        },
        "grid": {"left": "6%", "right": "5%", "top": 74, "bottom": 50, "containLabel": True},
        "xAxis": {
            "type": "category",
            "name": xlabel,
            "nameLocation": "middle",
            "nameGap": 28,
            "axisLine": {"show": True, "lineStyle": {"color": "#64748B", "width": th.grid_width}},
            "axisLabel": {"color": th.subtext_color, "fontSize": 12},
        },
        "yAxis": {
            "type": "value",
            "name": ylabel,
            "nameTextStyle": {"color": th.subtext_color},
            "axisLine": {"show": True, "lineStyle": {"color": "#64748B", "width": th.grid_width}},
            "splitLine": {"show": True, "lineStyle": {"color": th.grid_color, "width": th.grid_width, "type": [3, 3]}},
            "axisLabel": {"color": th.subtext_color, "fontSize": 12},
        },
    }
    if legend:
        opt["legend"] = {"orient": "horizontal", "left": "3%", "top": 38, "textStyle": {"color": th.subtext_color, "fontSize": 12}}
    return opt

def hist_plot(df, column: Any, bins: int = 50, **kwargs) -> CadwFigure:
    col, col_lbl = resolve_col_and_label(column)
    builder = BasePlotBuilder()
    meta = builder.pop_common_kwargs(kwargs, default_title=f"Distribution: {col_lbl}", default_xlabel=col_lbl, default_ylabel="Count")
    counts, edges = _aggregate.hist(df, col, bins=bins)
    labels = [f"{0.5 * (edges[i] + edges[i + 1]):.2f}" for i in range(len(counts))]
    opt = _base_option(builder, title=meta["title"], xlabel=meta["xlabel"], ylabel=meta["ylabel"])
    opt["xAxis"]["data"] = labels
    opt["series"] = [{
        "name": column,
        "type": "bar",
        "data": counts.astype(int).tolist(),
        "barCategoryGap": "6%",
        "itemStyle": {"color": meta["color"], "borderRadius": [4, 4, 0, 0]},
    }]
    return CadwFigure(backend="echarts", fig=opt)

def bar_plot(df, category_col: Any, value_col: Any = None, agg: str = "count", *, top_n: int = 25, **kwargs) -> CadwFigure:
    cc, cl = resolve_col_and_label(category_col)
    vc, vl = resolve_col_and_label(value_col) if value_col is not None else (None, "Count")
    builder = BasePlotBuilder()
    meta = builder.pop_common_kwargs(kwargs, default_title=f"{agg.capitalize()} by {cl}", default_xlabel=cl, default_ylabel=vl)
    labels, vals = _aggregate.bar_agg(df, cc, value_col=vc, agg=agg, top_n=top_n)
    opt = _base_option(builder, title=meta["title"], xlabel=meta["xlabel"], ylabel=meta["ylabel"])
    opt["xAxis"]["data"] = labels
    opt["series"] = [{
        "name": meta["ylabel"],
        "type": "bar",
        "barMaxWidth": 44,
        "data": [round(float(v), 4) for v in vals],
        "itemStyle": {"color": meta["color"], "borderRadius": [6, 6, 0, 0]},
    }]
    return CadwFigure(backend="echarts", fig=opt)

def line_plot(df, by: Any, agg_col: Any, agg: str = "mean", max_points: int | None = 150, **kwargs) -> CadwFigure:
    bc, bl = resolve_col_and_label(by)
    ac, al = resolve_col_and_label(agg_col)
    builder = BasePlotBuilder()
    meta = builder.pop_common_kwargs(kwargs, default_title=f"{agg.capitalize()}({al}) over {bl}", default_xlabel=bl, default_ylabel=al)
    tbl = _aggregate.line_agg(df, bc, ac, agg=agg, max_points=max_points)
    val_col = tbl.column_names[-1]
    xs = [str(v) for v in tbl.column(bc).to_pylist()]
    ys = [round(float(v), 4) if v is not None else 0.0 for v in tbl.column(val_col).to_pylist()]
    opt = _base_option(builder, title=meta["title"], xlabel=meta["xlabel"], ylabel=meta["ylabel"])
    opt["xAxis"]["data"] = xs
    opt["series"] = [{
        "name": agg_col,
        "type": "line",
        "smooth": True,
        "showSymbol": len(xs) <= 80,
        "lineStyle": {"width": 2.5, "color": meta["color"]},
        "data": ys,
    }]
    return CadwFigure(backend="echarts", fig=opt)

def scatter_plot(df, x: str, y: str, n: int = 5000, **kwargs) -> CadwFigure:
    builder = BasePlotBuilder()
    meta = builder.pop_common_kwargs(kwargs, default_title=f"{y} vs {x}", default_xlabel=x, default_ylabel=y)
    smp = _aggregate.sample(df.select([x, y]), n=n, random=False)
    xs: list[float] = []
    ys: list[float] = []
    for b in smp._iter_filtered_batches():
        xs.extend(float(v) for v in b.column(x).to_pylist() if v is not None)
        ys.extend(float(v) for v in b.column(y).to_pylist() if v is not None)
    pairs = [[round(xi, 4), round(yi, 4)] for xi, yi in zip(xs, ys)]
    opt = _base_option(builder, title=meta["title"], xlabel=meta["xlabel"], ylabel=meta["ylabel"])
    opt["tooltip"]["trigger"] = "item"
    opt["xAxis"]["type"] = "value"
    opt["series"] = [{
        "name": f"{x} vs {y}",
        "type": "scatter",
        "symbolSize": 6,
        "itemStyle": {"color": meta["color"], "opacity": 0.65},
        "data": pairs,
    }]
    return CadwFigure(backend="echarts", fig=opt)

def kde_plot(df, column: str, *, by: Optional[str] = None, bw: Optional[float] = None, grid_size: int = 128, **kwargs) -> CadwFigure:
    builder = BasePlotBuilder()
    meta = builder.pop_common_kwargs(kwargs, default_title=f"KDE Density: {column}", default_xlabel=column, default_ylabel="Density")
    curves = kde_agg(df, column, by=by, bw=bw, grid_size=grid_size)
    opt = _base_option(builder, title=meta["title"], xlabel=meta["xlabel"], ylabel=meta["ylabel"], legend=(by is not None))
    opt["xAxis"]["type"] = "value"
    opt["series"] = []
    for idx, c in enumerate(curves):
        col = builder.theme.palette[idx % len(builder.theme.palette)] if by is not None else meta["color"]
        pts = [[round(float(xi), 4), round(float(di), 6)] for xi, di in zip(c["x"], c["density"])]
        opt["series"].append({
            "name": c["label"],
            "type": "line",
            "smooth": True,
            "showSymbol": False,
            "lineStyle": {"width": 2.4, "color": col},
            "areaStyle": {"color": col, "opacity": 0.18},
            "data": pts,
        })
    return CadwFigure(backend="echarts", fig=opt)

def ecdf_plot(df, column: str, *, by: Optional[str] = None, n_quantiles: int = 100, **kwargs) -> CadwFigure:
    builder = BasePlotBuilder()
    meta = builder.pop_common_kwargs(kwargs, default_title=f"ECDF: {column}", default_xlabel=column, default_ylabel="Cumulative Probability")
    curves = ecdf_agg(df, column, by=by, n_quantiles=n_quantiles)
    opt = _base_option(builder, title=meta["title"], xlabel=meta["xlabel"], ylabel=meta["ylabel"], legend=(by is not None))
    opt["xAxis"]["type"] = "value"
    opt["yAxis"]["max"] = 1.02
    opt["series"] = []
    for idx, c in enumerate(curves):
        col = builder.theme.palette[idx % len(builder.theme.palette)] if by is not None else meta["color"]
        pts = [[round(float(xi), 4), round(float(yi), 4)] for xi, yi in zip(c["x"], c["y"])]
        opt["series"].append({
            "name": c["label"],
            "type": "line",
            "step": "end",
            "showSymbol": False,
            "lineStyle": {"width": 2.4, "color": col},
            "data": pts,
        })
    return CadwFigure(backend="echarts", fig=opt)

def grouped_box_plot(df, category_col: Any, value_col: Any, *, top_n: int = 12, **kwargs) -> CadwFigure:
    cc, cl = resolve_col_and_label(category_col)
    vc, vl = resolve_col_and_label(value_col)
    builder = BasePlotBuilder()
    meta = builder.pop_common_kwargs(kwargs, default_title=f"{vl} by {cl}", default_xlabel=cl, default_ylabel=vl)
    groups = _aggregate.grouped_box_agg(df, cc, vc, top_n=top_n)
    opt = _base_option(builder, title=meta["title"], xlabel=meta["xlabel"], ylabel=meta["ylabel"])
    opt["tooltip"]["trigger"] = "item"
    opt["xAxis"]["data"] = [g["label"] for g in groups]
    opt["series"] = [{
        "name": value_col,
        "type": "boxplot",
        "itemStyle": {"color": builder.theme.card_color, "borderColor": meta["color"], "borderWidth": 2},
        "data": [
            [round(g["min"], 4), round(g["q1"], 4), round(g["median"], 4), round(g["q3"], 4), round(g["max"], 4)]
            for g in groups
        ],
    }]
    return CadwFigure(backend="echarts", fig=opt)

def corr_plot(df, columns=None, **kwargs) -> CadwFigure:
    builder = BasePlotBuilder()
    meta = builder.pop_common_kwargs(kwargs, default_title="Correlation Matrix")
    cols, mat = _aggregate.corr_matrix(df, columns=columns)
    heat_data = [[j, i, round(float(mat[i, j]), 2)] for i in range(len(cols)) for j in range(len(cols))]
    opt = _base_option(builder, title=meta["title"])
    opt["tooltip"]["trigger"] = "item"
    opt["xAxis"]["data"] = cols
    opt["yAxis"] = {"type": "category", "data": cols, "axisLabel": {"color": builder.theme.subtext_color}}
    opt["visualMap"] = {
        "min": -1,
        "max": 1,
        "calculable": True,
        "orient": "horizontal",
        "left": "center",
        "bottom": 6,
        "inRange": {"color": ["#EF4444", "#F8FAFC", "#3B82F6"]},
    }
    opt["series"] = [{
        "name": "Correlation",
        "type": "heatmap",
        "data": heat_data,
        "label": {"show": True, "color": builder.theme.text_color},
    }]
    return CadwFigure(backend="echarts", fig=opt)

def waterfall_plot(df, category_col: str, value_col: str, *, agg: str = "sum", top_n: int = 12, total_label: str = "Total", **kwargs) -> CadwFigure:
    builder = BasePlotBuilder()
    meta = builder.pop_common_kwargs(kwargs, default_title=f"Waterfall: {value_col} by {category_col}", default_xlabel=category_col, default_ylabel=value_col)
    labels, vals = _aggregate.bar_agg(df, category_col, value_col=value_col, agg=agg, top_n=top_n)
    all_labels = list(labels) + [str(total_label)]
    cum = np.concatenate([[0.0], np.cumsum(vals)])
    bases: list[float] = [round(float(b), 4) for b in np.where(vals >= 0.0, cum[:-1], cum[1:])] + [0.0]
    pos_series: list[Any] = []
    neg_series: list[Any] = []
    for v in vals:
        if v >= 0:
            pos_series.append({"value": round(float(v), 4), "itemStyle": {"color": builder.theme.secondary, "borderRadius": [4, 4, 0, 0]}})
            neg_series.append("-")
        else:
            pos_series.append("-")
            neg_series.append({"value": round(abs(float(v)), 4), "itemStyle": {"color": builder.theme.danger, "borderRadius": [0, 0, 4, 4]}})
    pos_series.append({"value": round(float(np.sum(vals)), 4), "itemStyle": {"color": builder.theme.primary, "borderRadius": [4, 4, 0, 0]}})
    neg_series.append("-")

    opt = _base_option(builder, title=meta["title"], xlabel=meta["xlabel"], ylabel=meta["ylabel"], legend=True)
    opt["xAxis"]["data"] = all_labels
    opt["series"] = [
        {"name": "Base", "type": "bar", "stack": "wf", "silent": True, "itemStyle": {"color": "transparent"}, "data": bases},
        {"name": "Positive / Total", "type": "bar", "stack": "wf", "barMaxWidth": 42, "label": {"show": True, "position": "top"}, "data": pos_series},
        {"name": "Negative", "type": "bar", "stack": "wf", "barMaxWidth": 42, "label": {"show": True, "position": "bottom"}, "data": neg_series},
    ]
    return CadwFigure(backend="echarts", fig=opt)

def funnel_plot(df, stage_col: str, value_col: str | None = None, *, agg: str = "count", stages: Optional[Sequence[str]] = None, **kwargs) -> CadwFigure:
    builder = BasePlotBuilder()
    meta = builder.pop_common_kwargs(kwargs, default_title=f"Conversion Funnel: {stage_col}")
    labels, vals = _aggregate.bar_agg(df, stage_col, value_col=value_col, agg=agg, top_n=30)
    if stages is not None:
        mp = dict(zip(labels, vals))
        labels = [str(s) for s in stages]
        vals = np.array([float(mp.get(s, 0.0)) for s in labels], dtype=np.float64)
    base_v = float(vals[0]) if len(vals) > 0 and vals[0] > 0 else 1.0
    items = [{"name": f"{lbl} ({100.0 * float(v) / base_v:.1f}%)", "value": round(float(v), 2)} for lbl, v in zip(labels, vals)]
    opt = _base_option(builder, title=meta["title"], legend=True)
    opt["tooltip"]["trigger"] = "item"
    opt.pop("xAxis", None)
    opt.pop("yAxis", None)
    opt.pop("grid", None)
    opt["series"] = [{
        "name": stage_col,
        "type": "funnel",
        "left": "14%",
        "top": 68,
        "bottom": 24,
        "width": "72%",
        "sort": "none",
        "gap": 4,
        "label": {"show": True, "position": "inside", "color": "#FFFFFF", "fontWeight": 600},
        "data": items,
    }]
    return CadwFigure(backend="echarts", fig=opt)

def pareto_plot(df, category_col: str, value_col: str | None = None, *, agg: str = "sum", top_n: int = 20, **kwargs) -> CadwFigure:
    builder = BasePlotBuilder()
    meta = builder.pop_common_kwargs(kwargs, default_title=f"Pareto Chart: {category_col}", default_xlabel=category_col, default_ylabel=value_col or "Count")
    labels, raw_vals = _aggregate.bar_agg(df, category_col, value_col=value_col, agg=agg, top_n=top_n)
    vals = np.abs(raw_vals)
    order = np.argsort(-vals)
    vals = vals[order]
    labels = [labels[i] for i in order]
    tot = max(1e-12, float(np.sum(vals)))
    cum_pct = [round(float(p), 1) for p in (100.0 * np.cumsum(vals) / tot)]

    opt = _base_option(builder, title=meta["title"], xlabel=meta["xlabel"], ylabel=meta["ylabel"], legend=True)
    opt["xAxis"]["data"] = labels
    opt["yAxis"] = [
        opt["yAxis"],
        {
            "type": "value",
            "name": "Cumulative %",
            "min": 0,
            "max": 110,
            "splitLine": {"show": False},
            "axisLabel": {"formatter": "{value}%", "color": builder.theme.subtext_color},
        },
    ]
    opt["series"] = [
        {
            "name": meta["ylabel"],
            "type": "bar",
            "barMaxWidth": 44,
            "itemStyle": {"color": meta["color"], "borderRadius": [6, 6, 0, 0]},
            "data": [round(float(v), 4) for v in vals],
        },
        {
            "name": "Cumulative %",
            "type": "line",
            "yAxisIndex": 1,
            "symbolSize": 8,
            "label": {"show": True, "formatter": "{c}%", "position": "top", "color": builder.theme.text_color, "fontWeight": 600},
            "lineStyle": {"width": 2.5, "color": builder.theme.accent},
            "itemStyle": {"color": builder.theme.accent},
            "markLine": {"silent": True, "lineStyle": {"color": builder.theme.danger, "type": "dashed"}, "data": [{"yAxis": 80, "name": "80%"}]},
            "data": cum_pct,
        },
    ]
    return CadwFigure(backend="echarts", fig=opt)

def forecast_plot(df, time_col: str, *, actual_col: Optional[str] = None, pred_col: str = "y_pred", lower_col: Optional[str] = None, upper_col: Optional[str] = None, max_points: int = 2000, **kwargs) -> CadwFigure:
    builder = BasePlotBuilder()
    meta = builder.pop_common_kwargs(kwargs, default_title=f"Forecast: {pred_col}", default_xlabel=time_col, default_ylabel=pred_col)
    arrs = _prepare_forecast_arrays(df, time_col, actual_col, pred_col, lower_col, upper_col, max_points)
    xs = [str(v) for v in arrs[time_col]]
    opt = _base_option(builder, title=meta["title"], xlabel=meta["xlabel"], ylabel=meta["ylabel"], legend=True)
    opt["xAxis"]["data"] = xs
    series: list[dict[str, Any]] = []
    if lower_col is not None and upper_col is not None:
        lo = arrs[lower_col]
        band = np.maximum(0.0, arrs[upper_col] - lo)
        series.append({"name": "Lower", "type": "line", "stack": "ci", "showSymbol": False, "lineStyle": {"opacity": 0}, "data": [round(float(v), 4) for v in lo]})
        series.append({"name": "Interval", "type": "line", "stack": "ci", "showSymbol": False, "lineStyle": {"opacity": 0}, "areaStyle": {"color": meta["color"], "opacity": 0.18}, "data": [round(float(v), 4) for v in band]})
    if actual_col is not None:
        series.append({"name": actual_col, "type": "line", "showSymbol": False, "lineStyle": {"width": 1.5, "color": builder.theme.muted}, "data": [round(float(v), 4) for v in arrs[actual_col]]})
    series.append({"name": pred_col, "type": "line", "smooth": True, "showSymbol": False, "lineStyle": {"width": 2.5, "color": meta["color"]}, "data": [round(float(v), 4) for v in arrs[pred_col]]})
    opt["series"] = series
    return CadwFigure(backend="echarts", fig=opt)

def residuals_plot(df, y_true_col: str, y_pred_col: str, *, n_sample: int = 5000, **kwargs) -> CadwFigure:
    builder = BasePlotBuilder()
    meta = builder.pop_common_kwargs(kwargs, default_title="Residuals Diagnostic", default_xlabel=y_pred_col, default_ylabel=f"{y_true_col} - {y_pred_col}")
    yp, res, stats = _aggregate.residuals_agg(df, y_true_col, y_pred_col, n_sample=n_sample)
    opt = _base_option(builder, title=f"{meta['title']} (RMSE={stats['rmse']:.4g}, MAE={stats['mae']:.4g})", xlabel=meta["xlabel"], ylabel=meta["ylabel"])
    opt["tooltip"]["trigger"] = "item"
    opt["xAxis"]["type"] = "value"
    opt["series"] = [{
        "name": "Residuals",
        "type": "scatter",
        "symbolSize": 5,
        "itemStyle": {"color": meta["color"], "opacity": 0.55},
        "markLine": {"silent": True, "lineStyle": {"color": builder.theme.danger, "type": "dashed"}, "data": [{"yAxis": 0}]},
        "data": [[round(float(xi), 4), round(float(yi), 4)] for xi, yi in zip(yp, res)],
    }]
    return CadwFigure(backend="echarts", fig=opt)

def roc_plot(df, y_true_col: str, y_score_col: str, *, bins: int = 200, **kwargs) -> CadwFigure:
    builder = BasePlotBuilder()
    meta = builder.pop_common_kwargs(kwargs, default_title="ROC Curve", default_xlabel="False Positive Rate", default_ylabel="True Positive Rate")
    res = _aggregate.roc_pr_agg(df, y_true_col, y_score_col, bins=bins)
    opt = _base_option(builder, title=f"{meta['title']} (AUC={res['roc_auc']:.4f})", xlabel=meta["xlabel"], ylabel=meta["ylabel"], legend=True)
    opt["xAxis"]["type"] = "value"
    opt["xAxis"]["max"] = 1.0
    opt["yAxis"]["max"] = 1.0
    pts = [[round(float(x), 4), round(float(y), 4)] for x, y in zip(np.asarray(res["fpr"]), np.asarray(res["tpr"]))]
    opt["series"] = [
        {"name": f"ROC (AUC={res['roc_auc']:.4f})", "type": "line", "showSymbol": False, "lineStyle": {"width": 2.6, "color": meta["color"]}, "areaStyle": {"color": meta["color"], "opacity": 0.12}, "data": pts},
        {"name": "Random", "type": "line", "showSymbol": False, "lineStyle": {"width": 1.4, "type": "dashed", "color": builder.theme.muted}, "data": [[0.0, 0.0], [1.0, 1.0]]},
    ]
    return CadwFigure(backend="echarts", fig=opt)

def pr_plot(df, y_true_col: str, y_score_col: str, *, bins: int = 200, **kwargs) -> CadwFigure:
    builder = BasePlotBuilder()
    meta = builder.pop_common_kwargs(kwargs, default_title="Precision-Recall Curve", default_xlabel="Recall", default_ylabel="Precision")
    res = _aggregate.roc_pr_agg(df, y_true_col, y_score_col, bins=bins)
    opt = _base_option(builder, title=f"{meta['title']} (PR-AUC={res['pr_auc']:.4f})", xlabel=meta["xlabel"], ylabel=meta["ylabel"], legend=True)
    opt["xAxis"]["type"] = "value"
    opt["xAxis"]["max"] = 1.0
    opt["yAxis"]["max"] = 1.0
    pts = [[round(float(x), 4), round(float(y), 4)] for x, y in zip(np.asarray(res["recall"]), np.asarray(res["precision"]))]
    opt["series"] = [{
        "name": f"PR (AUC={res['pr_auc']:.4f})",
        "type": "line",
        "showSymbol": False,
        "lineStyle": {"width": 2.6, "color": builder.theme.secondary},
        "markLine": {"silent": True, "lineStyle": {"color": builder.theme.muted, "type": "dashed"}, "data": [{"yAxis": round(float(res["pos_rate"]), 4)}]},
        "data": pts,
    }]
    return CadwFigure(backend="echarts", fig=opt)

def calibration_plot(df, y_true_col: str, y_prob_col: str, *, bins: int = 10, **kwargs) -> CadwFigure:
    builder = BasePlotBuilder()
    meta = builder.pop_common_kwargs(kwargs, default_title="Calibration Curve", default_xlabel="Mean Predicted Probability", default_ylabel="Fraction of Positives")
    res = _aggregate.calibration_agg(df, y_true_col, y_prob_col, bins=bins)
    opt = _base_option(builder, title=f"{meta['title']} (ECE={res['ece']:.4f})", xlabel=meta["xlabel"], ylabel=meta["ylabel"], legend=True)
    opt["xAxis"]["type"] = "value"
    opt["xAxis"]["max"] = 1.0
    opt["yAxis"]["max"] = 1.0
    pts = [[round(float(x), 4), round(float(y), 4)] for x, y in zip(np.asarray(res["mean_pred"]), np.asarray(res["frac_pos"]))]
    opt["series"] = [
        {"name": f"Model (ECE={res['ece']:.4f})", "type": "line", "symbolSize": 8, "lineStyle": {"width": 2.5, "color": meta["color"]}, "data": pts},
        {"name": "Perfect", "type": "line", "showSymbol": False, "lineStyle": {"width": 1.4, "type": "dashed", "color": builder.theme.muted}, "data": [[0.0, 0.0], [1.0, 1.0]]},
    ]
    return CadwFigure(backend="echarts", fig=opt)

def confusion_matrix_plot(df, y_true_col: str, y_pred_col: str, *, labels: Optional[Sequence[Any]] = None, normalize: bool = True, **kwargs) -> CadwFigure:
    builder = BasePlotBuilder()
    meta = builder.pop_common_kwargs(kwargs, default_title="Confusion Matrix", default_xlabel="Predicted Label", default_ylabel="True Label")
    ordered, mat = confusion_matrix_agg(df, y_true_col, y_pred_col, labels=labels)
    row_sums = np.maximum(1, mat.sum(axis=1, keepdims=True))
    disp_mat = mat.astype(np.float64) / row_sums if normalize else mat.astype(np.float64)
    heat = [[j, i, round(float(disp_mat[i, j]), 3)] for i in range(len(ordered)) for j in range(len(ordered))]
    opt = _base_option(builder, title=meta["title"], xlabel=meta["xlabel"], ylabel=meta["ylabel"])
    opt["tooltip"]["trigger"] = "item"
    opt["xAxis"]["data"] = ordered
    opt["yAxis"] = {"type": "category", "data": ordered, "inverse": True, "axisLabel": {"color": builder.theme.subtext_color}}
    opt["visualMap"] = {"min": 0, "max": (1.0 if normalize else float(np.max(disp_mat)) or 1.0), "show": False, "inRange": {"color": ["#EFF6FF", "#3B82F6"]}}
    opt["series"] = [{"name": "Confusion", "type": "heatmap", "data": heat, "label": {"show": True}}]
    return CadwFigure(backend="echarts", fig=opt)

def kaplan_meier_plot(df, time_col: str, event_col: str, *, group_col: Optional[str] = None, **kwargs) -> CadwFigure:
    builder = BasePlotBuilder()
    meta = builder.pop_common_kwargs(kwargs, default_title="Kaplan-Meier Survival Curve", default_xlabel=time_col, default_ylabel="Survival Probability")
    curves = _km_curves(df, time_col, event_col, group_col=group_col)
    opt = _base_option(builder, title=meta["title"], xlabel=meta["xlabel"], ylabel=meta["ylabel"], legend=True)
    opt["xAxis"]["type"] = "value"
    opt["yAxis"]["max"] = 1.04
    opt["series"] = []
    for idx, c in enumerate(curves):
        col = builder.theme.palette[idx % len(builder.theme.palette)]
        pts = [[round(float(t), 4), round(float(s), 4)] for t, s in zip(c["time"], c["survival"])]
        opt["series"].append({
            "name": c["label"],
            "type": "line",
            "step": "end",
            "showSymbol": False,
            "lineStyle": {"width": 2.5, "color": col},
            "data": pts,
        })
    return CadwFigure(backend="echarts", fig=opt)
