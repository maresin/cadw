"""Plotly adapter (v0.7.4b).

Aggregate-first: hist/hist2d/line/box/feature_importance use precomputed
aggregates. Scatter auto-mode: Scattergl (<=n, bounded) / Heatmap (>n).

Requires: plotly>=5.18 (lazy import).
"""
from __future__ import annotations

import numpy as np
from cadw.viz._jupyter import CadwFigure

from cadw.viz import _aggregate


def _go():
    try:
        import plotly.graph_objects as go
    except ImportError as e:
        raise ImportError(
            "plotly is required for cadw.viz.plotly_adapter; "
            "install with: uv sync --group viz"
        ) from e
    return go


def _to_np(arr):
    a = arr.to_numpy(zero_copy_only=False)
    if a.dtype == object:
        return np.array(
            [np.nan if v is None else float(v) for v in a],
            dtype=np.float64,
        )
    return a.astype(np.float64, copy=False)


def _sample_pair(df, x: str, y: str, n: int):
    """Pull (x, y) numpy arrays for at most n rows via _aggregate.sample."""
    smp = _aggregate.sample(df, n=n)
    xs: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    for b in smp._iter_filtered_batches():
        xs.append(_to_np(b.column(x)))
        ys.append(_to_np(b.column(y)))
    if not xs:
        return np.empty(0), np.empty(0)
    return np.concatenate(xs), np.concatenate(ys)


def hist_plot(df, column: str, bins: int = 50, **kwargs):
    """1D histogram as go.Figure (Bar)."""
    go = _go()
    counts, edges = _aggregate.hist(df, column, bins=bins)
    widths = np.diff(edges)
    fig = go.Figure(go.Bar(
        x=edges[:-1], y=counts, width=widths,
        marker_color=kwargs.pop("color", "steelblue"),
        name=column,
    ))
    fig.update_layout(
        title=f"hist({column}, bins={bins})",
        xaxis_title=column, yaxis_title="count",
        **kwargs,
    )
    return CadwFigure(backend="plotly", fig=fig)


def hist2d_plot(
    df, x: str, y: str,
    bins: tuple[int, int] = (200, 200),
    **kwargs,
):
    """2D histogram as go.Figure (Heatmap)."""
    go = _go()
    counts, x_edges, y_edges = _aggregate.hist2d(df, x, y, bins=bins)
    fig = go.Figure(go.Heatmap(
        z=counts.T,
        x=x_edges, y=y_edges,
        colorscale=kwargs.pop("colorscale", "Viridis"),
        colorbar=dict(title="count"),
    ))
    fig.update_layout(
        title=f"hist2d({x}, {y}, {bins[0]}x{bins[1]})",
        xaxis_title=x, yaxis_title=y,
        **kwargs,
    )
    return CadwFigure(backend="plotly", fig=fig)


def box_plot(df, column: str, **kwargs):
    """Box plot using precomputed quartiles (no raw data)."""
    go = _go()
    stats = _aggregate.box_stats(df, column)
    fig = go.Figure(go.Box(
        q1=[stats["q1"]],
        median=[stats["median"]],
        q3=[stats["q3"]],
        lowerfence=[stats["min"]],
        upperfence=[stats["max"]],
        name=column,
        boxmean=False,
    ))
    fig.update_layout(
        title=f"box({column})",
        yaxis_title=column,
        showlegend=False,
        **kwargs,
    )
    return CadwFigure(backend="plotly", fig=fig)


def line_plot(
    df, by: str, agg_col: str, agg: str = "mean", max_points: int | None = 2000, **kwargs,
):
    """Line plot from groupby aggregate."""
    go = _go()
    t = _aggregate.line_agg(df, by, agg_col, agg=agg, max_points=max_points)
    xs = t.column(by).to_pylist()
    out_col = f"{agg_col}_{agg}"
    if out_col not in t.schema.names:
        raise KeyError(
            f"line_plot: expected column {out_col!r}; got {t.schema.names}"
        )
    ys = t.column(out_col).to_pylist()
    fig = go.Figure(go.Scatter(
        x=xs, y=ys, mode="lines+markers",
        name=out_col,
    ))
    fig.update_layout(
        title=f"{out_col} by {by}",
        xaxis_title=by, yaxis_title=out_col,
        **kwargs,
    )
    return CadwFigure(backend="plotly", fig=fig)


def scatter(
    df, x: str, y: str,
    *,
    n: int = 10_000,
    bins: tuple[int, int] = (200, 200),
    **kwargs,
):
    """Scatter with auto-mode.

    - count() <= n: go.Scattergl (WebGL, bounded n)
    - count() >  n: go.Heatmap (from hist2d, O(pixels))
    """
    cnt = df.count()
    if cnt <= n:
        go = _go()
        xs, ys = _sample_pair(df, x, y, n)
        mask = ~(np.isnan(xs) | np.isnan(ys))
        xs, ys = xs[mask], ys[mask]
        fig = go.Figure(go.Scattergl(
            x=xs, y=ys, mode="markers",
            marker=dict(size=kwargs.pop("marker_size", 4)),
            name=f"{y} vs {x}",
        ))
        fig.update_layout(
            title=f"scatter({x}, {y}, n={len(xs)})",
            xaxis_title=x, yaxis_title=y,
            **kwargs,
        )
        return CadwFigure(backend="plotly", fig=fig)
    return hist2d_plot(df, x, y, bins=bins, **kwargs)


def feature_importance(
    model,
    *,
    importance_type: str = "gain",
    top_k: int | None = None,
    **kwargs,
):
    """Horizontal bar of gain (default) or split count per feature.

    - importance_type='gain' (default): Σ gain per feature.
    - importance_type='split': split count (v0.7.4a behavior).
    """
    go = _go()
    from cadw.ml.gbdt import compute_feature_importance
    importance = compute_feature_importance(
        model, importance_type=importance_type, top_k=top_k,
    )
    names_list = list(importance.keys())
    values = list(importance.values())
    fig = go.Figure(go.Bar(
        x=values, y=names_list, orientation="h",
        marker_color=kwargs.pop("color", "steelblue"),
    ))
    fig.update_layout(
        title=f"feature importance ({importance_type})",
        xaxis_title=importance_type, yaxis_title="feature",
        **kwargs,
    )
    return CadwFigure(backend="plotly", fig=fig)

def bar_plot(df, category_col: str, value_col: str | None = None, agg: str = "count", *, top_n: int = 25, **kwargs):
    """Categorical bar chart as Jupyter-ready CadwFigure (Plotly Bar)."""
    go = _go()
    labels, vals = _aggregate.bar_agg(df, category_col, value_col=value_col, agg=agg, top_n=top_n)
    fig = go.Figure(go.Bar(x=labels, y=vals, marker_color=kwargs.pop("color", "steelblue"), name=category_col))
    fig.update_layout(
        title=f"bar({category_col}, agg={agg})",
        xaxis_title=category_col,
        yaxis_title=f"{agg}({value_col})" if value_col else "count",
        **kwargs,
    )
    return CadwFigure(backend="plotly", fig=fig)

def corr_plot(df, columns=None, **kwargs):
    """Correlation heatmap as Jupyter-ready CadwFigure (Plotly Heatmap)."""
    go = _go()
    cols, mat = _aggregate.corr_matrix(df, columns=columns)
    fig = go.Figure(go.Heatmap(
        z=mat, x=cols, y=cols, zmin=-1.0, zmax=1.0,
        colorscale=kwargs.pop("colorscale", "RdBu_r"),
    ))
    fig.update_layout(title="Correlation Matrix", **kwargs)
    return CadwFigure(backend="plotly", fig=fig)

def residuals_plot(df, y_true_col: str, y_pred_col: str, *, n_sample: int = 5000, **kwargs):
    """Regression residuals scatter as Jupyter-ready CadwFigure (Plotly Scattergl)."""
    go = _go()
    yp, res, stats = _aggregate.residuals_agg(df, y_true_col, y_pred_col, n_sample=n_sample)
    fig = go.Figure(go.Scattergl(
        x=yp, y=res, mode="markers",
        marker=dict(size=kwargs.pop("size", 5), opacity=kwargs.pop("opacity", 0.55)),
        name="residuals",
    ))
    fig.add_hline(y=0.0, line_dash="dash", line_color="crimson")
    fig.update_layout(
        title=f"Residuals (RMSE={stats['rmse']:.4g}, MAE={stats['mae']:.4g})",
        xaxis_title=y_pred_col,
        yaxis_title=f"{y_true_col} - {y_pred_col}",
        **kwargs,
    )
    return CadwFigure(backend="plotly", fig=fig)

def roc_plot(df, y_true_col: str, y_score_col: str, *, bins: int = 200, **kwargs):
    """Plotly ROC curve with exact AUC via streaming O(bins) aggregation."""
    from cadw.viz._base import BasePlotBuilder
    builder = BasePlotBuilder()
    meta = builder.pop_common_kwargs(kwargs, default_title="ROC Curve", default_xlabel="False Positive Rate", default_ylabel="True Positive Rate")
    res = _aggregate.roc_pr_agg(df, y_true_col, y_score_col, bins=bins)
    go = _go()
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=res["fpr"], y=res["tpr"], mode="lines", line=dict(color=meta["color"], width=2.5), name=f"ROC (AUC={res['roc_auc']:.4f})"))
    fig.add_trace(go.Scatter(x=[0.0, 1.0], y=[0.0, 1.0], mode="lines", line=dict(color=builder.theme.muted, dash="dash"), name="Random"))
    return builder.style_plotly(fig, title=f"{meta['title']} (AUC={res['roc_auc']:.4f})", xlabel=meta["xlabel"], ylabel=meta["ylabel"], extra_layout=kwargs)

def pr_plot(df, y_true_col: str, y_score_col: str, *, bins: int = 200, **kwargs):
    """Plotly Precision-Recall curve with PR-AUC via streaming O(bins) aggregation."""
    from cadw.viz._base import BasePlotBuilder
    builder = BasePlotBuilder()
    meta = builder.pop_common_kwargs(kwargs, default_title="Precision-Recall Curve", default_xlabel="Recall", default_ylabel="Precision")
    res = _aggregate.roc_pr_agg(df, y_true_col, y_score_col, bins=bins)
    go = _go()
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=res["recall"], y=res["precision"], mode="lines", line=dict(color=builder.theme.secondary, width=2.5), name=f"PR (AUC={res['pr_auc']:.4f})"))
    fig.add_hline(y=float(res["pos_rate"]), line_dash="dash", line_color=builder.theme.muted)
    return builder.style_plotly(fig, title=f"{meta['title']} (PR-AUC={res['pr_auc']:.4f})", xlabel=meta["xlabel"], ylabel=meta["ylabel"], extra_layout=kwargs)

def calibration_plot(df, y_true_col: str, y_prob_col: str, *, bins: int = 10, **kwargs):
    """Plotly Reliability calibration curve + ECE via streaming O(bins) aggregation."""
    from cadw.viz._base import BasePlotBuilder
    builder = BasePlotBuilder()
    meta = builder.pop_common_kwargs(kwargs, default_title="Calibration Curve", default_xlabel="Mean Predicted Probability", default_ylabel="Fraction of Positives")
    res = _aggregate.calibration_agg(df, y_true_col, y_prob_col, bins=bins)
    go = _go()
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[0.0, 1.0], y=[0.0, 1.0], mode="lines", line=dict(color=builder.theme.muted, dash="dash"), name="Perfect"))
    fig.add_trace(go.Scatter(x=res["mean_pred"], y=res["frac_pos"], mode="lines+markers", line=dict(color=meta["color"], width=2.5), name=f"Model (ECE={res['ece']:.4f})"))
    return builder.style_plotly(fig, title=f"{meta['title']} (ECE={res['ece']:.4f})", xlabel=meta["xlabel"], ylabel=meta["ylabel"], extra_layout=kwargs)

def grouped_box_plot(df, category_col: str, value_col: str, *, top_n: int = 12, **kwargs):
    """Plotly grouped boxplot from streaming per-category five-number quantiles."""
    from cadw.viz._base import BasePlotBuilder
    builder = BasePlotBuilder()
    meta = builder.pop_common_kwargs(kwargs, default_title=f"{value_col} by {category_col}", default_xlabel=category_col, default_ylabel=value_col)
    groups = _aggregate.grouped_box_agg(df, category_col, value_col, top_n=top_n)
    go = _go()
    fig = go.Figure()
    for idx, g in enumerate(groups):
        c = builder.theme.palette[idx % len(builder.theme.palette)]
        fig.add_trace(go.Box(
            name=g["label"],
            lowerfence=[g["min"]],
            q1=[g["q1"]],
            median=[g["median"]],
            q3=[g["q3"]],
            upperfence=[g["max"]],
            marker_color=c,
        ))
    return builder.style_plotly(fig, title=meta["title"], xlabel=meta["xlabel"], ylabel=meta["ylabel"], extra_layout=kwargs)
