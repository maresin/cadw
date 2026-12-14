"""Matplotlib adapter (v0.7.4a).

Aggregate-first: matplotlib receives small numpy arrays or Tables,
never raw CadwDataFrame.

Auto-mode scatter:
    count() <= n  → ax.scatter(sample)        (n bounded, OK)
    count() >  n  → hist2d + imshow            (O(pixels), not O(points))
"""
from __future__ import annotations

import os

# Set Agg backend by default — safe for headless & CI. User can override
# with MPLBACKEND env var (e.g., "TkAgg" in Jupyter).
os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np

from cadw.viz import _aggregate

from cadw.viz._lazy import lazy_plt


def _plt():
    return lazy_plt("cadw.viz.matplotlib_adapter")


def _sample_pair(df, x: str, y: str, n: int, *, random: bool = False):
    """Pull (x, y) numpy arrays for at most n rows.

    random=False (default): head (fast, may be biased on ordered data).
    random=True: uniform random sample (full O(N) scan).
    """
    smp = _aggregate.sample(df, n=n, random=random)
    xs: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    for b in smp._iter_filtered_batches():
        xs.append(_to_np(b.column(x)))
        ys.append(_to_np(b.column(y)))
    if not xs:
        return np.empty(0), np.empty(0)
    return np.concatenate(xs), np.concatenate(ys)


def _to_np(arr):
    a = arr.to_numpy(zero_copy_only=False)
    if a.dtype == object:
        return np.array(
            [np.nan if v is None else float(v) for v in a],
            dtype=np.float64,
        )
    return a.astype(np.float64, copy=False)


def hist_plot(df, column: str, bins: int = 50, *, ax=None, **kwargs):
    """1D histogram. Returns (fig, ax)."""
    plt = _plt()
    counts, edges = _aggregate.hist(df, column, bins=bins)
    if ax is None:
        fig, ax = plt.subplots(figsize=(6, 3))
    else:
        fig = ax.figure
    ax.bar(
        edges[:-1], counts,
        width=np.diff(edges),
        align="edge",
        edgecolor=kwargs.pop("edgecolor", "k"),
        **kwargs,
    )
    ax.set_xlabel(column)
    ax.set_ylabel("count")
    ax.set_title(f"hist({column}, bins={bins})")
    return fig, ax


def hist2d_plot(
    df, x: str, y: str,
    bins: tuple[int, int] = (200, 200),
    *,
    ax=None,
    log_scale: bool = True,
    cmap: str = "viridis",
    **kwargs,
):
    """2D histogram as imshow. Returns (fig, ax)."""
    plt = _plt()
    import matplotlib.colors as mcolors
    counts, x_edges, y_edges = _aggregate.hist2d(df, x, y, bins=bins)
    if ax is None:
        fig, ax = plt.subplots(figsize=(5, 5))
    else:
        fig = ax.figure
    img = counts.T
    norm = mcolors.LogNorm(vmin=max(1, img[img > 0].min() if (img > 0).any() else 1),
                           vmax=img.max()) if log_scale else None
    extent = (float(x_edges[0]), float(x_edges[-1]), float(y_edges[0]), float(y_edges[-1]))
    im = ax.imshow(
        img, origin="lower", aspect="auto", extent=extent,
        cmap=cmap, norm=norm, **kwargs,
    )
    ax.set_xlabel(x)
    ax.set_ylabel(y)
    ax.set_title(f"hist2d({x}, {y}, {bins[0]}x{bins[1]})")
    fig.colorbar(im, ax=ax, label="count")
    return fig, ax


def box_plot(df, column: str, *, ax=None, **kwargs):
    """Box plot from quantile stats. Returns (fig, ax)."""
    plt = _plt()
    stats = _aggregate.box_stats(df, column)
    if ax is None:
        fig, ax = plt.subplots(figsize=(4, 3))
    else:
        fig = ax.figure
    ax.bxp(
        [{
            "med": stats["median"],
            "q1": stats["q1"],
            "q3": stats["q3"],
            "whislo": stats["min"],
            "whishi": stats["max"],
            "fliers": [],
            "label": column,
        }],
        showfliers=False,
        **kwargs,
    )
    ax.set_ylabel(column)
    ax.set_title(f"box({column})")
    return fig, ax


def line_plot(
    df, by: str, agg_col: str, agg: str = "mean", max_points: int | None = 2000,
    *, ax=None, **kwargs,
):
    """Line plot from groupby aggregate. Returns (fig, ax)."""
    plt = _plt()
    t = _aggregate.line_agg(df, by, agg_col, agg=agg, max_points=max_points)
    if ax is None:
        fig, ax = plt.subplots(figsize=(6, 3))
    else:
        fig = ax.figure
    xs = t.column(by).to_pylist()
    out_col = f"{agg_col}_{agg}"
    if out_col not in t.schema.names:
        raise KeyError(
            f"line_plot: expected column {out_col!r} in aggregated "
            f"table; got {t.schema.names}"
        )
    ys = t.column(out_col).to_pylist()
    ax.plot(np.asarray(xs), np.asarray(ys), marker=kwargs.pop("marker", "o"), **kwargs)
    ax.set_xlabel(by)
    ax.set_ylabel(out_col)
    ax.set_title(f"{out_col} by {by}")
    return fig, ax


def scatter(
    df, x: str, y: str,
    *,
    n: int = 10_000,
    bins: tuple[int, int] = (200, 200),
    ax=None,
    cmap: str = "viridis",
    **kwargs,
):
    """Scatter with auto-mode.

    - If df.count() <= n: honest scatter (bounded n, safe).
    - Else: hist2d via imshow (O(pixels), not O(points)).
    Returns (fig, ax).
    """
    plt = _plt()
    if df.count() <= n:
        xs, ys = _sample_pair(df, x, y, n)
        mask = ~(np.isnan(xs) | np.isnan(ys))
        xs, ys = xs[mask], ys[mask]
        if ax is None:
            fig, ax = plt.subplots(figsize=(5, 5))
        else:
            fig = ax.figure
        ax.scatter(
            xs, ys,
            s=kwargs.pop("s", 4),
            alpha=kwargs.pop("alpha", 0.5),
            **kwargs,
        )
        ax.set_xlabel(x)
        ax.set_ylabel(y)
        ax.set_title(f"scatter({x}, {y}, n={len(xs)})")
        return fig, ax
    # Aggregate mode
    return hist2d_plot(df, x, y, bins=bins, ax=ax, cmap=cmap, **kwargs)


def hexbin_plot(
    df, x: str, y: str,
    *,
    gridsize: int = 30,
    n: int = 10_000,
    random: bool = True,
    ax=None,
    cmap: str = "viridis",
    log_scale: bool = True,
    **kwargs,
):
    """Hexbin via sample(n) + plt.hexbin (v0.7.4c, matplotlib native).

    **Sample-based, not aggregate-first**: hexbin aggregation on a
    hexagonal grid is non-trivial (matplotlib does its own binning
    internally via plt.hexbin). We pass sampled (xs, ys), not counts.

    - n=10_000: bounded sample (same pattern as scatter).
    - random=True (default): unbiased. Full O(N) scan — set False for
      fast preview on ordered data (head, may be biased).
    - gridsize: matplotlib hexagon count.
    - log_scale=True: LogNorm for colorbar (typical scatter density).

    Plotly/Seaborn don't have native hexbin — use hist2d_plot instead.
    """
    plt = _plt()
    import matplotlib.colors as mcolors
    if gridsize < 1:
        raise ValueError(f"hexbin_plot: gridsize must be >= 1; got {gridsize}")
    xs, ys = _sample_pair(df, x, y, n, random=random)
    # Drop NaN rows (both x and y must be valid)
    mask = ~(np.isnan(xs) | np.isnan(ys))
    xs = xs[mask]
    ys = ys[mask]
    if ax is None:
        fig, ax = plt.subplots(figsize=(5, 5))
    else:
        fig = ax.figure
    norm = mcolors.LogNorm() if log_scale and len(xs) > 0 else None
    hb = ax.hexbin(
        xs, ys,
        gridsize=gridsize,
        cmap=cmap,
        norm=norm,
        **kwargs,
    )
    fig.colorbar(hb, ax=ax, label="count")
    ax.set_xlabel(x)
    ax.set_ylabel(y)
    ax.set_title(f"hexbin({x}, {y}, gridsize={gridsize}, n={len(xs)})")
    return fig, ax


def feature_importance(
    model,
    *,
    importance_type: str = "gain",
    top_k: int | None = None,
    ax=None,
    **kwargs,
):
    """GBDT feature importance (gain or split count).

    - importance_type='gain' (default): sum of split gains per feature
      (XGBoost-style). Values are raw gain sums (varies by tree scale).
    - importance_type='split': number of times feature used in a split
      (v0.7.4a behavior).

    Returns (fig, ax) or (fig, ax) with title indicating constant model.
    """
    plt = _plt()
    from cadw.ml.gbdt import compute_feature_importance
    importance = compute_feature_importance(
        model, importance_type=importance_type, top_k=top_k,
    )
    if sum(importance.values()) == 0:
        if ax is not None:
            ax.set_title(
                f"feature_importance ({importance_type}) — no splits"
            )
            return ax.figure, ax
        fig, ax = plt.subplots(figsize=(5, 3))
        ax.set_title(
            f"feature_importance ({importance_type}) — no splits"
        )
        return fig, ax
    names = [n for n, _ in importance.items()]
    values = [v for _, v in importance.items()]
    if ax is None:
        fig, ax = plt.subplots(figsize=(5, max(3, 0.3 * len(importance))))
    else:
        fig = ax.figure
    ax.barh(names, values, **kwargs)
    ax.set_xlabel(importance_type)
    ax.set_title(f"feature importance ({importance_type})")
    return fig, ax

def bar_plot(df, category_col: str, value_col: str | None = None, agg: str = "count", *, top_n: int = 25, ax=None, **kwargs):
    """Categorical bar chart via streaming bar_agg. Returns CadwFigure (fig, ax)."""
    from cadw.viz._jupyter import CadwFigure
    plt = _plt()
    labels, vals = _aggregate.bar_agg(df, category_col, value_col=value_col, agg=agg, top_n=top_n)
    if ax is None:
        fig, ax = plt.subplots(figsize=(7, 3.5))
    else:
        fig = ax.figure
    ax.bar(range(len(labels)), vals, color=kwargs.pop("color", "steelblue"), **kwargs)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=35, ha="right")
    ax.set_xlabel(category_col)
    ax.set_ylabel(f"{agg}({value_col})" if value_col else "count")
    ax.set_title(f"bar({category_col}, agg={agg})")
    return CadwFigure(backend="matplotlib", fig=fig, ax=ax)

def corr_plot(df, columns=None, *, ax=None, **kwargs):
    """Correlation heatmap via single-pass O(d^2) corr_matrix. Returns CadwFigure (fig, ax)."""
    from cadw.viz._jupyter import CadwFigure
    plt = _plt()
    cols, mat = _aggregate.corr_matrix(df, columns=columns)
    if ax is None:
        fig, ax = plt.subplots(figsize=(6, 5))
    else:
        fig = ax.figure
    im = ax.imshow(mat, cmap=kwargs.pop("cmap", "coolwarm"), vmin=-1.0, vmax=1.0, **kwargs)
    fig.colorbar(im, ax=ax)
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels(cols, rotation=45, ha="right")
    ax.set_yticks(range(len(cols)))
    ax.set_yticklabels(cols)
    ax.set_title("Correlation Matrix")
    return CadwFigure(backend="matplotlib", fig=fig, ax=ax)

def residuals_plot(df, y_true_col: str, y_pred_col: str, *, n_sample: int = 5000, ax=None, **kwargs):
    """Regression residuals diagnostic scatter (y_true - y_pred vs y_pred). Returns CadwFigure (fig, ax)."""
    from cadw.viz._jupyter import CadwFigure
    plt = _plt()
    yp, res, stats = _aggregate.residuals_agg(df, y_true_col, y_pred_col, n_sample=n_sample)
    if ax is None:
        fig, ax = plt.subplots(figsize=(6.5, 3.8))
    else:
        fig = ax.figure
    ax.scatter(yp, res, s=kwargs.pop("s", 8), alpha=kwargs.pop("alpha", 0.5), **kwargs)
    ax.axhline(0.0, color="crimson", linestyle="--", linewidth=1.0)
    ax.set_xlabel(y_pred_col)
    ax.set_ylabel(f"{y_true_col} - {y_pred_col}")
    ax.set_title(f"Residuals (RMSE={stats['rmse']:.4g}, MAE={stats['mae']:.4g})")
    return CadwFigure(backend="matplotlib", fig=fig, ax=ax)

def roc_plot(df, y_true_col: str, y_score_col: str, *, bins: int = 200, ax=None, **kwargs):
    """ROC curve with exact AUC via streaming O(bins) aggregation."""
    from cadw.viz._base import BasePlotBuilder
    builder = BasePlotBuilder()
    meta = builder.pop_common_kwargs(kwargs, default_title="ROC Curve", default_xlabel="False Positive Rate", default_ylabel="True Positive Rate")
    res = _aggregate.roc_pr_agg(df, y_true_col, y_score_col, bins=bins)
    plt = _plt()
    if ax is None:
        fig, ax = plt.subplots(figsize=meta["figsize"])
    else:
        fig = ax.figure
    ax.plot(res["fpr"], res["tpr"], color=meta["color"], linewidth=2.0, label=f"ROC (AUC = {res['roc_auc']:.4f})", **kwargs)
    ax.plot([0.0, 1.0], [0.0, 1.0], linestyle="--", color=builder.theme.muted, linewidth=1.0, label="Random")
    ax.legend(loc="lower right")
    return builder.style_matplotlib(fig, ax, title=f"{meta['title']} (AUC={res['roc_auc']:.4f})", xlabel=meta["xlabel"], ylabel=meta["ylabel"])

def pr_plot(df, y_true_col: str, y_score_col: str, *, bins: int = 200, ax=None, **kwargs):
    """Precision-Recall curve with PR-AUC via streaming O(bins) aggregation."""
    from cadw.viz._base import BasePlotBuilder
    builder = BasePlotBuilder()
    meta = builder.pop_common_kwargs(kwargs, default_title="Precision-Recall Curve", default_xlabel="Recall", default_ylabel="Precision")
    res = _aggregate.roc_pr_agg(df, y_true_col, y_score_col, bins=bins)
    plt = _plt()
    if ax is None:
        fig, ax = plt.subplots(figsize=meta["figsize"])
    else:
        fig = ax.figure
    ax.plot(res["recall"], res["precision"], color=builder.theme.secondary, linewidth=2.0, label=f"PR (AUC = {res['pr_auc']:.4f})", **kwargs)
    ax.axhline(float(res["pos_rate"]), linestyle="--", color=builder.theme.muted, linewidth=1.0, label=f"Baseline ({res['pos_rate']:.3f})")
    ax.legend(loc="lower left")
    return builder.style_matplotlib(fig, ax, title=f"{meta['title']} (PR-AUC={res['pr_auc']:.4f})", xlabel=meta["xlabel"], ylabel=meta["ylabel"])

def calibration_plot(df, y_true_col: str, y_prob_col: str, *, bins: int = 10, ax=None, **kwargs):
    """Reliability calibration curve + ECE via streaming O(bins) aggregation."""
    from cadw.viz._base import BasePlotBuilder
    builder = BasePlotBuilder()
    meta = builder.pop_common_kwargs(kwargs, default_title="Calibration Curve", default_xlabel="Mean Predicted Probability", default_ylabel="Fraction of Positives")
    res = _aggregate.calibration_agg(df, y_true_col, y_prob_col, bins=bins)
    plt = _plt()
    if ax is None:
        fig, ax = plt.subplots(figsize=meta["figsize"])
    else:
        fig = ax.figure
    ax.plot([0.0, 1.0], [0.0, 1.0], linestyle="--", color=builder.theme.muted, linewidth=1.0, label="Perfectly calibrated")
    ax.plot(res["mean_pred"], res["frac_pos"], marker="o", color=meta["color"], linewidth=2.0, label=f"Model (ECE = {res['ece']:.4f})", **kwargs)
    ax.legend(loc="upper left")
    return builder.style_matplotlib(fig, ax, title=f"{meta['title']} (ECE={res['ece']:.4f})", xlabel=meta["xlabel"], ylabel=meta["ylabel"])

def grouped_box_plot(df, category_col: str, value_col: str, *, top_n: int = 12, ax=None, **kwargs):
    """Grouped boxplot from streaming per-category five-number quantiles."""
    from cadw.viz._base import BasePlotBuilder
    builder = BasePlotBuilder()
    meta = builder.pop_common_kwargs(kwargs, default_title=f"{value_col} by {category_col}", default_xlabel=category_col, default_ylabel=value_col)
    groups = _aggregate.grouped_box_agg(df, category_col, value_col, top_n=top_n)
    plt = _plt()
    if ax is None:
        fig, ax = plt.subplots(figsize=meta["figsize"])
    else:
        fig = ax.figure
    bxp_stats = [{"label": g["label"], "whislo": g["min"], "q1": g["q1"], "med": g["median"], "q3": g["q3"], "whishi": g["max"], "fliers": []} for g in groups]
    ax.bxp(bxp_stats, showfliers=False)
    ax.tick_params(axis="x", rotation=30)
    return builder.style_matplotlib(fig, ax, title=meta["title"], xlabel=meta["xlabel"], ylabel=meta["ylabel"])
