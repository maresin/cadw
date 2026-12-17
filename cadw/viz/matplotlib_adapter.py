"""Matplotlib adapter for CADW (unified BasePlotBuilder, dict column aliases, CadwFigure)."""
from __future__ import annotations

from typing import Any, Optional, Sequence

import numpy as np

from cadw.viz import _preprocessors as prep
from cadw.viz._base import BasePlotBuilder
from cadw.viz._jupyter import CadwFigure
from cadw.viz._lazy import lazy_plt
from cadw.viz._theme import resolve_col_and_label

def _ensure_ax(ax, figsize):
    plt = lazy_plt("cadw.viz.matplotlib_adapter")
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure
    return fig, ax

def hist_plot(df, column: Any, bins: int = 50, *, ax=None, **kwargs) -> CadwFigure:
    col, col_lbl = resolve_col_and_label(column)
    builder = BasePlotBuilder()
    meta = builder.pop_common_kwargs(kwargs, default_title=f"Distribution: {col_lbl}", default_xlabel=col_lbl, default_ylabel="Count")
    counts, edges = prep.prepare_hist(df, col, bins=bins)
    fig, ax = _ensure_ax(ax, meta["figsize"])
    widths = np.diff(edges)
    ax.bar(edges[:-1], counts, width=widths, align="edge", color=meta["color"], edgecolor="none", linewidth=0, **kwargs)
    return builder.style_matplotlib(fig, ax, title=meta["title"], xlabel=meta["xlabel"], ylabel=meta["ylabel"])

def hist2d_plot(df, x: Any, y: Any, bins: int | tuple[int, int] = 40, *, ax=None, **kwargs) -> CadwFigure:
    xc, xl = resolve_col_and_label(x)
    yc, yl = resolve_col_and_label(y)
    builder = BasePlotBuilder()
    meta = builder.pop_common_kwargs(kwargs, default_title=f"{yl} vs {xl}", default_xlabel=xl, default_ylabel=yl)
    b_tup = (int(bins), int(bins)) if isinstance(bins, int) else (int(bins[0]), int(bins[1]))
    H, xe, ye = prep.prepare_hist2d(df, xc, yc, bins=b_tup)
    fig, ax = _ensure_ax(ax, meta["figsize"])
    mesh = ax.imshow(H.T, origin="lower", aspect="auto", extent=(float(xe[0]), float(xe[-1]), float(ye[0]), float(ye[-1])), cmap=kwargs.pop("cmap", builder.theme.mpl_sequential_cmap()), **kwargs)
    builder.style_colorbar(fig.colorbar(mesh, ax=ax))
    return builder.style_matplotlib(fig, ax, title=meta["title"], xlabel=meta["xlabel"], ylabel=meta["ylabel"], grid=False)

def line_plot(
    df,
    by: Any,
    agg_col: Any,
    agg: str = "mean",
    max_points: int | None = 150,
    *,
    group_col: Optional[str] = None,
    ax=None,
    **kwargs,
) -> CadwFigure:
    bc, bl = resolve_col_and_label(by)
    ac, al = resolve_col_and_label(agg_col)
    builder = BasePlotBuilder()
    meta = builder.pop_common_kwargs(kwargs, default_title=f"{agg.capitalize()}({al}) over {bl}", default_xlabel=bl, default_ylabel=al)
    fig, ax = _ensure_ax(ax, meta["figsize"])
    if group_col is not None:
        seen_g: set[str] = set()
        for b in df.select([group_col])._iter_filtered_batches():
            for v in b.column(group_col).to_pylist():
                if v is not None:
                    seen_g.add(str(v))
        g_vals = sorted(seen_g)
        for idx, gv in enumerate(g_vals):
            sub_df = df[df[group_col] == gv]
            xs, ys = prep.prepare_line(sub_df, bc, ac, agg=agg, max_points=max_points)
            col = builder.theme.palette[idx % len(builder.theme.palette)]
            ax.plot(xs, ys, color=col, linewidth=builder.theme.line_width, label=gv, **kwargs)
    else:
        xs, ys = prep.prepare_line(df, bc, ac, agg=agg, max_points=max_points)
        ax.plot(xs, ys, color=meta["color"], linewidth=builder.theme.line_width, **kwargs)
    return builder.style_matplotlib(fig, ax, title=meta["title"], xlabel=meta["xlabel"], ylabel=meta["ylabel"])

def box_plot(df, columns: Any = None, *, ax=None, **kwargs) -> CadwFigure:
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
    fig, ax = _ensure_ax(ax, meta["figsize"])
    bxp_stats = [
        {"label": aliases.get(s["col"], s["col"]), "whislo": s["min"], "q1": s["q1"], "med": s["median"], "q3": s["q3"], "whishi": s["max"], "fliers": []}
        for s in stats
    ]
    from matplotlib.colors import to_rgba
    bxp_artists = ax.bxp(
        bxp_stats,
        showfliers=False,
        patch_artist=True,
        widths=0.52,
        whiskerprops={"color": builder.theme.subtext_color, "linewidth": 1.1},
        capprops={"color": builder.theme.subtext_color, "linewidth": 1.1},
    )
    pal = builder.theme.palette
    for idx_b, patch in enumerate(bxp_artists["boxes"]):
        g_col = pal[idx_b % len(pal)]
        patch.set_facecolor(to_rgba(g_col, alpha=0.28))
        patch.set_edgecolor(g_col)
        patch.set_linewidth(1.5)
    for idx_m, med in enumerate(bxp_artists["medians"]):
        g_col = pal[idx_m % len(pal)]
        med.set_color(g_col)
        med.set_linestyle("--")
        med.set_linewidth(2.0)
    return builder.style_matplotlib(fig, ax, title=meta["title"], xlabel=meta["xlabel"], ylabel=meta["ylabel"])

def grouped_box_plot(df, category_col: Any, value_col: Any, *, top_n: int = 12, ax=None, **kwargs) -> CadwFigure:
    cc, cl = resolve_col_and_label(category_col)
    vc, vl = resolve_col_and_label(value_col)
    builder = BasePlotBuilder()
    meta = builder.pop_common_kwargs(kwargs, default_title=f"{vl} by {cl}", default_xlabel=cl, default_ylabel=vl)
    groups = prep.prepare_grouped_box(df, cc, vc, top_n=top_n)
    fig, ax = _ensure_ax(ax, meta["figsize"])
    bxp_stats = [
        {"label": g["label"], "whislo": g["min"], "q1": g["q1"], "med": g["median"], "q3": g["q3"], "whishi": g["max"], "fliers": []}
        for g in groups
    ]
    from matplotlib.colors import to_rgba
    bxp_artists = ax.bxp(
        bxp_stats,
        showfliers=False,
        patch_artist=True,
        widths=0.52,
        whiskerprops={"color": builder.theme.subtext_color, "linewidth": 1.1},
        capprops={"color": builder.theme.subtext_color, "linewidth": 1.1},
    )
    pal = builder.theme.palette
    for idx_b, patch in enumerate(bxp_artists["boxes"]):
        g_col = pal[idx_b % len(pal)]
        patch.set_facecolor(to_rgba(g_col, alpha=0.28))
        patch.set_edgecolor(g_col)
        patch.set_linewidth(1.5)
    for idx_m, med in enumerate(bxp_artists["medians"]):
        g_col = pal[idx_m % len(pal)]
        med.set_color(g_col)
        med.set_linestyle("--")
        med.set_linewidth(2.0)
    return builder.style_matplotlib(fig, ax, title=meta["title"], xlabel=meta["xlabel"], ylabel=meta["ylabel"])

def bar_plot(
    df,
    category_col: Any,
    value_col: Any = None,
    agg: str = "count",
    *,
    top_n: int | str = "auto",
    other_label: Optional[str] = "Other",
    ax=None,
    **kwargs,
) -> CadwFigure:
    from cadw.viz._base import compute_auto_top_n
    cc, cl = resolve_col_and_label(category_col)
    vc, vl = resolve_col_and_label(value_col) if value_col is not None else (None, "Count")
    builder = BasePlotBuilder()
    meta = builder.pop_common_kwargs(kwargs, default_title=f"{agg.capitalize()} by {cl}", default_xlabel=cl, default_ylabel=vl)
    eff_top_n = compute_auto_top_n(meta["figsize"], builder.theme.tick_size) if top_n == "auto" else int(top_n)
    labels, vals = prep.prepare_bar(df, cc, value_col=vc, agg=agg, top_n=eff_top_n, other_label=other_label)
    fig, ax = _ensure_ax(ax, meta["figsize"])
    bar_colors = meta["color"]
    if bar_colors == "palette":
        pal = builder.theme.palette
        bar_colors = [pal[i % len(pal)] for i in range(len(labels))]
    ax.bar(labels, vals, color=bar_colors, width=builder.theme.bar_width, **kwargs)
    return builder.style_matplotlib(fig, ax, title=meta["title"], xlabel=meta["xlabel"], ylabel=meta["ylabel"])

def corr_plot(df, columns: Any = None, *, ax=None, **kwargs) -> CadwFigure:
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
    fig, ax = _ensure_ax(ax, meta["figsize"])
    im = ax.imshow(mat, vmin=-1.0, vmax=1.0, cmap=kwargs.pop("cmap", builder.theme.mpl_diverging_cmap()), **kwargs)
    builder.style_colorbar(fig.colorbar(im, ax=ax))
    ax.set_xticks(range(len(disp_cols)))
    ax.set_xticklabels(disp_cols, rotation=30, ha="right")
    ax.set_yticks(range(len(disp_cols)))
    ax.set_yticklabels(disp_cols)
    return builder.style_matplotlib(fig, ax, title=meta["title"], grid=False)

def scatter_plot(df, x: Any, y: Any, n: int = 5000, *, ax=None, **kwargs) -> CadwFigure:
    bins = kwargs.pop("bins", None)
    if df.count() > int(n):
        return hist2d_plot(df, x, y, bins=(bins if bins is not None else 50), ax=ax, **kwargs)
    xc, xl = resolve_col_and_label(x)
    yc, yl = resolve_col_and_label(y)
    builder = BasePlotBuilder()
    meta = builder.pop_common_kwargs(kwargs, default_title=f"{yl} vs {xl}", default_xlabel=xl, default_ylabel=yl)
    smp = prep.prepare_sample(df.select([xc, yc]), n=n, random=False)
    xs: list[float] = []
    ys: list[float] = []
    for b in smp._iter_filtered_batches():
        for vx, vy in zip(b.column(xc).to_pylist(), b.column(yc).to_pylist()):
            if vx is not None and vy is not None:
                xs.append(float(vx))
                ys.append(float(vy))
    fig, ax = _ensure_ax(ax, meta["figsize"])
    kwargs.setdefault("alpha", 0.55)
    kwargs.setdefault("s", 16)
    ax.scatter(xs, ys, color=meta["color"], **kwargs)
    return builder.style_matplotlib(fig, ax, title=meta["title"], xlabel=meta["xlabel"], ylabel=meta["ylabel"])

def hexbin_plot(df, x: Any, y: Any, gridsize: int = 30, n: int = 20000, *, ax=None, **kwargs) -> CadwFigure:
    if int(gridsize) < 1:
        raise ValueError(f"hexbin: gridsize must be >= 1, got {gridsize}")
    random = bool(kwargs.pop("random", False))
    xc, xl = resolve_col_and_label(x)
    yc, yl = resolve_col_and_label(y)
    builder = BasePlotBuilder()
    meta = builder.pop_common_kwargs(kwargs, default_title=f"{yl} vs {xl} (Hexbin)", default_xlabel=xl, default_ylabel=yl)
    smp = prep.prepare_sample(df.select([xc, yc]), n=n, random=random)
    xs: list[float] = []
    ys: list[float] = []
    for b in smp._iter_filtered_batches():
        for vx, vy in zip(b.column(xc).to_pylist(), b.column(yc).to_pylist()):
            if vx is not None and vy is not None:
                xs.append(float(vx))
                ys.append(float(vy))
    fig, ax = _ensure_ax(ax, meta["figsize"])
    hb = ax.hexbin(xs, ys, gridsize=gridsize, cmap=kwargs.pop("cmap", builder.theme.mpl_sequential_cmap()), mincnt=1, **kwargs)
    builder.style_colorbar(fig.colorbar(hb, ax=ax))
    t_hex = meta["title"] if "(Hexbin)" not in meta["title"] else f"{yl} vs {xl} (Hexbin, n={len(xs)})"
    return builder.style_matplotlib(fig, ax, title=t_hex, xlabel=meta["xlabel"], ylabel=meta["ylabel"], grid=False)

def residuals_plot(df, y_true_col: Any, y_pred_col: Any, *, n_sample: int = 5000, ax=None, **kwargs) -> CadwFigure:
    tc, tl = resolve_col_and_label(y_true_col)
    pc, pl = resolve_col_and_label(y_pred_col)
    builder = BasePlotBuilder()
    meta = builder.pop_common_kwargs(kwargs, default_title="Residuals Diagnostic", default_xlabel=pl, default_ylabel=f"{tl} - {pl}")
    yp, res, stats = prep.prepare_residuals(df, tc, pc, n_sample=n_sample)
    fig, ax = _ensure_ax(ax, meta["figsize"])
    ax.scatter(yp, res, alpha=0.45, s=14, color=meta["color"], **kwargs)
    ax.axhline(0.0, color=builder.theme.danger, linestyle="--", linewidth=1.2)
    full_t = f"{meta['title']} (RMSE={stats['rmse']:.4g}, MAE={stats['mae']:.4g})"
    return builder.style_matplotlib(fig, ax, title=full_t, xlabel=meta["xlabel"], ylabel=meta["ylabel"])

def roc_plot(df, y_true_col: Any, y_score_col: Any, *, bins: int = 200, ax=None, **kwargs) -> CadwFigure:
    tc, _ = resolve_col_and_label(y_true_col)
    sc, _ = resolve_col_and_label(y_score_col)
    builder = BasePlotBuilder()
    meta = builder.pop_common_kwargs(kwargs, default_title="ROC Curve", default_xlabel="False Positive Rate", default_ylabel="True Positive Rate")
    res = prep.prepare_roc_pr(df, tc, sc, bins=bins)
    fig, ax = _ensure_ax(ax, meta["figsize"])
    ax.plot(res["fpr"], res["tpr"], color=meta["color"], linewidth=builder.theme.line_width, label=f"ROC (AUC = {res['roc_auc']:.4f})")
    ax.plot([0.0, 1.0], [0.0, 1.0], linestyle="--", color=builder.theme.muted, linewidth=1.0, label="Random")
    ax.legend(loc="lower right")
    return builder.style_matplotlib(fig, ax, title=f"{meta['title']} (AUC={res['roc_auc']:.4f})", xlabel=meta["xlabel"], ylabel=meta["ylabel"])

def pr_plot(df, y_true_col: Any, y_score_col: Any, *, bins: int = 200, ax=None, **kwargs) -> CadwFigure:
    tc, _ = resolve_col_and_label(y_true_col)
    sc, _ = resolve_col_and_label(y_score_col)
    builder = BasePlotBuilder()
    meta = builder.pop_common_kwargs(kwargs, default_title="Precision-Recall Curve", default_xlabel="Recall", default_ylabel="Precision")
    res = prep.prepare_roc_pr(df, tc, sc, bins=bins)
    fig, ax = _ensure_ax(ax, meta["figsize"])
    ax.plot(res["recall"], res["precision"], color=builder.theme.secondary, linewidth=builder.theme.line_width, label=f"PR (AUC = {res['pr_auc']:.4f})")
    ax.axhline(float(res["pos_rate"]), linestyle="--", color=builder.theme.muted, linewidth=1.0, label=f"Baseline ({float(res['pos_rate']):.3f})")
    ax.legend(loc="best")
    return builder.style_matplotlib(fig, ax, title=f"{meta['title']} (PR-AUC={res['pr_auc']:.4f})", xlabel=meta["xlabel"], ylabel=meta["ylabel"])

def calibration_plot(df, y_true_col: Any, y_prob_col: Any, *, bins: int = 10, ax=None, **kwargs) -> CadwFigure:
    tc, _ = resolve_col_and_label(y_true_col)
    pc, _ = resolve_col_and_label(y_prob_col)
    builder = BasePlotBuilder()
    meta = builder.pop_common_kwargs(kwargs, default_title="Calibration Curve", default_xlabel="Mean Predicted Probability", default_ylabel="Fraction of Positives")
    res = prep.prepare_calibration(df, tc, pc, bins=bins)
    fig, ax = _ensure_ax(ax, meta["figsize"])
    ax.plot(res["mean_pred"], res["frac_pos"], marker="o", color=meta["color"], linewidth=builder.theme.line_width, label=f"Model (ECE = {res['ece']:.4f})")
    ax.plot([0.0, 1.0], [0.0, 1.0], linestyle="--", color=builder.theme.muted, linewidth=1.0, label="Perfect")
    ax.legend(loc="upper left")
    return builder.style_matplotlib(fig, ax, title=f"{meta['title']} (ECE={res['ece']:.4f})", xlabel=meta["xlabel"], ylabel=meta["ylabel"])

def _extract_fi_pairs(
    names_or_model: Any,
    values: Optional[Sequence[float]],
    *,
    importance_type: str = "gain",
    top_k: Optional[int] = None,
) -> list[tuple[str, float]]:
    if values is not None:
        return list(zip([str(n) for n in names_or_model], [float(v) for v in values]))
    from cadw.ml.gbdt import compute_feature_importance
    imp_dict = compute_feature_importance(names_or_model, importance_type=importance_type, top_k=top_k)
    return [(str(k), float(v)) for k, v in imp_dict.items()]

def feature_importance_plot(
    names_or_model: Any,
    values: Optional[Sequence[float]] = None,
    *,
    importance_type: str = "gain",
    top_k: Optional[int] = None,
    top_n: int = 20,
    ax=None,
    **kwargs,
) -> CadwFigure:
    builder = BasePlotBuilder()
    meta = builder.pop_common_kwargs(kwargs, default_title=f"Feature Importance ({importance_type})", default_xlabel="Importance")
    limit = top_k if top_k is not None else top_n
    pairs = sorted(
        _extract_fi_pairs(names_or_model, values, importance_type=importance_type, top_k=limit),
        key=lambda kv: abs(kv[1]),
        reverse=True,
    )[:limit]
    pairs = list(reversed(pairs))
    fig, ax = _ensure_ax(ax, meta["figsize"])
    ax.barh([p[0] for p in pairs], [p[1] for p in pairs], color=meta["color"], height=builder.theme.bar_width, **kwargs)
    return builder.style_matplotlib(fig, ax, title=meta["title"], xlabel=meta["xlabel"], grid_axis="x")

hist = hist_plot
hist2d = hist2d_plot
line = line_plot
box = box_plot
grouped_box = grouped_box_plot
bar = bar_plot
corr = corr_plot
scatter = scatter_plot
hexbin = hexbin_plot
residuals = residuals_plot
roc = roc_plot
pr = pr_plot
calibration = calibration_plot
feature_importance = feature_importance_plot
