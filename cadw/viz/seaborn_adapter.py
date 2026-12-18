"""Theme-aware Seaborn adapter & universal passthrough for CADW DataFrames."""
from __future__ import annotations

import os
os.environ.setdefault("MPLBACKEND", "Agg")

from typing import Any, Optional
import numpy as np

from cadw.viz import _aggregate
from cadw.viz import _preprocessors as prep
from cadw.viz._base import BasePlotBuilder
from cadw.viz._theme import resolve_col_and_label
from cadw.viz._jupyter import CadwFigure
from cadw.viz._lazy import lazy_plt


def _sns():
    try:
        import seaborn as sns  # type: ignore[import-untyped]
    except ImportError as e:
        raise ImportError("seaborn is required; install with: uv add seaborn") from e
    return sns


def _plt():
    return lazy_plt("cadw.viz.seaborn_adapter")


def _sample_to_pandas(df, cols: list[str], n: int = 2000):
    import pandas as pd
    unique_cols = list(dict.fromkeys(c for c in cols if c in df.columns))
    if not unique_cols:
        return pd.DataFrame()
    smp = _aggregate.sample(df.select(unique_cols), n=n)
    parts: dict[str, list[np.ndarray]] = {}
    for b in smp._iter_filtered_batches():
        for c in unique_cols:
            arr = b.column(c).to_numpy(zero_copy_only=False)
            parts.setdefault(c, []).append(arr)
    if not parts:
        return pd.DataFrame({c: [] for c in unique_cols})
    return pd.DataFrame({c: np.concatenate(parts[c]) for c in unique_cols if c in parts})


def hist_plot(df, column: Any, bins: int = 50, *, ax=None, **kwargs) -> CadwFigure:
    sns = _sns()
    plt = _plt()
    col, col_lbl = resolve_col_and_label(column)
    builder = BasePlotBuilder()
    meta = builder.pop_common_kwargs(kwargs, default_title=f"Distribution: {col_lbl}", default_xlabel=col_lbl, default_ylabel="Count")
    counts, edges = _aggregate.hist(df, col, bins=bins)
    fig, ax = plt.subplots(figsize=meta["figsize"]) if ax is None else (ax.figure, ax)
    xs = np.round(0.5 * (edges[:-1] + edges[1:]), 4)
    sns.barplot(x=xs, y=counts, ax=ax, color=meta["color"], edgecolor="none", **kwargs)
    return builder.style_matplotlib(fig, ax, title=meta["title"], xlabel=meta["xlabel"], ylabel=meta["ylabel"])


def bar_plot(df, category_col: Any, value_col: Any = None, agg: str = "count", *, top_n: int | str = "auto", other_label: Optional[str] = "Other", ax=None, **kwargs) -> CadwFigure:
    sns = _sns()
    plt = _plt()
    from cadw.viz._base import compute_auto_top_n
    cc, cl = resolve_col_and_label(category_col)
    vc, vl = resolve_col_and_label(value_col) if value_col is not None else (None, "Count")
    builder = BasePlotBuilder()
    meta = builder.pop_common_kwargs(kwargs, default_title=f"{agg.capitalize()} by {cl}", default_xlabel=cl, default_ylabel=vl)
    eff_top_n = compute_auto_top_n(meta["figsize"], builder.theme.tick_size) if top_n == "auto" else int(top_n)
    labels, vals = prep.prepare_bar(df, cc, value_col=vc, agg=agg, top_n=eff_top_n, other_label=other_label)
    fig, ax = plt.subplots(figsize=meta["figsize"]) if ax is None else (ax.figure, ax)
    bar_c = meta["color"]
    if bar_c == "palette":
        pal = [builder.theme.palette[i % len(builder.theme.palette)] for i in range(len(labels))]
        sns.barplot(x=labels, y=vals, hue=labels, palette=pal, legend=False, ax=ax, edgecolor="none", **kwargs)
    else:
        sns.barplot(x=labels, y=vals, color=bar_c, ax=ax, edgecolor="none", **kwargs)
    return builder.style_matplotlib(fig, ax, title=meta["title"], xlabel=meta["xlabel"], ylabel=meta["ylabel"])


def heatmap_plot(df, x: Any, y: Any, bins: tuple[int, int] = (40, 40), *, ax=None, **kwargs) -> CadwFigure:
    sns = _sns()
    plt = _plt()
    xc, xl = resolve_col_and_label(x)
    yc, yl = resolve_col_and_label(y)
    builder = BasePlotBuilder()
    meta = builder.pop_common_kwargs(kwargs, default_title=f"2D Density: {yl} vs {xl}", default_xlabel=xl, default_ylabel=yl)
    counts, _, _ = _aggregate.hist2d(df, xc, yc, bins=bins)
    fig, ax = plt.subplots(figsize=meta["figsize"]) if ax is None else (ax.figure, ax)
    cmap = kwargs.pop("cmap", builder.theme.mpl_density_cmap())
    cbar_kws = {"label": "Count"}
    cbar_kws.update(kwargs.pop("cbar_kws", {}))
    hm = sns.heatmap(counts.T, ax=ax, cmap=cmap, cbar_kws=cbar_kws, xticklabels=False, yticklabels=False, **kwargs)
    ax.invert_yaxis()
    if hm.collections and getattr(hm.collections[0], "colorbar", None) is not None:
        builder.style_colorbar(hm.collections[0].colorbar, label=str(cbar_kws.get("label", "Count")))
    return builder.style_matplotlib(fig, ax, title=meta["title"], xlabel=meta["xlabel"], ylabel=meta["ylabel"], grid=False)


def corr_plot(df, columns: Any = None, *, annot: bool = True, ax=None, **kwargs) -> CadwFigure:
    sns = _sns()
    plt = _plt()
    aliases: dict[str, str] = {}
    cols: Optional[list[str]] = None
    if isinstance(columns, dict):
        cols = list(columns.keys())
        aliases = {str(k): str(v) for k, v in columns.items()}
    elif columns is not None:
        cols = [columns] if isinstance(columns, str) else list(columns)
    builder = BasePlotBuilder()
    meta = builder.pop_common_kwargs(kwargs, default_title="Correlation Matrix")
    used_cols, mat = prep.prepare_corr(df, columns=cols)
    disp_names = [aliases.get(c, c) for c in used_cols]
    fig, ax = plt.subplots(figsize=meta["figsize"]) if ax is None else (ax.figure, ax)
    hm = sns.heatmap(
        mat, ax=ax, vmin=-1.0, vmax=1.0, center=0.0,
        cmap=kwargs.pop("cmap", builder.theme.mpl_diverging_cmap()),
        annot=annot, fmt=".2f", annot_kws={"size": max(7, builder.theme.tick_size - 1)},
        xticklabels=disp_names, yticklabels=disp_names, cbar_kws={"label": "Pearson r"}, **kwargs,
    )
    if hm.collections and getattr(hm.collections[0], "colorbar", None) is not None:
        builder.style_colorbar(hm.collections[0].colorbar, label="Pearson r")
    return builder.style_matplotlib(fig, ax, title=meta["title"], grid=False)


def line_plot(df, by: Any, agg_col: Any, agg: str = "mean", max_points: int | None = 150, *, ax=None, **kwargs) -> CadwFigure:
    sns = _sns()
    plt = _plt()
    import pandas as pd
    bc, bl = resolve_col_and_label(by)
    ac, al = resolve_col_and_label(agg_col)
    builder = BasePlotBuilder()
    meta = builder.pop_common_kwargs(kwargs, default_title=f"{agg.capitalize()}({al}) over {bl}", default_xlabel=bl, default_ylabel=al)
    xs, ys = prep.prepare_line(df, bc, ac, agg=agg, max_points=max_points)
    pdf = pd.DataFrame({bl: xs, al: ys})
    fig, ax = plt.subplots(figsize=meta["figsize"]) if ax is None else (ax.figure, ax)
    sns.lineplot(data=pdf, x=bl, y=al, color=meta["color"], linewidth=builder.theme.line_width, ax=ax, **kwargs)
    return builder.style_matplotlib(fig, ax, title=meta["title"], xlabel=meta["xlabel"], ylabel=meta["ylabel"])


def box_plot(df, column: Any, *, n: int = 2000, ax=None, **kwargs) -> CadwFigure:
    sns = _sns()
    plt = _plt()
    col, col_lbl = resolve_col_and_label(column)
    builder = BasePlotBuilder()
    meta = builder.pop_common_kwargs(kwargs, default_title=f"Distribution: {col_lbl}", default_ylabel=col_lbl)
    pdf = _sample_to_pandas(df, [col], n=n)
    fig, ax = plt.subplots(figsize=meta["figsize"]) if ax is None else (ax.figure, ax)
    sns.boxplot(
        data=pdf, y=col, color=meta["color"], width=0.45,
        boxprops={"alpha": 0.35, "edgecolor": meta["color"], "linewidth": 1.4},
        medianprops={"color": meta["color"], "linestyle": "--", "linewidth": 2.0},
        whiskerprops={"color": builder.theme.subtext_color, "linewidth": 1.1},
        capprops={"color": builder.theme.subtext_color, "linewidth": 1.1},
        flierprops={"marker": "o", "markersize": 3.5, "markerfacecolor": meta["color"], "markeredgecolor": "none", "alpha": 0.55},
        ax=ax, **kwargs,
    )
    return builder.style_matplotlib(fig, ax, title=meta["title"], xlabel=meta["xlabel"], ylabel=meta["ylabel"])


def grouped_box_plot(df, category_col: Any, value_col: Any, *, n: int = 3000, ax=None, **kwargs) -> CadwFigure:
    sns = _sns()
    plt = _plt()
    cc, cl = resolve_col_and_label(category_col)
    vc, vl = resolve_col_and_label(value_col)
    builder = BasePlotBuilder()
    meta = builder.pop_common_kwargs(kwargs, default_title=f"{vl} by {cl}", default_xlabel=cl, default_ylabel=vl)
    pdf = _sample_to_pandas(df, [cc, vc], n=n).dropna()
    fig, ax = plt.subplots(figsize=meta["figsize"]) if ax is None else (ax.figure, ax)
    cats = sorted(pdf[cc].astype(str).unique().tolist())
    pal = [builder.theme.palette[i % len(builder.theme.palette)] for i in range(max(1, len(cats)))]
    sns.boxplot(
        data=pdf, x=cc, y=vc, hue=cc, order=cats, palette=pal, legend=False, width=0.52,
        boxprops={"alpha": 0.32, "linewidth": 1.4},
        medianprops={"linestyle": "--", "linewidth": 2.0},
        whiskerprops={"color": builder.theme.subtext_color, "linewidth": 1.1},
        capprops={"color": builder.theme.subtext_color, "linewidth": 1.1},
        flierprops={"marker": "o", "markersize": 3.5, "markeredgecolor": "none", "alpha": 0.55},
        ax=ax, **kwargs,
    )
    return builder.style_matplotlib(fig, ax, title=meta["title"], xlabel=meta["xlabel"], ylabel=meta["ylabel"])


def scatter(df, x: Any, y: Any, *, by: Any = None, n: int = 2000, ax=None, **kwargs) -> CadwFigure:
    sns = _sns()
    plt = _plt()
    xc, xl = resolve_col_and_label(x)
    yc, yl = resolve_col_and_label(y)
    hc, _ = resolve_col_and_label(by) if by is not None else (None, None)
    builder = BasePlotBuilder()
    meta = builder.pop_common_kwargs(kwargs, default_title=f"{yl} vs {xl}", default_xlabel=xl, default_ylabel=yl)
    cols = [xc, yc] + ([hc] if hc is not None else [])
    pdf = _sample_to_pandas(df, cols, n=n).dropna()
    fig, ax = plt.subplots(figsize=meta["figsize"]) if ax is None else (ax.figure, ax)
    sc_kw: dict[str, Any] = {
        "data": pdf, "x": xc, "y": yc, "ax": ax,
        "s": kwargs.pop("s", 16), "alpha": kwargs.pop("alpha", 0.62), "edgecolor": "none",
    }
    if hc is not None:
        n_groups = max(1, int(pdf[hc].nunique()))
        sc_kw["hue"] = hc
        sc_kw["palette"] = [builder.theme.palette[i % len(builder.theme.palette)] for i in range(n_groups)]
    else:
        sc_kw["color"] = meta["color"]
    sc_kw.update(kwargs)
    sns.scatterplot(**sc_kw)
    return builder.style_matplotlib(fig, ax, title=meta["title"], xlabel=meta["xlabel"], ylabel=meta["ylabel"])


def passthrough_seaborn(df, method_name: str, *args: Any, **kwargs: Any) -> CadwFigure:
    """Universal theme-aware passthrough to any seaborn plotting function on OOC sample."""
    sns = _sns()
    plt = _plt()
    fn = getattr(sns, method_name, None)
    if fn is None or not callable(fn):
        raise AttributeError(f"Seaborn accessor has no method {method_name!r}")

    builder = BasePlotBuilder()
    sample_n = int(kwargs.pop("sample_n", 4000))
    meta = builder.pop_common_kwargs(kwargs, default_title=method_name.replace("_", " ").title())
    ax = kwargs.pop("ax", None)

    aliases: dict[str, str] = {}
    resolved_args = list(args)
    for idx, a in enumerate(resolved_args):
        if isinstance(a, dict) and len(a) == 1:
            col, lbl = resolve_col_and_label(a)
            aliases[col] = lbl
            resolved_args[idx] = col

    col_keys = ("x", "y", "hue", "size", "style", "row", "col")
    needed_cols: list[str] = [a for a in resolved_args if isinstance(a, str) and a in df.columns]
    for k in col_keys:
        if k in kwargs and kwargs[k] is not None:
            v = kwargs[k]
            if isinstance(v, dict) and len(v) == 1:
                c, l = resolve_col_and_label(v)
                aliases[c] = l
                kwargs[k] = c
                if c in df.columns:
                    needed_cols.append(c)
            elif isinstance(v, str) and v in df.columns:
                needed_cols.append(v)

    if not needed_cols:
        needed_cols = [c for c in df.columns if df._dataset.schema.field(c).type.id in (2, 3, 4, 5, 6, 7, 8, 9, 11, 12)]

    pdf = _sample_to_pandas(df, needed_cols, n=sample_n)
    if aliases:
        pdf = pdf.rename(columns=aliases)
    resolved_args = [aliases.get(a, a) if isinstance(a, str) else a for a in resolved_args]
    for k in col_keys:
        if k in kwargs and isinstance(kwargs[k], str):
            kwargs[k] = aliases.get(kwargs[k], kwargs[k])

    if "hue" in kwargs and kwargs["hue"] is not None:
        hue_col = kwargs["hue"]
        n_h = max(1, int(pdf[hue_col].nunique())) if hue_col in pdf.columns else len(builder.theme.palette)
        kwargs.setdefault("palette", [builder.theme.palette[i % len(builder.theme.palette)] for i in range(n_h)])
    elif "palette" not in kwargs and "color" not in kwargs and "cmap" not in kwargs:
        if method_name in ("clustermap", "heatmap"):
            kwargs["cmap"] = builder.theme.mpl_density_cmap()
        elif method_name in ("violinplot", "boxenplot", "stripplot", "swarmplot", "barplot", "countplot"):
            x_c = kwargs.get("x")
            if isinstance(x_c, str) and x_c in pdf.columns and pdf[x_c].nunique() <= 12:
                kwargs["hue"] = x_c
                kwargs["legend"] = False
                kwargs["palette"] = [builder.theme.palette[i % len(builder.theme.palette)] for i in range(max(1, int(pdf[x_c].nunique())))]
            else:
                kwargs["color"] = meta["color"]
        else:
            kwargs["color"] = meta["color"]

    grid_funcs = {"jointplot", "pairplot", "clustermap", "lmplot", "catplot", "displot", "relplot"}
    if method_name in grid_funcs:
        if method_name == "clustermap":
            num_pdf = pdf.select_dtypes(include=[np.number]).dropna()
            kwargs.setdefault("figsize", (meta["figsize"][0], meta["figsize"][0] * 0.85))
            g = fn(num_pdf, **kwargs)
        else:
            kwargs.setdefault("height", max(3.6, meta["figsize"][1]))
            g = fn(data=pdf, *resolved_args, **kwargs)
        fig = getattr(g, "fig", getattr(g, "figure", plt.gcf()))
        target_axes = list(getattr(fig, "axes", []))
        for idx_a, sub_ax in enumerate(target_axes):
            if sub_ax.get_label() == "<colorbar>":
                continue
            builder.style_matplotlib(fig, sub_ax, title=(meta["title"] if idx_a == 0 else ""), grid=(method_name != "clustermap"))
        return CadwFigure(backend="matplotlib", fig=fig, ax=(target_axes[0] if target_axes else None))

    fig, ax = plt.subplots(figsize=meta["figsize"]) if ax is None else (ax.figure, ax)
    fn(data=pdf, *resolved_args, ax=ax, **kwargs)
    xl = meta["xlabel"] or (str(kwargs["x"]) if "x" in kwargs and kwargs["x"] is not None else "")
    yl = meta["ylabel"] or (str(kwargs["y"]) if "y" in kwargs and kwargs["y"] is not None else "")
    return builder.style_matplotlib(fig, ax, title=meta["title"], xlabel=xl, ylabel=yl)
