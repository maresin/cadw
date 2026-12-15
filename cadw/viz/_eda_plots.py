"""Distribution and multivariate EDA plots (KDE, Violin, ECDF, Parallel Coordinates)."""
from __future__ import annotations

from typing import Any, Optional, Sequence

import numpy as np
import pyarrow as pa

from cadw.viz import _aggregate
from cadw.viz._base import BasePlotBuilder, register_plot
from cadw.viz._lazy import lazy_plt

def _go():
    import plotly.graph_objects as go
    return go

def _hex_to_rgba(hex_color: str, alpha: float) -> str:
    h = hex_color.lstrip("#")
    if len(h) == 6:
        r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
        return f"rgba({r},{g},{b},{alpha})"
    return hex_color

def kde_agg(
    df,
    column: str,
    *,
    by: Optional[str] = None,
    bw: Optional[float] = None,
    grid_size: int = 128,
    top_n: int = 8,
) -> list[dict[str, Any]]:
    """Streaming Gaussian KDE via fine histogram convolution in O(grid_size) RAM."""
    if column not in df.columns:
        raise KeyError(f"kde: column {column!r} not in df")
    if by is not None and by not in df.columns:
        raise KeyError(f"kde: group column {by!r} not in df")

    g_size = max(32, int(grid_size))
    fine_bins = max(256, g_size * 2)
    groups: list[tuple[str, Any]]
    if by is None:
        groups = [(column, df)]
    else:
        labels, _ = _aggregate.bar_agg(df, by, agg="count", top_n=top_n)
        groups = [(lbl, df[df[by] == lbl]) for lbl in labels]

    curves: list[dict[str, Any]] = []
    for label, sub_df in groups:
        if sub_df.count() == 0:
            continue
        counts, edges = _aggregate.hist(sub_df, column, bins=fine_bins)
        tot = float(np.sum(counts))
        if tot == 0.0:
            continue
        centers = 0.5 * (edges[:-1] + edges[1:])
        probs = counts.astype(np.float64) / tot
        mean_v = float(np.sum(probs * centers))
        std_v = float(np.sqrt(max(1e-12, np.sum(probs * (centers - mean_v) ** 2))))
        h_bw = float(bw) if bw is not None else max(1e-6, 1.06 * std_v * (tot ** -0.2))

        lo, hi = float(edges[0]) - 2.0 * h_bw, float(edges[-1]) + 2.0 * h_bw
        x_grid = np.linspace(lo, hi, g_size)
        diff = (x_grid[:, None] - centers[None, :]) / h_bw
        kern = np.exp(-0.5 * diff * diff) / (np.sqrt(2.0 * np.pi) * h_bw)
        density = kern @ probs
        curves.append({"label": str(label), "x": x_grid, "density": density})
    return curves

def ecdf_agg(
    df,
    column: str,
    *,
    by: Optional[str] = None,
    n_quantiles: int = 100,
    top_n: int = 8,
) -> list[dict[str, Any]]:
    """Streaming ECDF step curve via df.quantile in O(n_quantiles) RAM."""
    if column not in df.columns:
        raise KeyError(f"ecdf: column {column!r} not in df")
    if by is not None and by not in df.columns:
        raise KeyError(f"ecdf: group column {by!r} not in df")

    qs = np.linspace(0.0, 1.0, max(10, int(n_quantiles))).tolist()
    groups: list[tuple[str, Any]]
    if by is None:
        groups = [(column, df)]
    else:
        labels, _ = _aggregate.bar_agg(df, by, agg="count", top_n=top_n)
        groups = [(lbl, df[df[by] == lbl]) for lbl in labels]

    out: list[dict[str, Any]] = []
    for label, sub_df in groups:
        if sub_df.count() == 0:
            continue
        vals = np.asarray(sub_df.quantile(column, qs), dtype=np.float64)
        out.append({"label": str(label), "x": vals, "y": np.asarray(qs, dtype=np.float64)})
    return out

def kde_mpl(df, column: str, *, by: Optional[str] = None, bw: Optional[float] = None, grid_size: int = 128, ax=None, **kwargs):
    builder = BasePlotBuilder()
    meta = builder.pop_common_kwargs(kwargs, default_title=f"KDE Density: {column}", default_xlabel=column, default_ylabel="Density")
    curves = kde_agg(df, column, by=by, bw=bw, grid_size=grid_size)
    plt = lazy_plt("cadw.viz._eda_plots")
    if ax is None:
        fig, ax = plt.subplots(figsize=meta["figsize"])
    else:
        fig = ax.figure
    for idx, c in enumerate(curves):
        col_hex = builder.theme.palette[idx % len(builder.theme.palette)] if by is not None else meta["color"]
        ax.plot(c["x"], c["density"], color=col_hex, linewidth=2.0, label=c["label"], **kwargs)
        ax.fill_between(c["x"], 0.0, c["density"], color=col_hex, alpha=0.22)
    if by is not None and curves:
        ax.legend(title=by)
    return builder.style_matplotlib(fig, ax, title=meta["title"], xlabel=meta["xlabel"], ylabel=meta["ylabel"])

def kde_plotly(df, column: str, *, by: Optional[str] = None, bw: Optional[float] = None, grid_size: int = 128, **kwargs):
    builder = BasePlotBuilder()
    meta = builder.pop_common_kwargs(kwargs, default_title=f"KDE Density: {column}", default_xlabel=column, default_ylabel="Density")
    curves = kde_agg(df, column, by=by, bw=bw, grid_size=grid_size)
    go = _go()
    fig = go.Figure()
    for idx, c in enumerate(curves):
        col_hex = builder.theme.palette[idx % len(builder.theme.palette)] if by is not None else meta["color"]
        fig.add_trace(go.Scatter(
            x=c["x"], y=c["density"], mode="lines", name=c["label"],
            line=dict(color=col_hex, width=2.2),
            fill="tozeroy", fillcolor=_hex_to_rgba(col_hex, 0.22),
        ))
    return builder.style_plotly(fig, title=meta["title"], xlabel=meta["xlabel"], ylabel=meta["ylabel"], extra_layout=kwargs)

def violin_mpl(df, category_col: str, value_col: str, *, top_n: int = 10, ax=None, **kwargs):
    builder = BasePlotBuilder()
    meta = builder.pop_common_kwargs(kwargs, default_title=f"{value_col} Distribution by {category_col}", default_xlabel=category_col, default_ylabel=value_col)
    curves = kde_agg(df, value_col, by=category_col, top_n=top_n, grid_size=96)
    boxes = {b["label"]: b for b in _aggregate.grouped_box_agg(df, category_col, value_col, top_n=top_n)}
    plt = lazy_plt("cadw.viz._eda_plots")
    if ax is None:
        fig, ax = plt.subplots(figsize=meta["figsize"])
    else:
        fig = ax.figure
    for idx, c in enumerate(curves):
        pos = idx + 1
        d = c["density"]
        d_norm = 0.36 * d / max(1e-12, float(np.max(d)))
        col_hex = builder.theme.palette[idx % len(builder.theme.palette)]
        ax.fill_betweenx(c["x"], pos - d_norm, pos + d_norm, color=col_hex, alpha=0.45, edgecolor=col_hex, linewidth=1.2)
        b = boxes.get(c["label"])
        if b is not None:
            ax.plot([pos, pos], [b["q1"], b["q3"]], color=builder.theme.text_color, linewidth=3.5)
            ax.scatter([pos], [b["median"]], color=builder.theme.bg_color, edgecolor=builder.theme.text_color, zorder=5, s=28)
    ax.set_xticks(range(1, len(curves) + 1))
    ax.set_xticklabels([c["label"] for c in curves], rotation=30, ha="right")
    return builder.style_matplotlib(fig, ax, title=meta["title"], xlabel=meta["xlabel"], ylabel=meta["ylabel"])

def violin_plotly(df, category_col: str, value_col: str, *, top_n: int = 10, **kwargs):
    builder = BasePlotBuilder()
    meta = builder.pop_common_kwargs(kwargs, default_title=f"{value_col} Distribution by {category_col}", default_xlabel=category_col, default_ylabel=value_col)
    curves = kde_agg(df, value_col, by=category_col, top_n=top_n, grid_size=96)
    boxes = {b["label"]: b for b in _aggregate.grouped_box_agg(df, category_col, value_col, top_n=top_n)}
    go = _go()
    fig = go.Figure()
    for idx, c in enumerate(curves):
        d = c["density"]
        d_norm = 0.36 * d / max(1e-12, float(np.max(d)))
        col_hex = builder.theme.palette[idx % len(builder.theme.palette)]
        y_poly = np.concatenate([c["x"], c["x"][::-1]])
        x_poly = np.concatenate([idx + d_norm, (idx - d_norm)[::-1]])
        fig.add_trace(go.Scatter(
            x=x_poly, y=y_poly, fill="toself", mode="lines", name=c["label"],
            line=dict(color=col_hex, width=1.5), fillcolor=_hex_to_rgba(col_hex, 0.42),
        ))
        b = boxes.get(c["label"])
        if b is not None:
            fig.add_trace(go.Scatter(
                x=[idx, idx], y=[b["q1"], b["q3"]], mode="lines",
                line=dict(color=builder.theme.text_color, width=5), showlegend=False,
            ))
            fig.add_trace(go.Scatter(
                x=[idx], y=[b["median"]], mode="markers",
                marker=dict(color=builder.theme.bg_color, size=8, line=dict(color=builder.theme.text_color, width=2)),
                showlegend=False,
            ))
    fig.update_xaxes(tickvals=list(range(len(curves))), ticktext=[c["label"] for c in curves])
    return builder.style_plotly(fig, title=meta["title"], xlabel=meta["xlabel"], ylabel=meta["ylabel"], extra_layout=kwargs)

def ecdf_mpl(df, column: str, *, by: Optional[str] = None, n_quantiles: int = 100, ax=None, **kwargs):
    builder = BasePlotBuilder()
    meta = builder.pop_common_kwargs(kwargs, default_title=f"ECDF: {column}", default_xlabel=column, default_ylabel="Cumulative Probability")
    curves = ecdf_agg(df, column, by=by, n_quantiles=n_quantiles)
    plt = lazy_plt("cadw.viz._eda_plots")
    if ax is None:
        fig, ax = plt.subplots(figsize=meta["figsize"])
    else:
        fig = ax.figure
    for idx, c in enumerate(curves):
        col_hex = builder.theme.palette[idx % len(builder.theme.palette)] if by is not None else meta["color"]
        ax.step(c["x"], c["y"], where="post", color=col_hex, linewidth=2.0, label=c["label"], **kwargs)
    if by is not None and curves:
        ax.legend(title=by)
    return builder.style_matplotlib(fig, ax, title=meta["title"], xlabel=meta["xlabel"], ylabel=meta["ylabel"])

def ecdf_plotly(df, column: str, *, by: Optional[str] = None, n_quantiles: int = 100, **kwargs):
    builder = BasePlotBuilder()
    meta = builder.pop_common_kwargs(kwargs, default_title=f"ECDF: {column}", default_xlabel=column, default_ylabel="Cumulative Probability")
    curves = ecdf_agg(df, column, by=by, n_quantiles=n_quantiles)
    go = _go()
    fig = go.Figure()
    for idx, c in enumerate(curves):
        col_hex = builder.theme.palette[idx % len(builder.theme.palette)] if by is not None else meta["color"]
        fig.add_trace(go.Scatter(x=c["x"], y=c["y"], mode="lines", line=dict(color=col_hex, width=2.2, shape="hv"), name=c["label"]))
    return builder.style_plotly(fig, title=meta["title"], xlabel=meta["xlabel"], ylabel=meta["ylabel"], extra_layout=kwargs)

def parallel_coords_mpl(df, columns: Sequence[str], *, color_col: Optional[str] = None, n_sample: int = 500, ax=None, **kwargs):
    builder = BasePlotBuilder()
    cols = list(columns)
    meta = builder.pop_common_kwargs(kwargs, default_title="Parallel Coordinates", default_xlabel="Features", default_ylabel="Normalized Scale [0, 1]")
    sel_cols = cols + ([color_col] if color_col and color_col not in cols else [])
    smp = _aggregate.sample(df.select(sel_cols), n=n_sample, random=False)
    batches = list(smp._iter_filtered_batches())
    tbl = pa.Table.from_batches(batches) if batches else pa.table({c: [] for c in sel_cols})
    mat = np.column_stack([tbl.column(c).cast(pa.float64(), safe=False).to_numpy(zero_copy_only=False) for c in cols]) if tbl.num_rows > 0 else np.zeros((0, len(cols)))
    if mat.shape[0] > 0:
        lo = np.nanmin(mat, axis=0)
        hi = np.nanmax(mat, axis=0)
        span = np.where((hi - lo) > 1e-12, hi - lo, 1.0)
        mat_norm = (mat - lo) / span
    else:
        mat_norm = mat

    plt = lazy_plt("cadw.viz._eda_plots")
    if ax is None:
        fig, ax = plt.subplots(figsize=meta["figsize"])
    else:
        fig = ax.figure
    xs = np.arange(len(cols))
    if color_col is not None and tbl.num_rows > 0:
        groups = [str(v) for v in tbl.column(color_col).to_pylist()]
        uniq = sorted(set(groups))
        color_map = {g: builder.theme.palette[i % len(builder.theme.palette)] for i, g in enumerate(uniq)}
        for r_i in range(mat_norm.shape[0]):
            ax.plot(xs, mat_norm[r_i], color=color_map[groups[r_i]], alpha=0.35, linewidth=1.0)
        for g in uniq[:8]:
            ax.plot([], [], color=color_map[g], linewidth=2.0, label=g)
        ax.legend(title=color_col, loc="upper right")
    else:
        for r_i in range(mat_norm.shape[0]):
            ax.plot(xs, mat_norm[r_i], color=meta["color"], alpha=0.3, linewidth=1.0)
    ax.set_xticks(xs)
    ax.set_xticklabels(cols, rotation=25, ha="right")
    return builder.style_matplotlib(fig, ax, title=meta["title"], xlabel=meta["xlabel"], ylabel=meta["ylabel"])

def parallel_coords_plotly(df, columns: Sequence[str], *, color_col: Optional[str] = None, n_sample: int = 500, **kwargs):
    builder = BasePlotBuilder()
    cols = list(columns)
    meta = builder.pop_common_kwargs(kwargs, default_title="Parallel Coordinates")
    sel_cols = cols + ([color_col] if color_col and color_col not in cols else [])
    smp = _aggregate.sample(df.select(sel_cols), n=n_sample, random=False)
    batches = list(smp._iter_filtered_batches())
    tbl = pa.Table.from_batches(batches) if batches else pa.table({c: [] for c in sel_cols})
    go = _go()
    dims = [
        dict(label=c, values=tbl.column(c).cast(pa.float64(), safe=False).to_numpy(zero_copy_only=False) if tbl.num_rows > 0 else [])
        for c in cols
    ]
    line_cfg: dict[str, Any] = dict(color=meta["color"])
    if color_col is not None and tbl.num_rows > 0:
        raw_g = [str(v) for v in tbl.column(color_col).to_pylist()]
        uniq = sorted(set(raw_g))
        idx_map = {g: i for i, g in enumerate(uniq)}
        line_cfg = dict(color=[idx_map[g] for g in raw_g], colorscale="Viridis", showscale=True)
    fig = go.Figure(go.Parcoords(dimensions=dims, line=line_cfg))
    return builder.style_plotly(fig, title=meta["title"], extra_layout=kwargs)

register_plot("kde", matplotlib_fn=kde_mpl, plotly_fn=kde_plotly)
register_plot("violin", matplotlib_fn=violin_mpl, plotly_fn=violin_plotly)
register_plot("ecdf", matplotlib_fn=ecdf_mpl, plotly_fn=ecdf_plotly)
register_plot("parallel_coords", matplotlib_fn=parallel_coords_mpl, plotly_fn=parallel_coords_plotly)
