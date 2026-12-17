"""Business analytics (Waterfall, Funnel, Pareto) and Time-Series (Forecast, ACF/PACF) plots."""
from __future__ import annotations

from typing import Any, Optional, Sequence

import numpy as np
import pyarrow as pa

from cadw.ops.resample import lttb_downsample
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

def waterfall_mpl(df, category_col: str, value_col: str, *, agg: str = "sum", top_n: int = 12, total_label: str = "Total", ax=None, **kwargs):
    builder = BasePlotBuilder()
    meta = builder.pop_common_kwargs(kwargs, default_title=f"Waterfall: {value_col} by {category_col}", default_xlabel=category_col, default_ylabel=value_col)
    labels, vals = _aggregate.bar_agg(df, category_col, value_col=value_col, agg=agg, top_n=top_n)
    all_labels = list(labels) + [str(total_label)]
    total_val = float(np.sum(vals))
    all_vals = np.append(vals, total_val)

    cum = np.concatenate([[0.0], np.cumsum(vals)])
    bottoms = np.where(vals >= 0.0, cum[:-1], cum[1:])
    bottoms = np.append(bottoms, 0.0)
    heights = np.abs(all_vals)
    colors = [builder.theme.secondary if v >= 0.0 else builder.theme.danger for v in vals] + [builder.theme.primary]

    plt = lazy_plt("cadw.viz._business_ts_plots")
    if ax is None:
        fig, ax = plt.subplots(figsize=meta["figsize"])
    else:
        fig = ax.figure
    xs = np.arange(len(all_labels))
    ax.bar(xs, heights, bottom=bottoms, color=colors, width=0.58, **kwargs)
    ax.axhline(0.0, color=builder.theme.muted, linewidth=0.9)
    ax.set_xticks(xs)
    ax.set_xticklabels(all_labels, rotation=30, ha="right")
    return builder.style_matplotlib(fig, ax, title=meta["title"], xlabel=meta["xlabel"], ylabel=meta["ylabel"])

def waterfall_plotly(df, category_col: str, value_col: str, *, agg: str = "sum", top_n: int = 12, total_label: str = "Total", **kwargs):
    builder = BasePlotBuilder()
    meta = builder.pop_common_kwargs(kwargs, default_title=f"Waterfall: {value_col} by {category_col}", default_xlabel=category_col, default_ylabel=value_col)
    labels, vals = _aggregate.bar_agg(df, category_col, value_col=value_col, agg=agg, top_n=top_n)
    all_labels = list(labels) + [str(total_label)]
    measures = ["relative"] * len(labels) + ["total"]
    y_vals = list(vals.astype(float)) + [float(np.sum(vals))]

    go = _go()
    fig = go.Figure(go.Waterfall(
        x=all_labels,
        measure=measures,
        y=y_vals,
        increasing={"marker": {"color": builder.theme.secondary}},
        decreasing={"marker": {"color": builder.theme.danger}},
        totals={"marker": {"color": builder.theme.primary}},
        connector={"line": {"color": builder.theme.grid_color, "width": 1.0, "dash": "dot"}},
        textfont={"color": builder.theme.text_color},
    ))
    return builder.style_plotly(fig, title=meta["title"], xlabel=meta["xlabel"], ylabel=meta["ylabel"], extra_layout=kwargs)

def funnel_mpl(df, stage_col: str, value_col: Optional[str] = None, *, agg: str = "count", stages: Optional[Sequence[str]] = None, ax=None, **kwargs):
    builder = BasePlotBuilder()
    meta = builder.pop_common_kwargs(kwargs, default_title=f"Conversion Funnel: {stage_col}", default_xlabel=value_col or "Count", default_ylabel=stage_col)
    labels, vals = _aggregate.bar_agg(df, stage_col, value_col=value_col, agg=agg, top_n=30)
    if stages is not None:
        mp = dict(zip(labels, vals))
        labels = [str(s) for s in stages]
        vals = np.array([float(mp.get(s, 0.0)) for s in labels], dtype=np.float64)

    plt = lazy_plt("cadw.viz._business_ts_plots")
    if ax is None:
        fig, ax = plt.subplots(figsize=meta["figsize"])
    else:
        fig = ax.figure
    ys = np.arange(len(labels))[::-1]
    base_v = float(vals[0]) if len(vals) > 0 and vals[0] > 0 else 1.0
    for idx, (y_pos, val) in enumerate(zip(ys, vals)):
        c = builder.theme.palette[idx % len(builder.theme.palette)]
        ax.barh([y_pos], [val], color=c, height=0.62)
        pct = 100.0 * float(val) / base_v
        ax.text(float(val) * 1.01, y_pos, f"{val:,.0f} ({pct:.1f}%)", va="center", fontsize=builder.theme.tick_size, color=builder.theme.text_color)
    ax.set_yticks(ys)
    ax.set_yticklabels(labels)
    if len(vals) > 0:
        ax.set_xlim(0.0, float(np.max(vals)) * 1.24)
    return builder.style_matplotlib(fig, ax, title=meta["title"], xlabel=meta["xlabel"], ylabel=meta["ylabel"])

def funnel_plotly(df, stage_col: str, value_col: Optional[str] = None, *, agg: str = "count", stages: Optional[Sequence[str]] = None, **kwargs):
    builder = BasePlotBuilder()
    meta = builder.pop_common_kwargs(kwargs, default_title=f"Conversion Funnel: {stage_col}")
    labels, vals = _aggregate.bar_agg(df, stage_col, value_col=value_col, agg=agg, top_n=30)
    if stages is not None:
        mp = dict(zip(labels, vals))
        labels = [str(s) for s in stages]
        vals = np.array([float(mp.get(s, 0.0)) for s in labels], dtype=np.float64)
    go = _go()
    fig = go.Figure(go.Funnel(y=labels, x=vals, textinfo="value+percent initial", marker={"color": list(builder.theme.palette[: len(labels)])}))
    return builder.style_plotly(fig, title=meta["title"], extra_layout=kwargs)

def pareto_mpl(df, category_col: str, value_col: Optional[str] = None, *, agg: str = "sum", top_n: int = 20, ax=None, **kwargs):
    builder = BasePlotBuilder()
    meta = builder.pop_common_kwargs(kwargs, default_title=f"Pareto Chart: {category_col}", default_xlabel=category_col, default_ylabel=value_col or "Count")
    labels, raw_vals = _aggregate.bar_agg(df, category_col, value_col=value_col, agg=agg, top_n=top_n)
    vals = np.abs(raw_vals)
    order = np.argsort(-vals)
    vals = vals[order]
    labels = [labels[i] for i in order]
    tot = max(1e-12, float(np.sum(vals)))
    cum_pct = 100.0 * np.cumsum(vals) / tot

    plt = lazy_plt("cadw.viz._business_ts_plots")
    if ax is None:
        fig, ax = plt.subplots(figsize=meta["figsize"])
    else:
        fig = ax.figure
    xs = np.arange(len(labels))
    bars = ax.bar(xs, vals, color=meta["color"], width=0.58, label=meta["ylabel"])
    ax2 = ax.twinx()
    line = ax2.plot(xs, cum_pct, color=builder.theme.accent, marker="o", markersize=6, linewidth=2.2, label="Cumulative %")
    ax2.axhline(80.0, color=builder.theme.danger, linestyle="--", linewidth=1.1)
    if len(xs) > 0:
        ax2.text(len(xs) - 0.5, 81.5, "80%", color=builder.theme.danger, fontsize=builder.theme.tick_size, fontweight="bold", ha="right")
    for x_i, pct_v in zip(xs, cum_pct):
        ax2.annotate(
            f"{pct_v:.0f}%",
            (x_i, pct_v),
            textcoords="offset points",
            xytext=(0, 7),
            ha="center",
            fontsize=max(8, builder.theme.tick_size - 1),
            color=builder.theme.text_color,
            fontweight="bold",
        )
    ax2.set_ylim(0.0, 114.0)
    ax2.set_ylabel("Cumulative %", fontsize=builder.theme.label_size, color=builder.theme.text_color)
    ax2.tick_params(colors=builder.theme.text_color, labelsize=builder.theme.tick_size)
    if "top" in ax2.spines:
        ax2.spines["top"].set_visible(False)
    ax.set_xticks(xs)
    ax.set_xticklabels(labels, rotation=25, ha="right")
    handles = [bars, line[0]]
    ax.legend(handles, [h.get_label() for h in handles], loc="center right")
    return builder.style_matplotlib(fig, ax, title=meta["title"], xlabel=meta["xlabel"], ylabel=meta["ylabel"])

def pareto_plotly(df, category_col: str, value_col: Optional[str] = None, *, agg: str = "sum", top_n: int = 20, **kwargs):
    builder = BasePlotBuilder()
    meta = builder.pop_common_kwargs(kwargs, default_title=f"Pareto Chart: {category_col}", default_xlabel=category_col, default_ylabel=value_col or "Count")
    labels, raw_vals = _aggregate.bar_agg(df, category_col, value_col=value_col, agg=agg, top_n=top_n)
    vals = np.abs(raw_vals)
    order = np.argsort(-vals)
    vals = vals[order]
    labels = [labels[i] for i in order]
    tot = max(1e-12, float(np.sum(vals)))
    cum_pct = 100.0 * np.cumsum(vals) / tot

    go = _go()
    fig = go.Figure()
    fig.add_trace(go.Bar(x=labels, y=vals, name=meta["ylabel"], marker_color=meta["color"]))
    fig.add_trace(go.Scatter(
        x=labels,
        y=cum_pct,
        name="Cumulative %",
        yaxis="y2",
        mode="lines+markers+text",
        text=[f"{p:.0f}%" for p in cum_pct],
        textposition="top center",
        marker=dict(size=8),
        line=dict(color=builder.theme.accent, width=2.4),
    ))
    extra: dict[str, Any] = dict(
        yaxis2=dict(title="Cumulative %", overlaying="y", side="right", range=[0, 114], showgrid=False),
        shapes=[dict(type="line", xref="paper", x0=0, x1=1, yref="y2", y0=80, y1=80, line=dict(color=builder.theme.danger, dash="dash"))],
        annotations=[dict(xref="paper", x=0.99, yref="y2", y=82, text="80%", showarrow=False, font=dict(color=builder.theme.danger))],
    )
    extra.update(kwargs)
    return builder.style_plotly(fig, title=meta["title"], xlabel=meta["xlabel"], ylabel=meta["ylabel"], extra_layout=extra)

def _prepare_forecast_arrays(
    df,
    time_col: str,
    actual_col: Optional[str],
    pred_col: str,
    lower_col: Optional[str],
    upper_col: Optional[str],
    max_points: int,
):
    cols = [time_col, pred_col]
    for c in (actual_col, lower_col, upper_col):
        if c is not None and c not in cols:
            cols.append(c)
    for c in cols:
        if c not in df.columns:
            raise KeyError(f"forecast: column {c!r} not in df")
    batches = list(df.select(cols)._iter_filtered_batches())
    if not batches:
        return {c: np.empty(0) for c in cols}
    tbl = pa.Table.from_batches(batches).sort_by([(time_col, "ascending")])
    t_arr = tbl.column(time_col).to_numpy(zero_copy_only=False)
    p_arr = tbl.column(pred_col).cast(pa.float64(), safe=False).to_numpy(zero_copy_only=False)
    t_ds, p_ds = lttb_downsample(t_arr, p_arr, max_points=max_points)
    out: dict[str, np.ndarray] = {time_col: t_ds, pred_col: p_ds}
    for c in (actual_col, lower_col, upper_col):
        if c is not None:
            v_arr = tbl.column(c).cast(pa.float64(), safe=False).to_numpy(zero_copy_only=False)
            _, v_ds = lttb_downsample(t_arr, v_arr, max_points=max_points)
            out[c] = v_ds
    return out

def forecast_mpl(df, time_col: str, *, actual_col: Optional[str] = None, pred_col: str = "y_pred", lower_col: Optional[str] = None, upper_col: Optional[str] = None, max_points: int = 2000, ax=None, **kwargs):
    builder = BasePlotBuilder()
    meta = builder.pop_common_kwargs(kwargs, default_title=f"Forecast: {pred_col}", default_xlabel=time_col, default_ylabel=pred_col)
    arrs = _prepare_forecast_arrays(df, time_col, actual_col, pred_col, lower_col, upper_col, max_points)
    t = arrs[time_col]
    plt = lazy_plt("cadw.viz._business_ts_plots")
    if ax is None:
        fig, ax = plt.subplots(figsize=meta["figsize"])
    else:
        fig = ax.figure
    if lower_col is not None and upper_col is not None:
        ax.fill_between(t, arrs[lower_col], arrs[upper_col], color=meta["color"], alpha=0.20, label="Prediction Interval")
    if actual_col is not None:
        ax.plot(t, arrs[actual_col], color=builder.theme.text_color, alpha=0.65, linewidth=1.3, label=actual_col)
    ax.plot(t, arrs[pred_col], color=meta["color"], linewidth=2.2, label=pred_col)
    ax.legend(loc="best")
    return builder.style_matplotlib(fig, ax, title=meta["title"], xlabel=meta["xlabel"], ylabel=meta["ylabel"])

def forecast_plotly(df, time_col: str, *, actual_col: Optional[str] = None, pred_col: str = "y_pred", lower_col: Optional[str] = None, upper_col: Optional[str] = None, max_points: int = 2000, **kwargs):
    builder = BasePlotBuilder()
    meta = builder.pop_common_kwargs(kwargs, default_title=f"Forecast: {pred_col}", default_xlabel=time_col, default_ylabel=pred_col)
    arrs = _prepare_forecast_arrays(df, time_col, actual_col, pred_col, lower_col, upper_col, max_points)
    t = arrs[time_col]
    go = _go()
    fig = go.Figure()
    if lower_col is not None and upper_col is not None:
        fig.add_trace(go.Scatter(x=t, y=arrs[upper_col], mode="lines", line=dict(width=0), showlegend=False, name=upper_col))
        fig.add_trace(go.Scatter(x=t, y=arrs[lower_col], mode="lines", line=dict(width=0), fill="tonexty", fillcolor=_hex_to_rgba(meta["color"], 0.22), name="Interval"))
    if actual_col is not None:
        fig.add_trace(go.Scatter(x=t, y=arrs[actual_col], mode="lines", line=dict(color=builder.theme.muted, width=1.4), name=actual_col))
    fig.add_trace(go.Scatter(x=t, y=arrs[pred_col], mode="lines", line=dict(color=meta["color"], width=2.4), name=pred_col))
    return builder.style_plotly(fig, title=meta["title"], xlabel=meta["xlabel"], ylabel=meta["ylabel"], extra_layout=kwargs)

def _compute_acf_pacf(df, column: str, nlags: int = 30, max_rows: int = 50_000):
    if column not in df.columns:
        raise KeyError(f"acf_pacf: column {column!r} not in df")
    smp = _aggregate.sample(df.select([column]), n=max_rows, random=False)
    batches = list(smp._iter_filtered_batches())
    if not batches:
        return np.zeros(1), np.zeros(1), 1.96
    y = pa.Table.from_batches(batches).column(column).cast(pa.float64(), safe=False).to_numpy(zero_copy_only=False)
    y = y[np.isfinite(y)]
    n = y.size
    k_max = min(int(nlags), max(1, n // 4))
    yc = y - float(np.mean(y))
    denom = max(1e-15, float(np.dot(yc, yc)))
    acf = np.ones(k_max + 1, dtype=np.float64)
    for k in range(1, k_max + 1):
        acf[k] = float(np.dot(yc[:-k], yc[k:])) / denom

    pacf = np.ones(k_max + 1, dtype=np.float64)
    phi = np.zeros((k_max + 1, k_max + 1), dtype=np.float64)
    for k in range(1, k_max + 1):
        num = acf[k] - float(np.dot(phi[k - 1, 1:k], acf[1:k][::-1]))
        den = max(1e-12, 1.0 - float(np.dot(phi[k - 1, 1:k], acf[1:k])))
        phi[k, k] = num / den
        for j in range(1, k):
            phi[k, j] = phi[k - 1, j] - phi[k, k] * phi[k - 1, k - j]
        pacf[k] = phi[k, k]
    conf = 1.96 / np.sqrt(max(1.0, float(n)))
    return acf, pacf, float(conf)

def acf_pacf_mpl(df, column: str, *, nlags: int = 30, max_rows: int = 50_000, **kwargs):
    builder = BasePlotBuilder()
    meta = builder.pop_common_kwargs(kwargs, default_title=f"ACF & PACF: {column}", default_xlabel="Lag")
    acf, pacf, conf = _compute_acf_pacf(df, column, nlags=nlags, max_rows=max_rows)
    lags = np.arange(acf.size)
    plt = lazy_plt("cadw.viz._business_ts_plots")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(meta["figsize"][0] * 1.45, meta["figsize"][1]))
    for ax_i, vals, sub_t in [(ax1, acf, "Autocorrelation (ACF)"), (ax2, pacf, "Partial Autocorrelation (PACF)")]:
        ax_i.bar(lags, vals, width=0.25, color=meta["color"])
        ax_i.axhline(0.0, color=builder.theme.text_color, linewidth=0.8)
        ax_i.axhspan(-conf, conf, color=builder.theme.muted, alpha=0.2)
        builder.style_matplotlib(fig, ax_i, title=sub_t, xlabel="Lag", ylabel="Correlation")
    return builder.style_matplotlib(fig, ax1, title="Autocorrelation (ACF)", xlabel="Lag", ylabel="Correlation")

def acf_pacf_plotly(df, column: str, *, nlags: int = 30, max_rows: int = 50_000, **kwargs):
    from plotly.subplots import make_subplots
    builder = BasePlotBuilder()
    meta = builder.pop_common_kwargs(kwargs, default_title=f"ACF & PACF: {column}")
    acf, pacf, conf = _compute_acf_pacf(df, column, nlags=nlags, max_rows=max_rows)
    lags = np.arange(acf.size)
    go = _go()
    fig = make_subplots(rows=1, cols=2, subplot_titles=("ACF", "PACF"))
    for col_idx, vals in [(1, acf), (2, pacf)]:
        fig.add_trace(go.Bar(x=lags, y=vals, marker_color=meta["color"], showlegend=False), row=1, col=col_idx)
        r_any: Any = 1; c_any: Any = col_idx
        fig.add_hrect(y0=-conf, y1=conf, fillcolor=builder.theme.muted, opacity=0.2, line_width=0, row=r_any, col=c_any)
    return builder.style_plotly(fig, title=meta["title"], extra_layout=kwargs)

for _name, _m_fn, _p_fn in [
    ("waterfall", waterfall_mpl, waterfall_plotly),
    ("funnel", funnel_mpl, funnel_plotly),
    ("pareto", pareto_mpl, pareto_plotly),
    ("forecast", forecast_mpl, forecast_plotly),
    ("acf_pacf", acf_pacf_mpl, acf_pacf_plotly),
]:
    register_plot(_name, matplotlib_fn=_m_fn, plotly_fn=_p_fn)
