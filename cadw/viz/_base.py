"""Base plot builder enforcing unified geometry, transparent canvas, left-aligned titles, and smart legends."""
from __future__ import annotations

import math
import os
import numpy as np
from collections.abc import Sequence
import textwrap

from typing import Any, Literal, Optional

from cadw.viz._jupyter import CadwFigure
from cadw.viz._theme import CadwPlotTheme, format_label, format_number, get_theme

def clean_float_values(vals: Any, decimals: int = 6) -> Any:
    """Strip IEEE-754 floating-point tails (e.g., 0.600000000001 -> 0.6) before plotting."""
    if vals is None:
        return None
    if isinstance(vals, np.ndarray):
        if np.issubdtype(vals.dtype, np.floating):
            out = np.round(vals, decimals)
            out[out == 0.0] = 0.0
            return out
        return vals
    if isinstance(vals, (list, tuple)):
        cleaned = []
        changed = False
        for v in vals:
            if isinstance(v, (float, np.floating)) and np.isfinite(float(v)):
                rv = round(float(v), decimals)
                if rv == 0.0:
                    rv = 0.0
                cleaned.append(rv)
                changed = True
            elif isinstance(v, (list, tuple, np.ndarray)):
                cleaned.append(clean_float_values(v, decimals=decimals))
                changed = True
            else:
                cleaned.append(v)
        return type(vals)(cleaned) if changed else vals
    if isinstance(vals, (float, np.floating)) and np.isfinite(float(vals)):
        rv = round(float(vals), decimals)
        return 0.0 if rv == 0.0 else rv
    return vals

def compress_category_labels(
    labels: Sequence[str],
    slot_w_in: float,
    tick_size: int = 9,
    *,
    truncate: bool = False,
    preserve_labels: tuple[str, ...] = ("Other",),
) -> tuple[list[str], bool]:
    """Format category labels into one of two states:
    1) truncate=True: strip shared boilerplate / truncate to slot width -> ALWAYS horizontal (no rotation).
    2) truncate=False: keep full names -> horizontal if they fit, otherwise rotated 32 deg.
    """
    raw = [str(l) for l in labels]
    if not raw:
        return raw, True

    char_w_in = (tick_size * 0.56) / 72.0
    gap_in = 0.12
    avail_in = max(0.28, slot_w_in - gap_in)
    max_chars = max(5, int(avail_in // max(0.04, char_w_in)))

    if max(len(s) for s in raw) <= max_chars:
        return raw, True

    if not truncate:
        # State B: keep full original names and rotate cleanly
        return raw, False

    # State A: strip shared boilerplate prefix/suffix first, then truncate to slot width -> strictly horizontal
    work = list(raw)
    elig_idx = [i for i, s in enumerate(work) if s not in preserve_labels]
    if len(elig_idx) >= 3:
        elig = [work[i] for i in elig_idx]
        pref = os.path.commonprefix(elig)
        for sep in ("_", "-", " ", ".", ":"):
            pos = pref.rfind(sep)
            if pos >= 3:
                pref = pref[: pos + 1]
                break
        else:
            if len(pref) < 5:
                pref = ""
        if len(pref) >= 4:
            cand = list(work)
            for i in elig_idx:
                stripped = cand[i][len(pref) :].strip("_- .:")
                if stripped:
                    cand[i] = stripped
            if len(set(cand)) == len(set(work)):
                work = cand

        elig2 = [work[i] for i in elig_idx]
        rev_pref = os.path.commonprefix([s[::-1] for s in elig2])
        suff = rev_pref[::-1]
        for sep in ("_", "-", " ", ".", ":"):
            pos = suff.find(sep)
            if pos != -1 and (len(suff) - pos) >= 4:
                suff = suff[pos:]
                break
        else:
            if len(suff) < 5:
                suff = ""
        if len(suff) >= 4:
            cand2 = list(work)
            for i in elig_idx:
                if cand2[i].endswith(suff):
                    stripped = cand2[i][: -len(suff)].strip("_- .:")
                    if stripped:
                        cand2[i] = stripped
            if len(set(cand2)) == len(set(work)):
                work = cand2

    trunc_cap = max(5, min(16, max_chars))
    truncated = [
        s if (s in preserve_labels or len(s) <= trunc_cap) else (s[: trunc_cap - 1].rstrip("_- ") + "…")
        for s in work
    ]
    if len(set(truncated)) == len(set(work)):
        work = truncated
    return work, True

def compute_auto_top_n(figsize: tuple[float, float] = (7.4, 4.0), tick_size: int = 9) -> int:
    """Compute optimal max category count from figure width, min bar slot width, and font size."""
    w_in = float(figsize[0])
    min_slot_in = max(0.52, (tick_size * 4.5) / 72.0)
    return max(5, min(14, int((w_in * 0.86) // min_slot_in)))

class BasePlotBuilder:
    """Shared styling, axis formatting, and legend controller for Matplotlib, Plotly, and ECharts."""

    def __init__(self, theme: Optional[CadwPlotTheme] = None) -> None:
        self.theme: CadwPlotTheme = theme if theme is not None else get_theme()

    def pop_common_kwargs(
        self,
        kwargs: dict[str, Any],
        *,
        default_title: str,
        default_xlabel: str = "",
        default_ylabel: str = "",
    ) -> dict[str, Any]:
        title = kwargs.pop("title", None) or default_title
        xlabel = kwargs.pop("xlabel", None)
        ylabel = kwargs.pop("ylabel", None)
        figsize = kwargs.pop("figsize", self.theme.figsize)
        color = kwargs.pop("color", self.theme.primary)
        return {
            "title": str(title),
            "xlabel": format_label(default_xlabel) if xlabel is None else str(xlabel),
            "ylabel": format_label(default_ylabel) if ylabel is None else str(ylabel),
            "figsize": figsize,
            "color": color,
        }

    def style_matplotlib(
        self,
        fig: Any,
        ax: Any,
        *,
        title: str,
        xlabel: str = "",
        ylabel: str = "",
        grid: bool = True,
        grid_axis: Literal["y", "x", "both"] = "y",
        legend_outside: bool = False,
    ) -> CadwFigure:
        import matplotlib as mpl
        import matplotlib.dates as mdates
        from matplotlib.ticker import FixedLocator, FuncFormatter, MaxNLocator

        mpl.rcParams["font.sans-serif"] = [
            "Noto Sans CJK SC", "Noto Sans CJK JP", "WenQuanYi Zen Hei",
            "SimHei", "Microsoft YaHei", "Arial Unicode MS", "DejaVu Sans",
        ]
        mpl.rcParams["axes.unicode_minus"] = False

        th = self.theme
        is_transparent = bool(th.transparent_bg) or str(th.bg_color).lower() in ("transparent", "none", "rgba(0,0,0,0)")
        fig.patch.set_alpha(0.0 if is_transparent else 1.0)
        if not is_transparent:
            fig.patch.set_facecolor(th.bg_color)
        ax.set_facecolor("none" if is_transparent else th.bg_color)

        if xlabel:
            ax.set_xlabel(xlabel, fontsize=th.label_size, color=th.subtext_color, labelpad=8)
        if ylabel:
            ax.set_ylabel(ylabel, fontsize=th.label_size, color=th.subtext_color, labelpad=8)

        ax.tick_params(axis="x", colors=th.subtext_color, labelsize=th.tick_size, pad=8, length=0)
        ax.tick_params(axis="y", colors=th.subtext_color, labelsize=th.tick_size, pad=6, length=0)

        is_polar = getattr(ax, "name", "") == "polar"
        if not is_polar:
            # Format large numbers (>= 10,000 -> 10K / 1.5M / 1B) & limit tick count so numbers stay horizontal
            def _clean_num_tick(v: float, _pos=None) -> str:
                rv = round(float(v), 6)
                if rv == 0.0:
                    rv = 0.0
                if abs(rv) >= 10_000:
                    return format_number(rv)
                return f"{rv:g}"

            if ax.get_yscale() == "linear":
                ax.yaxis.set_major_locator(MaxNLocator(nbins=6))
                ax.yaxis.set_major_formatter(FuncFormatter(_clean_num_tick))
            # Detect categorical vs numeric/date X-axis
            xtick_texts = [t.get_text() for t in ax.get_xticklabels() if t.get_text()]
            is_numeric_x = all(
                t.replace("−", "-").replace(".", "", 1).replace("e+", "").replace("e-", "").lstrip("-").isdigit()
                for t in xtick_texts
            ) if xtick_texts else True
            from cadw.viz._date_format import apply_cadw_date_axis
            if apply_cadw_date_axis(ax, th, figsize=fig.get_size_inches()):
                pass
            elif is_numeric_x and ax.get_xscale() == "linear":
                ax.xaxis.set_major_locator(MaxNLocator(nbins=6))
                ax.xaxis.set_major_formatter(FuncFormatter(_clean_num_tick))
                ax.tick_params(axis="x", rotation=0)
            elif xtick_texts:
                w_in = float(fig.get_size_inches()[0])
                slot_w_in = (w_in * 0.86) / max(1, len(xtick_texts))
                short_lbls, fits_horiz = compress_category_labels(xtick_texts, slot_w_in, th.tick_size, truncate=bool(getattr(th, "truncate_labels", False)))
                if short_lbls != xtick_texts:
                    ax.xaxis.set_major_locator(FixedLocator(list(ax.get_xticks())))
                    ax.set_xticklabels(short_lbls)
                if not fits_horiz:
                    ax.tick_params(axis="x", rotation=32)
                    for lbl in ax.get_xticklabels():
                        lbl.set_horizontalalignment("right")
                else:
                    ax.tick_params(axis="x", rotation=0)
                    for lbl in ax.get_xticklabels():
                        lbl.set_horizontalalignment("center")

        for spine_name in ("top", "right"):
            if spine_name in ax.spines:
                ax.spines[spine_name].set_visible(False)
        for spine_name in ("bottom", "left"):
            if spine_name in ax.spines:
                if not grid:
                    # Hide borders around heatmaps & matrices
                    ax.spines[spine_name].set_visible(False)
                else:
                    ax.spines[spine_name].set_visible(True)
                    ax.spines[spine_name].set_color("#64748B")
                    ax.spines[spine_name].set_alpha(0.88)
                    ax.spines[spine_name].set_linewidth(th.grid_width)

        if grid:
            ax.grid(
                True,
                axis=grid_axis,
                linestyle=(0, (3, 3)),
                linewidth=th.grid_width,
                alpha=th.grid_alpha,
                color=th.grid_color,
            )
            ax.set_axisbelow(True)
        else:
            ax.grid(False)

        # Dynamic box sizing for multi-row horizontal legend + multi-line left-aligned title
        fig_w_in, fig_h_in = fig.get_size_inches()
        ax_h_in = max(1.8, fig_h_in * 0.72)
        char_w_leg_in = (th.legend_size * 0.56) / 72.0

        handles, labels = ax.get_legend_handles_labels()
        leg = ax.get_legend()
        legend_rows = 0
        if len(handles) <= 1 and leg is not None and not legend_outside:
            leg.remove()
        elif len(handles) > 1:
            if legend_outside:
                ax.legend(
                    loc="upper left",
                    bbox_to_anchor=(1.03, 1.0),
                    frameon=False,
                    fontsize=th.legend_size,
                    labelcolor=th.subtext_color,
                )
            else:
                avail_w_in = max(2.8, fig_w_in * 0.88)
                max_leg_chars = max(24, int((avail_w_in - 0.45) // max(0.04, char_w_leg_in)))
                wrapped_labels = [textwrap.fill(str(lbl), width=max_leg_chars) for lbl in labels]
                longest_line = max(max(len(ln) for ln in wl.splitlines()) for wl in wrapped_labels)
                item_w_in = max(0.85, (longest_line + 5) * char_w_leg_in)
                ncol = max(1, min(len(handles), int(avail_w_in // item_w_in)))
                legend_rows = sum(len(wl.splitlines()) for wl in wrapped_labels) if ncol == 1 else math.ceil(len(handles) / ncol)
                ax.legend(
                    handles,
                    wrapped_labels,
                    loc="lower left",
                    bbox_to_anchor=(0.0, 1.02),
                    ncol=ncol,
                    frameon=False,
                    fontsize=th.legend_size,
                    labelcolor=th.subtext_color,
                    borderaxespad=0.0,
                    columnspacing=1.2,
                    handletextpad=0.5,
                )

        if title:
            char_w_title_in = (th.title_size * 0.58) / 72.0
            max_title_chars = max(24, int((fig_w_in * 0.92) // max(0.05, char_w_title_in)))
            wrapped_title = textwrap.fill(str(title), width=max_title_chars)
            title_y = 1.03
            active_leg = ax.get_legend()
            if legend_rows > 0 and active_leg is not None:
                from matplotlib.backends.backend_agg import FigureCanvasAgg
                canvas = fig.canvas if hasattr(fig.canvas, "get_renderer") else FigureCanvasAgg(fig)
                canvas.draw()
                renderer = canvas.get_renderer()
                leg_bbox = active_leg.get_window_extent(renderer).transformed(ax.transAxes.inverted())
                title_y = max(1.04, float(leg_bbox.y1) + 0.035)
            t_obj = ax.set_title(
                wrapped_title,
                y=title_y,
                pad=4,
                fontsize=th.title_size,
                fontweight="bold",
                color=th.text_color,
            )
            t_obj.set_x(0.0)
            t_obj.set_horizontalalignment("left")

        for ln in ax.get_lines():
            try:
                xd = ln.get_xdata(orig=True)
                yd = ln.get_ydata(orig=True)
                if isinstance(xd, np.ndarray) and np.issubdtype(xd.dtype, np.floating):
                    ln.set_xdata(clean_float_values(xd))
                if isinstance(yd, np.ndarray) and np.issubdtype(yd.dtype, np.floating):
                    ln.set_ydata(clean_float_values(yd))
            except Exception:
                pass
        return CadwFigure(backend="matplotlib", fig=fig, ax=ax)


    def style_colorbar(self, cbar: Any, *, label: str = "") -> Any:
        th = self.theme
        if label:
            cbar.set_label(label, fontsize=th.label_size, color=th.subtext_color, labelpad=8)
        cbar.ax.tick_params(colors=th.subtext_color, labelsize=th.tick_size, length=0, pad=4)
        if getattr(cbar, "outline", None) is not None:
            cbar.outline.set_visible(False)
        return cbar

    def style_plotly(
        self,
        fig: Any,
        *,
        title: str,
        xlabel: str = "",
        ylabel: str = "",
        extra_layout: Optional[dict[str, Any]] = None,
    ) -> CadwFigure:
        th = self.theme
        is_transparent = bool(th.transparent_bg) or str(th.bg_color).lower() in ("transparent", "none", "rgba(0,0,0,0)")
        bg_val = "rgba(0,0,0,0)" if is_transparent else th.bg_color
        n_traces = len(getattr(fig, "data", []))
        layout_kw: dict[str, Any] = {
            "template": th.plotly_template,
            "colorway": list(th.palette),
            "paper_bgcolor": bg_val,
            "plot_bgcolor": bg_val,
            "title": {
                "text": title,
                "xref": "paper",
                "x": 0.0,
                "xanchor": "left",
                "font": {"size": th.title_size + 2, "family": th.font_family, "color": th.text_color},
            },
            "font": {"family": th.font_family, "size": th.label_size, "color": th.subtext_color},
            "xaxis": {"gridcolor": th.grid_color, "showgrid": False, "zeroline": False, "tickformatstops": __import__("cadw.viz._date_format", fromlist=["plotly_date_tickformatstops"]).plotly_date_tickformatstops()},
            "yaxis": {"gridcolor": th.grid_color, "gridwidth": th.grid_width, "griddash": "3px,3px", "zeroline": False},
            "margin": {"l": 58, "r": 24, "t": 78, "b": 52},
            "showlegend": n_traces > 1,
            "legend": {
                "orientation": "h",
                "yanchor": "bottom",
                "y": 1.01,
                "xanchor": "left",
                "x": 0.0,
                "bgcolor": "rgba(0,0,0,0)",
                "font": {"size": th.legend_size + 1, "color": th.subtext_color},
            },
        }
        if xlabel:
            layout_kw["xaxis_title"] = xlabel
        if ylabel:
            layout_kw["yaxis_title"] = ylabel
        if extra_layout:
            layout_kw.update(extra_layout)
        for tr in getattr(fig, "data", []):
            if hasattr(tr, "colorbar"):
                tr.update(colorbar=dict(outlinewidth=0, tickfont=dict(color=th.subtext_color, size=th.tick_size), title=dict(font=dict(color=th.subtext_color, size=th.label_size))))
        from matplotlib.colors import to_rgba
        for trace in getattr(fig, "data", ()):
            for attr in ("x", "y", "z"):
                val_seq = getattr(trace, attr, None)
                if val_seq is not None:
                    try:
                        setattr(trace, attr, clean_float_values(val_seq))
                    except Exception:
                        pass
        r_g, g_g, b_g, _ = to_rgba(th.grid_color)
        rgba_grid = f"rgba({int(r_g*255)}, {int(g_g*255)}, {int(b_g*255)}, {th.grid_alpha:.2f})"
        rgba_axis = "rgba(100, 116, 139, 0.88)"
        fig.update_layout(**layout_kw)
        x_upd: dict[str, Any] = {
            "showgrid": False,
            "zeroline": False,
            "showline": True,
            "linecolor": rgba_axis,
            "linewidth": th.grid_width,
            "gridcolor": rgba_grid,
        }
        if not extra_layout or "xaxis" not in extra_layout or "tickformat" not in extra_layout.get("xaxis", {}):
            x_upd["tickformat"] = ".6~g"
        fig.update_xaxes(**x_upd)

        y_upd: dict[str, Any] = {
            "showgrid": True,
            "gridcolor": rgba_grid,
            "gridwidth": th.grid_width,
            "griddash": "3px,3px",
            "zeroline": False,
            "showline": True,
            "linecolor": rgba_axis,
            "linewidth": th.grid_width,
        }
        if not extra_layout or "yaxis" not in extra_layout or "tickformat" not in extra_layout.get("yaxis", {}):
            y_upd["tickformat"] = ".6~g"
        fig.update_yaxes(**y_upd)
        return CadwFigure(backend="plotly", fig=fig)

_PLOT_REGISTRY: dict[str, dict[str, Any]] = {}

def register_plot(
    name: str,
    *,
    matplotlib_fn: Optional[Any] = None,
    plotly_fn: Optional[Any] = None,
    echarts_fn: Optional[Any] = None,
) -> None:
    entry = _PLOT_REGISTRY.setdefault(str(name), {})
    if matplotlib_fn is not None:
        entry["matplotlib"] = matplotlib_fn
    if plotly_fn is not None:
        entry["plotly"] = plotly_fn
    if echarts_fn is not None:
        entry["echarts"] = echarts_fn

def get_registered_plot(name: str, backend: str) -> Optional[Any]:
    return _PLOT_REGISTRY.get(str(name), {}).get(str(backend))
