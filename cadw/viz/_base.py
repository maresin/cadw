"""Base plot builder enforcing consistent styling, formatters, smart legends, and CadwFigure wrapping."""
from __future__ import annotations

from typing import Any, Optional

from cadw.viz._jupyter import CadwFigure
from cadw.viz._theme import CadwPlotTheme, format_label, format_number, get_theme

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
        legend_outside: bool = False,
    ) -> CadwFigure:
        from matplotlib.ticker import FuncFormatter

        th = self.theme
        fig.patch.set_facecolor(th.bg_color)
        ax.set_facecolor(th.bg_color)
        ax.set_title(title, fontsize=th.title_size, fontweight="bold", color=th.text_color, pad=14)
        if xlabel:
            ax.set_xlabel(xlabel, fontsize=th.label_size, color=th.subtext_color, labelpad=6)
        if ylabel:
            ax.set_ylabel(ylabel, fontsize=th.label_size, color=th.subtext_color, labelpad=6)

        ax.tick_params(colors=th.subtext_color, labelsize=th.tick_size, pad=th.tick_pad)
        # Auto-rotate crowded categorical x-tick labels
        xtick_texts = [t.get_text() for t in ax.get_xticklabels() if t.get_text()]
        if len(xtick_texts) > 6 or any(len(t) > 10 for t in xtick_texts):
            ax.tick_params(axis="x", rotation=28)
            for lbl in ax.get_xticklabels():
                lbl.set_horizontalalignment("right")

        # Compact SI number formatting on standard linear y-axes
        if getattr(ax, "name", "") != "polar" and ax.get_yscale() == "linear":
            ymin, ymax = ax.get_ylim()
            if max(abs(ymin), abs(ymax)) >= 10_000:
                ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _pos: format_number(v)))

        for spine_name in ("top", "right"):
            if spine_name in ax.spines:
                ax.spines[spine_name].set_visible(False)
        for spine_name in ("bottom", "left"):
            if spine_name in ax.spines:
                ax.spines[spine_name].set_color(th.grid_color)
                ax.spines[spine_name].set_linewidth(1.0)

        if grid:
            ax.grid(True, linestyle="--", alpha=th.grid_alpha, color=th.grid_color)
            ax.set_axisbelow(True)

        leg = ax.get_legend()
        if leg is not None:
            leg.get_frame().set_facecolor(th.card_color)
            leg.get_frame().set_edgecolor(th.grid_color)
            for txt in leg.get_texts():
                txt.set_color(th.text_color)
                txt.set_fontsize(th.legend_size)
            if legend_outside:
                leg.set_bbox_to_anchor((1.04, 1.0))
                leg._loc = 2  # upper left outside plot

        return CadwFigure(backend="matplotlib", fig=fig, ax=ax)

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
        layout_kw: dict[str, Any] = {
            "template": th.plotly_template,
            "paper_bgcolor": th.bg_color,
            "plot_bgcolor": th.bg_color,
            "title": {"text": title, "font": {"size": th.title_size + 2, "family": th.font_family, "color": th.text_color}},
            "font": {"family": th.font_family, "size": th.label_size, "color": th.text_color},
            "margin": {"l": 60, "r": 28, "t": 56, "b": 52},
            "legend": {"bgcolor": "rgba(0,0,0,0)", "font": {"size": th.legend_size + 1}},
        }
        if xlabel:
            layout_kw["xaxis_title"] = xlabel
        if ylabel:
            layout_kw["yaxis_title"] = ylabel
        if extra_layout:
            layout_kw.update(extra_layout)
        fig.update_layout(**layout_kw)
        return CadwFigure(backend="plotly", fig=fig)

_PLOT_REGISTRY: dict[str, dict[str, Any]] = {}

def register_plot(
    name: str,
    *,
    matplotlib_fn: Optional[Any] = None,
    plotly_fn: Optional[Any] = None,
    echarts_fn: Optional[Any] = None,
) -> None:
    """Register a custom plot renderer accessible via df.plot.<name>(), df.plot.plotly.<name>(), and df.plot.echarts.<name>()."""
    entry = _PLOT_REGISTRY.setdefault(str(name), {})
    if matplotlib_fn is not None:
        entry["matplotlib"] = matplotlib_fn
    if plotly_fn is not None:
        entry["plotly"] = plotly_fn
    if echarts_fn is not None:
        entry["echarts"] = echarts_fn

def get_registered_plot(name: str, backend: str) -> Optional[Any]:
    return _PLOT_REGISTRY.get(str(name), {}).get(str(backend))
