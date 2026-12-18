"""Unified design tokens, palettes, continuous colormaps, and formatters for CADW visualizations."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

@dataclass(frozen=True)
class CadwPlotTheme:
    name: str = "cadw_light"
    # Semantic & discrete 6-color palette (VS Code Modern / Catppuccin inspired, colorblind-safe)
    primary: str = "#3B82F6"    # Bright Blue
    secondary: str = "#14B8A6"  # Teal
    accent: str = "#F59E0B"     # Amber
    danger: str = "#F43F5E"     # Coral Rose
    muted: str = "#64748B"      # Slate Gray
    # Environment colors (transparent canvas blends seamlessly into VS Code & JupyterLab)
    bg_color: str = "#FFFFFF"
    transparent_bg: bool = True
    card_color: str = "#F8FAFC"
    text_color: str = "#0F172A"
    subtext_color: str = "#475569"
    grid_color: str = "#94A3B8"
    grid_alpha: float = 0.65
    # Continuous color scales (Sequential & Diverging) aligned with discrete tokens
    sequential_stops: tuple[str, ...] = ("#DBEAFE", "#3B82F6", "#1E3A8A")
    diverging_stops: tuple[str, ...] = ("#2563EB", "#F8FAFC", "#E11D48")
    density_stops: tuple[str, ...] = ("#EFF6FF", "#3B82F6", "#14B8A6", "#7C3AED")
    # Typography
    font_family: str = "Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', 'DejaVu Sans', sans-serif"
    title_size: int = 13
    label_size: int = 10
    tick_size: int = 9
    legend_size: int = 9
    # Geometry & spacing tokens
    figsize: tuple[float, float] = (7.4, 4.0)
    dpi: int = 130
    line_width: float = 2.0
    grid_width: float = 0.9
    marker_size: float = 5.5
    fill_alpha: float = 0.28
    bar_width: float = 0.60
    bar_radius: int = 5
    tick_pad: int = 5
    plotly_template: str = "plotly_white"
    date_locale: str = "en"
    truncate_labels: bool = False
    palette: tuple[str, ...] = field(
        default=(
            "#3B82F6",  # 1. Bright Blue
            "#14B8A6",  # 2. Teal
            "#F43F5E",  # 3. Coral Rose
            "#A855F7",  # 4. Purple
            "#F59E0B",  # 5. Amber
            "#64748B",  # 6. Slate Gray
        )
    )

    def mpl_density_cmap(self) -> Any:
        from matplotlib.colors import LinearSegmentedColormap
        return LinearSegmentedColormap.from_list(f"{self.name}_density", list(self.density_stops), N=256)

    def plotly_density_scale(self) -> list[list[Any]]:
        n = len(self.density_stops)
        return [[round(i / max(1, n - 1), 4), c] for i, c in enumerate(self.density_stops)]

    def mpl_sequential_cmap(self):
        from matplotlib.colors import LinearSegmentedColormap
        return LinearSegmentedColormap.from_list(f"{self.name}_seq", list(self.sequential_stops))

    def mpl_diverging_cmap(self):
        from matplotlib.colors import LinearSegmentedColormap
        return LinearSegmentedColormap.from_list(f"{self.name}_div", list(self.diverging_stops))

    def plotly_sequential_scale(self) -> list[list[Any]]:
        n = len(self.sequential_stops)
        return [[i / max(1, n - 1), c] for i, c in enumerate(self.sequential_stops)]

    def plotly_diverging_scale(self) -> list[list[Any]]:
        n = len(self.diverging_stops)
        return [[i / max(1, n - 1), c] for i, c in enumerate(self.diverging_stops)]

CADW_LIGHT = CadwPlotTheme()

CADW_DARK = CadwPlotTheme(
    name="cadw_dark",
    primary="#3B82F6",
    secondary="#14B8A6",
    accent="#F59E0B",
    danger="#F43F5E",
    muted="#64748B",
    bg_color="#1E1E1E",
    transparent_bg=False,
    card_color="#1E293B",
    text_color="#F1F5F9",
    subtext_color="#CBD5E1",
    grid_color="#475569",
    grid_alpha=0.72,
    sequential_stops=("#1E293B", "#2563EB", "#38BDF8"),
    diverging_stops=("#3B82F6", "#1E293B", "#F43F5E"),
    density_stops=("#1E293B", "#2563EB", "#14B8A6", "#C084FC"),
    plotly_template="plotly_dark",
)

CADW_SCIENTIFIC = CadwPlotTheme(
    name="cadw_scientific",
    primary="#0072B2",
    secondary="#009E73",
    accent="#E69F00",
    danger="#D55E00",
    muted="#7F7F7F",
    palette=(
        "#0072B2",
        "#009E73",
        "#E69F00",
        "#CC79A7",
        "#56B4E9",
        "#D55E00",
    ),
)

_ACTIVE_THEME: CadwPlotTheme = CADW_LIGHT

def get_theme() -> CadwPlotTheme:
    return _ACTIVE_THEME

def set_theme(theme: str | CadwPlotTheme, *, transparent: Optional[bool] = None, truncate_labels: Optional[bool] = None) -> CadwPlotTheme:
    global _ACTIVE_THEME
    if isinstance(theme, CadwPlotTheme):
        chosen = theme
    elif str(theme).lower() in ("light", "cadw_light"):
        chosen = CADW_LIGHT
    elif str(theme).lower() in ("dark", "cadw_dark"):
        chosen = CADW_DARK
    elif str(theme).lower() in ("scientific", "cadw_scientific", "okabe_ito"):
        chosen = CADW_SCIENTIFIC
    else:
        raise ValueError(f"Unknown theme {theme!r}; expected 'light', 'dark', 'scientific', or CadwPlotTheme")
    if transparent is not None or truncate_labels is not None:
        from dataclasses import replace
        kw_rep: dict[str, Any] = {}
        if transparent is not None:
            kw_rep["transparent_bg"] = bool(transparent)
        if truncate_labels is not None:
            kw_rep["truncate_labels"] = bool(truncate_labels)
        chosen = replace(chosen, **kw_rep)
    _ACTIVE_THEME = chosen
    return _ACTIVE_THEME

def format_label(col_or_text: Optional[str]) -> str:
    """Humanize snake_case column names while preserving explicit custom labels."""
    if not col_or_text:
        return ""
    s = str(col_or_text).strip()
    if " " in s or any(ch.isupper() for ch in s):
        return s
    return " ".join(part.capitalize() for part in s.split("_") if part)

def format_number(val: float, *, precision: int = 2) -> str:
    """Format large numbers with compact SI suffixes (K, M, B)."""
    av = abs(float(val))
    if av >= 1e9:
        return f"{val / 1e9:.{precision}f}B"
    if av >= 1e6:
        return f"{val / 1e6:.{precision}f}M"
    if av >= 1e4:
        return f"{val / 1e3:.1f}K"
    if av >= 100.0 or float(val).is_integer():
        return f"{val:,.0f}"
    return f"{val:.{precision}f}"

def format_pct(val: float, *, precision: int = 1) -> str:
    pct = val * 100.0 if abs(val) <= 1.0 else val
    return f"{pct:.{precision}f}%"

def resolve_col_and_label(spec: Any) -> tuple[str, str]:
    """Accept 'col' or {'col': 'Display Label'} and return (raw_col, formatted_label)."""
    if isinstance(spec, dict):
        if not spec:
            raise ValueError("Empty column alias dict")
        k, v = next(iter(spec.items()))
        return str(k), str(v)
    col = str(spec)
    return col, format_label(col)
