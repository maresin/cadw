"""Comprehensive visual design system, formatters, and themes for CADW visualizations."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

@dataclass(frozen=True)
class CadwPlotTheme:
    name: str = "cadw_light"
    # Semantic & categorical colors
    primary: str = "#2563EB"
    secondary: str = "#0D9488"
    accent: str = "#D97706"
    danger: str = "#DC2626"
    muted: str = "#64748B"
    bg_color: str = "#FFFFFF"
    card_color: str = "#F8FAFC"
    text_color: str = "#0F172A"
    subtext_color: str = "#475569"
    grid_color: str = "#E2E8F0"
    grid_alpha: float = 0.60
    # Typography
    font_family: str = "Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', 'DejaVu Sans', sans-serif"
    title_size: int = 13
    label_size: int = 10
    tick_size: int = 9
    legend_size: int = 9
    # Geometry & spacing tokens
    figsize: tuple[float, float] = (7.4, 4.0)
    dpi: int = 130
    line_width: float = 2.1
    marker_size: float = 5.5
    fill_alpha: float = 0.20
    bar_width: float = 0.60
    bar_radius: int = 5
    tick_pad: int = 5
    plotly_template: str = "plotly_white"
    palette: tuple[str, ...] = field(
        default=(
            "#2563EB",  # Royal Blue
            "#0D9488",  # Teal
            "#D97706",  # Amber
            "#7C3AED",  # Violet
            "#DB2777",  # Rose
            "#0891B2",  # Cyan
            "#EA580C",  # Orange
            "#4F46E5",  # Indigo
        )
    )

CADW_LIGHT = CadwPlotTheme()

CADW_DARK = CadwPlotTheme(
    name="cadw_dark",
    primary="#60A5FA",
    secondary="#2DD4BF",
    accent="#FBBF24",
    danger="#F87171",
    muted="#94A3B8",
    bg_color="#0F172A",
    card_color="#1E293B",
    text_color="#F8FAFC",
    subtext_color="#CBD5E1",
    grid_color="#1E293B",
    grid_alpha=0.75,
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
        "#0072B2",  # Okabe-Ito Blue
        "#009E73",  # Bluish Green
        "#E69F00",  # Orange
        "#CC79A7",  # Reddish Purple
        "#56B4E9",  # Sky Blue
        "#D55E00",  # Vermillion
        "#F0E442",  # Yellow
        "#333333",  # Charcoal
    ),
)

_ACTIVE_THEME: CadwPlotTheme = CADW_LIGHT

def get_theme() -> CadwPlotTheme:
    return _ACTIVE_THEME

def set_theme(theme: str | CadwPlotTheme) -> CadwPlotTheme:
    global _ACTIVE_THEME
    if isinstance(theme, CadwPlotTheme):
        _ACTIVE_THEME = theme
    elif str(theme).lower() in ("light", "cadw_light"):
        _ACTIVE_THEME = CADW_LIGHT
    elif str(theme).lower() in ("dark", "cadw_dark"):
        _ACTIVE_THEME = CADW_DARK
    elif str(theme).lower() in ("scientific", "cadw_scientific", "okabe_ito"):
        _ACTIVE_THEME = CADW_SCIENTIFIC
    else:
        raise ValueError(f"Unknown theme {theme!r}; expected 'light', 'dark', 'scientific', or CadwPlotTheme")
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
    """Format large numbers with compact SI suffixes (K, M, B) for clean axis/bar labels."""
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
    """Format a [0, 1] ratio or [0, 100] percentage cleanly."""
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
