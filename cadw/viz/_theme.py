"""Unified visual theme and typography configuration for CADW visualizations."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

@dataclass(frozen=True)
class CadwPlotTheme:
    name: str = "cadw_light"
    primary: str = "#2563EB"
    secondary: str = "#0D9488"
    accent: str = "#F59E0B"
    danger: str = "#DC2626"
    muted: str = "#64748B"
    bg_color: str = "#FFFFFF"
    text_color: str = "#0F172A"
    grid_color: str = "#CBD5E1"
    grid_alpha: float = 0.35
    font_family: str = "DejaVu Sans, Arial, sans-serif"
    title_size: int = 12
    label_size: int = 10
    tick_size: int = 9
    figsize: tuple[float, float] = (7.2, 3.8)
    dpi: int = 120
    plotly_template: str = "plotly_white"
    palette: tuple[str, ...] = field(
        default=(
            "#2563EB",
            "#0D9488",
            "#F59E0B",
            "#7C3AED",
            "#EC4899",
            "#059669",
            "#EA580C",
            "#4F46E5",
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
    text_color="#F8FAFC",
    grid_color="#334155",
    grid_alpha=0.45,
    plotly_template="plotly_dark",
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
    else:
        raise ValueError(f"Unknown theme {theme!r}; expected 'light', 'dark', or CadwPlotTheme")
    return _ACTIVE_THEME

def format_label(col_or_text: Optional[str]) -> str:
    """Humanize snake_case column names while preserving explicit custom labels."""
    if not col_or_text:
        return ""
    s = str(col_or_text).strip()
    if " " in s or any(ch.isupper() for ch in s):
        return s
    return " ".join(part.capitalize() for part in s.split("_") if part)
