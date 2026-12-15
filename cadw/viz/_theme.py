"""Modern refined visual theme and typography configuration for CADW visualizations."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

@dataclass(frozen=True)
class CadwPlotTheme:
    name: str = "cadw_light"
    primary: str = "#3B82F6"
    secondary: str = "#10B981"
    accent: str = "#F59E0B"
    danger: str = "#EF4444"
    muted: str = "#94A3B8"
    bg_color: str = "#FFFFFF"
    card_color: str = "#F8FAFC"
    text_color: str = "#1E293B"
    subtext_color: str = "#64748B"
    grid_color: str = "#E2E8F0"
    grid_alpha: float = 0.55
    font_family: str = "Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', 'DejaVu Sans', sans-serif"
    title_size: int = 13
    label_size: int = 10
    tick_size: int = 9
    figsize: tuple[float, float] = (7.4, 3.9)
    dpi: int = 130
    plotly_template: str = "plotly_white"
    palette: tuple[str, ...] = field(
        default=(
            "#3B82F6",  # Blue
            "#10B981",  # Emerald
            "#F59E0B",  # Amber
            "#8B5CF6",  # Violet
            "#EC4899",  # Pink
            "#06B6D4",  # Cyan
            "#F97316",  # Orange
            "#6366F1",  # Indigo
        )
    )

CADW_LIGHT = CadwPlotTheme()

CADW_DARK = CadwPlotTheme(
    name="cadw_dark",
    primary="#60A5FA",
    secondary="#34D399",
    accent="#FBBF24",
    danger="#F87171",
    muted="#64748B",
    bg_color="#0F172A",
    card_color="#1E293B",
    text_color="#F1F5F9",
    subtext_color="#94A3B8",
    grid_color="#1E293B",
    grid_alpha=0.70,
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
