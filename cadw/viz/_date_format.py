"""Smart multi-scale date/time axis formatting and period boundary highlighting for CADW plots."""
from __future__ import annotations

import datetime as dt
from typing import Any, Optional

_EN_MONTHS = ("", "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")

def compute_date_tick_budget(figsize: tuple[float, float] = (7.4, 4.0), tick_size: int = 9) -> tuple[int, int]:
    """Compute (minticks, maxticks) so horizontal date labels (~8 chars) never collide."""
    w_in = max(3.2, float(figsize[0]))
    char_w_in = (tick_size * 0.58) / 72.0
    label_slot_in = max(0.75, 11.5 * char_w_in)
    max_ticks = max(4, min(9, int((w_in * 0.88) // label_slot_in)))
    min_ticks = max(3, max_ticks - 2)
    return min_ticks, max_ticks

def _format_dt_english(d: dt.datetime, fmt: str) -> str:
    mon = _EN_MONTHS[d.month]
    out = (
        fmt.replace("%b", mon)
           .replace("%Y", f"{d.year:04d}")
           .replace("%y", f"{d.year % 100:02d}")
           .replace("%d", f"{d.day:02d}")
           .replace("%H", f"{d.hour:02d}")
           .replace("%M", f"{d.minute:02d}")
           .replace("%S", f"{d.second:02d}")
    )
    return out

def _format_dt_localized(d: dt.datetime, fmt: str, date_locale: str) -> str:
    loc = str(date_locale or "en").strip()
    if loc.lower() in ("en", "en_us", "en_gb", "c", "posix"):
        return _format_dt_english(d, fmt)
    try:
        from babel.dates import format_datetime  # type: ignore[import-not-found]
        babel_fmt = (
            fmt.replace("%Y", "yyyy")
               .replace("%y", "yy")
               .replace("%b", "MMM")
               .replace("%d", "dd")
               .replace("%H", "HH")
               .replace("%M", "mm")
               .replace("%S", "ss")
        )
        return str(format_datetime(d, format=babel_fmt, locale=loc))
    except Exception:
        return _format_dt_english(d, fmt)

def apply_cadw_date_axis(
    ax: Any,
    theme: Any,
    *,
    figsize: tuple[float, float] = (7.4, 4.0),
    highlight_boundaries: bool = True,
    draw_period_dividers: bool = True,
) -> bool:
    """Configure horizontal ConciseDateFormatter with letter months (e.g., '17 Dec', 'Jan 2026') and period dividers."""
    import matplotlib.dates as mdates

    major_loc = ax.xaxis.get_major_locator()
    major_fmt = ax.xaxis.get_major_formatter()
    conv = ax.xaxis.get_converter() if hasattr(ax.xaxis, "get_converter") else None
    is_date_conv = conv is not None and "Date" in type(conv).__name__
    if not is_date_conv and not isinstance(major_loc, mdates.DateLocator) and not isinstance(
        major_fmt, (mdates.DateFormatter, mdates.AutoDateFormatter, mdates.ConciseDateFormatter)
    ):
        return False

    minticks, maxticks = compute_date_tick_budget(figsize, getattr(theme, "tick_size", 9))
    locator = mdates.AutoDateLocator(minticks=minticks, maxticks=maxticks)
    ax.xaxis.set_major_locator(locator)

    # Letter-based formats (no ambiguous MM-DD numeric dates)
    formats = [
        "%Y",        # >= 1 year
        "%b",        # >= 1 month
        "%d %b",     # >= 1 day
        "%H:%M",     # >= 1 hour
        "%H:%M",     # >= 1 minute
        "%H:%M:%S",  # < 1 minute
    ]
    zero_formats = [
        "%Y",        # year boundary
        "%b %Y",     # Jan -> 'Jan 2026'
        "%b %Y",     # 1st of month -> 'Mar 2026'
        "%d %b",     # 00:00 midnight -> '17 Dec'
        "%H:%M",     # top of hour
        "%H:%M",     # top of minute
    ]

    date_locale = getattr(theme, "date_locale", "en")

    class _CadwConciseDateFormatter(mdates.ConciseDateFormatter):
        def format_ticks(self, values):
            labels = super().format_ticks(values)
            if str(date_locale).lower() in ("en", "en_us", "en_gb", "c", "posix"):
                return labels
            out: list[str] = []
            for x_val, raw_lbl in zip(values, labels):
                lbl = raw_lbl
                try:
                    dt_obj = mdates.num2date(float(x_val))
                    for idx_m in range(1, 13):
                        en_m = _EN_MONTHS[idx_m]
                        if en_m in lbl:
                            loc_m = _format_dt_localized(dt_obj, "%b", date_locale)
                            lbl = lbl.replace(en_m, loc_m, 1)
                            break
                except Exception:
                    pass
                out.append(lbl)
            return out

    concise = _CadwConciseDateFormatter(
        locator,
        formats=formats,
        zero_formats=zero_formats,
        show_offset=False,
    )
    ax.xaxis.set_major_formatter(concise)
    ax.tick_params(axis="x", rotation=0)
    for lbl in ax.get_xticklabels():
        lbl.set_horizontalalignment("center")

    if highlight_boundaries or draw_period_dividers:
        try:
            ticks = [t for t in ax.get_xticks() if ax.get_xlim()[0] <= t <= ax.get_xlim()[1]]
            tick_labels = concise.format_ticks(ticks)
            for t_val, t_str, txt_artist in zip(ticks, tick_labels, ax.get_xticklabels()):
                # Boundary ticks contain a space ('17 Dec', 'Jan 2026') or 4-digit year ('2026')
                is_boundary = (" " in t_str) or (len(t_str) == 4 and t_str.isdigit())
                if is_boundary:
                    if highlight_boundaries:
                        txt_artist.set_fontweight("bold")
                        txt_artist.set_color(getattr(theme, "text_color", "#F1F5F9"))
                    if draw_period_dividers:
                        ax.axvline(
                            t_val,
                            color=getattr(theme, "grid_color", "#475569"),
                            linestyle=":",
                            linewidth=0.9,
                            alpha=0.85,
                            zorder=1,
                        )
        except Exception:
            pass

    return True

def plotly_date_tickformatstops() -> list[dict[str, Any]]:
    """Matching multi-scale date tickformatstops for Plotly axes."""
    return [
        {"dtickrange": [None, 60_000], "value": "%H:%M:%S"},
        {"dtickrange": [60_000, 86_400_000], "value": "%H:%M\n%d %b"},
        {"dtickrange": [86_400_000, 2_592_000_000], "value": "%d %b"},
        {"dtickrange": [2_592_000_000, 31_536_000_000], "value": "%b %Y"},
        {"dtickrange": [31_536_000_000, None], "value": "%Y"},
    ]
