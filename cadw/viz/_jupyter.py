"""Jupyter-compatible figure wrapper for Matplotlib, Plotly, and Apache ECharts."""
from __future__ import annotations

import base64
import io
import json
import uuid
from pathlib import Path
from typing import Any, Optional

_ECHARTS_CDN = "https://jsdelivr.net"

class CadwFigure:
    """Unified Jupyter-ready figure wrapper supporting _repr_png_, _repr_html_, and tuple unpacking."""

    def __init__(self, *, backend: str, fig: Any, ax: Any = None, height: int = 400) -> None:
        self.backend = str(backend)
        self.fig = fig
        self.ax = ax
        self.height = int(height)
        if self.backend == "matplotlib" and fig is not None:
            try:
                import matplotlib.pyplot as plt
                plt.close(fig)
            except Exception:
                pass

    @property
    def option(self) -> dict[str, Any]:
        """Return raw ECharts option dict when backend == 'echarts'."""
        if self.backend == "echarts" and isinstance(self.fig, dict):
            return self.fig
        raise AttributeError("option is only available for backend='echarts'")

    def __iter__(self):
        if self.backend == "matplotlib":
            yield self.fig
            yield self.ax
        else:
            yield self.fig

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(name)
        if isinstance(self.fig, dict):
            raise AttributeError(name)
        return getattr(self.fig, name)

    def to_png_bytes(self, *, dpi: int = 130) -> bytes:
        if self.backend == "matplotlib":
            buf = io.BytesIO()
            self.fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight")
            return buf.getvalue()
        if hasattr(self.fig, "to_image"):
            return bytes(self.fig.to_image(format="png"))
        raise TypeError(f"to_png_bytes is not supported for backend={self.backend!r}")

    def _render_echarts_html(self, *, full_html: bool = False) -> str:
        dom_id = f"cadw_ec_{uuid.uuid4().hex[:12]}"
        opt_json = json.dumps(self.fig, ensure_ascii=False)
        snippet = f"""<div id="{dom_id}" style="width:100%;height:{self.height}px;border-radius:10px;overflow:hidden;"></div>
<script>
(function() {{
  function initChart() {{
    var el = document.getElementById("{dom_id}");
    if (!el || !window.echarts) return;
    var chart = window.echarts.init(el);
    chart.setOption({opt_json});
    window.addEventListener("resize", function() {{ chart.resize(); }});
  }}
  if (window.echarts) {{
    initChart();
  }} else {{
    var existing = document.querySelector('script[data-cadw-echarts="1"]');
    if (existing) {{
      existing.addEventListener("load", initChart);
    }} else {{
      var s = document.createElement("script");
      s.src = "{_ECHARTS_CDN}";
      s.setAttribute("data-cadw-echarts", "1");
      s.onload = initChart;
      document.head.appendChild(s);
    }}
  }}
}})();
</script>"""
        if full_html:
            return f"<!DOCTYPE html><html><head><meta charset='utf-8'></head><body style='margin:16px;'>{snippet}</body></html>"
        return snippet

    def to_html(self, *, include_plotlyjs: str | bool = "cdn") -> str:
        if self.backend == "echarts":
            return self._render_echarts_html(full_html=False)
        if self.backend == "plotly":
            return str(self.fig.to_html(include_plotlyjs=include_plotlyjs, full_html=False))
        b64 = base64.b64encode(self.to_png_bytes()).decode("ascii")
        return f'<img src="data:image/png;base64,{b64}" />'

    def _repr_png_(self) -> Optional[bytes]:
        if self.backend == "matplotlib":
            return self.to_png_bytes()
        return None

    def _repr_html_(self) -> Optional[str]:
        if self.backend in ("plotly", "echarts"):
            return self.to_html(include_plotlyjs="cdn")
        return None

    def save(self, path: str | Path, *, dpi: int = 150) -> Path:
        out = Path(path)
        if self.backend == "echarts":
            if out.suffix.lower() == ".json":
                out.write_text(json.dumps(self.fig, indent=2, ensure_ascii=False), encoding="utf-8")
            else:
                out.write_text(self._render_echarts_html(full_html=True), encoding="utf-8")
        elif self.backend == "matplotlib":
            self.fig.savefig(out, dpi=dpi, bbox_inches="tight")
        elif self.backend == "plotly":
            if out.suffix.lower() in (".html", ".htm"):
                self.fig.write_html(str(out))
            else:
                self.fig.write_image(str(out))
        return out
