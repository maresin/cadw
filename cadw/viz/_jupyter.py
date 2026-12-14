"""Jupyter-compatible figure wrapper for Matplotlib (fig, ax) and Plotly go.Figure."""
from __future__ import annotations

import io
from pathlib import Path
from typing import Any, Optional

class CadwFigure:
    """Unified Jupyter-ready figure wrapper supporting _repr_png_, _repr_html_, and tuple unpacking."""

    def __init__(self, *, backend: str, fig: Any, ax: Any = None) -> None:
        self.backend = str(backend)
        self.fig = fig
        self.ax = ax
        if self.backend == "matplotlib" and fig is not None:
            # Prevent matplotlib_inline from double-rendering the open figure alongside _repr_png_
            try:
                import matplotlib.pyplot as plt
                plt.close(fig)
            except Exception:
                pass

    def __iter__(self):
        if self.backend == "matplotlib":
            yield self.fig
            yield self.ax
        else:
            yield self.fig

    def __getattr__(self, name: str) -> Any:
        # Never proxy IPython display hooks (_ipython_display_, _repr_mimebundle_) to go.Figure
        if name.startswith("_"):
            raise AttributeError(name)
        return getattr(self.fig, name)

    def to_png_bytes(self, *, dpi: int = 120) -> bytes:
        if self.backend == "matplotlib":
            buf = io.BytesIO()
            self.fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight")
            return buf.getvalue()
        if hasattr(self.fig, "to_image"):
            return bytes(self.fig.to_image(format="png"))
        raise TypeError(f"to_png_bytes is not supported for backend={self.backend!r} without kaleido")

    def to_html(self, *, include_plotlyjs: str | bool = "cdn") -> str:
        if self.backend == "plotly":
            return str(self.fig.to_html(include_plotlyjs=include_plotlyjs, full_html=False))
        import base64
        b64 = base64.b64encode(self.to_png_bytes()).decode("ascii")
        return f'<img src="data:image/png;base64,{b64}" />'

    def _repr_png_(self) -> Optional[bytes]:
        if self.backend == "matplotlib":
            return self.to_png_bytes()
        return None

    def _repr_html_(self) -> Optional[str]:
        if self.backend == "plotly":
            return self.to_html(include_plotlyjs="cdn")
        return None

    def save(self, path: str | Path, *, dpi: int = 150) -> Path:
        out = Path(path)
        if self.backend == "matplotlib":
            self.fig.savefig(out, dpi=dpi, bbox_inches="tight")
        elif self.backend == "plotly":
            if out.suffix.lower() in (".html", ".htm"):
                self.fig.write_html(str(out))
            else:
                self.fig.write_image(str(out))
        return out
