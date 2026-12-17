"""Jupyter-compatible figure wrapper for Matplotlib, Plotly, and Offline-First Apache ECharts."""
from __future__ import annotations

import base64
import io
import json
import uuid
from pathlib import Path
from typing import Any, Optional

_ECHARTS_CDN = "https://jsdelivr.net"

_OFFLINE_SVG_PART1 = r"""
window.__cadwRenderEChartsSVG = function(el, opt) {
  var W = Math.max(540, el.clientWidth || 720);
  var H = Math.max(320, el.clientHeight || 400);
  var bg = opt.backgroundColor || "#FFFFFF";
  var palette = opt.color || ["#3B82F6", "#10B981", "#F59E0B", "#8B5CF6", "#EC4899", "#06B6D4"];
  var txtCol = (opt.textStyle && opt.textStyle.color) || "#1E293B";
  var subCol = (opt.xAxis && opt.xAxis.axisLabel && opt.xAxis.axisLabel.color) || "#94A3B8";
  var y0Obj = Array.isArray(opt.yAxis) ? opt.yAxis[0] : opt.yAxis;
  var gridCol = (y0Obj && y0Obj.splitLine && y0Obj.splitLine.lineStyle && y0Obj.splitLine.lineStyle.color) || "#94A3B8";
  var titleText = (opt.title && opt.title.text) || "";
  var padL = 68, padR = 64, padT = 62, padB = 54;
  var plotW = W - padL - padR;
  var plotH = H - padT - padB;

  function esc(s) {
    return String(s == null ? "" : s).replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;");
  }

  var parts = ['<svg xmlns="http://w3.org" viewBox="0 0 ' + W + ' ' + H + '" style="width:100%;height:100%;background:' + bg + ';font-family:Inter,system-ui,sans-serif;">'];
  if (titleText) {
    parts.push('<text x="24" y="30" fill="' + txtCol + '" font-size="15" font-weight="600">' + esc(titleText) + '</text>');
  }

  var series = opt.series || [];

  if (series.length > 0 && series[0].type === "radar") {
    var inds = (opt.radar && opt.radar.indicator) || [];
    var profs = series[0].data || [];
    var cx = W * 0.44, cy = H * 0.55, radR = Math.min(W, H) * 0.31;
    var k = Math.max(3, inds.length);
    for (var ring = 1; ring <= 4; ring++) {
      var rr = radR * (ring / 4);
      var rPts = [];
      for (var i = 0; i < k; i++) {
        var ang = -Math.PI / 2 + (2 * Math.PI * i) / k;
        rPts.push((cx + rr * Math.cos(ang)).toFixed(1) + "," + (cy + rr * Math.sin(ang)).toFixed(1));
      }
      parts.push('<polygon fill="none" stroke="' + gridCol + '" stroke-dasharray="3,3" points="' + rPts.join(" ") + '"/>');
    }
    inds.forEach(function(ind, i) {
      var ang = -Math.PI / 2 + (2 * Math.PI * i) / k;
      var axX = cx + radR * Math.cos(ang), axY = cy + radR * Math.sin(ang);
      var lx = cx + (radR + 18) * Math.cos(ang), ly = cy + (radR + 16) * Math.sin(ang);
      parts.push('<line x1="' + cx.toFixed(1) + '" y1="' + cy.toFixed(1) + '" x2="' + axX.toFixed(1) + '" y2="' + axY.toFixed(1) + '" stroke="' + gridCol + '"/>');
      parts.push('<text x="' + lx.toFixed(1) + '" y="' + (ly + 4).toFixed(1) + '" text-anchor="middle" fill="' + txtCol + '" font-size="11" font-weight="600">' + esc(ind.name) + '</text>');
    });
    profs.forEach(function(p, pIdx) {
      var col = palette[pIdx % palette.length];
      var poly = [];
      (p.value || []).forEach(function(v, i) {
        var mx = Math.max(1e-6, Number(inds[i] && inds[i].max) || 1);
        var ratio = Math.min(1.0, Math.max(0.0, Number(v) / mx));
        var ang = -Math.PI / 2 + (2 * Math.PI * i) / k;
        poly.push((cx + radR * ratio * Math.cos(ang)).toFixed(1) + "," + (cy + radR * ratio * Math.sin(ang)).toFixed(1));
      });
      if (poly.length > 2) {
        parts.push('<polygon fill="' + col + '" fill-opacity="0.18" stroke="' + col + '" stroke-width="2.2" points="' + poly.join(" ") + '"><title>' + esc(p.name) + '</title></polygon>');
      }
      var lyLeg = 72 + pIdx * 20;
      parts.push('<rect x="' + (W - 145) + '" y="' + (lyLeg - 9) + '" width="12" height="12" rx="3" fill="' + col + '"/>');
      parts.push('<text x="' + (W - 127) + '" y="' + lyLeg + '" fill="' + txtCol + '" font-size="11">' + esc(p.name) + '</text>');
    });
    parts.push('</svg>');
    el.innerHTML = parts.join("");
    return;
  }

  if (series.length > 0 && series[0].type === "treemap") {
    var nodes = series[0].data || [];
    var totT = 0;
    nodes.forEach(function(nd) { totT += Math.max(0, Number(nd.value) || 0); });
    totT = Math.max(1e-6, totT);
    var curX = padL;
    nodes.forEach(function(nd, idx) {
      var wNode = plotW * (Math.max(0, Number(nd.value) || 0) / totT);
      var col = palette[idx % palette.length];
      parts.push('<rect x="' + curX.toFixed(1) + '" y="' + padT + '" width="' + Math.max(2, wNode - 4).toFixed(1) + '" height="' + plotH + '" rx="6" fill="' + col + '" opacity="0.88"><title>' + esc(nd.name) + ': ' + nd.value + '</title></rect>');
      if (wNode > 44) {
        parts.push('<text x="' + (curX + 8).toFixed(1) + '" y="' + (padT + 20) + '" fill="#FFFFFF" font-size="12" font-weight="600">' + esc(nd.name) + '</text>');
      }
      var kids = nd.children || [];
      var curY = padT + 28;
      var remH = Math.max(10, plotH - 32);
      var kTot = Math.max(1e-6, Number(nd.value) || 1);
      kids.forEach(function(ch) {
        var kh = remH * (Math.max(0, Number(ch.value) || 0) / kTot);
        if (kh > 14 && wNode > 36) {
          parts.push('<rect x="' + (curX + 5).toFixed(1) + '" y="' + curY.toFixed(1) + '" width="' + Math.max(2, wNode - 14).toFixed(1) + '" height="' + Math.max(2, kh - 3).toFixed(1) + '" rx="4" fill="#FFFFFF" fill-opacity="0.18" stroke="#FFFFFF" stroke-opacity="0.5"><title>' + esc(nd.name) + ' / ' + esc(ch.name) + ': ' + ch.value + '</title></rect>');
          parts.push('<text x="' + (curX + 10).toFixed(1) + '" y="' + (curY + 14).toFixed(1) + '" fill="#FFFFFF" font-size="11.5">' + esc(ch.name) + '</text>');
        }
        curY += kh;
      });
      curX += wNode;
    });
    parts.push('</svg>');
    el.innerHTML = parts.join("");
    return;
  }

  if (series.length > 0 && series[0].type === "sankey") {
    var sNodes = series[0].data || [];
    var sLinks = series[0].links || [];
    var posMap = {};
    var nCnt = Math.max(1, sNodes.length);
    sNodes.forEach(function(nd, idx) {
      var colIdx = idx % 3;
      var rowIdx = Math.floor(idx / 3);
      var nx = padL + (plotW - 90) * (colIdx / 2);
      var ny = padT + 24 + ((plotH - 50) / Math.max(1, Math.ceil(nCnt / 3))) * rowIdx;
      posMap[nd.name] = {x: nx, y: ny, c: palette[idx % palette.length]};
    });
    sLinks.forEach(function(lk) {
      var p1 = posMap[lk.source], p2 = posMap[lk.target];
      if (!p1 || !p2) return;
      var x1 = p1.x + 16, y1 = p1.y + 14, x2 = p2.x, y2 = p2.y + 14;
      var mx = (x1 + x2) / 2;
      parts.push('<path d="M ' + x1 + ' ' + y1 + ' C ' + mx + ' ' + y1 + ', ' + mx + ' ' + y2 + ', ' + x2 + ' ' + y2 + '" fill="none" stroke="' + p1.c + '" stroke-opacity="0.35" stroke-width="5"><title>' + esc(lk.source) + ' -> ' + esc(lk.target) + ': ' + lk.value + '</title></path>');
    });
    sNodes.forEach(function(nd) {
      var p = posMap[nd.name];
      parts.push('<rect x="' + p.x + '" y="' + p.y + '" width="16" height="28" rx="3" fill="' + p.c + '"/>');
      parts.push('<text x="' + (p.x + 21) + '" y="' + (p.y + 18) + '" fill="' + txtCol + '" font-size="11" font-weight="600">' + esc(nd.name) + '</text>');
    });
    parts.push('</svg>');
    el.innerHTML = parts.join("");
    return;
  }

  if (series.length > 0 && series[0].type === "funnel") {
    var fItems = series[0].data || [];
    var maxF = 1;
    fItems.forEach(function(it) { maxF = Math.max(maxF, Number(it.value) || 0); });
    var rowH = Math.max(26, (plotH - 12) / Math.max(1, fItems.length));
    fItems.forEach(function(it, idx) {
      var val = Number(it.value) || 0;
      var bw = Math.max(40, plotW * 0.85 * (val / maxF));
      var bx = padL + (plotW - bw) / 2;
      var by = padT + idx * rowH;
      var col = palette[idx % palette.length];
      parts.push('<rect x="' + bx.toFixed(1) + '" y="' + by.toFixed(1) + '" width="' + bw.toFixed(1) + '" height="' + (rowH - 5).toFixed(1) + '" rx="6" fill="' + col + '" opacity="0.9"><title>' + esc(it.name) + ': ' + val + '</title></rect>');
      parts.push('<text x="' + (W / 2).toFixed(1) + '" y="' + (by + rowH * 0.56).toFixed(1) + '" text-anchor="middle" fill="#FFFFFF" font-size="12" font-weight="600">' + esc(it.name) + '</text>');
    });
    parts.push('</svg>');
    el.innerHTML = parts.join("");
    return;
  }

  if (series.length > 0 && series[0].type === "heatmap") {
    var xCats = (opt.xAxis && opt.xAxis.data) || [];
    var yCats = (opt.yAxis && opt.yAxis.data) || [];
    var nx = Math.max(1, xCats.length), ny = Math.max(1, yCats.length);
    var cw = plotW / nx, ch = plotH / ny;
    (series[0].data || []).forEach(function(cell) {
      var j = cell[0], i = cell[1], v = Number(cell[2]) || 0;
      var alpha = Math.min(0.95, Math.max(0.12, Math.abs(v)));
      var fill = v >= 0 ? "#3B82F6" : "#EF4444";
      var cx = padL + j * cw, cy = padT + i * ch;
      parts.push('<rect x="' + cx.toFixed(1) + '" y="' + cy.toFixed(1) + '" width="' + (cw - 2).toFixed(1) + '" height="' + (ch - 2).toFixed(1) + '" rx="4" fill="' + fill + '" fill-opacity="' + alpha.toFixed(2) + '"><title>' + esc(yCats[i]) + ' / ' + esc(xCats[j]) + ': ' + v + '</title></rect>');
      parts.push('<text x="' + (cx + cw / 2).toFixed(1) + '" y="' + (cy + ch / 2 + 4).toFixed(1) + '" text-anchor="middle" fill="' + txtCol + '" font-size="11" font-weight="600">' + v + '</text>');
    });
    xCats.forEach(function(lbl, j) {
      parts.push('<text x="' + (padL + (j + 0.5) * cw).toFixed(1) + '" y="' + (padT + plotH + 18).toFixed(1) + '" text-anchor="middle" fill="' + subCol + '" font-size="11">' + esc(lbl) + '</text>');
    });
    yCats.forEach(function(lbl, i) {
      parts.push('<text x="' + (padL - 8).toFixed(1) + '" y="' + (padT + (i + 0.5) * ch + 4).toFixed(1) + '" text-anchor="end" fill="' + subCol + '" font-size="11">' + esc(lbl) + '</text>');
    });
    parts.push('</svg>');
    el.innerHTML = parts.join("");
    return;
  }
"""

_OFFLINE_SVG_PART2 = r"""
  var xAxis = Array.isArray(opt.xAxis) ? opt.xAxis[0] : (opt.xAxis || {});
  var yAxes = Array.isArray(opt.yAxis) ? opt.yAxis : [opt.yAxis || {}];
  var xCats = xAxis.data || [];
  var isCatX = xAxis.type === "category" || xCats.length > 0;

  var minY0 = 0, maxY0 = 1e-9, minX = 0, maxX = Math.max(1, xCats.length - 1);
  var hasY0 = false, hasX = isCatX;
  series.forEach(function(s) {
    if ((s.yAxisIndex || 0) !== 0 || s.name === "Base") return;
    (s.data || []).forEach(function(d) {
      var val = (d && typeof d === "object" && !Array.isArray(d)) ? Number(d.value) : (Array.isArray(d) ? Number(d[1]) : Number(d));
      if (!isNaN(val)) {
        if (!hasY0) { minY0 = Math.min(0, val); maxY0 = val; hasY0 = true; }
        else { minY0 = Math.min(minY0, val); maxY0 = Math.max(maxY0, val); }
      }
      if (!isCatX && Array.isArray(d)) {
        var xv = Number(d[0]);
        if (!isNaN(xv)) {
          if (!hasX) { minX = xv; maxX = xv; hasX = true; }
          else { minX = Math.min(minX, xv); maxX = Math.max(maxX, xv); }
        }
      }
    });
  });
  if (maxY0 <= minY0) maxY0 = minY0 + 1;
  maxY0 = maxY0 * 1.12;
  if (maxX <= minX) maxX = minX + 1;

  for (var g = 0; g <= 4; g++) {
    var gy = padT + plotH * (1 - g / 4);
    var gv = minY0 + (maxY0 - minY0) * (g / 4);
    parts.push('<line x1="' + padL + '" y1="' + gy.toFixed(1) + '" x2="' + (padL + plotW) + '" y2="' + gy.toFixed(1) + '" stroke="' + gridCol + '" stroke-width="0.8" stroke-opacity="0.65" stroke-dasharray="3,3"/>');
    parts.push('<text x="' + (padL - 8) + '" y="' + (gy + 4).toFixed(1) + '" text-anchor="end" fill="' + subCol + '" font-size="11.5">' + gv.toFixed(1) + '</text>');
    if (yAxes.length > 1) {
      var gv2 = (yAxes[1].max || 100) * (g / 4);
      parts.push('<text x="' + (padL + plotW + 8) + '" y="' + (gy + 4).toFixed(1) + '" text-anchor="start" fill="' + subCol + '" font-size="11.5">' + gv2.toFixed(0) + '%</text>');
    }
  }

  function mapX(idx, xv) {
    if (isCatX) return padL + (plotW / Math.max(1, xCats.length)) * (idx + 0.5);
    return padL + plotW * ((xv - minX) / (maxX - minX));
  }
  function mapY(val, yIdx) {
    if (yIdx === 1 && yAxes.length > 1) {
      var mx2 = Number(yAxes[1].max) || 110;
      return padT + plotH * (1 - Math.max(0, Math.min(mx2, val)) / mx2);
    }
    return padT + plotH * (1 - (val - minY0) / (maxY0 - minY0));
  }

  series.forEach(function(s, sIdx) {
    if (s.name === "Base") return;
    var yIdx = s.yAxisIndex || 0;
    var sCol = (s.lineStyle && s.lineStyle.color) || (s.itemStyle && s.itemStyle.color) || palette[sIdx % palette.length];
    var data = s.data || [];
    if (s.type === "bar") {
      var slotW = plotW / Math.max(1, data.length);
      var barW = Math.min(44, slotW * 0.62);
      var yZero = mapY(0, yIdx);
      data.forEach(function(d, idx) {
        if (d === "-" || d == null) return;
        var val = (typeof d === "object") ? Number(d.value) : Number(d);
        var cItem = (typeof d === "object" && d.itemStyle && d.itemStyle.color) || sCol;
        var cx = mapX(idx, idx) - barW / 2;
        var cy = mapY(val, yIdx);
        var bh = Math.max(2, Math.abs(yZero - cy));
        parts.push('<rect x="' + cx.toFixed(1) + '" y="' + Math.min(cy, yZero).toFixed(1) + '" width="' + barW.toFixed(1) + '" height="' + bh.toFixed(1) + '" rx="5" fill="' + cItem + '"><title>' + esc(xCats[idx] || idx) + ': ' + val + '</title></rect>');
      });
    } else if (s.type === "line") {
      var pts = [];
      data.forEach(function(d, idx) {
        var xv = Array.isArray(d) ? Number(d[0]) : idx;
        var yv = Array.isArray(d) ? Number(d[1]) : Number(d);
        if (isNaN(yv)) return;
        var px = mapX(idx, xv), py = mapY(yv, yIdx);
        pts.push(px.toFixed(1) + "," + py.toFixed(1));
        if (s.label && s.label.show) {
          parts.push('<circle cx="' + px.toFixed(1) + '" cy="' + py.toFixed(1) + '" r="4" fill="' + sCol + '"/>');
          parts.push('<text x="' + px.toFixed(1) + '" y="' + (py - 8).toFixed(1) + '" text-anchor="middle" fill="' + txtCol + '" font-size="11.5" font-weight="600">' + yv + '%</text>');
        }
      });
      if (pts.length > 1) {
        parts.push('<polyline fill="none" stroke="' + sCol + '" stroke-width="2.4" points="' + pts.join(" ") + '"/>');
      }
      if (s.markLine && s.markLine.data) {
        s.markLine.data.forEach(function(ml) {
          if (ml.yAxis != null) {
            var my = mapY(Number(ml.yAxis), yIdx);
            parts.push('<line x1="' + padL + '" y1="' + my.toFixed(1) + '" x2="' + (padL + plotW) + '" y2="' + my.toFixed(1) + '" stroke="#EF4444" stroke-dasharray="5,4"/>');
          }
        });
      }
    } else if (s.type === "scatter" || s.type === "effectScatter") {
      data.slice(0, 1500).forEach(function(d, idx) {
        var xv = Array.isArray(d) ? Number(d[0]) : idx;
        var yv = Array.isArray(d) ? Number(d[1]) : Number(d);
        if (isNaN(yv)) return;
        var px = mapX(idx, xv), py = mapY(yv, yIdx);
        if (s.type === "effectScatter") {
          parts.push('<circle cx="' + px.toFixed(1) + '" cy="' + py.toFixed(1) + '" r="10" fill="' + sCol + '" opacity="0.22"/>');
          parts.push('<circle cx="' + px.toFixed(1) + '" cy="' + py.toFixed(1) + '" r="5" fill="' + sCol + '"/>');
        } else {
          parts.push('<circle cx="' + px.toFixed(1) + '" cy="' + py.toFixed(1) + '" r="3" fill="' + sCol + '" opacity="0.6"/>');
        }
      });
    }
  });

  if (isCatX && xCats.length > 0) {
    var step = Math.max(1, Math.ceil(xCats.length / 8));
    for (var i = 0; i < xCats.length; i += step) {
      var lblX = String(xCats[i] == null ? "" : xCats[i]);
      if (lblX.length > 14) lblX = lblX.slice(0, 13) + "…";
      parts.push('<text x="' + mapX(i, i).toFixed(1) + '" y="' + (padT + plotH + 20).toFixed(1) + '" text-anchor="middle" fill="' + subCol + '" font-size="11.5">' + esc(lblX) + '</text>');
    }
  } else if (!isCatX) {
    for (var gx = 0; gx <= 4; gx++) {
      var xvTick = minX + (maxX - minX) * (gx / 4);
      var pxTick = padL + plotW * (gx / 4);
      var xFmt = Math.abs(xvTick) >= 1e6 ? (xvTick / 1e6).toFixed(1) + "M" : (Math.abs(xvTick) >= 1e4 ? (xvTick / 1e3).toFixed(1) + "K" : (Number.isInteger(xvTick) ? String(xvTick) : xvTick.toFixed(1)));
      parts.push('<text x="' + pxTick.toFixed(1) + '" y="' + (padT + plotH + 20).toFixed(1) + '" text-anchor="middle" fill="' + subCol + '" font-size="11.5">' + esc(xFmt) + '</text>');
    }
  }
  if (series.length > 1) {
    var legX = 24;
    series.forEach(function(s, sIdx) {
      if (!s.name || s.name === "Base") return;
      var sCol = (s.lineStyle && s.lineStyle.color) || (s.itemStyle && s.itemStyle.color) || palette[sIdx % palette.length];
      parts.push('<rect x="' + legX + '" y="38" width="12" height="4" rx="2" fill="' + sCol + '"/>');
      parts.push('<text x="' + (legX + 16) + '" y="44" fill="' + subCol + '" font-size="11.5">' + esc(s.name) + '</text>');
      legX += Math.min(180, 28 + String(s.name).length * 7);
    });
  }
  parts.push('</svg>');
  el.innerHTML = parts.join("");
};
"""

_RENDER_MODE: str = "interactive"  # "interactive" | "png"

def set_render_mode(mode: str) -> str:
    """Switch Jupyter output mode between 'interactive' (HTML/JS) and 'png' (compact static images)."""
    global _RENDER_MODE
    m = str(mode).lower().strip()
    if m not in ("interactive", "png"):
        raise ValueError(f"Unknown render mode {mode!r}; expected 'interactive' or 'png'")
    _RENDER_MODE = m
    return _RENDER_MODE

def get_render_mode() -> str:
    return _RENDER_MODE

def install_echarts_js(url: str = "https://jsdelivr.net") -> Path:
    """Download and cache echarts.min.js locally (~1 MB) for 100% offline interactive ECharts in Jupyter/VS Code."""
    import urllib.request
    cache_dir = Path.home() / ".cache" / "cadw"
    cache_dir.mkdir(parents=True, exist_ok=True)
    target = cache_dir / "echarts.min.js"
    urllib.request.urlretrieve(url, target)
    return target

def _load_local_echarts_js() -> str | None:
    for p in (
        Path(__file__).resolve().parent / "_assets" / "echarts.min.js",
        Path.home() / ".cache" / "cadw" / "echarts.min.js",
    ):
        if p.is_file() and p.stat().st_size > 100_000:
            return p.read_text(encoding="utf-8")
    return None

class CadwFigure:
    """Unified Jupyter-ready figure wrapper supporting _repr_png_, _repr_html_, and tuple unpacking."""

    def __init__(self, *, backend: str, fig: Any, ax: Any = None, height: int = 410) -> None:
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
            import logging
            for lg_name in ("choreographer", "kaleido"):
                logging.getLogger(lg_name).setLevel(logging.CRITICAL)
            return bytes(self.fig.to_image(format="png"))
        raise TypeError(f"to_png_bytes is not supported for backend={self.backend!r}")

    def _render_echarts_html(self, *, full_html: bool = False) -> str:
        dom_id = f"cadw_ec_{uuid.uuid4().hex[:12]}"
        opt_json = json.dumps(self.fig, ensure_ascii=False)
        local_ec = _load_local_echarts_js()
        local_tag = f"<script>{local_ec}</script>\n" if local_ec else ""
        snippet = f"""{local_tag}<div id="{dom_id}" style="width:100%;min-width:520px;height:{self.height}px;border-radius:10px;overflow:hidden;"></div>
<script>
(function() {{
  var opt = {opt_json};
  {_OFFLINE_SVG_PART1}
  {_OFFLINE_SVG_PART2}
  function renderNow() {{
    var el = document.getElementById("{dom_id}");
    if (!el) return;
    if (window.echarts) {{
      var existing = window.echarts.getInstanceByDom(el);
      if (existing) existing.dispose();
      var chart = window.echarts.init(el);
      chart.setOption(opt);
    }} else {{
      window.__cadwRenderEChartsSVG(el, opt);
    }}
  }}
  renderNow();
  if (!window.echarts && !document.querySelector('script[data-cadw-echarts="1"]')) {{
    var s = document.createElement("script");
    s.src = "{_ECHARTS_CDN}";
    s.setAttribute("data-cadw-echarts", "1");
    s.onload = renderNow;
    document.head.appendChild(s);
  }}
}})();
</script>"""
        if full_html:
            return f"<!DOCTYPE html><html><head><meta charset='utf-8'></head><body style='margin:16px;'>{snippet}</body></html>"
        return snippet

    def to_html(self, *, include_plotlyjs: str | bool = True) -> str:
        if self.backend == "echarts":
            return self._render_echarts_html(full_html=False)
        if self.backend == "plotly":
            return str(self.fig.to_html(include_plotlyjs=include_plotlyjs, full_html=False))
        b64 = base64.b64encode(self.to_png_bytes()).decode("ascii")
        return f'<img src="data:image/png;base64,{b64}" />'

    def _repr_png_(self) -> Optional[bytes]:
        if self.backend in ("matplotlib", "plotly"):
            return self.to_png_bytes()
        return None

    def _repr_html_(self) -> Optional[str]:
        if _RENDER_MODE == "png" and self.backend == "plotly":
            try:
                if self.to_png_bytes() is not None:
                    return None
            except Exception:
                pass
        if self.backend in ("plotly", "echarts"):
            return self.to_html(include_plotlyjs=True)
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
