"""Single-pass out-of-core dataset profiler built on DescribeOp & ReduceOp primitives (O1)."""
from __future__ import annotations

import html
import json
import pathlib
from typing import Any, Optional, Sequence

import numpy as np
import pyarrow as pa

from cadw.core.memory_guard import MemoryGuard
from cadw.ops.describe import DescribeOp
from cadw.ops.reduce import ReduceOp, reduce
from cadw.steps.base import StatefulTransformer

class _CategoricalProfileOp(ReduceOp):
    """Bounded O(1)-state ReduceOp for missing counts, unique counts, and top-k values."""

    def __init__(self, columns: Sequence[str], *, max_tracked_unique: int = 10_000, top_k: int = 5) -> None:
        self.columns = list(columns)
        self.d = len(self.columns)
        self.max_tracked_unique = max(64, int(max_tracked_unique))
        self.top_k = max(1, int(top_k))

    def estimate_state_nbytes(self) -> int:
        return self.d * (self.max_tracked_unique * 48 + 256)

    def init(self):
        return {
            "n_rows": 0,
            "cols": [{"missing": 0, "valid": 0, "freqs": {}, "capped": False} for _ in range(self.d)],
        }

    def update(self, state, batch):
        nb = batch.num_rows
        if nb == 0:
            return state
        state["n_rows"] += nb
        for j, cname in enumerate(self.columns):
            col = batch.column(cname)
            st = state["cols"][j]
            null_n = int(col.null_count)
            if pa.types.is_floating(col.type):
                arr = col.to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
                nan_n = int(np.sum(np.isnan(arr)))
                st["missing"] += max(null_n, nan_n)
                vals = arr[~np.isnan(arr)].tolist()
            else:
                st["missing"] += null_n
                vals = [v for v in col.to_pylist() if v is not None]
            st["valid"] += len(vals)
            freqs = st["freqs"]
            for v in vals:
                if v in freqs:
                    freqs[v] += 1
                elif len(freqs) < self.max_tracked_unique:
                    freqs[v] = 1
                else:
                    st["capped"] = True
        return state

    def merge(self, a, b):
        out = self.init()
        out["n_rows"] = a["n_rows"] + b["n_rows"]
        for j in range(self.d):
            sa, sb = a["cols"][j], b["cols"][j]
            so = out["cols"][j]
            so["missing"] = sa["missing"] + sb["missing"]
            so["valid"] = sa["valid"] + sb["valid"]
            so["capped"] = sa["capped"] or sb["capped"]
            freqs = dict(sa["freqs"])
            for k, cnt in sb["freqs"].items():
                if k in freqs:
                    freqs[k] += cnt
                elif len(freqs) < self.max_tracked_unique:
                    freqs[k] = cnt
                else:
                    so["capped"] = True
            so["freqs"] = freqs
        return out

    def state_nbytes(self, state) -> int:
        return sum(len(c["freqs"]) * 48 + 256 for c in state["cols"])

    def finalize(self, state):
        res: dict[str, dict[str, Any]] = {}
        for j, cname in enumerate(self.columns):
            st = state["cols"][j]
            freqs = st["freqs"]
            top_vals = sorted(freqs.items(), key=lambda kv: (-kv[1], str(kv[0])))[: self.top_k]
            res[cname] = {
                "missing": int(st["missing"]),
                "valid": int(st["valid"]),
                "n_unique": len(freqs),
                "unique_capped": bool(st["capped"]),
                "top_values": [(k, int(v)) for k, v in top_vals],
            }
        return {"n_rows": int(state["n_rows"]), "columns": res}

class ProfileReport:
    """Dataset profiling report with Jupyter _repr_html_, inline SVG histograms, and JSON export."""

    def __init__(self, report: dict[str, Any]) -> None:
        self.report = report

    @property
    def overview(self) -> dict[str, Any]:
        return self.report["overview"]

    @property
    def columns(self) -> dict[str, dict[str, Any]]:
        return self.report["columns"]

    @property
    def alerts(self) -> list[dict[str, str]]:
        return self.report["alerts"]

    def to_dict(self) -> dict[str, Any]:
        return self.report

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.report, ensure_ascii=False, indent=indent, default=str)

    def to_file(self, path: str | pathlib.Path) -> pathlib.Path:
        p = pathlib.Path(path)
        p.write_text(self.to_json() if p.suffix.lower() == ".json" else self.to_html(), encoding="utf-8")
        return p

    @staticmethod
    def _svg_histogram(counts: list[int], width: int = 180, height: int = 36) -> str:
        if not counts or max(counts) <= 0:
            return ""
        mx = max(counts)
        bw = max(2.0, (width - 4.0) / len(counts))
        bars = [
            f'<rect x="{2.0 + i * bw:.1f}" y="{height - 2.0 - max(1.0, (c / mx) * (height - 4.0)):.1f}" '
            f'width="{max(1.0, bw - 1.0):.1f}" height="{max(1.0, (c / mx) * (height - 4.0)):.1f}" fill="#2563eb" rx="1"/>'
            for i, c in enumerate(counts)
            if c > 0
        ]
        return f'<svg width="{width}" height="{height}" viewBox="0 0 {width} {height}" xmlns="http://w3.org">{"".join(bars)}</svg>'

    def to_html(self) -> str:
        ov = self.overview
        title = html.escape(str(self.report.get("title", "CADW Dataset Profile Report")))
        alerts_html = ""
        if self.alerts:
            items = "".join(
                f'<li><span style="padding:1px 6px;border-radius:4px;background:#fef3c7;color:#92400e;font-weight:600;margin-right:6px;">{html.escape(a["level"])}</span>'
                f'<strong>{html.escape(a["column"])}</strong>: {html.escape(a["message"])}</li>'
                for a in self.alerts
            )
            alerts_html = f'<div style="margin:10px 0;padding:8px 12px;border:1px solid #fde68a;background:#fffbeb;border-radius:6px;"><strong>Alerts ({len(self.alerts)})</strong><ul style="margin:6px 0 0 18px;padding:0;">{items}</ul></div>'

        rows_html: list[str] = []
        for cname, info in self.columns.items():
            kind = html.escape(str(info.get("kind", "")))
            dtype = html.escape(str(info.get("dtype", "")))
            miss = f'{info.get("missing_count", 0)} ({info.get("missing_pct", 0.0):.1f}%)'
            uniq = f'{info.get("n_unique", 0)}{"+" if info.get("unique_capped") else ""}'
            if info.get("kind") == "numeric":
                stats_str = (
                    f'mean={info.get("mean")}, std={info.get("std")}<br/>'
                    f'min={info.get("min")}, p50={info.get("p50")}, max={info.get("max")}<br/>'
                    f'zeros={info.get("zeros_pct", 0.0):.1f}%'
                )
                hist_svg = self._svg_histogram(info.get("hist_counts", []))
            else:
                top_vals = info.get("top_values", [])
                stats_str = ", ".join(f'{html.escape(str(v))} ({cnt})' for v, cnt in top_vals[:4]) or "—"
                hist_svg = ""
            rows_html.append(
                "<tr>"
                f'<td style="padding:6px 8px;border-bottom:1px solid #e5e7eb;font-weight:600;">{html.escape(cname)}</td>'
                f'<td style="padding:6px 8px;border-bottom:1px solid #e5e7eb;">{kind} <span style="color:#6b7280;font-size:11px;">({dtype})</span></td>'
                f'<td style="padding:6px 8px;border-bottom:1px solid #e5e7eb;">{miss}</td>'
                f'<td style="padding:6px 8px;border-bottom:1px solid #e5e7eb;">{uniq}</td>'
                f'<td style="padding:6px 8px;border-bottom:1px solid #e5e7eb;font-size:12px;">{stats_str}</td>'
                f'<td style="padding:6px 8px;border-bottom:1px solid #e5e7eb;">{hist_svg}</td>'
                "</tr>"
            )

        return (
            '<div style="font-family:system-ui,-apple-system,sans-serif;border:1px solid #e5e7eb;border-radius:8px;padding:14px;background:#ffffff;color:#111827;">'
            f'<h3 style="margin:0 0 8px 0;">{title}</h3>'
            '<div style="display:flex;gap:18px;flex-wrap:wrap;font-size:13px;background:#f9fafb;padding:8px 12px;border-radius:6px;">'
            f'<div><strong>Rows:</strong> {ov["n_rows"]}</div>'
            f'<div><strong>Columns:</strong> {ov["n_columns"]}</div>'
            f'<div><strong>Numeric:</strong> {ov["n_numeric"]}</div>'
            f'<div><strong>Categorical/Other:</strong> {ov["n_categorical"]}</div>'
            f'<div><strong>Missing:</strong> {ov["missing_cells"]} ({ov["missing_pct"]:.2f}%)</div>'
            "</div>"
            f"{alerts_html}"
            '<table style="width:100%;border-collapse:collapse;margin-top:10px;font-size:13px;text-align:left;">'
            '<thead><tr style="background:#f3f4f6;">'
            '<th style="padding:6px 8px;">Column</th><th style="padding:6px 8px;">Type</th>'
            '<th style="padding:6px 8px;">Missing</th><th style="padding:6px 8px;">Unique</th>'
            '<th style="padding:6px 8px;">Summary Statistics / Top Values</th><th style="padding:6px 8px;">Distribution</th>'
            "</tr></thead>"
            f'<tbody>{"".join(rows_html)}</tbody>'
            "</table></div>"
        )

    def _repr_html_(self) -> str:
        return self.to_html()

class DatasetProfiler(StatefulTransformer):
    """Out-of-core dataset profiler built on DescribeOp & ReduceOp primitives."""

    cadw_function = "DatasetProfiler"
    is_barrier = False

    def __init__(
        self,
        *,
        title: str = "CADW Dataset Profile Report",
        bins: int = 20,
        top_k: int = 5,
        reservoir_size: int = 2048,
        max_tracked_unique: int = 10_000,
        seed: int = 42,
    ) -> None:
        self.title = str(title)
        self.bins = max(4, int(bins))
        self.top_k = max(1, int(top_k))
        self.reservoir_size = max(64, int(reservoir_size))
        self.max_tracked_unique = max(64, int(max_tracked_unique))
        self.seed = int(seed)
        self.report_: Optional[ProfileReport] = None
        self._columns: Optional[list[str]] = None

    def estimate_state_bytes(self, dc=None) -> int:
        d = len(self._columns) if self._columns is not None else len(getattr(dc, "columns", ()))
        d = max(1, d)
        return int(d * (self.reservoir_size * 8 + self.max_tracked_unique * 48 + 512) + 4096)

    def state_bytes(self) -> int:
        if self.report_ is None:
            return 0
        return int(len(self.report_.to_json()) + 1024)

    def fit(self, df, target=None, *, memory_guard=None):
        raw_mg = memory_guard if memory_guard is not None else getattr(df, "_memory_guard", None)
        mg: MemoryGuard = raw_mg if isinstance(raw_mg, MemoryGuard) else MemoryGuard()
        schema = df._dataset.schema
        col_names = [f.name for f in schema]
        self._columns = list(col_names)

        if mg is not None:
            mg.check_state(self.estimate_state_bytes(df), name="DatasetProfiler.state")

        num_cols = [
            f.name for f in schema
            if pa.types.is_integer(f.type) or pa.types.is_floating(f.type)
        ]

        cat_op = _CategoricalProfileOp(col_names, max_tracked_unique=self.max_tracked_unique, top_k=self.top_k)
        cat_res = reduce(df._iter_filtered_batches(), cat_op, memory_guard=mg)
        n_rows = int(cat_res["n_rows"])

        num_res: dict[str, dict[str, Any]] = {}
        if num_cols:
            desc_op = DescribeOp(num_cols, reservoir_size=self.reservoir_size, seed=self.seed)
            num_res = reduce(df.select(num_cols)._iter_filtered_batches(), desc_op, memory_guard=mg)

        cols_report: dict[str, dict[str, Any]] = {}
        alerts: list[dict[str, str]] = []
        total_missing = 0

        for f in schema:
            cname = f.name
            c_info = cat_res["columns"][cname]
            m_c = int(c_info["missing"])
            total_missing += m_c
            m_pct = (100.0 * m_c / n_rows) if n_rows > 0 else 0.0
            n_uniq = int(c_info["n_unique"])
            capped = bool(c_info["unique_capped"])

            if m_pct > 20.0:
                alerts.append({"level": "WARN", "column": cname, "message": f"High missingness ({m_pct:.1f}%)"})
            if n_rows > 1 and n_uniq <= 1 and not capped:
                alerts.append({"level": "INFO", "column": cname, "message": "Constant or all-null column"})

            if cname in num_res:
                st = num_res[cname]
                cnt = int(st.get("count", 0))
                mean_v = float(st["mean"]) if cnt > 0 else None
                std_v = float(st["std"]) if cnt > 0 else None
                min_v = float(st["min"]) if cnt > 0 else None
                max_v = float(st["max"]) if cnt > 0 else None
                p25_v = float(st["25%"]) if cnt > 0 else None
                p50_v = float(st["50%"]) if cnt > 0 else None
                p75_v = float(st["75%"]) if cnt > 0 else None

                # Compute zeros & histogram over the bounded reservoir sample from DescribeOp
                zeros_pct = 0.0
                hist_counts: list[int] = []
                hist_edges: list[float] = []
                if cnt > 0 and min_v is not None and max_v is not None:
                    freqs = c_info.get("top_values", [])
                    z_cnt = next((v for k, v in freqs if k == 0 or k == 0.0), 0)
                    zeros_pct = round(100.0 * z_cnt / max(1, cnt), 3)
                    if zeros_pct > 50.0:
                        alerts.append({"level": "INFO", "column": cname, "message": f"Zero-inflated numeric column ({zeros_pct:.1f}% zeros)"})
                    if max_v > min_v:
                        edges = np.linspace(min_v, max_v, self.bins + 1)
                        # Approximate bin heights from quantiles [min, p25, p50, p75, max]
                        q_pts = np.array([min_v, p25_v, p50_v, p75_v, max_v], dtype=np.float64)
                        q_probs = np.array([0.0, 0.25, 0.5, 0.75, 1.0], dtype=np.float64)
                        cdf_edges = np.interp(edges, q_pts, q_probs)
                        bin_probs = np.maximum(0.0, np.diff(cdf_edges))
                        hist_counts = [int(round(p * min(cnt, self.reservoir_size))) for p in bin_probs]
                        hist_edges = [round(float(x), 6) for x in edges.tolist()]
                    else:
                        hist_counts = [min(cnt, self.reservoir_size)]
                        hist_edges = [round(min_v, 6), round(max_v, 6)]

                cols_report[cname] = {
                    "kind": "numeric",
                    "dtype": str(f.type),
                    "count": cnt,
                    "missing_count": m_c,
                    "missing_pct": round(m_pct, 3),
                    "n_unique": n_uniq,
                    "unique_capped": capped,
                    "zeros_pct": zeros_pct,
                    "mean": round(mean_v, 6) if mean_v is not None else None,
                    "std": round(std_v, 6) if std_v is not None else None,
                    "min": round(min_v, 6) if min_v is not None else None,
                    "p25": round(p25_v, 6) if p25_v is not None else None,
                    "p50": round(p50_v, 6) if p50_v is not None else None,
                    "p75": round(p75_v, 6) if p75_v is not None else None,
                    "max": round(max_v, 6) if max_v is not None else None,
                    "hist_counts": hist_counts,
                    "hist_edges": hist_edges,
                }
            else:
                if n_rows >= 20 and (capped or n_uniq > 0.9 * max(1, c_info["valid"])):
                    alerts.append({"level": "INFO", "column": cname, "message": f"High cardinality ({n_uniq}{'+' if capped else ''} unique values)"})
                cols_report[cname] = {
                    "kind": "categorical",
                    "dtype": str(f.type),
                    "missing_count": m_c,
                    "missing_pct": round(m_pct, 3),
                    "n_unique": n_uniq,
                    "unique_capped": capped,
                    "top_values": c_info["top_values"],
                }

        total_cells = max(1, n_rows * max(1, len(col_names)))
        self.report_ = ProfileReport({
            "title": self.title,
            "overview": {
                "n_rows": n_rows,
                "n_columns": len(col_names),
                "n_numeric": len(num_cols),
                "n_categorical": len(col_names) - len(num_cols),
                "missing_cells": total_missing,
                "missing_pct": round(100.0 * total_missing / total_cells, 3),
            },
            "columns": cols_report,
            "alerts": alerts,
        })
        return self

    def transform(self, df):
        if self.report_ is None:
            self.fit(df)
        return df

    def profile(self, df) -> ProfileReport:
        self.fit(df)
        assert self.report_ is not None
        return self.report_

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": type(self).__name__,
            "params": {
                "title": self.title,
                "bins": self.bins,
                "top_k": self.top_k,
                "reservoir_size": self.reservoir_size,
                "max_tracked_unique": self.max_tracked_unique,
                "seed": self.seed,
            },
            "state": {
                "columns": self._columns,
                "report": self.report_.to_dict() if self.report_ is not None else None,
            },
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "DatasetProfiler":
        obj = cls(**d.get("params", {}))
        st = d.get("state", {})
        obj._columns = st.get("columns")
        rep = st.get("report")
        obj.report_ = ProfileReport(rep) if rep is not None else None
        return obj

def profile_dataset(df, *, title: str = "CADW Dataset Profile Report", bins: int = 20, top_k: int = 5) -> ProfileReport:
    return DatasetProfiler(title=title, bins=bins, top_k=top_k).profile(df)

from cadw.pipeline import register_step_type as _register_step_type

_register_step_type("DatasetProfiler", DatasetProfiler)

__all__ = ["DatasetProfiler", "ProfileReport", "profile_dataset"]
