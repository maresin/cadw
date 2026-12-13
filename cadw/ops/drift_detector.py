"""Out-of-core dataset drift suite (Evidently-style PSI/KS/Chi2) and ADWIN concept-drift detector (O10)."""
from __future__ import annotations

import html
import json
import math
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

import numpy as np
import pyarrow as pa

from cadw.core.memory_guard import MemoryGuard
from cadw.ops.describe import DescribeOp
from cadw.ops.profiler import _CategoricalProfileOp
from cadw.ops.reduce import reduce
from cadw.ops.stats import ks_2sample, psi
from cadw.steps.base import StatefulTransformer
from cadw.ts.forecaster_base import _BATCH, _check


@dataclass
class DriftReport:
    """Structured multi-feature drift report with Jupyter _repr_html_ dashboard and JSON export."""

    drifted: bool
    drifted_share: float
    n_features: int
    n_drifted: int
    reference_rows: int
    current_rows: int
    features: dict[str, dict[str, Any]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "drifted": self.drifted,
            "drifted_share": round(self.drifted_share, 4),
            "n_features": self.n_features,
            "n_drifted": self.n_drifted,
            "reference_rows": self.reference_rows,
            "current_rows": self.current_rows,
            "features": self.features,
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=indent, default=str)

    def to_html(self) -> str:
        badge_bg = "#fee2e2" if self.drifted else "#dcfce7"
        badge_fg = "#991b1b" if self.drifted else "#166534"
        badge_txt = f"DRIFT DETECTED ({self.n_drifted}/{self.n_features})" if self.drifted else "NO DRIFT"
        rows_html: list[str] = []
        for cname, info in self.features.items():
            f_drifted = bool(info.get("drifted", False))
            st_badge = (
                '<span style="color:#991b1b;font-weight:600;">DRIFT</span>'
                if f_drifted
                else '<span style="color:#166534;">OK</span>'
            )
            metric_name = html.escape(str(info.get("method", "")))
            stat_val = info.get("statistic")
            p_val = info.get("p_value")
            psi_val = info.get("psi")
            detail = f"stat={stat_val}"
            if p_val is not None:
                detail += f", p={p_val}"
            if psi_val is not None:
                detail += f", psi={psi_val}"
            rows_html.append(
                "<tr>"
                f'<td style="padding:5px 8px;border-bottom:1px solid #e5e7eb;font-weight:600;">{html.escape(cname)}</td>'
                f'<td style="padding:5px 8px;border-bottom:1px solid #e5e7eb;">{html.escape(str(info.get("kind", "")))}</td>'
                f'<td style="padding:5px 8px;border-bottom:1px solid #e5e7eb;">{metric_name}</td>'
                f'<td style="padding:5px 8px;border-bottom:1px solid #e5e7eb;">{html.escape(detail)}</td>'
                f'<td style="padding:5px 8px;border-bottom:1px solid #e5e7eb;">{st_badge}</td>'
                "</tr>"
            )

        return (
            '<div style="font-family:system-ui,-apple-system,sans-serif;border:1px solid #e5e7eb;border-radius:8px;padding:12px;background:#ffffff;">'
            f'<div style="display:flex;align-items:center;gap:10px;"><strong>CADW Data Drift Dashboard</strong>'
            f'<span style="padding:2px 8px;border-radius:4px;background:{badge_bg};color:{badge_fg};font-weight:600;font-size:12px;">{badge_txt}</span></div>'
            f'<div style="font-size:12px;color:#4b5563;margin-top:4px;">Drifted share: {self.drifted_share * 100.0:.1f}% | Ref rows: {self.reference_rows} | Cur rows: {self.current_rows}</div>'
            '<table style="width:100%;border-collapse:collapse;margin-top:8px;font-size:12px;text-align:left;">'
            '<thead><tr style="background:#f3f4f6;"><th style="padding:5px 8px;">Feature</th><th style="padding:5px 8px;">Type</th><th style="padding:5px 8px;">Test</th><th style="padding:5px 8px;">Metrics</th><th style="padding:5px 8px;">Status</th></tr></thead>'
            f'<tbody>{"".join(rows_html)}</tbody></table></div>'
        )

    def _repr_html_(self) -> str:
        return self.to_html()


class DriftDetector(StatefulTransformer):
    """Out-of-core dataset drift suite built on DescribeOp, ks_2sample, psi, and Chi2."""

    cadw_function = "DriftDetector"
    is_barrier = False

    def __init__(
        self,
        columns: Optional[Sequence[str]] = None,
        *,
        psi_threshold: float = 0.2,
        p_value_threshold: float = 0.05,
        share_threshold: float = 0.3,
        reservoir_size: int = 2048,
        max_tracked_unique: int = 5000,
        seed: int = 42,
    ) -> None:
        self.columns = list(columns) if columns is not None else None
        self.psi_threshold = float(psi_threshold)
        self.p_value_threshold = float(p_value_threshold)
        self.share_threshold = float(share_threshold)
        self.reservoir_size = max(64, int(reservoir_size))
        self.max_tracked_unique = max(64, int(max_tracked_unique))
        self.seed = int(seed)

        self._ref_rows: int = 0
        self._num_reservoirs: dict[str, list[float]] = {}
        self._cat_freqs: dict[str, dict[Any, int]] = {}
        self._fitted_cols: list[str] = []
        self.last_report_: Optional[DriftReport] = None

    def estimate_state_bytes(self, dc=None) -> int:
        d = len(self._fitted_cols) if self._fitted_cols else len(self.columns or getattr(dc, "columns", ()))
        d = max(1, d)
        return int(d * (self.reservoir_size * 8 + self.max_tracked_unique * 48 + 512) + 4096)

    def state_bytes(self) -> int:
        return self.estimate_state_bytes()

    def _extract_summaries(self, df, cols: list[str], mg: MemoryGuard) -> tuple[int, dict[str, np.ndarray], dict[str, dict[Any, int]]]:
        schema_map = {f.name: f.type for f in df._dataset.schema}
        num_cols = [c for c in cols if c in schema_map and (pa.types.is_integer(schema_map[c]) or pa.types.is_floating(schema_map[c]))]
        cat_cols = [c for c in cols if c in schema_map and c not in num_cols]

        n_rows = int(df.count())
        num_res: dict[str, np.ndarray] = {}
        if num_cols:
            desc_op = DescribeOp(num_cols, reservoir_size=self.reservoir_size, seed=self.seed)
            st = desc_op.init()
            for batch in df.select(num_cols)._iter_filtered_batches():
                st = desc_op.update(st, batch)
            for j, c in enumerate(num_cols):
                num_res[c] = np.asarray(st[j]["reservoir"], dtype=np.float64)

        cat_res: dict[str, dict[Any, int]] = {}
        if cat_cols:
            cat_op = _CategoricalProfileOp(cat_cols, max_tracked_unique=self.max_tracked_unique, top_k=self.max_tracked_unique)
            cres = reduce(df.select(cat_cols)._iter_filtered_batches(), cat_op, memory_guard=mg)
            for c in cat_cols:
                cat_res[c] = dict(cres["columns"][c]["top_values"])

        return n_rows, num_res, cat_res

    def fit(self, df, target=None, *, memory_guard=None):
        raw_mg = memory_guard if memory_guard is not None else getattr(df, "_memory_guard", None)
        mg: MemoryGuard = raw_mg if isinstance(raw_mg, MemoryGuard) else MemoryGuard()
        cols = list(self.columns) if self.columns is not None else [f.name for f in df._dataset.schema]
        self._fitted_cols = cols
        mg.check_state(self.estimate_state_bytes(df), name="DriftDetector.state")

        n_rows, num_res, cat_res = self._extract_summaries(df, cols, mg)
        self._ref_rows = n_rows
        self._num_reservoirs = {k: v.tolist() for k, v in num_res.items()}
        self._cat_freqs = cat_res
        return self

    def detect(self, df, *, memory_guard=None) -> DriftReport:
        if not self._fitted_cols:
            raise RuntimeError("DriftDetector.detect called before fit")
        raw_mg = memory_guard if memory_guard is not None else getattr(df, "_memory_guard", None)
        mg: MemoryGuard = raw_mg if isinstance(raw_mg, MemoryGuard) else MemoryGuard()

        cur_rows, cur_num, cur_cat = self._extract_summaries(df, self._fitted_cols, mg)
        feat_report: dict[str, dict[str, Any]] = {}
        n_drifted = 0

        for cname in self._fitted_cols:
            if cname in self._num_reservoirs and cname in cur_num:
                ref_arr = np.asarray(self._num_reservoirs[cname], dtype=np.float64)
                cur_arr = cur_num[cname]
                if ref_arr.size < 2 or cur_arr.size < 2:
                    feat_report[cname] = {"kind": "numeric", "method": "ks+psi", "statistic": 0.0, "p_value": 1.0, "psi": 0.0, "drifted": False}
                    continue
                ks_stat, ks_p = ks_2sample(ref_arr, cur_arr)
                psi_val = float(psi(ref_arr, cur_arr, n_bins=10))
                is_drift = bool((ks_p < self.p_value_threshold) and (psi_val >= self.psi_threshold or ks_stat > 0.15))
                if is_drift:
                    n_drifted += 1
                feat_report[cname] = {
                    "kind": "numeric",
                    "method": "ks+psi",
                    "statistic": round(float(ks_stat), 4),
                    "p_value": round(float(ks_p), 6),
                    "psi": round(psi_val, 4),
                    "drifted": is_drift,
                }
            elif cname in self._cat_freqs and cname in cur_cat:
                fa = self._cat_freqs[cname]
                fb = cur_cat[cname]
                cats = sorted(set(fa) | set(fb), key=str)
                if len(cats) < 2:
                    feat_report[cname] = {"kind": "categorical", "method": "chi2", "statistic": 0.0, "p_value": 1.0, "drifted": False}
                    continue
                ta = np.array([fa.get(c, 0) for c in cats], dtype=np.float64)
                tb = np.array([fb.get(c, 0) for c in cats], dtype=np.float64)
                tbl = np.vstack([ta, tb])
                tbl = tbl[:, tbl.sum(axis=0) > 0]
                tot = float(tbl.sum())
                if tbl.shape[1] < 2 or tot <= 0.0:
                    stat_c, p_c = 0.0, 1.0
                else:
                    row_s = tbl.sum(axis=1, keepdims=True)
                    col_s = tbl.sum(axis=0, keepdims=True)
                    exp = (row_s @ col_s) / tot
                    stat_c = float(np.sum(((tbl - exp) ** 2) / np.maximum(exp, 1e-12)))
                    dof = max(1, tbl.shape[1] - 1)
                    z = ((stat_c / dof) ** (1.0 / 3.0) - (1.0 - 2.0 / (9.0 * dof))) / math.sqrt(2.0 / (9.0 * dof))
                    p_c = float(0.5 * math.erfc(z / math.sqrt(2.0)))
                is_drift = bool(p_c < self.p_value_threshold)
                if is_drift:
                    n_drifted += 1
                feat_report[cname] = {
                    "kind": "categorical",
                    "method": "chi2",
                    "statistic": round(stat_c, 4),
                    "p_value": round(p_c, 6),
                    "drifted": is_drift,
                }

        n_feats = len(feat_report)
        share = (n_drifted / n_feats) if n_feats > 0 else 0.0
        rep = DriftReport(
            drifted=(share >= self.share_threshold and n_drifted > 0),
            drifted_share=share,
            n_features=n_feats,
            n_drifted=n_drifted,
            reference_rows=self._ref_rows,
            current_rows=cur_rows,
            features=feat_report,
        )
        self.last_report_ = rep
        return rep

    def transform(self, df):
        self.detect(df)
        return df

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": type(self).__name__,
            "params": {
                "columns": self.columns,
                "psi_threshold": self.psi_threshold,
                "p_value_threshold": self.p_value_threshold,
                "share_threshold": self.share_threshold,
                "reservoir_size": self.reservoir_size,
                "max_tracked_unique": self.max_tracked_unique,
                "seed": self.seed,
            },
            "state": {
                "ref_rows": self._ref_rows,
                "fitted_cols": self._fitted_cols,
                "num_reservoirs": self._num_reservoirs,
                "cat_freqs": {k: list(v.items()) for k, v in self._cat_freqs.items()},
            },
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "DriftDetector":
        obj = cls(**d.get("params", {}))
        st = d.get("state", {})
        obj._ref_rows = int(st.get("ref_rows", 0))
        obj._fitted_cols = list(st.get("fitted_cols", []))
        obj._num_reservoirs = dict(st.get("num_reservoirs", {}))
        obj._cat_freqs = {k: dict(pairs) for k, pairs in st.get("cat_freqs", {}).items()}
        return obj


class ADWIN(StatefulTransformer):
    """ADWIN (Bifet & Gavalda 2007) adaptive windowing concept-drift detector with O(log W) buckets."""

    cadw_function = "ADWIN"
    is_barrier = False

    def __init__(self, delta: float = 0.002, max_buckets: int = 5, min_window_length: int = 10) -> None:
        if not (0.0 < delta < 1.0):
            raise ValueError("ADWIN: delta must be in (0, 1)")
        self.delta = float(delta)
        self.max_buckets = max(2, int(max_buckets))
        self.min_window_length = max(4, int(min_window_length))
        self._buckets: list[list[tuple[int, float, float]]] = []
        self.width: int = 0
        self.total: float = 0.0
        self.variance: float = 0.0
        self.drift_detected: bool = False
        self.n_detections: int = 0

    def estimate_state_bytes(self, dc=None) -> int:
        return int(64 * self.max_buckets * 24 + 1024)

    def state_bytes(self) -> int:
        return int(sum(len(lvl) for lvl in self._buckets) * 24 + 1024)

    def _insert_element(self, value: float) -> None:
        if not self._buckets:
            self._buckets.append([])
        if self.width > 0:
            mean = self.total / self.width
            self.variance += (self.width / (self.width + 1.0)) * ((value - mean) ** 2)
        self.total += value
        self.width += 1
        self._buckets[0].insert(0, (1, value, 0.0))

        lvl = 0
        while lvl < len(self._buckets) and len(self._buckets[lvl]) > self.max_buckets:
            if lvl + 1 >= len(self._buckets):
                self._buckets.append([])
            b2 = self._buckets[lvl].pop()
            b1 = self._buckets[lvl].pop()
            n1, s1, v1 = b1
            n2, s2, v2 = b2
            n_m = n1 + n2
            s_m = s1 + s2
            u1, u2 = s1 / n1, s2 / n2
            v_m = v1 + v2 + (n1 * n2 / n_m) * ((u1 - u2) ** 2)
            self._buckets[lvl + 1].insert(0, (n_m, s_m, v_m))
            lvl += 1

    def _delete_oldest_bucket(self) -> None:
        for lvl in range(len(self._buckets) - 1, -1, -1):
            if self._buckets[lvl]:
                n_b, s_b, v_b = self._buckets[lvl].pop()
                if self.width > n_b:
                    u_rem = (self.total - s_b) / (self.width - n_b)
                    u_b = s_b / n_b
                    self.variance = max(0.0, self.variance - v_b - (n_b * (self.width - n_b) / self.width) * ((u_b - u_rem) ** 2))
                else:
                    self.variance = 0.0
                self.total -= s_b
                self.width -= n_b
                if not self._buckets[lvl] and lvl == len(self._buckets) - 1 and lvl > 0:
                    self._buckets.pop()
                return

    def update(self, value: float) -> bool:
        """Ingest one observation and return True if concept drift is detected."""
        v = float(value)
        self.drift_detected = False
        if not math.isfinite(v):
            return False
        self._insert_element(v)
        if self.width < self.min_window_length:
            return False

        # Scan candidate splits from oldest buckets toward newest
        n0 = 0
        s0 = 0.0
        for lvl in range(len(self._buckets) - 1, -1, -1):
            for n_b, s_b, _ in reversed(self._buckets[lvl]):
                n0 += n_b
                s0 += s_b
                n1 = self.width - n0
                if n0 < 5 or n1 < 5:
                    continue
                s1 = self.total - s0
                u0 = s0 / n0
                u1 = s1 / n1
                m = 1.0 / ((1.0 / n0) + (1.0 / n1))
                delta_prime = self.delta / math.log(max(2.0, float(self.width)))
                var_est = max(self.variance / self.width, 1e-6)
                eps = math.sqrt((2.0 * m * var_est) * math.log(2.0 / delta_prime)) / m + (2.0 / (3.0 * m)) * math.log(2.0 / delta_prime)
                if abs(u0 - u1) > eps:
                    self.drift_detected = True
                    self.n_detections += 1
                    while self.width > n1:
                        self._delete_oldest_bucket()
                    return True
        return False

    def fit(self, df, target=None, *, column: Optional[str] = None, memory_guard=None):
        col = column or target
        if col is None:
            num_cols = [f.name for f in df._dataset.schema if pa.types.is_integer(f.type) or pa.types.is_floating(f.type)]
            if not num_cols:
                raise ValueError("ADWIN: numeric column is required")
            col = num_cols[0]
        raw_mg = memory_guard if memory_guard is not None else getattr(df, "_memory_guard", None)
        mg: MemoryGuard = raw_mg if isinstance(raw_mg, MemoryGuard) else MemoryGuard()
        mg.check_state(self.estimate_state_bytes(df), name="ADWIN.state")

        for batch in df.select([col])._iter_filtered_batches(batch_size=_BATCH):
            _check(mg, batch, "ADWIN.stream", 2.0)
            arr = batch.column(col).to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
            for x in arr:
                self.update(float(x))
        return self

    def detect_stream(self, df, column: str, *, memory_guard=None) -> list[int]:
        """Stream a column out-of-core and return 0-based row indices where drift occurred."""
        raw_mg = memory_guard if memory_guard is not None else getattr(df, "_memory_guard", None)
        mg: MemoryGuard = raw_mg if isinstance(raw_mg, MemoryGuard) else MemoryGuard()
        mg.check_state(self.estimate_state_bytes(df), name="ADWIN.state")
        idx = 0
        hits: list[int] = []
        for batch in df.select([column])._iter_filtered_batches(batch_size=_BATCH):
            _check(mg, batch, "ADWIN.stream", 2.0)
            arr = batch.column(column).to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
            for x in arr:
                if self.update(float(x)):
                    hits.append(idx)
                idx += 1
        return hits

    def transform(self, df):
        return df

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": type(self).__name__,
            "params": {"delta": self.delta, "max_buckets": self.max_buckets, "min_window_length": self.min_window_length},
            "state": {
                "buckets": [[[int(n), float(s), float(v)] for (n, s, v) in lvl] for lvl in self._buckets],
                "width": self.width,
                "total": self.total,
                "variance": self.variance,
                "n_detections": self.n_detections,
            },
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "ADWIN":
        obj = cls(**d.get("params", {}))
        st = d.get("state", {})
        obj._buckets = [[(int(n), float(s), float(v)) for (n, s, v) in lvl] for lvl in st.get("buckets", [])]
        obj.width = int(st.get("width", 0))
        obj.total = float(st.get("total", 0.0))
        obj.variance = float(st.get("variance", 0.0))
        obj.n_detections = int(st.get("n_detections", 0))
        return obj


from cadw.pipeline import register_step_type as _register_step_type

_register_step_type("DriftDetector", DriftDetector)
_register_step_type("ADWIN", ADWIN)

__all__ = ["ADWIN", "DriftDetector", "DriftReport"]
