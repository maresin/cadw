"""Out-of-core high-signal tabular feature synthesis: GroupAggFeatures (DFS/OpenFE) and AutoInteractionSelector."""
from __future__ import annotations

from typing import Any, Optional, Sequence

import numpy as np
import pyarrow as pa

from cadw.core.memory_guard import MemoryGuard
from cadw.dataset import Dataset
from cadw.steps.base import StatefulTransformer

_HEADER_BYTES = 256

class GroupAggFeatures(StatefulTransformer):
    """Deep Feature Synthesis / OpenFE group-by aggregations (mean, group_diff, group_zscore) via external_sort."""

    is_barrier = True
    _streamable = False
    cadw_function = "GroupAggFeatures"

    def __init__(
        self,
        group_col: str,
        num_cols: Sequence[str],
        *,
        include_zscore: bool = True,
        min_frequency: int = 1,
    ) -> None:
        self.group_col = str(group_col)
        self.num_cols = list(num_cols)
        self.include_zscore = bool(include_zscore)
        self.min_frequency = max(1, int(min_frequency))
        self._group_stats_: dict[str, dict[Any, tuple[float, float]]] = {}
        self._global_stats_: dict[str, tuple[float, float]] = {}

    def output_columns(self) -> list[str]:
        g = self.group_col
        out: list[str] = []
        for c in self.num_cols:
            out.extend([f"{c}_by_{g}_mean", f"{c}_by_{g}_diff"])
            if self.include_zscore:
                out.append(f"{c}_by_{g}_zscore")
        return out

    def fit(self, df, target=None, *, memory_guard: Optional[MemoryGuard] = None):
        mg = memory_guard if memory_guard is not None else getattr(df, "_memory_guard", None) or MemoryGuard(max_memory_mb=64)
        if self.group_col not in df.columns:
            raise KeyError(f"GroupAggFeatures: unknown group_col {self.group_col!r}")
        for c in self.num_cols:
            if c not in df.columns:
                raise KeyError(f"GroupAggFeatures: unknown numeric column {c!r}")
        if all(col in df.columns for col in self.output_columns()):
            self._fitted_ = True
            return self

        self._group_stats_ = {}
        self._global_stats_ = {}
        g_col = self.group_col

        for c in self.num_cols:
            sub = df.select([g_col, c])[df[c].notnull()]
            sorted_df = sub.sort_values([g_col], ascending=True)
            gmap: dict[Any, tuple[float, float]] = {}
            cur_g: Any = object()
            s1, s2, cnt = 0.0, 0.0, 0
            tot_s1, tot_s2, tot_n = 0.0, 0.0, 0

            def _flush(gk: Any, sum1: float, sum2: float, n_k: int) -> None:
                if n_k >= self.min_frequency:
                    mu = sum1 / n_k
                    gmap[gk] = (mu, float(np.sqrt(max(sum2 / n_k - mu * mu, 0.0))))
                    if len(gmap) % 1024 == 0:
                        mg.check_state(_HEADER_BYTES + len(gmap) * 128, name="group_agg.vocab")

            for b in sorted_df._iter_filtered_batches():
                if b.num_rows == 0:
                    continue
                mg.check_batch(b, name="group_agg.fit", extra_factor=1.5)
                gs = b.column(g_col).to_pylist()
                xs = b.column(c).to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
                for gv, xv in zip(gs, xs):
                    if gv is None or np.isnan(xv):
                        continue
                    fx = float(xv)
                    tot_s1 += fx
                    tot_s2 += fx * fx
                    tot_n += 1
                    if gv != cur_g:
                        if cnt > 0:
                            _flush(cur_g, s1, s2, cnt)
                        cur_g, s1, s2, cnt = gv, fx, fx * fx, 1
                    else:
                        s1 += fx
                        s2 += fx * fx
                        cnt += 1
            if cnt > 0:
                _flush(cur_g, s1, s2, cnt)

            g_mu = (tot_s1 / tot_n) if tot_n > 0 else 0.0
            g_sd = float(np.sqrt(max(tot_s2 / tot_n - g_mu * g_mu, 0.0))) if tot_n > 0 else 1.0
            self._global_stats_[c] = (g_mu, max(g_sd, 1e-8))
            self._group_stats_[c] = gmap

        mg.check_state(self.estimate_state_bytes(), name="group_agg.state")
        self._fitted_ = True
        return self

    def _out_schema(self, schema: pa.Schema) -> pa.Schema:
        existing = set(schema.names)
        fields = [pa.field(f.name, f.type, nullable=True) for f in schema]
        for col in self.output_columns():
            if col not in existing:
                fields.append(pa.field(col, pa.float64(), nullable=True))
        return pa.schema(fields)

    def transform_batches(self, batches, schema: pa.Schema):
        if not getattr(self, "_fitted_", False):
            raise RuntimeError("GroupAggFeatures: call fit() before transform()")
        if all(col in schema.names for col in self.output_columns()):
            for b in batches:
                yield b
            return
        out_schema = self._out_schema(schema)
        g = self.group_col
        for b in batches:
            arrays = [b.column(f.name) for f in schema]
            gs = b.column(g).to_pylist()
            for c in self.num_cols:
                gmap = self._group_stats_.get(c, {})
                g_mu, g_sd = self._global_stats_.get(c, (0.0, 1.0))
                xs = b.column(c).to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
                means = np.empty(len(gs), dtype=np.float64)
                stds = np.empty(len(gs), dtype=np.float64)
                for i, gv in enumerate(gs):
                    st = gmap.get(gv)
                    if st is None:
                        means[i], stds[i] = g_mu, g_sd
                    else:
                        means[i], stds[i] = st[0], max(st[1], 1e-8)
                arrays.append(pa.array(means, type=pa.float64()))
                arrays.append(pa.array(xs - means, type=pa.float64()))
                if self.include_zscore:
                    arrays.append(pa.array((xs - means) / stds, type=pa.float64()))
            yield pa.RecordBatch.from_arrays(arrays, schema=out_schema)

    def transform(self, df):
        if all(col in df.columns for col in self.output_columns()):
            return df
        from cadw import CadwDataFrame
        mg = getattr(df, "_memory_guard", None) or MemoryGuard(max_memory_mb=64)
        out_schema = self._out_schema(df._dataset.schema)
        ds = Dataset.from_batches(out_schema, self.transform_batches(df._iter_filtered_batches(), df._dataset.schema), df._new_dataset_dir())
        return CadwDataFrame(ds, memory_guard=mg, spill_dir=getattr(df, "_spill_dir", None))

    def state_bytes(self) -> int:
        return _HEADER_BYTES + sum(len(m) for m in self._group_stats_.values()) * 128 if self._group_stats_ else 0

    def estimate_state_bytes(self, dc=None) -> int:
        k_est = int(getattr(dc, "k_est", 0) or 100)
        return _HEADER_BYTES + max(1, len(self.num_cols)) * k_est * 128

    def to_dict(self) -> dict[str, Any]:
        return {
            "group_col": self.group_col, "num_cols": list(self.num_cols),
            "include_zscore": self.include_zscore, "min_frequency": self.min_frequency,
            "group_stats": {c: [[k, list(v)] for k, v in m.items()] for c, m in self._group_stats_.items()},
            "global_stats": {c: list(v) for c, v in self._global_stats_.items()},
            "fitted": bool(getattr(self, "_fitted_", False)),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "GroupAggFeatures":
        if "state" in d and isinstance(d["state"], dict):
            d = {**d, **d["state"]}
        obj = cls(group_col=d["group_col"], num_cols=d.get("num_cols", []), include_zscore=bool(d.get("include_zscore", True)), min_frequency=int(d.get("min_frequency", 1)))
        obj._group_stats_ = {c: {k: (float(v[0]), float(v[1])) for k, v in pairs} for c, pairs in d.get("group_stats", {}).items()}
        obj._global_stats_ = {c: (float(v[0]), float(v[1])) for c, v in d.get("global_stats", {}).items()}
        obj._fitted_ = bool(d.get("fitted", False))
        return obj

class AutoInteractionSelector(StatefulTransformer):
    """OpenFE-inspired two-stage arithmetic feature generator (+, -, *, /) keeping top-K high-F-score pairs."""

    is_barrier = True
    _streamable = False
    cadw_function = "AutoInteractionSelector"

    def __init__(self, num_cols: Sequence[str], *, y_col: str = "target", top_k: int = 5, ops: Sequence[str] = ("mul", "div", "sub", "add")) -> None:
        self.num_cols = list(num_cols)
        self.y_col = str(y_col)
        self.top_k = int(top_k)
        self.ops = tuple(ops)
        self._selected_specs_: list[tuple[str, str, str]] = []

    def output_columns(self) -> list[str]:
        return [f"{ca}_{op}_{cb}" for ca, cb, op in self._selected_specs_]

    def _candidates(self) -> list[tuple[str, str, str]]:
        cands: list[tuple[str, str, str]] = []
        cols = self.num_cols
        for i in range(len(cols)):
            for j in range(i + 1, len(cols)):
                for op in self.ops:
                    cands.append((cols[i], cols[j], op))
                    if op in ("div", "sub"):
                        cands.append((cols[j], cols[i], op))
        return cands

    @staticmethod
    def _eval_op(a: np.ndarray, b: np.ndarray, op: str) -> np.ndarray:
        if op == "mul":
            return a * b
        if op == "add":
            return a + b
        if op == "sub":
            return a - b
        return a / (np.abs(b) + 1e-6)

    def fit(self, df, target=None, *, memory_guard: Optional[MemoryGuard] = None):
        mg = memory_guard if memory_guard is not None else getattr(df, "_memory_guard", None) or MemoryGuard(max_memory_mb=64)
        if isinstance(target, str) and target:
            self.y_col = target
        cands = self._candidates()
        m = len(cands)
        mg.check_state(_HEADER_BYTES + max(1, m) * 64, name="auto_interaction.state")
        if m == 0:
            self._selected_specs_ = []
            self._fitted_ = True
            return self

        n_tot = 0.0
        sx = np.zeros(m, dtype=np.float64)
        sxx = np.zeros(m, dtype=np.float64)
        sy = 0.0
        syy = 0.0
        sxy = np.zeros(m, dtype=np.float64)

        for b in df.select([*self.num_cols, self.y_col])._iter_filtered_batches():
            if b.num_rows == 0:
                continue
            mg.check_batch(b, name="auto_interaction.batch", extra_factor=1.5)
            y_arr = b.column(self.y_col).to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
            col_map = {c: b.column(c).to_numpy(zero_copy_only=False).astype(np.float64, copy=False) for c in self.num_cols}
            valid = ~np.isnan(y_arr)
            for arr in col_map.values():
                valid &= ~np.isnan(arr)
            if not np.any(valid):
                continue
            yv = y_arr[valid]
            n_tot += float(len(yv))
            sy += float(np.sum(yv))
            syy += float(np.sum(yv * yv))
            for idx, (ca, cb, op) in enumerate(cands):
                fv = self._eval_op(col_map[ca][valid], col_map[cb][valid], op)
                sx[idx] += float(np.sum(fv))
                sxx[idx] += float(np.sum(fv * fv))
                sxy[idx] += float(np.dot(fv, yv))

        if n_tot > 2.0:
            cov = sxy - (sx * sy) / n_tot
            var_x = np.maximum(sxx - (sx * sx) / n_tot, 1e-18)
            var_y = max(syy - (sy * sy) / n_tot, 1e-18)
            r2 = np.clip((cov * cov) / (var_x * var_y), 0.0, 1.0 - 1e-12)
            scores = (r2 / (1.0 - r2)) * (n_tot - 2.0)
        else:
            scores = np.zeros(m, dtype=np.float64)

        order = np.argsort(scores)[::-1][: min(self.top_k, m)]
        self._selected_specs_ = [cands[int(i)] for i in order]
        self._fitted_ = True
        return self

    def _out_schema(self, schema: pa.Schema) -> pa.Schema:
        fields = [pa.field(f.name, f.type, nullable=True) for f in schema]
        for ca, cb, op in self._selected_specs_:
            fields.append(pa.field(f"{ca}_{op}_{cb}", pa.float64(), nullable=True))
        return pa.schema(fields)

    def transform_batches(self, batches, schema: pa.Schema):
        if not getattr(self, "_fitted_", False):
            raise RuntimeError("AutoInteractionSelector: call fit() before transform()")
        if self._selected_specs_ and all(col in schema.names for col in self.output_columns()):
            for b in batches:
                yield b
            return
        out_schema = self._out_schema(schema)
        for b in batches:
            arrays = [b.column(f.name) for f in schema]
            for ca, cb, op in self._selected_specs_:
                va = b.column(ca).to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
                vb = b.column(cb).to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
                arrays.append(pa.array(self._eval_op(va, vb, op), type=pa.float64()))
            yield pa.RecordBatch.from_arrays(arrays, schema=out_schema)

    def transform(self, df):
        if self._selected_specs_ and all(col in df.columns for col in self.output_columns()):
            return df
        from cadw import CadwDataFrame
        mg = getattr(df, "_memory_guard", None) or MemoryGuard(max_memory_mb=64)
        out_schema = self._out_schema(df._dataset.schema)
        ds = Dataset.from_batches(out_schema, self.transform_batches(df._iter_filtered_batches(), df._dataset.schema), df._new_dataset_dir())
        return CadwDataFrame(ds, memory_guard=mg, spill_dir=getattr(df, "_spill_dir", None))

    def state_bytes(self) -> int:
        return _HEADER_BYTES + len(self._selected_specs_) * 64 if getattr(self, "_fitted_", False) else 0

    def estimate_state_bytes(self, dc=None) -> int:
        d = max(1, len(self.num_cols))
        return _HEADER_BYTES + d * d * 64

    def to_dict(self) -> dict[str, Any]:
        return {
            "num_cols": list(self.num_cols), "y_col": self.y_col, "top_k": self.top_k,
            "ops": list(self.ops), "selected_specs": [list(s) for s in self._selected_specs_],
            "fitted": bool(getattr(self, "_fitted_", False)),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "AutoInteractionSelector":
        if "state" in d and isinstance(d["state"], dict):
            d = {**d, **d["state"]}
        obj = cls(num_cols=d.get("num_cols", []), y_col=d.get("y_col", "target"), top_k=int(d.get("top_k", 5)), ops=d.get("ops", ("mul", "div", "sub", "add")))
        obj._selected_specs_ = [(s[0], s[1], s[2]) for s in d.get("selected_specs", [])]
        obj._fitted_ = bool(d.get("fitted", False))
        return obj

from cadw.pipeline import register_step_type as _register_step_type
_register_step_type("GroupAggFeatures", GroupAggFeatures)
_register_step_type("AutoInteractionSelector", AutoInteractionSelector)
