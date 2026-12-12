"""Out-of-core KBinsDiscretizer and streaming PolynomialFeatures."""
from __future__ import annotations

from typing import Any, Optional, Sequence

import numpy as np
import pyarrow as pa

from cadw.core.memory_guard import MemoryGuard
from cadw.dataset import Dataset
from cadw.steps.base import StatefulTransformer

_HEADER_BYTES = 256

class KBinsDiscretizer(StatefulTransformer):
    """Out-of-core continuous feature binner (quantile, uniform, or 1D k-means; ordinal or onehot output)."""

    is_barrier = True
    _streamable = False
    cadw_function = "KBinsDiscretizer"

    def __init__(
        self,
        columns: Optional[Sequence[str] | str] = None,
        *,
        n_bins: int = 5,
        encode: str = "ordinal",
        strategy: str = "quantile",
        subsample: int = 2000,
        random_state: int = 42,
    ) -> None:
        if int(n_bins) < 2:
            raise ValueError(f"KBinsDiscretizer: n_bins must be >= 2; got {n_bins}")
        if encode not in ("ordinal", "onehot"):
            raise ValueError(f"KBinsDiscretizer: encode must be 'ordinal' or 'onehot'; got {encode!r}")
        if strategy not in ("quantile", "uniform", "kmeans"):
            raise ValueError(f"KBinsDiscretizer: strategy must be 'quantile', 'uniform', or 'kmeans'; got {strategy!r}")
        if isinstance(columns, str):
            self.columns: Optional[list[str]] = [columns]
        elif columns is not None:
            self.columns = list(columns)
        else:
            self.columns = None
        self.n_bins = int(n_bins)
        self.encode = str(encode)
        self.strategy = str(strategy)
        self.subsample = int(subsample)
        self.random_state = int(random_state)
        self._bin_edges_: dict[str, list[float]] = {}

    def _resolve_cols(self, df) -> list[str]:
        if self.columns is not None:
            for c in self.columns:
                if c not in df.columns:
                    raise KeyError(f"KBinsDiscretizer: unknown column {c!r}")
            return list(self.columns)
        schema = df._dataset.schema
        assert schema is not None
        return [
            c for c in df.columns
            if pa.types.is_integer(schema.field(c).type) or pa.types.is_floating(schema.field(c).type)
        ]

    def fit(self, df, target=None, *, memory_guard: Optional[MemoryGuard] = None):
        from cadw.ops.sampling import reservoir_sample

        mg = memory_guard if memory_guard is not None else getattr(df, "_memory_guard", None) or MemoryGuard(max_memory_mb=64)
        cols = self._resolve_cols(df)
        self.columns = cols
        self._bin_edges_ = {}
        k = self.n_bins

        for idx, c in enumerate(cols):
            nn = df.select([c])[df[c].notnull()]
            if nn.count() == 0:
                self._bin_edges_[c] = np.linspace(0.0, 1.0, k + 1).tolist()
                continue
            if self.strategy == "uniform":
                lo = float(nn[c].min())
                hi = float(nn[c].max())
                if hi <= lo:
                    hi = lo + 1.0
                self._bin_edges_[c] = np.linspace(lo, hi, k + 1).tolist()
            elif self.strategy == "quantile":
                qs = np.linspace(0.0, 1.0, k + 1).tolist()
                res = nn.quantile(c, qs)
                edges = np.asarray(res if isinstance(res, list) else [res], dtype=np.float64)
                edges = np.maximum.accumulate(edges)
                self._bin_edges_[c] = edges.tolist()
            else:
                mat, _ = reservoir_sample(nn._iter_filtered_batches(), [c], k=self.subsample, seed=self.random_state + idx, memory_guard=mg)
                vals = mat[:, 0] if mat.ndim == 2 and mat.shape[0] > 0 else np.asarray([0.0, 1.0], dtype=np.float64)
                vals = vals[~np.isnan(vals)]
                if len(vals) < k:
                    lo, hi = float(np.min(vals)), float(np.max(vals))
                    self._bin_edges_[c] = np.linspace(lo, hi if hi > lo else lo + 1.0, k + 1).tolist()
                else:
                    centers = np.quantile(vals, np.linspace(0.0, 1.0, k))
                    for _ in range(15):
                        dists = np.abs(vals[:, None] - centers[None, :])
                        labels = np.argmin(dists, axis=1)
                        new_c = np.array([np.mean(vals[labels == j]) if np.any(labels == j) else centers[j] for j in range(k)])
                        if np.allclose(new_c, centers):
                            break
                        centers = np.sort(new_c)
                    mids = 0.5 * (centers[:-1] + centers[1:])
                    edges = np.concatenate([[float(np.min(vals))], mids, [float(np.max(vals))]])
                    self._bin_edges_[c] = edges.tolist()

        mg.check_state(self.estimate_state_bytes(), name="kbins.state")
        self._fitted_ = True
        return self

    def _out_schema(self, schema: pa.Schema) -> pa.Schema:
        cols = self.columns or []
        col_set = set(cols)
        fields: list[pa.Field] = []
        for f in schema:
            if f.name in col_set:
                if self.encode == "ordinal":
                    fields.append(pa.field(f.name, pa.float64(), nullable=True))
                else:
                    for b_i in range(self.n_bins):
                        fields.append(pa.field(f"{f.name}_bin_{b_i}", pa.float64(), nullable=True))
            else:
                fields.append(pa.field(f.name, f.type, nullable=True))
        return pa.schema(fields)

    def transform_batches(self, batches, schema: pa.Schema):
        if not getattr(self, "_fitted_", False):
            raise RuntimeError("KBinsDiscretizer: call fit() before transform()")
        cols = self.columns or []
        col_set = set(cols)
        out_schema = self._out_schema(schema)
        k = self.n_bins

        for b in batches:
            out_arrays: list[pa.Array] = []
            for f in schema:
                if f.name in col_set:
                    arr = b.column(f.name).to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
                    edges = np.asarray(self._bin_edges_[f.name], dtype=np.float64)
                    inner = edges[1:-1] if len(edges) > 2 else np.asarray([], dtype=np.float64)
                    codes = np.clip(np.searchsorted(inner, arr, side="right"), 0, k - 1)
                    if self.encode == "ordinal":
                        out_arrays.append(pa.array(codes.astype(np.float64), type=pa.float64()))
                    else:
                        for b_i in range(k):
                            out_arrays.append(pa.array((codes == b_i).astype(np.float64), type=pa.float64()))
                else:
                    out_arrays.append(b.column(f.name))
            yield pa.RecordBatch.from_arrays(out_arrays, schema=out_schema)

    def transform(self, df):
        from cadw import CadwDataFrame
        mg = getattr(df, "_memory_guard", None) or MemoryGuard(max_memory_mb=64)
        self.columns = self._resolve_cols(df)
        out_schema = self._out_schema(df._dataset.schema)
        ds = Dataset.from_batches(out_schema, self.transform_batches(df._iter_filtered_batches(), df._dataset.schema), df._new_dataset_dir())
        return CadwDataFrame(ds, memory_guard=mg, spill_dir=getattr(df, "_spill_dir", None))

    def state_bytes(self) -> int:
        return _HEADER_BYTES + len(self._bin_edges_) * (self.n_bins + 1) * 8 if self._bin_edges_ else 0

    def estimate_state_bytes(self, dc=None) -> int:
        d = len(self.columns) if self.columns else (len(getattr(dc, "columns", ())) or 4)
        return _HEADER_BYTES + d * (self.n_bins + 1) * 8

    def to_dict(self) -> dict[str, Any]:
        return {
            "columns": list(self.columns) if self.columns is not None else None,
            "n_bins": self.n_bins, "encode": self.encode, "strategy": self.strategy,
            "subsample": self.subsample, "random_state": self.random_state,
            "bin_edges": dict(self._bin_edges_), "fitted": bool(getattr(self, "_fitted_", False)),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "KBinsDiscretizer":
        if "state" in d and isinstance(d["state"], dict):
            d = {**d, **d["state"]}
        obj = cls(
            columns=d.get("columns"), n_bins=int(d.get("n_bins", 5)),
            encode=d.get("encode", "ordinal"), strategy=d.get("strategy", "quantile"),
            subsample=int(d.get("subsample", 2000)), random_state=int(d.get("random_state", 42)),
        )
        obj._bin_edges_ = dict(d.get("bin_edges", {}))
        obj._fitted_ = bool(d.get("fitted", False))
        return obj

class PolynomialFeatures(StatefulTransformer):
    """Stateless streaming degree-2 polynomial and interaction feature generator."""

    is_barrier = False
    _streamable = True
    cadw_function = "PolynomialFeatures"

    def __init__(
        self,
        columns: Optional[Sequence[str] | str] = None,
        *,
        degree: int = 2,
        interaction_only: bool = False,
        include_bias: bool = False,
    ) -> None:
        if int(degree) != 2:
            raise ValueError(f"PolynomialFeatures: currently supports degree=2; got {degree}")
        if isinstance(columns, str):
            self.columns: Optional[list[str]] = [columns]
        elif columns is not None:
            self.columns = list(columns)
        else:
            self.columns = None
        self.degree = int(degree)
        self.interaction_only = bool(interaction_only)
        self.include_bias = bool(include_bias)

    def fit_iter(self, batches, schema: pa.Schema):
        if self.columns is None:
            self.columns = [
                f.name for f in schema
                if pa.types.is_integer(f.type) or pa.types.is_floating(f.type)
            ]
        for b in batches:
            yield b
        self._fitted_ = True

    def fit(self, df, target=None, *, memory_guard: Optional[MemoryGuard] = None):
        schema = df._dataset.schema
        assert schema is not None
        if self.columns is None:
            self.columns = [
                c for c in df.columns
                if pa.types.is_integer(schema.field(c).type) or pa.types.is_floating(schema.field(c).type)
            ]
        self._fitted_ = True
        return self

    def _pair_specs(self, cols: list[str]) -> list[tuple[str, int, int]]:
        specs: list[tuple[str, int, int]] = []
        d = len(cols)
        for i in range(d):
            start_j = i + 1 if self.interaction_only else i
            for j in range(start_j, d):
                name = f"{cols[i]}^2" if i == j else f"{cols[i]}*{cols[j]}"
                specs.append((name, i, j))
        return specs

    def _out_schema(self, schema: pa.Schema, cols: list[str]) -> pa.Schema:
        fields = [pa.field(f.name, f.type, nullable=True) for f in schema]
        if self.include_bias:
            fields.append(pa.field("poly_bias", pa.float64(), nullable=True))
        for name, _i, _j in self._pair_specs(cols):
            fields.append(pa.field(name, pa.float64(), nullable=True))
        return pa.schema(fields)

    def transform_batches(self, batches, schema: pa.Schema):
        from cadw.ops.batch import batch_to_float64_matrix

        cols = self.columns if self.columns is not None else [
            f.name for f in schema
            if pa.types.is_integer(f.type) or pa.types.is_floating(f.type)
        ]
        specs = self._pair_specs(cols)
        out_schema = self._out_schema(schema, cols)
        for b in batches:
            nb = b.num_rows
            arrays = [b.column(f.name) for f in schema]
            if self.include_bias:
                arrays.append(pa.array(np.ones(nb, dtype=np.float64), type=pa.float64()))
            if cols and specs and nb > 0:
                mat = batch_to_float64_matrix(b, cols)
                for _name, i, j in specs:
                    arrays.append(pa.array(mat[:, i] * mat[:, j], type=pa.float64()))
            elif specs:
                for _name, _i, _j in specs:
                    arrays.append(pa.array([], type=pa.float64()))
            yield pa.RecordBatch.from_arrays(arrays, schema=out_schema)

    def transform(self, df):
        from cadw import CadwDataFrame
        mg = getattr(df, "_memory_guard", None) or MemoryGuard(max_memory_mb=64)
        self.fit(df, memory_guard=mg)
        cols = self.columns or []
        out_schema = self._out_schema(df._dataset.schema, cols)
        ds = Dataset.from_batches(out_schema, self.transform_batches(df._iter_filtered_batches(), df._dataset.schema), df._new_dataset_dir())
        return CadwDataFrame(ds, memory_guard=mg, spill_dir=getattr(df, "_spill_dir", None))

    def state_bytes(self) -> int:
        return 0

    def estimate_state_bytes(self, dc=None) -> int:
        return 128

    def to_dict(self) -> dict[str, Any]:
        return {
            "columns": list(self.columns) if self.columns is not None else None,
            "degree": self.degree, "interaction_only": self.interaction_only,
            "include_bias": self.include_bias, "fitted": bool(getattr(self, "_fitted_", False)),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "PolynomialFeatures":
        if "state" in d and isinstance(d["state"], dict):
            d = {**d, **d["state"]}
        obj = cls(
            columns=d.get("columns"), degree=int(d.get("degree", 2)),
            interaction_only=bool(d.get("interaction_only", False)),
            include_bias=bool(d.get("include_bias", False)),
        )
        obj._fitted_ = bool(d.get("fitted", False))
        return obj

from cadw.pipeline import register_step_type as _register_step_type
_register_step_type("KBinsDiscretizer", KBinsDiscretizer)
_register_step_type("PolynomialFeatures", PolynomialFeatures)
