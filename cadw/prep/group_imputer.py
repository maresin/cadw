"""GroupImputer — fit-learned conditional (per-category) out-of-core imputation."""
from __future__ import annotations

from typing import Any, Optional, Sequence

import numpy as np
import pyarrow as pa

from cadw.core.memory_guard import MemoryGuard
from cadw.dataset import Dataset
from cadw.steps.base import StatefulTransformer

_HEADER_BYTES = 256
_VALID_GROUP_STRATEGIES = frozenset({"mean", "median", "most_frequent"})

class GroupImputer(StatefulTransformer):
    """Conditional per-group imputation Step with global fallback and optional missingness indicators."""

    is_barrier = True
    _streamable = False
    cadw_function = "GroupImputer"

    def __init__(
        self,
        columns: Optional[Sequence[str] | str] = None,
        *,
        group_cols: Sequence[str] | str,
        strategy: str = "median",
        add_indicator: bool = False,
    ) -> None:
        if strategy not in _VALID_GROUP_STRATEGIES:
            raise ValueError(f"GroupImputer: strategy must be one of {sorted(_VALID_GROUP_STRATEGIES)}; got {strategy!r}")
        self.group_cols = [group_cols] if isinstance(group_cols, str) else list(group_cols)
        if not self.group_cols:
            raise ValueError("GroupImputer: group_cols must be non-empty")
        if isinstance(columns, str):
            self.columns: Optional[list[str]] = [columns]
        elif columns is not None:
            self.columns = list(columns)
        else:
            self.columns = None
        self.strategy = str(strategy)
        self.add_indicator = bool(add_indicator)
        self._group_fill_: dict[str, dict[tuple[Any, ...], Any]] = {}
        self._global_fill_: dict[str, Any] = {}

    def _resolve_cols(self, df) -> list[str]:
        gset = set(self.group_cols)
        if self.columns is not None:
            for c in self.columns:
                if c not in df.columns:
                    raise KeyError(f"GroupImputer: unknown column {c!r}")
            return list(self.columns)
        schema = df._dataset.schema
        assert schema is not None
        if self.strategy in ("mean", "median"):
            return [
                c for c in df.columns
                if c not in gset and (pa.types.is_integer(schema.field(c).type) or pa.types.is_floating(schema.field(c).type))
            ]
        return [c for c in df.columns if c not in gset]

    def fit(self, df, target=None, *, memory_guard: Optional[MemoryGuard] = None):
        mg = memory_guard if memory_guard is not None else getattr(df, "_memory_guard", None) or MemoryGuard(max_memory_mb=64)
        for gc in self.group_cols:
            if gc not in df.columns:
                raise KeyError(f"GroupImputer: group_col {gc!r} not in {df.columns}")

        cols = self._resolve_cols(df)
        self.columns = cols
        self._group_fill_ = {c: {} for c in cols}
        self._global_fill_ = {}

        for c in cols:
            non_null = df.select([*self.group_cols, c])[df[c].notnull()]
            if non_null.count() == 0:
                self._global_fill_[c] = 0.0 if self.strategy in ("mean", "median") else ""
                continue

            if self.strategy == "mean":
                self._global_fill_[c] = float(non_null.mean(c))
                sorted_df = non_null.sort_values(self.group_cols, ascending=True)
                cur_key: Optional[tuple[Any, ...]] = None
                cur_sum = 0.0
                cur_cnt = 0
                for b in sorted_df._iter_filtered_batches():
                    mg.check_batch(b, name="group_imputer.fit_mean", extra_factor=1.2)
                    g_cols_b = [b.column(gc).to_pylist() for gc in self.group_cols]
                    vals_b = b.column(c).to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
                    for r_key, v in zip(zip(*g_cols_b), vals_b):
                        if np.isnan(v):
                            continue
                        k_tup = tuple(r_key)
                        if k_tup != cur_key:
                            if cur_key is not None and cur_cnt > 0:
                                self._group_fill_[c][cur_key] = cur_sum / cur_cnt
                            cur_key = k_tup
                            cur_sum = float(v)
                            cur_cnt = 1
                        else:
                            cur_sum += float(v)
                            cur_cnt += 1
                if cur_key is not None and cur_cnt > 0:
                    self._group_fill_[c][cur_key] = cur_sum / cur_cnt
            elif self.strategy == "median":
                q_glob = non_null.quantile(c, 0.5)
                self._global_fill_[c] = float(q_glob[0] if isinstance(q_glob, list) else q_glob)
                sorted_df = non_null.sort_values([*self.group_cols, c], ascending=True)
                # Pass 1: streaming group counts over sorted stream (O(n_groups) state)
                grp_sizes: dict[tuple[Any, ...], int] = {}
                cur_k: Optional[tuple[Any, ...]] = None
                cur_n = 0
                for b in sorted_df._iter_filtered_batches():
                    mg.check_batch(b, name="group_imputer.fit_median_cnt", extra_factor=1.2)
                    g_cols_b = [b.column(gc).to_pylist() for gc in self.group_cols]
                    vals_b = b.column(c).to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
                    for r_key, v in zip(zip(*g_cols_b), vals_b):
                        if np.isnan(v):
                            continue
                        k_tup = tuple(r_key)
                        if k_tup != cur_k:
                            if cur_k is not None:
                                grp_sizes[cur_k] = cur_n
                            cur_k = k_tup
                            cur_n = 1
                        else:
                            cur_n += 1
                if cur_k is not None:
                    grp_sizes[cur_k] = cur_n

                # Pass 2: O(1)-per-group streaming extraction of middle order statistics
                pos_in_grp: dict[tuple[Any, ...], int] = {}
                lo_val: dict[tuple[Any, ...], float] = {}
                for b in sorted_df._iter_filtered_batches():
                    mg.check_batch(b, name="group_imputer.fit_median", extra_factor=1.2)
                    g_cols_b = [b.column(gc).to_pylist() for gc in self.group_cols]
                    vals_b = b.column(c).to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
                    for r_key, v in zip(zip(*g_cols_b), vals_b):
                        if np.isnan(v):
                            continue
                        k_tup = tuple(r_key)
                        sz = grp_sizes.get(k_tup, 0)
                        if sz <= 0:
                            continue
                        idx = pos_in_grp.get(k_tup, 0)
                        pos_in_grp[k_tup] = idx + 1
                        if idx == (sz - 1) // 2:
                            lo_val[k_tup] = float(v)
                        if idx == sz // 2:
                            self._group_fill_[c][k_tup] = 0.5 * (lo_val.get(k_tup, float(v)) + float(v))
            else:
                vc = non_null.value_counts(c)
                self._global_fill_[c] = vc.column(0).to_pylist()[0]
                # O(1)-per-group streaming run-length mode over external-sorted (group_cols, c)
                sorted_df = non_null.sort_values([*self.group_cols, c], ascending=True)
                cur_key: Optional[tuple[Any, ...]] = None
                cur_val: Any = None
                cur_run = 0
                best_val: Any = None
                best_run = 0
                for b in sorted_df._iter_filtered_batches():
                    mg.check_batch(b, name="group_imputer.fit_mode", extra_factor=1.2)
                    g_cols_b = [b.column(gc).to_pylist() for gc in self.group_cols]
                    vals_b = b.column(c).to_pylist()
                    for r_key, v in zip(zip(*g_cols_b), vals_b):
                        if v is None:
                            continue
                        k_tup = tuple(r_key)
                        if k_tup != cur_key:
                            if cur_key is not None and best_run > 0:
                                self._group_fill_[c][cur_key] = best_val
                            cur_key = k_tup
                            cur_val = v
                            cur_run = 1
                            best_val = v
                            best_run = 1
                        elif v == cur_val:
                            cur_run += 1
                            if cur_run > best_run:
                                best_run = cur_run
                                best_val = v
                        else:
                            cur_val = v
                            cur_run = 1
                if cur_key is not None and best_run > 0:
                    self._group_fill_[c][cur_key] = best_val

        mg.check_state(self.estimate_state_bytes(), name="group_imputer.state")
        self._fitted_ = True
        return self

    def transform(self, df):
        if not getattr(self, "_fitted_", False):
            raise RuntimeError("GroupImputer: call fit() before transform()")
        from cadw import CadwDataFrame

        mg = getattr(df, "_memory_guard", None) or MemoryGuard(max_memory_mb=64)
        cols = self._resolve_cols(df)
        target_set = set(cols)
        schema = df._dataset.schema
        assert schema is not None

        def _impute_batch(b: pa.RecordBatch) -> tuple[list[pa.Array], list[pa.Array]]:
            g_cols_b = [b.column(gc).to_pylist() for gc in self.group_cols]
            group_keys = [tuple(rk) for rk in zip(*g_cols_b)]
            mod_arrays: list[pa.Array] = []
            ind_arrays: list[pa.Array] = []
            for c in cols:
                raw_list = b.column(c).to_pylist()
                g_map = self._group_fill_.get(c, {})
                glob_v = self._global_fill_[c]
                ftype = schema.field(c).type
                if pa.types.is_null(ftype):
                    ftype = pa.scalar(glob_v).type
                out_list = []
                ind_list = []
                for k_tup, v in zip(group_keys, raw_list):
                    is_miss = v is None or (isinstance(v, float) and np.isnan(v))
                    ind_list.append(1 if is_miss else 0)
                    out_list.append(g_map.get(k_tup, glob_v) if is_miss else v)
                mod_arrays.append(pa.array(out_list, type=ftype))
                if self.add_indicator:
                    ind_arrays.append(pa.array(ind_list, type=pa.int8()))
            return mod_arrays, ind_arrays

        ind_fields = [pa.field(f"{c}_isna", pa.int8()) for c in cols] if self.add_indicator else []
        base_fields = [
            pa.field(c, pa.scalar(self._global_fill_[c]).type, nullable=True)
            if (c in self._global_fill_ and pa.types.is_null(schema.field(c).type))
            else schema.field(c)
            for c in df._columns
        ]
        out_schema = pa.schema(base_fields + ind_fields)

        def _iter_full():
            for b in df._iter_filtered_batches():
                mg.check_batch(b, name="group_imputer.transform", extra_factor=1.2)
                mod_arrs, ind_arrs = _impute_batch(b)
                mod_by_name = dict(zip(cols, mod_arrs))
                arrays = [mod_by_name[c] if c in target_set else b.column(c) for c in df._columns]
                arrays.extend(ind_arrs)
                yield pa.RecordBatch.from_arrays(arrays, schema=out_schema)

        ds = Dataset.from_batches(out_schema, _iter_full(), df._new_dataset_dir())
        return CadwDataFrame(ds, memory_guard=mg, spill_dir=getattr(df, "_spill_dir", None))

    def estimate_state_bytes(self, dc=None) -> int:
        n_entries = sum(len(m) for m in self._group_fill_.values())
        return _HEADER_BYTES + n_entries * 64 + len(self._global_fill_) * 32

    def to_dict(self) -> dict[str, Any]:
        ser_groups = {
            c: [[list(k), v] for k, v in m.items()]
            for c, m in self._group_fill_.items()
        }
        return {
            "columns": list(self.columns) if self.columns is not None else None,
            "group_cols": list(self.group_cols),
            "strategy": self.strategy,
            "add_indicator": self.add_indicator,
            "group_fill": ser_groups,
            "global_fill": dict(self._global_fill_),
            "fitted": bool(getattr(self, "_fitted_", False)),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "GroupImputer":
        if "state" in d and isinstance(d["state"], dict):
            d = {**d, **d["state"]}
        obj = cls(
            columns=d.get("columns"),
            group_cols=d["group_cols"],
            strategy=d.get("strategy", "median"),
            add_indicator=bool(d.get("add_indicator", False)),
        )
        obj._group_fill_ = {
            c: {tuple(k): v for k, v in pairs}
            for c, pairs in d.get("group_fill", {}).items()
        }
        obj._global_fill_ = dict(d.get("global_fill", {}))
        obj._fitted_ = bool(d.get("fitted", False))
        return obj

from cadw.pipeline import register_step_type as _register_step_type
_register_step_type("GroupImputer", GroupImputer)
