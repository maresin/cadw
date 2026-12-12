"""IterativeImputer — out-of-core MICE multivariate chained-equations imputation."""
from __future__ import annotations

from typing import Any, Optional, Sequence

import numpy as np
import pyarrow as pa

from cadw.core.memory_guard import MemoryGuard
from cadw.dataset import Dataset
from cadw.ml.cadwboost import CADWBoostRegressor
from cadw.ml.linear import LinearRegressor
from cadw.steps.base import StatefulTransformer

_HEADER_BYTES = 256

class IterativeImputer(StatefulTransformer):
    """Out-of-core MICE multivariate imputer using LinearRegressor or CADWBoostRegressor."""

    is_barrier = True
    _streamable = False
    cadw_function = "IterativeImputer"

    def __init__(
        self,
        columns: Optional[Sequence[str] | str] = None,
        *,
        estimator: str = "linear",
        max_iter: int = 3,
        add_indicator: bool = False,
        alpha: float = 1.0,
    ) -> None:
        if estimator not in ("linear", "cadwboost"):
            raise ValueError(f"IterativeImputer: estimator must be 'linear' or 'cadwboost'; got {estimator!r}")
        if int(max_iter) < 1:
            raise ValueError(f"IterativeImputer: max_iter must be >= 1; got {max_iter}")
        if isinstance(columns, str):
            self.columns: Optional[list[str]] = [columns]
        elif columns is not None:
            self.columns = list(columns)
        else:
            self.columns = None
        self.estimator = str(estimator)
        self.max_iter = int(max_iter)
        self.add_indicator = bool(add_indicator)
        self.alpha = float(alpha)
        self._init_medians_: dict[str, float] = {}
        self._models_: list[tuple[str, list[str], Any]] = []

    def _resolve_cols(self, df) -> list[str]:
        if self.columns is not None:
            for c in self.columns:
                if c not in df.columns:
                    raise KeyError(f"IterativeImputer: unknown column {c!r}")
            return list(self.columns)
        schema = df._dataset.schema
        assert schema is not None
        return [
            c for c in df.columns
            if pa.types.is_integer(schema.field(c).type) or pa.types.is_floating(schema.field(c).type)
        ]

    def _make_regressor(self, feat_cols: list[str], target_col: str) -> Any:
        if self.estimator == "cadwboost":
            return CADWBoostRegressor(n_estimators=20, max_depth=3, learning_rate=0.1, reg_lambda=self.alpha)
        return LinearRegressor(feat_cols, y_col=target_col, alpha=self.alpha)

    def _fill_init_medians(self, df):
        cur = df
        for col_n, med_v in self._init_medians_.items():
            cur = cur.fillna(med_v, columns=[col_n])
        return cur

    def fit(self, df, target=None, *, memory_guard: Optional[MemoryGuard] = None):
        mg = memory_guard if memory_guard is not None else getattr(df, "_memory_guard", None) or MemoryGuard(max_memory_mb=64)
        cols = self._resolve_cols(df)
        self.columns = cols
        if len(cols) < 2:
            raise ValueError("IterativeImputer: requires at least 2 numeric columns")

        self._init_medians_ = {}
        for c in cols:
            nn = df[df[c].notnull()]
            if nn.count() > 0:
                qv = nn.quantile(c, 0.5)
                self._init_medians_[c] = float(qv[0] if isinstance(qv, list) else qv)
            else:
                self._init_medians_[c] = 0.0

        work_df = self._fill_init_medians(df)
        fitted_chain: list[tuple[str, list[str], Any]] = []

        for _it in range(self.max_iter):
            fitted_chain = []
            for c in cols:
                feat_cols = [f for f in cols if f != c]
                obs_df = df[df[c].notnull()]
                if obs_df.count() < 2:
                    continue
                # Train regressor on observed rows using current imputed predictors
                train_view = work_df[df[c].notnull()]
                reg = self._make_regressor(feat_cols, c)
                try:
                    reg.fit(train_view, target=c, memory_guard=mg)
                except TypeError:
                    reg.fit(train_view, target=c)
                fitted_chain.append((c, feat_cols, reg))
                work_df = self._apply_single_column(df, work_df, c, reg, mg)

        self._models_ = fitted_chain
        mg.check_state(self.estimate_state_bytes(), name="iterative_imputer.state")
        self._fitted_ = True
        return self

    def _apply_single_column(self, orig_df, cur_df, col: str, reg: Any, mg: MemoryGuard):
        from cadw import CadwDataFrame

        pred_df = reg.predict(cur_df)
        pred_col = pred_df._columns[-1]
        out_schema = pa.schema([
            pa.field(c, pa.float64(), nullable=True) if c == col else cur_df._dataset.schema.field(c)
            for c in cur_df._columns
        ])

        def _iter_merged():
            for b_orig, b_cur, b_pred in zip(
                orig_df._iter_filtered_batches(),
                cur_df._iter_filtered_batches(),
                pred_df._iter_filtered_batches(),
            ):
                mg.check_batch(b_cur, name="iterative_imputer.step", extra_factor=2.5)
                raw = b_orig.column(col).to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
                cur_v = b_cur.column(col).to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
                pr_v = b_pred.column(pred_col).to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
                miss = np.isnan(raw)
                filled = np.where(miss, pr_v, cur_v)
                arrays = [pa.array(filled, type=pa.float64()) if c == col else b_cur.column(c) for c in cur_df._columns]
                yield pa.RecordBatch.from_arrays(arrays, schema=out_schema)

        ds = Dataset.from_batches(out_schema, _iter_merged(), cur_df._new_dataset_dir())
        return CadwDataFrame(ds, memory_guard=mg, spill_dir=getattr(cur_df, "_spill_dir", None))

    def transform(self, df):
        if not getattr(self, "_fitted_", False):
            raise RuntimeError("IterativeImputer: call fit() before transform()")
        from cadw import CadwDataFrame

        mg = getattr(df, "_memory_guard", None) or MemoryGuard(max_memory_mb=64)
        cols = self._resolve_cols(df)
        cur_df = self._fill_init_medians(df)

        for col, _feat_cols, reg in self._models_:
            cur_df = self._apply_single_column(df, cur_df, col, reg, mg)

        if not self.add_indicator:
            return cur_df

        ind_fields = [pa.field(f"{c}_isna", pa.int8()) for c in cols]
        out_schema = pa.schema(list(cur_df._dataset.schema) + ind_fields)

        def _iter_with_ind():
            for b_orig, b_cur in zip(df._iter_filtered_batches(), cur_df._iter_filtered_batches()):
                mg.check_batch(b_cur, name="iterative_imputer.indicator", extra_factor=2.0)
                arrays = [b_cur.column(c) for c in cur_df._columns]
                for c in cols:
                    arr = b_orig.column(c).to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
                    arrays.append(pa.array(np.isnan(arr).astype(np.int8), type=pa.int8()))
                yield pa.RecordBatch.from_arrays(arrays, schema=out_schema)

        ds = Dataset.from_batches(out_schema, _iter_with_ind(), cur_df._new_dataset_dir())
        return CadwDataFrame(ds, memory_guard=mg, spill_dir=getattr(df, "_spill_dir", None))

    def estimate_state_bytes(self, dc=None) -> int:
        d = max(1, len(self.columns or []))
        per_m = 65_536 if self.estimator == "cadwboost" else (d * d * 8 + d * 8 + 128)
        return _HEADER_BYTES + len(self._models_) * per_m

    def to_dict(self) -> dict[str, Any]:
        return {
            "columns": list(self.columns) if self.columns is not None else None,
            "estimator": self.estimator,
            "max_iter": self.max_iter,
            "add_indicator": self.add_indicator,
            "alpha": self.alpha,
            "init_medians": dict(self._init_medians_),
            "models": [[c, fcols, m.to_dict()] for c, fcols, m in self._models_],
            "fitted": bool(getattr(self, "_fitted_", False)),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "IterativeImputer":
        if "state" in d and isinstance(d["state"], dict):
            d = {**d, **d["state"]}
        est_kind = str(d.get("estimator", "linear"))
        obj = cls(
            columns=d.get("columns"),
            estimator=est_kind,
            max_iter=int(d.get("max_iter", 3)),
            add_indicator=bool(d.get("add_indicator", False)),
            alpha=float(d.get("alpha", 1.0)),
        )
        obj._init_medians_ = dict(d.get("init_medians", {}))
        reg_cls = CADWBoostRegressor if est_kind == "cadwboost" else LinearRegressor
        obj._models_ = [(c, list(fcols), reg_cls.from_dict(md)) for c, fcols, md in d.get("models", [])]
        obj._fitted_ = bool(d.get("fitted", False))
        return obj

from cadw.pipeline import register_step_type as _register_step_type
_register_step_type("IterativeImputer", IterativeImputer)
