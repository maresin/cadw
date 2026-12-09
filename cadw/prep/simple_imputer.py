"""SimpleImputer — fit-learned per-column univariate imputation.

sklearn-like: fit computes per-column statistic (mean / median /
most_frequent / constant), transform applies that statistic to the
same columns. Unlike CadwDataFrame.fillna(value="median"), this is a
fit-once-transform-many Step (train/test consistent, no leakage).

Streaming:
  - strategy in {mean, constant}  -> fit_iter works (single pass)
  - strategy in {median, most_frequent} -> eager fit only
    (fit_iter raises NotImplementedError -> pipeline eager fallback)

Pipeline:
    pipe.add_step("imp", SimpleImputer(strategy="median"))
    pipe.fit(train_df)
    pipe.transform(test_df)  # applies train median
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional, Sequence

import pyarrow as pa
import pyarrow.compute as pc

from cadw.steps.base import StatefulTransformer

_log = logging.getLogger("cadw.prep.simple_imputer")

_STREAMABLE_STRATEGIES = frozenset({"mean", "constant"})
_VALID_STRATEGIES = frozenset({
    "mean", "median", "most_frequent", "constant",
})


class SimpleImputer(StatefulTransformer):
    """Per-column univariate imputation Step (sklearn parity)."""

    is_barrier = False
    _streamable = True

    def __init__(
        self,
        columns: "Optional[Sequence[str]]" = None,
        strategy: str = "mean",
        fill_value: "Optional[object]" = None,
    ) -> None:
        if strategy not in _VALID_STRATEGIES:
            raise ValueError(
                f"SimpleImputer: strategy must be one of "
                f"{sorted(_VALID_STRATEGIES)}; got {strategy!r}")
        if strategy == "constant" and fill_value is None:
            raise ValueError(
                "SimpleImputer: strategy='constant' requires fill_value")
        if strategy != "constant" and fill_value is not None:
            raise ValueError(
                f"SimpleImputer: fill_value only for strategy='constant'; "
                f"got strategy={strategy!r}, fill_value={fill_value!r}")
        self.columns = list(columns) if columns is not None else None
        self.strategy = strategy
        self.fill_value = fill_value
        self._stats: dict = {}
        self._fitted_: bool = False

    # ---- fit ----

    def fit(self, df, target=None):
        cols = self._resolve_columns(df._dataset.schema)
        for c in cols:
            self._stats[c] = self._compute_stat_from_df(df, c)
        self._fitted_ = True
        return self

    def fit_iter(self, batch_factory, template_df):
        if self.strategy not in _STREAMABLE_STRATEGIES:
            raise NotImplementedError(
                f"SimpleImputer({self.strategy!r}): streaming fit not "
                f"supported; use eager fit. Streaming strategies: "
                f"{sorted(_STREAMABLE_STRATEGIES)}")
        cols = self._resolve_columns(template_df._dataset.schema)
        sums = {c: 0.0 for c in cols}
        counts = {c: 0 for c in cols}
        for batch in batch_factory():
            for c in cols:
                arr = batch.column(c)
                filled = pc.fill_null(arr, pa.scalar(0.0, type=arr.type))
                sums[c] += float(pc.sum(filled).as_py() or 0.0)
                counts[c] += len(arr) - arr.null_count
        for c in cols:
            if self.strategy == "constant":
                self._stats[c] = self.fill_value
            elif counts[c] > 0:
                self._stats[c] = sums[c] / counts[c]
            else:
                self._stats[c] = None
        self._fitted_ = True
        return self

    def _resolve_columns(self, schema) -> list:
        if self.columns is not None:
            names = list(schema.names)
            for c in self.columns:
                if c not in names:
                    raise KeyError(
                        f"SimpleImputer: column {c!r} not in {names}")
            return list(self.columns)
        return [
            f.name for f in schema
            if pa.types.is_integer(f.type) or pa.types.is_floating(f.type)
        ]

    def _compute_stat_from_df(self, df, column: str):
        if self.strategy == "constant":
            return self.fill_value
        if self.strategy == "mean":
            from cadw.ops.reduce import reduce, MeanOp
            def _sel():
                for b in df._iter_filtered_batches():
                    yield b.select([column])
            return reduce(_sel(), MeanOp(column), df._memory_guard,
                          log=False)
        if self.strategy == "median":
            from cadw.ops.quantile import quantile
            spill = self._safe_spill_dir(df, column)
            def _sel():
                for b in df._iter_filtered_batches():
                    yield b.select([column])
            res = quantile(_sel(), column, [0.5], df._memory_guard,
                           spill, interpolation="linear", log=False)
            return res[0] if isinstance(res, (list, tuple)) else res
        if self.strategy == "most_frequent":
            counts: dict = {}
            for b in df._iter_filtered_batches():
                for v in b.column(column).to_pylist():
                    if v is None:
                        continue
                    counts[v] = counts.get(v, 0) + 1
            if not counts:
                return None
            return max(counts.items(), key=lambda kv: kv[1])[0]
        raise ValueError(
            f"SimpleImputer: internal error, unknown strategy "
            f"{self.strategy!r}")

    def _safe_spill_dir(self, df, column: str):
        base = getattr(df, "_spill_dir", None)
        if base is not None:
            return base / f"simple_imputer_{column}"
        import tempfile
        return Path(tempfile.mkdtemp(prefix=f"cadw_imp_{column}_"))

    # ---- transform ----

    def transform(self, df):
        if not self._fitted_:
            raise RuntimeError(
                "SimpleImputer: not fitted; call fit() first")
        out_schema = self.output_schema(df._dataset.schema)

        def _iter():
            for b in df._iter_filtered_batches():
                yield self.transform_batch(b)

        from cadw.dataset import Dataset
        from cadw.dataframe import CadwDataFrame
        new_ds = Dataset.from_batches(
            out_schema, _iter(), df._new_dataset_dir())
        return CadwDataFrame(
            new_ds,
            memory_guard=df._memory_guard,
            spill_dir=df._spill_dir,
        )

    def transform_batch(self, batch):
        if not self._fitted_:
            raise RuntimeError(
                "SimpleImputer: not fitted; call fit() first")
        out_schema = self.output_schema(batch.schema)
        arrays = []
        for f in batch.schema:
            arr = batch.column(f.name)
            if f.name in self._stats:
                stat = self._stats[f.name]
                if stat is not None:
                    try:
                        scalar = pa.scalar(stat, type=f.type)
                        arr = pc.fill_null(arr, scalar)
                    except (pa.ArrowInvalid, pa.ArrowTypeError) as e:
                        raise TypeError(
                            f"SimpleImputer: stat {stat!r} incompatible "
                            f"with column {f.name!r} type {f.type}: {e}"
                        ) from e
            arrays.append(arr)
        return pa.RecordBatch.from_arrays(arrays, schema=out_schema)

    def output_schema(self, input_schema):
        cols = self._resolve_columns(input_schema)
        col_set = set(cols)
        return pa.schema([
            pa.field(f.name, f.type, nullable=True)
            if f.name in col_set else f
            for f in input_schema
        ])

    # ---- planning / state ----

    def estimate_state_bytes(self, dc):
        n = len(self._stats) if self._stats else len(
            self._resolve_columns(dc.schema))
        return n * 64

    def state_bytes(self):
        return len(self._stats) * 64

    # ---- serialization ----

    def _get_state(self):
        return {"stats": dict(self._stats)}

    def _set_state(self, state):
        self._stats = dict(state.get("stats", {}))
        self._fitted_ = bool(self._stats)


def _register_simple_imputer():
    try:
        from cadw.pipeline import _STEP_REGISTRY
        _STEP_REGISTRY["SimpleImputer"] = SimpleImputer
        SimpleImputer.__serialization_name__ = "SimpleImputer"
    except Exception:
        pass


_register_simple_imputer()


__all__ = ["SimpleImputer"]
