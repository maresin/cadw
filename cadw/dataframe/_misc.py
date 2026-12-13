# cadw/dataframe/_misc.py
# v0.9.26l (B.1 step 6): _MiscMixin (leaf props/helpers).
# Symbols: unique, _normalize_on, _groupby_impl, ts, plot.
# Extracted verbatim from _core.py; no logic change.

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Sequence
from ._mixin_base import _DataFrameMixinBase
if TYPE_CHECKING:
    from ._core import CadwDataFrame

from cadw.ops.groupby import groupby_aggregate


class _MiscMixin(_DataFrameMixinBase):
    """Small leaf properties/helpers (v0.9.26l)."""
    def unique(self, column: str) -> "CadwDataFrame":
        if column not in self._columns:
            raise KeyError(f"unique: column {column!r} not in selection")
        cols = list(self._columns)
        result = groupby_aggregate(
            self._iter_filtered_batches(),
            [column],
            [column],
            ["count"],
            self._memory_guard,
            self._spill_dir / "unique",
            log=False,
        )
        # результат: by=column, val_count; оставляем только сам столбец
        res_any: Any = result
        values_only = res_any.select([column])
        # восстанавливаем остальные колонки? нет — unique возвращает только колонку
        return self._wrap_result_table(values_only)


    def _normalize_on(
        self, on: "str | Sequence[str]", *, fn_name: str,
    ) -> list[str]:
        """Normalize `on` to list[str], validate each column exists.

        v0.8.6: multi-column `on` (`on=["ts", "sensor"]`) — lexicographic
        composite sort. Accepts str (backward compat) or Sequence[str].
        """
        if isinstance(on, str):
            on_cols = [on]
        else:
            on_cols = list(on)
        if not on_cols:
            raise ValueError(f"{fn_name}: on must be non-empty")
        for c in on_cols:
            if c not in self._columns:
                raise KeyError(
                    f"{fn_name}: on column {c!r} not in {self._columns}"
                )
        return on_cols


    def _groupby_impl(
        self, by_cols, agg_columns, agg_funcs, *, combiner: bool = False
    ) -> "CadwDataFrame":
        for c in list(by_cols) + list(agg_columns):
            if c not in self._columns:
                raise KeyError(
                    f"groupby: column {c!r} not in current selection {self._columns}"
                )
        result = groupby_aggregate(
            self._iter_filtered_batches(),
            by_cols,
            agg_columns,
            agg_funcs,
            self._memory_guard,
            self._spill_dir / "groupby",
            combiner=combiner,
            log=False,
        )
        return self._wrap_result_table(result)


    def estimate_memory(self, op: str, **params) -> dict:
        """Pre-flight RAM estimate for a named op/model.

        v0.9.97. Looks up YAML card state fields, evaluates the
        formula against ``MemoryGuard.available_bytes()``, returns a
        fit decision plus curated alternatives.

        See ``docs/SESSION_BRIEF_v0.9.97.md`` §3 and
        ``docs/ml_tools/METHODOLOGY_ALGORITHM_SELECTION.md`` §5-§6.

        Parameters
        ----------
        op : str
            Model/op name. Accepted forms: ``cadw_function``
            (``"fit_linear"``), ``"cadw_module::cadw_function"``
            (``"cadw.ml.linear::fit_linear"``), or YAML card
            ``name`` (``"Linear/Ridge"``).
        **params
            Axis values: ``n``, ``d``, ``k``, ``K``, ``batch``,
            ``w``, ``N``, ``n_groups``. Required axes are those
            with power > 0 in ``bounded_state_dims``. Missing axis
            -> ``ValueError``.

        Returns
        -------
        dict
            Keys: ``fits`` (bool), ``est_ram_mb`` (float | None),
            ``bottleneck`` (str), ``available_mb`` (float),
            ``alternatives`` (list[str]).
            For ``n_scalability='refuse_at_guard'`` cards,
            ``est_ram_mb`` is None.

        Examples
        --------
        >>> df.estimate_memory("fit_linear", d=100)
        {'fits': True, 'est_ram_mb': 0.16, ...}
        >>> df.estimate_memory("fit_binseg", n=10_000_000)
        {'fits': False, 'est_ram_mb': None, ...}
        """
        from cadw.ml._memory_estimate import estimate_from_yaml
        return estimate_from_yaml(op, self._memory_guard, **params)


    @property
    def ts(self):
        """Time-series accessor (v0.9.24): df.ts.lag / .rolling_features / .fit_forecaster / ...

        Thin wrappers over cadw.ts.*. No logic lives in the accessor.
        """
        from cadw.accessors._ts import _TsAccessor
        return _TsAccessor(self)


    @property
    def plot(self):
        """Plot accessor: df.plot.hist(col) / df.plot.plotly.hist(col)."""
        from cadw.plot_accessor import _PlotAccessor
        return _PlotAccessor(self._as_df())



    def profile(self, *, title: str = "CADW Dataset Profile Report", bins: int = 20, top_k: int = 5):
        """Single-pass streaming dataset profile report (HTML/SVG in Jupyter + JSON)."""
        from cadw.ops.profiler import profile_dataset
        return profile_dataset(self._as_df(), title=title, bins=bins, top_k=top_k)


    def validate_schema(self, rules=None, *, strict: bool = False, raise_on_error: bool = True, run_name: str = "cadw_schema_check"):
        """Validate this DataFrame against a SchemaValidator or ExpectationSuite contract."""
        from cadw.ops.schema_validator import SchemaValidator
        if isinstance(rules, SchemaValidator):
            return rules.validate(self._as_df(), raise_on_error=raise_on_error)
        val = SchemaValidator(rules=rules, strict=strict, raise_on_error=raise_on_error, run_name=run_name)
        return val.validate(self._as_df())


    def detect_drift(self, reference_df, *, columns=None, psi_threshold: float = 0.2, p_value_threshold: float = 0.05, share_threshold: float = 0.3):
        """Compare this DataFrame against a reference DataFrame using PSI, KS, and Chi2 tests."""
        from cadw.ops.drift_detector import DriftDetector
        det = DriftDetector(
            columns=columns,
            psi_threshold=psi_threshold,
            p_value_threshold=p_value_threshold,
            share_threshold=share_threshold,
        ).fit(reference_df)
        return det.detect(self._as_df())
