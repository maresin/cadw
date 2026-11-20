"""Core fit/transform/predict contracts. No Pipeline, no serialization."""
from __future__ import annotations
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from cadw.dataframe import CadwDataFrame


class Fittable(ABC):
    # v1.1: __dict__ needed for per-instance _fitted_; __slots__=()
    # in base classes would block assignment. Subclasses may keep
    # their own __slots__ (augments, doesn't restrict).

    _fitted_: bool = False   # class default; set True in fit()

    @abstractmethod
    def fit(self, df: "CadwDataFrame", target: Optional[str] = None) -> "Fittable":
        ...

    def state_bytes(self) -> int:
        return 0

    def _ensure_ready_for(self, operation: str):
        """Raise if fit() not called. Call from transform/predict."""
        if not getattr(self, "_fitted_", False):
            raise RuntimeError(
                f"{type(self).__name__}.{operation}: not fitted; "
                f"call fit() first")

    def _ensure_input_columns(self, expected, available, *,
                              operation="transform"):
        """Raise if any expected column missing from available."""
        av = set(available)
        missing = [c for c in expected if c not in av]
        if missing:
            raise RuntimeError(
                f"{type(self).__name__}.{operation}: missing input "
                f"columns {missing} (expected {list(expected)}, "
                f"got {list(available)})")

    # ---- YAML-formula planning (standalone) ----
    cadw_function: Optional[str] = None

    def _formula_extras(self) -> dict:
        """Override: data-dependent / hyperparameter values for ram_formula."""
        return {}

    def estimate_output_rows(self, n_rows: int, input_schema) -> int | None:
        """Compilation hook: post-step row count. Default: pass-through."""
        return n_rows

    def estimate_seconds_per_row(self) -> float | None:
        """Compilation hook: per-row fit+transform time estimate.

        None = unknown; CompiledPipeline.est_seconds becomes None.
        Populate after benchmarks (bench_* in scripts/).
        """
        return None

    def estimate_output_cardinality(self, sample_df=None) -> int | None:
        """Compilation hook: estimate output column count.

        None = cannot estimate. Override in generators (OHE, Poly).
        """
        return None

    def cardinality_columns(self) -> list[str]:
        """Compilation hook: columns to sample-scan for cardinality.

        Empty = nothing to scan (e.g., scaler transforms in-place).
        """
        return []

    def _plan_batch(self, df, **extra):
        """Plan batch via YAML card + MemoryGuard.

        Returns BatchParams (with .batch_size, .state_bytes) or None
        if cadw_function is None, no card registered, or no guard.

        Standalone users get the same YAML-formula protection as
        Pipeline preflight. Callers keep derive_batch_size() as fallback.
        """
        cf = getattr(self, "cadw_function", None)
        if cf is None:
            return None
        mg = getattr(df, "_memory_guard", None)
        if mg is None or not hasattr(mg, "plan_op"):
            return None
        from cadw.core.models import DataChars
        try:
            schema = df._dataset.schema
            n_rows = df.count()
            row_size = mg.estimate_row_size_from_schema(schema)
        except Exception:
            return None
        merged = {**self._formula_extras(), **extra}
        dc = DataChars(
            schema=schema,
            n_rows=int(n_rows),
            row_size_bytes=int(row_size),
            extras=merged or None,
        )
        return mg.plan_op(cf, dc)


class Transformer(Fittable):

    @abstractmethod
    def transform(self, df: "CadwDataFrame") -> "CadwDataFrame":
        ...

    def fit_transform(self, df, target=None):
        return self.fit(df, target=target).transform(df)

    def output_schema(self, input_schema):
        """Contract: post-transform schema. Default pass-through.

        Override in generating transformers (PCA, OneHot) so that
        Pipeline.plan can validate the column chain.
        """
        return input_schema


class StatelessTransformer(Transformer):
    def fit(self, df, target=None):
        return self


class StatefulTransformer(Transformer):
    """Marker: fit() stores state; transform() reads it."""


class Predictor(Fittable):

    @abstractmethod
    def predict(self, df: "CadwDataFrame") -> "CadwDataFrame":
        ...
