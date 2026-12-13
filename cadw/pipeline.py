"""Out-of-core pipeline (v0.9.0b).

First step of v0.9.0 "out-of-core framework": chain of Transformers
with plan-first feasibility check.

Design:
  - Sequence-first. DAG (via `inputs=[...]`) — v0.9.1.
  - Model always LAST step. `transform()` stops before it; `predict()`
    requires it.
  - `fit` always calls `plan(df)` first: raises PipelineMemoryError if
    total_state > state_limit BEFORE any work. Real guarantee: user
    knows before materialization whether pipeline fits.
  - fit/transform always 2 passes. State frozen after fit; `transform`
    re-applies pure steps.
"""
from __future__ import annotations

from typing import Any, Sequence, TYPE_CHECKING
if TYPE_CHECKING:
    import pyarrow as pa
from dataclasses import dataclass, field

import logging

import json

from pathlib import Path  # v0.9.9 (B3): for `-> Path` annotation
from typing import TYPE_CHECKING, Optional, Protocol, runtime_checkable

from cadw.core.memory_guard import MemoryGuard, MemoryLimitExceeded
from cadw.core.models import DataChars
from cadw.core.planner import PipelineMemoryError, PipelinePlan, StepPlan

if TYPE_CHECKING:
    from cadw.dataframe import CadwDataFrame


_log = logging.getLogger("cadw.pipeline")

# v0.9.1a (§13.4/147 backlog): strict Protocol separation.
# Transformer and Predictor are NOT nested (Predictor is NOT a
# Transformer subclass) — they have disjoint primary methods:
#   - Transformer: fit + transform (pure feature engineering)
#   - Predictor:   fit + predict   (model; transform never called)
# Both share state-method contract (estimate_state_bytes, state_bytes).
# Pipeline validates structure via `_is_predictor(step) = hasattr(step,
# "predict")`, not via isinstance — duck-typing keeps Protocol minimal.

@runtime_checkable
class Transformer(Protocol):
    """Feature engineering step: fit → transform.

    Contract:
      - fit(df, target=None) -> self         (read df, set state; or no-op)
      - transform(df) -> CadwDataFrame       (apply state; streaming)
      - estimate_state_bytes(dc) -> int      (upper bound, BEFORE fit)
      - state_bytes() -> int                 (actual, AFTER fit; 0 if no fit)
    """

    def fit(self, df: "CadwDataFrame", target: Optional[str] = None): ...
    def transform(self, df: "CadwDataFrame") -> "CadwDataFrame": ...
    def estimate_state_bytes(self, dc: DataChars) -> int: ...
    def state_bytes(self) -> int: ...


@runtime_checkable
class Predictor(Protocol):
    """Model step: fit → predict. `transform` NOT required.

    Pipeline's `transform()` stops BEFORE Predictor; `predict()` calls
    Predictor.predict() on the last step. So Predictor never needs
    `.transform()` — strictly minimal contract per §13.4/147.

    Contract:
      - fit(df, target=None) -> self
      - predict(df) -> CadwDataFrame
      - estimate_state_bytes(dc) -> int
      - state_bytes() -> int
    """
    def fit(self, df: "CadwDataFrame", target: Optional[str] = None): ...
    def solve(self, df: "CadwDataFrame") -> "CadwDataFrame":
        """Execute pipeline through final optimization/predictor model step."""
        return self.predict(df)

    def predict(self, df: "CadwDataFrame") -> "CadwDataFrame": ...
    def estimate_state_bytes(self, dc: DataChars) -> int: ...
    def state_bytes(self) -> int: ...


def _is_predictor(step) -> bool:
    return hasattr(step, "predict") and callable(getattr(step, "predict"))

def _merge_fanout(dfs: list) -> "CadwDataFrame":
    """Merge DAG fan-in outputs by column union (row-aligned concat).

    Preconditions: all `dfs` have the SAME row count (positional alignment).
    Result: columns from dfs[0] (base) + unique new columns from dfs[1:]
    (in order, duplicates skipped).

    v0.9.1b MVP: row-selection fan-in (where branches drop different rows)
    is NOT supported — raises RuntimeError with count mismatch. See §11.5.

    v0.9.10 (§11.5): F5 duplicate-new-column guard fires only
    for columns new relative to dfs[0] (base). If dfs[0]
    produces a column with the same name as a sibling's NEW
    column, dfs[0] silently wins (base_cols_set absorbs it).
    Cannot distinguish "was in raw df" from "added by dfs[0]"
    without explicit raw_columns. Fix (backlog v0.9.11):
    optional raw_columns kwarg passed by Pipeline.transform.
    Users hitting this: rename conflicting features, or wrap
    in ColumnTransformer.
    """
    from cadw import CadwDataFrame
    from cadw.dataset import Dataset
    import pyarrow as pa

    if not dfs:
        raise ValueError("_merge_fanout: empty list")
    if len(dfs) == 1:
        return dfs[0]

    # Row-count alignment check
    n_first = dfs[0].count()
    for i, d in enumerate(dfs[1:], start=1):
        n_i = d.count()
        if n_i != n_first:
            raise RuntimeError(
                f"_merge_fanout: row count mismatch between branches: "
                f"branch 0 has {n_first} rows, branch {i} has {n_i}. "
                f"Fan-in MVP requires same row count — branches must not "
                f"drop rows (e.g. dropna) before merge. See §11.5."
            )

    # Build output schema: base (dfs[0]) + new columns from others
    base_cols = list(dfs[0].columns)
    base_cols_set = set(base_cols)
    # v0.9.9 (N5): track NEW column -> first branch index. Duplicate
    # new column from two branches → clear RuntimeError (prior
    # silent dedup led to "Schema and number of arrays unequal"
    # in RecordBatch.from_arrays, cryptic downstream).
    seen_new: dict = {}
    out_fields = [dfs[0]._dataset.schema.field(c) for c in base_cols]
    for i, d in enumerate(dfs[1:], start=1):
        for c in d.columns:
            if c in base_cols_set:
                continue
            if c in seen_new:
                raise RuntimeError(
                    f"_merge_fanout: duplicate new column {c!r} from "
                    f"DAG branches {seen_new[c]} and {i}. Rename one "
                    f"of them (or wrap in ColumnTransformer with "
                    f"distinct feature names)."
                )
            seen_new[c] = i
            out_fields.append(d._dataset.schema.field(c))
    seen = base_cols_set | set(seen_new.keys())
    out_schema = pa.schema(out_fields)

    BATCH = 10_000

    def _iter():
        iters = [d._iter_arrow_batches(batch_size=BATCH) for d in dfs]
        for batches in zip(*iters):
            n = batches[0].num_rows
            for b in batches[1:]:
                if b.num_rows != n:
                    raise RuntimeError(
                        f"_merge_fanout: batch size mismatch at streaming: "
                        f"{n} vs {b.num_rows}"
                    )
            first_b = batches[0]
            arrays = [first_b.column(c) for c in base_cols]
            # v0.9.1b-fix1: simple check — append only columns NOT in
            # base_cols. (Prior garbage: `c in seen and c not in set(
            # b.schema.names[:0])` — always True on second part.)
            for b in batches[1:]:
                for c in b.schema.names:
                    if c in base_cols_set:
                        continue
                    arrays.append(b.column(c))
            yield pa.RecordBatch.from_arrays(arrays, schema=out_schema)

    new_ds = Dataset.from_batches(
        out_schema, _iter(), dfs[0]._new_dataset_dir(),
    )
    return CadwDataFrame(
        new_ds,
        memory_guard=dfs[0]._memory_guard,
        spill_dir=dfs[0]._spill_dir,
    )



class _LazyView:
    """v0.9.237b: lightweight df-like for streaming chain.

    Only exposes what fit/transform of downstream steps need:
    _memory_guard, _spill_dir, _iter_filtered_batches, _new_dataset_dir,
    _dataset (minimal proxy with .schema), count() (approximate).
    """
    __slots__ = ("_factory", "_schema", "_template",
                 "_memory_guard", "_spill_dir")

    def __init__(self, factory, schema, template_df):
        self._factory = factory
        self._schema = schema
        self._template = template_df
        self._memory_guard = template_df._memory_guard
        self._spill_dir = template_df._spill_dir

    def _iter_filtered_batches(self, batch_size=None):
        # batch_size ignored: factory already yields batches
        yield from self._factory()

    def _new_dataset_dir(self):
        return self._template._new_dataset_dir()

    def count(self):
        return self._template.count()

    @property
    def columns(self):
        """v0.9.239: schema-based columns (needed by fit_X validation)."""
        return list(self._schema.names)

    @property
    def _dataset(self):
        return _LazyDatasetView(self._schema)


class _LazyDatasetView:
    __slots__ = ("schema",)
    def __init__(self, schema):
        self.schema = schema


def _materialize(factory, template_df, schema):
    """v0.9.237b: 1-write materialization into new Dataset."""
    from cadw.dataset import Dataset
    from cadw.dataframe import CadwDataFrame
    _log.info(
        "materialize: rows=%d cols=%s (1 write)",
        template_df.count(), list(schema.names))
    new_ds = Dataset.from_batches(
        schema, factory(), template_df._new_dataset_dir())
    return CadwDataFrame(
        new_ds,
        memory_guard=template_df._memory_guard,
        spill_dir=template_df._spill_dir)


def _conservative_row_size(schema: "pa.Schema") -> int:
    """Conservative row size from schema alone (no data sample).

    For strings/binary: 32 B (avg_len ~20 + offset overhead ~12, generous).
    For numeric/bool/timestamp: bit_width // 8.
    For dictionary: 8 B (indices).
    Unknown: 32 B (conservative).

    Used by plan() when schema-only dc is built (no scan). May overestimate
    row_size by 2-5x for string-heavy schemas → plan refuses earlier (honest).
    """
    import pyarrow as pa
    size = 0
    for f in schema:
        t = f.type
        if pa.types.is_boolean(t):
            size += 1
        elif pa.types.is_integer(t) or pa.types.is_floating(t):
            size += max(1, t.bit_width // 8)
        elif (pa.types.is_timestamp(t) or pa.types.is_date(t)
              or pa.types.is_time(t)):
            size += max(1, t.bit_width // 8)
        elif pa.types.is_string(t) or pa.types.is_binary(t):
            size += 32
        elif pa.types.is_dictionary(t):
            size += 8
        else:
            size += 32
    return max(size, 1)


def _dc_from_df(df) -> "DataChars":
    """Build DataChars from Dataset metadata (O(1), no data scan).

    Uses df._dataset.schema (metadata) + df.count() (O(1) via _total_rows).
    For row_size: tries mg.estimate_row_size_from_schema (fast); falls back
    to conservative schema-only estimate if strings present (no sample).
    """
    import pyarrow as pa
    dataset = getattr(df, "_dataset", None)
    schema = dataset.schema if dataset is not None else pa.schema([])
    n_rows = int(df.count()) if hasattr(df, "count") else 0
    mg = getattr(df, "_memory_guard", None)
    row_size = None
    if mg is not None:
        try:
            row_size = mg.estimate_row_size_from_schema(schema)
        except Exception:
            row_size = None
    if row_size is None or row_size <= 0:
        row_size = _conservative_row_size(schema)
    return DataChars(
        schema=schema, n_rows=n_rows, row_size_bytes=row_size,
        k_est=None, avg_key_size_bytes=None, size_of_key_entry_bytes=None,
    )


@dataclass
class CompiledStep:
    """One step's compiled view: schemas + cost estimates + diagnostics."""
    name: str
    step_type: str
    is_predictor: bool
    schema_in: object  # pa.Schema
    schema_out: object | None
    est_state_bytes: int
    est_output_rows: int | None = None
    est_seconds: float | None = None
    cardinality_samples: dict | None = None
    errors: list = field(default_factory=list)
    warnings: list = field(default_factory=list)


@dataclass
class CompiledPipeline:
    """Result of Pipeline.compile(df). Pure structure + estimates.

    Does NOT mutate pipeline state. Feasibility = schema-chain valid AND
    total_state <= state_limit. Warnings = non-fatal concerns.
    """
    steps: list
    feasible: bool
    errors: list
    warnings: list
    est_total_state: int
    est_final_rows: int | None = None
    est_seconds: float | None = None


def _sample_unique_values(df, col, max_n=10000):
    """Scan first <=max_n rows of df[col], return set of unique values."""
    if col not in df._columns:
        raise KeyError(f"column {col!r} not in df")
    uniques = set()
    n = 0
    for batch in df._iter_filtered_batches(batch_size=min(max_n, 5000)):
        if col not in batch.schema.names:
            continue
        for v in batch.column(col).to_pylist():
            uniques.add(v)
            n += 1
            if n >= max_n:
                return uniques
        if n >= max_n:
            break
    return uniques


def _subsample_df(df, n):
    """Take first `n` rows of df; returns new CadwDataFrame (no mutation)."""
    from cadw.dataset import Dataset
    from cadw.dataframe import CadwDataFrame
    schema = df._dataset.schema

    def _iter():
        taken = 0
        for b in df._iter_filtered_batches():
            if taken >= n:
                return
            keep = min(n - taken, b.num_rows)
            if keep > 0:
                yield b.slice(0, keep)
                taken += keep

    new_ds = Dataset.from_batches(schema, _iter(), df._new_dataset_dir())
    return CadwDataFrame(
        new_ds,
        memory_guard=df._memory_guard,
        spill_dir=df._spill_dir)


def _clone_pipeline(p):
    """Shallow-copy Pipeline with deep-copied, unfitted steps."""
    import copy
    q = copy.copy(p)
    q._steps = [copy.deepcopy(s) for s in p._steps]
    q._step_names = list(p._step_names)
    q._step_inputs = list(getattr(p, "_step_inputs", []))
    q._fitted = False
    q._compile_signature = None
    q._compile_result = None
    return q


class Pipeline:
    """Sequence of Transformers. Model (if any) is LAST.

    Usage:
        pipe = Pipeline(memory_guard=MemoryGuard(max_memory_mb=500))
        pipe.add_step("scale", StandardScaler(columns=["v"]))
        pipe.add_step("model", ModelStep("fit_linear", X_cols=["v"], y_col="y"))
        # (StandardScaler / ModelStep are user-defined or reference steps)
        pipe.fit(train_df, target="y")
        preds = pipe.predict(test_df)  # CadwDataFrame with y_pred
    """

    def __init__(
        self,
        memory_guard: Optional[MemoryGuard] = None,
    ) -> None:
        self._memory_guard = memory_guard or MemoryGuard(max_memory_mb=100)
        self._step_names: list[str] = []
        self._steps: list = []
        # v0.9.1b: DAG edges. None = chain (auto [prev] or [] if first).
        # list[str] = explicit inputs ([] = source, [a,b] = fan-in).
        self._step_inputs: list = []
        self._fitted: bool = False

    # ---------------- construction ----------------

    def add_step(
        self,
        name: str,
        step,
        *,
        inputs: "list[str] | None" = None,
    ) -> "Pipeline":
        """Append a Transformer/Predictor. Returns self for chaining.

        inputs: DAG edges (v0.9.1b).
          - None (default): chain semantics. First step → source ([]);
            subsequent steps → [previous step name].
          - []: explicit source (only valid for first step, redundant but
            allowed).
          - [name1, name2, ...]: DAG fan-in. All names must exist; none
            can be a Predictor.
        """
        if not isinstance(name, str) or not name:
            raise ValueError(f"add_step: name must be non-empty str; got {name!r}")
        if name in self._step_names:
            raise ValueError(
                f"add_step: duplicate name {name!r}; existing={self._step_names}"
            )
        has_fit = hasattr(step, "fit")
        has_transform = hasattr(step, "transform")
        has_predict = hasattr(step, "predict")
        if not (has_fit and (has_transform or has_predict)):
            raise TypeError(
                f"add_step: step must have fit() and (transform() or "
                f"predict()); got {type(step).__name__}"
            )
        new_is_pred = _is_predictor(step)
        if new_is_pred and any(_is_predictor(s) for s in self._steps):
            raise RuntimeError(
                "add_step: pipeline already has a Predictor; "
                "cannot add another (model must be last)"
            )

        # v0.9.1b-fix1 (§13.4/148): validate inputs BEFORE Predictor-after
        # check. Specific error ("cannot depend on Predictor") should fire
        # before generic ("cannot add step after Predictor") when user
        # passes inputs=["model"].
        # Also: inputs=[] is VALID for any step (multiple sources — main
        # DAG feature). v0.9.1b originally forbade inputs=[] after first
        # step — that killed fanout (`a inputs=[]`, `b inputs=[]`).
        if inputs is not None:
            if not isinstance(inputs, (list, tuple)):
                raise TypeError(
                    f"add_step: inputs must be list or None; "
                    f"got {type(inputs).__name__}"
                )
            for inp in inputs:
                if not isinstance(inp, str):
                    raise TypeError(
                        f"add_step: inputs must contain str; "
                        f"got {type(inp).__name__}"
                    )
                if inp not in self._step_names:
                    raise ValueError(
                        f"add_step: inputs refers to unknown step {inp!r}; "
                        f"existing={self._step_names}"
                    )
                inp_step = self._steps[self._step_names.index(inp)]
                if _is_predictor(inp_step):
                    raise RuntimeError(
                        f"add_step: cannot depend on Predictor {inp!r} "
                        f"(model must be sink)"
                    )
            inputs_stored = list(inputs)
        else:
            inputs_stored = None  # chain (derived at execution)

        # Predictor-after check (moved AFTER inputs validation)
        if self._steps and _is_predictor(self._steps[-1]) and not new_is_pred:
            raise RuntimeError(
                "add_step: cannot add step after a Predictor "
                "(model must be last)"
            )

        self._step_names.append(name)
        self._steps.append(step)
        self._step_inputs.append(inputs_stored)
        return self

    def _build_graph(self) -> dict:
        """Return {name: [input_names]}. None → chain derivation."""
        if not self._steps:
            return {}
        graph: dict = {}
        prev = None
        for name, _step, inputs in zip(
            self._step_names, self._steps, self._step_inputs,
        ):
            if inputs is None:
                graph[name] = [prev] if prev else []
            else:
                graph[name] = list(inputs)
            prev = name
        return graph

    def _topological_order(self) -> list:
        """Topological sort of step names. Raises on cycle / unknown ref."""
        graph = self._build_graph()
        visited: set = set()
        order: list = []
        stack: set = set()

        def dfs(node: str) -> None:
            if node in stack:
                raise RuntimeError(
                    f"Pipeline DAG cycle detected at {node!r}"
                )
            if node in visited:
                return
            stack.add(node)
            for inp in graph.get(node, []):
                if inp not in graph:
                    raise ValueError(
                        f"Pipeline DAG: unknown input {inp!r} for {node!r}"
                    )
                dfs(inp)
            stack.discard(node)
            visited.add(node)
            order.append(node)

        for name, _step, _inputs in zip(
            self._step_names, self._steps, self._step_inputs,
        ):
            dfs(name)
        return order

    def _get_step(self, name: str):
        idx = self._step_names.index(name)
        return self._steps[idx]

    # ---- compilation guard (v1.1) ----

    _compile_strict: bool = False

    def set_strict_compile(self, strict: bool) -> "Pipeline":
        """If True, fit() raises when compile() was not called (or stale)."""
        self._compile_strict = bool(strict)
        return self

    def _compute_signature(self, df, target):
        try:
            schema_str = str(df._dataset.schema)
        except Exception:
            schema_str = ""
        try:
            n = int(df.count())
        except Exception:
            n = -1
        return (
            tuple(self._step_names),
            tuple(type(s).__name__ for s in self._steps),
            schema_str,
            n,
            target,
        )

    def _ensure_fitted(self, df, *, for_predict=False):
        """Predict/transform guard: fit done + structure intact + input schema."""
        op = "predict" if for_predict else "transform"
        if not self._fitted:
            raise RuntimeError(
                f"Pipeline.{op}: pipeline is not fitted; call fit() first")
        # Structure check: steps and their types must match fit
        if getattr(self, "_fit_signature", None) is not None:
            fit_names, fit_types = self._fit_signature[0], self._fit_signature[1]
            cur_names = tuple(self._step_names)
            cur_types = tuple(type(s).__name__ for s in self._steps)
            if (cur_names, cur_types) != (fit_names, fit_types):
                raise RuntimeError(
                    f"Pipeline.{op}: pipeline structure changed since fit() "
                    f"(steps were {list(fit_names)}, now {list(cur_names)}). "
                    f"Call fit() again before {op}().")
        # Input schema check: fit input columns must be present
        fit_schema = getattr(self, "_fit_input_schema", None)
        if fit_schema is not None:
            fit_cols = [c for c in fit_schema.names if c != "__fold"]
            try:
                cur_cols = list(df._columns)
            except AttributeError:
                cur_cols = list(getattr(df, "columns", []) or [])
            missing = [c for c in fit_cols if c not in cur_cols]
            if missing:
                raise RuntimeError(
                    f"Pipeline.{op}: input df missing columns {missing} "
                    f"(fit on {fit_cols}, got {cur_cols}).")

    def _ensure_compiled(self, df, target):
        sig = self._compute_signature(df, target)
        cached_sig = getattr(self, "_compile_signature", None)
        cached = getattr(self, "_compile_result", None)
        if cached_sig == sig and cached is not None and cached.feasible:
            return  # fresh + feasible
        if getattr(self, "_compile_strict", False):
            if cached_sig is None:
                raise RuntimeError(
                    "Pipeline.fit: compile() not called. "
                    "Call pipeline.compile(df, target=...) first, or "
                    "set_strict_compile(False) for auto-compile.")
            raise RuntimeError(
                "Pipeline.fit: compile() is stale (pipeline or data "
                "changed). Recompile or set_strict_compile(False).")
        # auto-compile
        _log.info("fit: auto-compile (signature=%s)", sig[:3])
        c = self.compile(df, target=target)
        if not c.feasible:
            raise RuntimeError(
                f"Pipeline.compile: infeasible: {c.errors}")

    def compile(self, df, *, target=None, sample_n=10000,
                method="schema_only", trial_timeout=60.0):
        """Pre-flight compile: schema chain + cardinality + feasibility.

        Returns CompiledPipeline; does NOT fit. For OHE-like generators,
        performs sample-scan of declared cardinality_columns and caches
        category values on the step (so pre-fit output_schema works).

        Warnings: unknown schema_out, state estimate failures.
        Errors: schema mismatch, feature resolution failures.
        """
        from cadw.core.models import DataChars
        mg = self._memory_guard or getattr(df, "_memory_guard", None)
        schema = df._dataset.schema
        n_rows = df.count()
        try:
            row_size = int(mg.estimate_row_size_from_schema(schema)) if mg else 1
        except Exception:
            row_size = 1

        steps = []
        errors = []
        warnings = []
        current_schema = schema
        current_rows = int(n_rows)
        total_state = 0
        total_seconds = 0.0
        seconds_unknown = False

        for name in self._topological_order():
            step = self._get_step(name)
            is_pred = _is_predictor(step)
            step_errors = []
            step_warnings = []
            card_samples = None

            # 1. Cardinality sample-scan (transformers)
            if not is_pred and hasattr(step, "cardinality_columns"):
                try:
                    cols = list(step.cardinality_columns() or [])
                except Exception:
                    cols = []
                if cols:
                    card_samples = {}
                    for col in cols:
                        try:
                            vals = _sample_unique_values(df, col, max_n=sample_n)
                            card_samples[col] = len(vals)
                            if not hasattr(step, "_pre_fit_categories"):
                                step._pre_fit_categories = {}
                            step._pre_fit_categories[col] = sorted(
                                map(str, vals))
                        except Exception as e:
                            step_warnings.append(
                                f"cardinality scan {col}: {e}")

            # 2. Schema resolution
            if is_pred:
                if hasattr(step, "_resolve_feature_names"):
                    try:
                        feats = step._resolve_feature_names(
                            list(current_schema.names), target=target)
                        missing = [c for c in feats
                                   if c not in current_schema.names]
                        if missing:
                            step_errors.append(
                                f"features {missing} not in input schema "
                                f"{list(current_schema.names)}")
                    except (KeyError, ValueError, IndexError) as e:
                        step_errors.append(f"resolve_features: {e}")
                next_schema = current_schema
            else:
                # B1 fix: steps without output_schema (most ML Stateful
                # Transformers) must not make the pipeline infeasible —
                # compile falls back to pass-through schema + warning.
                # Plan will treat such steps as barriers (see Pipeline.plan).
                out_fn = getattr(step, "output_schema", None)
                if out_fn is None:
                    next_schema = current_schema
                    step_warnings.append(
                        "output_schema unavailable; schema assumed "
                        "unchanged (plan treats as barrier)")
                else:
                    try:
                        next_schema = out_fn(current_schema)
                    except Exception as e:
                        step_warnings.append(
                            f"output_schema failed: {e}; schema assumed "
                            f"unchanged (plan treats as barrier)")
                        next_schema = current_schema

            # 3. State estimate
            try:
                dc = DataChars(
                    schema=current_schema,
                    n_rows=int(n_rows),
                    row_size_bytes=int(row_size),
                )
                est_state = int(step.estimate_state_bytes(dc))
            except Exception as e:
                est_state = 0
                step_warnings.append(f"estimate_state_bytes: {e}")

            total_state += est_state

            # Rows
            try:
                next_rows = int(step.estimate_output_rows(
                    current_rows, current_schema))
            except Exception as e:
                next_rows = None
                step_warnings.append(f"estimate_output_rows: {e}")

            # Seconds
            try:
                per_row = step.estimate_seconds_per_row()
            except Exception as e:
                per_row = None
                step_warnings.append(f"estimate_seconds_per_row: {e}")
            step_sec = (current_rows * per_row
                        if per_row is not None else None)
            if step_sec is None:
                seconds_unknown = True
            else:
                total_seconds += step_sec

            steps.append(CompiledStep(
                name=name, step_type=type(step).__name__,
                is_predictor=is_pred,
                schema_in=current_schema, schema_out=next_schema,
                est_state_bytes=est_state,
                est_output_rows=next_rows,
                est_seconds=step_sec,
                cardinality_samples=card_samples,
                errors=step_errors, warnings=step_warnings,
            ))
            if step_errors:
                errors.extend([f"{name}: {e}" for e in step_errors])
            if step_warnings:
                warnings.extend([f"{name}: {w}" for w in step_warnings])
            if next_schema is not None:
                current_schema = next_schema
            if next_rows is not None:
                current_rows = next_rows

        feasible = not errors
        if mg is not None and total_state > 0:
            state_safety = getattr(mg, "state_safety", 0.5)
            budget = int(getattr(mg, "budget_bytes", 0))
            state_limit = int(budget * state_safety)
            if state_limit > 0 and total_state > state_limit:
                feasible = False
                warnings.append(
                    f"est_total_state={total_state} > "
                    f"state_limit={state_limit}")

        if seconds_unknown:
            warnings.append(
                "est_seconds unavailable: at least one step has no "
                "estimate_seconds_per_row()")

        # method="sample": trial fit+transform on a subsample; extrapolate
        result_seconds = None
        if method == "sample":
            import time as _time
            n_full = int(n_rows)
            n_sample = min(int(sample_n), n_full) if n_full > 0 else 0
            if n_sample <= 0 or n_sample >= n_full:
                warnings.append(
                    f"sample method skipped: n_sample={n_sample} "
                    f"vs n_full={n_full}")
            else:
                trial_df = _subsample_df(df, n_sample)
                p_trial = _clone_pipeline(self)
                t0 = _time.perf_counter()
                trial_error = None
                try:
                    p_trial.fit(trial_df, target=target)
                    if _time.perf_counter() - t0 > trial_timeout:
                        trial_error = (
                            f"trial fit exceeded trial_timeout="
                            f"{trial_timeout}s")
                except Exception as e:
                    trial_error = f"trial fit failed: {e}"
                elapsed = _time.perf_counter() - t0

                if trial_error is not None:
                    warnings.append(trial_error)
                else:
                    scale = n_full / n_sample
                    # Real per-step state_bytes from fitted trial
                    for cs in steps:
                        tstep = p_trial._get_step(cs.name)
                        try:
                            real_state = int(tstep.state_bytes())
                            cs.est_state_bytes = real_state
                        except Exception:
                            pass
                        # Real cardinality from fitted trial (OHE etc.)
                        if hasattr(tstep, "estimate_output_cardinality"):
                            try:
                                real_k = tstep.estimate_output_cardinality()
                                if real_k is not None and cs.cardinality_samples:
                                    cs.warnings.append(
                                        f"trial real output cols={real_k} "
                                        f"(sampled est may undercount)")
                            except Exception:
                                pass
                    # Extrapolate time
                    est_sec = elapsed * scale
                    result_seconds = est_sec
                    # Remove stale "est_seconds unavailable" — trial
                    # provided the real number.
                    warnings = [w for w in warnings
                                if "est_seconds unavailable" not in w]
                    warnings.append(
                        f"trial: {elapsed:.4f}s on {n_sample} rows -> "
                        f"~{est_sec:.4f}s on {n_full} rows "
                        f"(scale={scale:.2f})")
                    total_state = sum(cs.est_state_bytes for cs in steps)

        result = CompiledPipeline(
            steps=steps, feasible=feasible, errors=errors,
            warnings=warnings, est_total_state=total_state,
            est_final_rows=current_rows if feasible else None,
            est_seconds=(result_seconds
                         if result_seconds is not None
                         else (None if seconds_unknown else total_seconds)),
        )
        # Cache signature + result for fit() guard
        self._compile_signature = self._compute_signature(df, target)
        self._compile_result = result
        return result

    # ---------------- save / load (v0.9.1c) ----------------

    _SERIALIZATION_VERSION = "0.9.1"

    def to_json(self, path) -> "Path":
        """Save pipeline to directory: `path/pipeline.json` + `path/state/`.

        - `path` must NOT be a file inside some directory — it IS the
          pipeline dir. `to_json('mypipe')` → `mypipe/pipeline.json`.
        - Each step must implement `to_dict()` → dict. State (fitted
          model) goes into `state/<step_name>.json` if non-trivial.
        - Raises NotImplementedError for steps without to_dict (e.g.
          arbitrary callable — not serializable).

        Returns Path to pipeline.json.
        """
        from pathlib import Path
        path = Path(path)
        if path.exists() and path.is_file():
            raise ValueError(
                f"to_json: path {path} is a file; expected directory"
            )
        path.mkdir(parents=True, exist_ok=True)
        state_dir = path / "state"

        steps_data = []
        for name, step in zip(self._step_names, self._steps):
            if not hasattr(step, "to_dict") or not callable(step.to_dict):
                raise NotImplementedError(
                    f"to_json: step {name!r} ({type(step).__name__}) "
                    f"does not implement to_dict(); cannot serialize. "
                    f"Define custom step with to_dict/from_dict."
                )
            d = step.to_dict()
            # Separate params from state (state goes to state/<name>.json)
            state = d.pop("state", None) if isinstance(d, dict) else None
            params = d
            # v0.9.1d-fix1: use __serialization_name__ (set by
            # register_step_type / pre-registration) if present; fall
            # back to class name for backward compat.
            type_name = getattr(
                type(step), "__serialization_name__", type(step).__name__
            )
            entry = {
                "name": name,
                "type": type_name,
                "inputs": self._step_inputs[
                    self._step_names.index(name)
                ],
                "params": params,
                "has_state": state is not None,
            }
            if state is not None:
                state_dir.mkdir(parents=True, exist_ok=True)
                state_file = state_dir / f"{name}.json"
                state_file.write_text(
                    json.dumps(state, indent=1)
                )
                entry["state_file"] = f"state/{name}.json"
            steps_data.append(entry)

        payload = {
            "version": self._SERIALIZATION_VERSION,
            "fitted": self._fitted,
            "steps": steps_data,
        }
        out_file = path / "pipeline.json"
        out_file.write_text(json.dumps(payload, indent=1))
        return out_file

    @classmethod
    def from_json(
        cls,
        path,
        *,
        memory_guard: Optional[MemoryGuard] = None,
        strict_version: bool = False,
    ) -> "Pipeline":
        """Load pipeline from directory (or from pipeline.json path).

        - `path` может быть директорией (ищет `path/pipeline.json`) или
          файлом `pipeline.json`.
        - `strict_version=True` — raise on version mismatch; default
          warns and tries best-effort.
        - State files loaded from `path/state/` (relative to pipeline.json).
        """
        from pathlib import Path
        import warnings

        path = Path(path)
        # v0.9.1c-fix1: unambiguous handling. If path doesn't exist,
        # assume it's a directory (user typically passes "mypipe", not
        # "mypipe/pipeline.json"), and show expected file in error.
        if path.is_dir():
            meta_file = path / "pipeline.json"
        elif path.exists():
            meta_file = path  # file
        else:
            # Non-existent path: assume directory for clearer error
            meta_file = path / "pipeline.json"
        if not meta_file.exists():
            raise FileNotFoundError(
                f"from_json: {meta_file} not found "
                f"(path can be a pipeline directory or the "
                f"pipeline.json file inside it)"
            )
        base_dir = meta_file.parent
        try:
            payload = json.loads(meta_file.read_text())
        except json.JSONDecodeError as e:
            raise ValueError(
                f"from_json: {meta_file} is not valid JSON: {e}"
            ) from e

        file_version = payload.get("version", "unknown")
        if file_version != cls._SERIALIZATION_VERSION:
            msg = (
                f"from_json: pipeline file version {file_version!r} "
                f"!= current {cls._SERIALIZATION_VERSION!r}; "
                f"attempting best-effort restore. Set "
                f"strict_version=True to fail on mismatch."
            )
            if strict_version:
                raise ValueError(msg)
            warnings.warn(msg, RuntimeWarning, stacklevel=2)

        # v0.9.1d: use module-level _STEP_REGISTRY (extensible via
        # register_step_type). Built-in types pre-registered.
        pipe = cls(memory_guard=memory_guard)
        for step_data in payload.get("steps", []):
            type_name = step_data["type"]
            if type_name not in _STEP_REGISTRY:
                raise NotImplementedError(
                    f"from_json: unknown step type {type_name!r}. "
                    f"Register via register_step_type({type_name!r}, cls) "
                    f"or use a built-in: {list_step_types()}"
                )
            step_cls = _STEP_REGISTRY[type_name]
            params = step_data.get("params", {})
            # Merge state into params: step.from_dict receives both
            # "params" and optional "state" keys (convention: from_dict
            # reads d.get("params"), d.get("state"))
            combined = params.copy() if isinstance(params, dict) else {}
            if step_data.get("has_state"):
                state_file = base_dir / step_data["state_file"]
                if not state_file.exists():
                    raise FileNotFoundError(
                        f"from_json: state file {state_file} not found"
                    )
                combined["state"] = json.loads(state_file.read_text())
            step = step_cls.from_dict(combined)
            pipe.add_step(
                step_data["name"], step, inputs=step_data["inputs"],
            )
        if payload.get("fitted"):
            pipe._fitted = True
        return pipe

    @property
    def steps(self) -> list:
        """Read-only view: list of (name, step) tuples."""
        return list(zip(self._step_names, self._steps))

    @property
    def memory_guard(self) -> MemoryGuard:
        return self._memory_guard

    @property
    def fitted(self) -> bool:
        return self._fitted

    # ---------------- plan ----------------

    @staticmethod
    def _merge_step_hyperparams(step) -> dict:
        """v0.9.239: hyperparams for YamlFormulaModel.

        Prefers Step._get_params() (inspect-based, works for every Step
        subclass). Falls back to step._kwargs for legacy non-Step objects.
        """
        if hasattr(step, "_get_params"):
            try:
                return dict(step._get_params() or {})
            except Exception:
                pass
        return dict(getattr(step, "_kwargs", {}) or {})

    def _step_peak_estimate(self, step, dc) -> int:
        """v0.9.239: per-step peak via YamlFormulaModel, with real batch.

        P-A: batch = min(n_rows, max_rows_in_budget) — actual peak, not
        theoretical max (was: solve(budget) -> max batch -> 367MB for n=500).

        peak_source (caplog marker): formula_batch | formula_state | fallback.
        """
        from cadw.core.yaml_formula_model import get_registered_model
        cf = getattr(step, "cadw_function", None)
        if cf is not None:
            model = get_registered_model(cf)
            if model is not None:
                extra = self._merge_step_hyperparams(step)
                budget = self._memory_guard.available_bytes()
                n_rows = int(dc.n_rows) if dc.n_rows else 1
                try:
                    params = model.solve(budget, dc, safety=0.7, **extra)
                    b_sz = getattr(params, "batch_size", None)
                    if params is not None and b_sz is not None:
                        effective = min(n_rows, int(b_sz))
                        if effective < 1:
                            effective = 1
                        _log.debug(
                            "peak_source=formula_batch step=%s "
                            "batch=%d n_rows=%d",
                            type(step).__name__, effective, n_rows)
                        return model._eval(dc, batch=effective, **extra)
                    _log.debug(
                        "peak_source=formula_state step=%s",
                        type(step).__name__)
                    return model._eval(dc, batch=1, **extra)
                except MemoryLimitExceeded:
                    raise
                except (KeyError, NameError, ValueError):
                    pass
        _log.debug("peak_source=fallback step=%s", type(step).__name__)
        return step.estimate_state_bytes(dc)

    def _split_stages(self) -> list:
        """v0.9.239: split steps into stages by is_barrier / predictor.

        Returns list of (narrow_prefix, barrier, barrier_name).
        Last stage may have barrier=None (transform-only tail).
        """
        stages = []
        narrow: list = []
        for name, step in zip(self._step_names, self._steps):
            is_bar = bool(getattr(step, "is_barrier", True))
            is_pred = _is_predictor(step)
            if is_bar or is_pred:
                stages.append((narrow, step, name))
                narrow = []
            else:
                narrow.append((name, step))
        if narrow:
            stages.append((narrow, None, None))
        return stages

    def _update_dc(self, dc, step):
        """Best-effort DataChars update after a step (no data scan).

        L1 partial fix: propagate schema/rows changes between stages.
        Uses step.output_schema (if any) + step.estimate_output_rows
        (if any). Falls back to pass-through — plan stays conservative.
        """
        from cadw.core.models import DataChars as _DC

        new_schema = dc.schema
        out_fn = getattr(step, "output_schema", None)
        if out_fn is not None:
            try:
                s = out_fn(dc.schema)
                if s is not None:
                    new_schema = s
            except Exception:
                pass

        new_rows = dc.n_rows
        est_rows_fn = getattr(step, "estimate_output_rows", None)
        if est_rows_fn is not None:
            try:
                r = est_rows_fn(dc.n_rows, dc.schema)
                if r is not None:
                    new_rows = int(r)
            except Exception:
                pass

        if new_schema is dc.schema:
            new_row_size = dc.row_size_bytes
        else:
            new_row_size = _conservative_row_size(new_schema)

        return _DC(
            schema=new_schema,
            n_rows=new_rows,
            row_size_bytes=new_row_size,
            k_est=None,
            avg_key_size_bytes=None,
            size_of_key_entry_bytes=None,
        )


    def plan(self, df: "CadwDataFrame", *, mode: str = "eager") -> PipelinePlan:
        """v0.9.239: segmented pre-fit feasibility.

        Stages split by is_barrier. Per stage:
          - narrow prefix (eager: peak=sum; streaming: peak=max)
          - barrier (last step, or None for transform-only tail)
          - stage_total = cumulative_state_prior + stage_peak
        total_peak = max over stages (sequential; states accumulate for predict).

        P-A: peak uses effective_batch = min(n_rows, max_rows_in_budget).
        P-B: per-stage log; error includes stage_idx.

        Raises PipelineMemoryError with step_idx + stage_idx.
        """
        dc = _dc_from_df(df)
        stages = self._split_stages()
        if not stages:
            raise ValueError("Pipeline.plan: empty pipeline")

        cumulative_state = 0
        total_peak = 0
        state_estimates: list = []
        peak_estimates: list = []
        first_bad = None  # (stage_idx, kind, step_name, step_idx, reason)
        step_idx_global = 0
        current_dc = dc  # L1 fix: propagate schema/rows between steps

        for stage_idx, (narrow, barrier, barrier_name) in enumerate(stages):
            narrow_peaks: list = []
            narrow_state = 0
            for name, step in narrow:
                try:
                    pk = self._step_peak_estimate(step, current_dc)
                except MemoryLimitExceeded as e:
                    if first_bad is None:
                        first_bad = (stage_idx, "narrow", name,
                                     step_idx_global, str(e))
                    pk = 0
                sk = step.estimate_state_bytes(current_dc)
                narrow_peaks.append(pk)
                narrow_state += sk
                state_estimates.append(sk)
                peak_estimates.append(pk)
                current_dc = self._update_dc(current_dc, step)
                step_idx_global += 1

            barrier_peak = 0
            barrier_state = 0
            if barrier is not None:
                try:
                    barrier_peak = self._step_peak_estimate(barrier, current_dc)
                except MemoryLimitExceeded as e:
                    if first_bad is None:
                        first_bad = (stage_idx, "barrier", barrier_name,
                                     step_idx_global, str(e))
                    barrier_peak = 0
                barrier_state = barrier.estimate_state_bytes(current_dc)
                state_estimates.append(barrier_state)
                peak_estimates.append(barrier_peak)
                current_dc = self._update_dc(current_dc, barrier)
                step_idx_global += 1

            if mode == "streaming":
                narrow_peak = max(narrow_peaks) if narrow_peaks else 0
            else:
                narrow_peak = sum(narrow_peaks)
            stage_peak = narrow_peak + barrier_peak
            stage_total = cumulative_state + stage_peak
            total_peak = max(total_peak, stage_total)
            cumulative_state += (narrow_state + barrier_state)
            _log.info(
                "plan[%s] stage %d (narrow=%d, barrier=%s): "
                "narrow_peak=%d barrier_peak=%d stage_peak=%d "
                "cum_state=%d stage_total=%d",
                mode, stage_idx, len(narrow), barrier_name or "(none)",
                narrow_peak, barrier_peak, stage_peak,
                cumulative_state, stage_total)

        total_state = cumulative_state
        state_limit = self._memory_guard.state_limit_bytes
        budget = self._memory_guard.budget_bytes
        state_ok = total_state <= state_limit
        peak_ok = total_peak <= budget

        if not state_ok or not peak_ok or first_bad is not None:
            if first_bad is not None:
                (bad_stage, bad_kind, bad_name, bad_step_idx,
                 bad_reason) = first_bad
            else:
                bad_stage = len(stages) - 1
                bad_kind = "total"
                bad_name = (self._step_names[-1]
                            if self._step_names else "<none>")
                bad_step_idx = len(self._steps) - 1
                bad_reason = "aggregate exceed"
            raise PipelineMemoryError(
                step_idx=bad_step_idx,
                step_name=bad_name,
                estimate_bytes=total_peak if not peak_ok else total_state,
                available_bytes=budget,
                describe=(
                    f"mode={mode} stage_idx={bad_stage} kind={bad_kind}; "
                    f"peak={total_peak} B vs budget={budget} B; "
                    f"state={total_state} B vs state_limit={state_limit} B; "
                    f"reason={bad_reason}"
                ),
                stage_idx=bad_stage,
            )

        # v0.9.240 (A2): expose plan state estimates for total_state_bytes()
        # before fit (was: sum of unfitted step.state_bytes() = 0).
        self._plan_state_estimates = list(state_estimates)
        self._plan_peak_bytes = int(total_peak)

        step_plans = [
            StepPlan(
                op_name=type(step).__name__,
                params=None,
                estimate_bytes=(
                    peak_estimates[i]
                    if i < len(peak_estimates) else 0),
                input_chars=dc,
                output_chars=dc,
                spill_before=False,
            )
            for i, step in enumerate(self._steps)
        ]

        return PipelinePlan(
            steps=step_plans,
            peak_bytes=total_peak,
            spill_boundaries=[],
            estimated_io=0,
            predicted_outcome="fits",
            reason=None,
            available_bytes=budget,
            safety=0.7,
        )


    def total_state_bytes(self) -> int:
        """Sum of persistent state across all steps.

        v0.9.240 (A2): before fit, returns sum(plan state_estimates) if
        plan() was called; else 0. After fit, sum(step.state_bytes()).
        """
        if self._fitted:
            return sum(step.state_bytes() for step in self._steps)
        estimates = getattr(self, "_plan_state_estimates", None)
        if estimates:
            return int(sum(estimates))
        return 0

    # ---------------- fit / transform ----------------

    def fit(
        self,
        df: "CadwDataFrame",
        target: Optional[str] = None,
    ) -> "Pipeline":
        """Fit all steps sequentially on df. Model (if present) is last.

        - target: required if pipeline contains a Predictor.
        - plan(df) called first; raises PipelineMemoryError if not feasible.
        - Returns self.
        """
        if not self._steps:
            raise ValueError("Pipeline.fit: empty pipeline")

        has_model = any(_is_predictor(s) and getattr(s, "requires_target", True) for s in self._steps)
        if has_model and target is None:
            raise ValueError(
                "Pipeline.fit: target required (pipeline contains a Predictor)"
            )

        self._ensure_compiled(df, target=target)

        # Feasibility check BEFORE any state mutation (§9.3)
        self.plan(df)

        graph = self._build_graph()
        order = self._topological_order()
        outputs: dict = {}

        import time as _time
        for name in order:
            step = self._get_step(name)
            input_names = graph[name]
            if not input_names:
                df_in = df  # source
            elif len(input_names) == 1:
                df_in = outputs[input_names[0]]
            else:
                df_in = _merge_fanout([outputs[i] for i in input_names])

            is_pred = _is_predictor(step)
            # v0.9.239 (P-C): Pipeline guard authority
            _orig_mg = getattr(df_in, "_memory_guard", None)
            try:
                if _orig_mg is not None and hasattr(df_in, "_memory_guard"):
                    df_in._memory_guard = self._memory_guard
                t0 = _time.perf_counter()
                step.fit(df_in, target=target)
                fit_elapsed = _time.perf_counter() - t0
                state_after = step.state_bytes()
                if not is_pred:
                    t0 = _time.perf_counter()
                    outputs[name] = step.transform(df_in)
                    tf_elapsed = _time.perf_counter() - t0
                    _log.info(
                        "fit step %s (%s): fit=%.3fs transform=%.3fs "
                        "state_after=%d B rows_out=%d",
                        name, type(step).__name__, fit_elapsed, tf_elapsed,
                        state_after, outputs[name].count())
                else:
                    _log.info(
                        "fit step %s (%s): PREDICTOR fit=%.3fs "
                        "state_after=%d B",
                        name, type(step).__name__, fit_elapsed, state_after)
            finally:
                if _orig_mg is not None and hasattr(df_in, "_memory_guard"):
                    df_in._memory_guard = _orig_mg

        self._fitted = True
        try:
            self._fit_input_schema = df._dataset.schema
        except Exception:
            self._fit_input_schema = None
        self._fit_signature = self._compute_signature(df, target)
        return self

    def transform(self, df: "CadwDataFrame") -> "CadwDataFrame":
        """Apply pure-transformer steps. Stops before a Predictor.

        Returns the feature CadwDataFrame (before model).
        """
        self._ensure_fitted(df, for_predict=False)
        graph = self._build_graph()
        order = self._topological_order()
        outputs: dict = {}

        for name in order:
            step = self._get_step(name)
            if _is_predictor(step):
                # Predictor is sink; transform stops before it.
                break
            input_names = graph[name]
            if not input_names:
                df_in = df
            elif len(input_names) == 1:
                df_in = outputs[input_names[0]]
            else:
                df_in = _merge_fanout([outputs[i] for i in input_names])
            outputs[name] = step.transform(df_in)

        # Return the last non-Predictor output. If pipeline is
        # model-only (Predictor is first), return df unchanged.
        # Find the sink of the pure-transform subgraph.
        for name in reversed(order):
            step = self._get_step(name)
            if not _is_predictor(step):
                return outputs[name]
        return df  # model-only pipeline, no feature steps

    def solve(self, df: "CadwDataFrame") -> "CadwDataFrame":
        """Execute pipeline through final optimization/predictor model step."""
        return self.predict(df)

    def predict(self, df: "CadwDataFrame") -> "CadwDataFrame":
        """Apply all steps including the Predictor (must be last).

        Returns CadwDataFrame with prediction columns.
        """
        self._ensure_fitted(df, for_predict=True)
        if not self._steps:
            raise ValueError("Pipeline.predict: empty pipeline")
        if not any(_is_predictor(s) for s in self._steps):
            raise TypeError(
                "Pipeline.predict: pipeline has no Predictor; "
                "call transform() instead"
            )
        graph = self._build_graph()
        order = self._topological_order()
        outputs: dict = {}

        import time as _time
        for name in order:
            step = self._get_step(name)
            input_names = graph[name]
            if not input_names:
                df_in = df
            elif len(input_names) == 1:
                df_in = outputs[input_names[0]]
            else:
                df_in = _merge_fanout([outputs[i] for i in input_names])

            # v0.9.239 (P-C): Pipeline guard authority
            _orig_mg = getattr(df_in, "_memory_guard", None)
            try:
                if _orig_mg is not None and hasattr(df_in, "_memory_guard"):
                    df_in._memory_guard = self._memory_guard
                if _is_predictor(step):
                    t0 = _time.perf_counter()
                    result = step.predict(df_in)
                    _log.info(
                        "predict step %s (%s): PREDICTOR %.3fs rows_out=%d",
                        name, type(step).__name__,
                        _time.perf_counter() - t0, result.count())
                    return result
                t0 = _time.perf_counter()
                outputs[name] = step.transform(df_in)
                _log.info(
                    "predict step %s (%s): transform %.3fs rows_out=%d",
                    name, type(step).__name__,
                    _time.perf_counter() - t0, outputs[name].count())
            finally:
                if _orig_mg is not None and hasattr(df_in, "_memory_guard"):
                    df_in._memory_guard = _orig_mg

        raise RuntimeError(
            "Pipeline.predict: DAG finished without hitting Predictor "
            "(should be unreachable — Predictor is sink, validated)"
        )

    def _execute_stream(self, df, target=None):
        """v0.9.237b: segment-based streaming executor.

        Narrow chain fused per-batch; barrier materializes (1 write);
        final materialize (1 write). Returns features df (or None on
        fan-in DAG or missing support -> eager fallback).

        Streaming eligibility per step: has fit_iter + transform_batch +
        output_schema (v0.9.238 will add to scalers/Cast/Dropna; mocks
        already implement).
        """
        graph = self._build_graph()
        order = self._topological_order()
        # DAG with fan-in -> fallback (linear chain only)
        for name in order:
            if len(graph[name]) > 1:
                return None
        # v0.9.239: preflight (streaming mode).
        # B3 fix: PipelineMemoryError is already the right exception with
        # full diagnostics (step_idx, stage_idx) — do not repackage.
        try:
            self.plan(df, mode="streaming")
        except PipelineMemoryError:
            raise
        except MemoryLimitExceeded as e:
            raise PipelineMemoryError(
                step_idx=0, step_name="<preflight>",
                estimate_bytes=0,
                available_bytes=self._memory_guard.budget_bytes,
                describe=f"_execute_stream preflight: {e}")
        try:
            factory = df._iter_filtered_batches
            schema = df._dataset.schema
            last_features_df = None

            for name in order:
                step = self._get_step(name)
                is_pred = _is_predictor(step)
                has_stream = (
                    not getattr(step, "is_barrier", True)
                    and getattr(step, "_streamable", True)
                    and hasattr(step, "fit_iter")
                    and hasattr(step, "transform_batch")
                    and hasattr(step, "output_schema"))

                if is_pred:
                    lazy = _LazyView(factory, schema, df)
                    step.fit(lazy, target=target)
                    last_features_df = None
                    factory = None
                    break

                if has_stream:
                    _log.info(
                        "stream step %s (%s): narrow streaming (no write)",
                        name, type(step).__name__)
                    step.fit_iter(factory, df)
                    prev_factory = factory
                    prev_fn = step.transform_batch
                    factory = (
                        lambda pf=prev_factory, fn=prev_fn: (
                            fn(b) for b in pf()))
                    schema = step.output_schema(schema)
                    last_features_df = None
                else:
                    # Barrier or eager-only step
                    new_cols_before = set(schema.names)
                    _log.info(
                        "stream step %s (%s): barrier eager (materialize)",
                        name, type(step).__name__)
                    lazy = _LazyView(factory, schema, df)
                    step.fit(lazy, target=target)
                    out_df = step.transform(lazy)
                    factory = out_df._iter_filtered_batches
                    schema = out_df._dataset.schema
                    added = set(schema.names) - new_cols_before
                    _log.info(
                        "stream step %s: barrier done, rows=%d, "
                        "cols_added=%s",
                        name, out_df.count(), sorted(added))
                    last_features_df = out_df

            if factory is not None:
                last_features_df = _materialize(factory, df, schema)
            elif last_features_df is None:
                last_features_df = df

            # B5 fix: set fit signature/schema before marking fitted,
            # so predict()/transform() have the same validation as eager.
            try:
                self._fit_input_schema = df._dataset.schema
            except Exception:
                self._fit_input_schema = None
            self._fit_signature = self._compute_signature(df, target)
            self._fitted = True
            _log.info("_execute_stream: completed (streaming)")
            return last_features_df
        except (NotImplementedError, AttributeError) as exc:
            # B4 fix: only expected fallback (step lacks streaming API).
            # MemoryLimitExceeded / ValueError / RuntimeError / MemoryError
            # must propagate — swallowing them hides real bugs and turns
            # streaming failures into silent eager retries.
            _log.warning(
                "_execute_stream: streaming unavailable (%s: %s) "
                "-> eager fallback",
                type(exc).__name__, exc)
            return None

    def fit_transform(
        self,
        df: "CadwDataFrame",
        target: Optional[str] = None,
    ) -> "CadwDataFrame":
        """fit + transform; returns feature CadwDataFrame (before model).

        v0.9.237b: attempts streaming path first; falls back to eager.
        v0.9.240 (A1): Pipeline guard authority across streaming path
        (df._memory_guard override during _execute_stream, restored after;
        covers fit_iter/transform_batch in narrow fused chain and barrier
        fit on _LazyView, which reads template_df._memory_guard).
        """
        _orig_mg = getattr(df, "_memory_guard", None)
        try:
            if _orig_mg is not None and hasattr(df, "_memory_guard"):
                df._memory_guard = self._memory_guard
            result = self._execute_stream(df, target=target)
        finally:
            if _orig_mg is not None and hasattr(df, "_memory_guard"):
                df._memory_guard = _orig_mg
        if result is not None:
            return result
        self.fit(df, target=target)
        return self.transform(df)

    def _eval_step_memory(
        self,
        *,
        step: Any,
        name: str,
        role: str,
        step_idx: int,
        stage_idx: int,
        current_dc: Any,
        prior_state: int,
        budget: int,
        state_limit: int,
    ) -> tuple[int, int, dict[str, Any]]:
        meta = _lookup_yaml_card_meta(step)
        try:
            sk = int(step.estimate_state_bytes(current_dc))
        except Exception:
            sk = 0
        err_msg: Optional[str] = None
        try:
            pk = int(self._step_peak_estimate(step, current_dc))
        except MemoryLimitExceeded as e:
            err_msg = str(e)
            pk = max(sk, int(current_dc.row_size_bytes))

        try:
            rec_bs = self._memory_guard.get_batch_rows(
                max(1, int(current_dc.row_size_bytes)),
                state_bytes=sk,
            )
        except Exception:
            rec_bs = None

        stage_cum_peak = prior_state + pk
        has_spill = "spill" in meta.get("primitive_reuse", [])
        if err_msg is not None or stage_cum_peak > budget or (prior_state + sk) > state_limit:
            status = "SPILL_TO_DISK" if has_spill else "EXCEEDS_BUDGET"
        else:
            status = "OK"

        report = {
            "index": step_idx,
            "stage_idx": stage_idx,
            "name": name,
            "step_class": type(step).__name__,
            "role": role,
            "state_bytes": sk,
            "peak_bytes": pk,
            "cumulative_state_bytes": prior_state + sk,
            "recommended_batch_rows": rec_bs,
            "ram_formula": meta.get("ram_formula"),
            "min_ram_formula": meta.get("min_ram_formula"),
            "state_class": meta.get("state_class"),
            "ooc_status": meta.get("ooc_status"),
            "status": status,
            "error": err_msg,
        }
        return sk, pk, report

    def cross_validate(
        self,
        df: "CadwDataFrame",
        cv: Any,
        *,
        y_col: str,
        metrics: Sequence[str] | str,
        pred_col: Optional[str] = None,
        **metric_kwargs: Any,
    ) -> dict[str, Any]:
        """Run OOC cross-validation on this Pipeline by cloning per fold via to_dict/from_dict."""
        import tempfile as _tf
        from pathlib import Path as _Path
        from cadw.cv import cv_score

        def _clone_pipe() -> "Pipeline":
            with _tf.TemporaryDirectory(prefix="cadw_cv_pipe_") as td:
                pdir = _Path(td) / "pipe"
                self.to_json(pdir)
                return Pipeline.from_json(pdir, memory_guard=self._memory_guard)

        return cv_score(
            df,
            cv,
            _clone_pipe,
            X_cols=list(df.columns),
            y_col=y_col,
            metrics=metrics,
            pred_col=pred_col,
            **metric_kwargs,
        )

    def explain_memory(
        self,
        df: "CadwDataFrame",
        *,
        mode: str = "eager",
    ) -> MemoryExplanation:
        """Non-raising pre-flight memory profiler combining `plan(df)` with YAML card formulas."""
        if not self._steps:
            raise ValueError("Pipeline.explain_memory: empty pipeline")

        dc = _dc_from_df(df)
        stages = self._split_stages()
        budget = int(self._memory_guard.budget_bytes)
        state_limit = int(self._memory_guard.state_limit_bytes)
        safety = float(getattr(self._memory_guard, "safety_factor", 0.70)) or 0.70

        cumulative_state = 0
        total_peak = 0
        bottleneck_step: Optional[str] = None
        bottleneck_peak = -1
        step_reports: list[dict[str, Any]] = []
        step_idx = 1
        current_dc = dc

        for stage_idx, (narrow, barrier, barrier_name) in enumerate(stages):
            narrow_peaks: list[int] = []
            narrow_state = 0
            for name, step in narrow:
                role = "Predictor" if _is_predictor(step) else "Transformer"
                sk, pk, rep = self._eval_step_memory(
                    step=step,
                    name=name,
                    role=role,
                    step_idx=step_idx,
                    stage_idx=stage_idx,
                    current_dc=current_dc,
                    prior_state=cumulative_state,
                    budget=budget,
                    state_limit=state_limit,
                )
                if (cumulative_state + pk) > bottleneck_peak:
                    bottleneck_peak = cumulative_state + pk
                    bottleneck_step = name
                step_reports.append(rep)
                narrow_peaks.append(pk)
                narrow_state += sk
                current_dc = self._update_dc(current_dc, step)
                step_idx += 1

            barrier_peak = 0
            barrier_state = 0
            if barrier is not None and barrier_name is not None:
                role = "Predictor" if _is_predictor(barrier) else "Barrier"
                barrier_state, barrier_peak, rep = self._eval_step_memory(
                    step=barrier,
                    name=barrier_name,
                    role=role,
                    step_idx=step_idx,
                    stage_idx=stage_idx,
                    current_dc=current_dc,
                    prior_state=cumulative_state + narrow_state,
                    budget=budget,
                    state_limit=state_limit,
                )
                if (cumulative_state + narrow_state + barrier_peak) > bottleneck_peak:
                    bottleneck_peak = cumulative_state + narrow_state + barrier_peak
                    bottleneck_step = barrier_name
                step_reports.append(rep)
                current_dc = self._update_dc(current_dc, barrier)
                step_idx += 1

            narrow_peak = (max(narrow_peaks) if narrow_peaks else 0) if mode == "streaming" else sum(narrow_peaks)
            stage_total = cumulative_state + narrow_peak + barrier_peak
            total_peak = max(total_peak, stage_total)
            cumulative_state += narrow_state + barrier_state

        fits_budget = (
            total_peak <= budget
            and cumulative_state <= state_limit
            and all(s["status"] != "EXCEEDS_BUDGET" for s in step_reports)
        )
        state_frac = float(getattr(self._memory_guard, "state_fraction", 0.50)) or 0.50
        req_usable = max(float(total_peak), float(cumulative_state) / state_frac)
        min_rec_mb = max(0.01, (req_usable / safety) / (1024.0 * 1024.0) * 1.15)

        return MemoryExplanation(
            mode=mode,
            n_rows=int(dc.n_rows or 0),
            row_size_bytes=int(dc.row_size_bytes),
            budget_bytes=budget,
            state_limit_bytes=state_limit,
            peak_bytes=total_peak,
            total_state_bytes=cumulative_state,
            fits_budget=fits_budget,
            bottleneck_step=bottleneck_step,
            min_recommended_mb=min_rec_mb,
            steps=step_reports,
        )

    def __repr__(self) -> str:
        names = ", ".join(self._step_names)
        return f"Pipeline([{names}], fitted={self._fitted})"

    def _repr_html_(self) -> str:
        """Jupyter HTML repr — step table with DAG edges + state_bytes."""
        if not self._steps:
            return "<div class='cadw-pipeline'>Pipeline (empty)</div>"

        graph = self._build_graph()
        total_state = self.total_state_bytes()
        rows = []
        for i, (name, step) in enumerate(zip(self._step_names, self._steps)):
            kind = "Predictor" if _is_predictor(step) else "Transformer"
            try:
                sb = step.state_bytes() if self._fitted else 0
            except Exception:
                sb = "?"
            state_str = f"{sb:,} B" if isinstance(sb, int) else str(sb)
            inputs = graph.get(name, [])
            inputs_str = (
                "(source)" if not inputs
                else " &larr; " + ", ".join(inputs)
            )
            rows.append(
                f"<tr><td>{i + 1}</td><td>{name}</td>"
                f"<td>{type(step).__name__}</td>"
                f"<td>{kind}</td><td>{inputs_str}</td>"
                f"<td>{state_str}</td></tr>"
            )
        fitted_badge = (
            "<span style='color:green'>fitted</span>"
            if self._fitted
            else "<span style='color:#999'>not fitted</span>"
        )
        return (
            f"<div class='cadw-pipeline'>"
            f"<strong>Pipeline</strong> ({len(self._steps)} steps, "
            f"{fitted_badge}, total_state={total_state:,} B)"
            f"<table><tr><th>#</th><th>name</th><th>type</th>"
            f"<th>role</th><th>inputs</th><th>state</th></tr>"
            f"{''.join(rows)}</table></div>"
        )



_YAML_CARD_CACHE: Optional[dict[str, dict[str, Any]]] = None


def _lookup_yaml_card_meta(step: Any) -> dict[str, Any]:
    """Lazy lookup of ram_formula / state_class / ooc_status from docs/ml_tools/*.yaml."""
    global _YAML_CARD_CACHE
    if _YAML_CARD_CACHE is None:
        cache: dict[str, dict[str, Any]] = {}
        try:
            import pathlib as _pl
            import yaml as _yaml

            tools_dir = _pl.Path(__file__).resolve().parent.parent / "docs" / "ml_tools"
            if tools_dir.is_dir():
                for yp in sorted(tools_dir.glob("[A-W]_*.yaml")):
                    data = _yaml.safe_load(yp.read_text(encoding="utf-8")) or {}
                    for st in data.get("subtypes") or []:
                        for m in st.get("models") or []:
                            meta = {
                                "ram_formula": m.get("ram_formula"),
                                "min_ram_formula": m.get("min_ram_formula"),
                                "state_class": m.get("state_class"),
                                "ooc_status": m.get("ooc_status"),
                                "primitive_reuse": list(m.get("primitive_reuse") or []),
                            }
                            for key in (m.get("step_class"), m.get("name"), m.get("cadw_function")):
                                if key and str(key) not in cache:
                                    cache[str(key)] = meta
        except Exception:
            pass
        _YAML_CARD_CACHE = cache

    cls_name = type(step).__name__
    cadw_fn = getattr(step, "cadw_function", None)
    for k in (cls_name, cadw_fn):
        if k and str(k) in _YAML_CARD_CACHE:
            return _YAML_CARD_CACHE[str(k)]
    return {}


class MemoryExplanation:
    """Pre-flight memory breakdown report returned by `Pipeline.explain_memory(df)`."""

    def __init__(
        self,
        *,
        mode: str,
        n_rows: int,
        row_size_bytes: int,
        budget_bytes: int,
        state_limit_bytes: int,
        peak_bytes: int,
        total_state_bytes: int,
        fits_budget: bool,
        bottleneck_step: Optional[str],
        min_recommended_mb: float,
        steps: list[dict[str, Any]],
    ) -> None:
        self.mode = mode
        self.n_rows = int(n_rows)
        self.row_size_bytes = int(row_size_bytes)
        self.budget_bytes = int(budget_bytes)
        self.state_limit_bytes = int(state_limit_bytes)
        self.peak_bytes = int(peak_bytes)
        self.total_state_bytes = int(total_state_bytes)
        self.fits_budget = bool(fits_budget)
        self.bottleneck_step = bottleneck_step
        self.min_recommended_mb = float(min_recommended_mb)
        self.steps = list(steps)

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "n_rows": self.n_rows,
            "row_size_bytes": self.row_size_bytes,
            "budget_bytes": self.budget_bytes,
            "state_limit_bytes": self.state_limit_bytes,
            "peak_bytes": self.peak_bytes,
            "total_state_bytes": self.total_state_bytes,
            "fits_budget": self.fits_budget,
            "bottleneck_step": self.bottleneck_step,
            "min_recommended_mb": round(self.min_recommended_mb, 3),
            "steps": [dict(s) for s in self.steps],
        }

    def __str__(self) -> str:
        status_hdr = "FITS BUDGET" if self.fits_budget else "EXCEEDS BUDGET"
        lines = [
            f"Pipeline Memory Explanation [{status_hdr}] (mode={self.mode}, rows={self.n_rows:,}, row_size={self.row_size_bytes} B)",
            f"  Peak RAM: {self.peak_bytes:,} B / Budget: {self.budget_bytes:,} B | "
            f"Total State: {self.total_state_bytes:,} B / Limit: {self.state_limit_bytes:,} B",
            f"  Bottleneck: {self.bottleneck_step or 'none'} | Min Recommended Budget: {self.min_recommended_mb:.2f} MiB",
            "  ----------------------------------------------------------------------------------------------------",
            "  #  Step                 Class                Role         State (B)    Peak (B)  Batch   Status",
        ]
        for s in self.steps:
            lines.append(
                f"  {s['index']:<2d} {s['name']:<20.20s} {s['step_class']:<20.20s} "
                f"{s['role']:<12.12s} {s['state_bytes']:>9,d} {s['peak_bytes']:>11,d} "
                f"{str(s['recommended_batch_rows']):>6s}   {s['status']}"
            )
        return chr(10).join(lines)

    def _repr_html_(self) -> str:
        badge = (
            "<span style='color:green;font-weight:bold'>FITS BUDGET</span>"
            if self.fits_budget
            else "<span style='color:#c0392b;font-weight:bold'>EXCEEDS BUDGET</span>"
        )
        rows = []
        for s in self.steps:
            formula = s.get("ram_formula") or "-"
            rows.append(
                f"<tr><td>{s['index']}</td><td>{s['name']}</td><td>{s['step_class']}</td>"
                f"<td>{s['role']}</td><td>{s['state_bytes']:,} B</td><td>{s['peak_bytes']:,} B</td>"
                f"<td>{s['recommended_batch_rows']}</td><td><code>{formula}</code></td>"
                f"<td>{s['status']}</td></tr>"
            )
        return (
            f"<div class='cadw-memory-explain'>"
            f"<strong>Pipeline Memory Explanation</strong>: {badge} "
            f"(peak={self.peak_bytes:,} B / budget={self.budget_bytes:,} B, "
            f"min_recommended={self.min_recommended_mb:.2f} MiB, bottleneck={self.bottleneck_step})"
            f"<table><tr><th>#</th><th>Step</th><th>Class</th><th>Role</th>"
            f"<th>State</th><th>Peak</th><th>Batch</th><th>RAM Formula</th><th>Status</th></tr>"
            f"{''.join(rows)}</table></div>"
        )

# ============ Step type registry (v0.9.1d) ============

_STEP_REGISTRY: dict = {}


def register_step_type(name: str, cls: type) -> None:
    """Register a custom step class for `from_json` deserialization.

    Custom step MUST implement:
      - `to_dict()` — serialize params (+ optional state)
      - `from_dict(d)` (classmethod) — deserialize
      - `fit(df, target=None)`, `transform(df)` — Transformer contract
        (or `predict` for Predictor)
      - `estimate_state_bytes(dc)`, `state_bytes()` — for planner

    Overwrites existing registration with warning (same pattern as
    `register_model` in memory_guard.py — §9.7).

    Built-in step types (`CompositeStep`, `ColumnTransformer`,
    `StandardScaler`, `MinMaxScaler`, `MaxAbsScaler`, `RobustScaler`) are
    registered at import of `cadw.steps` / `cadw.prep.scalers`.

    Usage:
        >>> from cadw.pipeline import register_step_type
        >>> register_step_type("MyScaler", MyScalerStep)
        >>> pipe = Pipeline.from_json("saved/")  # uses MyScaler
    """
    import warnings
    if not isinstance(name, str) or not name:
        raise ValueError(
            f"register_step_type: name must be non-empty str; got {name!r}"
        )
    if not isinstance(cls, type):
        raise TypeError(
            f"register_step_type: cls must be class; got {type(cls).__name__}"
        )
    if not (hasattr(cls, "from_dict") and callable(cls.from_dict)):
        raise TypeError(
            f"register_step_type: {cls.__name__} must have from_dict "
            f"classmethod (required for deserialization)"
        )
    if name in _STEP_REGISTRY:
        warnings.warn(
            f"register_step_type: {name!r} already registered as "
            f"{_STEP_REGISTRY[name].__name__}; overwriting with "
            f"{cls.__name__}",
            RuntimeWarning, stacklevel=2,
        )
    _STEP_REGISTRY[name] = cls
    # v0.9.1d-fix1 (§13.4/151): set `__serialization_name__` so `to_json`
    # writes THIS name (registry key), not `type(step).__name__` (class
    # name). Resolves namespace mismatch: registration key = serialization
    # key. Registering "MyCustom" for class `_CustomStep` → to_json writes
    # "MyCustom"; from_json finds it in registry.
    setattr(cls, "__serialization_name__", name)


def unregister_step_type(name: str) -> None:
    """Remove custom step type from registry (for tests / cleanup).

    Built-in types (`CompositeStep`, `ColumnTransformer`, scalers) cannot
    be unregistered (re-registered on import of `cadw.steps` / `cadw.prep.scalers`).
    """
    _BUILTINS = ("CompositeStep", "ColumnTransformer",
                 "StandardScaler", "MinMaxScaler", "MaxAbsScaler",
                 "RobustScaler")
    if name in _BUILTINS:
        raise ValueError(
            f"unregister_step_type: cannot unregister built-in type "
            f"{name!r} (re-registered on import of cadw.steps / cadw.prep.scalers)"
        )
    _STEP_REGISTRY.pop(name, None)


def list_step_types() -> list:
    """Return sorted list of registered step type names."""
    return sorted(_STEP_REGISTRY.keys())
