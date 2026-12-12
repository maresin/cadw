# CADW Model & Transformer Implementation Playbook

**Status:** Canonical implementation, OOC primitive reuse, RAM calibration, and YAML verification guide (v0.9.282+).
**Companions:** `AI_CONSTITUTION.md`, `docs/ml_tools/ALGORITHM_TEMPLATE.md`, `docs/ml_tools/MEMORY_GUARD_CARD_CONTRACT.md`, `docs/ml_tools/EXPERIMENT_PROCEDURE.md`.

---

## 1. Inheritance & Step Contract
- **Estimators (`cadw/ml/`, `cadw/ts/`):** inherit from `cadw.steps.base.Model`; implement `fit(df, target=None, *, memory_guard=None)` and `predict(df)` (plus `predict_proba(df)` for probabilistic classifiers).
- **Preprocessing Transformers (`cadw/prep/`):** inherit from `cadw.steps.base.StatefulTransformer`; implement `fit(df, target=None, *, memory_guard=None)` and `transform(df)`. Single-pass stateless/aggregation transformers (`is_barrier = False`, `_streamable = True`) MUST also implement `fit_iter(batches, schema)` and `transform_batches(batches, schema)` for narrow-stage fusion in `Pipeline`.
- **Registration & Serialization:**
  - Set `cadw_function = "<ClassName>"` and call `register_step_type("<ClassName>", <ClassName>)` at module import time.
  - Implement `to_dict()` and `@classmethod def from_dict(cls, d)` (handling nested `d["state"]` if present).
  - Implement `estimate_state_bytes(self, dc=None) -> int` (using `len(getattr(dc, "columns", ()))` when `self._columns` is unset; never access nonexistent `dc.n_features` or `dc.d`) and `state_bytes(self) -> int`.
  - All output Arrow fields in `Dataset.from_batches` MUST have `nullable=True`.

## 2. Out-of-Core Primitives & MemoryGuard
- **Guard BEFORE allocation (Gate G2):** call `mg.check_state(self.estimate_state_bytes(), name="...")` before allocating state arrays, and `mg.check_batch(b, name="...", extra_factor=...)` inside every batch loop before converting to NumPy.
- **Canonical Primitives (`docs/ml_tools/PRIMITIVES.yaml`):**
  - Batch aggregations: `ReduceOp` + `reduce` (`XTXOp`, `_numeric_stats`, `arm_stats`, `CenterReduceOp`, `LogisticGradOp`).
  - Bounded sampling: `cadw.ops.sampling.reservoir_sample(batches, feature_cols, k=..., seed=..., memory_guard=mg)` -> returns `(mat, total_seen)`.
  - Global ordering / quantiles: `df.sort_values(...)` / `df.quantile(...)` (`external_sort`). For grouped quantiles/modes, use `external_sort` + streaming run-length scan (`O(1)` per group) rather than accumulating per-group Python lists.
  - Intermediate batch streams: yield per-batch arrays via generators (`yield`), never materialize `list[np.ndarray]` across all `N` rows.
- **Primitive Accounting in YAML:** `primitive_reuse` must list ONLY real computational primitives (e.g. `reduce`, `external_sort`, `hash_shuffle`, `XTXOp`, `_numeric_stats`, `reservoir_sample`, `batch_to_float64_matrix`), never `dataset` or `quantile`. Every reused primitive's memory term from `PRIMITIVES.yaml` must be included in `ram_formula` and `min_ram_formula`.

## 3. Physical RAM Calibration (`measure_peak`)
- Never guess `ram_formula` or fit constants to a single `N`.
- Run `cadw.core.memory_guard.measure_peak` under a tight budget (`MemoryGuard(max_memory_mb=8..16)`) with batched `Dataset.from_batches` inputs (`batch_rows=2000..4000`).
- Verify **OOC N-invariance**: scaling `N` by 5x (`20k -> 100k`) must yield flat peak RSS (`Growth ~ 1.0x`, unless `n_scalability: refuse_at_guard`).
- Verify `evaluate_formula("<Model>", **kwargs)["bytes"]` vs `measure_peak(...)["total_bytes"]` falls within `0.65x..1.4x`, and document every term in `formula_evidence`.

## 4. YAML Cards, Family Imports & Pre-Commit Gate
- Register new benchmarks in `docs/ml_tools/benchmarks.yaml` before referencing them in model cards.
- Declare every formula parameter in `bounded_state_dims` (or `unbounded_dims` if `bounded_state: false`).
- Expose new public classes in `cadw/_family_imports.py` (`SCHEME["<family>"]`) and subpackage `__init__.py` (`cadw.prep`, `cadw.steps`), without polluting root `cadw/__init__.py` (`test_family_packages_integrity`).
- **Mandatory pre-commit checks (must all pass before `git commit`):**
  1. `.venv/bin/pyright <modified_py_files>` -> `0 errors, 0 warnings, 0 informations`
  2. `uv run pytest -q <new_unit_and_pipeline_tests>`
  3. `uv run pytest -q tests/test_ml_tools_schema.py tests/test_yaml_formula_model.py tests/test_family_imports.py`
