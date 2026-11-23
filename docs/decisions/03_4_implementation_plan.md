# 03.4. Implementation plan — sweep and per-model tasks

**Audience:** junior AI assistants (e.g. browser-integrated chat)
that need **explicit, self-contained instructions per model** and
can lose context between messages.

**Rule for assistants:** each task below is one self-contained
patch. Do not attempt to do more than the task states. After the
patch, run the specified test command. Report patch exit + test tail.

## 0. Preconditions (verify once per session)

```bash
cd <repo>
PYTHONPATH=. uv run python -c "
from cadw.steps.base import Step, Transformer, Model
try:
    from cadw.steps.base import StatelessTransformer, StatefulTransformer
    print('ok: Stateless/Stateful present')
except ImportError as e:
    print('MISSING:', e)
from cadw.steps.elementwise import ElementwiseOp, list_elementwise
print('elementwise:', list_elementwise())
"
```

Expected: `ok: Stateless/Stateful present` + non-empty elementwise list.

## 1. Classification of models (already done)

See `03_3_architecture.md`. Summary by **current state**:

### 1.1 Pattern A (inline, done)
- `StandardScaler`, `MinMaxScaler`, `MaxAbsScaler`, `RobustScaler`
- `ElementwiseOp` (new), `FrameMethod` (existing)

### 1.2 Pattern C (adapter, done — wrapper exists)
- `LinearRegressor` (wraps `fit_linear` + `LinearModel`)
- `OneHotEncoder` (wraps `fit_one_hot_encoder` + `OneHotEncoderModel`)

### 1.3 Pattern C (needs adapter — TBD, models exist without Step)
Check each: does `cadw.ml.X` export a public `fit_X` and `XModel`?

```bash
# one-shot inventory (run once, paste into plan file)
for f in cadw/ml/*.py; do
  echo "=== $f ==="
  grep -nE "^def fit_|^class .*Model" "$f" | head -20
done
```

From the inventory, build the per-model table below. Example rows:

| Model | Pattern | Status | Public core |
|---|---|---|---|
| PCAProjector | C | adapter exists? | `fit_pca` + `PCAModel` |
| LogisticRegression | C | ? | `fit_logistic` + `LogisticModel` |
| GBDTRegressor | C | ? | `fit_gbdt` + `GBDTModel` |
| KMeans | C | ? | `fit_kmeans` + `KMeansModel` |
| NMF | C | ? | `fit_nmf` + `NMFModel` |
| KernelDensity | C | ? | `fit_kernel_density` + `KernelDensityModel` |
| ... (fill in from inventory) | | | |

**For each row where Status != done:** schedule task §3.

## 2. Per-model task template (Pattern C)

**Task id:** `C-<model_name>`
**Goal:** create `class <Model>(Model|Transformer)` adapter that
wraps `<fit_X>` + `<XModel>`, mirrors the pattern of
`LinearRegressor` / `OneHotEncoder` exactly.

### Steps (each as separate patch/commit)

**Step 1 — read reference.**
```bash
sed -n '1,80p' cadw/ml/<module>.py           # see fit_X signature + XModel fields
sed -n '580,720p' cadw/ml/linear.py          # LinearRegressor reference adapter
sed -n '165,340p' cadw/ml/one_hot_encoder.py # OneHotEncoder reference adapter
```

**Step 2 — write adapter skeleton.** File: `cadw/ml/<module>.py`
(append at end). Fields:
- `is_barrier`: `True` if fit materializes whole df, else `False`
- `cadw_function = "<fit_X>"`
- `__init__(**kwargs)`: only hyperparams, no data
- `_kwargs`: dict for `fit_X`
- `_model`: None until fit
- `_feature_names_`: resolved at fit (or `_cols` for transformers)

Required methods:
```
fit(df, target=None) -> self          # -> self._model = fit_X(df, ..., memory_guard=df._memory_guard, **self._kwargs)
transform(df) -> CadwDataFrame        # if Transformer
predict(df) -> CadwDataFrame          # if Model
estimate_state_bytes(dc) -> int       # estimate_card_state_bytes("<fit_X>", dc, **extras)
state_bytes() -> int                  # _model_state_bytes(self._model) or recursive
to_dict() -> dict                     # {"kwargs": ..., "state": self._model.to_dict()} (or custom)
from_dict(d) -> cls                   # reconstruct _model via XModel.from_dict
```

**Step 3 — register.** At bottom of module:
```python
def _register_<model>():
    try:
        from cadw.pipeline import register_step_type
        register_step_type("<Model>", <Model>)
    except Exception:
        pass
_register_<model>()
```

**Step 4 — YAML card.** File: `docs/ml_tools/<S|L|...>.yaml`.
Add a model entry with `name: <fit_X>` (if card missing) or
`name: <Model>` (if the wrapper itself is the canonical name).
Must include: `ram_formula`, `min_ram_formula`, `state_formula`,
`bounded_state_dims`, `bounded_state`, `n_scalability`,
`primitive_reuse`, `cadw_function`, `cadw_module`,
`implementation_status: {verified_in_cadw: true, status: verified}`.
Do NOT duplicate `cadw_function` across files (see
`tests/test_v0242_primitives_registry.py::test_linear_regressor_not_duplicated`).

**Step 5 — tests.** File: `tests/test_<model>_step.py`.
Template (copy from `test_one_hot_encoder_step.py`):
```
test_<model>_standalone_fit_transform
test_<model>_pipeline_fit_predict
test_<model>_state_bytes_positive_after_fit
test_<model>_to_dict_from_dict_roundtrip
test_<model>_state_formula_matches_state_bytes  # if state_formula in card
```

**Step 6 — final check.**
```bash
uv run pytest -o addopts=""   tests/test_<model>_step.py   tests/test_<model>.py   -q 2>&1 | tail -5
# expect: all passed
```

**Step 7 — commit.**
```bash
git add cadw/ml/<module>.py docs/ml_tools/<file>.yaml         tests/test_<model>_step.py
git commit -m "vX.Y.Z: <Model> step adapter (Pattern C)"
git tag vX.Y.Z && uv run python scripts/verify_tag.py vX.Y.Z
```

### Finalization checklist (per model)

- [ ] Adapter class in `cadw/ml/<module>.py`, pattern matches `LinearRegressor`
- [ ] `is_barrier` matches fit behavior
- [ ] `cadw_function` matches public `fit_X`
- [ ] `estimate_state_bytes` uses `estimate_card_state_bytes` (no hardcoded numbers)
- [ ] `state_bytes` honest (recursive sizeof for dict/list + nbytes for ndarray)
- [ ] `to_dict` / `from_dict` roundtrip tested
- [ ] Registered via `register_step_type`
- [ ] YAML card with `state_formula`, no `cadw_function` duplicate
- [ ] 5 tests (standalone, pipeline, state_bytes, roundtrip, state_formula)
- [ ] Test run green
- [ ] Commit + tag + verify_tag PASS

## 3. Builtins — types and implementation

See `03_3_architecture.md` §B-stateless and §B-stateful.

### 3.1 Element-wise (Pattern B-stateless, `ElementwiseOp`)

**Status:** done (v0.9.255). Registered builtins come from
`cadw.ops.numeric` (sigmoid, log, log1p, exp, abs, sqrt, square,
cube, relu, tanh).

**Adding a new builtin function `f`:**
1. Add `def f(x: pa.Array) -> pa.Array` in `cadw/ops/numeric.py`.
2. Append name to `_bootstrap_builtins` list in
   `cadw/steps/elementwise.py`.
3. Add test in `tests/test_elementwise_op.py`:
   `test_f_matches_arrow` (compare to `pc.<arrow_fn>` if exists,
   else reference python computation).
4. Commit. No YAML card needed (registry is code-based).

### 3.2 DataFrame method (Pattern B-stateless, `FrameMethod`)

**Status:** done. Uses `df.<method>(**kwargs)`.

**For a method not in `FrameMethod`'s allowlist** (if such exists):
check `cadw/steps/frame_method.py` for the supported method table.
Add if safe (stateless, returns CadwDataFrame). Do not add
stateful methods.

### 3.3 Stateful builtin (Pattern A, B-stateful)

**Status:** none exist yet. When adding one (e.g. `MedianImputer`):

- Location: `cadw/steps/builtins/<name>.py`
- Inherit `StatefulTransformer`
- `fit` calls Reduce primitives (`NumericStatsOp`, `HistogramOp`, etc.);
  state in `self._*`
- `transform` per-batch, uses `self._*`
- `to_dict` / `from_dict` inline
- `estimate_state_bytes` via `estimate_card_state_bytes`
- YAML card in `docs/ml_tools/` (new section if needed)
- 5 tests (same as Pattern C)

**Candidate stateful builtins** (backlog, not scheduled):
- `MedianImputer`, `MeanImputer`, `ModeImputer`
- `TargetEncoder` (uses `unique_column_stream` from v0.9.254)
- `FrequencyEncoder`
- `Winsorizer` (needs `df.quantile` per column, is_barrier=False)

## 4. Commit cadence

| Batch | Models | Commits |
|---|---|---|
| **B0** | ElementwiseOp + docs (v0.9.255) | 1 |
| **B1** | PCA, Logistic, KMeans (top-3 by usage) | 3 |
| **B2** | GBDT (reg/clf/multiclass), NaiveBayes family | 4-5 |
| **B3** | NMF, KernelDensity, PairwiseLogistic, CoxPH | 4 |
| **B4** | QuantileLinear, ComplementNB, WeibullAFT, LinUCB, LambdaMART | 5 |
| **B5** | Stateful builtins (when scheduled) | per-model |
| **B6** | `state_formula` sweep for models not yet covered | 1 |

**Per commit:** one model. No mixing models in one commit. Run the
per-model test command from §2 Step 6. Do NOT run full test suite
(slow, will exceed assistant context). Report: `git diff --stat`,
`test tail -5`, `verify_tag exit`.

## 5. What NOT to do

- Do NOT inline numeric cores into adapters (breaking change).
- Do NOT add double inheritance.
- Do NOT add `metadata_bytes()`.
- Do NOT touch `state_bytes` to "simplify" — it's honest by v0.9.242.
- Do NOT run full pytest (use file-by-file command from §2 Step 6).
- Do NOT rename `cadw_function` between YAML files (test checks
  uniqueness).
- Do NOT invent `ram_formula` from memory — copy from card if exists,
  else measure with `measure_peak` (see `cadw/core/memory_guard.py`).
