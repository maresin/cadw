# 03.3. Architecture of steps and builtins

**Status:** adopted v0.9.255 (DEC-ARCH-03).
**Contract:** one `Step` ABC (`cadw/steps/base.py`) for all pipeline
participants. No mixins.

## Three legitimate styles

### A. Inline transformer (Pattern A)

One class, state in `self._*`, core logic inline. Suitable for simple
transformers **without a public numeric-free-function API**.

```python
class StandardScaler(StatefulTransformer):
    is_barrier = False
    def fit(self, df, target=None): ...      # state -> self._mean/_std
    def transform(self, df): ...             # per-batch
    def to_dict(self): ...
    @classmethod
    def from_dict(cls, d): ...
```

Examples: `StandardScaler`, `MinMaxScaler`, `MaxAbsScaler`,
`RobustScaler`, `ElementwiseOp`, `FrameMethod`, future `MedianImputer`.

### C. Adapter over numeric core (Pattern C)

Public free function `fit_X(df, ...) -> XModel` (dataclass) + thin
`Step` adapter `X(Transformer|Model)` wrapping `self._model: XModel`.
**Do not inline** — the numeric core is public API (numpy consumers,
`df.fit_X`, `ModelStep("fit_X", ...)`, `_serialization`).

```python
class LinearRegressor(Model):
    is_barrier = True
    cadw_function = "fit_linear"
    def fit(self, df, target=None):
        self._model = fit_linear(df, self._feature_names_, y, ...)
    def predict(self, df):
        return self._model.predict(df)
    def to_dict(self): ...  # includes self._model.to_dict()
```

Examples: `LinearRegressor`, `OneHotEncoder`, `PCAProjector`,
`LogisticRegression`, `GBDT*`, `NaiveBayes*`, `KMeans*`, `NMF`,
`KernelDensity`, `PairwiseLogistic`, `QuantileLinear`,
`ComplementNB`, `WeibullAFT`, `LinUCB`, `LambdaMART`, `CoxPH`, ...

### B-stateless. Stateless builtin wrapper (Pattern B-stateless)

For DataFrame-level or elementwise functions **without state**, to
bring them into pipeline.

- **FrameMethod(name, **kwargs)** — wraps `df.<method>(**kwargs)`.
  Examples: `FrameMethod("dropna", subset=[...])`,
  `FrameMethod("sort_values", by="x1")`. `is_barrier` computed.
- **ElementwiseOp(fn_name, cols, out_col=None)** — wraps
  `fn(pa.Array) -> pa.Array` from `cadw.ops.numeric`, per-batch.
  Examples: `ElementwiseOp("sigmoid", ["score"])`,
  `ElementwiseOp("log1p", ["x"])`. `is_barrier=False`.

### B-stateful. Stateful builtin (Pattern A)

Builtin with learned state (imputer, target encoder). Belongs to
Pattern A; must implement `fit` / `transform` / `to_dict` /
`from_dict` / `estimate_state_bytes` / `state_bytes`.

Examples (future): `MedianImputer`, `ModeImputer`,
`TargetEncoder`, `FrequencyEncoder`.

## Selection criteria

| Criterion | A | C | B-stateless |
|---|---|---|---|
| Public free function `fit_X -> XModel` exists | no | **yes** | no |
| Standalone numpy consumers exist | no | **yes** | no |
| Has fitted state | **yes** | **yes** | no |
| Needs DataFrame method directly | no | no | **yes** (`FrameMethod`) |
| Needs elementwise pa.Array function | no | no | **yes** (`ElementwiseOp`) |
| Materializes (sort etc) | sometimes | sometimes | via `FrameMethod.is_barrier` |

**Rule:** if `fit_X` is a public function in `cadw.ml.*` with tests
and numpy consumers, the step is **C** (adapter). Do not inline.
Otherwise, model with state is **A**.

## What we explicitly do NOT do

- **No double inheritance** (`Fittable` + `PipelineStepMixin`). The
  `Step` ABC is the single contract. Mixins have no buyer.
- **No `metadata_bytes` split.** `state_bytes()` is honest: recursive
  sizeof for Python containers, `.nbytes` for numpy. `to_dict`
  includes everything.
- **No inlining numeric cores.** Public free functions stay public.

## Streamability

Every step declares:
- `is_barrier` (True if transform needs materialized whole-df)
- `estimate_state_bytes(dc)` (planner pre-fit)
- `state_bytes()` (actual, 0 if unfit)

Streaming `fit` is the default (`df._iter_filtered_batches()`); a
step that must materialize declares `is_barrier = True` and its
`fit` reads whatever it needs.
