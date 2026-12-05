# CADW — Compressed Briefing (v0.9.271)

**Goal:** out-of-core (OOC) tabular dataframe on Apache Arrow IPC. RAM = `O(batch) + O(model) + O(d)` regardless of data size.

---

## 1. OOC — 4 axes

OOC means RAM does not grow with the axis. Each axis has a different truth table:

| Axis | OOC possible? | Typical RAM |
|------|---------------|-------------|
| **n** (rows) | yes — ops, predict, most fits | O(batch) |
| **d** (features) | partial — SGD yes, closed-form no | O(d²) or O(d·K) |
| **K** (cardinality) | yes via HashShuffle | O(n/P) |
| **n_groups** (TS) | yes via HashShuffle per group | O(group_partition) |

**Never say "all OOC".** Say which axis.

---

## 2. 6 Postulates

1. **O(batch) RAM** — one batch resident at a time.
2. **Base cases, not exceptions** — n > RAM, K > RAM, d > RAM must all work with disk.
3. **No escape hatches** — no `read_all()`, `collect()`, `to_numpy()` on O(n) results.
4. **Three primitives** — `Reduce`, `HashShuffle`, `Sort` + `SpillDir`/`SpillArray`.
5. **Guard before alloc** — `check_state` / `check_batch` BEFORE `np.zeros`/`np.empty`/`.append`.
6. **Refuse-at-guard is OK** — if documented. Silent OOM is not OK.

---

## 3. Five Patterns (copy-paste, do not invent)

### Pattern 1: Reduce — for aggregation state
```python
from cadw.ops.reduce import ReduceOp, reduce

class MyOp(ReduceOp):
    def init(self):             return (0, np.zeros(self.d))
    def update(self, state, b): return (state[0] + b.num_rows, state[1] + ...)
    def merge(self, a, b):      return (a[0] + b[0], a[1] + b[1])
    def finalize(self, s):      return s
    def state_nbytes(self, s):  return int(s[1].nbytes + 8)

result = reduce(df._iter_filtered_batches(), MyOp(), mg, log=False)
```
State: O(d). For sum/mean/cov/XTX. **Not** for iterative per-row.

### Pattern 2: HashShuffle — for partitioned ops
```python
from cadw.ops.shuffle import hash_shuffle
paths = hash_shuffle(df._iter_filtered_batches(), key_columns=["k"], value_columns=["v"],
                     num_partitions=64, memory_guard=mg, spill_dir=spill / "shuffle")
for p in paths:
    partition = read_partition(p)
    process(partition)
```
State: O(n/P). For groupby, join build, dedup, K-spill.

### Pattern 3: SpillBuffer / SpillArray — for O(n) output
```python
from cadw.core.spill import SpillArray, AutoArrayResult
buf = SpillArray(guard=df._memory_guard, width=K, dtype=np.float64,
                 name="myalgo.proba", spill_ratio=0.5)  # 0.5=auto, 0.0=disk
for b in df._iter_filtered_batches():
    df._memory_guard.check_batch(b, name="myalgo.pred", extra_factor=3.0)
    buf.write_array(self._predict_batch(b))
return buf.finalize()
```

### Pattern 4: Chunked strided — for windowed ops
```python
view = np.lib.stride_tricks.sliding_window_view(padded, window_size)
chunk = _resolve_chunk_nw(window_size, guard)  # ~8 MB target
for i in range(0, n_w, chunk):
    blk = np.ascontiguousarray(view[i:end])  # ONLY here contiguous
    out[i:end] = np.median(blk, axis=1)
```

### Pattern 5: Two-path — duck-typed guard for back-compat
```python
has_check_state = (guard is not None and hasattr(guard, "check_state") and callable(guard.check_state))
if not has_check_state:
    # Old path — duck-typed guard (max_memory_mb only)
    limit_mb = _probe_memory_limit_mb(guard)
    if limit_mb and est > limit_mb * 1024 * 1024:
        raise MemoryLimitExceeded(...)
    return old_impl(...)
else:
    # Real MemoryGuard: chunked / SpillArray path
    guard.check_state(est_chunked, name="myalgo.chunked")
    return chunked_impl(...)
```

---

## 4. R1–R7 Hard Requirements (normative)

| Rule | Requirement |
|------|-------------|
| **R1** | RAM = O(batch + state). peak(n=10⁶)/peak(n=10³) < 2.0 |
| **R2** | Always process if budget ≥ min_ram. Auto-switch candidates. Refuse with actionable message if not. |
| **R3** | Refuse = clean `MemoryLimitExceeded` exception. `check_state`/`check_batch` before all n-sized allocs. |
| **R4** | RAM formula from code, verified by measurement ±30%. |
| **R5** | `verified_in_cadw: true` requires R1-R4 pass + no open backlog. |
| **R6** | Approximation always disclosed via `ApproximationInfo`. |
| **R7** | Every OOC achievement uses a primitive from §3. |

---

## 5. Document Hierarchy (T1–T5)

| Tier | Documents | Overrides |
|------|-----------|-----------|
| **T1** Constitutional | `AI_CONSTITUTION.md` | all |
| **T2** Methodological | `STABILITY_PROTOCOL.md`, `METHODOLOGY.md` | T3–T5 |
| **T3** Template | `ALGORITHM_TEMPLATE.md`, `EXAMPLE_VERIFIED_CARD.md` | T4–T5 |
| **T4** Reference | `GLOSSARY.md`, `DECISIONS.md`, `PRIMITIVES_AND_PRINCIPLES.md` | T5 |
| **T5** Operational | `CHAT_PROTOCOL.md` | (none) |

On conflict: higher tier wins. If session brief contradicts T1 → state conflict, ask user.

---

## 6. Key Anti-Patterns

| ID | Anti-pattern |
|----|-------------|
| **AP1** | `np.zeros((n_total, ...))` → use SpillArray/SpillBuffer |
| **AP2** | `list.append` in batch loop → use SpillArray |
| **AP3** | `sliding_window_view(...).copy()` full-array → chunk it |
| **AP4** | `check_state` AFTER append → check BEFORE |
| **AP5** | `len(set(col.to_pylist()))` unguarded → check_state first |
| **AP6** | Changing public API default breaks internal self-calls |
| **AP7** | Producer has multiple return points — patch ALL of them |
| **AP8** | `str.replace` without `else: sys.exit` — silent anchor-miss |

---

## 7. Column-Efficient Dataset Writes (v0.9.271)

Only new/modified columns written to disk. Original columns are **hardlinked** (zero I/O).

### Three helpers in `cadw/dataframe_helpers.py`:

| Helper | I/O | When |
|--------|-----|------|
| `_append_columns_via_add_column()` | New columns only | Adding new columns (cumsum, ewm, elementwise out_col, cut, qcut) |
| `_drop_columns_via_hardlink()` | Zero I/O | Dropping columns (FrameMethod.drop) |
| `_modify_columns_via_partial_rewrite()` | Modified columns only | astype, fillna scalar, negate (FrameMethod.modify) |

### Coverage

| Path | Methods | I/O |
|------|---------|-----|
| **Pipeline** | ElementwiseOp.out_col, FrameMethod.drop/astype/fillna/cumsum/cumprod/ewm | selective |
| **Standalone** | CadwDataFrame.apply_transform(mode=add/modify/drop/auto), cut, qcut | selective |
| **Fallback** | _InMemoryDataset → full rewrite via from_batches | full |

### Limitations (planned v0.9.272+)
shift, diff, ffill, rename, select, dropna still full rewrite.

---

## 8. Gates G1–G18

Enforced by `tests/test_constitution_gates.py`. Key gates:
- **G8:** spill_ratio ∈ {0.0, 0.5}
- **G9:** output="memory" AND output="auto" both tested
- **G10:** closed vs sgd comparison (see §4.2 for thresholds by loss type)
- **G11:** transitive-migration — callers using old API after producer migration

---

## 9. Project Structure

```
cadw/
├── core/          — MemoryGuard, SpillArray, SpillBuffer, AutoArrayResult
├── dataset/       — Dataset, _InMemoryDataset, CadwIndex, RowFilter
├── dataframe/     — CadwDataFrame + 18 mixins (_core.py + _aggregations.py, etc.)
├── steps/         — Pipeline steps (base.py, elementwise.py, frame_method.py, etc.)
├── ml/            — 90 ML models (gbdt.py, linear.py, logistic.py, kmeans.py, etc.)
├── ops/           — Primitives (reduce.py, shuffle.py, sort.py, groupby.py, etc.)
└── ts/            — Time series (features, stats, models, backtest)

docs/ml_tools/     — 24 YAML cards (A_classification.yaml, B_clustering.yaml, etc.)
tests/             — ~500+ tests (gates, constitution, ml_tools_schema, etc.)
```

---

## 10. Quick Commands

```bash
# Fast test suite
pytest -q -m "not slow"           # ~145s
pytest -n auto -m "not slow"      # ~74s parallel

# Gates
pytest -q tests/test_constitution_gates.py

# Schema validator
uv run python scripts/render_matrix.py
pytest -q tests/test_ml_tools_schema.py

# History
git log --oneline -20
```
