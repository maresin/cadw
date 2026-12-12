# CADW Roadmap

Last updated: 2026-12-12 (at v0.9.276 — Phases 1–4 Completed).

## Current State: v0.9.274 — Core OOC Architecture Complete

All foundational phases from `docs/roadmap_research/consolidated_roadmap.md` (Phases A–E, G) and all 25 items in `docs/ALGORITHM_BACKLOG.md` + all 6 OOC/`ReduceOp` items in `docs/BUG_BACKLOG.md` are **completed and verified**:

- **Storage & Zero-I/O Column Operations (`v0.9.271`–`v0.9.274`):**
  - Column-per-file Arrow IPC `Dataset` with hardlink reuse for unchanged columns (`_append_columns_via_add_column`, `_modify_columns_via_partial_rewrite`) across `apply_transform`, `fillna`, `ffill`, `cumsum`, `cumprod`, `cummax`, `cummin`, `rank`, `rolling`, `expanding`, and `ewm`.
- **Unified `Model(Step)` & `Pipeline` Architecture:**
  - 142 verified model cards across 14 active families (`cadw/_family_imports.py` 100% synced with `docs/ml_tools/[A-W]_*.yaml`).
  - All 15 time-series forecasters and `CADWBoost` (`CADWBoost`, `CADWBoostRegressor`, `CADWBoostClassifier`, `CADWBoostMulticlass`, `CADWBoostNGBoost`) migrated to `Model(Step)` with JSON `to_dict`/`from_dict` serialization and `MemoryGuard` bounds.
- **Static Typing & Code Hygiene:**
  - `0 errors, 0 warnings` across the entire `cadw/` package under `pyright`/`basedpyright`; shared helpers consolidated in `cadw/ml/_common.py` and `cadw/ts/_series.py`.

---

## Next Development Phases (v0.9.275+)

### Phase 1 — Diverse Out-of-Core Ensembles Across Every ML Domain
- **Goal:** Ensure every ML domain (classification, regression, time series, anomaly detection, clustering, learning-to-rank, survival analysis, causal uplift) has a first-class out-of-core ensemble combining **heterogeneous model families** (different inductive biases) within strict RAM budgets on weak hardware.
- **Design:**
  - Sequential fold-by-fold training (releasing each base model's state or spilling to disk after fold prediction).
  - Disk-backed out-of-fold prediction matrix `(N, M)` stored via `SpillDir` (`np.memmap`) instead of RAM.
  - Meta-learner fit (`Ridge` / `LogisticRegression` / rank averaging / probability calibration) over the spilled OOF matrix.

### Phase 2 — Lightweight External & CPU-Neural Adapters (`cadw.adapters`)
- **Goal:** Keep core dependencies minimal (`pyarrow` + `numpy`/`scipy`), while enabling optional external estimators or pre-trained CPU neural networks when hardware/environment allows.
- **Design:**
  - `CallableModelAdapter(Step)`: wraps any external `fit(X, y)` / `predict(X)` estimator (e.g., CatBoost, LightGBM, PyTorch wrapper) in batched streaming execution under `MemoryGuard`.
  - `ONNXPredictor(Step)`: batched CPU inference for compact pre-trained neural nets (tabular MLPs, embeddings, 1D-CNN/N-BEATS) when optional `onnxruntime` is installed.

### Phase 3 — Pipeline Memory Profiler (`pipe.explain_memory(df)`)
- **Goal:** Pre-flight memory planning before running `fit()` on low-RAM machines.
- **Design:**
  - Combine `ram_formula` from `docs/ml_tools/*.yaml` with step `estimate_state_bytes()` and dataset schema/row count.
  - Report per-stage peak RAM, spill points, bottleneck step, and recommended `batch_size` / `max_memory_mb`.

### Phase 4 — Pandas-Like DataFrame API Expansion (Zero-I/O)
- **Goal:** Close remaining high-value pandas ergonomics using `_append_columns_via_add_column` and `_modify_columns_via_partial_rewrite`:
  - `df.assign(...)` (streaming expressions / column assignments with hardlink reuse).
  - `df.clip(lower, upper)`, `df.replace(...)`, `df.astype(...)` via partial column rewrite.
  - `df.groupby(...).shift(...)` and `df.groupby(...).diff(...)`.
