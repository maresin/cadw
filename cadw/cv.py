"""Cross-validation for out-of-core pipeline (v0.9.3a).

KFold fold assignment is **O(batch) state** in the default mode — no
O(N) arrays, no MemoryGuard violations:
  - shuffle=False: fold_id = row_id % k (per batch).
  - shuffle=True:  keyed PRNG splitmix64(row_id, seed) % k (per batch).
    Deterministic per row_id; split-quality (fold sizes ~binomial,
    mean n/k, per-fold variance O(sqrt(n/k))).
  - materialize=True (opt-in): old O(N) fold_id array with
    MemoryGuard.check_state(20·N). Exact-balanced shuffle for small N
    or when exact fold sizes matter.

TimeSeriesSplit: sort by time_col once, then positional fold slices
                 (no future leakage).

§13.4/173: pre-v0.9.3a docstring claimed "O(N) int8 fold_id" — actual
code was int32 fold_id + int64 arange/permutation temporaries
(12-20·N bytes) with NO MemoryGuard check at all. Guaranteed OOM
for N ≫ RAM — the exact scenario CADW exists for.
"""
from __future__ import annotations

from typing import Any

from typing import Iterator, Sequence

import numpy as np
import pyarrow as pa

from cadw.dataset import Dataset
from cadw.dataframe import CadwDataFrame


# splitmix64 constants (deterministic avalanche, K1 pattern from
# shuffle.py; here for fold-id derivation).
_GOLDEN = np.uint64(0x9E3779B97F4A7C15)
_M1 = np.uint64(0xBF58476D1CE4E5B9)
_M2 = np.uint64(0x94D049BB133111EB)
_DEFAULT_SEED = 42  # deterministic default for out-of-core reproducibility


def _fold_ids_from_row_ids(
    row_ids: np.ndarray, k: int, seed: int,
) -> np.ndarray:
    """Keyed splitmix64 hash of row_ids modulo k. Vectorized, uint64 math."""
    h = row_ids.astype(np.uint64) * _GOLDEN + np.uint64(seed)
    h = (h ^ (h >> np.uint64(30))) * _M1
    h = (h ^ (h >> np.uint64(27))) * _M2
    h = h ^ (h >> np.uint64(31))
    return (h % np.uint64(k)).astype(np.int32)




# ============ v0.9.23h: stratify + group fold helpers ============


def _stratified_fold_ids(
    row_ids: np.ndarray,
    batch: pa.RecordBatch,
    stratify_col: str,
    k: int,
    seed: int,
) -> np.ndarray:
    """Keyed-PRNG fold_ids stratified by `stratify_col`.

    fold_id = splitmix64(row_id * GOLDEN + hash(y, seed)) % k.

    Same (y, row_id) -> same fold. Different y values -> independent
    PRNG streams (uniform fold distribution per stratum, binomial
    sizes — same design as KFold(shuffle=True) v0.9.3a; NOT exact-
    balanced per stratum).

    Null in y -> own stratum (compute_hashes maps nulls to fixed
    sentinel; row_id mixing spreads them across folds — matches
    groupby dropna=False semantics).
    """
    from cadw.ops.shuffle import compute_hashes

    y_hashes = compute_hashes(
        batch, [stratify_col], seed=seed,
    ).to_numpy(zero_copy_only=False).astype(np.uint64, copy=False)
    h = row_ids.astype(np.uint64) * _GOLDEN + y_hashes
    h = (h ^ (h >> np.uint64(30))) * _M1
    h = (h ^ (h >> np.uint64(27))) * _M2
    h = h ^ (h >> np.uint64(31))
    return (h % np.uint64(k)).astype(np.int32)


def _group_fold_ids(
    batch: pa.RecordBatch,
    group_col: str,
    k: int,
    seed: int,
) -> np.ndarray:
    """Group-respecting fold_ids: same group -> same fold.

    fold_id = splitmix64(hash(group_key, seed)) % k.

    All rows of a group in same fold (single C++ hash pass per batch,
    then splitmix64 avalanche for uniform assignment). Fold sizes
    unbalanced by group sizes — correct by contract.
    """
    from cadw.ops.shuffle import compute_hashes

    g_hashes = compute_hashes(
        batch, [group_col], seed=seed,
    ).to_numpy(zero_copy_only=False).astype(np.uint64, copy=False)
    h = g_hashes
    h = (h ^ (h >> np.uint64(30))) * _M1
    h = (h ^ (h >> np.uint64(27))) * _M2
    h = h ^ (h >> np.uint64(31))
    return (h % np.uint64(k)).astype(np.int32)

def _attach_column(
    df: CadwDataFrame, name: str, arrow_array: pa.Array,
) -> CadwDataFrame:
    """Materialize df's filtered view + attach Arrow array as column.

    Caller ensures len(arrow_array) == df.count() over filtered view.
    Errors if iterated rows != len(arrow_array).

    v0.9.2e-fix1 (§13.4/169): ALL output fields forced nullable=True.
    `Dataset.from_batches` reconstructs per-column singleton via
    `pa.RecordBatch.from_arrays([col], names=[field_name])` — always
    nullable=True. If out_schema has nullable=False for ANY field,
    writer target `pa.schema([field])` (nullable=False) mismatches
    singleton's (nullable=True) → ArrowInvalid. Convention: nullable
    =True everywhere.
    """
    base_cols = list(df._columns)
    out_fields = [
        pa.field(c, df._dataset.schema.field(c).type, nullable=True)
        for c in base_cols
    ]
    out_fields.append(pa.field(name, arrow_array.type, nullable=True))
    out_schema = pa.schema(out_fields)

    expected_n = len(arrow_array)

    def gen():
        off = 0
        for b in df._iter_filtered_batches():
            n_b = b.num_rows
            if off + n_b > expected_n:
                raise RuntimeError(
                    f"_attach_column: iterated rows exceed array length "
                    f"({off + n_b} > {expected_n})"
                )
            col = arrow_array.slice(off, n_b)
            off += n_b
            arrays = [b.column(c) for c in base_cols] + [col]
            yield pa.RecordBatch.from_arrays(arrays, schema=out_schema)
        if off != expected_n:
            raise RuntimeError(
                f"_attach_column: iterated {off} rows != "
                f"array length {expected_n}"
            )

    new_ds = Dataset.from_batches(out_schema, gen(), df._new_dataset_dir())
    return CadwDataFrame(
        new_ds,
        memory_guard=df._memory_guard,
        spill_dir=df._spill_dir,
    )


def _attach_column_with_fn(
    df: CadwDataFrame, name: str, out_type: pa.DataType,
    fn,
) -> CadwDataFrame:
    """Streaming per-batch column attach (v0.9.3a, P-CV1).

    `fn(offset, n) -> pa.Array[n]` is called per batch with the running
    row offset. Memory = O(batch), independent of N. No O(N) array.

    All output fields nullable=True (§13.4/169).
    """
    base_cols = list(df._columns)
    out_fields = [
        pa.field(c, df._dataset.schema.field(c).type, nullable=True)
        for c in base_cols
    ]
    out_fields.append(pa.field(name, out_type, nullable=True))
    out_schema = pa.schema(out_fields)

    def gen():
        offset = 0
        for b in df._iter_filtered_batches():
            n_b = b.num_rows
            # v0.9.23h: pass batch (not just n_b) for stratify
            # (needs y column per batch). Callers that only use
            # offset/n can call b.num_rows themselves.
            col = fn(offset, b)
            if len(col) != n_b:
                raise RuntimeError(
                    f"_attach_column_with_fn: fn returned {len(col)} "
                    f"rows, expected {n_b} (batch at offset {offset})"
                )
            offset += n_b
            arrays = [b.column(c) for c in base_cols] + [col]
            yield pa.RecordBatch.from_arrays(arrays, schema=out_schema)

    new_ds = Dataset.from_batches(out_schema, gen(), df._new_dataset_dir())
    return CadwDataFrame(
        new_ds,
        memory_guard=df._memory_guard,
        spill_dir=df._spill_dir,
    )


class KFold:
    """K-fold cross-validator for CadwDataFrame (out-of-core).

    Default (shuffle=False): fold_id = row_id % k, computed per batch.
    O(batch) state, no O(N) arrays.

    shuffle=True (default mode, O(1) state): keyed PRNG
    splitmix64(row_id, seed) % k. Deterministic per row_id (same seed →
    same split). Fold sizes ~binomial, mean n/k, per-fold variance
    O(sqrt(n/k)) — split-quality, sufficient for CV.

    materialize=True (opt-in, O(N) RAM): old behavior — exact-balanced
    shuffle via rng.permutation(n). Requires MemoryGuard headroom
    (check_state(20·N) applied; raises MemoryLimitExceeded if budget
    insufficient). Use only when N is small or exact fold sizes matter.

    random_state=None (default) → seed=42 (deterministic reproducibility
    — same split across runs, machines, storage layouts).

    Row order within each fold is preserved (filters don't reorder).
    """

    __slots__ = ("n_splits", "shuffle", "random_state", "materialize",
                 "stratify_by")

    def __init__(
        self,
        n_splits: int,
        *,
        shuffle: bool = False,
        random_state: int | None = None,
        materialize: bool = False,
        stratify_by: str | None = None,
    ) -> None:
        if not isinstance(n_splits, int) or n_splits < 1:
            raise ValueError(f"n_splits must be int >= 1; got {n_splits!r}")
        if not isinstance(shuffle, bool):
            raise TypeError(
                f"shuffle must be bool; got {type(shuffle).__name__}"
            )
        if not isinstance(materialize, bool):
            raise TypeError(
                f"materialize must be bool; got "
                f"{type(materialize).__name__}"
            )
        self.n_splits = n_splits
        self.shuffle = shuffle
        self.random_state = random_state
        self.materialize = materialize
        if stratify_by is not None and not isinstance(stratify_by, str):
            raise TypeError(
                f"KFold: stratify_by must be str | None; "
                f"got {type(stratify_by).__name__}"
            )
        self.stratify_by = stratify_by

    def split(
        self, df: CadwDataFrame,
    ) -> Iterator[tuple[int, CadwDataFrame, CadwDataFrame]]:
        """Yield (fold_i, train_df, test_df) for each fold.

        Yields lazy CadwDataFrame views (fold filter via PredicateFilter).
        """
        n = df.count()
        if self.n_splits > n:
            raise ValueError(
                f"KFold: n_splits={self.n_splits} > n={n}"
            )

        # v0.9.23h: stratify_by dispatch. Streaming only; exact-
        # balanced + stratify (materialize=True) deferred.
        if self.stratify_by is not None:
            if self.materialize:
                raise NotImplementedError(
                    "KFold: materialize=True + stratify_by is "
                    "not supported (exact-balanced per stratum "
                    "requires full y in memory; v0.9.23h uses "
                    "streaming keyed-PRNG stratify instead). "
                    "Use materialize=False + stratify_by, or "
                    "materialize=True without stratify_by."
                )
            if self.stratify_by not in df.columns:
                raise KeyError(
                    f"KFold: stratify_by column "
                    f"{self.stratify_by!r} not in {df.columns}"
                )
            k = self.n_splits
            seed = (_DEFAULT_SEED if self.random_state is None
                    else int(self.random_state))
            strat_col = self.stratify_by
            def _fn(offset: int, b: pa.RecordBatch) -> pa.Array:
                n_b = b.num_rows
                row_ids = np.arange(offset, offset + n_b,
                                    dtype=np.uint64)
                ids = _stratified_fold_ids(
                    row_ids, b, strat_col, k, seed,
                )
                return pa.array(ids, type=pa.int32())
            augmented = _attach_column_with_fn(
                df, "__fold", pa.int32(), _fn,
            )
            base_cols = list(df.columns)
            for i in range(self.n_splits):
                train = augmented[augmented["__fold"] != i][base_cols]
                test = augmented[augmented["__fold"] == i][base_cols]
                yield i, train, test
            return

        if self.materialize:
            # Opt-in exact-balanced shuffle. O(N) state, guarded.
            # Peak: int32 fold_id (4·N) + int64 arange (8·N) + for
            # shuffle=True rng.permutation (8·N) + np.arange temp (8·N).
            # Worst case (shuffle=True): ~20·N bytes transient. Use 20·N
            # as safe upper bound for check_state.
            df._memory_guard.check_state(
                20 * n, name="KFold.materialize",
            )
            if self.shuffle:
                seed = (_DEFAULT_SEED if self.random_state is None
                        else int(self.random_state))
                rng = np.random.default_rng(seed)
                perm = rng.permutation(n)
                fold_id = np.empty(n, dtype=np.int32)
                fold_id[perm] = np.arange(n) % self.n_splits
            else:
                fold_id = (np.arange(n) % self.n_splits).astype(np.int32)
            fold_arr = pa.array(fold_id, type=pa.int32())
            augmented = _attach_column(df, "__fold", fold_arr)
        else:
            # O(batch) state; per-batch fold_id.
            if self.shuffle:
                seed = (_DEFAULT_SEED if self.random_state is None
                        else int(self.random_state))
                k = self.n_splits
                def _fn(offset: int, b: pa.RecordBatch) -> pa.Array:
                    n_b = b.num_rows
                    row_ids = np.arange(offset, offset + n_b,
                                        dtype=np.uint64)
                    ids = _fold_ids_from_row_ids(row_ids, k, seed)
                    return pa.array(ids, type=pa.int32())
            else:
                k = self.n_splits
                def _fn(offset: int, b: pa.RecordBatch) -> pa.Array:
                    n_b = b.num_rows
                    ids = (np.arange(offset, offset + n_b) % k).astype(
                        np.int32)
                    return pa.array(ids, type=pa.int32())
            augmented = _attach_column_with_fn(
                df, "__fold", pa.int32(), _fn,
            )

        base_cols = list(df.columns)
        for i in range(self.n_splits):
            train = augmented[augmented["__fold"] != i][base_cols]
            test = augmented[augmented["__fold"] == i][base_cols]
            yield i, train, test


class TimeSeriesSplit:
    """Time-series cross-validator supporting expanding/sliding windows, gap, and panel group_col."""

    __slots__ = ("n_splits", "time_col", "max_train_size", "gap", "group_col")

    def __init__(
        self,
        n_splits: int,
        time_col: str,
        *,
        max_train_size: int | None = None,
        gap: int = 0,
        group_col: str | None = None,
    ) -> None:
        if not isinstance(n_splits, int) or n_splits < 1:
            raise ValueError(f"n_splits must be int >= 1; got {n_splits!r}")
        if not isinstance(time_col, str) or not time_col:
            raise ValueError(f"time_col must be non-empty str; got {time_col!r}")
        if max_train_size is not None and int(max_train_size) < 1:
            raise ValueError(f"max_train_size must be >= 1; got {max_train_size!r}")
        if int(gap) < 0:
            raise ValueError(f"gap must be >= 0; got {gap!r}")
        self.n_splits = n_splits
        self.time_col = time_col
        self.max_train_size = int(max_train_size) if max_train_size is not None else None
        self.gap = int(gap)
        self.group_col = group_col

    def split(
        self, df: CadwDataFrame,
    ) -> Iterator[tuple[int, CadwDataFrame, CadwDataFrame]]:
        n = df.count()
        if n < self.n_splits + 1 + self.gap:
            raise ValueError(
                f"TimeSeriesSplit: n={n} too small for n_splits={self.n_splits}, gap={self.gap}"
            )
        if self.time_col not in df.columns:
            raise KeyError(f"TimeSeriesSplit: time_col {self.time_col!r} not in {df.columns}")

        if self.group_col is None:
            sorted_df = df.sort_values(self.time_col, ascending=True)
            fs = (n - self.gap) // (self.n_splits + 1)
            if fs < 1:
                raise ValueError(f"TimeSeriesSplit: fold size < 1 (n={n}, n_splits={self.n_splits}, gap={self.gap})")

            for i in range(self.n_splits):
                train_end = fs * (i + 1)
                train_start = max(0, train_end - self.max_train_size) if self.max_train_size is not None else 0
                test_start = train_end + self.gap
                test_end = (fs * (i + 2) + self.gap) if i < self.n_splits - 1 else n
                if test_start >= test_end:
                    continue
                train = sorted_df.iloc[train_start:train_end]
                test = sorted_df.iloc[test_start:test_end]
                assert isinstance(train, CadwDataFrame) and isinstance(test, CadwDataFrame)
                yield i, train, test
            return

        # Panel time-series path: sort by (group_col, time_col) and compute per-group relative rank
        if self.group_col not in df.columns:
            raise KeyError(f"TimeSeriesSplit: group_col {self.group_col!r} not in {df.columns}")
        sorted_df = df.sort_values([self.group_col, self.time_col], ascending=True)

        # Count rows per group via groupby
        cnt_df = sorted_df.groupby(self.group_col).agg(self.time_col, "count")
        cnt_tbl = pa.Table.from_batches(list(cnt_df._iter_filtered_batches()))
        gcol = str(self.group_col)
        g_col_out = cnt_tbl.column(gcol).to_pylist()
        c_col_out = cnt_tbl.column(cnt_tbl.column_names[-1]).to_pylist()
        group_counts = {g: int(c) for g, c in zip(g_col_out, c_col_out) if c is not None}

        # Attach 0-based per-group positional index via stateful batch generator
        pos_state: dict[Any, int] = {}

        def _pos_fn(_offset: int, batch: pa.RecordBatch) -> pa.Array:
            g_vals = batch.column(gcol).to_pylist()
            out = np.empty(len(g_vals), dtype=np.int64)
            for idx, gv in enumerate(g_vals):
                cur = pos_state.get(gv, 0)
                out[idx] = cur
                pos_state[gv] = cur + 1
            return pa.array(out, type=pa.int64())

        indexed_df = _attach_column_with_fn(sorted_df, "__ts_pos__", pa.int64(), _pos_fn)
        min_g = min(group_counts.values()) if group_counts else 0
        fs = (min_g - self.gap) // (self.n_splits + 1)
        if fs < 1:
            raise ValueError(f"TimeSeriesSplit(group_col): shortest series has {min_g} rows, too short")

        for i in range(self.n_splits):
            train_end = fs * (i + 1)
            train_start = max(0, train_end - self.max_train_size) if self.max_train_size is not None else 0
            test_start = train_end + self.gap
            test_end = (fs * (i + 2) + self.gap) if i < self.n_splits - 1 else min_g
            train = indexed_df[
                (indexed_df["__ts_pos__"] >= train_start) & (indexed_df["__ts_pos__"] < train_end)
            ].drop("__ts_pos__")
            test = indexed_df[
                (indexed_df["__ts_pos__"] >= test_start) & (indexed_df["__ts_pos__"] < test_end)
            ].drop("__ts_pos__")
            yield i, train, test





class GroupKFold:
    """Group-respecting K-fold cross-validator.

    v0.9.23h (AUDIT_FULL_v0922 item 7.A.9). All rows of the same group
    land in the same fold (no group split across train/test — prevents
    leakage when group = subject/site/user).

    Deterministic (random_state=None -> seed=42). Streaming O(batch):
    fold_id = splitmix64(hash(group_key, seed)) % k per batch — no
    O(N) arrays.

    Fold sizes are UNBALANCED by construction (whole groups per fold).
    If exact balance matters, GroupKFold is not the right tool —
    use KFold + manual group-aware split.

    Null in group_col -> ValueError (group identity requires non-null;
    nulls do not form a "group" in a meaningful sense). dropna first.
    """

    __slots__ = ("n_splits", "group_col", "random_state")

    def __init__(
        self,
        n_splits: int,
        group_col: str,
        *,
        random_state: int | None = None,
    ) -> None:
        if not isinstance(n_splits, int) or n_splits < 1:
            raise ValueError(
                f"GroupKFold: n_splits must be int >= 1; got {n_splits!r}"
            )
        if not isinstance(group_col, str) or not group_col:
            raise ValueError(
                f"GroupKFold: group_col must be non-empty str; "
                f"got {group_col!r}"
            )
        self.n_splits = n_splits
        self.group_col = group_col
        self.random_state = random_state

    def split(
        self, df: CadwDataFrame,
    ) -> Iterator[tuple[int, CadwDataFrame, CadwDataFrame]]:
        """Yield (fold_i, train_df, test_df) per fold. Groups preserved."""
        if self.group_col not in df.columns:
            raise KeyError(
                f"GroupKFold: group_col {self.group_col!r} not in "
                f"{df.columns}"
            )

        # Pre-check: group_col has no nulls (fail before iteration).
        # v0.9.23h-fix1: _iter_filtered_batches() has no `columns`
        # kwarg -> iterate all, select group_col per batch.
        for b in df._iter_filtered_batches():
            if b.column(self.group_col).null_count > 0:
                raise ValueError(
                    f"GroupKFold: group_col {self.group_col!r} has "
                    f"nulls; groups must be non-null. Drop nulls "
                    f"before split (df[df['{self.group_col}'].notnull()])."
                )

        n = df.count()
        if self.n_splits > n:
            raise ValueError(
                f"GroupKFold: n_splits={self.n_splits} > n={n}"
            )

        seed = (_DEFAULT_SEED if self.random_state is None
                else int(self.random_state))
        k = self.n_splits
        group_col = self.group_col

        def _fn(offset: int, b: pa.RecordBatch) -> pa.Array:
            ids = _group_fold_ids(b, group_col, k, seed)
            return pa.array(ids, type=pa.int32())

        augmented = _attach_column_with_fn(
            df, "__fold", pa.int32(), _fn,
        )
        base_cols = list(df.columns)
        for i in range(self.n_splits):
            train = augmented[augmented["__fold"] != i][base_cols]
            test = augmented[augmented["__fold"] == i][base_cols]
            yield i, train, test

def cv_score(
    df: CadwDataFrame,
    cv,
    model_factory,
    *,
    X_cols: Sequence[str],
    y_col: str,
    metrics: Sequence[str] | str,
    pred_col: str | None = None,
    **metric_kwargs,
) -> dict:
    """Cross-validate a model over folds.

    Args:
        df: CadwDataFrame with features and target.
        cv: KFold | TimeSeriesSplit (or any object with .split(df)
            yielding (fold_i, train_df, test_df)).
        model_factory: callable() → fresh model. Model must implement
            ``fit(df, target=y_col)`` and ``predict(df) -> CadwDataFrame``
            (with prediction column named ``{target_col}_pred`` —
            ModelStep convention).
        X_cols: feature columns (used by model internally; passed to
            metrics? No — only y_col matters for metrics). Reserved.
        y_col: target column.
        metrics: list[str] | str — for CadwDataFrame.metrics().
        pred_col: prediction column name in predict output. None →
            f"{y_col}_pred".
        **metric_kwargs: passed to preds.metrics() (e.g., classes,
            average, pos_label, y_proba).

    Returns:
        dict:
            fold_scores: list[{metric: value}, ...]
            mean: {metric: nanmean}
            std:  {metric: nanstd}
    """
    if isinstance(metrics, str):
        metrics = [metrics]
    metrics = list(metrics)
    if not metrics:
        raise ValueError("cv_score: metrics list is empty")
    if pred_col is None:
        pred_col = f"{y_col}_pred"

    fold_scores: list[dict] = []
    for fold_i, train, test in cv.split(df):
        tr_schema = getattr(getattr(train, "_dataset", None), "schema", None)
        tr_names = list(tr_schema.names) if tr_schema is not None else []
        if "__fold" in tr_names:
            train = train.select([c for c in tr_names if c != "__fold"])
        te_schema = getattr(getattr(test, "_dataset", None), "schema", None)
        te_names = list(te_schema.names) if te_schema is not None else []
        if "__fold" in te_names:
            test = test.select([c for c in te_names if c != "__fold"])
        model = model_factory()
        model.fit(train, target=y_col)
        preds = model.predict(test)
        # preds has all test columns + pred_col.
        score = preds.metrics(
            y_true=y_col, y_pred=pred_col, metrics=metrics,
            **metric_kwargs,
        )
        fold_scores.append(score)

    if not fold_scores:
        raise ValueError("cv_score: no folds produced scores")

    mean = {
        m: float(np.nanmean([fs[m] for fs in fold_scores]))
        for m in metrics
    }
    std = {
        m: float(np.nanstd([fs[m] for fs in fold_scores]))
        for m in metrics
    }
    return {"fold_scores": fold_scores, "mean": mean, "std": std}

def train_test_split(
    df: CadwDataFrame,
    *,
    test_size: float | int = 0.2,
    stratify_by: str | None = None,
    group_col: str | None = None,
    time_col: str | None = None,
    gap: int = 0,
    shuffle: bool = True,
    random_state: int | None = 42,
) -> tuple[CadwDataFrame, CadwDataFrame]:
    """Out-of-core train/test split supporting random, stratified, grouped, and temporal splits."""
    n = df.count()
    if n < 2:
        raise ValueError(f"train_test_split: dataset too small (n={n})")
    if int(gap) < 0:
        raise ValueError(f"train_test_split: gap must be >= 0; got {gap}")

    if isinstance(test_size, float):
        if not (0.0 < test_size < 1.0):
            raise ValueError(f"train_test_split: float test_size must be in (0, 1); got {test_size}")
        n_test = max(1, int(round(n * test_size)))
    else:
        n_test = int(test_size)
        if not (1 <= n_test < n):
            raise ValueError(f"train_test_split: int test_size must be in [1, {n - 1}]; got {n_test}")

    # 1. Temporal split (single series or panel time series by group_col)
    if time_col is not None:
        if time_col not in df.columns:
            raise KeyError(f"train_test_split: time_col {time_col!r} not in {df.columns}")
        if group_col is None:
            sorted_df = df.sort_values(time_col, ascending=True)
            train_end = max(1, n - n_test - int(gap))
            test_start = train_end + int(gap)
            train_df = sorted_df.iloc[0:train_end]
            test_df = sorted_df.iloc[test_start:n]
            assert isinstance(train_df, CadwDataFrame) and isinstance(test_df, CadwDataFrame)
            return train_df, test_df

        if group_col not in df.columns:
            raise KeyError(f"train_test_split: group_col {group_col!r} not in {df.columns}")
        sorted_df = df.sort_values([group_col, time_col], ascending=True)
        cnt_df = sorted_df.groupby(group_col).agg(time_col, "count")
        cnt_tbl = pa.Table.from_batches(list(cnt_df._iter_filtered_batches()))
        group_counts = {
            g: int(c)
            for g, c in zip(
                cnt_tbl.column(group_col).to_pylist(),
                cnt_tbl.column(cnt_tbl.column_names[-1]).to_pylist(),
            )
            if c is not None
        }
        pos_state: dict[Any, int] = {}

        def _is_test_panel(_offset: int, batch: pa.RecordBatch) -> pa.Array:
            g_vals = batch.column(group_col).to_pylist()
            flags = np.zeros(len(g_vals), dtype=np.int8)
            for idx, gv in enumerate(g_vals):
                pos = pos_state.get(gv, 0)
                pos_state[gv] = pos + 1
                g_len = group_counts[gv]
                g_test = max(1, int(round(g_len * float(test_size)))) if isinstance(test_size, float) else min(g_len - 1, int(test_size))
                g_train_end = max(1, g_len - g_test - int(gap))
                if pos >= g_train_end + int(gap):
                    flags[idx] = 1
                elif pos >= g_train_end:
                    flags[idx] = -1  # gap row excluded from both
            return pa.array(flags, type=pa.int8())

        tagged = _attach_column_with_fn(sorted_df, "__split_flag__", pa.int8(), _is_test_panel)
        return (
            tagged[tagged["__split_flag__"] == 0].drop("__split_flag__"),
            tagged[tagged["__split_flag__"] == 1].drop("__split_flag__"),
        )

    # 2. Group-aware split
    if group_col is not None:
        n_splits_eq = max(2, int(round(n / n_test)))
        gkf = GroupKFold(n_splits=n_splits_eq, group_col=group_col, random_state=random_state)
        _, tr, te = next(gkf.split(df))
        return tr, te

    # 3. Stratified split
    if stratify_by is not None:
        n_splits_eq = max(2, int(round(n / n_test)))
        skf = KFold(n_splits=n_splits_eq, shuffle=shuffle, stratify_by=stratify_by, random_state=random_state)
        _, tr, te = next(skf.split(df))
        return tr, te

    # 4. Sequential or deterministic hashed O(batch) split
    if not shuffle:
        train_end = n - n_test
        tr = df.iloc[0:train_end]
        te = df.iloc[train_end:n]
        assert isinstance(tr, CadwDataFrame) and isinstance(te, CadwDataFrame)
        return tr, te

    seed = int(random_state) if random_state is not None else 42
    thresh = int(round((n_test / n) * 10_000))
    row_offset = 0

    def _hash_flag(_offset: int, batch: pa.RecordBatch) -> pa.Array:
        nonlocal row_offset
        m = batch.num_rows
        rids = np.arange(row_offset, row_offset + m, dtype=np.uint64)
        row_offset += m
        x = rids ^ np.uint64(seed & 0xFFFFFFFFFFFFFFFF)
        x ^= x >> np.uint64(30)
        x *= np.uint64(0xBF58476D1CE4E5B9)
        x ^= x >> np.uint64(27)
        x *= np.uint64(0x94D049BB133111EB)
        x ^= x >> np.uint64(31)
        is_test = ((x % np.uint64(10_000)) < np.uint64(thresh)).astype(np.int8)
        return pa.array(is_test, type=pa.int8())

    tagged = _attach_column_with_fn(df, "__split_flag__", pa.int8(), _hash_flag)
    return (
        tagged[tagged["__split_flag__"] == 0].drop("__split_flag__"),
        tagged[tagged["__split_flag__"] == 1].drop("__split_flag__"),
    )
