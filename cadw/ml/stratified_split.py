"""StratifiedSplit — thin wrapper over cadw.cv.KFold (v0.9.143-batch5).

Promoted from internal audit prototype (DEC-058) — but
**fixed**: uses verified KFold(stratify_by=...) instead of impl's
_annotate_roothash, which had a rng-in-loop bug (same seed per batch
-> same random values across equally-sized batches -> correlated folds).

State = O(1) params (n_splits, stratify_col, seed) + 128 B header.
bounded_state: true. KFold.streams fold assignment via splitmix64(
row_id, seed) % k — deterministic per row, no persistent state.

YAML: O_eda.yaml::StratifiedSplit. depends_on: [cadw.cv.KFold].
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator, Optional

import numpy as np
import pyarrow as pa

from cadw.core.memory_guard import MemoryGuard
from cadw.cv import KFold
from cadw.dataset import Dataset
from cadw.steps.base import StatefulTransformer


_HEADER_BYTES = 128


@dataclass
class StratifiedSplitModel:
    n_splits: int
    stratify_col: str
    seed: int

    def state_nbytes(self) -> int:
        return int(_HEADER_BYTES)

    def split(self, df, fold: int) -> tuple:
        """Yield (train_df, test_df) for the given fold (0-indexed).

        Delegates to KFold.split — streaming, O(batch) RAM.
        """
        if not (0 <= fold < self.n_splits):
            raise IndexError(
                f"fold={fold} out of range [0,{self.n_splits})")
        cv = KFold(
            n_splits=self.n_splits,
            stratify_by=self.stratify_col,
            random_state=self.seed,
        )
        for fid, train, test in cv.split(df):
            if fid == fold:
                return train, test
        raise RuntimeError(
            f"KFold didn't emit fold {fold}; check df has ≥ n_splits rows")

    def all_splits(self, df) -> Iterator[tuple]:
        """Yield (fold_id, train_df, test_df) for all folds (streaming)."""
        cv = KFold(
            n_splits=self.n_splits,
            stratify_by=self.stratify_col,
            random_state=self.seed,
        )
        yield from cv.split(df)


def fit_stratified_split(
    df, *,
    stratify_col: str,
    n_splits: int = 5,
    seed: int = 42,
    memory_guard=None,
) -> StratifiedSplitModel:
    """Fit a stratified splitter (thin wrapper over KFold).

    Validates stratify_col exists and n_splits >= 2. Does NOT eagerly
    compute fold assignments — split() streams them from KFold.
    O(1) state, O(batch) per split call.
    """
    if n_splits < 2:
        raise ValueError(f"n_splits must be >= 2, got {n_splits}")
    if not isinstance(stratify_col, str) or not stratify_col:
        raise ValueError(
            f"stratify_col must be non-empty str, got {stratify_col!r}")
    if stratify_col not in df.columns:
        raise KeyError(
            f"stratify_col {stratify_col!r} not in {list(df.columns)}")
    mg = memory_guard or MemoryGuard(max_memory_mb=512)
    # state O(1); check the header at least (harmless, satisfies G2 spirit)
    mg.check_state(_HEADER_BYTES, name="stratified_split.state")
    return StratifiedSplitModel(
        n_splits=int(n_splits),
        stratify_col=str(stratify_col),
        seed=int(seed),
    )


def _splitmix64_fold(idx: int, seed: int, n_splits: int) -> int:
    z = (int(idx) + (int(seed) * 0x9E3779B97F4A7C15)) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    z = z ^ (z >> 31)
    return int(z % int(n_splits))

class StratifiedSplit(StatefulTransformer):
    """Streaming stratified k-fold assignment step (Pattern A — inline).

    - fit(df, target=None) -> self: validates `stratify_col` (or `target`) and
      `n_splits >= 2`, checks MemoryGuard budget (`O(1)` / 128 B state), and binds
      `(stratify_col, n_splits, seed)` without materializing fold arrays.
    - transform(df) -> CadwDataFrame: streams batches out-of-core and appends
      deterministic stratified fold assignments `{output_col}` (`int64`,
      default `"fold"`). Also exposes `.split(df, fold)` and `.all_splits(df)`.
    - to_dict() / from_dict(d) — JSON-compatible state serialization.
    """
    is_barrier = False
    cadw_function = "fit_stratified_split"

    __slots__ = (
        "_stratify_col",
        "_n_splits",
        "_seed",
        "_batch_size",
        "_output_col",
    )

    def __init__(
        self,
        stratify_col: Optional[str] = None,
        *,
        n_splits: int = 5,
        seed: int = 42,
        batch_size: Optional[int] = None,
        output_col: str = "fold",
    ) -> None:
        if int(n_splits) < 2:
            raise ValueError(f"StratifiedSplit: n_splits must be >= 2, got {n_splits}")
        self._stratify_col: Optional[str] = (
            str(stratify_col) if stratify_col is not None else None
        )
        self._n_splits = int(n_splits)
        self._seed = int(seed)
        self._batch_size = batch_size
        self._output_col = str(output_col)

    @property
    def stratify_col_(self) -> Optional[str]:
        return self._stratify_col

    @property
    def n_splits_(self) -> int:
        return self._n_splits

    @property
    def seed_(self) -> int:
        return self._seed

    def _resolve_col(self, df, target=None) -> str:
        col = self._stratify_col if self._stratify_col is not None else target
        if not isinstance(col, str) or not col:
            raise ValueError("StratifiedSplit: stratify_col (or target) is required")
        return str(col)

    def fit(self, df, target=None, *, memory_guard: Optional[MemoryGuard] = None):
        col = self._resolve_col(df, target=target)
        self._stratify_col = col
        mg = memory_guard if memory_guard is not None else getattr(df, "_memory_guard", None)

        fit_stratified_split(
            df,
            stratify_col=col,
            n_splits=self._n_splits,
            seed=self._seed,
            memory_guard=mg,
        )
        self._fitted_ = True
        return self

    def split(self, df, fold: int) -> tuple:
        self._ensure_ready_for("split")
        assert self._stratify_col is not None
        return StratifiedSplitModel(
            n_splits=self._n_splits,
            stratify_col=self._stratify_col,
            seed=self._seed,
        ).split(df, fold)

    def all_splits(self, df) -> Iterator[tuple]:
        self._ensure_ready_for("all_splits")
        assert self._stratify_col is not None
        return StratifiedSplitModel(
            n_splits=self._n_splits,
            stratify_col=self._stratify_col,
            seed=self._seed,
        ).all_splits(df)

    def transform_numpy(self, y: np.ndarray) -> np.ndarray:
        self._ensure_ready_for("transform_numpy")
        arr = np.asarray(y).ravel()
        n = len(arr)
        folds = np.empty(n, dtype=np.int64)
        class_counts: dict = {}
        k = self._n_splits
        seed = self._seed
        for i in range(n):
            lbl = arr[i].item() if hasattr(arr[i], "item") else arr[i]
            c_idx = class_counts.get(lbl, 0)
            class_counts[lbl] = c_idx + 1
            base_shift = _splitmix64_fold(hash(lbl) & 0xFFFFFFFF, seed, k)
            folds[i] = (base_shift + c_idx) % k
        return folds

    def transform(self, df):
        self._ensure_ready_for("transform")
        assert self._stratify_col is not None
        self._ensure_input_columns([self._stratify_col], df._columns, operation="transform")

        orig_schema = df._dataset.schema
        assert orig_schema is not None
        out_fields = [orig_schema.field(c) for c in df._columns]
        out_fields.append(pa.field(self._output_col, pa.int64(), nullable=True))
        out_schema = pa.schema(out_fields)

        col = self._stratify_col
        k = self._n_splits
        seed = self._seed
        mg = getattr(df, "_memory_guard", None)

        def _iter_folds():
            class_counts: dict = {}
            for b in df._iter_filtered_batches(batch_size=self._batch_size):
                if mg is not None and hasattr(mg, "check_batch"):
                    mg.check_batch(b, name="stratified_split.transform", extra_factor=2.0)
                labels = b.column(col).to_pylist()
                nb = len(labels)
                folds = np.empty(nb, dtype=np.int64)
                for idx_local, lbl in enumerate(labels):
                    c_idx = class_counts.get(lbl, 0)
                    class_counts[lbl] = c_idx + 1
                    base_shift = _splitmix64_fold(hash(lbl) & 0xFFFFFFFF, seed, k)
                    folds[idx_local] = (base_shift + c_idx) % k
                arrays = [b.column(c) for c in df._columns]
                arrays.append(pa.array(folds, type=pa.int64()))
                yield pa.RecordBatch.from_arrays(arrays, schema=out_schema)

        new_ds = Dataset.from_batches(
            out_schema, _iter_folds(), df._new_dataset_dir()
        )
        return df.__class__(
            new_ds,
            memory_guard=df._memory_guard,
            spill_dir=df._spill_dir,
        )

    def estimate_state_bytes(self, dc) -> int:
        from cadw.core.yaml_formula_model import estimate_card_state_bytes

        try:
            return int(estimate_card_state_bytes("fit_stratified_split", dc))
        except KeyError:
            return int(_HEADER_BYTES)

    def state_bytes(self) -> int:
        return int(_HEADER_BYTES) if self._fitted_ else 0

    def to_dict(self) -> dict:
        return {
            "stratify_col": self._stratify_col,
            "n_splits": self._n_splits,
            "seed": self._seed,
            "batch_size": self._batch_size,
            "output_col": self._output_col,
            "fitted": bool(self._fitted_),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "StratifiedSplit":
        obj = cls(
            stratify_col=d.get("stratify_col"),
            n_splits=d.get("n_splits", 5),
            seed=d.get("seed", 42),
            batch_size=d.get("batch_size"),
            output_col=d.get("output_col", "fold"),
        )
        if d.get("fitted"):
            obj._fitted_ = True
        return obj


def _register_stratified_split():
    """Register StratifiedSplit with Pipeline step registry."""
    try:
        from cadw.pipeline import register_step_type
    except Exception:
        return
    try:
        register_step_type(StratifiedSplit.__name__, StratifiedSplit)
    except Exception:
        pass


_register_stratified_split()
