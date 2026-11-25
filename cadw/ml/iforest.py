"""Isolation Forest (D.1.1, Phase D, v0.9.31).

Reference: Liu, Ting, Zhou. *Isolation Forest*. ICDM 2008.
DOI:10.1109/ICDM.2008.17. See sklearn.ensemble.IsolationForest (BSD)
for a reference implementation, used only for validation in tests.

Design: docs/decisions/d1_1_iforest.md.
State: O(n_trees * subsample_size) nodes, independent of N.
"""
from __future__ import annotations

import math
from typing import Optional, Sequence

import numpy as np
import pyarrow as pa

from cadw.core.memory_guard import MemoryGuard
from cadw.core.spill import SpillArray, AutoArrayResult
from cadw.dataset import Dataset
from cadw.steps.base import Model


def _harmonic(n: int) -> float:
    if n <= 0:
        return 0.0
    if n < 10:
        return float(sum(1.0 / i for i in range(1, n + 1)))
    return float(math.log(n) + 0.5772156649015329)


def _c(n: int) -> float:
    if n <= 1:
        return 0.0
    return 2.0 * _harmonic(n - 1) - 2.0 * (n - 1) / n


class _Tree:
    """Isolation tree stored as flat lists (compact state)."""
    __slots__ = ("feature", "threshold", "left", "right", "size")

    def __init__(self) -> None:
        self.feature = []
        self.threshold = []
        self.left = []
        self.right = []
        self.size = []

    def _add(self, size: int) -> int:
        i = len(self.feature)
        self.feature.append(-1)
        self.threshold.append(0.0)
        self.left.append(-1)
        self.right.append(-1)
        self.size.append(int(size))
        return i

    def nbytes_estimate(self) -> int:
        return len(self.feature) * 40

    def build(self, X: np.ndarray, depth: int, max_depth: int, rng) -> int:
        n, d = X.shape
        idx = self._add(n)
        if n <= 1 or depth >= max_depth or d == 0:
            return idx
        f = -1; cmin = cmax = 0.0
        for _ in range(5):
            f = int(rng.randint(0, d))
            col = X[:, f]
            cmin = float(col.min()); cmax = float(col.max())
            if cmax > cmin:
                break
        else:
            return idx
        thr = float(rng.uniform(cmin, cmax))
        mask = X[:, f] < thr
        if mask.all() or not mask.any():
            return idx
        self.feature[idx] = f
        self.threshold[idx] = thr
        li = self.build(X[mask], depth + 1, max_depth, rng)
        ri = self.build(X[~mask], depth + 1, max_depth, rng)
        self.left[idx] = li
        self.right[idx] = ri
        return idx

    def path_length(self, x: np.ndarray) -> float:
        node = 0; depth = 0.0
        while True:
            f = self.feature[node]
            if f < 0:
                return depth + _c(self.size[node])
            node = self.left[node] if x[f] < self.threshold[node] else self.right[node]
            depth += 1.0

    def path_length_batch(self, X: np.ndarray) -> np.ndarray:
        """Vectorized path lengths for a batch of rows.

        Traverses level-by-level: at each step, partition rows by the
        current node's split, updating a node-index array. Replaces a
        per-row Python loop (was ~220 s for 1M rows) with O(N * depth)
        vectorized NumPy ops.
        """
        n = X.shape[0]
        nodes = np.zeros(n, dtype=np.int64)
        depths = np.zeros(n, dtype=np.float64)
        active = np.ones(n, dtype=bool)
        while True:
            if not active.any():
                break
            # Look up feature/threshold for each row's current node.
            fs = np.array(self.feature, dtype=np.int64)[nodes]
            ths = np.array(self.threshold, dtype=np.float64)[nodes]
            leaves = fs < 0
            # Terminal rows: accumulate c(size[node]).
            if leaves.any():
                leaf_nodes = nodes[leaves]
                sizes = np.array(self.size, dtype=np.int64)[leaf_nodes]
                # c(n) scalar per node — compute via python but on leaves only
                cs = np.array([_c(int(s)) for s in sizes], dtype=np.float64)
                depths[leaves] += cs
                active &= ~leaves
            # Non-leaf rows: descend.
            if not active.any():
                break
            xv = X[np.arange(n), np.where(active, fs, 0)]
            go_left = xv < ths
            left = np.array(self.left, dtype=np.int64)[nodes]
            right = np.array(self.right, dtype=np.int64)[nodes]
            new_nodes = np.where(go_left, left, right)
            nodes = np.where(active, new_nodes, nodes)
            depths += active.astype(np.float64)
        return depths




def _path_batch(X, feature, threshold, left, right, size, c_cache):
    """Vectorized path length using pre-cached per-tree numpy arrays."""
    n = X.shape[0]
    nodes = np.zeros(n, dtype=np.int64)
    depths = np.zeros(n, dtype=np.float64)
    active = np.ones(n, dtype=bool)
    while active.any():
        fs = feature[nodes]
        ths = threshold[nodes]
        leaves = fs < 0
        if leaves.any():
            leaf_nodes = nodes[leaves]
            sizes = size[leaf_nodes]
            cs = np.array(
                [c_cache.setdefault(int(s), _c(int(s))) for s in sizes],
                dtype=np.float64,
            )
            depths[leaves] += cs
            active &= ~leaves
            if not active.any():
                break
        xv = X[np.arange(n), fs]
        go_left = xv < ths
        nodes = np.where(go_left, left[nodes], right[nodes])
        depths += active.astype(np.float64)
    return depths

class IsolationForestModel:
    """Fitted Isolation Forest. Immutable state."""

    def __init__(self, trees, feature_names, subsample_size, threshold=0.5) -> None:
        self.trees_ = list(trees)
        self.feature_names_ = list(feature_names)
        self.subsample_size_ = int(subsample_size)
        self.n_trees_ = len(self.trees_)
        self.c_norm_ = _c(self.subsample_size_)
        self.threshold_ = float(threshold)
        # v0.9.31-fix2: cache per-tree arrays as numpy once. The
        # scoring loop recreated np.array(self.feature) etc. per level —
        # dominant overhead at N=1M. Arrays never change post-fit.
        self._feature = [np.asarray(t.feature, dtype=np.int64) for t in self.trees_]
        self._threshold = [np.asarray(t.threshold, dtype=np.float64) for t in self.trees_]
        self._left = [np.asarray(t.left, dtype=np.int64) for t in self.trees_]
        self._right = [np.asarray(t.right, dtype=np.int64) for t in self.trees_]
        self._size = [np.asarray(t.size, dtype=np.int64) for t in self.trees_]

    def state_nbytes(self) -> int:
        return sum(t.nbytes_estimate() for t in self.trees_)

    def _score_matrix(self, X: np.ndarray) -> np.ndarray:
        n = X.shape[0]
        acc = np.zeros(n, dtype=np.float64)
        c_cache: dict[int, float] = {}
        for ti in range(self.n_trees_):
            acc += _path_batch(
                X, self._feature[ti], self._threshold[ti],
                self._left[ti], self._right[ti], self._size[ti], c_cache,
            )
        acc /= max(1, self.n_trees_)
        if self.c_norm_ <= 0:
            return np.full(n, 0.5, dtype=np.float64)
        return np.power(2.0, -acc / self.c_norm_)

    def score_samples(self, df, X_cols=None, memory_guard=None, *,
                      output: str = "auto", batch_size: "int | None" = None):
        """Per-batch scoring. Peak RAM O(batch) (v0.9.31-fix1).

        v0.9.95 (BREAKING): unified CadwDataFrame return.
        output= selects storage strategy only, not return type:
          "memory" → in-memory (no disk, _InMemoryDataset)
          "auto"   → in-memory if fits in budget, else disk
          "disk"   → forced disk (Arrow IPC)
        Column: ["score"].

        v0.9.92: default flipped to "auto" (was AutoArrayResult).
        v0.9.90: introduced output= with AutoArrayResult for auto/disk.
        Pre-v0.9.95 migration: CadwDataFrame.from_producer_result
        wraps any output= shape (memory/auto/disk) into CadwDataFrame.
        """
        if output not in ("memory", "auto", "disk"):
            raise ValueError(
                f"iforest.score_samples: output must be 'memory', "
                f"'auto' or 'disk'; got {output!r}"
            )
        cols = list(X_cols) if X_cols is not None else self.feature_names_
        mg = memory_guard
        if mg is None:
            try:
                mg = df._memory_guard
            except Exception:
                mg = MemoryGuard(max_memory_mb=64)

        if batch_size is None:
            row_size = mg.estimate_row_size_from_schema(df._dataset.schema)
            batch_size = mg.get_batch_rows(
                row_size_bytes=row_size,
                expansion_factor=3.0,
                state_bytes=0,
            )
        else:
            batch_size = int(batch_size)

        parts: list[np.ndarray] = []
        buf: Optional[SpillArray] = None
        if output != "memory":
            buf = SpillArray(
                guard=mg,
                width=1,
                dtype=np.float64,
                name="iforest.score",
                spill_ratio=0.0 if output == "disk" else 0.5,
            )

        for b in df._iter_filtered_batches(batch_size=batch_size):
            mg.check_batch(b, name="iforest.score", extra_factor=3.0)
            arrays = []
            for c in cols:
                arr = b.column(c)
                if not (pa.types.is_integer(arr.type) or pa.types.is_floating(arr.type)):
                    raise TypeError(
                        f"iforest: column {c!r} must be numeric; got {arr.type}"
                    )
                arrays.append(arr.cast(pa.float64(), safe=False).to_numpy(zero_copy_only=False))
            X_b = np.column_stack(arrays) if arrays else np.empty((b.num_rows, 0))
            mask = ~np.isnan(X_b).any(axis=1)
            out = np.full(X_b.shape[0], np.nan, dtype=np.float64)
            if mask.any():
                out[mask] = self._score_matrix(X_b[mask])
            if buf is None:
                parts.append(out)
            else:
                buf.write_array(out)

        if buf is None:
            raw: object = np.concatenate(parts, axis=0) if parts else np.zeros(0, dtype=np.float64)
        else:
            raw = buf.finalize()
        from cadw.dataframe import CadwDataFrame
        return CadwDataFrame.from_producer_result(
            raw, col_names=["score"], memory_guard=mg
        )

    def score_samples_numpy(self, X: np.ndarray) -> np.ndarray:
        """Compute anomaly scores directly on a 2D numpy matrix."""
        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        mask = ~np.isnan(arr).any(axis=1)
        out = np.full(len(arr), np.nan, dtype=np.float64)
        if mask.any():
            out[mask] = self._score_matrix(arr[mask])
        return out

    def predict_numpy(self, X: np.ndarray, threshold: Optional[float] = None) -> np.ndarray:
        """Predict binary outlier labels (0/1) directly on a 2D numpy matrix."""
        thr = float(threshold) if threshold is not None else self.threshold_
        scores = self.score_samples_numpy(X)
        return np.where(np.isnan(scores), 0, (scores > thr).astype(np.int64)).astype(np.int64)

    def to_dict(self) -> dict:
        return {
            "feature_names": list(self.feature_names_),
            "subsample_size": int(self.subsample_size_),
            "threshold": float(self.threshold_),
            "trees": [
                {
                    "feature": list(t.feature),
                    "threshold": list(t.threshold),
                    "left": list(t.left),
                    "right": list(t.right),
                    "size": list(t.size),
                }
                for t in self.trees_
            ],
        }

    @classmethod
    def from_dict(cls, d: dict) -> "IsolationForestModel":
        trees = []
        for td in d.get("trees", []):
            t = _Tree()
            t.feature = [int(v) for v in td["feature"]]
            t.threshold = [float(v) for v in td["threshold"]]
            t.left = [int(v) for v in td["left"]]
            t.right = [int(v) for v in td["right"]]
            t.size = [int(v) for v in td["size"]]
            trees.append(t)
        return cls(
            trees=trees,
            feature_names=d["feature_names"],
            subsample_size=int(d["subsample_size"]),
            threshold=float(d.get("threshold", 0.5)),
        )

    def score(self, df, X_cols=None, *, batch_size: "int | None" = None):
        """Per-row anomaly score.

        v0.9.95 (BREAKING): returns CadwDataFrame (unified return
        type), column "score" (float64). Same values as
        score_samples() — this is the pa.Table-shaped alias.
        """
        # score_samples now returns CadwDataFrame; both produce the
        # same "score" column, so forward directly.
        return self.score_samples(df, X_cols, batch_size=batch_size)

    def predict(self, df, X_cols=None, threshold=None, *,
                batch_size: "int | None" = None):
        """Binary outlier prediction (score > threshold).

        v0.9.95 (BREAKING): returns CadwDataFrame (unified return type),
        column "is_outlier" (bool).

        Score extraction: score_samples returns CadwDataFrame; pull
        "score" column via iter to avoid pandas dependency.
        """
        thr = float(threshold) if threshold is not None else self.threshold_
        s_df = self.score_samples(df, X_cols, batch_size=batch_size)
        parts = [b.column("score").to_numpy(zero_copy_only=False)
                 for b in s_df._iter_filtered_batches(batch_size=batch_size)]
        s_arr = (np.concatenate(parts, axis=0) if parts
                 else np.zeros(0, dtype=np.float64))
        labels = np.where(np.isnan(s_arr), False, s_arr > thr)
        from cadw.dataframe import CadwDataFrame
        return CadwDataFrame.from_table(pa.table({
            "is_outlier": pa.array(labels, type=pa.bool_())}))


def _dense_from_df(df, cols):
    parts = []
    for b in df._iter_filtered_batches():
        arrays = []
        for c in cols:
            arr = b.column(c)
            if not (pa.types.is_integer(arr.type) or pa.types.is_floating(arr.type)):
                raise TypeError(f"iforest: column {c!r} must be numeric; got {arr.type}")
            arrays.append(arr.cast(pa.float64(), safe=False).to_numpy(zero_copy_only=False))
        parts.append(np.column_stack(arrays))
    if not parts:
        return np.empty((0, len(cols))), np.zeros(0, dtype=bool)
    X = np.concatenate(parts, axis=0)
    return X, ~np.isnan(X).any(axis=1)


def fit_isolation_forest(df, X_cols, *, n_trees=100, subsample_size=256,
                        random_state=None, contamination=0.1,
                        memory_guard=None,
                        batch_size: "int | None" = None) -> IsolationForestModel:
    """Fit an Isolation Forest on df[X_cols].

    Reservoir sample of size subsample_size over the streaming batches
    (state independent of N); n_trees trees each on a bootstrap
    subsample of size psi=min(subsample_size, N); scoring is
    O(batch * n_trees * max_depth).
    """
    if not X_cols:
        raise ValueError("fit_isolation_forest: X_cols must be non-empty")
    if n_trees < 1:
        raise ValueError("fit_isolation_forest: n_trees must be >= 1")
    if subsample_size < 2:
        raise ValueError("fit_isolation_forest: subsample_size must be >= 2")
    if not (0.0 < contamination <= 0.5):
        raise ValueError("fit_isolation_forest: 0 < contamination <= 0.5")

    mg = memory_guard or MemoryGuard(max_memory_mb=64)
    cols = list(X_cols)
    rng = np.random.RandomState(0 if random_state is None else int(random_state))

    S = int(subsample_size)
    # v0.9.110: derive batch_size from state-aware guard.
    # guard.get_batch_rows adds expansion_factor=3.0 for the batch term
    # and picks the largest batch such that 3*batch*row_size + state
    # fits in budget (randsvd.py:121-130 pattern).
    #
    # NOTE: state_est below is CONSERVATIVE v2 (safer for OOM, smaller batch).
    # Experiment formula v3 (DEC-031) uses tighter measured coefficients
    # (64 B/node vs 180; single-tree score transient vs n_trees multiplier).
    # Divergence is intentional: guard must not underestimate state -> v2
    # chosen. v0.9.111 flat-memmap refactor (DEC-031) will unify state_est
    # and formula.
    if batch_size is None:
        _md = max(1, int(math.ceil(math.log2(S)))) if S > 1 else 1
        state_est = (
            S * len(cols) * 8               # reservoir np.empty((S,d))
            + int(n_trees) * 2 * S * 180    # _Tree lists (conservative)
            + int(n_trees) * 5 * 2 * S * 8  # cached np arrays (conservative)
            + int(n_trees) * _md * S * 6 * 8  # score transient (conservative)
        )
        row_size = mg.estimate_row_size_from_schema(df._dataset.schema)
        batch_size = mg.get_batch_rows(
            row_size_bytes=row_size,
            expansion_factor=3.0,
            state_bytes=state_est,
        )
    else:
        batch_size = int(batch_size)
    sample = np.empty((S, len(cols)), dtype=np.float64)
    n_seen = 0; n_filled = 0
    for b in df._iter_filtered_batches(batch_size=batch_size):
        mg.check_batch(b, name="iforest.sample", extra_factor=3.0)
        arrays = []
        for c in cols:
            arr = b.column(c)
            if not (pa.types.is_integer(arr.type) or pa.types.is_floating(arr.type)):
                raise TypeError(f"iforest: column {c!r} must be numeric; got {arr.type}")
            arrays.append(arr.cast(pa.float64(), safe=False).to_numpy(zero_copy_only=False))
        X_b = np.column_stack(arrays)
        mask = ~np.isnan(X_b).any(axis=1)
        for row in X_b[mask]:
            if n_filled < S:
                sample[n_filled] = row; n_filled += 1
            else:
                j = int(rng.randint(0, n_seen + 1))
                if j < S:
                    sample[j] = row
            n_seen += 1

    if n_filled < 2:
        raise ValueError("fit_isolation_forest: fewer than 2 valid rows")
    X_fit = sample[:n_filled]
    psi = min(n_filled, S)
    max_depth = max(1, int(math.ceil(math.log2(psi)))) if psi > 1 else 1

    trees = []
    for _ in range(int(n_trees)):
        idx = rng.randint(0, n_filled, size=psi)
        t = _Tree()
        t.build(X_fit[idx], 0, max_depth, rng)
        trees.append(t)

    tmp = IsolationForestModel(trees, cols, psi, threshold=0.5)
    s_fit = tmp._score_matrix(X_fit)
    tmp.threshold_ = float(np.quantile(s_fit, 1.0 - contamination))
    return tmp

class IsolationForest(Model):
    """Isolation Forest anomaly detection step (Liu, Ting, Zhou 2008).

    Pattern C — публичное numpy-ядро.
    Wraps `fit_isolation_forest` and `IsolationForestModel` for Pipeline
    and standalone Step usage.
    """
    is_barrier = True
    cadw_function = "fit_isolation_forest"

    def __init__(
        self,
        X_cols: Optional[Sequence[str]] = None,
        *,
        n_trees: int = 100,
        subsample_size: int = 256,
        random_state: Optional[int] = None,
        contamination: float = 0.1,
        batch_size: Optional[int] = None,
        score_col: str = "anomaly_score",
        label_col: str = "is_outlier",
    ) -> None:
        if isinstance(X_cols, str):
            X_cols = [X_cols]
        self._X_cols: Optional[list[str]] = (
            list(X_cols) if X_cols is not None else None
        )
        self._n_trees = int(n_trees)
        self._subsample_size = int(subsample_size)
        self._random_state = random_state
        self._contamination = float(contamination)
        self._batch_size = batch_size
        self._score_col = str(score_col)
        self._label_col = str(label_col)
        self._model: Optional[IsolationForestModel] = None

    @property
    def model_(self) -> Optional[IsolationForestModel]:
        return self._model

    @property
    def threshold_(self) -> float:
        return float(self._model.threshold_) if self._model is not None else 0.5

    def _resolve_cols(self, df) -> list[str]:
        if self._X_cols is not None:
            return list(self._X_cols)
        orig_schema = df._dataset.schema
        assert orig_schema is not None
        cols = []
        for c in df.columns:
            t = orig_schema.field(c).type
            if pa.types.is_integer(t) or pa.types.is_floating(t):
                cols.append(c)
        if not cols:
            raise ValueError("IsolationForest: X_cols must be non-empty")
        return cols

    def fit(self, df, target=None, *, memory_guard: Optional[MemoryGuard] = None):
        cols = self._resolve_cols(df)
        self._X_cols = cols
        mg = memory_guard or getattr(df, "_memory_guard", None)
        self._model = fit_isolation_forest(
            df,
            cols,
            n_trees=self._n_trees,
            subsample_size=self._subsample_size,
            random_state=self._random_state,
            contamination=self._contamination,
            memory_guard=mg,
            batch_size=self._batch_size,
        )
        self._fitted_ = True
        return self

    def predict(self, df):
        self._ensure_ready_for("predict")
        assert self._model is not None and self._X_cols is not None
        self._ensure_input_columns(
            self._X_cols, df._columns, operation="predict"
        )
        orig_schema = df._dataset.schema
        assert orig_schema is not None
        out_fields = [orig_schema.field(c) for c in df._columns]
        out_fields.append(pa.field(self._score_col, pa.float64(), nullable=True))
        out_fields.append(pa.field(self._label_col, pa.int64(), nullable=True))
        out_schema = pa.schema(out_fields)

        cols = self._X_cols
        model = self._model
        thr = float(model.threshold_)
        mg = getattr(df, "_memory_guard", None)

        def _iter_pred():
            for b in df._iter_filtered_batches(batch_size=self._batch_size):
                if mg is not None and hasattr(mg, "check_batch"):
                    mg.check_batch(b, name="iforest.predict", extra_factor=3.0)
                arrays_in = []
                for c in cols:
                    arr = b.column(c)
                    arrays_in.append(
                        arr.cast(pa.float64(), safe=False).to_numpy(
                            zero_copy_only=False
                        )
                    )
                X_b = np.column_stack(arrays_in)
                mask = ~np.isnan(X_b).any(axis=1)
                sc_b = np.full(len(X_b), np.nan, dtype=np.float64)
                if mask.any():
                    sc_b[mask] = model._score_matrix(X_b[mask])
                lab_b = np.where(
                    np.isnan(sc_b), 0, (sc_b > thr).astype(np.int64)
                ).astype(np.int64)
                arrays = [b.column(c) for c in df._columns]
                arrays.append(pa.array(sc_b, type=pa.float64()))
                arrays.append(pa.array(lab_b, type=pa.int64()))
                yield pa.RecordBatch.from_arrays(arrays, schema=out_schema)

        new_ds = Dataset.from_batches(
            out_schema, _iter_pred(), df._new_dataset_dir()
        )
        return df.__class__(
            new_ds,
            memory_guard=df._memory_guard,
            spill_dir=df._spill_dir,
        )

    def predict_numpy(self, X: np.ndarray, threshold: Optional[float] = None) -> np.ndarray:
        """Alias to IsolationForestModel.predict_numpy(X)."""
        self._ensure_ready_for("predict_numpy")
        assert self._model is not None
        return np.asarray(self._model.predict_numpy(X, threshold=threshold))

    def score_samples_numpy(self, X: np.ndarray) -> np.ndarray:
        """Alias to IsolationForestModel.score_samples_numpy(X)."""
        self._ensure_ready_for("score_samples_numpy")
        assert self._model is not None
        return np.asarray(self._model.score_samples_numpy(X))

    def estimate_state_bytes(self, dc) -> int:
        from cadw.core.yaml_formula_model import estimate_card_state_bytes

        d = len(self._X_cols) if self._X_cols is not None else len(dc.schema)
        return int(
            estimate_card_state_bytes(
                "fit_isolation_forest",
                dc,
                d_override=d,
                n_trees=self._n_trees,
                subsample_size=self._subsample_size,
            )
        )

    def state_bytes(self) -> int:
        if self._model is None:
            return 0
        return int(self._model.state_nbytes())

    def to_dict(self) -> dict:
        out = {
            "X_cols": self._X_cols,
            "n_trees": self._n_trees,
            "subsample_size": self._subsample_size,
            "random_state": self._random_state,
            "contamination": self._contamination,
            "batch_size": self._batch_size,
            "score_col": self._score_col,
            "label_col": self._label_col,
        }
        if self._model is not None:
            out["state"] = self._model.to_dict()
        return out

    @classmethod
    def from_dict(cls, d: dict) -> "IsolationForest":
        step = cls(
            X_cols=d.get("X_cols"),
            n_trees=d.get("n_trees", 100),
            subsample_size=d.get("subsample_size", 256),
            random_state=d.get("random_state"),
            contamination=d.get("contamination", 0.1),
            batch_size=d.get("batch_size"),
            score_col=d.get("score_col", "anomaly_score"),
            label_col=d.get("label_col", "is_outlier"),
        )
        st = d.get("state")
        if st is not None:
            step._model = IsolationForestModel.from_dict(st)
            step._fitted_ = True
        return step


def _register_iforest():
    """Register IsolationForest with Pipeline step registry."""
    try:
        from cadw.pipeline import register_step_type
    except Exception:
        return
    try:
        register_step_type(IsolationForest.__name__, IsolationForest)
    except Exception:
        pass


_register_iforest()
