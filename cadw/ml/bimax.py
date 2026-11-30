"""Bimax binary biclustering (Prelic 2006).

Recursive divide-and-conquer on binary matrix A (r, c) -> list of
inclusion-maximal all-1 submatrices (>= min_rows x min_cols).

Reference: Prelic et al. 2006, "A systematic comparison and evaluation
of biclustering methods for gene expression data", Bioinformatics
22(9):1122-1131. Bimax section.

Algorithm:
  1. Partition (R, C). If |sub(A[R,C])| all-1 (>= min_r, min_c): emit.
     If all-0: discard.
  2. Else: compute row_scores(i) = min(ones_i, zeros_i) per row i in R
     (over C); col_scores(j) similarly over R. Pick axis with max score.
     - best_row i* wins -> split C by row i*:
         C1 = {j : A[i*, j] == 1}, C2 = rest.
     - best_col j* wins -> split R by col j*:
         R1 = {i : A[i, j*] == 1}, R2 = rest.
  3. Recurse on both halves.
  4. Dedup: keep only inclusion-maximal biclusters.

OOC (Pattern #3 intrinsic):
  - A (r, c) int8 — bounded_by_domain {r*c: 1e8} (100 MB).
  - Exponential in min(r, c) — hard caps (max_iterations, max_biclusters).
  - refuse_at_guard on max_iterations breach (pathological cases).
"""
from __future__ import annotations

import sys as _sys
from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np
import pyarrow as pa

from cadw.core.memory_guard import MemoryGuard, MemoryLimitExceeded
from cadw.core.warnings import SlowOperationWarning
from cadw.dataset import Dataset
from cadw.ml._logging import log_fit
from cadw.ops.batch import batch_to_float64_matrix as _batch_to_X
from cadw.steps.base import Model


_DEFAULT_MAX_ITER = 100_000
_DEFAULT_MAX_BICLUSTERS = 1000


def _state_bytes_recursive(obj, seen=None) -> int:
    """Honest state_bytes for Python containers + numpy arrays."""
    if seen is None:
        seen = set()
    if id(obj) in seen:
        return 0
    seen.add(id(obj))
    if isinstance(obj, dict):
        return (
            _sys.getsizeof(obj)
            + sum(
                _sys.getsizeof(k) + _state_bytes_recursive(v, seen)
                for k, v in obj.items()
            )
        )
    if isinstance(obj, (list, tuple)):
        return _sys.getsizeof(obj) + sum(
            _state_bytes_recursive(v, seen) for v in obj
        )
    if isinstance(obj, np.ndarray):
        return int(obj.nbytes)
    return _sys.getsizeof(obj)


@dataclass
class BimaxResult:
    """Bimax fit result (Prelic 2006).

    biclusters_: list of (row_tuple, col_tuple) — inclusion-maximal
    A_shape: (r, c)
    n_biclusters_: len(biclusters_)
    threshold_: binarize threshold used (A > threshold -> 1)
    n_iterations_: actual iterations used (for diagnostics)
    """
    biclusters_: list = field(default_factory=list)
    A_shape: tuple = ()
    n_biclusters_: int = 0
    threshold_: float = 0.5
    min_rows_: int = 2
    min_cols_: int = 2
    n_iterations_: int = 0

    def state_nbytes(self) -> int:
        sz = 256
        for R, C in self.biclusters_:
            sz += len(R) * 8 + len(C) * 8
        return int(sz)

    def to_dict(self) -> dict:
        return {
            "A_shape": tuple(self.A_shape),
            "n_biclusters": int(self.n_biclusters_),
            "threshold": float(self.threshold_),
            "min_rows": int(self.min_rows_),
            "min_cols": int(self.min_cols_),
            "n_iterations": int(self.n_iterations_),
            "sizes": [(len(R), len(C)) for R, C in self.biclusters_],
        }


def _bimax_core(A, min_r, min_c, max_iterations, max_biclusters):
    """Prelic 2006 BIMAX recursive core. Returns list of (R, C) tuples."""
    r, c = A.shape
    biclusters = []
    stack = [(list(range(r)), list(range(c)))]
    n_iter = 0
    iter_limit_hit = False

    while stack:
        n_iter += 1
        if n_iter > max_iterations:
            iter_limit_hit = True
            break
        if len(biclusters) >= max_biclusters:
            break

        R, C = stack.pop()
        nr, nc = len(R), len(C)
        if nr == 0 or nc == 0:
            continue

        sub = A[np.ix_(R, C)]
        s = int(sub.sum())
        n = nr * nc
        if s == 0:
            continue  # all-zero
        if s == n:
            if nr >= min_r and nc >= min_c:
                biclusters.append((tuple(R), tuple(C)))
            continue

        # score per row/col (max-balance)
        row_sums = sub.sum(axis=1)
        col_sums = sub.sum(axis=0)
        row_scores = np.minimum(row_sums, nc - row_sums)
        col_scores = np.minimum(col_sums, nr - col_sums)
        max_row_score = int(row_scores.max())
        max_col_score = int(col_scores.max())

        if max_row_score == 0 and max_col_score == 0:
            # Cannot split further (layered permutation, no bicluster)
            continue

        if max_row_score >= max_col_score:
            # Split COLS by best_row
            i_star_local = int(np.argmax(row_scores))
            pivot_row = R[i_star_local]
            row_vals = A[pivot_row, C]  # (nc,)
            C1 = [C[j] for j in range(nc) if row_vals[j] == 1]
            C2 = [C[j] for j in range(nc) if row_vals[j] == 0]
            if C1 and C2:
                stack.append((R, C1))
                stack.append((R, C2))
        else:
            # Split ROWS by best_col
            j_star_local = int(np.argmax(col_scores))
            pivot_col = C[j_star_local]
            col_vals = A[R, pivot_col]
            R1 = [R[i] for i in range(nr) if col_vals[i] == 1]
            R2 = [R[i] for i in range(nr) if col_vals[i] == 0]
            if R1 and R2:
                stack.append((R1, C))
                stack.append((R2, C))

    return biclusters, n_iter, iter_limit_hit

def _filter_inclusion_maximal(biclusters):
    """Drop biclusters that are strict subsets of others."""
    n = len(biclusters)
    if n <= 1:
        return biclusters
    sets = [(set(R), set(C)) for R, C in biclusters]
    keep = []
    for i in range(n):
        sRi, sCi = sets[i]
        is_max = True
        for j in range(n):
            if i == j:
                continue
            sRj, sCj = sets[j]
            if sRi <= sRj and sCi <= sCj and \
               (sRi, sCi) != (sRj, sCj):
                is_max = False
                break
        if is_max:
            keep.append(biclusters[i])
    return keep


class Bimax(Model):
    """Bimax binary biclustering step (Prelic 2006) (Pattern A — inline).

    - fit(df, target=None) -> self: binarizes X_cols (X > threshold), finds
      inclusion-maximal all-1 biclusters (>= min_rows x min_cols), and stores
      biclusters_ for inductive row assignment.
    - predict(df) -> CadwDataFrame: assigns each row to the first matching
      bicluster index (0..n_biclusters_-1) where all columns in C_k equal 1,
      or -1 if none matches, appending `{output_col}` (int64).
    - to_dict() / from_dict(d) — JSON-compatible state serialization.
    """
    _layer = "intrinsic"   # A (n, c) int8 dense; refuse via _MAX_N
    is_barrier = True
    cadw_function = "fit_bimax"

    __slots__ = (
        "_X_cols",
        "_min_rows",
        "_min_cols",
        "_threshold",
        "_max_iterations",
        "_max_biclusters",
        "_batch_size",
        "_output_col",
        "_biclusters",
        "_A_shape",
        "_n_iterations",
    )

    def __init__(
        self,
        X_cols: Optional[Sequence[str]] = None,
        *,
        min_rows: int = 2,
        min_cols: int = 2,
        threshold: float = 0.5,
        max_iterations: int = _DEFAULT_MAX_ITER,
        max_biclusters: int = _DEFAULT_MAX_BICLUSTERS,
        batch_size: Optional[int] = None,
        output_col: str = "bicluster",
    ) -> None:
        if isinstance(X_cols, str):
            X_cols = [X_cols]
        if min_rows < 1 or min_cols < 1:
            raise ValueError(
                f"Bimax: min_rows/min_cols must be >= 1; got "
                f"({min_rows}, {min_cols})"
            )
        if max_iterations < 1:
            raise ValueError(
                f"Bimax: max_iterations must be >= 1; got {max_iterations}"
            )
        if max_biclusters < 1:
            raise ValueError(
                f"Bimax: max_biclusters must be >= 1; got {max_biclusters}"
            )
        self._X_cols: Optional[list[str]] = (
            list(X_cols) if X_cols is not None else None
        )
        self._min_rows = int(min_rows)
        self._min_cols = int(min_cols)
        self._threshold = float(threshold)
        self._max_iterations = int(max_iterations)
        self._max_biclusters = int(max_biclusters)
        self._batch_size = batch_size
        self._output_col = str(output_col)

        self._biclusters: list[tuple[tuple[int, ...], tuple[int, ...]]] = []
        self._A_shape: tuple[int, ...] = ()
        self._n_iterations: int = 0

    @property
    def biclusters_(self) -> list:
        return list(self._biclusters)

    @property
    def A_shape(self) -> tuple:
        return tuple(self._A_shape)

    @property
    def n_biclusters_(self) -> int:
        return len(self._biclusters)

    @property
    def n_iterations_(self) -> int:
        return self._n_iterations

    def _resolve_cols(self, df) -> list[str]:
        if self._X_cols is not None:
            if not self._X_cols:
                raise ValueError("Bimax: X_cols is empty")
            missing = [c for c in self._X_cols if c not in df.columns]
            if missing:
                raise KeyError(f"Bimax: columns missing: {missing}")
            return list(self._X_cols)
        cols = []
        for c in df.columns:
            t = df._dataset.schema.field(c).type
            if pa.types.is_integer(t) or pa.types.is_floating(t):
                cols.append(c)
        if not cols:
            raise ValueError("Bimax: X_cols is empty")
        return cols

    def fit(self, df, target=None, *, memory_guard: Optional[MemoryGuard] = None):
        cols = self._resolve_cols(df)
        self._X_cols = cols

        mg = memory_guard or getattr(df, "_memory_guard", None)
        r = int(df.count())
        c = len(cols)
        if r < 1 or c < 1:
            raise ValueError(f"need r>=1 and c>=1; got r={r}, c={c}")

        # A (r, c) int8 materialize
        A_bytes = r * c * 1
        if mg is not None and hasattr(mg, "check_state"):
            mg.check_state(A_bytes + 256, name="bimax.A_state")

        bs = self._batch_size
        if bs is None:
            bs = max(1, min(r, 1000))
        bs = max(1, min(int(bs), r))

        A_parts = []
        for b in df._iter_filtered_batches(batch_size=bs):
            if mg is not None and hasattr(mg, "check_batch"):
                mg.check_batch(b, name="bimax.A", extra_factor=2.0)
            X_b = _batch_to_X(b, cols)
            A_parts.append((X_b > self._threshold).astype(np.int8))
        A = (
            np.vstack(A_parts)
            if A_parts
            else np.empty((0, c), dtype=np.int8)
        )
        if A.shape != (r, c):
            raise RuntimeError(f"A shape mismatch: {A.shape} != ({r},{c})")

        est_iters = min(2 ** min(r, c), self._max_iterations)
        est_time_s = est_iters * r * c / 1e7
        if est_time_s > 60.0:
            import warnings as _w
            _w.warn(
                f"Bimax: min(r,c)={min(r,c)}, worst-case "
                f"iterations=2^{min(r,c)}={2**min(r,c)}; capped at "
                f"{self._max_iterations}. Est ~{est_time_s:.0f}s "
                f"(>{60.0:.0f}s). Options: (a) reduce r or c; "
                f"(b) reduce max_iterations (early cut); "
                f"(c) use MAX-PLAID formulation.",
                SlowOperationWarning,
                stacklevel=2,
            )

        biclusters, n_iter, hit_limit = _bimax_core(
            A, self._min_rows, self._min_cols,
            self._max_iterations, self._max_biclusters,
        )

        if hit_limit:
            raise MemoryLimitExceeded(
                f"Bimax: max_iterations={self._max_iterations} exceeded "
                f"(pathological case; exponential in min(r,c)={min(r,c)}). "
                f"Options: (a) reduce r or c; (b) increase max_iterations; "
                f"(c) use MAX-PLAID formulation.",
                model="Bimax",
                params={"r": r, "c": c, "max_iterations": self._max_iterations},
            )

        self._biclusters = _filter_inclusion_maximal(biclusters)
        self._A_shape = (int(r), int(c))
        self._n_iterations = int(n_iter)
        self._fitted_ = True

        try:
            log_fit("bimax", state_bytes=self.state_bytes())
        except Exception:
            pass

        return self

    def predict(self, df):
        assert self._X_cols is not None
        self._ensure_ready_for("predict")
        assert self._X_cols is not None
        self._ensure_input_columns(
            self._X_cols, df._columns, operation="predict"
        )

        orig_schema = df._dataset.schema
        assert orig_schema is not None
        out_fields = [orig_schema.field(c) for c in df._columns]
        out_fields.append(pa.field(self._output_col, pa.int64(), nullable=True))
        out_schema = pa.schema(out_fields)

        cols = self._X_cols
        thresh = self._threshold
        bicluster_cols = [list(C) for _, C in self._biclusters]

        def _iter_pred():
            for b in df._iter_filtered_batches(batch_size=self._batch_size):
                X_b = _batch_to_X(b, cols)
                A_b = (X_b > thresh).astype(np.int8)
                m = len(A_b)
                preds = np.full(m, -1, dtype=np.int64)
                for k, c_idx in enumerate(bicluster_cols):
                    if not c_idx:
                        continue
                    unassigned = preds == -1
                    if not np.any(unassigned):
                        break
                    matches = np.all(A_b[:, c_idx] == 1, axis=1) & unassigned
                    preds[matches] = k
                arrays = [b.column(c) for c in df._columns]
                arrays.append(pa.array(preds, type=pa.int64()))
                yield pa.RecordBatch.from_arrays(arrays, schema=out_schema)

        new_ds = Dataset.from_batches(
            out_schema, _iter_pred(), df._new_dataset_dir()
        )
        return df.__class__(
            new_ds,
            memory_guard=df._memory_guard,
            spill_dir=df._spill_dir,
        )

    def estimate_state_bytes(self, dc) -> int:
        from cadw.core.yaml_formula_model import estimate_card_state_bytes

        d = len(self._X_cols) if self._X_cols is not None else len(dc.schema)
        return int(
            estimate_card_state_bytes("fit_bimax", dc, d_override=d)
        )

    def state_bytes(self) -> int:
        if not self._fitted_:
            return 0
        return (
            _state_bytes_recursive(self._X_cols)
            + _state_bytes_recursive(self._biclusters)
            + _state_bytes_recursive(self._A_shape)
        )

    def to_dict(self) -> dict:
        return {
            "X_cols": self._X_cols,
            "min_rows": self._min_rows,
            "min_cols": self._min_cols,
            "threshold": self._threshold,
            "max_iterations": self._max_iterations,
            "max_biclusters": self._max_biclusters,
            "batch_size": self._batch_size,
            "output_col": self._output_col,
            "biclusters": [
                [list(R), list(C)] for R, C in self._biclusters
            ],
            "A_shape": list(self._A_shape),
            "n_iterations": self._n_iterations,
            "fitted": bool(self._fitted_),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Bimax":
        obj = cls(
            X_cols=d.get("X_cols"),
            min_rows=d.get("min_rows", 2),
            min_cols=d.get("min_cols", 2),
            threshold=d.get("threshold", 0.5),
            max_iterations=d.get("max_iterations", _DEFAULT_MAX_ITER),
            max_biclusters=d.get("max_biclusters", _DEFAULT_MAX_BICLUSTERS),
            batch_size=d.get("batch_size"),
            output_col=d.get("output_col", "bicluster"),
        )
        if d.get("fitted"):
            obj._biclusters = [
                (tuple(int(i) for i in R), tuple(int(j) for j in C))
                for R, C in d.get("biclusters", [])
            ]
            obj._A_shape = tuple(int(x) for x in d.get("A_shape", ()))
            obj._n_iterations = int(d.get("n_iterations", 0))
            obj._fitted_ = True
        return obj


def fit_bimax(
    df,
    X_cols,
    *,
    min_rows: int = 2,
    min_cols: int = 2,
    threshold: float = 0.5,
    max_iterations: int = _DEFAULT_MAX_ITER,
    max_biclusters: int = _DEFAULT_MAX_BICLUSTERS,
    batch_size: Optional[int] = None,
    memory_guard: Optional[MemoryGuard] = None,
) -> BimaxResult:
    """Bimax binary biclustering (Prelic 2006).

    Compatibility wrapper around Bimax step.
    """
    if not X_cols:
        raise ValueError("fit_bimax: X_cols is empty")
    model = Bimax(
        X_cols=X_cols,
        min_rows=min_rows,
        min_cols=min_cols,
        threshold=threshold,
        max_iterations=max_iterations,
        max_biclusters=max_biclusters,
        batch_size=batch_size,
    )
    model.fit(df, memory_guard=memory_guard)
    return BimaxResult(
        biclusters_=model.biclusters_,
        A_shape=model.A_shape,
        n_biclusters_=model.n_biclusters_,
        threshold_=float(threshold),
        min_rows_=int(min_rows),
        min_cols_=int(min_cols),
        n_iterations_=model.n_iterations_,
    )


def _register_bimax():
    """Register Bimax with Pipeline step registry."""
    try:
        from cadw.pipeline import register_step_type
    except Exception:
        return
    try:
        register_step_type(Bimax.__name__, Bimax)
    except Exception:
        pass


_register_bimax()
