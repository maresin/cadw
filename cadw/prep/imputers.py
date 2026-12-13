"""Unified out-of-core imputers: SimpleImputer, KNNImputer, GroupImputer, IterativeImputer, TimeSeriesImputer."""
from __future__ import annotations

# ==================== SimpleImputer ====================

"""SimpleImputer — fit-learned per-column univariate imputation.

sklearn-like: fit computes per-column statistic (mean / median /
most_frequent / constant), transform applies that statistic to the
same columns. Unlike CadwDataFrame.fillna(value="median"), this is a
fit-once-transform-many Step (train/test consistent, no leakage).

Streaming:
  - strategy in {mean, constant}  -> fit_iter works (single pass)
  - strategy in {median, most_frequent} -> eager fit only
    (fit_iter raises NotImplementedError -> pipeline eager fallback)

Pipeline:
    pipe.add_step("imp", SimpleImputer(strategy="median"))
    pipe.fit(train_df)
    pipe.transform(test_df)  # applies train median
"""

import logging
from pathlib import Path
from typing import Optional, Sequence

import pyarrow as pa
import pyarrow.compute as pc

from cadw.steps.base import StatefulTransformer

_log = logging.getLogger("cadw.prep.simple_imputer")

_STREAMABLE_STRATEGIES = frozenset({"mean", "constant"})
_VALID_STRATEGIES = frozenset({
    "mean", "median", "most_frequent", "constant",
})


class SimpleImputer(StatefulTransformer):
    """Per-column univariate imputation Step (sklearn parity)."""

    is_barrier = False
    _streamable = True

    def __init__(
        self,
        columns: "Optional[Sequence[str]]" = None,
        strategy: str = "mean",
        fill_value: "Optional[object]" = None,
    ) -> None:
        if strategy not in _VALID_STRATEGIES:
            raise ValueError(
                f"SimpleImputer: strategy must be one of "
                f"{sorted(_VALID_STRATEGIES)}; got {strategy!r}")
        if strategy == "constant" and fill_value is None:
            raise ValueError(
                "SimpleImputer: strategy='constant' requires fill_value")
        if strategy != "constant" and fill_value is not None:
            raise ValueError(
                f"SimpleImputer: fill_value only for strategy='constant'; "
                f"got strategy={strategy!r}, fill_value={fill_value!r}")
        self.columns = list(columns) if columns is not None else None
        self.strategy = strategy
        self.fill_value = fill_value
        self._stats: dict = {}
        self._fitted_: bool = False

    # ---- fit ----

    def fit(self, df, target=None):
        cols = self._resolve_columns(df._dataset.schema)
        for c in cols:
            self._stats[c] = self._compute_stat_from_df(df, c)
        self._fitted_ = True
        return self

    def fit_iter(self, batch_factory, template_df):
        if self.strategy not in _STREAMABLE_STRATEGIES:
            raise NotImplementedError(
                f"SimpleImputer({self.strategy!r}): streaming fit not "
                f"supported; use eager fit. Streaming strategies: "
                f"{sorted(_STREAMABLE_STRATEGIES)}")
        cols = self._resolve_columns(template_df._dataset.schema)
        sums = {c: 0.0 for c in cols}
        counts = {c: 0 for c in cols}
        for batch in batch_factory():
            for c in cols:
                arr = batch.column(c)
                filled = pc.fill_null(arr, pa.scalar(0.0, type=arr.type))
                sums[c] += float(pc.sum(filled).as_py() or 0.0)
                counts[c] += len(arr) - arr.null_count
        for c in cols:
            if self.strategy == "constant":
                self._stats[c] = self.fill_value
            elif counts[c] > 0:
                self._stats[c] = sums[c] / counts[c]
            else:
                self._stats[c] = None
        self._fitted_ = True
        return self

    def _resolve_columns(self, schema) -> list:
        if self.columns is not None:
            names = list(schema.names)
            for c in self.columns:
                if c not in names:
                    raise KeyError(
                        f"SimpleImputer: column {c!r} not in {names}")
            return list(self.columns)
        return [
            f.name for f in schema
            if pa.types.is_integer(f.type) or pa.types.is_floating(f.type)
        ]

    def _compute_stat_from_df(self, df, column: str):
        if self.strategy == "constant":
            return self.fill_value
        if self.strategy == "mean":
            from cadw.ops.reduce import reduce, MeanOp
            def _sel():
                for b in df._iter_filtered_batches():
                    yield b.select([column])
            return reduce(_sel(), MeanOp(column), df._memory_guard,
                          log=False)
        if self.strategy == "median":
            from cadw.ops.quantile import quantile
            spill = self._safe_spill_dir(df, column)
            def _sel():
                for b in df._iter_filtered_batches():
                    yield b.select([column])
            res = quantile(_sel(), column, [0.5], df._memory_guard,
                           spill, interpolation="linear", log=False)
            return res[0] if isinstance(res, (list, tuple)) else res
        if self.strategy == "most_frequent":
            counts: dict = {}
            for b in df._iter_filtered_batches():
                for v in b.column(column).to_pylist():
                    if v is None:
                        continue
                    counts[v] = counts.get(v, 0) + 1
            if not counts:
                return None
            return max(counts.items(), key=lambda kv: kv[1])[0]
        raise ValueError(
            f"SimpleImputer: internal error, unknown strategy "
            f"{self.strategy!r}")

    def _safe_spill_dir(self, df, column: str):
        base = getattr(df, "_spill_dir", None)
        if base is not None:
            return base / f"simple_imputer_{column}"
        import tempfile
        return Path(tempfile.mkdtemp(prefix=f"cadw_imp_{column}_"))

    # ---- transform ----

    def transform(self, df):
        if not self._fitted_:
            raise RuntimeError(
                "SimpleImputer: not fitted; call fit() first")
        out_schema = self.output_schema(df._dataset.schema)

        def _iter():
            for b in df._iter_filtered_batches():
                yield self.transform_batch(b)

        from cadw.dataset import Dataset
        from cadw.dataframe import CadwDataFrame
        new_ds = Dataset.from_batches(
            out_schema, _iter(), df._new_dataset_dir())
        return CadwDataFrame(
            new_ds,
            memory_guard=df._memory_guard,
            spill_dir=df._spill_dir,
        )

    def transform_batch(self, batch):
        if not self._fitted_:
            raise RuntimeError(
                "SimpleImputer: not fitted; call fit() first")
        out_schema = self.output_schema(batch.schema)
        arrays = []
        for f in batch.schema:
            arr = batch.column(f.name)
            if f.name in self._stats:
                stat = self._stats[f.name]
                if stat is not None:
                    try:
                        scalar = pa.scalar(stat, type=f.type)
                        arr = pc.fill_null(arr, scalar)
                    except (pa.ArrowInvalid, pa.ArrowTypeError) as e:
                        raise TypeError(
                            f"SimpleImputer: stat {stat!r} incompatible "
                            f"with column {f.name!r} type {f.type}: {e}"
                        ) from e
            arrays.append(arr)
        return pa.RecordBatch.from_arrays(arrays, schema=out_schema)

    def output_schema(self, input_schema):
        cols = self._resolve_columns(input_schema)
        col_set = set(cols)
        return pa.schema([
            pa.field(f.name, f.type, nullable=True)
            if f.name in col_set else f
            for f in input_schema
        ])

    # ---- planning / state ----

    def estimate_state_bytes(self, dc):
        n = len(self._stats) if self._stats else len(
            self._resolve_columns(dc.schema))
        return n * 64

    def state_bytes(self):
        return len(self._stats) * 64

    # ---- serialization ----

    def _get_state(self):
        return {"stats": dict(self._stats)}

    def _set_state(self, state):
        self._stats = dict(state.get("stats", {}))
        self._fitted_ = bool(self._stats)


def _register_simple_imputer():
    try:
        from cadw.pipeline import _STEP_REGISTRY
        _STEP_REGISTRY["SimpleImputer"] = SimpleImputer
    except Exception:
        pass


_register_simple_imputer()


__all__ = ["SimpleImputer"]

# ==================== KNNImputer ====================

"""KNNImputer (sklearn parity, OOC in n).

Fit: X (n, d) -> memmap (keep NaN); detect all-NaN columns (dropped, as
sklearn). Transform: per-column kNN among donors via nan_sq_dists
(partial-distance), weighted avg donors' col-j values.

sklearn.metrics.pairwise.nan_euclidean_distances(squared=True) parity
(P8b max diff 0.0). All-NaN column drop (P8a). Distance weights
inf_row → 1.0/0.0 (P8a _get_weights).
"""

import shutil
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import pyarrow as pa

from cadw.core.memory_guard import MemoryGuard
from cadw.dataset import Dataset
from cadw.ml._logging import log_fit
from cadw.ops.linalg import nan_sq_dists
from cadw.steps.base import StatefulTransformer



@dataclass
class KNNImputerResult:
    """KNNImputer fit result (sklearn parity, OOC in n).

    Fit stores X memmap at `train_spill_path` + per-column donor masks.
    Transform: O(steps), streaming via Dataset.from_batches; per-column
    kNN on donors (nan_euclidean).

    State: O(model) = 256 + fit_nan_counts + X_cols_kept sum + path.
    """
    train_spill_path: Optional[Path]
    X_cols_kept: list
    X_cols_dropped: list
    fit_nan_counts: np.ndarray   # (n_cols_kept,) int64
    k: int
    weights: str
    n_train: int
    is_spilled: bool = True  # results always disk-backed at fit

    def state_nbytes(self) -> int:
        """O(model): path + col metadata; X memmap on disk (not counted)."""
        if self.train_spill_path is None:
            return 0
        sz = 256
        sz += int(self.fit_nan_counts.nbytes)
        for c in self.X_cols_kept:
            sz += 8 + len(c)
        for c in self.X_cols_dropped:
            sz += 8 + len(c)
        return int(sz)

    def release_train_state(self) -> None:
        """Delete training memmap + donor masks from disk. Idempotent."""
        if self.train_spill_path is None:
            return
        d = Path(self.train_spill_path)
        if d.exists():
            try:
                shutil.rmtree(d)
            except Exception:
                pass
        self.train_spill_path = None

    def transform(self, df, X_cols=None, *, batch_size=None,
                  memory_guard=None):
        """Return CadwDataFrame with NaN in X_cols_kept imputed (OOC).

        df must have X_cols_kept (order-insensitive). Output schema =
        X_cols_kept (sklearn behavior: all-NaN cols are dropped).
        """
        if self.train_spill_path is None:
            raise RuntimeError(
                "KNNImputerResult.transform: train_spill_path missing "
                "(call fit_knn_imputer first; do not release until "
                "transform done).")
        d_kept = len(self.X_cols_kept)
        n_train = int(self.n_train)
        k = int(self.k)
        weights = self.weights

        X_cols = list(X_cols) if X_cols is not None else list(self.X_cols_kept)
        if set(X_cols) != set(self.X_cols_kept):
            raise ValueError(
                f"KNNImputerResult.transform: X_cols mismatch. "
                f"fit kept {self.X_cols_kept}; got {X_cols}. "
                f"Dropped at fit: {self.X_cols_dropped}.")

        fit_dir = Path(self.train_spill_path)
        if not fit_dir.exists():
            raise RuntimeError(
                f"KNNImputerResult.transform: train_spill_path "
                f"{fit_dir!r} missing")
        X_mm = np.memmap(str(fit_dir / "X.bin"),
                         dtype=np.float64, mode="r",
                         shape=(n_train, d_kept))

        mg = memory_guard or getattr(df, "_memory_guard", None)
        n_q = int(df.count())
        if n_q == 0:
            raise ValueError("KNNImputerResult.transform: df is empty")
        if batch_size is None:
            # Conservative auto: O(batch * (d + k) * 16) per column batch
            try:
                avail = mg.available_bytes() if mg is not None else 8 << 20
            except Exception:
                avail = 8 << 20
            target = min(8 << 20, avail // 20)
            bsz = max(1, target // max(1, (d_kept + k + 4) * 16))
            bsz = min(int(bsz), n_q)
        else:
            bsz = int(batch_size)
        bsz = max(1, bsz)

        # Preload per-column donor masks (fit_nan_counts computable)
        # Actually we compute donors from X_mm on demand per column chunk.

        # Build streaming output via Dataset.from_batches.
        from cadw.dataset.dataset import Dataset
        from cadw import CadwDataFrame

        schema = pa.schema([pa.field(c, pa.float64())
                            for c in self.X_cols_kept])

        def _iter_imputed_batches():
            for qb in df._iter_filtered_batches(batch_size=bsz):
                if mg is not None and hasattr(mg, "check_batch"):
                    mg.check_batch(qb, name="knn_imputer.Q",
                                   extra_factor=2.0)
                Q = _batch_to_X(qb, X_cols)
                # Q order must map to self.X_cols_kept ordering:
                perm = [X_cols.index(c) for c in self.X_cols_kept]
                Q = Q[:, perm] if perm else Q
                Q_out = Q.copy()  # imputed copy
                for j_kept in range(d_kept):
                    _impute_col_in_Q_batch(
                        Q_out, Q, j_kept, X_mm, k, weights, mg)
                # Yield pa.RecordBatch
                cols = [pa.array(Q_out[:, j], type=pa.float64())
                        for j in range(d_kept)]
                yield pa.RecordBatch.from_arrays(
                    cols, schema=schema)

        ds = Dataset.from_batches(schema, _iter_imputed_batches(),
                                  df._new_dataset_dir())
        return CadwDataFrame(ds, memory_guard=mg,
                             spill_dir=getattr(df, "_spill_dir", None))


# ====================================================================
# Helpers
# ====================================================================

from cadw.ops.batch import batch_to_float64_matrix as _batch_to_X


def _get_weights(dist: np.ndarray, weights: str) -> Optional[np.ndarray]:
    """sklearn.impute._knn._get_weights semantics (P8a).

    uniform/None -> None (caller uses ones w/ NaN mask).
    distance: 1/dist with inf-row 0/1 hard-lock (duplicates -> exact 1.0
    on 0-distance points, 0.0 on others); NaN dist -> weight 0.
    """
    if weights in (None, "uniform"):
        return None
    if weights == "distance":
        with np.errstate(divide="ignore"):
            w = 1.0 / dist
        inf_mask = np.isinf(w)
        inf_row = np.any(inf_mask, axis=1)
        # sklearn semantics: 0-distance points -> weight 1.0, others 0.0
        w[inf_row] = inf_mask[inf_row].astype(np.float64)
        # NaN dist -> weight 0
        w[np.isnan(dist)] = 0.0
        return w
    raise ValueError(
        f"_get_weights: weights must be 'uniform'|'distance'; got {weights!r}")


def _impute_col_in_Q_batch(Q_out, Q_orig, j, X_mm, k, weights, mg):
    """Impute column j for all rows of Q_out (in-place) where Q_orig[:,j] NaN.

    Q_out: (n_q, d) mutable (pre-copied). Q_orig: (n_q, d) original.
    X_mm: (n_train, d) read-only memmap (NaN preserved).
    """
    n_train = X_mm.shape[0]
    q_j_nan = np.isnan(Q_orig[:, j])
    if not q_j_nan.any():
        return  # nothing to impute in this column for this Q batch

    # Donors: rows in X_mm where col j not NaN
    # Streaming scan of X_mm to get donor mask (avoid full materialize when
    # n_train large; chunked for OOC).
    x_chunk = max(1, min(n_train, 4096))
    donor_indices_chunks = []
    donor_col_j_chunks = []
    for s in range(0, n_train, x_chunk):
        e = min(s + x_chunk, n_train)
        x_block = np.asarray(X_mm[s:e, :])
        if mg is not None and hasattr(mg, "check_state"):
            mg.check_state(x_block.nbytes, name="knn_imputer.X_chunk")
        col_j_block = x_block[:, j]
        valid = ~np.isnan(col_j_block)
        if valid.any():
            donor_indices_chunks.append(
                np.where(valid)[0] + s)  # global idx
            donor_col_j_chunks.append(col_j_block[valid])
    if not donor_indices_chunks:
        # No donors in this column (should have been dropped at fit —
        # defensive). sklearn raises in fit, but we drop, so this
        # unreachable if fit dropped. Fallback: mean of training col?
        # sklearn behavior would have dropped at fit; if all-NaN appeared
        # in training there is no donor → return without filling.
        return

    donor_idx = np.concatenate(donor_indices_chunks)  # (n_donors,)
    donor_col_j = np.concatenate(donor_col_j_chunks)   # (n_donors,)
    n_donors = len(donor_idx)

    # Receivers: Q rows where col j NaN
    receiver_idx = np.where(q_j_nan)[0]
    Q_rec = Q_orig[receiver_idx]  # (n_recv, d) with col j still NaN

    # Compute nan_sq_dists in x-chunks, top-k merge
    k_eff = min(k, n_donors)
    top_d = np.full((len(receiver_idx), k_eff), np.inf, dtype=np.float64)
    top_global_idx = np.full((len(receiver_idx), k_eff), -1, dtype=np.int64)

    # Build global donor index iter (chunks of donor rows from X_mm)
    # — but we already collected donor_idx; iterate in x_chunk slices
    #   of the donor array to keep peak bounded.
    dchunk = max(1, min(n_donors, x_chunk))
    for s in range(0, n_donors, dchunk):
        e = min(s + dchunk, n_donors)
        idx_block = donor_idx[s:e]
        X_donors_block = np.asarray(X_mm[idx_block, :])  # (b, d)
        if mg is not None and hasattr(mg, "check_state"):
            mg.check_state(X_donors_block.nbytes,
                           name="knn_imputer.donor_chunk")
        sq = nan_sq_dists(Q_rec, X_donors_block)  # (n_recv, b), NaN where no common
        # Merge with current top-k (NaN -> treat as +inf)
        sq_inf = np.where(np.isnan(sq), np.inf, sq)
        chunk_global = np.broadcast_to(idx_block, sq_inf.shape)
        merged_d = np.concatenate([top_d, sq_inf], axis=1)
        merged_g = np.concatenate([top_global_idx, chunk_global], axis=1)
        part = np.argpartition(merged_d, k_eff - 1, axis=1)[:, :k_eff]
        part_d = np.take_along_axis(merged_d, part, axis=1)
        part_g = np.take_along_axis(merged_g, part, axis=1)
        order = np.argsort(part_d, axis=1, kind="stable")
        top_d = np.take_along_axis(part_d, order, axis=1)
        top_global_idx = np.take_along_axis(part_g, order, axis=1)

    # Reconstruct distances (sqrt of sq dists -> sklearn uses euclidean dist
    # for weights; nan_euclidean_distances(squared=False))
    distances = np.sqrt(np.maximum(top_d, 0.0))
    # -inf dist mask (no common dims in any donor) -> weight 0
    distances = np.where(np.isinf(top_d), np.nan, distances)

    weights_arr = _get_weights(distances, weights)
    if weights_arr is None:
        weights_arr = np.ones_like(distances)
        weights_arr[np.isnan(distances)] = 0.0

    # Donors' col-j values. v0.9.199-b-fix (OOC): searchsorted into
    # donor_col_j (O(n_donors)) instead of full (n_train,) lookup.
    # donor_idx is sorted (np.where across chunked X_mm scan).
    #
    # v0.9.199-b2-fix3: sklearn does NOT mask donor values by distance
    # validity. _calc_impute: donors_mask = mask_fit_X_col (NaN of
    # DONOR VALUE); donor values here are already non-NaN (filtered at
    # fit). Distance NaN -> weight 0, donor value retained -> fallback
    # np.ma.average handles sum(weights)=0 as unweighted mean. Keep
    # donors_mat unmasked (all finite).
    valid_mask = (top_global_idx >= 0) & np.isfinite(top_d)
    safe_global = np.where(valid_mask, top_global_idx, donor_idx[0])
    pos_in_donors = np.searchsorted(donor_idx, safe_global)
    donors_mat = donor_col_j[pos_in_donors]  # (n_recv, k_eff)
    # (no NaN mask; donor_col_j is finite everywhere)

    # Weighted average (skip NaN donors)
    # sklearn np.ma.average fallback (P10a): when sum(weights)=0
    # (e.g. single donor with NaN distance), falls back to unweighted
    # mean of non-NaN donors -> parity.
    num = np.nansum(weights_arr * donors_mat, axis=1)
    den = np.nansum(weights_arr * ~np.isnan(donors_mat), axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        imputed_weighted = np.where(den > 0, num / den, np.nan)
    # Fallback: sklearn np.ma.average uses unweighted mean when den==0
    valid_vals = ~np.isnan(donors_mat)
    n_valid = valid_vals.sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        imputed_fallback = np.where(
            n_valid > 0,
            np.where(valid_vals, donors_mat, 0.0).sum(axis=1)
            / np.maximum(n_valid, 1),
            np.nan)
    imputed = np.where(den > 0, imputed_weighted, imputed_fallback)
    Q_out[receiver_idx, j] = imputed


# ====================================================================
# Public fit
# ====================================================================

def fit_knn_imputer(
    df,
    X_cols,
    *,
    k: int = 5,
    weights: str = "uniform",
    spill_path=None,
    batch_size: Optional[int] = None,
    memory_guard=None,
) -> KNNImputerResult:
    """Fit KNNImputer (sklearn parity, OOC in n).

    Args:
      df: CadwDataFrame with X_cols numeric (may contain NaN/None).
      X_cols: list[str].
      k: number of donors (uniform: mean of k; distance: 1/d weighted).
      weights: "uniform" (mean) | "distance" (1/d; 0-dist -> 1.0 hard-lock,
        other weights 0, sklearn parity).
      spill_path: explicit dir (default: <df._spill_dir>/knn_imputer_<uuid>).
        Note: fit always saves training state (imputer without transform
        has no value; caller must release_train_state() when done).
      batch_size, memory_guard: standard.

    Returns KNNImputerResult. All-NaN training columns are DROPPED
    (sklearn behavior); use result.X_cols_dropped to inspect.
    """
    if not X_cols:
        raise ValueError("fit_knn_imputer: X_cols is empty")
    if k < 1:
        raise ValueError(f"fit_knn_imputer: k must be >= 1; got {k}")
    if weights not in ("uniform", "distance"):
        raise ValueError(
            f"fit_knn_imputer: weights must be 'uniform'|'distance'; "
            f"got {weights!r}")
    missing = [c for c in X_cols if c not in df.columns]
    if missing:
        raise KeyError(
            f"fit_knn_imputer: columns missing: {missing}; "
            f"available: {df.columns}")

    mg = memory_guard or getattr(df, "_memory_guard", None)
    n_total = int(df.count())
    if n_total < 2:
        raise ValueError(
            f"fit_knn_imputer: need n >= 2; got n={n_total}")
    d_full = len(X_cols)
    if batch_size is None:
        batch_size = max(1, min(n_total, 1000))
    batch_size = max(1, min(int(batch_size), n_total))

    # Spill dir
    if spill_path is not None:
        fit_dir = Path(spill_path)
    else:
        fit_dir = (Path(df._spill_dir)
                   / f"knn_imputer_{uuid.uuid4().hex[:8]}")
    fit_dir.mkdir(parents=True, exist_ok=True)

    # Pass 1: X -> memmap (keep NaN)
    X_path = fit_dir / "X.bin"
    X_mm = np.memmap(str(X_path), dtype=np.float64, mode="w+",
                     shape=(n_total, d_full))
    row = 0
    for b in df._iter_filtered_batches(batch_size=batch_size):
        if mg is not None and hasattr(mg, "check_batch"):
            mg.check_batch(b, name="knn_imputer.X", extra_factor=2.0)
        n_b = b.num_rows
        X_mm[row:row + n_b] = _batch_to_X(b, X_cols)
        row += n_b
    if row != n_total:
        raise RuntimeError(
            f"fit_knn_imputer: X rows mismatch ({row} != {n_total})")
    X_mm.flush()

    # Detect all-NaN columns (fit_nan_counts)
    nan_counts = np.zeros(d_full, dtype=np.int64)
    for s in range(0, n_total, batch_size):
        e = min(s + batch_size, n_total)
        block = np.asarray(X_mm[s:e, :])
        nan_counts += np.isnan(block).sum(axis=0)
    dropped_idx = [j for j in range(d_full) if nan_counts[j] == n_total]
    kept_idx = [j for j in range(d_full) if nan_counts[j] < n_total]

    X_cols_kept = [X_cols[j] for j in kept_idx]
    X_cols_dropped = [X_cols[j] for j in dropped_idx]

    if not X_cols_kept:
        X_mm.flush()
        del X_mm
        shutil.rmtree(fit_dir, ignore_errors=True)
        raise ValueError(
            f"fit_knn_imputer: all X_cols are all-NaN; nothing to impute "
            f"(all dropped).")

    # Rewrite X_mm as (n_train, d_kept) — subset kept columns; drop rest.
    # For simplicity: keep original (n, d_full) file + save kept_idx in meta.
    # Actually transform needs kept-columns only; simpler to re-write:
    if len(kept_idx) < d_full:
        X_kept_path = fit_dir / "X_kept.bin"
        X_kept_mm = np.memmap(str(X_kept_path), dtype=np.float64,
                              mode="w+",
                              shape=(n_total, len(kept_idx)))
        for s in range(0, n_total, batch_size):
            e = min(s + batch_size, n_total)
            X_kept_mm[s:e] = np.asarray(X_mm[s:e, :])[:, kept_idx]
        X_kept_mm.flush()
        del X_kept_mm
        # Replace X.bin with X_kept.bin content
        try:
            X_path.unlink()
        except FileNotFoundError:
            pass
        X_kept_path.rename(X_path)
    X_mm.flush()
    del X_mm

    d_kept = len(kept_idx)
    nan_counts_kept = nan_counts[kept_idx]

    result = KNNImputerResult(
        train_spill_path=fit_dir,
        X_cols_kept=X_cols_kept,
        X_cols_dropped=X_cols_dropped,
        fit_nan_counts=nan_counts_kept,
        k=int(k),
        weights=weights,
        n_train=int(n_total),
        is_spilled=True,
    )

    import warnings as _warnings
    if X_cols_dropped:
        _warnings.warn(
            f"fit_knn_imputer: dropped {len(X_cols_dropped)} all-NaN "
            f"training column(s): {X_cols_dropped}. Output schema = "
            f"{X_cols_kept} (sklearn KNNImputer behavior).",
            stacklevel=2,
        )

    try:
        log_fit("knn_imputer", state_bytes=result.state_nbytes())
    except Exception:
        pass

    return result

class KNNImputer(StatefulTransformer):
    """Out-of-core k-Nearest Neighbors imputer step (sklearn parity; Pattern A — inline).

    - fit(df, target=None) -> self: collects donor matrix `X_train_` (preserving NaNs),
      drops all-NaN columns (recording `X_cols_kept_` and `X_cols_dropped_`), and
      stores `fit_nan_counts_`.
    - transform(df) -> CadwDataFrame: streams batches out-of-core, imputes NaNs in
      `X_cols_kept_` via partial-distance kNN (`nan_sq_dists`), and drops
      `X_cols_dropped_` while preserving any non-feature columns (such as target).
    - to_dict() / from_dict(d) — self-contained JSON state serialization.
    """
    cadw_function = "fit_knn_imputer"

    __slots__ = (
        "_X_cols",
        "_k",
        "_weights",
        "_batch_size",
        "_X_train",
        "_X_cols_kept",
        "_X_cols_dropped",
        "_fit_nan_counts",
        "_n_train",
    )

    def __init__(
        self,
        X_cols: Optional[Sequence[str] | str] = None,
        *,
        k: int = 5,
        weights: str = "uniform",
        batch_size: Optional[int] = None,
    ) -> None:
        if int(k) < 1:
            raise ValueError(f"KNNImputer: k must be >= 1; got {k}")
        if weights not in ("uniform", "distance"):
            raise ValueError(
                f"KNNImputer: weights must be 'uniform'|'distance'; got {weights!r}"
            )
        if isinstance(X_cols, str):
            self._X_cols: Optional[list[str]] = [X_cols]
        elif X_cols is not None:
            self._X_cols = list(X_cols)
        else:
            self._X_cols = None

        self._k = int(k)
        self._weights = str(weights)
        self._batch_size = batch_size

        self._X_train: Optional[np.ndarray] = None
        self._X_cols_kept: list[str] = []
        self._X_cols_dropped: list[str] = []
        self._fit_nan_counts: Optional[np.ndarray] = None
        self._n_train: int = 0

    @property
    def X_cols_kept_(self) -> list[str]:
        return list(self._X_cols_kept)

    @property
    def X_cols_dropped_(self) -> list[str]:
        return list(self._X_cols_dropped)

    @property
    def fit_nan_counts_(self) -> Optional[np.ndarray]:
        return self._fit_nan_counts

    @property
    def n_train_(self) -> int:
        return self._n_train

    def _resolve_cols(self, df, target=None) -> list[str]:
        if self._X_cols is not None:
            cols = list(self._X_cols)
        else:
            orig_schema = df._dataset.schema
            assert orig_schema is not None
            cols = []
            for c in df._columns:
                if target is not None and c == target:
                    continue
                t = orig_schema.field(c).type
                if pa.types.is_integer(t) or pa.types.is_floating(t):
                    cols.append(c)
        if not cols:
            raise ValueError("KNNImputer: X_cols is empty")
        missing = [c for c in cols if c not in df._columns]
        if missing:
            raise KeyError(
                f"KNNImputer: columns missing: {missing}; available: {df._columns}"
            )
        return cols

    def fit(self, df, target=None, *, memory_guard: Optional[MemoryGuard] = None):
        cols = self._resolve_cols(df, target=target)
        self._X_cols = cols
        mg = memory_guard if memory_guard is not None else getattr(df, "_memory_guard", None)

        res = fit_knn_imputer(
            df,
            cols,
            k=self._k,
            weights=self._weights,
            batch_size=self._batch_size,
            memory_guard=mg,
        )
        try:
            assert res.train_spill_path is not None
            fit_dir = Path(res.train_spill_path)
            d_kept = len(res.X_cols_kept)
            n_train = int(res.n_train)
            if mg is not None and hasattr(mg, "check_state"):
                mg.check_state(n_train * d_kept * 8, name="knn_imputer.step_state")
            X_mm = np.memmap(
                str(fit_dir / "X.bin"),
                dtype=np.float64,
                mode="r",
                shape=(n_train, d_kept),
            )
            self._X_train = np.array(X_mm, dtype=np.float64, copy=True)
            del X_mm
            self._X_cols_kept = list(res.X_cols_kept)
            self._X_cols_dropped = list(res.X_cols_dropped)
            self._fit_nan_counts = np.asarray(res.fit_nan_counts, dtype=np.int64).copy()
            self._n_train = n_train
            self._fitted_ = True
        finally:
            res.release_train_state()

        try:
            log_fit("knn_imputer", state_bytes=self.state_bytes())
        except Exception:
            pass
        return self

    def transform(self, df):
        self._ensure_ready_for("transform")
        assert self._X_train is not None and self._X_cols is not None
        self._ensure_input_columns(
            self._X_cols_kept, df._columns, operation="transform"
        )

        kept_cols = list(self._X_cols_kept)
        dropped_set = set(self._X_cols_dropped)
        feat_set = set(self._X_cols)
        d_kept = len(kept_cols)
        k = self._k
        weights = self._weights
        X_train = self._X_train

        out_cols: list[str] = []
        kept_inserted = False
        for c in df._columns:
            if c in dropped_set:
                continue
            if c in feat_set:
                if not kept_inserted:
                    out_cols.extend(kept_cols)
                    kept_inserted = True
            else:
                out_cols.append(c)
        if not kept_inserted:
            out_cols.extend(kept_cols)

        orig_schema = df._dataset.schema
        assert orig_schema is not None
        kept_set = set(kept_cols)
        out_fields = [
            pa.field(c, pa.float64()) if c in kept_set else orig_schema.field(c)
            for c in out_cols
        ]
        out_schema = pa.schema(out_fields)

        n_q = int(df.count())
        mg = getattr(df, "_memory_guard", None)
        if self._batch_size is not None:
            bsz = max(1, int(self._batch_size))
        else:
            try:
                avail = mg.available_bytes() if mg is not None else 8 << 20
            except Exception:
                avail = 8 << 20
            target_b = min(8 << 20, max(1024, int(avail) // 20))
            bsz = max(1, target_b // max(1, (d_kept + k + 4) * 16))
            if n_q > 0:
                bsz = min(int(bsz), n_q)

        def _iter_imputed():
            for qb in df._iter_filtered_batches(batch_size=bsz):
                if mg is not None and hasattr(mg, "check_batch"):
                    mg.check_batch(qb, name="knn_imputer.Q", extra_factor=2.0)
                Q = _batch_to_X(qb, kept_cols)
                Q_out = Q.copy()
                for j_kept in range(d_kept):
                    _impute_col_in_Q_batch(
                        Q_out, Q, j_kept, X_train, k, weights, mg
                    )
                imputed_map = {
                    kept_cols[j]: pa.array(Q_out[:, j], type=pa.float64())
                    for j in range(d_kept)
                }
                arrays = [
                    imputed_map[c] if c in imputed_map else qb.column(c)
                    for c in out_cols
                ]
                yield pa.RecordBatch.from_arrays(arrays, schema=out_schema)

        new_ds = Dataset.from_batches(
            out_schema, _iter_imputed(), df._new_dataset_dir()
        )
        return df.__class__(
            new_ds,
            memory_guard=df._memory_guard,
            spill_dir=df._spill_dir,
        )

    def estimate_state_bytes(self, dc) -> int:
        from cadw.core.yaml_formula_model import estimate_card_state_bytes

        d = len(self._X_cols) if self._X_cols is not None else max(1, len(dc.schema))
        try:
            return int(
                estimate_card_state_bytes(
                    "fit_knn_imputer", dc, d_override=d, k=self._k
                )
            )
        except KeyError:
            n = max(1, int(dc.n_rows))
            return int(256 + n * d * 8 + d * 8)

    def state_bytes(self) -> int:
        if not self._fitted_ or self._X_train is None or self._fit_nan_counts is None:
            return 0
        cols_b = sum(8 + len(c) for c in self._X_cols_kept) + sum(
            8 + len(c) for c in self._X_cols_dropped
        )
        return int(
            256
            + self._X_train.nbytes
            + self._fit_nan_counts.nbytes
            + cols_b
        )

    def to_dict(self) -> dict:
        return {
            "X_cols": self._X_cols,
            "k": self._k,
            "weights": self._weights,
            "batch_size": self._batch_size,
            "X_cols_kept": list(self._X_cols_kept),
            "X_cols_dropped": list(self._X_cols_dropped),
            "fit_nan_counts": (
                self._fit_nan_counts.tolist()
                if self._fit_nan_counts is not None
                else None
            ),
            "n_train": self._n_train,
            "X_train": self._X_train.tolist() if self._X_train is not None else None,
            "fitted": bool(self._fitted_),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "KNNImputer":
        obj = cls(
            X_cols=d.get("X_cols"),
            k=d.get("k", 5),
            weights=d.get("weights", "uniform"),
            batch_size=d.get("batch_size"),
        )
        if d.get("fitted") and d.get("X_train") is not None:
            obj._X_train = np.asarray(d["X_train"], dtype=np.float64)
            obj._X_cols_kept = list(d.get("X_cols_kept", []))
            obj._X_cols_dropped = list(d.get("X_cols_dropped", []))
            obj._fit_nan_counts = np.asarray(
                d.get("fit_nan_counts", np.zeros(len(obj._X_cols_kept), dtype=np.int64)),
                dtype=np.int64,
            )
            obj._n_train = int(d.get("n_train", len(obj._X_train)))
            obj._fitted_ = True
        return obj


def _register_knn_imputer():
    """Register KNNImputer with Pipeline step registry."""
    try:
        from cadw.pipeline import register_step_type
    except Exception:
        return
    try:
        register_step_type(KNNImputer.__name__, KNNImputer)
    except Exception:
        pass


_register_knn_imputer()

# ==================== GroupImputer ====================

"""GroupImputer — fit-learned conditional (per-category) out-of-core imputation."""

from typing import Any, Optional, Sequence

import numpy as np
import pyarrow as pa

from cadw.core.memory_guard import MemoryGuard
from cadw.dataset import Dataset
from cadw.steps.base import StatefulTransformer

_HEADER_BYTES = 256
_VALID_GROUP_STRATEGIES = frozenset({"mean", "median", "most_frequent"})

class GroupImputer(StatefulTransformer):
    """Conditional per-group imputation Step with global fallback and optional missingness indicators."""

    is_barrier = True
    _streamable = False
    cadw_function = "GroupImputer"

    def __init__(
        self,
        columns: Optional[Sequence[str] | str] = None,
        *,
        group_cols: Sequence[str] | str,
        strategy: str = "median",
        add_indicator: bool = False,
    ) -> None:
        if strategy not in _VALID_GROUP_STRATEGIES:
            raise ValueError(f"GroupImputer: strategy must be one of {sorted(_VALID_GROUP_STRATEGIES)}; got {strategy!r}")
        self.group_cols = [group_cols] if isinstance(group_cols, str) else list(group_cols)
        if not self.group_cols:
            raise ValueError("GroupImputer: group_cols must be non-empty")
        if isinstance(columns, str):
            self.columns: Optional[list[str]] = [columns]
        elif columns is not None:
            self.columns = list(columns)
        else:
            self.columns = None
        self.strategy = str(strategy)
        self.add_indicator = bool(add_indicator)
        self._group_fill_: dict[str, dict[tuple[Any, ...], Any]] = {}
        self._global_fill_: dict[str, Any] = {}

    def _resolve_cols(self, df) -> list[str]:
        gset = set(self.group_cols)
        if self.columns is not None:
            for c in self.columns:
                if c not in df.columns:
                    raise KeyError(f"GroupImputer: unknown column {c!r}")
            return list(self.columns)
        schema = df._dataset.schema
        assert schema is not None
        if self.strategy in ("mean", "median"):
            return [
                c for c in df.columns
                if c not in gset and (pa.types.is_integer(schema.field(c).type) or pa.types.is_floating(schema.field(c).type))
            ]
        return [c for c in df.columns if c not in gset]

    def fit(self, df, target=None, *, memory_guard: Optional[MemoryGuard] = None):
        mg = memory_guard if memory_guard is not None else getattr(df, "_memory_guard", None) or MemoryGuard(max_memory_mb=64)
        for gc in self.group_cols:
            if gc not in df.columns:
                raise KeyError(f"GroupImputer: group_col {gc!r} not in {df.columns}")

        cols = self._resolve_cols(df)
        self.columns = cols
        self._group_fill_ = {c: {} for c in cols}
        self._global_fill_ = {}

        for c in cols:
            non_null = df.select([*self.group_cols, c])[df[c].notnull()]
            if non_null.count() == 0:
                self._global_fill_[c] = 0.0 if self.strategy in ("mean", "median") else ""
                continue

            if self.strategy == "mean":
                self._global_fill_[c] = float(non_null.mean(c))
                sorted_df = non_null.sort_values(self.group_cols, ascending=True)
                cur_key_mean: Optional[tuple[Any, ...]] = None
                cur_sum = 0.0
                cur_cnt = 0
                for b in sorted_df._iter_filtered_batches():
                    mg.check_batch(b, name="group_imputer.fit_mean", extra_factor=1.2)
                    g_cols_b = [b.column(gc).to_pylist() for gc in self.group_cols]
                    vals_b = b.column(c).to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
                    for r_key, v in zip(zip(*g_cols_b), vals_b):
                        if np.isnan(v):
                            continue
                        k_tup = tuple(r_key)
                        if k_tup != cur_key_mean:
                            if cur_key_mean is not None and cur_cnt > 0:
                                self._group_fill_[c][cur_key_mean] = cur_sum / cur_cnt
                            cur_key_mean = k_tup
                            cur_sum = float(v)
                            cur_cnt = 1
                        else:
                            cur_sum += float(v)
                            cur_cnt += 1
                if cur_key_mean is not None and cur_cnt > 0:
                    self._group_fill_[c][cur_key_mean] = cur_sum / cur_cnt
            elif self.strategy == "median":
                q_glob = non_null.quantile(c, 0.5)
                self._global_fill_[c] = float(q_glob[0] if isinstance(q_glob, list) else q_glob)
                sorted_df = non_null.sort_values([*self.group_cols, c], ascending=True)
                # Pass 1: streaming group counts over sorted stream (O(n_groups) state)
                grp_sizes: dict[tuple[Any, ...], int] = {}
                cur_k: Optional[tuple[Any, ...]] = None
                cur_n = 0
                for b in sorted_df._iter_filtered_batches():
                    mg.check_batch(b, name="group_imputer.fit_median_cnt", extra_factor=1.2)
                    g_cols_b = [b.column(gc).to_pylist() for gc in self.group_cols]
                    vals_b = b.column(c).to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
                    for r_key, v in zip(zip(*g_cols_b), vals_b):
                        if np.isnan(v):
                            continue
                        k_tup = tuple(r_key)
                        if k_tup != cur_k:
                            if cur_k is not None:
                                grp_sizes[cur_k] = cur_n
                            cur_k = k_tup
                            cur_n = 1
                        else:
                            cur_n += 1
                if cur_k is not None:
                    grp_sizes[cur_k] = cur_n

                # Pass 2: O(1)-per-group streaming extraction of middle order statistics
                pos_in_grp: dict[tuple[Any, ...], int] = {}
                lo_val: dict[tuple[Any, ...], float] = {}
                for b in sorted_df._iter_filtered_batches():
                    mg.check_batch(b, name="group_imputer.fit_median", extra_factor=1.2)
                    g_cols_b = [b.column(gc).to_pylist() for gc in self.group_cols]
                    vals_b = b.column(c).to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
                    for r_key, v in zip(zip(*g_cols_b), vals_b):
                        if np.isnan(v):
                            continue
                        k_tup = tuple(r_key)
                        sz = grp_sizes.get(k_tup, 0)
                        if sz <= 0:
                            continue
                        idx = pos_in_grp.get(k_tup, 0)
                        pos_in_grp[k_tup] = idx + 1
                        if idx == (sz - 1) // 2:
                            lo_val[k_tup] = float(v)
                        if idx == sz // 2:
                            self._group_fill_[c][k_tup] = 0.5 * (lo_val.get(k_tup, float(v)) + float(v))
            else:
                vc = non_null.value_counts(c)
                self._global_fill_[c] = vc.column(0).to_pylist()[0]
                # O(1)-per-group streaming run-length mode over external-sorted (group_cols, c)
                sorted_df = non_null.sort_values([*self.group_cols, c], ascending=True)
                cur_key: Optional[tuple[Any, ...]] = None
                cur_val: Any = None
                cur_run = 0
                best_val: Any = None
                best_run = 0
                for b in sorted_df._iter_filtered_batches():
                    mg.check_batch(b, name="group_imputer.fit_mode", extra_factor=1.2)
                    g_cols_b = [b.column(gc).to_pylist() for gc in self.group_cols]
                    vals_b = b.column(c).to_pylist()
                    for r_key, v in zip(zip(*g_cols_b), vals_b):
                        if v is None:
                            continue
                        k_tup = tuple(r_key)
                        if k_tup != cur_key:
                            if cur_key is not None and best_run > 0:
                                self._group_fill_[c][cur_key] = best_val
                            cur_key = k_tup
                            cur_val = v
                            cur_run = 1
                            best_val = v
                            best_run = 1
                        elif v == cur_val:
                            cur_run += 1
                            if cur_run > best_run:
                                best_run = cur_run
                                best_val = v
                        else:
                            cur_val = v
                            cur_run = 1
                if cur_key is not None and best_run > 0:
                    self._group_fill_[c][cur_key] = best_val

        mg.check_state(self.estimate_state_bytes(), name="group_imputer.state")
        self._fitted_ = True
        return self

    def transform(self, df):
        if not getattr(self, "_fitted_", False):
            raise RuntimeError("GroupImputer: call fit() before transform()")
        from cadw import CadwDataFrame

        mg = getattr(df, "_memory_guard", None) or MemoryGuard(max_memory_mb=64)
        cols = self._resolve_cols(df)
        target_set = set(cols)
        schema = df._dataset.schema
        assert schema is not None

        def _impute_batch(b: pa.RecordBatch) -> tuple[list[pa.Array], list[pa.Array]]:
            g_cols_b = [b.column(gc).to_pylist() for gc in self.group_cols]
            group_keys = [tuple(rk) for rk in zip(*g_cols_b)]
            mod_arrays: list[pa.Array] = []
            ind_arrays: list[pa.Array] = []
            for c in cols:
                raw_list = b.column(c).to_pylist()
                g_map = self._group_fill_.get(c, {})
                glob_v = self._global_fill_[c]
                ftype = schema.field(c).type
                if pa.types.is_null(ftype):
                    ftype = pa.scalar(glob_v).type
                out_list = []
                ind_list = []
                for k_tup, v in zip(group_keys, raw_list):
                    is_miss = v is None or (isinstance(v, float) and np.isnan(v))
                    ind_list.append(1 if is_miss else 0)
                    out_list.append(g_map.get(k_tup, glob_v) if is_miss else v)
                mod_arrays.append(pa.array(out_list, type=ftype))
                if self.add_indicator:
                    ind_arrays.append(pa.array(ind_list, type=pa.int8()))
            return mod_arrays, ind_arrays

        ind_fields = [pa.field(f"{c}_isna", pa.int8()) for c in cols] if self.add_indicator else []
        base_fields = [
            pa.field(c, pa.scalar(self._global_fill_[c]).type, nullable=True)
            if (c in self._global_fill_ and pa.types.is_null(schema.field(c).type))
            else schema.field(c)
            for c in df._columns
        ]
        out_schema = pa.schema(base_fields + ind_fields)

        def _iter_full():
            for b in df._iter_filtered_batches():
                mg.check_batch(b, name="group_imputer.transform", extra_factor=1.2)
                mod_arrs, ind_arrs = _impute_batch(b)
                mod_by_name = dict(zip(cols, mod_arrs))
                arrays = [mod_by_name[c] if c in target_set else b.column(c) for c in df._columns]
                arrays.extend(ind_arrs)
                yield pa.RecordBatch.from_arrays(arrays, schema=out_schema)

        ds = Dataset.from_batches(out_schema, _iter_full(), df._new_dataset_dir())
        return CadwDataFrame(ds, memory_guard=mg, spill_dir=getattr(df, "_spill_dir", None))

    def estimate_state_bytes(self, dc=None) -> int:
        n_entries = sum(len(m) for m in self._group_fill_.values())
        return _HEADER_BYTES + n_entries * 64 + len(self._global_fill_) * 32

    def to_dict(self) -> dict[str, Any]:
        ser_groups = {
            c: [[list(k), v] for k, v in m.items()]
            for c, m in self._group_fill_.items()
        }
        return {
            "columns": list(self.columns) if self.columns is not None else None,
            "group_cols": list(self.group_cols),
            "strategy": self.strategy,
            "add_indicator": self.add_indicator,
            "group_fill": ser_groups,
            "global_fill": dict(self._global_fill_),
            "fitted": bool(getattr(self, "_fitted_", False)),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "GroupImputer":
        if "state" in d and isinstance(d["state"], dict):
            d = {**d, **d["state"]}
        obj = cls(
            columns=d.get("columns"),
            group_cols=d["group_cols"],
            strategy=d.get("strategy", "median"),
            add_indicator=bool(d.get("add_indicator", False)),
        )
        obj._group_fill_ = {
            c: {tuple(k): v for k, v in pairs}
            for c, pairs in d.get("group_fill", {}).items()
        }
        obj._global_fill_ = dict(d.get("global_fill", {}))
        obj._fitted_ = bool(d.get("fitted", False))
        return obj

from cadw.pipeline import register_step_type as _register_step_type
_register_step_type("GroupImputer", GroupImputer)

# ==================== IterativeImputer ====================

"""IterativeImputer — out-of-core MICE multivariate chained-equations imputation."""

from typing import Any, Optional, Sequence

import numpy as np
import pyarrow as pa

from cadw.core.memory_guard import MemoryGuard
from cadw.dataset import Dataset
from cadw.ml.cadwboost import CADWBoostRegressor
from cadw.ml.linear import LinearRegressor
from cadw.steps.base import StatefulTransformer

_HEADER_BYTES = 256

class IterativeImputer(StatefulTransformer):
    """Out-of-core MICE multivariate imputer using LinearRegressor or CADWBoostRegressor."""

    is_barrier = True
    _streamable = False
    cadw_function = "IterativeImputer"

    def __init__(
        self,
        columns: Optional[Sequence[str] | str] = None,
        *,
        estimator: str = "linear",
        max_iter: int = 3,
        add_indicator: bool = False,
        alpha: float = 1.0,
    ) -> None:
        if estimator not in ("linear", "cadwboost"):
            raise ValueError(f"IterativeImputer: estimator must be 'linear' or 'cadwboost'; got {estimator!r}")
        if int(max_iter) < 1:
            raise ValueError(f"IterativeImputer: max_iter must be >= 1; got {max_iter}")
        if isinstance(columns, str):
            self.columns: Optional[list[str]] = [columns]
        elif columns is not None:
            self.columns = list(columns)
        else:
            self.columns = None
        self.estimator = str(estimator)
        self.max_iter = int(max_iter)
        self.add_indicator = bool(add_indicator)
        self.alpha = float(alpha)
        self._init_medians_: dict[str, float] = {}
        self._models_: list[tuple[str, list[str], Any]] = []

    def _resolve_cols(self, df) -> list[str]:
        if self.columns is not None:
            for c in self.columns:
                if c not in df.columns:
                    raise KeyError(f"IterativeImputer: unknown column {c!r}")
            return list(self.columns)
        schema = df._dataset.schema
        assert schema is not None
        return [
            c for c in df.columns
            if pa.types.is_integer(schema.field(c).type) or pa.types.is_floating(schema.field(c).type)
        ]

    def _make_regressor(self, feat_cols: list[str], target_col: str) -> Any:
        if self.estimator == "cadwboost":
            return CADWBoostRegressor(n_estimators=20, max_depth=3, learning_rate=0.1, reg_lambda=self.alpha)
        return LinearRegressor(feat_cols, y_col=target_col, alpha=self.alpha)

    def _fill_init_medians(self, df):
        cur = df
        for col_n, med_v in self._init_medians_.items():
            cur = cur.fillna(med_v, columns=[col_n])
        return cur

    def fit(self, df, target=None, *, memory_guard: Optional[MemoryGuard] = None):
        mg = memory_guard if memory_guard is not None else getattr(df, "_memory_guard", None) or MemoryGuard(max_memory_mb=64)
        cols = self._resolve_cols(df)
        self.columns = cols
        if len(cols) < 2:
            raise ValueError("IterativeImputer: requires at least 2 numeric columns")

        self._init_medians_ = {}
        for c in cols:
            nn = df[df[c].notnull()]
            if nn.count() > 0:
                qv = nn.quantile(c, 0.5)
                self._init_medians_[c] = float(qv[0] if isinstance(qv, list) else qv)
            else:
                self._init_medians_[c] = 0.0

        work_df = self._fill_init_medians(df)
        fitted_chain: list[tuple[str, list[str], Any]] = []

        for _it in range(self.max_iter):
            fitted_chain = []
            for c in cols:
                feat_cols = [f for f in cols if f != c]
                obs_df = df[df[c].notnull()]
                if obs_df.count() < 2:
                    continue
                # Train regressor on observed rows using current imputed predictors
                train_view = work_df[df[c].notnull()]
                reg = self._make_regressor(feat_cols, c)
                try:
                    reg.fit(train_view, target=c, memory_guard=mg)
                except TypeError:
                    reg.fit(train_view, target=c)
                fitted_chain.append((c, feat_cols, reg))
                work_df = self._apply_single_column(df, work_df, c, reg, mg)

        self._models_ = fitted_chain
        mg.check_state(self.estimate_state_bytes(), name="iterative_imputer.state")
        self._fitted_ = True
        return self

    def _apply_single_column(self, orig_df, cur_df, col: str, reg: Any, mg: MemoryGuard):
        from cadw import CadwDataFrame

        pred_df = reg.predict(cur_df)
        pred_col = pred_df._columns[-1]
        out_schema = pa.schema([
            pa.field(c, pa.float64(), nullable=True) if c == col else cur_df._dataset.schema.field(c)
            for c in cur_df._columns
        ])

        def _iter_merged():
            for b_orig, b_cur, b_pred in zip(
                orig_df._iter_filtered_batches(),
                cur_df._iter_filtered_batches(),
                pred_df._iter_filtered_batches(),
            ):
                mg.check_batch(b_cur, name="iterative_imputer.step", extra_factor=2.5)
                raw = b_orig.column(col).to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
                cur_v = b_cur.column(col).to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
                pr_v = b_pred.column(pred_col).to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
                miss = np.isnan(raw)
                filled = np.where(miss, pr_v, cur_v)
                arrays = [pa.array(filled, type=pa.float64()) if c == col else b_cur.column(c) for c in cur_df._columns]
                yield pa.RecordBatch.from_arrays(arrays, schema=out_schema)

        ds = Dataset.from_batches(out_schema, _iter_merged(), cur_df._new_dataset_dir())
        return CadwDataFrame(ds, memory_guard=mg, spill_dir=getattr(cur_df, "_spill_dir", None))

    def transform(self, df):
        if not getattr(self, "_fitted_", False):
            raise RuntimeError("IterativeImputer: call fit() before transform()")
        from cadw import CadwDataFrame

        mg = getattr(df, "_memory_guard", None) or MemoryGuard(max_memory_mb=64)
        cols = self._resolve_cols(df)
        cur_df = self._fill_init_medians(df)

        for col, _feat_cols, reg in self._models_:
            cur_df = self._apply_single_column(df, cur_df, col, reg, mg)

        if not self.add_indicator:
            return cur_df

        ind_fields = [pa.field(f"{c}_isna", pa.int8()) for c in cols]
        out_schema = pa.schema(list(cur_df._dataset.schema) + ind_fields)

        def _iter_with_ind():
            for b_orig, b_cur in zip(df._iter_filtered_batches(), cur_df._iter_filtered_batches()):
                mg.check_batch(b_cur, name="iterative_imputer.indicator", extra_factor=2.0)
                arrays = [b_cur.column(c) for c in cur_df._columns]
                for c in cols:
                    arr = b_orig.column(c).to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
                    arrays.append(pa.array(np.isnan(arr).astype(np.int8), type=pa.int8()))
                yield pa.RecordBatch.from_arrays(arrays, schema=out_schema)

        ds = Dataset.from_batches(out_schema, _iter_with_ind(), cur_df._new_dataset_dir())
        return CadwDataFrame(ds, memory_guard=mg, spill_dir=getattr(df, "_spill_dir", None))

    def estimate_state_bytes(self, dc=None) -> int:
        d = max(1, len(self.columns or []))
        per_m = 65_536 if self.estimator == "cadwboost" else (d * d * 8 + d * 8 + 128)
        return _HEADER_BYTES + len(self._models_) * per_m

    def to_dict(self) -> dict[str, Any]:
        return {
            "columns": list(self.columns) if self.columns is not None else None,
            "estimator": self.estimator,
            "max_iter": self.max_iter,
            "add_indicator": self.add_indicator,
            "alpha": self.alpha,
            "init_medians": dict(self._init_medians_),
            "models": [[c, fcols, m.to_dict()] for c, fcols, m in self._models_],
            "fitted": bool(getattr(self, "_fitted_", False)),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "IterativeImputer":
        if "state" in d and isinstance(d["state"], dict):
            d = {**d, **d["state"]}
        est_kind = str(d.get("estimator", "linear"))
        obj = cls(
            columns=d.get("columns"),
            estimator=est_kind,
            max_iter=int(d.get("max_iter", 3)),
            add_indicator=bool(d.get("add_indicator", False)),
            alpha=float(d.get("alpha", 1.0)),
        )
        obj._init_medians_ = dict(d.get("init_medians", {}))
        reg_cls = CADWBoostRegressor if est_kind == "cadwboost" else LinearRegressor
        obj._models_ = [(c, list(fcols), reg_cls.from_dict(md)) for c, fcols, md in d.get("models", [])]
        obj._fitted_ = bool(d.get("fitted", False))
        return obj

from cadw.pipeline import register_step_type as _register_step_type
_register_step_type("IterativeImputer", IterativeImputer)

# ==================== TimeSeriesImputer ====================

"""TimeSeriesImputer — out-of-core single and panel time-series gap imputation."""

from typing import Any, Optional, Sequence

import numpy as np
import pyarrow as pa

from cadw.core.memory_guard import MemoryGuard
from cadw.dataset import Dataset
from cadw.steps.base import StatefulTransformer

_HEADER_BYTES = 256
_VALID_TS_METHODS = frozenset({"linear", "time_aware", "pchip", "cubic", "nearest", "seasonal", "ffill", "bfill"})

class TimeSeriesImputer(StatefulTransformer):
    """Time-series & panel imputer supporting linear interpolation, ffill, bfill, and max gap `limit`."""

    is_barrier = True
    _streamable = False
    cadw_function = "TimeSeriesImputer"

    def __init__(
        self,
        columns: Optional[Sequence[str] | str] = None,
        *,
        time_col: str,
        group_col: Optional[str] = None,
        method: str = "linear",
        limit: Optional[int] = None,
        period: int = 1,
        fallback_fill: bool = True,
    ) -> None:
        if method not in _VALID_TS_METHODS:
            raise ValueError(f"TimeSeriesImputer: method must be one of {sorted(_VALID_TS_METHODS)}; got {method!r}")
        if not time_col or not isinstance(time_col, str):
            raise ValueError("TimeSeriesImputer: time_col must be a non-empty string")
        if limit is not None and int(limit) < 1:
            raise ValueError(f"TimeSeriesImputer: limit must be >= 1; got {limit}")
        if isinstance(columns, str):
            self.columns: Optional[list[str]] = [columns]
        elif columns is not None:
            self.columns = list(columns)
        else:
            self.columns = None
        self.time_col = str(time_col)
        self.group_col = group_col
        self.method = str(method)
        self.limit = int(limit) if limit is not None else None
        self.period = max(1, int(period))
        self.fallback_fill = bool(fallback_fill)
        self._col_medians_: dict[str, float] = {}

    def _resolve_cols(self, df) -> list[str]:
        skip = {self.time_col}
        if self.group_col is not None:
            skip.add(self.group_col)
        if self.columns is not None:
            for c in self.columns:
                if c not in df.columns:
                    raise KeyError(f"TimeSeriesImputer: unknown column {c!r}")
            return list(self.columns)
        schema = df._dataset.schema
        assert schema is not None
        return [
            c for c in df.columns
            if c not in skip and (pa.types.is_integer(schema.field(c).type) or pa.types.is_floating(schema.field(c).type))
        ]

    def fit(self, df, target=None, *, memory_guard: Optional[MemoryGuard] = None):
        if self.time_col not in df.columns:
            raise KeyError(f"TimeSeriesImputer: time_col {self.time_col!r} not in {df.columns}")
        if self.group_col is not None and self.group_col not in df.columns:
            raise KeyError(f"TimeSeriesImputer: group_col {self.group_col!r} not in {df.columns}")
        cols = self._resolve_cols(df)
        self.columns = cols
        self._col_medians_ = {}
        for c in cols:
            nn = df[df[c].notnull()]
            if nn.count() > 0:
                qv = nn.quantile(c, 0.5)
                self._col_medians_[c] = float(qv[0] if isinstance(qv, list) else qv)
            else:
                self._col_medians_[c] = 0.0
        self._fitted_ = True
        return self

    def _fill_1d_series(self, arr: np.ndarray, fallback: float, t_axis: Optional[np.ndarray] = None) -> np.ndarray:

        n = len(arr)
        out = arr.astype(np.float64, copy=True)
        isna = np.isnan(out)
        if not np.any(isna):
            return out
        if np.all(isna):
            return np.full(n, fallback, dtype=np.float64) if self.fallback_fill else out

        valid_idx = np.flatnonzero(~isna)
        x_all = t_axis if (t_axis is not None and len(t_axis) == n) else np.arange(n, dtype=np.float64)
        x_val = x_all[valid_idx]
        y_val = out[valid_idx]

        if self.method == "ffill":
            last_i = -1
            for i in range(n):
                if not isna[i]:
                    last_i = i
                elif last_i >= 0 and (self.limit is None or (i - last_i) <= self.limit):
                    out[i] = out[last_i]
        elif self.method == "bfill":
            next_i = -1
            for i in range(n - 1, -1, -1):
                if not isna[i]:
                    next_i = i
                elif next_i >= 0 and (self.limit is None or (next_i - i) <= self.limit):
                    out[i] = out[next_i]
        elif self.method == "seasonal":
            p = self.period
            for i in range(n):
                if not isna[i]:
                    continue
                if i - p >= 0 and not np.isnan(out[i - p]):
                    out[i] = out[i - p]
                elif i + p < n and not np.isnan(out[i + p]):
                    out[i] = out[i + p]
        else:
            if len(valid_idx) < 2 or self.method in ("linear", "time_aware"):
                xs = x_val if self.method == "time_aware" else valid_idx.astype(np.float64)
                xq = x_all if self.method == "time_aware" else np.arange(n, dtype=np.float64)
                interp_vals = np.interp(xq, xs, y_val)
            elif self.method == "pchip":
                # Fritsch-Carlson monotone piecewise cubic Hermite interpolation (pure NumPy)
                m = len(x_val)
                h = np.diff(x_val)
                delta = np.diff(y_val) / np.maximum(h, 1e-18)
                d = np.zeros(m, dtype=np.float64)
                if m == 2:
                    d[:] = delta[0]
                else:
                    for k in range(1, m - 1):
                        if delta[k - 1] * delta[k] > 0.0:
                            w1 = 2.0 * h[k] + h[k - 1]
                            w2 = h[k] + 2.0 * h[k - 1]
                            d[k] = (w1 + w2) / (w1 / delta[k - 1] + w2 / delta[k])
                    d[0] = ((2.0 * h[0] + h[1]) * delta[0] - h[0] * delta[1]) / max(h[0] + h[1], 1e-18)
                    if d[0] * delta[0] <= 0.0:
                        d[0] = 0.0
                    elif abs(d[0]) > 3.0 * abs(delta[0]):
                        d[0] = 3.0 * delta[0]
                    d[-1] = ((2.0 * h[-1] + h[-2]) * delta[-1] - h[-1] * delta[-2]) / max(h[-1] + h[-2], 1e-18)
                    if d[-1] * delta[-1] <= 0.0:
                        d[-1] = 0.0
                    elif abs(d[-1]) > 3.0 * abs(delta[-1]):
                        d[-1] = 3.0 * delta[-1]
                idx = np.clip(np.searchsorted(x_val, x_all, side="right") - 1, 0, m - 2)
                hk = h[idx]
                t = (x_all - x_val[idx]) / np.maximum(hk, 1e-18)
                t2 = t * t
                t3 = t2 * t
                h00 = 2.0 * t3 - 3.0 * t2 + 1.0
                h10 = t3 - 2.0 * t2 + t
                h01 = -2.0 * t3 + 3.0 * t2
                h11 = t3 - t2
                interp_vals = h00 * y_val[idx] + h10 * hk * d[idx] + h01 * y_val[idx + 1] + h11 * hk * d[idx + 1]
                interp_vals[(x_all < x_val[0]) | (x_all > x_val[-1])] = np.nan
            elif self.method == "cubic" and len(valid_idx) >= 4:
                # Not-a-knot cubic spline matching scipy.interpolate.CubicSpline (pure NumPy)
                m = len(x_val)
                h = np.diff(x_val)
                A = np.zeros((m, m), dtype=np.float64)
                rhs = np.zeros(m, dtype=np.float64)
                # Not-a-knot left: h[1]*c[0] - (h[0]+h[1])*c[1] + h[0]*c[2] = 0
                A[0, 0] = h[1]
                A[0, 1] = -(h[0] + h[1])
                A[0, 2] = h[0]
                for i in range(1, m - 1):
                    A[i, i - 1] = h[i - 1]
                    A[i, i] = 2.0 * (h[i - 1] + h[i])
                    A[i, i + 1] = h[i]
                    rhs[i] = 3.0 * ((y_val[i + 1] - y_val[i]) / h[i] - (y_val[i] - y_val[i - 1]) / h[i - 1])
                # Not-a-knot right: h[-1]*c[-3] - (h[-2]+h[-1])*c[-2] + h[-2]*c[-1] = 0
                A[m - 1, m - 3] = h[-1]
                A[m - 1, m - 2] = -(h[-2] + h[-1])
                A[m - 1, m - 1] = h[-2]
                c_s = np.linalg.solve(A, rhs)
                b_s = (y_val[1:] - y_val[:-1]) / h - h * (c_s[1:] + 2.0 * c_s[:-1]) / 3.0
                d_s = (c_s[1:] - c_s[:-1]) / (3.0 * h)
                idx = np.clip(np.searchsorted(x_val, x_all, side="right") - 1, 0, m - 2)
                dx = x_all - x_val[idx]
                interp_vals = y_val[idx] + b_s[idx] * dx + c_s[idx] * (dx ** 2) + d_s[idx] * (dx ** 3)
                interp_vals[(x_all < x_val[0]) | (x_all > x_val[-1])] = np.nan
            else:
                pos = np.searchsorted(x_val, x_all, side="left")
                pos_hi = np.clip(pos, 0, len(x_val) - 1)
                pos_lo = np.clip(pos - 1, 0, len(x_val) - 1)
                use_lo = np.abs(x_all - x_val[pos_lo]) <= np.abs(x_val[pos_hi] - x_all)
                nearest_idx = np.where(use_lo, pos_lo, pos_hi)
                interp_vals = y_val[nearest_idx].astype(np.float64, copy=True)
                interp_vals[(x_all < x_val[0]) | (x_all > x_val[-1])] = np.nan

            if self.limit is None:
                out[isna] = interp_vals[isna]
            else:
                i = 0
                while i < n:
                    if not isna[i]:
                        i += 1
                        continue
                    j = i
                    while j < n and isna[j]:
                        j += 1
                    if i > 0 and j < n and (j - i) <= self.limit:
                        out[i:j] = interp_vals[i:j]
                    i = j

        if self.fallback_fill:
            rem = np.isnan(out)
            if np.any(rem):
                out[rem] = fallback
        return out

    def transform(self, df):
        if not getattr(self, "_fitted_", False):
            raise RuntimeError("TimeSeriesImputer: call fit() before transform()")
        from cadw import CadwDataFrame

        mg = getattr(df, "_memory_guard", None) or MemoryGuard(max_memory_mb=64)
        cols = self._resolve_cols(df)
        target_set = set(cols)

        sort_keys = [self.group_col, self.time_col] if self.group_col is not None else [self.time_col]
        sorted_df = df.sort_values(sort_keys, ascending=True)
        out_schema = pa.schema([
            pa.field(c, pa.float64(), nullable=True) if c in target_set else sorted_df._dataset.schema.field(c)
            for c in sorted_df._columns
        ])

        # Group-aware streaming state across batches
        carry: dict[Any, dict[str, list[float]]] = {}
        carry_t: dict[Any, list[float]] = {}
        carry_meta: dict[Any, list[pa.RecordBatch]] = {}

        def _flush_group(g_key: Any):
            batches_g = carry_meta.pop(g_key, [])
            cols_g = carry.pop(g_key, {})
            t_g = np.asarray(carry_t.pop(g_key, []), dtype=np.float64)
            if not batches_g:
                return
            filled_cols = {
                c: self._fill_1d_series(np.asarray(cols_g[c], dtype=np.float64), self._col_medians_.get(c, 0.0), t_axis=t_g)
                for c in cols
            }
            pos = 0
            for b in batches_g:
                nb = b.num_rows
                arrays = [
                    pa.array(filled_cols[c][pos : pos + nb], type=pa.float64()) if c in target_set else b.column(c)
                    for c in sorted_df._columns
                ]
                pos += nb
                yield pa.RecordBatch.from_arrays(arrays, schema=out_schema)

        def _iter_out():
            active_g: Any = object()
            for b in sorted_df._iter_filtered_batches():
                if b.num_rows == 0:
                    continue
                mg.check_batch(b, name="ts_imputer.transform", extra_factor=2.5)
                if self.group_col is None:
                    g_key = "__single__"
                    if active_g != g_key:
                        active_g = g_key
                        carry[g_key] = {c: [] for c in cols}
                        carry_t[g_key] = []
                        carry_meta[g_key] = []
                    for c in cols:
                        carry[g_key][c].extend(b.column(c).to_numpy(zero_copy_only=False).astype(np.float64).tolist())
                    carry_t[g_key].extend(b.column(self.time_col).to_numpy(zero_copy_only=False).astype(np.float64).tolist())
                    carry_meta[g_key].append(b)
                else:
                    g_vals = b.column(self.group_col).to_pylist()
                    uniq_ordered = list(dict.fromkeys(g_vals))
                    for gk in uniq_ordered:
                        if active_g != gk and active_g in carry:
                            yield from _flush_group(active_g)
                        active_g = gk
                        if gk not in carry:
                            carry[gk] = {c: [] for c in cols}
                            carry_t[gk] = []
                            carry_meta[gk] = []
                        mask = pa.array([v == gk for v in g_vals], type=pa.bool_())
                        sub_b = b.filter(mask)
                        for c in cols:
                            carry[gk][c].extend(sub_b.column(c).to_numpy(zero_copy_only=False).astype(np.float64).tolist())
                        carry_t[gk].extend(sub_b.column(self.time_col).to_numpy(zero_copy_only=False).astype(np.float64).tolist())
                        carry_meta[gk].append(sub_b)
            if active_g in carry:
                yield from _flush_group(active_g)

        ds = Dataset.from_batches(out_schema, _iter_out(), df._new_dataset_dir())
        return CadwDataFrame(ds, memory_guard=mg, spill_dir=getattr(df, "_spill_dir", None))

    def estimate_state_bytes(self, dc=None) -> int:
        return _HEADER_BYTES + len(self._col_medians_) * 32

    def to_dict(self) -> dict[str, Any]:
        return {
            "columns": list(self.columns) if self.columns is not None else None,
            "time_col": self.time_col, "group_col": self.group_col, "method": self.method,
            "limit": self.limit, "fallback_fill": self.fallback_fill,
            "col_medians": dict(self._col_medians_), "fitted": bool(getattr(self, "_fitted_", False)),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "TimeSeriesImputer":
        if "state" in d and isinstance(d["state"], dict):
            d = {**d, **d["state"]}
        obj = cls(
            columns=d.get("columns"), time_col=d["time_col"], group_col=d.get("group_col"),
            method=d.get("method", "linear"), limit=d.get("limit"), fallback_fill=bool(d.get("fallback_fill", True)),
        )
        obj._col_medians_ = dict(d.get("col_medians", {}))
        obj._fitted_ = bool(d.get("fitted", False))
        return obj

from cadw.pipeline import register_step_type as _register_step_type
_register_step_type("TimeSeriesImputer", TimeSeriesImputer)
