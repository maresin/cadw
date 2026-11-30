"""Local Outlier Factor (Breunig et al. 2000).

OOC in n via 5-pass SpillDir + memmap:
  Pass 1: X (n, d) → memmap.
  Pass 2: k-NN (k+1, includes self) via knn_query_stream → idx/dist memmap.
  Pass 3: k-dist per point (dist[:, -1], self excluded) → memmap.
  Pass 4: LRD = 1/(mean(max(dist, kdist[neighbor])) + 1e-10) → memmap.
  Pass 5: LOF = mean(LRD[neighbor]) / LRD[self] → SpillArray.

RAM: O(batch * (d + k * 2 * 8)) per pass, persistent state O(model)=256.
Disk: O(n * (d + k+1 + 1 + 1 + 1) * 8) transient (SpillDir), scores O(n).

predict deferred v0.9.198 (X memmap persistence + neighbor LRD lookup
needs lifecycle design — SpillDir cleanup vs predict-on-new-data).
"""
from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass, field
from typing import Optional, Sequence, Union

import numpy as np
import pyarrow as pa

from cadw.core.memory_guard import MemoryGuard
from cadw.core.spill import AutoArrayResult, SpillArray, SpillDir
from cadw.dataset import Dataset
from cadw.ml._logging import log_fit
from pathlib import Path
import uuid
import shutil
from cadw.ops.linalg import knn_query_stream
from cadw.steps.base import Model


@dataclass
class LOFResult:
    """LOF fit result (v0.9.197).

    `scores` = LOF values per training point. LOF > 1.0 → above-average
    local-density-inverse (Breunig 2000). `labels` = 1 for outlier,
    0 for inlier. `is_spilled` True → on-disk (SpillArray); iterate or
    .to_numpy() (raises if spilled).

    Threshold semantics:
      * contamination=None (default): threshold=1.0 (classic Breunig).
        Note: LOF is a *relative* score, mean(LOF)=1 by construction;
        ~50% of points will have LOF > 1.0 for balanced data. This is
        NOT "flag half as outliers" — it's the natural LOF=1 reference
        boundary. For "top-N% flagged", use contamination.
      * contamination="auto": threshold = 1.5 (sklearn offset_=-1.5
        constant; no percentile -> works with any output).
      * contamination=c (0<c<0.5): threshold = (1-c) percentile of
        scores; requires output="memory".
    """
    scores: Union[np.ndarray, AutoArrayResult]
    labels: Union[np.ndarray, AutoArrayResult]
    threshold: float
    k: int
    contamination: Union[float, str, None] = None
    is_spilled: bool = False
    # v0.9.198 predict support:
    train_spill_path: Optional[Path] = None
    X_cols: list = field(default_factory=list)
    n_train: int = 0

    def state_nbytes(self) -> int:
        """Honest O(model) state (DEC-033 CW-1).

        Spilled: 256. In-memory: 256 + scores.nbytes + labels.nbytes.
        """
        sz = 256
        if self.is_spilled:
            return sz
        for arr in (self.scores, self.labels):
            if isinstance(arr, np.ndarray):
                sz += int(arr.nbytes)
            elif hasattr(arr, "to_numpy"):
                try:
                    sz += int(arr.to_numpy().nbytes)
                except Exception:
                    pass
        return int(sz)


    def predict(self, df, X_cols=None) -> "LOFResult":
        """LOF scores for new points (novelty convention, sklearn parity).

        Requires fit_lof(..., save_train_state=True). Training state
        (X/kdist/lrd memmaps) preserved on disk at `train_spill_path`.

        Formula (sklearn LocalOutlierFactor(novelty=True), P6b-verified
        atol=1e-9):
          dist_Q, idx_Q = kNN(k) to training (self excluded)
          kdist_Q = kdist_train[idx_Q]
          lrd_Q = 1 / (mean(max(dist_Q, kdist_Q)) + 1e-10)
          lof_Q = mean(lrd_train[idx_Q]) / lrd_Q
        """
        if self.train_spill_path is None:
            raise RuntimeError(
                "LOFResult.predict: model was not fitted with "
                "save_train_state=True. Re-fit with "
                "fit_lof(..., save_train_state=True) to enable predict().")
        X_cols = list(X_cols) if X_cols is not None else list(self.X_cols)
        d = len(X_cols)
        n_train = int(self.n_train)
        k = int(self.k)

        fit_dir = Path(self.train_spill_path)
        if not fit_dir.exists():
            raise RuntimeError(
                f"LOFResult.predict: train_spill_path "
                f"{fit_dir!r} missing (released or removed?)")

        mg = getattr(df, "_memory_guard", None)
        n_q = int(df.count())
        if n_q == 0:
            raise ValueError("LOFResult.predict: df is empty")

        bsz = _resolve_batch_size(max(n_q, 1), d, k, mg)
        bsz = max(1, min(int(bsz), n_q))

        # Reopen training memmaps (read-only)
        X_mm = np.memmap(str(fit_dir / "X.bin"),
                         dtype=np.float64, mode="r",
                         shape=(n_train, d))
        kdist_mm = np.memmap(str(fit_dir / "kdist.bin"),
                             dtype=np.float64, mode="r",
                             shape=(n_train,))
        lrd_mm = np.memmap(str(fit_dir / "lrd.bin"),
                           dtype=np.float64, mode="r",
                           shape=(n_train,))

        def _x_train_iter():
            for s in range(0, n_train, bsz):
                e = min(s + bsz, n_train)
                yield np.ascontiguousarray(X_mm[s:e])

        if mg is None:
            mg = MemoryGuard(max_memory_mb=64)
        scores_sp = SpillArray(
            guard=mg, width=1, dtype=np.float64,
            name="lof_predict.scores", spill_ratio=0.5)
        for b in df._iter_filtered_batches(batch_size=bsz):
            if mg is not None and hasattr(mg, "check_batch"):
                mg.check_batch(b, name="lof_predict.Q", extra_factor=2.0)
            Q = _batch_to_X(b, X_cols)
            if Q.shape[0] == 0:
                continue
            idx_q, dist_q = knn_query_stream(
                _x_train_iter(), Q, k, return_dist=True,
                memory_guard=mg,
            )
            kdist_q = kdist_mm[idx_q]
            lrd_q = 1.0 / (
                np.maximum(dist_q, kdist_q).mean(axis=1) + 1e-10)
            lof_q = lrd_mm[idx_q].mean(axis=1) / lrd_q
            scores_sp.write_array(lof_q)
        scores = scores_sp.finalize()

        thr = float(self.threshold)
        if scores.is_spilled:
            labels_sp = SpillArray(
                guard=mg, width=1, dtype=np.dtype(np.int8),  # type: ignore[arg-type]
                name="lof_predict.labels", spill_ratio=0.0)
            for chunk in scores:
                labels_sp.write_array((chunk > thr).astype(np.int8))
            labels = labels_sp.finalize()
        else:
            labels = (scores.to_numpy() > thr).astype(np.int8)

        del X_mm, kdist_mm, lrd_mm

        return LOFResult(
            scores=scores, labels=labels, threshold=thr,
            k=k, contamination=self.contamination,
            is_spilled=scores.is_spilled,
        )

    def release_train_state(self) -> None:
        """Delete training memmaps (X/kdist/lrd etc.) from disk.

        Idempotent. After this, predict() raises RuntimeError.
        """
        if self.train_spill_path is None:
            return
        d = Path(self.train_spill_path)
        if d.exists():
            try:
                shutil.rmtree(d)
            except Exception:
                pass
        self.train_spill_path = None



class _DirAdapter:
    """Minimal SpillDir-compatible adapter for a user-provided directory.

    Provides `.path(name)` only (matches fit_lof usage). No cleanup on exit
    (user-provided or df._spill_dir owned by DataFrame lifecycle).
    """

    def __init__(self, root):
        self._root = Path(root)

    def path(self, name: str) -> Path:
        return self._root / name



from cadw.ops.batch import batch_to_float64_matrix as _batch_to_X


def _resolve_batch_size(n_total: int, d: int, k: int, mg) -> int:
    """Auto batch_size from guard: want kNN merge (b, k+1 + chunk) to fit.

    Worst transient per pass: b * (d + (k+1)) * 2 * 8 (X_b + merged dist/idx)
    + n_q * chunk * 8 (knn internal, chunk auto). Rough target: 8 MB or 5%
    of guard. Simple heuristic: rows such that b * (d + k) * 16 <= 8 MB.
    """
    if mg is None:
        return max(1, min(n_total, 1000))
    try:
        avail = mg.available_bytes()
    except Exception:
        return max(1, min(n_total, 1000))
    target = min(8 * 1024 * 1024, avail // 20)
    denom = max(1, (d + k + 4) * 16)
    b = max(1, target // denom)
    return int(min(b, n_total))


def fit_lof(
    df,
    X_cols,
    *,
    k: int = 20,
    contamination: Union[float, str, None] = None,
    output: str = "auto",
    save_train_state: bool = False,
    spill_path=None,
    batch_size: Optional[int] = None,
    memory_guard=None,
) -> LOFResult:
    """Fit LOF (Breunig 2000) via 5-pass SpillDir+memmap.

    Args:
      df: CadwDataFrame with X_cols numeric.
      X_cols: list[str] of feature columns.
      k: neighbors (k=20 → kNN with 21 incl. self; sklearn convention).
      contamination: if not None, threshold at (1-c)*100 percentile;
        requires output="memory" (percentile needs full array).
      output: "memory" | "auto" | "disk" for scores (SpillArray
        spill_ratio: 0.0 for disk, 0.5 for auto, no-spill for memory).
      batch_size: rows per batch; auto from guard.
      memory_guard: optional MemoryGuard.

    Args:
      save_train_state: v0.9.198. If True, keep training memmaps
        (X/kdist/lrd) on disk at `spill_path` (default:
        `<df._spill_dir>/lof_fit_<uuid>`). Required for predict().
        Caller responsible for `result.release_train_state()`.
      spill_path: v0.9.198. Explicit directory for save_train_state.
        None (default) -> `<df._spill_dir>/lof_fit_<uuid>`.

    Returns LOFResult. state_nbytes = 256 (spilled) or scores+labels+n.
    predict() requires save_train_state=True.
    """
    if not X_cols:
        raise ValueError("fit_lof: X_cols is empty")
    if k < 1:
        raise ValueError(f"fit_lof: k must be >= 1; got {k}")
    if output not in ("memory", "auto", "disk"):
        raise ValueError(
            f"fit_lof: output must be 'memory'|'auto'|'disk'; got {output!r}")
    # v0.9.201: contamination accepts None | float in (0,1) | "auto"
    if contamination is not None:
        if isinstance(contamination, str):
            if contamination != "auto":
                raise ValueError(
                    f"fit_lof: contamination str must be 'auto'; "
                    f"got {contamination!r}")
        else:
            # numeric
            if not (0.0 < float(contamination) < 1.0):
                raise ValueError(
                    f"fit_lof: contamination must be None | float in "
                    f"(0, 1) | 'auto'; got {contamination!r}")
            if output != "memory":
                raise NotImplementedError(
                    f"fit_lof: contamination={contamination!r} requires "
                    f"output='memory' (percentile over full scores array). "
                    f"Use output='memory' or contamination=None|'auto'.")

    mg = memory_guard or getattr(df, "_memory_guard", None)

    # Confirm X_cols exist
    missing = [c for c in X_cols if c not in df.columns]
    if missing:
        raise KeyError(
            f"fit_lof: columns not in df: {missing}; "
            f"available: {df.columns}")

    n_total = int(df.count())
    d = len(X_cols)
    if n_total < k + 2:
        raise ValueError(
            f"fit_lof: need n >= k+2 (k={k}); got n={n_total}")

    if batch_size is None:
        batch_size = _resolve_batch_size(n_total, d, k, mg)
    batch_size = max(1, min(int(batch_size), n_total))

    # v0.9.198: dispatch spill_dir context
    if save_train_state:
        if spill_path is not None:
            _fit_dir = Path(spill_path)
        else:
            _fit_dir = (Path(df._spill_dir)
                        / f"lof_fit_{uuid.uuid4().hex[:8]}")
        _fit_dir.mkdir(parents=True, exist_ok=True)
        _train_spill_path = _fit_dir
        _ctx = nullcontext(_DirAdapter(_fit_dir))
    else:
        _train_spill_path = None
        _ctx = SpillDir(guard=mg, name="lof")

    result = None
    with _ctx as sdir:
        # --- Pass 1: X → memmap ---
        X_path = sdir.path("X.bin")
        X_mm = np.memmap(str(X_path), dtype=np.float64, mode="w+",
                         shape=(n_total, d))
        row = 0
        for b in df._iter_filtered_batches(batch_size=batch_size):
            if mg is not None and hasattr(mg, "check_batch"):
                mg.check_batch(b, name="lof.X", extra_factor=2.0)
            n_b = b.num_rows
            X_mm[row:row + n_b] = _batch_to_X(b, X_cols)
            row += n_b
        if row != n_total:
            raise RuntimeError(
                f"fit_lof: X rows mismatch ({row} != {n_total})")
        X_mm.flush()

        # --- Pass 2: k-NN (k+1 incl self) → idx/dist memmap ---
        idx_mm = np.memmap(str(sdir.path("idx.bin")),
                           dtype=np.int64, mode="w+",
                           shape=(n_total, k + 1))
        dist_mm = np.memmap(str(sdir.path("dist.bin")),
                            dtype=np.float64, mode="w+",
                            shape=(n_total, k + 1))

        def _x_iter():
            # Re-iterable; each knn_query_stream call iterates fresh.
            for s in range(0, n_total, batch_size):
                e = min(s + batch_size, n_total)
                yield np.ascontiguousarray(X_mm[s:e])

        for q_start in range(0, n_total, batch_size):
            q_end = min(q_start + batch_size, n_total)
            Q = np.ascontiguousarray(X_mm[q_start:q_end])
            idx_b, dist_b = knn_query_stream(
                _x_iter(), Q, k + 1, return_dist=True,
                memory_guard=mg,
            )
            idx_mm[q_start:q_end] = idx_b
            dist_mm[q_start:q_end] = dist_b
        idx_mm.flush()
        dist_mm.flush()

        # --- Pass 3: k-dist per point (self excluded; sklearn: dist
        # to k-th neighbor where 0-index among n_neighbors-1=last col
        # = k-dist; matches sklearn _distances_fit_X_[:, n_neighbors_-1]) ---
        kdist_mm = np.memmap(str(sdir.path("kdist.bin")),
                             dtype=np.float64, mode="w+",
                             shape=(n_total,))
        for s in range(0, n_total, batch_size):
            e = min(s + batch_size, n_total)
            # dist_b[:, -1] = distance to (k+1)-th neighbor; 0-index 0
            # is self (dist=0). k-dist = dist to k-th (non-self) =
            # dist[:, -1] (last of k+1, since sorted ascending).
            kdist_mm[s:e] = dist_mm[s:e, -1]
        kdist_mm.flush()

        # --- Pass 4: LRD → memmap ---
        # sklearn _local_reachability_density:
        #   dist_k = _distances_fit_X_[neighbors_indices, n_neighbors_-1]
        #   reach = max(dist_X, dist_k)  (neighbors: [:, 1:] to skip self)
        #   lrd = 1 / (mean(reach, axis=1) + 1e-10)
        lrd_mm = np.memmap(str(sdir.path("lrd.bin")),
                           dtype=np.float64, mode="w+",
                           shape=(n_total,))
        for s in range(0, n_total, batch_size):
            e = min(s + batch_size, n_total)
            idx_b = idx_mm[s:e]   # (b, k+1)
            dist_b = dist_mm[s:e]  # (b, k+1)
            kdist_neigh = kdist_mm[idx_b]   # (b, k+1)
            reach = np.maximum(dist_b, kdist_neigh)  # (b, k+1)
            reach = reach[:, 1:]  # drop self (first neighbor)
            lrd_mm[s:e] = 1.0 / (reach.mean(axis=1) + 1e-10)
        lrd_mm.flush()

        # --- Pass 5: LOF → SpillArray ---
        # sklearn: lof = mean(lrd[neighbors]) / lrd[self]
        spill_ratio = {"memory": 0.5, "auto": 0.5, "disk": 0.0}[output]
        if output == "memory":
            spill_ratio = 1.0  # never spill (unless forced by guard)
        scores_sp = SpillArray(
            guard=mg, width=1, dtype=np.float64,
            name="lof.scores", spill_ratio=spill_ratio)
        for s in range(0, n_total, batch_size):
            e = min(s + batch_size, n_total)
            idx_b = idx_mm[s:e][:, 1:]  # (b, k)
            lrd_neigh = lrd_mm[idx_b]  # (b, k)
            lrd_self = lrd_mm[s:e]     # (b,)
            lof_b = lrd_neigh.mean(axis=1) / (lrd_self + 1e-10)
            scores_sp.write_array(lof_b)
        scores = scores_sp.finalize()

        # --- labels (threshold) ---
        # v0.9.201: contamination='auto' -> threshold 1.5 (sklearn offset_
        # = -1.5 constant; predict: neg_factor < -1.5 -> score > 1.5).
        # No percentile -> works with any output.
        if contamination == "auto":
            thr = 1.5
        elif contamination is not None:
            # float: output="memory" enforced at top
            scores_np = scores.to_numpy()
            thr = float(np.percentile(
                scores_np, 100.0 * (1.0 - float(contamination))))
        else:
            thr = 1.0

        if scores.is_spilled:
            labels_sp = SpillArray(
                guard=mg, width=1, dtype=np.dtype(np.int8),  # type: ignore[arg-type]
                name="lof.labels",
                spill_ratio=0.0)
            for chunk in scores:
                labels_sp.write_array(
                    (chunk > thr).astype(np.int8))
            labels = labels_sp.finalize()
        else:
            labels = (scores.to_numpy() > thr).astype(np.int8)

        # Release memmaps before SpillDir cleanup (best-effort)
        try:
            del _x_iter
        except NameError:
            pass
        del X_mm, idx_mm, dist_mm, kdist_mm, lrd_mm

    result = LOFResult(
        scores=scores, labels=labels, threshold=float(thr),
        k=int(k), contamination=contamination,
        is_spilled=scores.is_spilled,
        train_spill_path=_train_spill_path,
        X_cols=list(X_cols),
        n_train=int(n_total),
    )
    log_fit("lof", state_bytes=result.state_nbytes())
    return result

class LOF(Model):
    """Local Outlier Factor novelty & anomaly detection step (Breunig et al., 2000; Pattern A — inline).

    - fit(df, target=None) -> self: computes k-distance and Local Reachability
      Density (LRD) on training points via 5-pass out-of-core `fit_lof`, storing
      `X_train_`, `kdist_train_`, `lrd_train_`, and `threshold_`.
    - predict(df) -> CadwDataFrame: streams query batches out-of-core, computes
      kNN novelty LOF scores (`mean(lrd_train[idx]) / lrd_q`) and appends
      `{score_col}` (`float64`) and `{label_col}` (`int64`).
    - to_dict() / from_dict(d) — self-contained JSON state serialization.
    """
    _layer = "intrinsic"
    is_barrier = True
    cadw_function = "fit_lof"

    __slots__ = (
        "_X_cols",
        "_k",
        "_contamination",
        "_batch_size",
        "_score_col",
        "_label_col",
        "_X_train",
        "_kdist_train",
        "_lrd_train",
        "_threshold",
        "_n_train",
    )

    def __init__(
        self,
        X_cols: Optional[Sequence[str] | str] = None,
        *,
        k: int = 20,
        contamination: Union[float, str, None] = None,
        batch_size: Optional[int] = None,
        score_col: str = "lof_score",
        label_col: str = "is_outlier",
    ) -> None:
        if int(k) < 1:
            raise ValueError(f"LOF: k must be >= 1; got {k}")
        if contamination is not None:
            if isinstance(contamination, str):
                if contamination != "auto":
                    raise ValueError(
                        f"LOF: contamination str must be 'auto'; got {contamination!r}"
                    )
            elif not (0.0 < float(contamination) < 1.0):
                raise ValueError(
                    f"LOF: contamination must be None | float in (0, 1) | 'auto'; got {contamination!r}"
                )
        if isinstance(X_cols, str):
            self._X_cols: Optional[list[str]] = [X_cols]
        elif X_cols is not None:
            self._X_cols = list(X_cols)
        else:
            self._X_cols = None

        self._k = int(k)
        self._contamination = contamination
        self._batch_size = batch_size
        self._score_col = str(score_col)
        self._label_col = str(label_col)

        self._X_train: Optional[np.ndarray] = None
        self._kdist_train: Optional[np.ndarray] = None
        self._lrd_train: Optional[np.ndarray] = None
        self._threshold: float = 1.0
        self._n_train: int = 0

    @property
    def X_train_(self) -> Optional[np.ndarray]:
        return self._X_train

    @property
    def kdist_train_(self) -> Optional[np.ndarray]:
        return self._kdist_train

    @property
    def lrd_train_(self) -> Optional[np.ndarray]:
        return self._lrd_train

    @property
    def threshold_(self) -> float:
        return self._threshold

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
            raise ValueError("LOF: X_cols is empty")
        missing = [c for c in cols if c not in df._columns]
        if missing:
            raise KeyError(
                f"LOF: columns not in df: {missing}; available: {df._columns}"
            )
        return cols

    def fit(self, df, target=None, *, memory_guard: Optional[MemoryGuard] = None):
        cols = self._resolve_cols(df, target=target)
        self._X_cols = cols
        mg = memory_guard if memory_guard is not None else getattr(df, "_memory_guard", None)

        fit_out = (
            "memory"
            if (self._contamination is not None and not isinstance(self._contamination, str))
            else "auto"
        )
        res = fit_lof(
            df,
            cols,
            k=self._k,
            contamination=self._contamination,
            output=fit_out,
            save_train_state=True,
            batch_size=self._batch_size,
            memory_guard=mg,
        )
        try:
            assert res.train_spill_path is not None
            fit_dir = Path(res.train_spill_path)
            n_train = int(res.n_train)
            d = len(cols)
            if mg is not None and hasattr(mg, "check_state"):
                mg.check_state(n_train * (d + 2) * 8 + 256, name="lof.step_state")

            X_mm = np.memmap(
                str(fit_dir / "X.bin"), dtype=np.float64, mode="r", shape=(n_train, d)
            )
            kdist_mm = np.memmap(
                str(fit_dir / "kdist.bin"), dtype=np.float64, mode="r", shape=(n_train,)
            )
            lrd_mm = np.memmap(
                str(fit_dir / "lrd.bin"), dtype=np.float64, mode="r", shape=(n_train,)
            )
            self._X_train = np.array(X_mm, dtype=np.float64, copy=True)
            self._kdist_train = np.array(kdist_mm, dtype=np.float64, copy=True)
            self._lrd_train = np.array(lrd_mm, dtype=np.float64, copy=True)
            del X_mm, kdist_mm, lrd_mm

            self._threshold = float(res.threshold)
            self._n_train = n_train
            self._fitted_ = True
        finally:
            res.release_train_state()

        try:
            log_fit("lof", state_bytes=self.state_bytes())
        except Exception:
            pass
        return self

    def predict(self, df):
        self._ensure_ready_for("predict")
        assert (
            self._X_cols is not None
            and self._X_train is not None
            and self._kdist_train is not None
            and self._lrd_train is not None
        )
        self._ensure_input_columns(self._X_cols, df._columns, operation="predict")

        orig_schema = df._dataset.schema
        assert orig_schema is not None
        out_fields = [orig_schema.field(c) for c in df._columns]
        out_fields.append(pa.field(self._score_col, pa.float64(), nullable=True))
        out_fields.append(pa.field(self._label_col, pa.int64(), nullable=True))
        out_schema = pa.schema(out_fields)

        cols = self._X_cols
        X_train = self._X_train
        kdist_train = self._kdist_train
        lrd_train = self._lrd_train
        n_train = self._n_train
        d = len(cols)
        k = self._k
        thr = self._threshold
        mg = getattr(df, "_memory_guard", None)

        n_q = int(df.count())
        bsz = (
            max(1, int(self._batch_size))
            if self._batch_size is not None
            else _resolve_batch_size(max(n_q, 1), d, k, mg)
        )

        def _x_train_iter():
            for s in range(0, n_train, bsz):
                e = min(s + bsz, n_train)
                yield np.ascontiguousarray(X_train[s:e])

        def _iter_pred():
            for b in df._iter_filtered_batches(batch_size=bsz):
                if mg is not None and hasattr(mg, "check_batch"):
                    mg.check_batch(b, name="lof_predict.Q", extra_factor=2.0)
                Q = _batch_to_X(b, cols)
                if len(Q) == 0:
                    lof_b = np.zeros(0, dtype=np.float64)
                else:
                    idx_q, dist_q = knn_query_stream(
                        _x_train_iter(), Q, k, return_dist=True, memory_guard=mg
                    )
                    kdist_q = kdist_train[idx_q]
                    lrd_q = 1.0 / (np.maximum(dist_q, kdist_q).mean(axis=1) + 1e-10)
                    lof_b = np.asarray(
                        lrd_train[idx_q].mean(axis=1) / lrd_q, dtype=np.float64
                    )
                lab_b = (lof_b > thr).astype(np.int64)
                arrays = [b.column(c) for c in df._columns]
                arrays.append(pa.array(lof_b, type=pa.float64()))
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

    def estimate_state_bytes(self, dc) -> int:
        from cadw.core.yaml_formula_model import estimate_card_state_bytes

        d = len(self._X_cols) if self._X_cols is not None else max(1, len(dc.schema))
        try:
            return int(
                estimate_card_state_bytes("fit_lof", dc, d_override=d, k=self._k)
            )
        except KeyError:
            n = max(1, int(dc.n_rows))
            return int(256 + n * (d + 2) * 8)

    def state_bytes(self) -> int:
        if (
            not self._fitted_
            or self._X_train is None
            or self._kdist_train is None
            or self._lrd_train is None
        ):
            return 0
        cols_b = sum(len(c) + 56 for c in (self._X_cols or ())) + 64
        return int(
            256
            + cols_b
            + self._X_train.nbytes
            + self._kdist_train.nbytes
            + self._lrd_train.nbytes
        )

    def to_dict(self) -> dict:
        return {
            "X_cols": self._X_cols,
            "k": self._k,
            "contamination": self._contamination,
            "batch_size": self._batch_size,
            "score_col": self._score_col,
            "label_col": self._label_col,
            "threshold": self._threshold,
            "n_train": self._n_train,
            "X_train": self._X_train.tolist() if self._X_train is not None else None,
            "kdist_train": (
                self._kdist_train.tolist() if self._kdist_train is not None else None
            ),
            "lrd_train": (
                self._lrd_train.tolist() if self._lrd_train is not None else None
            ),
            "fitted": bool(self._fitted_),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "LOF":
        obj = cls(
            X_cols=d.get("X_cols"),
            k=d.get("k", 20),
            contamination=d.get("contamination"),
            batch_size=d.get("batch_size"),
            score_col=d.get("score_col", "lof_score"),
            label_col=d.get("label_col", "is_outlier"),
        )
        if d.get("fitted") and d.get("X_train") is not None:
            obj._X_train = np.asarray(d["X_train"], dtype=np.float64)
            obj._kdist_train = np.asarray(d["kdist_train"], dtype=np.float64)
            obj._lrd_train = np.asarray(d["lrd_train"], dtype=np.float64)
            obj._threshold = float(d.get("threshold", 1.0))
            obj._n_train = int(d.get("n_train", len(obj._X_train)))
            obj._fitted_ = True
        return obj


def _register_lof():
    """Register LOF with Pipeline step registry."""
    try:
        from cadw.pipeline import register_step_type
    except Exception:
        return
    try:
        register_step_type(LOF.__name__, LOF)
    except Exception:
        pass


_register_lof()
