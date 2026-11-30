"""CUSUM: cumulative sum control chart for changepoint detection.

Two-sided CUSUM for detecting mean shifts:
  target = mean(x)
  s_pos[t] = max(0, s_pos[t-1] + x[t] - target - k)
  s_neg[t] = max(0, s_neg[t-1] - (x[t] - target) - k)
  score[t] = max(s_pos[t], s_neg[t])
  anomaly if score > h

k (slack) typically 0.5 * shift_size, h (decision) typically 3-5 * std.
Reference: Kats (facebookresearch/Kats) cusum_detection (Gaussian CUSUM
with iterative mean estimation).

Pure numpy — no sklearn/scipy/torch/kats in cadw/ (AST-guard).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Union

import numpy as np
import pyarrow as pa
import sys as _sys

from cadw.core.spill import AutoArrayResult, SpillArray
from cadw.core.memory_guard import MemoryGuard
from cadw.dataset import Dataset
from cadw.ml._logging import log_fit
from cadw.steps.base import Model


@dataclass
class CUSUMResult:
    """CUSUM fit result (v0.9.113 dual).

    decision_scores / labels: np.ndarray (legacy / output="memory") or
    AutoArrayResult (df + output="auto"|"disk", is_spilled=True).
    State during fit is O(1) (s_pos_cur, s_neg_cur + Welford n/mean/M2);
    output is O(n) -> SpillArray.
    """
    decision_scores: Union[np.ndarray, AutoArrayResult]
    labels: Union[np.ndarray, AutoArrayResult]
    threshold: float
    k: float
    h: float
    target_mean: float
    target_std: float
    contamination: Optional[float]
    is_spilled: bool = False

    def state_nbytes(self) -> int:
        """v0.9.194 (S1.5): honest memory state for DEC-033 CW-1.

        Memory path (np.ndarray or InMemoryArrayResult):
            256 + n*8 (decision_scores) + n*8 (labels)
        Spilled path (OnDiskArrayResult): 256 (state O(1), disk O(n))
        """
        sz = 256
        if self.is_spilled:
            return sz
        for arr in (self.decision_scores, self.labels):
            if isinstance(arr, np.ndarray):
                sz += int(arr.nbytes)
            elif hasattr(arr, "to_numpy"):
                try:
                    sz += int(arr.to_numpy().nbytes)
                except Exception:
                    pass
        return int(sz)


# v0.9.130 (DEC-054): _probe_memory_limit_mb -> 
# cadw.core.memory_guard.probe_limit_mb (single source of truth).
from cadw.core.memory_guard import probe_limit_mb as _probe_memory_limit_mb


def fit_cusum(
    df_or_series,
    value_col: Optional[str] = None,
    *,
    k: float = 0.5,
    h: float = 5.0,
    contamination: Optional[float] = None,
    guard=None,
    output: str = "auto",
    batch_size: "int | None" = None,
) -> CUSUMResult:
    """Two-sided CUSUM changepoint detection (v0.9.113 dual dispatch).

    df path (new, OOC-capable):
        fit_cusum(df, value_col, output="auto")   -> SpillArray output
        fit_cusum(df, value_col, output="memory") -> np.ndarray output
        fit_cusum(df, value_col, output="disk")   -> forced spill

    Legacy np.ndarray path (back-compat, unchanged):
        fit_cusum(series)   # in-memory, equivalent to output="memory"

    `contamination` requires output="memory" (percentile over full array).
    """
    is_df = (hasattr(df_or_series, "_iter_filtered_batches")
             and hasattr(df_or_series, "_columns"))
    if is_df:
        if value_col is None:
            raise ValueError(
                "fit_cusum: value_col required when df is passed")
        if value_col not in df_or_series._columns:
            raise KeyError(
                f"fit_cusum: column {value_col!r} not in {df_or_series._columns}")
        return _fit_cusum_df(
            df_or_series, value_col,
            k=k, h=h, contamination=contamination,
            guard=guard, output=output,
            batch_size=batch_size,
        )
    if value_col is not None:
        raise ValueError(
            "fit_cusum: value_col only used with df input; omit for np.ndarray")
    return _fit_cusum_series(
        df_or_series, k=k, h=h,
        contamination=contamination, guard=guard,
    )


def _fit_cusum_df(df, value_col, *, k, h, contamination, guard, output, batch_size=None):
    """df streaming CUSUM: state O(1), output O(n) -> SpillArray."""
    if output not in ("memory", "auto", "disk"):
        raise ValueError(
            f"output must be 'memory'|'auto'|'disk'; got {output!r}")
    if output != "memory" and contamination is not None:
        raise NotImplementedError(
            f"fit_cusum: contamination={contamination!r} requires "
            f"output='memory' (percentile needs full scores array); "
            f"got output={output!r}")

    mg = guard if guard is not None else getattr(df, "_memory_guard", None)

    if batch_size is None:
        try:
            schema = df._dataset.schema
            row_size = mg.estimate_row_size_from_schema(schema)  # type: ignore[union-attr]
            state_bytes = 64
            batch_size = mg.get_batch_rows(  # type: ignore[union-attr]
                row_size_bytes=row_size,
                expansion_factor=3.0,
                state_bytes=state_bytes,
            )
        except Exception:
            batch_size = 10_000

    # Pass 1: Welford mean/std (numerically stable, O(1) state).
    wn = 0
    wmean = 0.0
    wM2 = 0.0
    for b in df._iter_filtered_batches(batch_size=batch_size):
        if mg is not None and hasattr(mg, "check_batch"):
            mg.check_batch(b, name="cusum.batch_welford", extra_factor=2.0)
        x_b = b.column(value_col).cast(
            pa.float64(), safe=False).to_numpy(zero_copy_only=False)
        nb = len(x_b)
        if nb == 0:
            continue
        batch_mean = float(x_b.mean())
        batch_M2 = float(((x_b - batch_mean) ** 2).sum())
        # Parallel Welford merge
        total_n = wn + nb
        delta = batch_mean - wmean
        wmean = wmean + delta * nb / total_n
        wM2 = wM2 + batch_M2 + delta * delta * wn * nb / total_n
        wn = total_n

    if wn < 3:
        raise ValueError(f"series too short for CUSUM (min 3), got {wn}")

    target = wmean
    sigma = math.sqrt(wM2 / wn) if wn > 0 else 0.0
    if sigma < 1e-12:
        sigma = 1e-12

    k_scaled = float(k)
    h_scaled = float(h)

    # Output buffers
    if output == "memory":
        all_scores = []
        scores_buf = None
        labels_buf = None
    else:
        spill_ratio = 0.0 if output == "disk" else 0.5
        scores_buf = SpillArray(
            guard=mg, width=1, dtype=np.float64,
            name="cusum.scores", spill_ratio=spill_ratio)
        labels_buf = SpillArray(
            guard=mg, width=1, dtype=np.float64,
            name="cusum.labels", spill_ratio=spill_ratio)

    # Pass 2: streaming recurrence.
    s_pos_cur = 0.0
    s_neg_cur = 0.0
    t_offset = 0
    for b in df._iter_filtered_batches(batch_size=batch_size):
        if mg is not None and hasattr(mg, "check_batch"):
            mg.check_batch(b, name="cusum.batch_recur", extra_factor=3.0)
        x_b = b.column(value_col).cast(
            pa.float64(), safe=False).to_numpy(zero_copy_only=False)
        nb = len(x_b)
        if nb == 0:
            continue
        z_b = (x_b - target) / sigma
        scores_b = np.empty(nb, dtype=np.float64)
        for i in range(nb):
            zt = z_b[i]
            if t_offset + i == 0:
                s_pos_cur = max(0.0, zt - k_scaled)
                s_neg_cur = max(0.0, -zt - k_scaled)
            else:
                s_pos_cur = max(0.0, s_pos_cur + zt - k_scaled)
                s_neg_cur = max(0.0, s_neg_cur - zt - k_scaled)
            scores_b[i] = max(s_pos_cur, s_neg_cur)
            if s_pos_cur > h_scaled:
                s_pos_cur = 0.0
            if s_neg_cur > h_scaled:
                s_neg_cur = 0.0
        t_offset += nb

        if output == "memory":
            all_scores.append(scores_b)
        else:
            scores_buf.write_array(scores_b.reshape(-1, 1))  # type: ignore[union-attr]
            labels_buf.write_array(  # type: ignore[union-attr]
                (scores_b > h_scaled).astype(np.float64).reshape(-1, 1))

    if output == "memory":
        scores = np.concatenate(all_scores) if all_scores else np.zeros(0)
        if contamination is not None:
            threshold = float(np.percentile(
                scores, 100.0 * (1.0 - contamination)))
            if threshold <= 0:
                threshold = h_scaled
        else:
            threshold = h_scaled
        labels = (scores > threshold).astype(int)
        return CUSUMResult(
            decision_scores=scores, labels=labels,
            threshold=threshold, k=k, h=h,
            target_mean=target, target_std=sigma,
            contamination=contamination, is_spilled=False,
        )
    return CUSUMResult(
        decision_scores=scores_buf.finalize(),  # type: ignore[union-attr]
        labels=labels_buf.finalize(),  # type: ignore[union-attr]
        threshold=float(h_scaled), k=k, h=h,
        target_mean=target, target_std=sigma,
        contamination=contamination, is_spilled=True,
    )


def _fit_cusum_series(
    series: np.ndarray,
    *,
    k: float = 0.5,
    h: float = 5.0,
    contamination: float | None = None,
    guard=None,
) -> CUSUMResult:
    """Two-sided CUSUM changepoint detection.

    Parameters
    ----------
    series : np.ndarray, shape (n,)
        1D univariate time series.
    k : float, default=0.5
        Slack (allowance) parameter in std units. k=0.5 * shift_size / std
        is the standard choice.
    h : float, default=5.0
        Decision threshold in std units. h=4-5 gives ARL0 ~ 168-465
        for in-control detection.
    contamination : float | None, default=None
        If set, threshold = percentile(scores, 100*(1-c)) — overrides h.
    guard : MemoryGuard | None

    Returns
    -------
    CUSUMResult
    """
    x = np.asarray(series, dtype=np.float64).ravel()
    n = len(x)
    if n < 3:
        raise ValueError(f"series too short for CUSUM (min 3), got {n}")

    if guard is not None:
        # v0.9.109a: honest O(n) state estimate. Fit allocates 5-6 O(n)
        # arrays: z (8n), s_pos (8n), s_neg (8n), scores (8n),
        # labels (8n), plus temp bool for `scores > threshold` (~n).
        # Peak ~ 48n = 6 * 8n bytes. Prior 8*n*3 = 24n underestimated
        # by 2x (silent OOM at tight budgets). O(n) state means OOC
        # impossible -> YAML draft + DEC-030 (SpillArray rewrite, like
        # fit_zms).
        est_bytes = 8 * n * 6
        if hasattr(guard, "check_state") and callable(guard.check_state):
            guard.check_state(est_bytes, name="cusum.state")
        else:
            # Duck-typed guard (max_memory_mb only) — legacy fallback.
            limit_mb = _probe_memory_limit_mb(guard)
            if limit_mb is not None and limit_mb > 0:
                if est_bytes > limit_mb * 1024 * 1024:
                    from cadw.core.memory_guard import MemoryLimitExceeded
                    raise MemoryLimitExceeded(
                        f"CUSUM estimated {est_bytes} bytes > "
                        f"guard {limit_mb * 1024 * 1024:.0f} bytes")

    target = float(np.mean(x))
    sigma = float(np.std(x))
    if sigma < 1e-12:
        sigma = 1e-12

    # Standardise: k and h are interpreted in std units
    z = (x - target) / sigma
    k_scaled = float(k)
    h_scaled = float(h)

    s_pos = np.zeros(n, dtype=np.float64)
    s_neg = np.zeros(n, dtype=np.float64)
    s_pos_cur = 0.0
    s_neg_cur = 0.0
    for t in range(n):
        if t == 0:
            s_pos_cur = max(0.0, z[t] - k_scaled)
            s_neg_cur = max(0.0, -z[t] - k_scaled)
        else:
            s_pos_cur = max(0.0, s_pos_cur + z[t] - k_scaled)
            s_neg_cur = max(0.0, s_neg_cur - z[t] - k_scaled)
        # Record PRE-reset score (used for labels & output)
        s_pos[t] = s_pos_cur
        s_neg[t] = s_neg_cur
        # Standard CUSUM reset: alarm at score > h -> return to 0
        if s_pos_cur > h_scaled:
            s_pos_cur = 0.0
        if s_neg_cur > h_scaled:
            s_neg_cur = 0.0

    scores = np.maximum(s_pos, s_neg)

    if contamination is not None:
        threshold = float(np.percentile(
            scores, 100.0 * (1.0 - contamination)))
        if threshold <= 0:
            threshold = h_scaled
    else:
        threshold = h_scaled

    labels = (scores > threshold).astype(int)

    return CUSUMResult(
        decision_scores=scores,
        labels=labels,
        threshold=threshold,
        k=k,
        h=h,
        target_mean=target,
        target_std=sigma,
        contamination=contamination,
    )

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


class CUSUM(Model):
    """Two-sided CUSUM changepoint detection step (Pattern A — inline).

    - fit(df, target=None) -> self: single-pass streaming Welford mean/std
      estimation on `value_col` (or `target` if `value_col` is None) with O(1)
      state memory, calibrating `threshold_` (from `h` or `contamination`).
    - predict(df) -> CadwDataFrame: streams two-sided CUSUM recurrence across
      batches using learned `target_mean_` and `target_std_`, appending
      `{score_col}` (float64) and `{label_col}` (int64) out-of-core.
    - to_dict() / from_dict(d) — JSON-compatible state serialization.
    """
    _layer = "window"
    is_barrier = True
    cadw_function = "fit_cusum"

    __slots__ = (
        "_value_col",
        "_k",
        "_h",
        "_contamination",
        "_batch_size",
        "_score_col",
        "_label_col",
        "_target_mean",
        "_target_std",
        "_threshold",
    )

    def __init__(
        self,
        value_col: Optional[str] = None,
        *,
        k: float = 0.5,
        h: float = 5.0,
        contamination: Optional[float] = None,
        batch_size: Optional[int] = None,
        score_col: str = "cusum_score",
        label_col: str = "cusum_label",
    ) -> None:
        self._value_col: Optional[str] = value_col
        self._k = float(k)
        self._h = float(h)
        self._contamination: Optional[float] = (
            float(contamination) if contamination is not None else None
        )
        self._batch_size = batch_size
        self._score_col = str(score_col)
        self._label_col = str(label_col)

        self._target_mean: float = 0.0
        self._target_std: float = 1.0
        self._threshold: float = float(h)

    @property
    def target_mean_(self) -> float:
        return self._target_mean

    @property
    def target_std_(self) -> float:
        return self._target_std

    @property
    def threshold_(self) -> float:
        return self._threshold

    def _resolve_col(self, df, target=None) -> str:
        col = self._value_col if self._value_col is not None else target
        if col is None:
            raise ValueError("CUSUM: value_col (or target) is required")
        if col not in df._columns:
            raise KeyError(f"CUSUM: column {col!r} not in {df._columns}")
        return col

    def _run_cusum_batch(
        self,
        x_b: np.ndarray,
        target: float,
        sigma: float,
        s_pos_cur: float,
        s_neg_cur: float,
        is_first: bool,
    ) -> tuple[np.ndarray, float, float, bool]:
        nb = len(x_b)
        z_b = (x_b - target) / sigma
        scores_b = np.empty(nb, dtype=np.float64)
        k_scaled = self._k
        h_scaled = self._h
        for i in range(nb):
            zt = float(z_b.take(i))
            if is_first:
                s_pos_cur = max(0.0, zt - k_scaled)
                s_neg_cur = max(0.0, -zt - k_scaled)
                is_first = False
            else:
                s_pos_cur = max(0.0, s_pos_cur + zt - k_scaled)
                s_neg_cur = max(0.0, s_neg_cur - zt - k_scaled)
            scores_b.put(i, max(s_pos_cur, s_neg_cur))
            if s_pos_cur > h_scaled:
                s_pos_cur = 0.0
            if s_neg_cur > h_scaled:
                s_neg_cur = 0.0
        return scores_b, s_pos_cur, s_neg_cur, is_first

    def fit(self, df, target=None, *, memory_guard: Optional[MemoryGuard] = None):
        col = self._resolve_col(df, target=target)
        self._value_col = col
        mg = memory_guard if memory_guard is not None else getattr(df, "_memory_guard", None)

        if mg is not None and hasattr(mg, "check_state"):
            mg.check_state(256, name="cusum.state")

        bs = self._batch_size
        if bs is None and mg is not None:
            try:
                row_size = mg.estimate_row_size_from_schema(df._dataset.schema)
                bs = mg.get_batch_rows(
                    row_size_bytes=row_size,
                    expansion_factor=3.0,
                    state_bytes=256,
                )
            except Exception:
                bs = None

        wn = 0
        wmean = 0.0
        wM2 = 0.0
        for b in df._iter_filtered_batches(batch_size=bs):
            if mg is not None and hasattr(mg, "check_batch"):
                mg.check_batch(b, name="cusum.batch_welford", extra_factor=2.0)
            x_b = (
                b.column(col)
                .cast(pa.float64(), safe=False)
                .to_numpy(zero_copy_only=False)
            )
            nb = len(x_b)
            if nb == 0:
                continue
            batch_mean = float(x_b.mean())
            batch_M2 = float(((x_b - batch_mean) ** 2).sum())
            total_n = wn + nb
            delta = batch_mean - wmean
            wmean = wmean + delta * nb / total_n
            wM2 = wM2 + batch_M2 + delta * delta * wn * nb / total_n
            wn = total_n

        if wn < 3:
            raise ValueError(f"CUSUM: series too short (min 3), got {wn}")

        sigma = math.sqrt(wM2 / wn) if wn > 0 else 0.0
        if sigma < 1e-12:
            sigma = 1e-12

        self._target_mean = float(wmean)
        self._target_std = float(sigma)

        if self._contamination is not None:
            all_scores = []
            s_pos_cur = 0.0
            s_neg_cur = 0.0
            is_first = True
            for b in df._iter_filtered_batches(batch_size=bs):
                x_b = (
                    b.column(col)
                    .cast(pa.float64(), safe=False)
                    .to_numpy(zero_copy_only=False)
                )
                if len(x_b) == 0:
                    continue
                scores_b, s_pos_cur, s_neg_cur, is_first = self._run_cusum_batch(
                    x_b, self._target_mean, self._target_std,
                    s_pos_cur, s_neg_cur, is_first,
                )
                all_scores.append(scores_b)
            scores = np.concatenate(all_scores) if all_scores else np.zeros(0)
            thresh = float(np.percentile(scores, 100.0 * (1.0 - self._contamination)))
            self._threshold = thresh if thresh > 0 else self._h
        else:
            self._threshold = float(self._h)

        self._fitted_ = True

        try:
            log_fit("cusum", state_bytes=self.state_bytes())
        except Exception:
            pass
        return self

    def predict(self, df):
        assert self._value_col is not None
        self._ensure_ready_for("predict")
        assert self._value_col is not None
        self._ensure_input_columns([self._value_col], df._columns, operation="predict")

        orig_schema = df._dataset.schema
        assert orig_schema is not None
        out_fields = [orig_schema.field(c) for c in df._columns]
        out_fields.append(pa.field(self._score_col, pa.float64(), nullable=True))
        out_fields.append(pa.field(self._label_col, pa.int64(), nullable=True))
        out_schema = pa.schema(out_fields)

        col = self._value_col
        target = self._target_mean
        sigma = self._target_std
        thresh = self._threshold
        mg = getattr(df, "_memory_guard", None)

        def _iter_pred():
            s_pos_cur = 0.0
            s_neg_cur = 0.0
            is_first = True
            for b in df._iter_filtered_batches(batch_size=self._batch_size):
                if mg is not None and hasattr(mg, "check_batch"):
                    mg.check_batch(b, name="cusum.predict", extra_factor=3.0)
                x_b = (
                    b.column(col)
                    .cast(pa.float64(), safe=False)
                    .to_numpy(zero_copy_only=False)
                )
                nb = len(x_b)
                if nb == 0:
                    scores_b = np.zeros(0, dtype=np.float64)
                else:
                    scores_b, s_pos_cur, s_neg_cur, is_first = self._run_cusum_batch(
                        x_b, target, sigma, s_pos_cur, s_neg_cur, is_first
                    )
                labels_b = (scores_b > thresh).astype(np.int64)
                arrays = [b.column(c) for c in df._columns]
                arrays.append(pa.array(scores_b, type=pa.float64()))
                arrays.append(pa.array(labels_b, type=pa.int64()))
                yield pa.RecordBatch.from_arrays(arrays, schema=out_schema)

        new_ds = Dataset.from_batches(out_schema, _iter_pred(), df._new_dataset_dir())
        return df.__class__(
            new_ds,
            memory_guard=df._memory_guard,
            spill_dir=df._spill_dir,
        )

    def estimate_state_bytes(self, dc) -> int:
        from cadw.core.yaml_formula_model import estimate_card_state_bytes

        return int(estimate_card_state_bytes("fit_cusum", dc))

    def state_bytes(self) -> int:
        if not self._fitted_:
            return 0
        return (
            _state_bytes_recursive(self._value_col)
            + _state_bytes_recursive(self._target_mean)
            + _state_bytes_recursive(self._target_std)
            + _state_bytes_recursive(self._threshold)
            + 64
        )

    def to_dict(self) -> dict:
        return {
            "value_col": self._value_col,
            "k": self._k,
            "h": self._h,
            "contamination": self._contamination,
            "batch_size": self._batch_size,
            "score_col": self._score_col,
            "label_col": self._label_col,
            "target_mean": self._target_mean,
            "target_std": self._target_std,
            "threshold": self._threshold,
            "fitted": bool(self._fitted_),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "CUSUM":
        obj = cls(
            value_col=d.get("value_col"),
            k=d.get("k", 0.5),
            h=d.get("h", 5.0),
            contamination=d.get("contamination"),
            batch_size=d.get("batch_size"),
            score_col=d.get("score_col", "cusum_score"),
            label_col=d.get("label_col", "cusum_label"),
        )
        if d.get("fitted"):
            obj._target_mean = float(d.get("target_mean", 0.0))
            obj._target_std = float(d.get("target_std", 1.0))
            obj._threshold = float(d.get("threshold", obj._h))
            obj._fitted_ = True
        return obj


def _register_cusum():
    """Register CUSUM with Pipeline step registry."""
    try:
        from cadw.pipeline import register_step_type
    except Exception:
        return
    try:
        register_step_type(CUSUM.__name__, CUSUM)
    except Exception:
        pass


_register_cusum()
