"""BinarySegmentation: greedy top-down change-point detection (L2 cost).

Recursively split the series at the point that maximizes L2 cost
reduction, until n_bkps change-points detected. Reference:
ruptures Binseg (Truong, Oudre, Vayatis 2020).

Algorithm (paper faithful):
  cost(segment) = sum((x - mean)^2)
  parent_cost = cost(full)
  for split i in [min_size, n-min_size]:
      gain = parent_cost - cost(left) - cost(right)
  best_i = argmax gain
  Repeat on best segment until n_bkps boundaries found.

Score: 1.0 at each detected changepoint timestamp, 0.0 elsewhere.
Detections are timestamps, not intervals; the source of
detection_delay / timing error evaluation in D3.2.

Pure numpy — no sklearn/scipy/ruptures/torch in cadw/ (AST-guard
test_no_bench_deps_in_core.py).
"""
from __future__ import annotations

import sys as _sys
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pyarrow as pa

from cadw.core.memory_guard import MemoryGuard, probe_limit_mb as _probe_memory_limit_mb
from cadw.dataset import Dataset
from cadw.ml._logging import log_fit
from cadw.steps.base import Model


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
class BinSegResult:
    decision_scores: np.ndarray
    labels: np.ndarray
    threshold: float
    changepoints: np.ndarray
    segments: list
    n_bkps: int
    min_size: int
    contamination: float | None


def _segment_cost(x: np.ndarray) -> float:
    """L2 cost (SSE): sum((x - mean)^2)."""
    if len(x) == 0:
        return 0.0
    mu = float(x.mean())
    return float(((x - mu) ** 2).sum())


def _best_split_from_cs(
    cs: np.ndarray, cs2: np.ndarray,
    lo: int, hi: int, min_size: int,
) -> tuple[int, float]:
    """Return (split_index_global, gain) using global prefix arrays.

    v0.9.181: replaces per-call np.cumsum(x[lo:hi]) (O(hi-lo) alloc each
    call, cumulatively O(n*n_bkps) temporaries) with O(1)-per-query access
    on precomputed global prefix arrays.
    """
    n_seg = hi - lo
    if n_seg < 2 * min_size:
        return -1, 0.0

    cs_lo_minus_1 = float(cs[lo - 1]) if lo > 0 else 0.0
    cs2_lo_minus_1 = float(cs2[lo - 1]) if lo > 0 else 0.0

    s_parent = float(cs[hi - 1]) - cs_lo_minus_1
    s2_parent = float(cs2[hi - 1]) - cs2_lo_minus_1
    parent_cost = s2_parent - s_parent * s_parent / n_seg

    best_i, best_gain = -1, 0.0
    for i in range(lo + min_size, hi - min_size + 1):
        n_l = i - lo
        n_r = hi - i
        s_l = float(cs[i - 1]) - cs_lo_minus_1
        s2_l = float(cs2[i - 1]) - cs2_lo_minus_1
        cost_l = s2_l - s_l * s_l / n_l
        s_r = s_parent - s_l
        s2_r = s2_parent - s2_l
        cost_r = s2_r - s_r * s_r / n_r
        gain = parent_cost - cost_l - cost_r
        if gain > best_gain:
            best_gain, best_i = gain, i
    return best_i, best_gain


def _best_split(x: np.ndarray, min_size: int) -> tuple[int, float]:
    """Legacy wrapper (v0.9.181): returns local split index for x[0:n]."""
    x = np.asarray(x, dtype=np.float64).ravel()
    n = len(x)
    if n < 2 * min_size:
        return -1, 0.0
    cs = np.cumsum(x)
    cs2 = np.cumsum(x * x)
    gi, gain = _best_split_from_cs(cs, cs2, 0, n, min_size)
    if gi < 0:
        return -1, 0.0
    return gi, gain

def fit_binseg(
    series: np.ndarray,
    *,
    n_bkps: int = 3,
    min_size: int = 20,
    contamination: float | None = None,
    guard=None,
) -> BinSegResult:
    """Binary segmentation change-point detection.

    Parameters
    ----------
    series : np.ndarray, shape (n,)
    n_bkps : int, default=3
        Number of change-points to detect.
    min_size : int, default=20
        Minimum segment length.
    contamination : float | None, default=None
        If set, threshold = percentile(1-contamination) on scores,
        otherwise threshold = 0.5 (score > 0.5 = flagged cp).
    guard : MemoryGuard | None

    Returns
    -------
    BinSegResult
    """
    x = np.asarray(series, dtype=np.float64).ravel()
    n = len(x)
    if n < 2 * min_size:
        raise ValueError(
            f"series length {n} < 2*min_size={2*min_size}")
    if n_bkps < 1:
        raise ValueError(f"n_bkps must be >= 1, got {n_bkps}")
    if min_size < 1:
        raise ValueError(f"min_size must be >= 1, got {min_size}")

    est_bytes = 5 * n * 8 + 512
    if guard is not None:
        has_check_state = (
            hasattr(guard, "check_state") and callable(guard.check_state))
        if has_check_state:
            guard.check_state(est_bytes, name="binseg.state")
        else:
            limit_mb = _probe_memory_limit_mb(guard)
            if limit_mb is not None and limit_mb > 0:
                if est_bytes > limit_mb * 1024 * 1024:
                    from cadw.core.memory_guard import MemoryLimitExceeded
                    raise MemoryLimitExceeded(
                        f"BinSeg estimated {est_bytes} bytes > "
                        f"guard {limit_mb * 1024 * 1024:.0f} bytes")

    cs = np.cumsum(x)
    cs2 = np.cumsum(x * x)

    segments: list[tuple[int, int]] = [(0, n)]
    while len(segments) < n_bkps + 1:
        best_seg_idx = -1
        best_split_global = -1
        best_gain = 0.0
        for k, (lo, hi) in enumerate(segments):
            gi, g = _best_split_from_cs(cs, cs2, lo, hi, min_size)
            if gi < 0:
                continue
            if g > best_gain:
                best_gain = g
                best_seg_idx = k
                best_split_global = gi
        if best_seg_idx < 0 or best_gain <= 1e-12:
            break
        lo, hi = segments[best_seg_idx]
        mid = best_split_global
        segments[best_seg_idx] = (lo, mid)
        segments.insert(best_seg_idx + 1, (mid, hi))

    changepoints = np.array([hi for (_, hi) in segments[:-1]], dtype=np.int64)
    scores = np.zeros(n, dtype=np.float64)
    for cp in changepoints:
        if 0 <= int(cp) < n:
            scores[int(cp)] = 1.0

    if contamination is not None:
        threshold = float(np.percentile(
            scores, 100.0 * (1.0 - contamination)))
        if threshold <= 0:
            threshold = 0.5
    else:
        threshold = 0.5

    labels = (scores > threshold).astype(int)

    return BinSegResult(
        decision_scores=scores,
        labels=labels,
        threshold=threshold,
        changepoints=changepoints,
        segments=segments,
        n_bkps=n_bkps,
        min_size=min_size,
        contamination=contamination,
    )


class BinarySegmentation(Model):
    """Binary Segmentation change-point detection step (Pattern A — inline).

    - fit(df, target=None) -> self: detects top-down L2 change-points on
      `value_col` (or `target` if `value_col` is None) and stores
      changepoints_, segments_, and threshold_.
    - predict(df) -> CadwDataFrame: detects change-points on df's series and
      appends `{score_col}` (float64) and `{label_col}` (int64).
    - to_dict() / from_dict(d) — JSON-compatible state serialization.
    """
    _layer = "window"
    is_barrier = True
    cadw_function = "fit_binseg"

    __slots__ = (
        "_value_col",
        "_n_bkps",
        "_min_size",
        "_contamination",
        "_batch_size",
        "_score_col",
        "_label_col",
        "_changepoints",
        "_segments",
        "_threshold",
    )

    def __init__(
        self,
        value_col: Optional[str] = None,
        *,
        n_bkps: int = 3,
        min_size: int = 20,
        contamination: Optional[float] = None,
        batch_size: Optional[int] = None,
        score_col: str = "changepoint_score",
        label_col: str = "changepoint_label",
    ) -> None:
        if int(n_bkps) < 1:
            raise ValueError(f"BinarySegmentation: n_bkps must be >= 1, got {n_bkps}")
        if int(min_size) < 1:
            raise ValueError(f"BinarySegmentation: min_size must be >= 1, got {min_size}")
        self._value_col: Optional[str] = value_col
        self._n_bkps = int(n_bkps)
        self._min_size = int(min_size)
        self._contamination: Optional[float] = (
            float(contamination) if contamination is not None else None
        )
        self._batch_size = batch_size
        self._score_col = str(score_col)
        self._label_col = str(label_col)

        self._changepoints: Optional[np.ndarray] = None
        self._segments: list[tuple[int, int]] = []
        self._threshold: float = 0.5

    @property
    def changepoints_(self) -> Optional[np.ndarray]:
        return self._changepoints

    @property
    def segments_(self) -> list[tuple[int, int]]:
        return list(self._segments)

    @property
    def threshold_(self) -> float:
        return self._threshold

    def _resolve_col(self, df, target=None) -> str:
        col = self._value_col if self._value_col is not None else target
        if col is None:
            raise ValueError("BinarySegmentation: value_col (or target) is required")
        if col not in df._columns:
            raise KeyError(f"BinarySegmentation: column {col!r} not in {df._columns}")
        return col

    def _read_series(self, df, col: str, mg=None) -> np.ndarray:
        parts = []
        for b in df._iter_filtered_batches(batch_size=self._batch_size):
            if mg is not None and hasattr(mg, "check_batch"):
                mg.check_batch(b, name="binseg.batch", extra_factor=2.0)
            arr = (
                b.column(col)
                .cast(pa.float64(), safe=False)
                .to_numpy(zero_copy_only=False)
            )
            if arr.size > 0:
                parts.append(arr)
        if not parts:
            raise ValueError(f"BinarySegmentation: column {col!r} is empty")
        return np.concatenate(parts) if len(parts) > 1 else parts[0]

    def fit(self, df, target=None, *, memory_guard: Optional[MemoryGuard] = None):
        col = self._resolve_col(df, target=target)
        self._value_col = col
        mg = memory_guard if memory_guard is not None else getattr(df, "_memory_guard", None)

        x = self._read_series(df, col, mg=mg)
        res = fit_binseg(
            x,
            n_bkps=self._n_bkps,
            min_size=self._min_size,
            contamination=self._contamination,
            guard=mg,
        )
        self._changepoints = res.changepoints.copy()
        self._segments = list(res.segments)
        self._threshold = float(res.threshold)
        self._fitted_ = True

        try:
            log_fit("binseg", state_bytes=self.state_bytes())
        except Exception:
            pass
        return self

    def predict(self, df):
        assert self._value_col is not None
        self._ensure_ready_for("predict")
        assert self._value_col is not None
        self._ensure_input_columns([self._value_col], df._columns, operation="predict")

        mg = getattr(df, "_memory_guard", None)
        x = self._read_series(df, self._value_col, mg=mg)
        res = fit_binseg(
            x,
            n_bkps=self._n_bkps,
            min_size=self._min_size,
            contamination=self._contamination,
            guard=mg,
        )
        scores = res.decision_scores
        labels = (scores > self._threshold).astype(np.int64)

        orig_schema = df._dataset.schema
        assert orig_schema is not None
        out_fields = [orig_schema.field(c) for c in df._columns]
        out_fields.append(pa.field(self._score_col, pa.float64(), nullable=True))
        out_fields.append(pa.field(self._label_col, pa.int64(), nullable=True))
        out_schema = pa.schema(out_fields)

        def _iter_out():
            offset = 0
            for b in df._iter_filtered_batches(batch_size=self._batch_size):
                m = b.num_rows
                arrays = [b.column(c) for c in df._columns]
                arrays.append(pa.array(scores[offset:offset + m], type=pa.float64()))
                arrays.append(pa.array(labels[offset:offset + m], type=pa.int64()))
                offset += m
                yield pa.RecordBatch.from_arrays(arrays, schema=out_schema)

        new_ds = Dataset.from_batches(out_schema, _iter_out(), df._new_dataset_dir())
        return df.__class__(
            new_ds,
            memory_guard=df._memory_guard,
            spill_dir=df._spill_dir,
        )

    def estimate_state_bytes(self, dc) -> int:
        from cadw.core.yaml_formula_model import estimate_card_state_bytes

        return int(
            estimate_card_state_bytes(
                "fit_binseg",
                dc,
                n_bkps=self._n_bkps,
                min_size=self._min_size,
            )
        )

    def state_bytes(self) -> int:
        if self._changepoints is None:
            return 0
        return (
            _state_bytes_recursive(self._value_col)
            + _state_bytes_recursive(self._changepoints)
            + _state_bytes_recursive(self._segments)
            + _state_bytes_recursive(self._threshold)
        )

    def to_dict(self) -> dict:
        return {
            "value_col": self._value_col,
            "n_bkps": self._n_bkps,
            "min_size": self._min_size,
            "contamination": self._contamination,
            "batch_size": self._batch_size,
            "score_col": self._score_col,
            "label_col": self._label_col,
            "changepoints": (
                self._changepoints.tolist()
                if self._changepoints is not None
                else None
            ),
            "segments": [[int(lo), int(hi)] for lo, hi in self._segments],
            "threshold": self._threshold,
            "fitted": bool(self._fitted_),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "BinarySegmentation":
        obj = cls(
            value_col=d.get("value_col"),
            n_bkps=d.get("n_bkps", 3),
            min_size=d.get("min_size", 20),
            contamination=d.get("contamination"),
            batch_size=d.get("batch_size"),
            score_col=d.get("score_col", "changepoint_score"),
            label_col=d.get("label_col", "changepoint_label"),
        )
        if d.get("fitted") and d.get("changepoints") is not None:
            obj._changepoints = np.asarray(d["changepoints"], dtype=np.int64)
            obj._segments = [
                (int(lo), int(hi)) for lo, hi in d.get("segments", [])
            ]
            obj._threshold = float(d.get("threshold", 0.5))
            obj._fitted_ = True
        return obj


def _register_binseg():
    """Register BinarySegmentation with Pipeline step registry."""
    try:
        from cadw.pipeline import register_step_type
    except Exception:
        return
    try:
        register_step_type(BinarySegmentation.__name__, BinarySegmentation)
    except Exception:
        pass


_register_binseg()
