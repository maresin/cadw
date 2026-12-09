"""ZMS: rolling z-score anomaly detector.

For each timestamp t with trailing window [t-w+1, t]:
  mu = mean(window)
  sigma = std(window)
  score[t] = |x[t] - mu| / sigma   (sigma floored to eps)
  anomaly if score > threshold

Simplest univariate point-anomaly detector after Hampel. Reference:
Merlion.models.anomaly.zms.ZMS (with TemporalResample + LagTransform
preprocessing stripped for native CADW use).

Pure numpy — no sklearn/scipy/merlion/torch in cadw/ (AST-guard).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Union

import numpy as np
import pyarrow as pa

from cadw.core.memory_guard import MemoryGuard
from cadw.core.memory_guard import probe_limit_mb as _probe_memory_limit_mb
from cadw.core.spill import AutoArrayResult, SpillArray
from cadw.dataset import Dataset
from cadw.steps.base import Model


@dataclass
class ZMSResult:
    """ZMS fit result (v0.9.113 dual).

    `decision_scores` / `labels`: np.ndarray (in-memory, legacy np.ndarray
    input or output="memory") or AutoArrayResult (df input,
    output="auto"|"disk"). `is_spilled` is True only for the latter;
    use `.to_numpy()` (raises if spilled) or iterate for streaming.
    """
    decision_scores: Union[np.ndarray, AutoArrayResult]
    labels: Union[np.ndarray, AutoArrayResult]
    threshold: float
    window_size: int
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


def _resolve_chunk_nw_zms(w: int, guard=None) -> int:
    """v0.9.91-S6a: chunk size so peak RAM stays O(chunk*w).

    Bytes per window: view (w*8) + mean+std temp (~w*8). Total 2*w*8.
    """
    default_target = 8 * 1024 * 1024
    target_bytes = default_target
    if guard is not None:
        sl = getattr(guard, "state_limit_bytes", None)
        if isinstance(sl, (int, float)) and sl > 0:
            target_bytes = min(int(target_bytes), max(1, int(sl) // 8))
    bytes_per_window = 8 * max(int(w), 1) * 2
    n = max(100, target_bytes // bytes_per_window)
    return min(10_000, n)


def fit_zms(
    df_or_series,
    value_col: Optional[str] = None,
    *,
    window_size: int = 50,
    threshold: float = 3.0,
    contamination: Optional[float] = None,
    guard=None,
    output: str = "auto",
    batch_size: "int | None" = None,
) -> ZMSResult:
    """Rolling z-score anomaly detection (v0.9.113 dual dispatch).

    df path (new, OOC-capable):
        fit_zms(df, value_col, output="auto")   -> SpillArray output
        fit_zms(df, value_col, output="memory") -> np.ndarray output
        fit_zms(df, value_col, output="disk")   -> forced spill

    Legacy np.ndarray path (back-compat, unchanged):
        fit_zms(series)   # in-memory, equivalent to output="memory"

    `contamination` requires output="memory" (percentile over full array).
    """
    is_df = (hasattr(df_or_series, "_iter_filtered_batches")
             and hasattr(df_or_series, "_columns"))
    if is_df:
        if value_col is None:
            raise ValueError(
                "fit_zms: value_col required when df is passed")
        if value_col not in df_or_series._columns:
            raise KeyError(
                f"fit_zms: column {value_col!r} not in {df_or_series._columns}")
        return _fit_zms_df(
            df_or_series, value_col,
            window_size=window_size, threshold=threshold,
            contamination=contamination, guard=guard, output=output,
            batch_size=batch_size,
        )
    if value_col is not None:
        raise ValueError(
            "fit_zms: value_col only used with df input; omit for np.ndarray")
    return _fit_zms_series(
        df_or_series,
        window_size=window_size, threshold=threshold,
        contamination=contamination, guard=guard,
    )


def _fit_zms_df(df, value_col, *, window_size, threshold, contamination,
                guard, output, batch_size=None):
    """df streaming ZMS; SpillArray output (unless output='memory')."""
    w = int(window_size)
    if w < 1:
        raise ValueError(f"window_size must be >= 1; got {w}")
    if output not in ("memory", "auto", "disk"):
        raise ValueError(
            f"output must be 'memory'|'auto'|'disk'; got {output!r}")
    if output != "memory" and contamination is not None:
        raise NotImplementedError(
            f"fit_zms: contamination={contamination!r} requires "
            f"output='memory' (percentile needs full array); "
            f"got output={output!r}")

    mg = guard if guard is not None else getattr(df, "_memory_guard", None)

    if batch_size is None:
        try:
            schema = df._dataset.schema
            assert mg is not None and schema is not None
            row_size = mg.estimate_row_size_from_schema(schema)
            state_bytes = (w - 1) * 8 * 2
            batch_size = mg.get_batch_rows(
                row_size_bytes=row_size,
                expansion_factor=3.0,
                state_bytes=state_bytes,
            )
        except Exception:
            batch_size = max(w * 20, 10_000)

    all_scores: list[np.ndarray] = []
    all_labels: list[np.ndarray] = []
    scores_buf: Optional[SpillArray] = None
    labels_buf: Optional[SpillArray] = None
    if output != "memory":
        spill_ratio = 0.0 if output == "disk" else 0.5
        scores_buf = SpillArray(
            guard=mg, width=1, dtype=np.float64,
            name="zms.scores", spill_ratio=spill_ratio)
        labels_buf = SpillArray(
            guard=mg, width=1, dtype=np.float64,
            name="zms.labels", spill_ratio=spill_ratio)

    tail = None
    total_n = 0
    for b in df._iter_filtered_batches(batch_size=batch_size):
        if mg is not None and hasattr(mg, "check_batch"):
            mg.check_batch(b, name="zms.batch", extra_factor=3.0)
        x_b = b.column(value_col).cast(
            pa.float64(), safe=False).to_numpy(zero_copy_only=False)
        if x_b.size == 0:
            continue
        if tail is None:
            tail = np.full(w - 1, x_b.item(0), dtype=np.float64)
        x_full = np.concatenate([tail, x_b])
        n_cur = len(x_b)
        view = np.lib.stride_tricks.sliding_window_view(x_full, w)
        chunk = _resolve_chunk_nw_zms(w, mg)
        mu = np.empty(n_cur, dtype=np.float64)
        sigma = np.empty(n_cur, dtype=np.float64)
        for i in range(0, n_cur, chunk):
            end = min(i + chunk, n_cur)
            nb = end - i
            if mg is not None and hasattr(mg, "check_state"):
                mg.check_state(nb * w * 8 * 2, name="zms.chunk")
            blk = np.ascontiguousarray(view[i:end])
            mu[i:end] = blk.mean(axis=1)
            sigma[i:end] = blk.std(axis=1)
        sigma = np.where(sigma < 1e-12, 1e-12, sigma)
        scores = np.abs(x_b - mu) / sigma

        if output == "memory":
            all_scores.append(scores)
            all_labels.append((scores > float(threshold)).astype(int))
        else:
            assert scores_buf is not None and labels_buf is not None
            scores_buf.write_array(scores.reshape(-1, 1))
            labels_buf.write_array(
                (scores > float(threshold)).astype(np.float64).reshape(-1, 1))

        tail = x_full[-(w - 1):] if w > 1 else np.array([], dtype=np.float64)
        total_n += n_cur

    if total_n < w:
        raise ValueError(f"series length {total_n} < window_size {w}")

    if output == "memory":
        scores = np.concatenate(all_scores) if all_scores else np.zeros(0)
        labels = (np.concatenate(all_labels) if all_labels
                  else np.zeros(0, dtype=int))
        if contamination is not None:
            thr = float(np.percentile(
                scores, 100.0 * (1.0 - contamination)))
            if thr <= 0:
                thr = float(threshold)
            labels = (scores > thr).astype(int)
        else:
            thr = float(threshold)
        return ZMSResult(
            decision_scores=scores, labels=labels,
            threshold=thr, window_size=w,
            contamination=contamination, is_spilled=False,
        )
    assert scores_buf is not None and labels_buf is not None
    return ZMSResult(
        decision_scores=scores_buf.finalize(),
        labels=labels_buf.finalize(),
        threshold=float(threshold), window_size=w,
        contamination=contamination, is_spilled=True,
    )


def _fit_zms_series(
    series: np.ndarray,
    *,
    window_size: int = 50,
    threshold: float = 3.0,
    contamination: float | None = None,
    guard=None,
) -> ZMSResult:
    """Rolling z-score anomaly detection."""
    x = np.asarray(series, dtype=np.float64).ravel()
    n = len(x)
    if n < window_size:
        raise ValueError(
            f"series length {n} < window_size {window_size}")

    has_check_state = (
        guard is not None and hasattr(guard, "check_state")
        and callable(guard.check_state)
    )
    if guard is not None and not has_check_state:
        est_bytes = int(n * window_size * 8 * 2)
        limit_mb = _probe_memory_limit_mb(guard)
        if limit_mb is not None and limit_mb > 0:
            if est_bytes > limit_mb * 1024 * 1024:
                from cadw.core.memory_guard import MemoryLimitExceeded
                raise MemoryLimitExceeded(
                    f"ZMS estimated {est_bytes} bytes > "
                    f"guard {limit_mb * 1024 * 1024:.0f} bytes")

    padded = np.concatenate([np.full(window_size - 1, x.item(0)), x])
    view = np.lib.stride_tricks.sliding_window_view(padded, window_size)
    n_w = len(view)
    chunk = _resolve_chunk_nw_zms(window_size, guard)

    mu = np.empty(n_w, dtype=np.float64)
    sigma = np.empty(n_w, dtype=np.float64)
    for i in range(0, n_w, chunk):
        end = min(i + chunk, n_w)
        nb = end - i
        if guard is not None and has_check_state:
            guard.check_state(
                nb * window_size * 8 * 2, name="zms.chunk")
        blk = np.ascontiguousarray(view[i:end])
        mu[i:end] = blk.mean(axis=1)
        sigma[i:end] = blk.std(axis=1)
    sigma = np.where(sigma < 1e-12, 1e-12, sigma)

    scores = np.abs(x - mu) / sigma

    if contamination is not None:
        thr = float(np.percentile(
            scores, 100.0 * (1.0 - contamination)))
        if thr <= 0:
            thr = float(threshold)
    else:
        thr = float(threshold)

    labels = (scores > thr).astype(int)

    return ZMSResult(
        decision_scores=scores,
        labels=labels,
        threshold=thr,
        window_size=window_size,
        contamination=contamination,
    )

class ZMS(Model):
    """Rolling z-score univariate anomaly detection step (Pattern A — inline).

    - fit(df, target=None) -> self: validates `value_col` (or `target`) and
      resolves `threshold_` (either fixed `threshold` or quantile when
      `contamination` is set; `O(1)` / 256 B state).
    - predict(df) -> CadwDataFrame: streams batches out-of-core with a trailing
      `(window_size - 1)` buffer and appends `{score_col}` (`float64`) and
      `{label_col}` (`int64`).
    - to_dict() / from_dict(d) — JSON-compatible state serialization.
    """
    _layer = "window"
    is_barrier = False
    cadw_function = "fit_zms"

    __slots__ = (
        "_value_col",
        "_window_size",
        "_threshold_init",
        "_contamination",
        "_batch_size",
        "_score_col",
        "_label_col",
        "_threshold",
    )

    def __init__(
        self,
        value_col: Optional[str] = None,
        *,
        window_size: int = 50,
        threshold: float = 3.0,
        contamination: Optional[float] = None,
        batch_size: Optional[int] = None,
        score_col: str = "anomaly_score",
        label_col: str = "anomaly_label",
    ) -> None:
        if int(window_size) < 1:
            raise ValueError(f"ZMS: window_size must be >= 1; got {window_size}")
        self._value_col: Optional[str] = str(value_col) if value_col is not None else None
        self._window_size = int(window_size)
        self._threshold_init = float(threshold)
        self._contamination: Optional[float] = (
            float(contamination) if contamination is not None else None
        )
        self._batch_size = batch_size
        self._score_col = str(score_col)
        self._label_col = str(label_col)
        self._threshold: float = float(threshold)

    @property
    def threshold_(self) -> float:
        return self._threshold

    def _resolve_col(self, df, target=None) -> str:
        col = self._value_col if self._value_col is not None else target
        if col is None:
            raise ValueError("ZMS: value_col (or target) is required")
        if col not in df._columns:
            raise KeyError(f"ZMS: column {col!r} not in {df._columns}")
        return str(col)

    def _score_chunk(
        self,
        x_b: np.ndarray,
        tail: Optional[np.ndarray],
        mg: Optional[MemoryGuard],
    ) -> tuple[np.ndarray, np.ndarray]:
        w = self._window_size
        if tail is None:
            tail = np.full(w - 1, x_b.item(0), dtype=np.float64)
        x_full = np.concatenate([tail, x_b]) if w > 1 else x_b
        n_cur = len(x_b)
        view = np.lib.stride_tricks.sliding_window_view(x_full, w)
        chunk = _resolve_chunk_nw_zms(w, mg)
        mu = np.empty(n_cur, dtype=np.float64)
        sigma = np.empty(n_cur, dtype=np.float64)
        for i in range(0, n_cur, chunk):
            end = min(i + chunk, n_cur)
            nb = end - i
            if mg is not None and hasattr(mg, "check_state"):
                mg.check_state(nb * w * 8 * 2, name="zms.chunk")
            blk = np.ascontiguousarray(view[i:end])
            mu[i:end] = blk.mean(axis=1)
            sigma[i:end] = blk.std(axis=1)
        sigma = np.where(sigma < 1e-12, 1e-12, sigma)
        scores = np.abs(x_b - mu) / sigma
        next_tail = x_full[-(w - 1):] if w > 1 else np.array([], dtype=np.float64)
        return scores, next_tail

    def fit(self, df, target=None, *, memory_guard: Optional[MemoryGuard] = None):
        col = self._resolve_col(df, target=target)
        self._value_col = col
        mg = memory_guard if memory_guard is not None else getattr(df, "_memory_guard", None)

        if self._contamination is not None:
            res = _fit_zms_df(
                df,
                col,
                window_size=self._window_size,
                threshold=self._threshold_init,
                contamination=self._contamination,
                guard=mg,
                output="memory",
                batch_size=self._batch_size,
            )
            self._threshold = float(res.threshold)
        else:
            if mg is not None and hasattr(mg, "check_state"):
                mg.check_state(256, name="zms.state")
            tail: Optional[np.ndarray] = None
            total_n = 0
            for b in df._iter_filtered_batches(batch_size=self._batch_size):
                if mg is not None and hasattr(mg, "check_batch"):
                    mg.check_batch(b, name="zms.batch", extra_factor=3.0)
                x_b = np.asarray(
                    b.column(col).cast(pa.float64(), safe=False).to_numpy(zero_copy_only=False),
                    dtype=np.float64,
                )
                if x_b.size == 0:
                    continue
                _, tail = self._score_chunk(x_b, tail, mg)
                total_n += len(x_b)
            if total_n < self._window_size:
                raise ValueError(f"ZMS: series length {total_n} < window_size {self._window_size}")
            self._threshold = float(self._threshold_init)

        self._fitted_ = True
        return self

    def predict_numpy(self, series: np.ndarray) -> np.ndarray:
        self._ensure_ready_for("predict_numpy")
        arr = np.asarray(series, dtype=np.float64).ravel()
        if len(arr) < self._window_size:
            raise ValueError(
                f"ZMS: series length {len(arr)} < window_size {self._window_size}"
            )
        scores, _ = self._score_chunk(arr, None, None)
        return scores

    def predict(self, df):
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
        thr = self._threshold
        mg = getattr(df, "_memory_guard", None)

        def _iter_pred():
            tail: Optional[np.ndarray] = None
            for b in df._iter_filtered_batches(batch_size=self._batch_size):
                if mg is not None and hasattr(mg, "check_batch"):
                    mg.check_batch(b, name="zms.predict", extra_factor=2.0)
                x_b = np.asarray(
                    b.column(col).cast(pa.float64(), safe=False).to_numpy(zero_copy_only=False),
                    dtype=np.float64,
                )
                if x_b.size == 0:
                    continue
                sc_b, tail = self._score_chunk(x_b, tail, mg)
                lab_b = (sc_b > thr).astype(np.int64)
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

    def estimate_state_bytes(self, dc) -> int:
        from cadw.core.yaml_formula_model import estimate_card_state_bytes

        try:
            return int(
                estimate_card_state_bytes("fit_zms", dc, w=self._window_size)
            )
        except KeyError:
            return 256

    def state_bytes(self) -> int:
        return 256 if self._fitted_ else 0

    def to_dict(self) -> dict:
        return {
            "value_col": self._value_col,
            "window_size": self._window_size,
            "threshold_init": self._threshold_init,
            "contamination": self._contamination,
            "batch_size": self._batch_size,
            "score_col": self._score_col,
            "label_col": self._label_col,
            "threshold": float(self._threshold),
            "fitted": bool(self._fitted_),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "ZMS":
        obj = cls(
            value_col=d.get("value_col"),
            window_size=d.get("window_size", 50),
            threshold=d.get("threshold_init", 3.0),
            contamination=d.get("contamination"),
            batch_size=d.get("batch_size"),
            score_col=d.get("score_col", "anomaly_score"),
            label_col=d.get("label_col", "anomaly_label"),
        )
        if d.get("fitted"):
            obj._threshold = float(d.get("threshold", obj._threshold_init))
            obj._fitted_ = True
        return obj


def _register_zms():
    """Register ZMS with Pipeline step registry."""
    try:
        from cadw.pipeline import register_step_type
    except Exception:
        return
    try:
        register_step_type(ZMS.__name__, ZMS)
    except Exception:
        pass


_register_zms()
