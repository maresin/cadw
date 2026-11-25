"""Kaplan-Meier estimator (product-limit) — out-of-core (v0.9.143, DEC-058).

Promoted from internal audit prototype. Pipeline:
  1. Count total rows (single pass, O(batch)).
  2. external_sort by time_col via cadw.ops.sort (spills runs to disk).
  3. Streaming pass over sorted runs -> step function S(t) via
     _KMAccumulator. Buffer (n_unique, 5) starts in RAM; spills to disk
     when n_unique * 40 > state_limit_bytes.

bounded_state: true — either in-RAM step function (n_unique small) or
SpillDir-backed (n_unique > cap). n-independent via external_sort +
spill. State_nbytes non-spilled: n_unique * 5 * f64 + 128.
Spilled: 256 B (Path + SpillDir refs + header).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Optional

import numpy as np
import pyarrow as pa

from cadw.core.memory_guard import MemoryGuard
from cadw.core.spill import (
    SpillDir, array_schema, array_to_record_batch, record_batch_to_numpy,
    spill_array_writer, spill_array_reader,
)
from cadw.ops.sort import external_sort, read_sorted
from cadw.dataset import Dataset
from cadw.ml._logging import log_fit
from cadw.steps.base import Model


_HEADER_BYTES = 128
_SPILLED_HEADER_BYTES = 256


class _KMAccumulator:
    """Streaming Kaplan-Meier step accumulator (see impl docstring)."""

    def __init__(self, n_total: int, mg: MemoryGuard, sdir: SpillDir,
                 max_buf_rows: int = 1024):
        self.n_total = int(n_total)
        self.mg = mg
        self.sdir = sdir
        # v0.9.229-f (P25c): cap buf at min(max_buf_rows, state_limit//40).
        # Was max(1024, state_limit//40) -> buf preallocated to state_limit
        # (~100-250MB at 500MB budget) regardless of n. Now 40KB default;
        # spills after max_buf_rows uniques. Peak becomes constant in n.
        self.cap = min(max_buf_rows, max(1, int(mg.state_limit_bytes // 40)))
        # G2 guard: cap*40 <= state_limit_bytes by construction, but AST
        # gate requires explicit check_state before np.empty.
        mg.check_state(self.cap * 5 * 8, name="km.buf")
        self.buf: Optional[np.ndarray] = np.empty((self.cap, 5), dtype=np.float64)
        self.n_buf = 0
        self.spill_path: Optional[Path] = None
        self.spill_writer = None
        self._spill_cm = None       # v0.9.229-f2: context manager handle
        self._spilled = False       # v0.9.229-f2: spill happened (finalize signal)
        self.n_spilled = 0
        self.S = 1.0
        self.greenwood = 0.0
        self.seen_before = 0
        self.cur_t: Optional[float] = None
        self.cur_d = 0
        self.cur_c = 0
        self.n_unique = 0
        self.median_survival: Optional[float] = None

    def _emit(self, t: float, n_at_risk: int, d: int):
        if n_at_risk <= 0 or d < 0:
            return
        if d > 0:
            frac = d / n_at_risk
            self.S *= (1.0 - frac)
            if n_at_risk > d:
                self.greenwood += d / (n_at_risk * (n_at_risk - d))
        row = (float(t), float(self.S), float(self.greenwood),
               float(n_at_risk), float(d))
        self.n_unique += 1
        if self.median_survival is None and self.S <= 0.5:
            self.median_survival = float(t)
        if self.spill_writer is None:
            if self.n_buf < self.cap and self.buf is not None:
                self.buf[self.n_buf] = row
                self.n_buf += 1
                return
            self._open_spill()
        self._write_one(row)

    def _open_spill(self):
        if self._spilled:
            return
        self.spill_path = self.sdir.path("km_steps.arrow")
        self._spill_cm = spill_array_writer(
            self.spill_path, array_schema(5, np.float64))
        # v0.9.229-f2: capture yielded writer. Before: __enter__() return
        # value was discarded -> 'self.spill_writer' was the
        # _GeneratorContextManager, which lacks write_batch() ->
        # AttributeError on first spill. Latent since v0.9.116 because
        # cap=max(1024, state_limit//40)=6.5M at 500MB budget: n_unique
        # <= 6.5M never spilled, so path never executed in tests.
        self.spill_writer = self._spill_cm.__enter__()
        assert self.spill_writer is not None and self.buf is not None
        chunk = 4096
        for i in range(0, self.n_buf, chunk):
            self.spill_writer.write_batch(
                array_to_record_batch(self.buf[i:i + chunk]))
        self.n_spilled = self.n_buf
        self.n_buf = 0
        self.buf = None
        self._spilled = True

    def _write_one(self, row):
        assert self.spill_writer is not None
        arr = np.asarray(row, dtype=np.float64).reshape(1, 5)
        self.spill_writer.write_batch(array_to_record_batch(arr))

    def consume_sorted_batches(self, batches, time_col: str = "t",
                               event_col: str = "e") -> None:
        for batch in batches:
            t_arr = np.asarray(batch.column(time_col).to_numpy(
                zero_copy_only=False), dtype=np.float64)
            e_arr = np.asarray(batch.column(event_col).to_numpy(
                zero_copy_only=False), dtype=np.float64) != 0.0
            n = t_arr.shape[0]
            if n == 0:
                continue
            change_idx = np.flatnonzero(np.diff(t_arr) != 0) + 1
            starts = np.concatenate(([0], change_idx))
            ends = np.concatenate((change_idx, [n]))
            for s, e in zip(starts, ends):
                t_val = float(t_arr[s])
                d = int(e_arr[s:e].sum())
                c = int((e - s) - d)
                if self.cur_t is None:
                    self.cur_t = t_val; self.cur_d = d; self.cur_c = c
                elif t_val == self.cur_t:
                    self.cur_d += d; self.cur_c += c
                else:
                    n_at_risk = self.n_total - self.seen_before
                    self._emit(self.cur_t, n_at_risk, self.cur_d)
                    self.seen_before += self.cur_d + self.cur_c
                    self.cur_t = t_val; self.cur_d = d; self.cur_c = c
        if self.cur_t is not None:
            n_at_risk = self.n_total - self.seen_before
            self._emit(self.cur_t, n_at_risk, self.cur_d)
            self.seen_before += self.cur_d + self.cur_c
            self.cur_t = None

    def close(self):
        if self._spill_cm is not None:
            self._spill_cm.__exit__(None, None, None)
            self._spill_cm = None
            self.spill_writer = None

    def finalize(self):
        if self._spilled:
            return {
                "times": None, "survival": None, "greenwood": None,
                "n_at_risk": None, "n_events": None,
                "spill_path": self.spill_path,
                "n_unique": self.n_unique,
                "median_survival": self.median_survival,
            }
        assert self.buf is not None
        return {
            "times": self.buf[:self.n_buf, 0].copy(),
            "survival": self.buf[:self.n_buf, 1].copy(),
            "greenwood": self.buf[:self.n_buf, 2].copy(),
            "n_at_risk": self.buf[:self.n_buf, 3].astype(np.int64),
            "n_events": self.buf[:self.n_buf, 4].astype(np.int64),
            "spill_path": None,
            "n_unique": self.n_unique,
            "median_survival": self.median_survival,
        }


@dataclass
class KaplanMeierModel:
    times: Optional[np.ndarray]
    survival: Optional[np.ndarray]
    greenwood: Optional[np.ndarray]
    n_at_risk: Optional[np.ndarray]
    n_events: Optional[np.ndarray]
    n_total: int
    n_unique: int
    median_survival: Optional[float]
    spill_path: Optional[Path] = None
    spill_dir: Optional[SpillDir] = None

    def state_nbytes(self) -> int:
        if self.spill_path is not None:
            return _SPILLED_HEADER_BYTES
        return int(self.n_unique * 5 * 8 + _HEADER_BYTES)

    def _iter_step_chunks(self):
        if self.spill_path is None:
            assert (
                self.times is not None
                and self.survival is not None
                and self.greenwood is not None
                and self.n_at_risk is not None
                and self.n_events is not None
            )
            yield np.column_stack([
                self.times, self.survival, self.greenwood,
                self.n_at_risk, self.n_events]).astype(np.float64)
            return
        with spill_array_reader(self.spill_path) as r:
            for rb in r:
                yield record_batch_to_numpy(rb)

    def survival_at(self, t: float) -> float:
        last = 1.0
        if self.spill_path is None:
            assert self.times is not None and self.survival is not None
            idx = int(np.searchsorted(self.times, t, side="right")) - 1
            if idx < 0:
                return 1.0
            return float(self.survival[idx])
        for chunk in self._iter_step_chunks():
            if chunk.shape[0] == 0:
                continue
            mask = np.asarray(chunk[:, 0], dtype=np.float64) <= float(t)
            if not mask.any():
                break
            last_idx = int(np.flatnonzero(mask)[-1])
            if chunk[last_idx, 0] > t:
                break
            last = float(chunk[last_idx, 1])
            if chunk[last_idx, 0] == t:
                break
        return last

    def survival_curve(self) -> Iterator[tuple[float, float]]:
        if self.spill_path is None:
            assert self.times is not None and self.survival is not None
            for i in range(len(self.times)):
                yield float(self.times[i]), float(self.survival[i])
            return
        for chunk in self._iter_step_chunks():
            for row in chunk:
                yield float(row[0]), float(row[1])

    def cleanup(self) -> None:
        if self.spill_dir is not None:
            self.spill_dir.__exit__(None, None, None)
            self.spill_dir = None


def _count_total(df, time_col: str, mg: MemoryGuard,
                 batch_size: int | None) -> int:
    total = 0
    for batch in df._iter_filtered_batches(batch_size=batch_size):
        total += batch.num_rows
        mg.check_batch(batch, name="km.count_batch")
    return total


def fit_kaplan_meier(
    df, *,
    time_col: str,
    event_col: str,
    memory_guard=None,
    batch_size: int | None = None,
    spill_dir: Path | None = None,
    max_buf_rows: int = 1024,             # v0.9.229-f (P25c)
    sort_buffer_bytes: int = 16_384,      # v0.9.229-f (P25c, 16 KB)
    merge_fan_in: int = 8,                # NEW v0.9.230 (DEC-081): Phase 2 bound
    read_batch_size: int = 1024,          # NEW v0.9.230 (DEC-081): Phase 2 buf/run
) -> KaplanMeierModel:
    """Fit Kaplan-Meier on right-censored survival data.

    Input columns: time_col (positive float, event or censoring time),
    event_col (0/1 indicator; 1=event, 0=censored). Any other columns
    are passed through external_sort but not used.

    OOC: external_sort + streaming accumulator. Buffer spills to disk
    when n_unique > max_buf_rows (default 1024). State (non-spilled):
    n_unique * 5 * f64 + 128; (spilled): 256 B.

    v0.9.229-f (P25c + DEC-023): external_sort(max_buffer_bytes=
    sort_buffer_bytes) bounds Phase 1 at 4*sort_buffer_bytes (default
    64KB). Accumulator buf capped at max_buf_rows (40KB). batch_size
    auto-derived from sort_buffer_bytes (not whole-n single batch).
    Peak = 4*sort_buffer_bytes + max_buf_rows*5*f64 +
    4*batch*row_size + 512 ~= 168KB constant (independent of n).
    Prior: Phase 1 O(0.2*budget), buf prealloc O(state_limit), batch=n.

    v0.9.230 (DEC-081): merge_fan_in=8, read_batch_size=1024 in
    external_sort bounds Phase 2 at 3*8*1024*(row_size+16) ~= 983KB
    (default compute_fan_in would give K=256 at 500MB budget -> 30MB
    floor, dishonest for constant claim). Peak formula:
    3*8*1024*(row_size+16) + max_buf_rows*5*f64 + 4*batch*row_size + 512
    ~= 1.12MB constant in n (probe F: pool_peak 0.85/0.98MB at n=100k/1M).
    """
    mg = memory_guard or MemoryGuard(max_memory_mb=512)

    # v0.9.229-f (DEC-023 + P25c): batch must fit one Phase-1 sort run.
    # At batch_size=None single batch = whole n -> O(n) peak from
    # _count_total + external_sort factory (v0.9.138/139/114 precedent).
    if batch_size is None:
        try:
            _row_size = mg.estimate_row_size_from_schema(df._dataset.schema)
        except Exception:
            _row_size = 16
        _rows_per_run = max(1, sort_buffer_bytes // max(1, _row_size))
        batch_size = min(_rows_per_run, 10_000)

    factory = lambda: df._iter_filtered_batches(batch_size=batch_size)
    n_total = _count_total(df, time_col, mg, batch_size)
    if n_total == 0:
        raise ValueError("fit_kaplan_meier: empty input")

    if spill_dir is not None:
        sdir = SpillDir(guard=mg, name="kaplan_meier", path=spill_dir)
    else:
        sdir = SpillDir(guard=mg, name="kaplan_meier")
    sdir.__enter__()

    try:
        sorted_path = external_sort(
            factory(),
            key_columns=[time_col],
            value_columns=[time_col, event_col],
            memory_guard=mg,
            spill_dir=sdir.root,
            max_buffer_bytes=sort_buffer_bytes,   # v0.9.229-f (P25c)
            merge_fan_in=merge_fan_in,            # NEW v0.9.230 (DEC-081)
            read_batch_size=read_batch_size,      # NEW v0.9.230 (DEC-081)
            log=False,
        )
        acc = _KMAccumulator(n_total=n_total, mg=mg, sdir=sdir,
                             max_buf_rows=max_buf_rows)  # NEW v0.9.229-f
        try:
            acc.consume_sorted_batches(
                read_sorted(sorted_path, columns=[time_col, event_col]),
                time_col=time_col, event_col=event_col,
            )
        finally:
            acc.close()
        out = acc.finalize()
    except BaseException:
        sdir.__exit__(None, None, None)
        raise

    return KaplanMeierModel(
        times=out["times"], survival=out["survival"],
        greenwood=out["greenwood"], n_at_risk=out["n_at_risk"],
        n_events=out["n_events"], n_total=int(n_total),
        n_unique=int(out["n_unique"]),
        median_survival=out["median_survival"],
        spill_path=out["spill_path"], spill_dir=sdir,
    )

class KaplanMeier(Model):
    """Out-of-core Kaplan-Meier product-limit survival step (Pattern A — inline).

    - fit(df, target=None) -> self: runs external_sort on `time_col` and
      streaming step accumulation on `event_col` (or `target` if `event_col` is
      None), storing step arrays (`times_`, `survival_`, `greenwood_`,
      `n_at_risk_`, `n_events_`) and `median_survival_`.
    - predict(df) -> CadwDataFrame: streams batches and appends `{output_col}`
      (float64 survival probability S(t) at each row's `time_col`) out-of-core.
    - to_dict() / from_dict(d) — JSON-compatible state serialization.
    """
    is_barrier = True
    cadw_function = "fit_kaplan_meier"

    __slots__ = (
        "_time_col",
        "_event_col",
        "_batch_size",
        "_max_buf_rows",
        "_sort_buffer_bytes",
        "_merge_fan_in",
        "_read_batch_size",
        "_output_col",
        "_times",
        "_survival",
        "_greenwood",
        "_n_at_risk",
        "_n_events",
        "_n_total",
        "_n_unique",
        "_median_survival",
    )

    def __init__(
        self,
        time_col: str = "t",
        event_col: Optional[str] = None,
        *,
        batch_size: Optional[int] = None,
        max_buf_rows: int = 1024,
        sort_buffer_bytes: int = 16_384,
        merge_fan_in: int = 8,
        read_batch_size: int = 1024,
        output_col: str = "survival_prob",
    ) -> None:
        self._time_col = str(time_col)
        self._event_col: Optional[str] = str(event_col) if event_col is not None else None
        self._batch_size = batch_size
        self._max_buf_rows = int(max_buf_rows)
        self._sort_buffer_bytes = int(sort_buffer_bytes)
        self._merge_fan_in = int(merge_fan_in)
        self._read_batch_size = int(read_batch_size)
        self._output_col = str(output_col)

        self._times: Optional[np.ndarray] = None
        self._survival: Optional[np.ndarray] = None
        self._greenwood: Optional[np.ndarray] = None
        self._n_at_risk: Optional[np.ndarray] = None
        self._n_events: Optional[np.ndarray] = None
        self._n_total: int = 0
        self._n_unique: int = 0
        self._median_survival: Optional[float] = None

    @property
    def times_(self) -> Optional[np.ndarray]:
        return self._times

    @property
    def survival_(self) -> Optional[np.ndarray]:
        return self._survival

    @property
    def greenwood_(self) -> Optional[np.ndarray]:
        return self._greenwood

    @property
    def median_survival_(self) -> Optional[float]:
        return self._median_survival

    def _resolve_cols(self, df, target=None) -> tuple[str, str]:
        ev_c = self._event_col if self._event_col is not None else target
        if ev_c is None:
            raise ValueError("KaplanMeier: event_col (or target) is required")
        for c, label in ((self._time_col, "time_col"), (ev_c, "event_col")):
            if c not in df._columns:
                raise KeyError(f"KaplanMeier: {label} {c!r} not in {df._columns}")
        return self._time_col, str(ev_c)

    def fit(self, df, target=None, *, memory_guard: Optional[MemoryGuard] = None):
        t_col, e_col = self._resolve_cols(df, target=target)
        self._event_col = e_col
        mg = memory_guard if memory_guard is not None else getattr(df, "_memory_guard", None)

        km = fit_kaplan_meier(
            df,
            time_col=t_col,
            event_col=e_col,
            memory_guard=mg,
            batch_size=self._batch_size,
            max_buf_rows=self._max_buf_rows,
            sort_buffer_bytes=self._sort_buffer_bytes,
            merge_fan_in=self._merge_fan_in,
            read_batch_size=self._read_batch_size,
        )
        try:
            if km.spill_path is None and km.times is not None and km.survival is not None:
                self._times = np.asarray(km.times, dtype=np.float64).copy()
                self._survival = np.asarray(km.survival, dtype=np.float64).copy()
                self._greenwood = (
                    np.asarray(km.greenwood, dtype=np.float64).copy()
                    if km.greenwood is not None
                    else np.zeros_like(self._times)
                )
                self._n_at_risk = (
                    np.asarray(km.n_at_risk, dtype=np.int64).copy()
                    if km.n_at_risk is not None
                    else np.zeros(len(self._times), dtype=np.int64)
                )
                self._n_events = (
                    np.asarray(km.n_events, dtype=np.int64).copy()
                    if km.n_events is not None
                    else np.zeros(len(self._times), dtype=np.int64)
                )
            else:
                chunks = list(km._iter_step_chunks())
                mat = np.vstack(chunks) if chunks else np.empty((0, 5), dtype=np.float64)
                self._times = mat[:, 0].astype(np.float64)
                self._survival = mat[:, 1].astype(np.float64)
                self._greenwood = mat[:, 2].astype(np.float64)
                self._n_at_risk = mat[:, 3].astype(np.int64)
                self._n_events = mat[:, 4].astype(np.int64)

            self._n_total = int(km.n_total)
            self._n_unique = int(km.n_unique)
            self._median_survival = km.median_survival
            self._fitted_ = True
        finally:
            km.cleanup()

        try:
            log_fit("kaplan_meier", state_bytes=self.state_bytes())
        except Exception:
            pass
        return self

    def survival_at(self, t: float) -> float:
        self._ensure_ready_for("survival_at")
        assert self._times is not None and self._survival is not None
        idx = int(np.searchsorted(self._times, float(t), side="right")) - 1
        if idx < 0:
            return 1.0
        return float(self._survival.take(idx))

    def survival_curve(self) -> Iterator[tuple[float, float]]:
        self._ensure_ready_for("survival_curve")
        assert self._times is not None and self._survival is not None
        for i in range(int(self._times.shape[0])):
            yield float(self._times.take(i)), float(self._survival.take(i))

    def predict(self, df):
        self._ensure_ready_for("predict")
        assert self._times is not None and self._survival is not None
        self._ensure_input_columns([self._time_col], df._columns, operation="predict")

        orig_schema = df._dataset.schema
        assert orig_schema is not None
        out_fields = [orig_schema.field(c) for c in df._columns]
        out_fields.append(pa.field(self._output_col, pa.float64(), nullable=True))
        out_schema = pa.schema(out_fields)

        t_col = self._time_col
        times = self._times
        survival = self._survival
        mg = getattr(df, "_memory_guard", None)

        def _iter_pred():
            for b in df._iter_filtered_batches(batch_size=self._batch_size):
                if mg is not None and hasattr(mg, "check_batch"):
                    mg.check_batch(b, name="kaplan_meier.predict", extra_factor=2.0)
                t_arr = (
                    b.column(t_col)
                    .cast(pa.float64(), safe=False)
                    .to_numpy(zero_copy_only=False)
                )
                idx = np.searchsorted(times, t_arr, side="right") - 1
                valid = idx >= 0
                safe_idx = np.where(valid, idx, 0)
                probs = np.where(valid, survival[safe_idx], 1.0).astype(np.float64)
                arrays = [b.column(c) for c in df._columns]
                arrays.append(pa.array(probs, type=pa.float64()))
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
            return int(estimate_card_state_bytes("fit_kaplan_meier", dc))
        except KeyError:
            return int(max(1, self._n_unique) * 5 * 8 + _HEADER_BYTES)

    def state_bytes(self) -> int:
        if not self._fitted_ or self._times is None or self._survival is None:
            return 0
        total = int(self._times.nbytes + self._survival.nbytes)
        if self._greenwood is not None:
            total += int(self._greenwood.nbytes)
        if self._n_at_risk is not None:
            total += int(self._n_at_risk.nbytes)
        if self._n_events is not None:
            total += int(self._n_events.nbytes)
        return int(total + _HEADER_BYTES)

    def to_dict(self) -> dict:
        return {
            "time_col": self._time_col,
            "event_col": self._event_col,
            "batch_size": self._batch_size,
            "max_buf_rows": self._max_buf_rows,
            "sort_buffer_bytes": self._sort_buffer_bytes,
            "merge_fan_in": self._merge_fan_in,
            "read_batch_size": self._read_batch_size,
            "output_col": self._output_col,
            "n_total": self._n_total,
            "n_unique": self._n_unique,
            "median_survival": self._median_survival,
            "times": self._times.tolist() if self._times is not None else None,
            "survival": self._survival.tolist() if self._survival is not None else None,
            "greenwood": self._greenwood.tolist() if self._greenwood is not None else None,
            "n_at_risk": self._n_at_risk.tolist() if self._n_at_risk is not None else None,
            "n_events": self._n_events.tolist() if self._n_events is not None else None,
            "fitted": bool(self._fitted_),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "KaplanMeier":
        obj = cls(
            time_col=d.get("time_col", "t"),
            event_col=d.get("event_col"),
            batch_size=d.get("batch_size"),
            max_buf_rows=d.get("max_buf_rows", 1024),
            sort_buffer_bytes=d.get("sort_buffer_bytes", 16_384),
            merge_fan_in=d.get("merge_fan_in", 8),
            read_batch_size=d.get("read_batch_size", 1024),
            output_col=d.get("output_col", "survival_prob"),
        )
        if d.get("fitted") and d.get("times") is not None and d.get("survival") is not None:
            obj._times = np.asarray(d["times"], dtype=np.float64)
            obj._survival = np.asarray(d["survival"], dtype=np.float64)
            obj._greenwood = np.asarray(
                d.get("greenwood", np.zeros_like(obj._times)), dtype=np.float64
            )
            obj._n_at_risk = np.asarray(
                d.get("n_at_risk", np.zeros(len(obj._times), dtype=np.int64)),
                dtype=np.int64,
            )
            obj._n_events = np.asarray(
                d.get("n_events", np.zeros(len(obj._times), dtype=np.int64)),
                dtype=np.int64,
            )
            obj._n_total = int(d.get("n_total", 0))
            obj._n_unique = int(d.get("n_unique", len(obj._times)))
            obj._median_survival = d.get("median_survival")
            obj._fitted_ = True
        return obj


def _register_kaplan_meier():
    """Register KaplanMeier with Pipeline step registry."""
    try:
        from cadw.pipeline import register_step_type
    except Exception:
        return
    try:
        register_step_type(KaplanMeier.__name__, KaplanMeier)
    except Exception:
        pass


_register_kaplan_meier()
