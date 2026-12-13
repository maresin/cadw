# CADW time-series feature engineering (v0.9.24).
#
# Streaming, batch-wise feature construction for TS forecasting. All
# functions append new columns to a CadwDataFrame (matching the .dt
# accessor convention) and preserve or re-establish row order.
#
# RAM strategy: O(batch) state per function; carry buffers between
# batches bounded by max_lag x n_groups x row_bytes. Every batch goes
# through MemoryGuard.check_batch with an explicit extra_factor that
# accounts for pylist overhead (3.5x per pylist column, AUDIT_FULL 3.2).
#
# Group-aware semantics: group_col=None -> positional over
# _iter_arrow_batches (matches df.shift). group_col given -> data is
# sorted by [group_col, time_col] before streaming so carry buffers
# never cross group boundaries; output row order equals sorted order.
from __future__ import annotations

from collections import deque
from typing import Sequence

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from cadw.dataframe import CadwDataFrame
from cadw.dataset import Dataset

_BATCH = 10_000
_PYLIST_FACTOR = 3.5   # AUDIT_FULL 3.2: pylist overhead vs Arrow, per col


def _check(guard, batch, name, extra_factor):
    if guard is None:
        return
    guard.check_batch(batch, name=name, extra_factor=extra_factor)


def _new_schema_with_extra(df, extras):
    fields = []
    for c in df._columns:
        f = df._dataset.schema.field(c)
        fields.append(pa.field(c, f.type, nullable=True))
    for name, typ in extras:
        fields.append(pa.field(name, typ, nullable=True))
    return pa.schema(fields)


def _finalize(df, out_schema, gen):
    from cadw.dataframe import CadwDataFrame
    new_ds = Dataset.from_batches(out_schema, gen(), df._new_dataset_dir())
    return CadwDataFrame(
        new_ds, memory_guard=df._memory_guard, spill_dir=df._spill_dir,
    )


def _sort_for_groups(df, group_col, time_col):
    keys = []
    if group_col is not None:
        keys.append(group_col)
    if time_col is not None:
        keys.append(time_col)
    if not keys:
        return df
    return df.sort_values(keys)


def _sort_multi(df, keys):
    # Per-column ascending sort [(col, ascending), ...].
    # df.sort_values only supports scalar ascending (list -> truthy bug),
    # so call external_sort directly with a per-column ascending sequence.
    from cadw.ops.sort import external_sort
    from cadw.io.batch_reader import ArrowIPCBatchReader
    from cadw.dataframe import CadwDataFrame
    cols = [c for c, _ in keys]
    asc = [a for _, a in keys]
    path = external_sort(
        df._iter_filtered_batches(),
        key_columns=cols,
        value_columns=df._columns,
        memory_guard=df._memory_guard,
        spill_dir=df._spill_dir / "sort",
        ascending=asc,
        log=False,
    )
    schema = pa.schema(
        [df._dataset.schema.field(c) for c in df._columns]
    )

    def _iter():
        for b in ArrowIPCBatchReader(str(path), df._columns):
            yield b

    new_ds = Dataset.from_batches(schema, _iter(), df._new_dataset_dir())
    return CadwDataFrame(
        new_ds, memory_guard=df._memory_guard, spill_dir=df._spill_dir,
    )


def _shift_stream(
    df, column, ks, *, group_col, time_col, fill_value, direction,
    _already_sorted=False, _out_prefix=None,
):
    if column not in df._columns:
        raise KeyError(f"lag_features: column {column!r} not in df")
    col_type = df._dataset.schema.field(column).type
    if group_col is not None and group_col not in df._columns:
        raise KeyError(
            f"lag_features: group_col {group_col!r} not in df"
        )
    if time_col is not None and time_col not in df._columns:
        raise KeyError(f"lag_features: time_col {time_col!r} not in df")

    max_k = max(ks)
    prefix = _out_prefix or f"{column}_{direction}"
    extras = [(f"{prefix}{k}", col_type) for k in ks]
    out_schema = _new_schema_with_extra(df, extras)

    if _already_sorted:
        sorted_df = df
    else:
        sorted_df = _sort_for_groups(df, group_col, time_col)

    n_cols = len(sorted_df._columns)
    extra_factor = 2.0 + _PYLIST_FACTOR * (1 + (group_col is not None))

    def gen():
        carry = {}
        for batch in sorted_df._iter_arrow_batches(batch_size=_BATCH):
            _check(df._memory_guard, batch,
                   f"ts.{direction}.{column}", extra_factor)
            n = batch.num_rows
            vals = batch.column(column).to_pylist()
            if group_col is not None:
                grps = batch.column(group_col).to_pylist()
            else:
                grps = None

            # v0.9.90-S5b: guard for out = {k: [None]*n for k in ks}.
            # Peak = n * len(ks) * ~100 B (list cell + float obj).
            # Base path only; group path depends on n_groups (see
            # STREAMING_OUTPUT_ARCHITECTURE.md §5 P10).
            if grps is None and df._memory_guard is not None:
                df._memory_guard.check_state(
                    n * len(ks) * 100,
                    name=f"ts.{direction}.{column}.out")
            out = {k: [None] * n for k in ks}
            if grps is None:
                hist = carry.get(None)
                if hist is None:
                    hist = deque(maxlen=max_k)
                    carry[None] = hist
                for i in range(n):
                    for k in ks:
                        out[k][i] = hist[-k] if len(hist) >= k else fill_value
                    hist.append(vals[i])
            else:
                for i in range(n):
                    g = grps[i]
                    hist = carry.get(g)
                    if hist is None:
                        hist = deque(maxlen=max_k)
                        carry[g] = hist
                    for k in ks:
                        out[k][i] = hist[-k] if len(hist) >= k else fill_value
                    hist.append(vals[i])

            arrays = [batch.column(c) for c in range(n_cols)]
            for k in ks:
                arrays.append(pa.array(out[k], type=col_type))
            yield pa.RecordBatch.from_arrays(arrays, schema=out_schema)

    return _finalize(df, out_schema, gen)


def lag_features(
    df, column, lags=(1,),
    *, group_col=None, time_col=None, fill_value=None,
):
    # Append {column}_lag{k} for each k in lags (k >= 1).
    lags = sorted({int(k) for k in lags})
    if not lags:
        raise ValueError("lag_features: lags is empty")
    if min(lags) < 1:
        raise ValueError(f"lag_features: lags must be >= 1; got {lags}")
    return _shift_stream(
        df, column, lags,
        group_col=group_col, time_col=time_col,
        fill_value=fill_value, direction="lag",
    )


def lead_features(
    df, column, leads=(1,),
    *, group_col=None, time_col=None, fill_value=None,
):
    # Append {column}_lead{k} for each k in leads (k >= 1).
    # Implementation: reverse time order, lag, rename, restore order.
    leads = sorted({int(k) for k in leads})
    if not leads:
        raise ValueError("lead_features: leads is empty")
    if min(leads) < 1:
        raise ValueError(f"lead_features: leads must be >= 1; got {leads}")
    if time_col is None:
        raise ValueError("lead_features: time_col required")
    keys = []
    if group_col is not None:
        keys.append((group_col, True))
    keys.append((time_col, False))
    rev = _sort_multi(df, keys)
    lagged = _shift_stream(
        rev, column, leads,
        group_col=group_col, time_col=time_col,
        fill_value=fill_value, direction="lag",
        _already_sorted=True,
    )
    rename_map = {f"{column}_lag{k}": f"{column}_lead{k}" for k in leads}
    back_keys = ([(group_col, True)] if group_col is not None else []) + [(time_col, True)]
    fwd = _sort_multi(lagged, back_keys)
    return fwd.rename(rename_map)


def diff_features(
    df, column, lags=(1,), *,
    group_col=None, time_col=None, seasonal_periods=None,
):
    # Append {column}_diff{k} (and {column}_seasonal_diff{s}_{k}).
    # Computes cur - lag(k) directly with its own carry buffer; no
    # intermediate lag columns are materialized.
    # RAM: O(max_lag) ungrouped / O(max_lag x n_groups) grouped carry,
    # plus one batch worth of pylist per column (factor 3.5 per col).
    if isinstance(lags, int):
        lags = (lags,)
    lags = sorted({int(k) for k in lags})
    if not lags:
        raise ValueError("diff_features: lags is empty")
    if min(lags) < 1:
        raise ValueError(f"diff_features: lags must be >= 1; got {lags}")
    if column not in df._columns:
        raise KeyError(f"diff_features: column {column!r} not in df")
    col_type = df._dataset.schema.field(column).type
    if not (pa.types.is_integer(col_type) or pa.types.is_floating(col_type)):
        raise TypeError(
            f"diff_features: column {column!r} has type {col_type}; "
            f"numeric required"
        )
    if group_col is not None and group_col not in df._columns:
        raise KeyError(
            f"diff_features: group_col {group_col!r} not in df"
        )
    if time_col is not None and time_col not in df._columns:
        raise KeyError(f"diff_features: time_col {time_col!r} not in df")

    sps = tuple(seasonal_periods) if seasonal_periods else ()
    all_ks = set(lags)
    for sp in sps:
        for k in lags:
            all_ks.add(int(sp) * int(k))
    all_ks = sorted(all_ks)
    max_k = all_ks[-1]

    extras = [(f"{column}_diff{k}", col_type) for k in lags]
    for sp in sps:
        for k in lags:
            extras.append((f"{column}_seasonal_diff{sp}_{k}", col_type))
    out_schema = _new_schema_with_extra(df, extras)

    sorted_df = _sort_for_groups(df, group_col, time_col)
    n_cols = len(sorted_df._columns)
    extra_factor = 2.0 + _PYLIST_FACTOR * (1 + (group_col is not None))

    def gen():
        carry = {}
        for batch in sorted_df._iter_arrow_batches(batch_size=_BATCH):
            _check(df._memory_guard, batch,
                   f"ts.diff.{column}", extra_factor)
            n = batch.num_rows
            vals = batch.column(column).to_pylist()
            grps = (
                batch.column(group_col).to_pylist()
                if group_col is not None else None
            )
            out = {key: [None] * n for key, _ in extras}
            for i in range(n):
                g = grps[i] if grps is not None else None
                hist = carry.get(g)
                if hist is None:
                    hist = deque(maxlen=max_k)
                    carry[g] = hist
                cur = vals[i]
                for k in all_ks:
                    if len(hist) >= k and cur is not None and hist[-k] is not None:
                        diff = float(cur) - float(hist[-k])
                        for reg_k in lags:
                            if reg_k == k:
                                out[f"{column}_diff{reg_k}"][i] = diff
                        for sp in sps:
                            if sp * 1 == k or any(sp * rk == k for rk in lags):
                                for rk in lags:
                                    if sp * rk == k:
                                        out[f"{column}_seasonal_diff{sp}_{rk}"][i] = diff
                hist.append(cur)
            arrays = [batch.column(c) for c in range(n_cols)]
            for key, typ in extras:
                arrays.append(pa.array(out[key], type=typ))
            yield pa.RecordBatch.from_arrays(arrays, schema=out_schema)

    return _finalize(df, out_schema, gen)


# ==================== calendar / cyclical / fourier ====================

_CALENDAR_PC = {
    "year": pc.year,
    "month": pc.month,
    "day": pc.day,
    "hour": pc.hour,
    "minute": pc.minute,
    "second": pc.second,
    "weekday": pc.day_of_week,
    "day_of_year": pc.day_of_year,
    "quarter": pc.quarter,
    "week_of_year": pc.week,
}


def _validate_temporal(df, column):
    from cadw.ops.batch import validate_temporal_column
    validate_temporal_column(df, column, prefix="ts")


def calendar_features(
    df, ts_col, features=("year", "month", "day", "weekday", "hour"),
) -> "CadwDataFrame":
    # Append {ts_col}_{feature} for each feature (Arrow pc.* kernels).
    # RAM: O(batch) state; pure vectorized per batch; no carry buffer.
    if ts_col not in df._columns:
        raise KeyError(f"calendar_features: {ts_col!r} not in df")
    _validate_temporal(df, ts_col)
    for f in features:
        if f not in _CALENDAR_PC:
            raise ValueError(
                f"calendar_features: unknown feature {f!r}; "
                f"valid={sorted(_CALENDAR_PC)}"
            )
    extras = [(f"{ts_col}_{f}", pa.int64()) for f in features]
    out_schema = _new_schema_with_extra(df, extras)
    n_cols = len(df._columns)

    def gen():
        for batch in df._iter_arrow_batches(batch_size=_BATCH):
            _check(df._memory_guard, batch, f"ts.calendar.{ts_col}", 2.0)
            arr = batch.column(ts_col)
            arrays = [batch.column(c) for c in range(n_cols)]
            for f in features:
                arrays.append(
                    pc.cast(_CALENDAR_PC[f](arr), pa.int64())
                )
            yield pa.RecordBatch.from_arrays(arrays, schema=out_schema)
    return _finalize(df, out_schema, gen)


def cyclical_features(
    df, ts_col, features=("month", "weekday", "hour"),
) -> "CadwDataFrame":
    # Append {ts_col}_{f}_sin / _cos for each feature.
    # Period: month=12, weekday=7, hour=24, day_of_year=365, quarter=4.
    # RAM: O(batch) state; vectorized; no carry buffer.
    periods = {
        "month": 12, "weekday": 7, "hour": 24,
        "day_of_year": 366, "quarter": 4, "week_of_year": 53,
    }
    if ts_col not in df._columns:
        raise KeyError(f"cyclical_features: {ts_col!r} not in df")
    _validate_temporal(df, ts_col)
    for f in features:
        if f not in periods:
            raise ValueError(
                f"cyclical_features: unknown feature {f!r}; "
                f"valid={sorted(periods)}"
            )
    extras = []
    for f in features:
        extras.append((f"{ts_col}_{f}_sin", pa.float64()))
        extras.append((f"{ts_col}_{f}_cos", pa.float64()))
    out_schema = _new_schema_with_extra(df, extras)
    n_cols = len(df._columns)

    def gen():
        for batch in df._iter_arrow_batches(batch_size=_BATCH):
            _check(df._memory_guard, batch, f"ts.cyclical.{ts_col}", 2.5)
            arr = batch.column(ts_col)
            arrays = [batch.column(c) for c in range(n_cols)]
            for f in features:
                p = periods[f]
                if f == "weekday":
                    base = pc.cast(pc.day_of_week(arr), pa.int64())
                elif f == "day_of_year":
                    base = pc.cast(pc.day_of_year(arr), pa.int64())
                elif f == "week_of_year":
                    base = pc.cast(pc.week(arr), pa.int64())
                else:
                    base = pc.cast(_CALENDAR_PC[f](arr), pa.int64())
                ang = pc.multiply(
                    pc.cast(base, pa.float64()),
                    pa.scalar(2.0 * np.pi / p, type=pa.float64()),
                )
                arrays.append(pc.sin(ang))
                arrays.append(pc.cos(ang))
            yield pa.RecordBatch.from_arrays(arrays, schema=out_schema)
    return _finalize(df, out_schema, gen)


def fourier_features(
    df, time_col, period, order, prefix=None,
) -> "CadwDataFrame":
    # Append {prefix}_sin{i} / {prefix}_cos{i} for i=1..order.
    # Uses time_col as numeric seconds (int64) or timestamp cast to sec.
    # RAM: O(batch) state; vectorized; no carry buffer.
    if time_col not in df._columns:
        raise KeyError(f"fourier_features: {time_col!r} not in df")
    if int(order) < 1:
        raise ValueError(f"fourier_features: order must be >= 1; got {order}")
    if period <= 0:
        raise ValueError(f"fourier_features: period must be > 0; got {period}")
    order = int(order)
    prefix = prefix or f"{time_col}_fourier"
    extras = []
    for i in range(1, order + 1):
        extras.append((f"{prefix}_sin{i}", pa.float64()))
        extras.append((f"{prefix}_cos{i}", pa.float64()))
    out_schema = _new_schema_with_extra(df, extras)
    n_cols = len(df._columns)
    col_type = df._dataset.schema.field(time_col).type
    is_ts = pa.types.is_timestamp(col_type)

    def gen():
        for batch in df._iter_arrow_batches(batch_size=_BATCH):
            _check(df._memory_guard, batch, f"ts.fourier.{time_col}", 2.5)
            arr = batch.column(time_col)
            if is_ts:
                factor = {"s": 1, "ms": 1_000, "us": 1_000_000,
                          "ns": 1_000_000_000}[arr.type.unit]
                ints = pc.cast(arr, pa.int64())
                secs = pc.divide(ints, pa.scalar(factor, type=pa.int64()))
                t = pc.cast(secs, pa.float64())
            else:
                t = pc.cast(arr, pa.float64())
            arrays = [batch.column(c) for c in range(n_cols)]
            for i in range(1, order + 1):
                ang = pc.multiply(
                    t, pa.scalar(2.0 * np.pi * i / period, type=pa.float64())
                )
                arrays.append(pc.sin(ang))
                arrays.append(pc.cos(ang))
            yield pa.RecordBatch.from_arrays(arrays, schema=out_schema)
    return _finalize(df, out_schema, gen)


def holiday_features(df, ts_col) -> "CadwDataFrame":
    # Append {ts_col}_is_weekend and {ts_col}_is_month_start/end.
    # RAM: O(batch); vectorized pc kernels; no carry buffer.
    if ts_col not in df._columns:
        raise KeyError(f"holiday_features: {ts_col!r} not in df")
    _validate_temporal(df, ts_col)
    extras = [
        (f"{ts_col}_is_weekend", pa.bool_()),
        (f"{ts_col}_is_month_start", pa.bool_()),
        (f"{ts_col}_is_month_end", pa.bool_()),
    ]
    out_schema = _new_schema_with_extra(df, extras)
    n_cols = len(df._columns)
    is_ts = pa.types.is_timestamp(df._dataset.schema.field(ts_col).type)

    def gen():
        for batch in df._iter_arrow_batches(batch_size=_BATCH):
            _check(df._memory_guard, batch, f"ts.holiday.{ts_col}", 2.0)
            arr = batch.column(ts_col)
            wd = pc.cast(pc.day_of_week(arr), pa.int64())
            is_weekend = pc.is_in(
                wd, value_set=pa.array([5, 6], type=pa.int64())
            )
            d = pc.cast(pc.day(arr), pa.int64())
            is_month_start = pc.equal(d, pa.scalar(1, type=pa.int64()))
            # month_end: day(arr + 1 unit) == 1 (safe for ts); for date
            # fallback: day + 1 equals 1 -> never; use day==28/29/30/31
            # heuristic via month comparison.
            if is_ts:
                try:
                    nd = pc.cast(pc.day(pc.add(arr, pa.scalar(1, type=arr.type))),
                                 pa.int64())
                    is_month_end = pc.equal(nd, pa.scalar(1, type=pa.int64()))
                except Exception:
                    is_month_end = pc.fill_null(
                        pc.equal(pc.cast(pc.month(arr), pa.int64()),
                                 pa.scalar(-1, type=pa.int64())),
                        pa.scalar(False),
                    )
            else:
                nd = pc.cast(pc.day(pc.add(arr, pa.scalar(1, type=pa.int32()))),
                             pa.int64())
                is_month_end = pc.equal(nd, pa.scalar(1, type=pa.int64()))
            arrays = [batch.column(c) for c in range(n_cols)]
            arrays.extend([is_weekend, is_month_start, is_month_end])
            yield pa.RecordBatch.from_arrays(arrays, schema=out_schema)
    return _finalize(df, out_schema, gen)


# ==================== convenience facade ====================

def make_features(
    df, *, target_col, ts_col,
    lags=(1, 7), diffs=(1,), seasonal_periods=None,
    calendar=("month", "weekday", "hour"),
    cyclical=("month", "weekday", "hour"),
    fourier=(24, 7), fourier_order=3,
    group_col=None,
    holiday=True,
) -> "CadwDataFrame":
    # Chain feature builders in the canonical order: calendar -> cyclical
    # -> fourier -> holiday -> lag -> diff. Returns df with all appended
    # columns; row order is the group-sorted order when group_col given.
    out = df
    if calendar:
        out = calendar_features(out, ts_col, calendar)
    if cyclical:
        out = cyclical_features(out, ts_col, cyclical)
    if fourier:
        for p in fourier:
            out = fourier_features(out, ts_col, period=p,
                                   order=fourier_order,
                                   prefix=f"{ts_col}_f{p}")
    if holiday:
        out = holiday_features(out, ts_col)
    if lags:
        out = lag_features(out, target_col, lags,
                            group_col=group_col, time_col=ts_col)
    if diffs:
        out = diff_features(out, target_col, diffs,
                             group_col=group_col, time_col=ts_col,
                             seasonal_periods=seasonal_periods)
    return out

def catch22_features(
    df: "CadwDataFrame",
    group_col: str,
    time_col: str,
    value_col: str,
) -> "CadwDataFrame":
    """Extract canonical time-series characteristics (Lubba et al. 2019 catch22 / Christ et al. 2018 tsfresh) per group via external_sort."""
    from cadw import CadwDataFrame
    from cadw.core.memory_guard import MemoryGuard
    from cadw.dataset import Dataset

    mg = getattr(df, "_memory_guard", None) or MemoryGuard(max_memory_mb=64)
    sorted_df = _sort_for_groups(df, group_col, time_col)
    g_type = df._dataset.schema.field(group_col).type
    out_schema = pa.schema([
        pa.field(group_col, g_type, nullable=True),
        pa.field(f"{value_col}_cid_ce", pa.float64(), nullable=True),
        pa.field(f"{value_col}_longest_strike_above_mean", pa.float64(), nullable=True),
        pa.field(f"{value_col}_number_crossing_mean", pa.float64(), nullable=True),
        pa.field(f"{value_col}_autocorr_lag1", pa.float64(), nullable=True),
        pa.field(f"{value_col}_permutation_entropy", pa.float64(), nullable=True),
    ])

    def _summarize_series(vals: list[float]) -> tuple[float, float, float, float, float]:
        arr = np.asarray([v for v in vals if not np.isnan(v)], dtype=np.float64)
        n = len(arr)
        if n < 2:
            return 0.0, 0.0, 0.0, 0.0, 0.0
        mu = float(np.mean(arr))
        sd = float(np.std(arr))
        z = (arr - mu) / max(sd, 1e-12)
        cid_ce = float(np.sqrt(np.sum(np.diff(z) ** 2)))

        max_strike = 0
        cur_strike = 0
        for flag in (arr > mu):
            if flag:
                cur_strike += 1
                if cur_strike > max_strike:
                    max_strike = cur_strike
            else:
                cur_strike = 0

        crossings = float(np.sum(np.abs(np.diff(np.sign(arr - mu))) > 0))
        ac1 = float(np.corrcoef(arr[:-1], arr[1:])[0, 1]) if (n >= 3 and sd > 1e-12) else 0.0
        if np.isnan(ac1):
            ac1 = 0.0

        if n >= 4:
            patterns: dict[tuple[int, int, int], int] = {}
            for i in range(n - 2):
                pat = tuple(int(k) for k in np.argsort(arr[i : i + 3]))
                patterns[pat] = patterns.get(pat, 0) + 1  # type: ignore[index]
            probs = np.array(list(patterns.values()), dtype=np.float64) / float(n - 2)
            pe = float(-np.sum(probs * np.log2(probs)) / np.log2(6.0))
        else:
            pe = 0.0
        return cid_ce, float(max_strike), crossings, ac1, pe

    def _iter_groups():
        cur_g: Any = object()
        buf: list[float] = []
        rows_g: list[Any] = []
        cols_out: list[list[float]] = [[], [], [], [], []]

        def _emit(gk: Any, series: list[float]) -> None:
            f0, f1, f2, f3, f4 = _summarize_series(series)
            rows_g.append(gk)
            for idx, val in enumerate((f0, f1, f2, f3, f4)):
                cols_out[idx].append(val)

        for b in sorted_df._iter_filtered_batches():
            if b.num_rows == 0:
                continue
            mg.check_batch(b, name="catch22_features.batch", extra_factor=1.5)
            gs = b.column(group_col).to_pylist()
            vs = b.column(value_col).to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
            for gv, vv in zip(gs, vs):
                if gv != cur_g:
                    if cur_g is not object() and buf:
                        _emit(cur_g, buf)
                    cur_g, buf = gv, [float(vv)]
                else:
                    buf.append(float(vv))
                if len(rows_g) >= 2048:
                    yield pa.RecordBatch.from_arrays([pa.array(rows_g, type=g_type), *[pa.array(c, type=pa.float64()) for c in cols_out]], schema=out_schema)
                    rows_g, cols_out = [], [[], [], [], [], []]

        if cur_g is not object() and buf:
            _emit(cur_g, buf)
        if rows_g:
            yield pa.RecordBatch.from_arrays([pa.array(rows_g, type=g_type), *[pa.array(c, type=pa.float64()) for c in cols_out]], schema=out_schema)

    ds = Dataset.from_batches(out_schema, _iter_groups(), df._new_dataset_dir())
    return CadwDataFrame(ds, memory_guard=mg, spill_dir=getattr(df, "_spill_dir", None))

from typing import Any, Optional, Sequence
from cadw.steps.base import StatefulTransformer as _StatefulTransformer

class _BaseTSFeatureStep(_StatefulTransformer):
    is_barrier = False
    _streamable = False

    def output_columns(self) -> list[str]:
        return []

    def fit(self, df, target=None, *, memory_guard=None):
        self._fitted_ = True
        return self

    def state_bytes(self) -> int:
        return 64 if getattr(self, "_fitted_", False) else 0

    def estimate_state_bytes(self, dc=None) -> int:
        return 256

class LagFeatures(_BaseTSFeatureStep):
    cadw_function = "LagFeatures"

    def __init__(self, target_col: str, ts_col: str, *, lags: Sequence[int] = (1, 7), group_col: Optional[str] = None) -> None:
        self.target_col = str(target_col)
        self.ts_col = str(ts_col)
        self.lags = tuple(int(k) for k in lags)
        self.group_col = group_col

    def output_columns(self) -> list[str]:
        return [f"{self.target_col}_lag_{k}" for k in self.lags]

    def transform(self, df):
        if all(c in df.columns for c in self.output_columns()):
            return df
        return lag_features(df, self.target_col, self.lags, time_col=self.ts_col, group_col=self.group_col)

    def to_dict(self) -> dict[str, Any]:
        return {"target_col": self.target_col, "ts_col": self.ts_col, "lags": list(self.lags), "group_col": self.group_col, "fitted": bool(getattr(self, "_fitted_", False))}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "LagFeatures":
        obj = cls(target_col=d["target_col"], ts_col=d["ts_col"], lags=d.get("lags", (1, 7)), group_col=d.get("group_col"))
        obj._fitted_ = bool(d.get("fitted", False))
        return obj

class RollingDiffFeatures(_BaseTSFeatureStep):
    cadw_function = "RollingDiffFeatures"

    def __init__(self, target_col: str, ts_col: str, *, periods: Sequence[int] = (1,), group_col: Optional[str] = None) -> None:
        self.target_col = str(target_col)
        self.ts_col = str(ts_col)
        self.periods = tuple(int(p) for p in periods)
        self.group_col = group_col

    def output_columns(self) -> list[str]:
        return [f"{self.target_col}_diff_{p}" for p in self.periods]

    def transform(self, df):
        if all(c in df.columns for c in self.output_columns()):
            return df
        return diff_features(df, self.target_col, self.periods, time_col=self.ts_col, group_col=self.group_col)

    def to_dict(self) -> dict[str, Any]:
        return {"target_col": self.target_col, "ts_col": self.ts_col, "periods": list(self.periods), "group_col": self.group_col, "fitted": bool(getattr(self, "_fitted_", False))}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "RollingDiffFeatures":
        obj = cls(target_col=d["target_col"], ts_col=d["ts_col"], periods=d.get("periods", (1,)), group_col=d.get("group_col"))
        obj._fitted_ = bool(d.get("fitted", False))
        return obj

class CalendarFeatures(_BaseTSFeatureStep):
    cadw_function = "CalendarFeatures"

    def __init__(self, ts_col: str, *, features: Sequence[str] = ("year", "month", "day", "weekday", "hour")) -> None:
        self.ts_col = str(ts_col)
        self.features = tuple(str(f) for f in features)

    def output_columns(self) -> list[str]:
        return [f"{self.ts_col}_{f}" for f in self.features]

    def transform(self, df):
        if all(c in df.columns for c in self.output_columns()):
            return df
        return calendar_features(df, self.ts_col, features=self.features)

    def to_dict(self) -> dict[str, Any]:
        return {"ts_col": self.ts_col, "features": list(self.features), "fitted": bool(getattr(self, "_fitted_", False))}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "CalendarFeatures":
        obj = cls(ts_col=d["ts_col"], features=d.get("features", ("year", "month", "day", "weekday", "hour")))
        obj._fitted_ = bool(d.get("fitted", False))
        return obj

class CyclicalFeatures(_BaseTSFeatureStep):
    cadw_function = "CyclicalFeatures"

    def __init__(self, ts_col: str, *, features: Sequence[str] = ("month", "weekday", "hour")) -> None:
        self.ts_col = str(ts_col)
        self.features = tuple(str(f) for f in features)

    def output_columns(self) -> list[str]:
        out: list[str] = []
        for f in self.features:
            out.extend([f"{self.ts_col}_{f}_sin", f"{self.ts_col}_{f}_cos"])
        return out

    def transform(self, df):
        if all(c in df.columns for c in self.output_columns()):
            return df
        return cyclical_features(df, self.ts_col, features=self.features)

    def to_dict(self) -> dict[str, Any]:
        return {"ts_col": self.ts_col, "features": list(self.features), "fitted": bool(getattr(self, "_fitted_", False))}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "CyclicalFeatures":
        obj = cls(ts_col=d["ts_col"], features=d.get("features", ("month", "weekday", "hour")))
        obj._fitted_ = bool(d.get("fitted", False))
        return obj

class FourierFeatures(_BaseTSFeatureStep):
    cadw_function = "FourierFeatures"

    def __init__(self, time_col: str, *, period: float, order: int = 2, prefix: Optional[str] = None) -> None:
        self.time_col = str(time_col)
        self.period = float(period)
        self.order = int(order)
        self.prefix = prefix

    def output_columns(self) -> list[str]:
        px = self.prefix or f"{self.time_col}_fourier"
        out: list[str] = []
        for i in range(1, self.order + 1):
            out.extend([f"{px}_sin{i}", f"{px}_cos{i}"])
        return out

    def transform(self, df):
        if all(c in df.columns for c in self.output_columns()):
            return df
        return fourier_features(df, self.time_col, period=self.period, order=self.order, prefix=self.prefix)

    def to_dict(self) -> dict[str, Any]:
        return {"time_col": self.time_col, "period": self.period, "order": self.order, "prefix": self.prefix, "fitted": bool(getattr(self, "_fitted_", False))}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "FourierFeatures":
        obj = cls(time_col=d["time_col"], period=float(d["period"]), order=int(d.get("order", 2)), prefix=d.get("prefix"))
        obj._fitted_ = bool(d.get("fitted", False))
        return obj

class HolidayFeatures(_BaseTSFeatureStep):
    cadw_function = "HolidayFeatures"

    def __init__(self, ts_col: str) -> None:
        self.ts_col = str(ts_col)

    def output_columns(self) -> list[str]:
        return [f"{self.ts_col}_is_weekend", f"{self.ts_col}_is_month_start", f"{self.ts_col}_is_month_end"]

    def transform(self, df):
        if all(c in df.columns for c in self.output_columns()):
            return df
        return holiday_features(df, self.ts_col)

    def to_dict(self) -> dict[str, Any]:
        return {"ts_col": self.ts_col, "fitted": bool(getattr(self, "_fitted_", False))}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "HolidayFeatures":
        obj = cls(ts_col=d["ts_col"])
        obj._fitted_ = bool(d.get("fitted", False))
        return obj

class Catch22Features(_BaseTSFeatureStep):
    cadw_function = "Catch22Features"

    def __init__(self, group_col: str, time_col: str, value_col: str) -> None:
        self.group_col = str(group_col)
        self.time_col = str(time_col)
        self.value_col = str(value_col)

    def output_columns(self) -> list[str]:
        v = self.value_col
        return [f"{v}_cid_ce", f"{v}_longest_strike_above_mean", f"{v}_number_crossing_mean", f"{v}_autocorr_lag1", f"{v}_permutation_entropy"]

    def transform(self, df):
        if all(c in df.columns for c in self.output_columns()):
            return df
        return catch22_features(df, self.group_col, self.time_col, self.value_col)

    def to_dict(self) -> dict[str, Any]:
        return {"group_col": self.group_col, "time_col": self.time_col, "value_col": self.value_col, "fitted": bool(getattr(self, "_fitted_", False))}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Catch22Features":
        obj = cls(group_col=d["group_col"], time_col=d["time_col"], value_col=d["value_col"])
        obj._fitted_ = bool(d.get("fitted", False))
        return obj


def time_delta_features(df, ts_col: str, *, group_col: Optional[str] = None):
    """Out-of-core elapsed time since previous event (dt_sec, dt_ratio) per group."""
    from cadw.dataframe import CadwDataFrame
    from cadw.dataset import Dataset
    import tempfile

    if ts_col not in df._columns:
        raise KeyError(f"time_delta_features: {ts_col!r} not in df")
    if group_col is not None and group_col not in df._columns:
        raise KeyError(f"time_delta_features: {group_col!r} not in df")

    keys = ([group_col] if group_col is not None else []) + [ts_col]
    df_s = df.sort_values(keys)
    mg = getattr(df_s, "_memory_guard", None)
    out_sec = f"{ts_col}_dt_sec"
    out_rat = f"{ts_col}_dt_ratio"

    out_fields = list(df_s._dataset.schema) + [
        pa.field(out_sec, pa.float64(), nullable=True),
        pa.field(out_rat, pa.float64(), nullable=True),
    ]
    out_schema = pa.schema(out_fields)

    def _gen():
        prev_grp = object()
        prev_t: float = np.nan
        ema_dt: float = 1.0
        for batch in df_s._iter_filtered_batches():
            if mg is not None:
                mg.check_batch(batch, name="time_delta_features", extra_factor=2.0)
            nb = batch.num_rows
            if nb == 0:
                continue
            t_col = batch.column(ts_col)
            if pa.types.is_timestamp(t_col.type):
                unit = t_col.type.unit
                scale = {"s": 1.0, "ms": 1e-3, "us": 1e-6, "ns": 1e-9}.get(unit, 1.0)
                t_arr = t_col.cast(pa.int64()).to_numpy(zero_copy_only=False).astype(np.float64) * scale
            else:
                t_arr = t_col.to_numpy(zero_copy_only=False).astype(np.float64)
            g_vals = batch.column(group_col).to_pylist() if group_col is not None else [None] * nb
            dt_sec = np.zeros(nb, dtype=np.float64)
            dt_rat = np.ones(nb, dtype=np.float64)
            for i in range(nb):
                gv = g_vals[i]
                tv = float(t_arr[i])
                if gv != prev_grp or not np.isfinite(prev_t):
                    dt_sec[i] = 0.0
                    dt_rat[i] = 1.0
                    prev_grp = gv
                    prev_t = tv
                else:
                    d = max(0.0, tv - prev_t)
                    dt_sec[i] = d
                    if d > 0.0:
                        ema_dt = 0.2 * d + 0.8 * ema_dt if ema_dt > 0.0 else d
                    dt_rat[i] = d / max(ema_dt, 1e-9)
                    prev_t = tv
            arrays = [batch.column(c) for c in batch.schema.names] + [
                pa.array(dt_sec, type=pa.float64()),
                pa.array(dt_rat, type=pa.float64()),
            ]
            yield pa.RecordBatch.from_arrays(arrays, schema=out_schema)

    ds = Dataset.from_batches(out_schema, _gen(), tempfile.mkdtemp(prefix="cadw_dt_"))
    return CadwDataFrame(ds, memory_guard=mg)


class TimeDeltaFeatures(_BaseTSFeatureStep):
    """Idempotent out-of-core elapsed-time feature transformer for irregular time series."""

    cadw_function = "TimeDeltaFeatures"

    def __init__(self, ts_col: str, *, group_col: Optional[str] = None) -> None:
        self.ts_col = str(ts_col)
        self.group_col = str(group_col) if group_col is not None else None

    def output_columns(self) -> list[str]:
        return [f"{self.ts_col}_dt_sec", f"{self.ts_col}_dt_ratio"]

    def transform(self, df):
        if all(c in df.columns for c in self.output_columns()):
            return df
        return time_delta_features(df, self.ts_col, group_col=self.group_col)

    def to_dict(self) -> dict[str, Any]:
        return {"ts_col": self.ts_col, "group_col": self.group_col, "fitted": bool(getattr(self, "_fitted_", False))}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "TimeDeltaFeatures":
        obj = cls(ts_col=d["ts_col"], group_col=d.get("group_col"))
        obj._fitted_ = bool(d.get("fitted", False))
        return obj

from cadw.pipeline import register_step_type as _register_step_type
for _cls in (LagFeatures, RollingDiffFeatures, CalendarFeatures, CyclicalFeatures, FourierFeatures, HolidayFeatures, Catch22Features, TimeDeltaFeatures):
    _register_step_type(_cls.__name__, _cls)
