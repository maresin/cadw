# CADW time-series backtesting (v0.9.24).
#
# Two split strategies:
#   - expanding: train on [0, t_i), test on [t_i, t_i+horizon)
#     fold sizes grow: train = init_train + i*step
#   - sliding: fixed train size; train = [t_i - train_size, t_i)
#
# Metrics implemented (formulas):
#   MAE    = mean(|y - f|)
#   RMSE   = sqrt(mean((y - f)^2))
#   MAPE   = mean(|y - f| / |y|)  * 100 ; NaN if any |y|==0
#   sMAPE  = mean(2|y - f| / (|y| + |f|)) * 100 ; NaN if y+f==0 for all
#   MASE   = MAE / scale ; scale = mean(|y[t]-y[t-m]|) over the training
#            series, m = seasonal_period (default 1 => mean|dy|). MASE
#            < 1 beats naive random walk of lag m.
#   pinball(q) = mean( max(q*(y-f), (q-1)*(y-f)) ) for forecast f that is
#            the q-quantile. Only computed when quantiles is not None and
#            the forecaster exposes a predict(steps, return_quantiles=q)
#            or an internally stored quantile vector; otherwise a warning
#            is emitted (per fold) and no pinball row is produced.
#
# RAM: O(n_folds x batch) at any instant; results accumulate scalars
# only. No fold-level arrays are stored across folds. Forecaster state
# is clone-and-fit per fold (never reused).
from __future__ import annotations

import copy
import warnings
from typing import Sequence

import numpy as np


_DEFAULT_METRICS = ("mae", "rmse", "mape", "smape", "mase")


def _clone_forecaster(f):
    # Deep copy is safe for our forecasters: numpy arrays and plain
    # dicts only, no open file handles or Arrow datasets.
    return copy.deepcopy(f)


from cadw.ops.metrics import (
    crps_quantiles as _crps_quantiles,
    mae as _mae,
    mape as _mape,
    mase_scale as _mase_scale,
    mase_ts as _mase,
    mqlike as _mqlike,
    msis as _msis,
    pinball as _pinball,
    rmse as _rmse,
    smape as _smape,
    sql as _sql,
    wape as _wape,
    wql as _wql,
)


def _predict_interval(model, steps, level=0.95):
    """Return (lo, hi) arrays of length `steps` or (None, None)."""
    if hasattr(model, "prediction_interval"):
        try:
            lo, hi = model.prediction_interval(steps, level=level)
            return (np.asarray(lo, dtype=np.float64)[:steps],
                    np.asarray(hi, dtype=np.float64)[:steps])
        except Exception:
            pass
    if hasattr(model, "predict_interval"):
        try:
            _, lo, hi = model.predict_interval(steps, alpha=1.0 - float(level))
            return (np.asarray(lo, dtype=np.float64)[:steps],
                    np.asarray(hi, dtype=np.float64)[:steps])
        except Exception:
            pass
    return None, None


def _folds_expanding(n, horizon, n_folds, initial_train, step):
    # Yields (train_end, test_end). Train = [0, train_end); test =
    # [train_end, test_end).  test length == horizon.
    out = []
    te = initial_train
    for _ in range(n_folds):
        test_end = te + horizon
        if test_end > n:
            break
        out.append((te, test_end))
        te = te + step
    return out


def _folds_sliding(n, horizon, n_folds, train_size, step):
    out = []
    te = train_size
    for _ in range(n_folds):
        test_end = te + horizon
        if test_end > n:
            break
        out.append((te, test_end))
        te = te + step
    return out


def _predict_quantiles(model, steps, q):
    # Best-effort support for quantile forecasters. If the model has a
    # 'predict_quantile' or 'predict' with return_quantiles kwarg, use
    # it. Otherwise return None (caller emits a warning per fold).
    for name in ("predict_quantile", "predict_quantiles"):
        if hasattr(model, name):
            try:
                return np.asarray(getattr(model, name)(steps, q), dtype=np.float64)
            except Exception:
                return None
    try:
        return np.asarray(model.predict(steps, return_quantiles=q), dtype=np.float64)
    except TypeError:
        return None



def _eval_1d_metric(m: str, y_true: np.ndarray, y_pred: np.ndarray, y_tr: np.ndarray, seasonal_period: int) -> float:
    if m == "mae":
        return _mae(y_true, y_pred)
    if m == "rmse":
        return _rmse(y_true, y_pred)
    if m == "mape":
        return _mape(y_true, y_pred)
    if m == "smape":
        return _smape(y_true, y_pred)
    if m == "mase":
        return _mase(y_true, y_pred, y_tr, seasonal_period)
    if m == "wape":
        return _wape(y_true, y_pred)
    if m == "mqlike":
        return _mqlike(y_true, y_pred)
    return float("nan")


def _backtest_multivariate(
    df, forecaster, *,
    cols: list[str], time_col: str,
    group_col=None,
    horizon: int = 1, n_folds: int = 5,
    strategy: str = "expanding",
    train_size=None, step=None,
    metrics: tuple[str, ...] = _DEFAULT_METRICS,
    seasonal_period: int = 1,
    conformal_alpha=None,
):
    from .forecaster_base import _extract_series
    import pyarrow as pa
    from cadw import CadwDataFrame

    mg = getattr(df, "_memory_guard", None)
    group_values = [None]
    if group_col is not None:
        seen = []
        seen_set = set()
        for batch in df._iter_arrow_batches(batch_size=10_000):
            for v in batch.column(group_col).to_pylist():
                if v not in seen_set:
                    seen_set.add(v)
                    seen.append(v)
        group_values = seen

    folds_rows = []
    summary_rows = []
    k_vars = len(cols)

    for gv in group_values:
        arrs = [
            _extract_series(df, c, time_col=time_col, group_col=group_col, group_value=gv)
            for c in cols
        ]
        n_min = min(a.size for a in arrs)
        Y = np.column_stack([a[:n_min] for a in arrs])
        valid_mask = np.all(np.isfinite(Y), axis=1)
        Y = Y[valid_mask]
        n = Y.shape[0]

        min_required = (
            (train_size if train_size else max(horizon + 1, n // (n_folds + 1)))
            + horizon * n_folds
        )
        if n < min_required:
            folds_rows.append({
                "group": gv, "fold": -1, "metric": "SKIPPED",
                "value": f"insufficient rows (n={n} < {min_required})",
                "n_train": 0, "n_test": 0,
            })
            continue

        st = step if step is not None else horizon
        if strategy == "expanding":
            init_train = train_size if train_size is not None else max(horizon + 1, n // (n_folds + 1))
            folds = _folds_expanding(n, horizon, n_folds, init_train, st)
        else:
            folds = _folds_sliding(n, horizon, n_folds, train_size, st)

        per_metric_avg: dict[str, list[float]] = {m: [] for m in metrics}
        per_metric_col: dict[str, list[float]] = {f"{m}[{c}]": [] for m in metrics for c in cols}
        abs_errs: list[np.ndarray] = []

        for fi, (te, test_end) in enumerate(folds):
            start_idx = 0 if strategy == "expanding" else (te - train_size)
            Y_tr = Y[start_idx:te]
            Y_te = Y[te:test_end]
            n_tr, n_te = Y_tr.shape[0], Y_te.shape[0]

            model = _clone_forecaster(forecaster)
            tr_tbl = pa.table({c: pa.array(Y_tr[:, j], type=pa.float64()) for j, c in enumerate(cols)})
            train_df = CadwDataFrame.from_table(tr_tbl, memory_guard=mg)
            model.fit(train_df, list(cols))
            raw_fc = model.forecast_vector(horizon) if hasattr(model, "forecast_vector") else model.predict(horizon)
            fc = np.asarray(raw_fc, dtype=np.float64)
            if fc.ndim == 1:
                fc = fc.reshape(horizon, k_vars)
            fc = fc[:horizon, :k_vars]
            abs_errs.append(np.abs(Y_te - fc))

            for m in metrics:
                col_vals: list[float] = []
                for j, c in enumerate(cols):
                    vj = _eval_1d_metric(m, Y_te[:, j], fc[:, j], Y_tr[:, j], seasonal_period)
                    col_vals.append(vj)
                    key_c = f"{m}[{c}]"
                    per_metric_col[key_c].append(vj)
                    folds_rows.append({
                        "group": gv, "fold": fi, "metric": key_c,
                        "value": vj, "n_train": n_tr, "n_test": n_te,
                    })
                v_avg = float(np.nanmean(col_vals)) if col_vals else float("nan")
                per_metric_avg[m].append(v_avg)
                folds_rows.append({
                    "group": gv, "fold": fi, "metric": m,
                    "value": v_avg, "n_train": n_tr, "n_test": n_te,
                })

        for key_m, vals in list(per_metric_avg.items()) + list(per_metric_col.items()):
            if not vals:
                continue
            arr = np.asarray(vals, dtype=np.float64)
            valid = arr[~np.isnan(arr)]
            summary_rows.append({
                "group": gv, "metric": key_m,
                "mean": float(valid.mean()) if len(valid) else float("nan"),
                "std": float(valid.std(ddof=1)) if len(valid) > 1 else 0.0,
                "n_folds": len(vals),
            })

        if conformal_alpha is not None and abs_errs:
            err_stack = np.stack(abs_errs, axis=0)
            m_f = err_stack.shape[0]
            q_level = min(1.0, np.ceil((m_f + 1) * (1.0 - float(conformal_alpha))) / m_f)
            radii = np.quantile(err_stack, q_level, axis=0)
            for h_i in range(horizon):
                summary_rows.append({
                    "group": gv, "metric": f"conformal_radius_h{h_i + 1}",
                    "mean": float(np.mean(radii[h_i])), "std": 0.0, "n_folds": m_f,
                })
                for j, c in enumerate(cols):
                    summary_rows.append({
                        "group": gv, "metric": f"conformal_radius_h{h_i + 1}[{c}]",
                        "mean": float(radii[h_i, j]), "std": 0.0, "n_folds": m_f,
                    })

    return summary_rows, folds_rows


def backtest_forecaster(
    df, forecaster, *,
    target_col=None, target_cols=None, time_col,
    group_col=None,
    horizon=1, n_folds=5,
    strategy="expanding",
    train_size=None,
    step=None,
    metrics=_DEFAULT_METRICS,
    quantiles=None,
    seasonal_period=1,
    msis_alpha=0.05,
    conformal_alpha=None,
):
    """Backtest a CADW forecaster on a CadwDataFrame.

    Returns (summary_df, folds_df) as plain list-of-dicts (callers
    wrap in a DataFrame if desired; CADW DataFrame construction from
    these small tables is cheap).

    summary_df rows: {group, metric, mean, std, n_folds}
    folds_df rows:   {group, fold, metric, value, n_train, n_test}
    group value is None for single-series.

    strategy:
      'expanding' (default): initial_train = train_size or
        max(n // (n_folds + 1), horizon + 1); step default = horizon.
      'sliding': train_size REQUIRED; step default = horizon.

    Forecaster is CLONED per fold; fitted state does not leak.

    Groups with fewer than (train_size_required + horizon x n_folds)
    rows are skipped and a warning row {group, metric='SKIPPED',
    value=reason} is appended to folds_df.
    """
    if horizon < 1:
        raise ValueError(f"backtest: horizon must be >= 1; got {horizon}")
    if n_folds < 1:
        raise ValueError(f"backtest: n_folds must be >= 1; got {n_folds}")
    if strategy not in ("expanding", "sliding"):
        raise ValueError(
            f"backtest: strategy must be 'expanding' or 'sliding'; "
            f"got {strategy!r}"
        )
    if strategy == "sliding" and train_size is None:
        raise ValueError(
            "backtest: strategy='sliding' requires train_size"
        )
    metrics = tuple(metrics)
    _VALID_METRICS = (
        "mae", "rmse", "mape", "smape", "mase",
        "wape", "mqlike", "msis",
        "wql", "sql", "crps",
    )
    for m in metrics:
        if m not in _VALID_METRICS:
            raise ValueError(
                f"backtest: unknown metric {m!r}; valid: "
                f"{', '.join(_VALID_METRICS)}"
            )
    if (any(m in metrics for m in ("wql", "sql", "crps"))
            and quantiles is None):
        warnings.warn(
            "backtest: metrics wql/sql/crps require `quantiles` "
            "parameter; they will be skipped",
            stacklevel=2,
        )
        metrics = tuple(
            m for m in metrics if m not in ("wql", "sql", "crps")
        )
    if not (0.0 < msis_alpha < 1.0):
        raise ValueError(
            f"backtest: msis_alpha must be in (0, 1); got {msis_alpha}")
    if time_col not in df._columns:
        raise KeyError(f"backtest: time_col {time_col!r} not in df")
    if group_col is not None and group_col not in df._columns:
        raise KeyError(f"backtest: group_col {group_col!r} not in df")
    mv_cols: list[str] | None = None
    if target_cols is not None:
        mv_cols = list(target_cols)
    elif isinstance(target_col, (list, tuple)):
        mv_cols = list(target_col)
    if mv_cols is not None:
        if not mv_cols:
            raise ValueError("backtest: target_cols must be non-empty")
        for c in mv_cols:
            if c not in df._columns:
                raise KeyError(f"backtest: target column {c!r} not in df")
        return _backtest_multivariate(
            df, forecaster, cols=mv_cols, time_col=time_col, group_col=group_col,
            horizon=horizon, n_folds=n_folds, strategy=strategy, train_size=train_size,
            step=step, metrics=metrics, seasonal_period=seasonal_period,
            conformal_alpha=conformal_alpha,
        )
    if target_col is None or target_col not in df._columns:
        raise KeyError(f"backtest: target_col {target_col!r} not in df")

    # Partition into groups (streaming -> per-group rows in memory;
    # backtest series are typically small enough that the whole target
    # column for one group fits, but we still route extraction through
    # the MemoryGuard in _extract_series via the forecaster's fit).
    from .forecaster_base import _extract_series

    mg = getattr(df, "_memory_guard", None)
    inner_list = getattr(forecaster, "members", [forecaster])
    for m_item in inner_list:
        inner_fc = getattr(getattr(m_item, "_pipeline", m_item), "forecaster", m_item)
        if hasattr(inner_fc, "_prepare_features") and getattr(inner_fc, "feature_steps", None):
            df = inner_fc._prepare_features(df, fit=True, target=target_col, phase="pre_detrend")

    group_values = [None]
    if group_col is not None:
        seen = []
        seen_set = set()
        for batch in df._iter_arrow_batches(batch_size=10_000):
            vals = batch.column(group_col).to_pylist()
            for v in vals:
                if v not in seen_set:
                    seen_set.add(v)
                    seen.append(v)
                    if mg is not None and len(seen) % 1024 == 0:
                        mg.check_state(len(seen) * 64, name="backtest.groups")
        group_values = seen

    folds_rows = []
    summary_rows = []

    for gv in group_values:
        y = _extract_series(
            df, target_col, time_col=time_col,
            group_col=group_col, group_value=gv,
        )
        y = y[~np.isnan(y)]
        n = len(y)
        min_required = (
            (train_size if train_size else max(horizon + 1, n // (n_folds + 1)))
            + horizon * n_folds
        )
        if n < min_required:
            folds_rows.append({
                "group": gv, "fold": -1, "metric": "SKIPPED",
                "value": f"insufficient rows (n={n} < {min_required})",
                "n_train": 0, "n_test": 0,
            })
            warnings.warn(
                f"backtest: group {gv!r} skipped (n={n} < {min_required})",
                stacklevel=2,
            )
            continue

        if strategy == "expanding":
            init_train = (
                train_size if train_size is not None
                else max(horizon + 1, n // (n_folds + 1))
            )
            st = step if step is not None else horizon
            folds = _folds_expanding(n, horizon, n_folds, init_train, st)
        else:
            st = step if step is not None else horizon
            folds = _folds_sliding(n, horizon, n_folds, train_size, st)

        if not folds:
            folds_rows.append({
                "group": gv, "fold": -1, "metric": "SKIPPED",
                "value": "no valid folds", "n_train": 0, "n_test": 0,
            })
            warnings.warn(
                f"backtest: group {gv!r} produced no folds", stacklevel=2,
            )
            continue

        ex_cols: list[str] = []
        ex_mat: np.ndarray | None = None
        for m_item in inner_list:
            inner_fc = getattr(getattr(m_item, "_pipeline", m_item), "forecaster", m_item)
            if hasattr(inner_fc, "_collect_exog_cols") and hasattr(inner_fc, "_extract_exog_matrix"):
                sub_df = df if gv is None else df.filter(df[group_col] == gv)
                cand_cols = inner_fc._collect_exog_cols(sub_df, target_col, time_col=time_col, group_col=group_col)
                if cand_cols:
                    ex_cols = cand_cols
                    ex_mat = inner_fc._extract_exog_matrix(sub_df, ex_cols, time_col=time_col, group_col=group_col)
                    if ex_mat is not None and ex_mat.shape[0] >= n:
                        ex_mat = ex_mat[-n:]
                    break

        per_metric = {m: [] for m in metrics}
        abs_errs: list[np.ndarray] = []
        pinball_supported = True
        msis_skip = False
        if quantiles is not None:
            per_metric_q = {q: [] for q in quantiles}
        for fi, (te, test_end) in enumerate(folds):
            start_idx = 0 if strategy == "expanding" else (te - train_size)
            y_train = y[start_idx:te]
            y_test = y[te:test_end]
            n_train = len(y_train)
            n_test = len(y_test)

            model = _clone_forecaster(forecaster)
            import pyarrow as pa
            from cadw import CadwDataFrame
            tr_dict = {"__y__": pa.array(y_train, type=pa.float64())}
            fut_dict = {}
            if ex_mat is not None and ex_cols:
                for j, cname in enumerate(ex_cols):
                    tr_dict[cname] = pa.array(ex_mat[start_idx:te, j], type=pa.float64())
                    fut_dict[cname] = pa.array(ex_mat[te:test_end, j], type=pa.float64())
            train_df = CadwDataFrame.from_table(pa.table(tr_dict), memory_guard=mg)
            model.fit(train_df, "__y__")
            if fut_dict:
                fut_df = CadwDataFrame.from_table(pa.table(fut_dict), memory_guard=mg)
                try:
                    fc = np.asarray(model.predict(horizon, future_df=fut_df), dtype=np.float64)
                except TypeError:
                    fc = np.asarray(model.predict(horizon), dtype=np.float64)
            else:
                fc = np.asarray(model.predict(horizon), dtype=np.float64)
            if len(fc) != horizon:
                fc = fc[:horizon]
            abs_errs.append(np.abs(y_test - fc))

            for m in metrics:
                if m == "mae":
                    v = _mae(y_test, fc)
                elif m == "rmse":
                    v = _rmse(y_test, fc)
                elif m == "mape":
                    v = _mape(y_test, fc)
                elif m == "smape":
                    v = _smape(y_test, fc)
                elif m == "mase":
                    v = _mase(y_test, fc, y_train, seasonal_period)
                elif m == "wape":
                    v = _wape(y_test, fc)
                elif m == "mqlike":
                    v = _mqlike(y_test, fc)
                elif m == "msis":
                    if msis_skip:
                        continue
                    lo_, hi_ = _predict_interval(
                        model, horizon, level=1.0 - msis_alpha)
                    if lo_ is None:
                        warnings.warn(
                            f"backtest: forecaster "
                            f"{type(forecaster).__name__} does not "
                            f"support prediction_interval; msis skipped",
                            stacklevel=2,
                        )
                        msis_skip = True
                        per_metric[m] = []
                        continue
                    v = _msis(y_test, lo_, hi_, y_train,
                              seasonal_period, msis_alpha)
                else:
                    # wql/sql/crps handled post-quantile-loop below
                    continue
                folds_rows.append({
                    "group": gv, "fold": fi, "metric": m,
                    "value": v, "n_train": n_train, "n_test": n_test,
                })
                per_metric[m].append(v)

            if quantiles is not None and pinball_supported:
                qfc_dict = {}
                for q in quantiles:
                    qfc = _predict_quantiles(model, horizon, q)
                    if qfc is None:
                        warnings.warn(
                            f"backtest: forecaster {type(forecaster).__name__} "
                            f"does not support quantile forecasts; "
                            f"pinball metrics skipped",
                            stacklevel=2,
                        )
                        pinball_supported = False
                        break
                    if len(qfc) != horizon:
                        qfc = qfc[:horizon]
                    qfc_dict[q] = qfc
                    v = _pinball(y_test, qfc, q)
                    folds_rows.append({
                        "group": gv, "fold": fi, "metric": f"pinball_{q}",
                        "value": v, "n_train": n_train, "n_test": n_test,
                    })
                    per_metric_q[q].append(v)
                if pinball_supported:
                    for m_q in ("wql", "sql", "crps"):
                        if m_q not in metrics:
                            continue
                        if m_q == "wql":
                            v = _wql(y_test, qfc_dict)
                        elif m_q == "sql":
                            v = _sql(y_test, qfc_dict, y_train,
                                     seasonal_period)
                        else:  # crps
                            v = _crps_quantiles(y_test, qfc_dict)
                        folds_rows.append({
                            "group": gv, "fold": fi, "metric": m_q,
                            "value": v, "n_train": n_train,
                            "n_test": n_test,
                        })
                        per_metric[m_q].append(v)

        for m, vals in per_metric.items():
            if not vals:
                continue  # e.g. msis unsupported for this forecaster
            arr = np.asarray(vals, dtype=np.float64)
            valid = arr[~np.isnan(arr)]
            summary_rows.append({
                "group": gv, "metric": m,
                "mean": float(valid.mean()) if len(valid) else float("nan"),
                "std": float(valid.std(ddof=1)) if len(valid) > 1 else 0.0,
                "n_folds": len(vals),
            })
        if quantiles is not None and pinball_supported:
            for q, vals in per_metric_q.items():
                arr = np.asarray(vals, dtype=np.float64)
                valid = arr[~np.isnan(arr)]
                summary_rows.append({
                    "group": gv, "metric": f"pinball_{q}",
                    "mean": float(valid.mean()) if len(valid) else float("nan"),
                    "std": float(valid.std(ddof=1)) if len(valid) > 1 else 0.0,
                    "n_folds": len(vals),
                })
        if conformal_alpha is not None and abs_errs:
            err_mat = np.vstack(abs_errs)
            m_f = err_mat.shape[0]
            q_level = min(1.0, np.ceil((m_f + 1) * (1.0 - float(conformal_alpha))) / m_f)
            radii = np.quantile(err_mat, q_level, axis=0)
            for h_i, rad in enumerate(radii):
                summary_rows.append({
                    "group": gv,
                    "metric": f"conformal_radius_h{h_i + 1}",
                    "mean": float(rad),
                    "std": 0.0,
                    "n_folds": m_f,
                })

    return summary_rows, folds_rows


__all__ = ["backtest_forecaster"]
