"""Out-of-core two-sample statistical comparison and A/B testing primitives.

Computes exact streaming Welford moments (mean, variance, count) via ReduceOp
for Welch's t-test on arbitrarily large datasets, bounded reservoir samples for
Mann-Whitney U / Kolmogorov-Smirnov tests, and streaming frequency tables for
categorical Chi-squared and PSI drift checks.
"""
from __future__ import annotations

import math
from typing import Any, Optional, Sequence

import numpy as np
import pyarrow as pa
from scipy import stats as _sp_stats

from cadw.ops.reduce import ReduceOp, reduce

class _TwoGroupMomentsOp(ReduceOp):
    """Exact streaming Welford moments for control vs treatment groups."""

    def __init__(self, control_val: Any, treatment_val: Any) -> None:
        self.control_val = control_val
        self.treatment_val = treatment_val

    def init(self) -> list[float]:
        # [n0, mean0, m2_0, n1, mean1, m2_1]
        return [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]

    def update(self, state: list[float], batch: pa.RecordBatch) -> list[float]:
        g_list = batch.column(0).to_pylist()
        vals = batch.column(1).to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
        for gv, x in zip(g_list, vals):
            if gv is None or math.isnan(float(x)):
                continue
            xf = float(x)
            if gv == self.control_val:
                state[0] += 1.0
                d = xf - state[1]
                state[1] += d / state[0]
                state[2] += d * (xf - state[1])
            elif gv == self.treatment_val:
                state[3] += 1.0
                d = xf - state[4]
                state[4] += d / state[3]
                state[5] += d * (xf - state[4])
        return state

    def merge(self, a: list[float], b: list[float]) -> list[float]:
        out = [0.0] * 6
        for off in (0, 3):
            n_a, m_a, m2_a = a[off], a[off + 1], a[off + 2]
            n_b, m_b, m2_b = b[off], b[off + 1], b[off + 2]
            if n_a == 0.0:
                out[off : off + 3] = [n_b, m_b, m2_b]
            elif n_b == 0.0:
                out[off : off + 3] = [n_a, m_a, m2_a]
            else:
                n = n_a + n_b
                delta = m_b - m_a
                out[off] = n
                out[off + 1] = m_a + delta * (n_b / n)
                out[off + 2] = m2_a + m2_b + delta * delta * (n_a * n_b / n)
        return out

    def finalize(self, state: list[float]) -> dict[str, float]:
        n0, m0, m2_0, n1, m1, m2_1 = state
        v0 = m2_0 / max(1.0, n0 - 1.0) if n0 > 1.0 else 0.0
        v1 = m2_1 / max(1.0, n1 - 1.0) if n1 > 1.0 else 0.0
        return {"n0": n0, "mean0": m0, "var0": v0, "n1": n1, "mean1": m1, "var1": v1}

    def state_nbytes(self, state: list[float]) -> int:
        return 128

    def estimate_state_nbytes(self) -> int:
        return 128

def welch_ttest_from_moments(
    n0: float, mean0: float, var0: float, n1: float, mean1: float, var1: float
) -> tuple[float, float]:
    """Compute two-sided Welch's t-statistic and p-value from summary moments."""
    if n0 < 2 or n1 < 2:
        return 0.0, 1.0
    se2 = (var0 / n0) + (var1 / n1)
    if se2 <= 0.0:
        return 0.0, 1.0
    t_stat = (mean1 - mean0) / math.sqrt(se2)
    num = se2 * se2
    den = ((var0 / n0) ** 2) / (n0 - 1.0) + ((var1 / n1) ** 2) / (n1 - 1.0)
    df_w = num / den if den > 0.0 else min(n0, n1) - 1.0
    p_val = float(2.0 * _sp_stats.t.sf(abs(t_stat), df=max(1.0, df_w)))
    return float(t_stat), p_val

def _reservoir_column(df, col: str, k: int = 10_000, seed: int = 42) -> np.ndarray:
    """Bounded O(k) reservoir sample of non-null numeric column values."""
    rng = np.random.default_rng(seed)
    res: list[float] = []
    seen = 0
    for b in df._iter_filtered_batches():
        arr = b.column(col)
        if arr.null_count > 0:
            arr = arr.drop_null()
        if len(arr) == 0:
            continue
        vals = arr.to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
        vals = vals[~np.isnan(vals)]
        for v in vals:
            seen += 1
            if len(res) < k:
                res.append(float(v))
            else:
                j = int(rng.integers(0, seen))
                if j < k:
                    res[j] = float(v)
    return np.asarray(res, dtype=np.float64)

def ab_test_df(
    df,
    group_col: str,
    metric_col: str,
    *,
    control: Any = 0,
    treatment: Any = 1,
    method: str = "welch",
    alpha: float = 0.05,
    reservoir_size: int = 10_000,
) -> dict[str, Any]:
    """Run an out-of-core A/B test on a CadwDataFrame."""
    if group_col not in df.columns or metric_col not in df.columns:
        raise KeyError(f"ab_test: columns {group_col!r}, {metric_col!r} must exist in {df.columns}")
    mg = df._memory_guard

    def _iter_gm():
        schema = pa.schema([df._dataset.schema.field(group_col), df._dataset.schema.field(metric_col)])
        for b in df._iter_filtered_batches():
            if b.num_rows == 0:
                continue
            mg.check_batch(b, name="ab_test.batch", extra_factor=2.0)
            yield pa.RecordBatch.from_arrays([b.column(group_col), b.column(metric_col)], schema=schema)

    mom = reduce(_iter_gm(), _TwoGroupMomentsOp(control, treatment), mg, log=False)
    n0, m0, v0, n1, m1, v1 = mom["n0"], mom["mean0"], mom["var0"], mom["n1"], mom["mean1"], mom["var1"]
    lift_abs = m1 - m0
    lift_rel = (lift_abs / abs(m0)) if abs(m0) > 1e-12 else 0.0

    if method == "welch":
        stat, p_val = welch_ttest_from_moments(n0, m0, v0, n1, m1, v1)
    elif method in ("mannwhitney", "ks"):
        s0 = _reservoir_column(df[df[group_col] == control], metric_col, k=reservoir_size)
        s1 = _reservoir_column(df[df[group_col] == treatment], metric_col, k=reservoir_size)
        if len(s0) < 2 or len(s1) < 2:
            stat, p_val = 0.0, 1.0
        elif method == "mannwhitney":
            res: Any = _sp_stats.mannwhitneyu(s1, s0, alternative="two-sided")
            stat, p_val = float(res.statistic), float(res.pvalue)
        else:
            res_ks: Any = _sp_stats.ks_2samp(s1, s0)
            stat, p_val = float(res_ks.statistic), float(res_ks.pvalue)
    else:
        raise ValueError(f"ab_test: unsupported method {method!r}; use 'welch' | 'mannwhitney' | 'ks'")

    return {
        "metric": metric_col,
        "method": method,
        "n_control": int(n0),
        "n_treatment": int(n1),
        "control_mean": float(m0),
        "treatment_mean": float(m1),
        "lift_abs": float(lift_abs),
        "lift_rel": float(lift_rel),
        "statistic": float(stat),
        "p_value": float(p_val),
        "significant": bool(p_val < float(alpha)),
    }

def compare_samples_df(
    df_a,
    df_b,
    columns: Optional[Sequence[str] | str] = None,
    *,
    reservoir_size: int = 10_000,
) -> dict[str, dict[str, Any]]:
    """Compare feature distributions between two CadwDataFrames (OOC)."""
    from cadw.ops.stats import chi2_categorical, ks_2samp, psi

    schema_a = df_a._dataset.schema
    schema_b = df_b._dataset.schema
    assert schema_a is not None and schema_b is not None

    if columns is None:
        cols = [c for c in df_a.columns if c in set(df_b.columns)]
    elif isinstance(columns, str):
        cols = [columns]
    else:
        cols = list(columns)

    results: dict[str, dict[str, Any]] = {}
    for col in cols:
        if col not in df_a.columns or col not in df_b.columns:
            raise KeyError(f"compare_samples: column {col!r} missing in one of DataFrames")
        ftype = schema_a.field(col).type
        is_num = pa.types.is_integer(ftype) or pa.types.is_floating(ftype)
        if is_num:
            sa = _reservoir_column(df_a, col, k=reservoir_size, seed=11)
            sb = _reservoir_column(df_b, col, k=reservoir_size, seed=22)
            if len(sa) < 2 or len(sb) < 2:
                results[col] = {"type": "numeric", "n_a": len(sa), "n_b": len(sb), "p_value": 1.0}
                continue
            t_stat, t_p = welch_ttest_from_moments(
                float(len(sa)), float(np.mean(sa)), float(np.var(sa, ddof=1)),
                float(len(sb)), float(np.mean(sb)), float(np.var(sb, ddof=1)),
            )
            ks_stat, ks_p = ks_2samp(sa, sb)
            mw: Any = _sp_stats.mannwhitneyu(sa, sb, alternative="two-sided")
            psi_val = float(psi(sa, sb))
            results[col] = {
                "type": "numeric",
                "mean_a": float(np.mean(sa)),
                "mean_b": float(np.mean(sb)),
                "welch_t": float(t_stat),
                "welch_p": float(t_p),
                "ks_stat": float(ks_stat),
                "ks_p": float(ks_p),
                "mannwhitney_p": float(mw.pvalue),
                "psi": psi_val,
            }
        else:
            ta = df_a.value_counts(col)
            tb = df_b.value_counts(col)
            fa = {str(k): int(v) for k, v in zip(ta.column(0).to_pylist(), ta.column(1).to_pylist()) if v is not None}
            fb = {str(k): int(v) for k, v in zip(tb.column(0).to_pylist(), tb.column(1).to_pylist()) if v is not None}
            cats = sorted(set(fa) | set(fb))
            arr_a = np.repeat(cats, [fa.get(c, 0) for c in cats])
            arr_b = np.repeat(cats, [fb.get(c, 0) for c in cats])
            chi_stat, chi_p = chi2_categorical(arr_a, arr_b) if (len(arr_a) > 0 and len(arr_b) > 0) else (0.0, 1.0)
            results[col] = {
                "type": "categorical",
                "chi2_stat": float(chi_stat),
                "chi2_p": float(chi_p),
            }
    return results
