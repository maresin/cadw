"""ML diagnostics (Confusion Matrix, Lift/Gain, Learning Curve) and Survival (Kaplan-Meier) plots."""
from __future__ import annotations

from typing import Any, Optional, Sequence

import numpy as np
import pyarrow as pa

from cadw.viz import _aggregate
from cadw.viz._base import BasePlotBuilder, register_plot
from cadw.viz._lazy import lazy_plt


def _go():
    import plotly.graph_objects as go
    return go


def _hex_to_rgba(hex_color: str, alpha: float) -> str:
    h = hex_color.lstrip("#")
    if len(h) == 6:
        r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
        return f"rgba({r},{g},{b},{alpha})"
    return hex_color


def confusion_matrix_agg(
    df,
    y_true_col: str,
    y_pred_col: str,
    *,
    labels: Optional[Sequence[Any]] = None,
    threshold: float = 0.5,
) -> tuple[list[str], np.ndarray]:
    """Streaming confusion matrix aggregation in O(K^2) memory; auto-thresholds float probabilities."""
    import pyarrow as pa

    for col in (y_true_col, y_pred_col):
        if col not in df.columns:
            raise KeyError(f"confusion_matrix: column {col!r} not in df")

    pred_type = df._dataset.schema.field(y_pred_col).type
    is_float_pred = pa.types.is_floating(pred_type)

    pair_counts: dict[tuple[str, str], int] = {}
    seen: list[str] = []
    seen_set: set[str] = set()

    for b in df.select([y_true_col, y_pred_col])._iter_filtered_batches():
        if b.num_rows == 0:
            continue
        t_list = b.column(y_true_col).to_pylist()
        p_list = b.column(y_pred_col).to_pylist()
        for tv, pv in zip(t_list, p_list):
            if tv is None or pv is None:
                continue
            ts = str(int(tv)) if isinstance(tv, (bool, np.bool_)) else str(tv)
            if is_float_pred and isinstance(pv, (float, np.floating)) and not float(pv).is_integer():
                ps = "1" if float(pv) >= float(threshold) else "0"
            else:
                ps = str(int(pv)) if isinstance(pv, (bool, np.bool_)) else str(pv)
            pair_counts[(ts, ps)] = pair_counts.get((ts, ps), 0) + 1
            for lbl in (ts, ps):
                if lbl not in seen_set:
                    seen_set.add(lbl)
                    seen.append(lbl)

    ordered = [str(l) for l in labels] if labels is not None else sorted(seen)
    k = len(ordered)
    idx_map = {lbl: i for i, lbl in enumerate(ordered)}
    mat = np.zeros((k, k), dtype=np.int64)
    for (ts, ps), cnt in pair_counts.items():
        if ts in idx_map and ps in idx_map:
            mat[idx_map[ts], idx_map[ps]] += cnt
    return ordered, mat

def confusion_matrix_mpl(
    df,
    y_true_col: str,
    y_pred_col: str,
    *,
    labels: Optional[Sequence[Any]] = None,
    normalize: bool = True,
    ax=None,
    **kwargs,
):
    builder = BasePlotBuilder()
    meta = builder.pop_common_kwargs(
        kwargs,
        default_title="Confusion Matrix",
        default_xlabel="Predicted Label",
        default_ylabel="True Label",
    )
    ordered, mat = confusion_matrix_agg(df, y_true_col, y_pred_col, labels=labels)
    row_sums = np.maximum(1, mat.sum(axis=1, keepdims=True))
    disp_mat = mat.astype(np.float64) / row_sums if normalize else mat.astype(np.float64)

    plt = lazy_plt("cadw.viz._ml_survival_plots")
    if ax is None:
        fig, ax = plt.subplots(figsize=meta["figsize"])
    else:
        fig = ax.figure
    vmax_v = 1.0 if normalize else (float(np.max(disp_mat)) if disp_mat.size else 1.0)
    im = ax.imshow(disp_mat, cmap=kwargs.pop("cmap", builder.theme.mpl_sequential_cmap()), vmin=0.0, vmax=vmax_v)
    builder.style_colorbar(builder.style_colorbar(fig.colorbar(im, ax=ax)))
    k = len(ordered)
    ax.set_xticks(range(k))
    ax.set_xticklabels(ordered)
    ax.set_yticks(range(k))
    ax.set_yticklabels(ordered)
    thresh = 0.5 * float(np.max(disp_mat)) if disp_mat.size else 0.5
    for i in range(k):
        for j in range(k):
            txt = f"{mat[i, j]}\n({100.0 * disp_mat[i, j]:.1f}%)" if normalize else f"{mat[i, j]}"
            is_dark_th = "dark" in builder.theme.name
            col_t = ("#0F172A" if is_dark_th else "#FFFFFF") if disp_mat[i, j] > thresh else builder.theme.text_color
            ax.text(j, i, txt, ha="center", va="center", color=col_t, fontsize=builder.theme.tick_size)
    return builder.style_matplotlib(
        fig, ax, title=meta["title"], xlabel=meta["xlabel"], ylabel=meta["ylabel"], grid=False
    )


def confusion_matrix_plotly(
    df,
    y_true_col: str,
    y_pred_col: str,
    *,
    labels: Optional[Sequence[Any]] = None,
    normalize: bool = True,
    **kwargs,
):
    builder = BasePlotBuilder()
    meta = builder.pop_common_kwargs(
        kwargs,
        default_title="Confusion Matrix",
        default_xlabel="Predicted Label",
        default_ylabel="True Label",
    )
    ordered, mat = confusion_matrix_agg(df, y_true_col, y_pred_col, labels=labels)
    row_sums = np.maximum(1, mat.sum(axis=1, keepdims=True))
    disp_mat = mat.astype(np.float64) / row_sums if normalize else mat.astype(np.float64)
    text_grid = [
        [
            f"{mat[i, j]} ({100.0 * disp_mat[i, j]:.1f}%)" if normalize else f"{mat[i, j]}"
            for j in range(len(ordered))
        ]
        for i in range(len(ordered))
    ]
    go = _go()
    fig = go.Figure(
        go.Heatmap(
            z=disp_mat,
            x=ordered,
            y=ordered,
            text=text_grid,
            texttemplate="%{text}",
            colorscale=kwargs.pop("colorscale", builder.theme.plotly_sequential_scale()),
        )
    )
    fig.update_yaxes(autorange="reversed")
    return builder.style_plotly(
        fig, title=meta["title"], xlabel=meta["xlabel"], ylabel=meta["ylabel"], extra_layout=kwargs
    )


def lift_gain_mpl(df, y_true_col: str, y_score_col: str, *, bins: int = 20, **kwargs):
    builder = BasePlotBuilder()
    meta = builder.pop_common_kwargs(kwargs, default_title="Cumulative Gain & Lift")
    rp = _aggregate.roc_pr_agg(df, y_true_col, y_score_col, bins=bins)
    tpr = np.asarray(rp["tpr"], dtype=np.float64)
    fpr = np.asarray(rp["fpr"], dtype=np.float64)
    pos_rate = float(rp["pos_rate"])
    pop_frac = pos_rate * tpr + (1.0 - pos_rate) * fpr
    order = np.argsort(pop_frac)
    pop_s = pop_frac[order]
    gain_s = tpr[order]
    mask = pop_s > 1e-6
    lift_s = gain_s[mask] / pop_s[mask]

    plt = lazy_plt("cadw.viz._ml_survival_plots")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(meta["figsize"][0] * 1.45, meta["figsize"][1]))
    ax1.plot(pop_s, gain_s, color=meta["color"], linewidth=2.2, label="Model Gain")
    ax1.plot([0.0, 1.0], [0.0, 1.0], linestyle="--", color=builder.theme.muted, label="Baseline")
    ax1.legend(loc="lower right")
    builder.style_matplotlib(fig, ax1, title="Cumulative Gain Curve", xlabel="Population Fraction", ylabel="Cumulative Gain")

    ax2.plot(pop_s[mask], lift_s, color=builder.theme.secondary, linewidth=2.2, label="Model Lift")
    ax2.axhline(1.0, linestyle="--", color=builder.theme.muted, label="Random (1.0x)")
    ax2.legend(loc="upper right")
    return builder.style_matplotlib(fig, ax2, title="Lift Curve", xlabel="Population Fraction", ylabel="Lift")


def lift_gain_plotly(df, y_true_col: str, y_score_col: str, *, bins: int = 20, **kwargs):
    from plotly.subplots import make_subplots

    builder = BasePlotBuilder()
    meta = builder.pop_common_kwargs(kwargs, default_title="Cumulative Gain & Lift")
    rp = _aggregate.roc_pr_agg(df, y_true_col, y_score_col, bins=bins)
    tpr = np.asarray(rp["tpr"], dtype=np.float64)
    fpr = np.asarray(rp["fpr"], dtype=np.float64)
    pos_rate = float(rp["pos_rate"])
    pop_frac = pos_rate * tpr + (1.0 - pos_rate) * fpr
    order = np.argsort(pop_frac)
    pop_s = pop_frac[order]
    gain_s = tpr[order]
    mask = pop_s > 1e-6
    lift_s = gain_s[mask] / pop_s[mask]

    go = _go()
    fig = make_subplots(rows=1, cols=2, subplot_titles=("Cumulative Gain", "Lift Curve"))
    fig.add_trace(
        go.Scatter(x=pop_s, y=gain_s, mode="lines", line=dict(color=meta["color"], width=2.4), name="Gain"),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(x=[0.0, 1.0], y=[0.0, 1.0], mode="lines", line=dict(color=builder.theme.muted, dash="dash"), name="Random"),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(x=pop_s[mask], y=lift_s, mode="lines", line=dict(color=builder.theme.secondary, width=2.4), name="Lift"),
        row=1,
        col=2,
    )
    fig.add_trace(
        go.Scatter(x=[0.0, 1.0], y=[1.0, 1.0], mode="lines", line=dict(color=builder.theme.muted, dash="dash"), showlegend=False),
        row=1,
        col=2,
    )
    return builder.style_plotly(fig, title=meta["title"], extra_layout=kwargs)


def _extract_learning_data(df, train_sizes, train_scores, val_scores, data, estimator=None):
    from cadw.core.run_log import RunLog

    src = data if isinstance(data, dict) else {}
    ts = train_sizes if train_sizes is not None else src.get("train_sizes")
    tr = train_scores if train_scores is not None else src.get("train_scores")
    va = val_scores if val_scores is not None else src.get("val_scores")

    if ts is None or tr is None or va is None:
        rl = RunLog.from_object(estimator) or RunLog.from_object(data) or RunLog.from_object(df)
        if rl is not None and rl.learning_curve:
            ts = [r["train_size"] for r in rl.learning_curve]
            tr = [r["train_score"] for r in rl.learning_curve]
            va = [r.get("val_score", r["train_score"]) for r in rl.learning_curve]
        elif rl is not None and rl.iterations:
            ts = [r["iter"] for r in rl.iterations]
            tr = [r.get("train_score", r.get("loss", 0.0)) for r in rl.iterations]
            va = [r.get("val_score", tr[i]) for i, r in enumerate(rl.iterations)]

    if ts is None or tr is None or va is None:
        if df is not None and all(c in df.columns for c in ("train_size", "train_score", "val_score")):
            tbl = pa.Table.from_batches(
                list(df.select(["train_size", "train_score", "val_score"])._iter_filtered_batches())
            )
            ts = tbl.column("train_size").to_numpy(zero_copy_only=False)
            tr = tbl.column("train_score").to_numpy(zero_copy_only=False)
            va = tbl.column("val_score").to_numpy(zero_copy_only=False)
        else:
            raise ValueError("learning_curve: no RunLog history found on estimator/df and no train_sizes/scores passed")
    ts_a = np.asarray(ts, dtype=np.float64).ravel()
    tr_a = np.asarray(tr, dtype=np.float64)
    va_a = np.asarray(va, dtype=np.float64)
    tr_mean = np.mean(tr_a, axis=1) if tr_a.ndim == 2 else tr_a
    tr_std = np.std(tr_a, axis=1) if tr_a.ndim == 2 else np.zeros_like(tr_mean)
    va_mean = np.mean(va_a, axis=1) if va_a.ndim == 2 else va_a
    va_std = np.std(va_a, axis=1) if va_a.ndim == 2 else np.zeros_like(va_mean)
    return ts_a, tr_mean, tr_std, va_mean, va_std


def learning_curve_mpl(
    df=None,
    *,
    train_sizes=None,
    train_scores=None,
    val_scores=None,
    data=None,
    estimator=None,
    ax=None,
    **kwargs,
):
    builder = BasePlotBuilder()
    meta = builder.pop_common_kwargs(
        kwargs,
        default_title="Learning Curve",
        default_xlabel="Training Examples",
        default_ylabel="Score",
    )
    ts, tr_m, tr_s, va_m, va_s = _extract_learning_data(df, train_sizes, train_scores, val_scores, data, estimator=estimator)
    plt = lazy_plt("cadw.viz._ml_survival_plots")
    if ax is None:
        fig, ax = plt.subplots(figsize=meta["figsize"])
    else:
        fig = ax.figure
    ax.plot(ts, tr_m, marker="o", color=meta["color"], linewidth=2.0, label="Training score")
    ax.fill_between(ts, tr_m - tr_s, tr_m + tr_s, color=meta["color"], alpha=0.18)
    ax.plot(ts, va_m, marker="s", color=builder.theme.secondary, linewidth=2.0, label="Validation score")
    ax.fill_between(ts, va_m - va_s, va_m + va_s, color=builder.theme.secondary, alpha=0.18)
    ax.legend(loc="best")
    return builder.style_matplotlib(fig, ax, title=meta["title"], xlabel=meta["xlabel"], ylabel=meta["ylabel"])


def learning_curve_plotly(
    df=None,
    *,
    train_sizes=None,
    train_scores=None,
    val_scores=None,
    data=None,
    estimator=None,
    **kwargs,
):
    builder = BasePlotBuilder()
    meta = builder.pop_common_kwargs(
        kwargs,
        default_title="Learning Curve",
        default_xlabel="Training Examples",
        default_ylabel="Score",
    )
    ts, tr_m, tr_s, va_m, va_s = _extract_learning_data(df, train_sizes, train_scores, val_scores, data, estimator=estimator)
    go = _go()
    fig = go.Figure()
    for name, m_arr, s_arr, col in [
        ("Training", tr_m, tr_s, meta["color"]),
        ("Validation", va_m, va_s, builder.theme.secondary),
    ]:
        fig.add_trace(go.Scatter(x=ts, y=m_arr + s_arr, mode="lines", line=dict(width=0), showlegend=False))
        fig.add_trace(
            go.Scatter(
                x=ts,
                y=m_arr - s_arr,
                mode="lines",
                line=dict(width=0),
                fill="tonexty",
                fillcolor=_hex_to_rgba(col, 0.18),
                showlegend=False,
            )
        )
        fig.add_trace(go.Scatter(x=ts, y=m_arr, mode="lines+markers", line=dict(color=col, width=2.2), name=name))
    return builder.style_plotly(
        fig, title=meta["title"], xlabel=meta["xlabel"], ylabel=meta["ylabel"], extra_layout=kwargs
    )


def _km_curves(df, time_col: str, event_col: str, group_col: Optional[str] = None, max_rows: int = 100_000):
    cols = [time_col, event_col] + ([group_col] if group_col else [])
    for c in cols:
        if c not in df.columns:
            raise KeyError(f"kaplan_meier: column {c!r} not in df")
    smp = _aggregate.sample(df.select(cols), n=max_rows, random=False)
    tbl = pa.Table.from_batches(list(smp._iter_filtered_batches()))
    if tbl.num_rows == 0:
        return []
    t_all = tbl.column(time_col).cast(pa.float64(), safe=False).to_numpy(zero_copy_only=False)
    e_all = tbl.column(event_col).cast(pa.float64(), safe=False).to_numpy(zero_copy_only=False) > 0.5
    g_all = [str(v) for v in tbl.column(group_col).to_pylist()] if group_col else ["All"] * tbl.num_rows
    groups = sorted(set(g_all))[:8]
    out: list[dict[str, Any]] = []
    for g in groups:
        mask = np.array([gv == g for gv in g_all], dtype=bool)
        t_g = t_all[mask]
        e_g = e_all[mask]
        uniq_t = np.sort(np.unique(t_g[e_g]))
        times: list[float] = []
        surv: list[float] = []
        lo_ci: list[float] = []
        hi_ci: list[float] = []
        s_curr = 1.0
        var_sum = 0.0
        for ut in uniq_t:
            n_risk = int(np.sum(t_g >= ut))
            d_ev = int(np.sum((t_g == ut) & e_g))
            if n_risk <= 0:
                continue
            s_curr *= 1.0 - d_ev / float(n_risk)
            if n_risk > d_ev:
                var_sum += d_ev / float(n_risk * (n_risk - d_ev))
            se = s_curr * np.sqrt(var_sum)
            times.append(float(ut))
            surv.append(float(s_curr))
            lo_ci.append(float(np.clip(s_curr - 1.96 * se, 0.0, 1.0)))
            hi_ci.append(float(np.clip(s_curr + 1.96 * se, 0.0, 1.0)))
        out.append(
            {
                "label": g,
                "time": np.array(times),
                "survival": np.array(surv),
                "lower": np.array(lo_ci),
                "upper": np.array(hi_ci),
            }
        )
    return out


def kaplan_meier_mpl(df, time_col: str, event_col: str, *, group_col: Optional[str] = None, ax=None, **kwargs):
    builder = BasePlotBuilder()
    meta = builder.pop_common_kwargs(
        kwargs,
        default_title="Kaplan-Meier Survival Curve",
        default_xlabel=time_col,
        default_ylabel="Survival Probability",
    )
    curves = _km_curves(df, time_col, event_col, group_col=group_col)
    plt = lazy_plt("cadw.viz._ml_survival_plots")
    if ax is None:
        fig, ax = plt.subplots(figsize=meta["figsize"])
    else:
        fig = ax.figure
    for idx, c in enumerate(curves):
        col = builder.theme.palette[idx % len(builder.theme.palette)]
        ax.step(c["time"], c["survival"], where="post", color=col, linewidth=2.2, label=c["label"])
        ax.fill_between(c["time"], c["lower"], c["upper"], step="post", color=col, alpha=0.18)
    if curves:
        ax.legend(title=group_col or "Cohort", loc="best")
    ax.set_ylim(0.0, 1.05)
    return builder.style_matplotlib(fig, ax, title=meta["title"], xlabel=meta["xlabel"], ylabel=meta["ylabel"])


def kaplan_meier_plotly(df, time_col: str, event_col: str, *, group_col: Optional[str] = None, **kwargs):
    builder = BasePlotBuilder()
    meta = builder.pop_common_kwargs(
        kwargs,
        default_title="Kaplan-Meier Survival Curve",
        default_xlabel=time_col,
        default_ylabel="Survival Probability",
    )
    curves = _km_curves(df, time_col, event_col, group_col=group_col)
    go = _go()
    fig = go.Figure()
    for idx, c in enumerate(curves):
        col = builder.theme.palette[idx % len(builder.theme.palette)]
        fig.add_trace(go.Scatter(x=c["time"], y=c["upper"], mode="lines", line=dict(width=0, shape="hv"), showlegend=False))
        fig.add_trace(
            go.Scatter(
                x=c["time"],
                y=c["lower"],
                mode="lines",
                line=dict(width=0, shape="hv"),
                fill="tonexty",
                fillcolor=_hex_to_rgba(col, 0.18),
                showlegend=False,
            )
        )
        fig.add_trace(
            go.Scatter(x=c["time"], y=c["survival"], mode="lines", line=dict(color=col, width=2.4, shape="hv"), name=c["label"])
        )
    extra: dict[str, Any] = dict(yaxis=dict(range=[0.0, 1.05]))
    extra.update(kwargs)
    return builder.style_plotly(
        fig, title=meta["title"], xlabel=meta["xlabel"], ylabel=meta["ylabel"], extra_layout=extra
    )


for _name, _m_fn, _p_fn in [
    ("confusion_matrix", confusion_matrix_mpl, confusion_matrix_plotly),
    ("lift_gain", lift_gain_mpl, lift_gain_plotly),
    ("learning_curve", learning_curve_mpl, learning_curve_plotly),
    ("kaplan_meier", kaplan_meier_mpl, kaplan_meier_plotly),
]:
    register_plot(_name, matplotlib_fn=_m_fn, plotly_fn=_p_fn)

def loss_curve_mpl(df=None, estimator=None, *, ax=None, **kwargs):
    from cadw.core.run_log import RunLog
    rl = RunLog.from_object(estimator) or RunLog.from_object(df)
    if rl is None or not rl.iterations:
        raise ValueError("loss_curve: no iteration loss/score history found on estimator or df")
    builder = BasePlotBuilder()
    meta = builder.pop_common_kwargs(kwargs, default_title=f"Training Loss / Score: {rl.estimator_name}", default_xlabel="Iteration", default_ylabel="Value")
    iters = [r["iter"] for r in rl.iterations]
    plt = lazy_plt("cadw.viz._ml_survival_plots")
    if ax is None:
        fig, ax = plt.subplots(figsize=meta["figsize"])
    else:
        fig = ax.figure
    for idx, key in enumerate(("loss", "train_score", "val_score")):
        vals = [r[key] for r in rl.iterations if key in r]
        if len(vals) == len(iters):
            ax.plot(iters, vals, linewidth=builder.theme.line_width, color=builder.theme.palette[idx % len(builder.theme.palette)], label=key)
    ax.legend(loc="best")
    return builder.style_matplotlib(fig, ax, title=meta["title"], xlabel=meta["xlabel"], ylabel=meta["ylabel"])

def loss_curve_plotly(df=None, estimator=None, **kwargs):
    from cadw.core.run_log import RunLog
    rl = RunLog.from_object(estimator) or RunLog.from_object(df)
    if rl is None or not rl.iterations:
        raise ValueError("loss_curve: no iteration loss/score history found on estimator or df")
    builder = BasePlotBuilder()
    meta = builder.pop_common_kwargs(kwargs, default_title=f"Training Loss / Score: {rl.estimator_name}", default_xlabel="Iteration", default_ylabel="Value")
    iters = [r["iter"] for r in rl.iterations]
    go = _go()
    fig = go.Figure()
    for idx, key in enumerate(("loss", "train_score", "val_score")):
        vals = [r[key] for r in rl.iterations if key in r]
        if len(vals) == len(iters):
            fig.add_trace(go.Scatter(x=iters, y=vals, mode="lines", line=dict(color=builder.theme.palette[idx % len(builder.theme.palette)], width=2.4), name=key))
    return builder.style_plotly(fig, title=meta["title"], xlabel=meta["xlabel"], ylabel=meta["ylabel"], extra_layout=kwargs)

def pipeline_profile_mpl(df=None, source=None, *, ax=None, **kwargs):
    from cadw.core.run_log import RunLog
    rl = RunLog.from_object(source) or RunLog.from_object(df)
    if rl is None or not rl.steps:
        raise ValueError("pipeline_profile: no step execution logs found")
    builder = BasePlotBuilder()
    meta = builder.pop_common_kwargs(kwargs, default_title="Step Execution Profile (ms)", default_xlabel="Elapsed Time (ms)", default_ylabel="Step")
    labels = [f"{s.step_name}.{s.phase}" for s in rl.steps][::-1]
    times = [s.elapsed_ms for s in rl.steps][::-1]
    plt = lazy_plt("cadw.viz._ml_survival_plots")
    if ax is None:
        fig, ax = plt.subplots(figsize=meta["figsize"])
    else:
        fig = ax.figure
    ax.barh(labels, times, color=meta["color"], height=0.58)
    return builder.style_matplotlib(fig, ax, title=meta["title"], xlabel=meta["xlabel"], ylabel=meta["ylabel"], grid_axis="x")

def pipeline_profile_plotly(df=None, source=None, **kwargs):
    from cadw.core.run_log import RunLog
    rl = RunLog.from_object(source) or RunLog.from_object(df)
    if rl is None or not rl.steps:
        raise ValueError("pipeline_profile: no step execution logs found")
    builder = BasePlotBuilder()
    meta = builder.pop_common_kwargs(kwargs, default_title="Step Execution Profile (ms)", default_xlabel="Elapsed Time (ms)", default_ylabel="Step")
    labels = [f"{s.step_name}.{s.phase}" for s in rl.steps][::-1]
    times = [s.elapsed_ms for s in rl.steps][::-1]
    go = _go()
    fig = go.Figure(go.Bar(x=times, y=labels, orientation="h", marker_color=meta["color"]))
    return builder.style_plotly(fig, title=meta["title"], xlabel=meta["xlabel"], ylabel=meta["ylabel"], extra_layout=kwargs)

register_plot("loss_curve", matplotlib_fn=loss_curve_mpl, plotly_fn=loss_curve_plotly)
register_plot("pipeline_profile", matplotlib_fn=pipeline_profile_mpl, plotly_fn=pipeline_profile_plotly)
