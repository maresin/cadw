"""Universal passthrough bridge with canonical arguments, dict column aliases, and grouped data prep."""
from __future__ import annotations

from typing import Any, Optional, Sequence

import numpy as np
import pyarrow as pa

from cadw.viz import _aggregate
from cadw.viz._base import BasePlotBuilder
from cadw.viz._jupyter import CadwFigure
from cadw.viz._lazy import lazy_plt

def parse_col_spec(spec: Any) -> tuple[list[str], dict[str, str]]:
    """Parse str, list[str], or dict[col_name, display_alias] into (cols, alias_map)."""
    if spec is None:
        return [], {}
    if isinstance(spec, dict):
        cols = [str(k) for k in spec.keys()]
        aliases = {str(k): str(v) for k, v in spec.items()}
        return cols, aliases
    if isinstance(spec, str):
        return [spec], {spec: spec}
    if isinstance(spec, (list, tuple)):
        cols: list[str] = []
        aliases: dict[str, str] = {}
        for item in spec:
            if isinstance(item, dict):
                for k, v in item.items():
                    cols.append(str(k))
                    aliases[str(k)] = str(v)
            elif isinstance(item, str):
                cols.append(item)
                aliases[item] = item
        return cols, aliases
    return [], {}

def _prepare_structured_data(
    df,
    *,
    x_cols: list[str],
    y_cols: list[str],
    by_cols: list[str],
    path_cols: list[str],
    val_cols: list[str],
    agg: Optional[str],
    sample_n: int,
) -> tuple[dict[str, list[Any]], Optional[dict[str, tuple[list[Any], list[float]]]]]:
    """Prepare aggregated, hierarchical, or grouped series data within MemoryGuard."""
    # 1. Hierarchical aggregation (e.g., sunburst / treemap with path=[...] and values=...)
    if path_cols:
        target_v = val_cols[0] if val_cols else (y_cols[0] if y_cols else None)
        if target_v is not None:
            res_df = df.groupby(path_cols).agg(target_v, agg or "sum")
            tbl = pa.Table.from_batches(list(res_df._iter_filtered_batches()))
            out = {c: tbl.column(c).to_pylist() for c in path_cols}
            out[target_v] = tbl.column(tbl.column_names[-1]).to_pylist()
            return out, None

    # 2. Grouped multi-series aggregation (x + y + by + agg)
    if x_cols and y_cols and by_cols and agg is not None:
        x_c, y_c, by_c = x_cols[0], y_cols[0], by_cols[0]
        res_df = df.groupby([x_c, by_c]).agg(y_c, agg)
        tbl = pa.Table.from_batches(list(res_df._iter_filtered_batches()))
        xs = tbl.column(x_c).to_pylist()
        bs = tbl.column(by_c).to_pylist()
        ys = tbl.column(tbl.column_names[-1]).to_pylist()
        grouped: dict[str, tuple[list[Any], list[float]]] = {}
        for xv, bv, yv in zip(xs, bs, ys):
            key = str(bv)
            gx, gy = grouped.setdefault(key, ([], []))
            gx.append(xv)
            gy.append(float(yv) if yv is not None else 0.0)
        return {x_c: xs, y_c: ys, by_c: bs}, grouped

    # 3. Simple 2-column aggregation (x + y + agg)
    if x_cols and y_cols and agg is not None:
        x_c, y_c = x_cols[0], y_cols[0]
        res_df = df.groupby(x_c).agg(y_c, agg)
        tbl = pa.Table.from_batches(list(res_df._iter_filtered_batches()))
        return {
            x_c: tbl.column(x_c).to_pylist(),
            y_c: tbl.column(tbl.column_names[-1]).to_pylist(),
        }, None

    # 4. Bounded OOC sample for raw scatter / multi-column plots
    all_cols: list[str] = []
    for grp in (x_cols, y_cols, by_cols, val_cols):
        for c in grp:
            if c in df.columns and c not in all_cols:
                all_cols.append(c)
    if not all_cols:
        return {}, None
    smp = _aggregate.sample(df.select(all_cols), n=int(sample_n), random=False)
    batches = list(smp._iter_filtered_batches())
    if not batches:
        return {c: [] for c in all_cols}, None
    tbl = pa.Table.from_batches(batches)
    return {c: tbl.column(c).to_pylist() for c in all_cols}, None

def _extract_canonical_specs(df, args: tuple[Any, ...], kwargs: dict[str, Any]):
    aliases: dict[str, str] = {}
    x_raw = kwargs.pop("x", args[0] if len(args) >= 1 else None)
    y_raw = kwargs.pop("y", args[1] if len(args) >= 2 else None)
    by_raw = kwargs.pop("by", kwargs.pop("color", None))
    path_raw = kwargs.pop("path", None)
    val_raw = kwargs.pop("values", kwargs.pop("labels", None))

    x_cols, a1 = parse_col_spec(x_raw)
    y_cols, a2 = parse_col_spec(y_raw)
    by_cols, a3 = parse_col_spec(by_raw)
    path_cols, a4 = parse_col_spec(path_raw)
    val_cols, a5 = parse_col_spec(val_raw)
    for d in (a1, a2, a3, a4, a5):
        aliases.update(d)

    # Also scan remaining kwargs for dict column aliases
    for k, v in list(kwargs.items()):
        if isinstance(v, dict) and any(str(kk) in df.columns for kk in v.keys()):
            c_list, a_map = parse_col_spec(v)
            aliases.update(a_map)
            kwargs[k] = c_list if len(c_list) > 1 else c_list[0]

    return x_cols, y_cols, by_cols, path_cols, val_cols, aliases

def dispatch_matplotlib_passthrough(df, method_name: str, *args: Any, **kwargs: Any) -> CadwFigure:
    plt = lazy_plt("cadw.viz._passthrough")
    from matplotlib.axes import Axes
    if not hasattr(Axes, method_name):
        raise AttributeError(f"Plot accessor and matplotlib.axes.Axes have no method {method_name!r}")

    builder = BasePlotBuilder()
    sample_n = int(kwargs.pop("sample_n", 5000))
    agg = kwargs.pop("agg", None)
    meta = builder.pop_common_kwargs(kwargs, default_title=method_name.replace("_", " ").title())
    x_cols, y_cols, by_cols, path_cols, val_cols, aliases = _extract_canonical_specs(df, args, kwargs)

    data_dict, grouped = _prepare_structured_data(
        df, x_cols=x_cols, y_cols=y_cols, by_cols=by_cols, path_cols=path_cols, val_cols=val_cols, agg=agg, sample_n=sample_n
    )

    fig, ax = plt.subplots(figsize=meta["figsize"])
    fn = getattr(ax, method_name)

    if method_name == "pie" and x_cols and y_cols:
        lbls = [str(v) for v in data_dict[x_cols[0]]]
        vals = np.asarray(data_dict[y_cols[0]], dtype=np.float64)
        ax.pie(vals, labels=lbls, colors=list(builder.theme.palette[: len(lbls)]), autopct="%1.1f%%", startangle=90)
        return builder.style_matplotlib(fig, ax, title=meta["title"], grid=False)

    if grouped is not None:
        for idx, (grp_name, (gx, gy)) in enumerate(grouped.items()):
            col_hex = builder.theme.palette[idx % len(builder.theme.palette)]
            fn(gx, gy, color=col_hex, label=grp_name, **kwargs)
        ax.legend(title=aliases.get(by_cols[0], by_cols[0]))
    elif x_cols and y_cols:
        xv = data_dict[x_cols[0]]
        yv = np.asarray(data_dict[y_cols[0]], dtype=np.float64)
        is_cat = any(isinstance(v, str) for v in xv)
        x_num = np.arange(len(xv)) if is_cat else np.asarray(xv, dtype=np.float64)
        if method_name == "stem":
            st = fn(x_num, yv, linefmt=meta["color"], markerfmt="o", basefmt=builder.theme.muted, **kwargs)
            st.markerline.set_color(meta["color"])
            st.stemlines.set_color(meta["color"])
        else:
            kwargs.setdefault("color", meta["color"])
            fn(x_num, yv, **kwargs)
        if is_cat:
            ax.set_xticks(x_num)
            ax.set_xticklabels([str(v) for v in xv], rotation=25, ha="right")
    else:
        fn(*args, **kwargs)

    xl = meta["xlabel"] or (aliases.get(x_cols[0], x_cols[0]) if x_cols else "")
    yl = meta["ylabel"] or (aliases.get(y_cols[0], y_cols[0]) if y_cols else "")
    return builder.style_matplotlib(fig, ax, title=meta["title"], xlabel=xl, ylabel=yl)

def dispatch_plotly_passthrough(df, method_name: str, *args: Any, **kwargs: Any) -> CadwFigure:
    import plotly.express as px
    import plotly.graph_objects as go

    px_fn = getattr(px, method_name, None)
    go_cls = getattr(go, method_name, None) or getattr(go, method_name.capitalize(), None)
    if px_fn is None and go_cls is None:
        raise AttributeError(f"Plotly accessor, plotly.express, and plotly.graph_objects have no {method_name!r}")

    builder = BasePlotBuilder()
    sample_n = int(kwargs.pop("sample_n", 5000))
    agg = kwargs.pop("agg", None)
    meta = builder.pop_common_kwargs(kwargs, default_title=method_name.replace("_", " ").title())
    kwargs.pop("figsize", None)
    kwargs.pop("color", None)

    x_cols, y_cols, by_cols, path_cols, val_cols, aliases = _extract_canonical_specs(df, args, kwargs)
    data_dict, _ = _prepare_structured_data(
        df, x_cols=x_cols, y_cols=y_cols, by_cols=by_cols, path_cols=path_cols, val_cols=val_cols, agg=agg, sample_n=sample_n
    )

    # Apply display aliases to columns in data_dict & labels
    aliased_dict = {aliases.get(k, k): v for k, v in data_dict.items()}
    px_kw: dict[str, Any] = dict(kwargs)
    if x_cols:
        px_kw["x"] = aliases.get(x_cols[0], x_cols[0])
    if y_cols:
        px_kw["y"] = aliases.get(y_cols[0], y_cols[0])
    if by_cols:
        px_kw["color"] = aliases.get(by_cols[0], by_cols[0])
    if path_cols:
        px_kw["path"] = [aliases.get(c, c) for c in path_cols]
    if val_cols:
        px_kw["values"] = aliases.get(val_cols[0], val_cols[0])

    if px_fn is not None:
        px_kw.setdefault("color_discrete_sequence", list(builder.theme.palette))
        fig = px_fn(aliased_dict, **px_kw)
    else:
        assert go_cls is not None
        fig = go_cls(**px_kw)

    xl = meta["xlabel"] or (aliases.get(x_cols[0], x_cols[0]) if x_cols else "")
    yl = meta["ylabel"] or (aliases.get(y_cols[0], y_cols[0]) if y_cols else "")
    return builder.style_plotly(fig, title=meta["title"], xlabel=xl, ylabel=yl)

def dispatch_echarts_passthrough(df, series_type: str, *args: Any, **kwargs: Any) -> CadwFigure:
    from cadw.viz.echarts_adapter import _base_option
    builder = BasePlotBuilder()
    sample_n = int(kwargs.pop("sample_n", 5000))
    agg = kwargs.pop("agg", None)
    meta = builder.pop_common_kwargs(kwargs, default_title=series_type.replace("_", " ").title())
    x_cols, y_cols, by_cols, path_cols, val_cols, aliases = _extract_canonical_specs(df, args, kwargs)

    data_dict, grouped = _prepare_structured_data(
        df, x_cols=x_cols, y_cols=y_cols, by_cols=by_cols, path_cols=path_cols, val_cols=val_cols, agg=agg, sample_n=sample_n
    )

    xl = meta["xlabel"] or (aliases.get(x_cols[0], x_cols[0]) if x_cols else "")
    yl = meta["ylabel"] or (aliases.get(y_cols[0], y_cols[0]) if y_cols else "")
    opt = _base_option(builder, title=meta["title"], xlabel=xl, ylabel=yl, legend=(grouped is not None))

    if grouped is not None:
        all_x = sorted({str(v) for gx, _ in grouped.values() for v in gx})
        opt["xAxis"]["data"] = all_x
        series_list: list[dict[str, Any]] = []
        for idx, (grp_name, (gx, gy)) in enumerate(grouped.items()):
            mp = {str(xv): round(float(yv), 4) for xv, yv in zip(gx, gy)}
            col = builder.theme.palette[idx % len(builder.theme.palette)]
            series_list.append({
                "name": grp_name,
                "type": str(series_type),
                "itemStyle": {"color": col},
                "lineStyle": {"color": col, "width": 2.4},
                "data": [mp.get(xc, 0.0) for xc in all_x],
            })
        opt["series"] = series_list
    elif x_cols and y_cols:
        opt["xAxis"]["data"] = [str(v) for v in data_dict[x_cols[0]]]
        opt["series"] = [{
            "name": yl,
            "type": str(series_type),
            "itemStyle": {"color": meta["color"]},
            "lineStyle": {"color": meta["color"], "width": 2.4},
            "data": [round(float(v), 4) if v is not None else 0.0 for v in data_dict[y_cols[0]]],
        }]
    else:
        opt["series"] = [{"type": str(series_type), **kwargs}]

    return CadwFigure(backend="echarts", fig=opt)
