"""Universal passthrough bridge with structural shape inference, canonical args, and dict aliases."""
from __future__ import annotations

from typing import Any, Optional

import numpy as np
import pyarrow as pa

from cadw.viz import _aggregate
from cadw.viz._base import BasePlotBuilder
from cadw.viz._jupyter import CadwFigure
from cadw.viz._lazy import lazy_plt
from cadw.viz._shapes import (
    build_flow_graph,
    build_hierarchy_tree,
    build_pivot_grid,
    build_polar_radar,
    build_vector_field,
    detect_structural_shape,
)

def parse_col_spec(spec: Any) -> tuple[list[str], dict[str, str]]:
    """Parse str, list[str], or dict[col_name, display_alias] into (cols, alias_map)."""
    if spec is None:
        return [], {}
    if isinstance(spec, dict):
        return [str(k) for k in spec.keys()], {str(k): str(v) for k, v in spec.items()}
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

def _extract_specs(df, args: tuple[Any, ...], kwargs: dict[str, Any]) -> dict[str, Any]:
    aliases: dict[str, str] = {}
    raw_map = {
        "x": kwargs.pop("x", args[0] if len(args) >= 1 else None),
        "y": kwargs.pop("y", args[1] if len(args) >= 2 else None),
        "z": kwargs.pop("z", args[2] if len(args) >= 3 else None),
        "u": kwargs.pop("u", None),
        "v": kwargs.pop("v", None),
        "by": kwargs.pop("by", kwargs.pop("color", None)),
        "path": kwargs.pop("path", None),
        "values": kwargs.pop("values", kwargs.pop("labels", None)),
        "source": kwargs.pop("source", None),
        "target": kwargs.pop("target", None),
        "columns": kwargs.pop("columns", kwargs.pop("r", None)),
    }
    parsed: dict[str, list[str]] = {}
    for key, raw_val in raw_map.items():
        cols, al = parse_col_spec(raw_val)
        parsed[key] = cols
        aliases.update(al)

    for k, v in list(kwargs.items()):
        if isinstance(v, dict) and any(str(kk) in df.columns for kk in v.keys()):
            c_list, a_map = parse_col_spec(v)
            aliases.update(a_map)
            kwargs[k] = c_list if len(c_list) > 1 else c_list[0]

    parsed["aliases"] = aliases  # type: ignore[assignment]
    return parsed

def dispatch_matplotlib_passthrough(df, method_name: str, *args: Any, **kwargs: Any) -> CadwFigure:
    plt = lazy_plt("cadw.viz._passthrough")
    from matplotlib.axes import Axes

    builder = BasePlotBuilder()
    sample_n = int(kwargs.pop("sample_n", 5000))
    agg = kwargs.pop("agg", None)
    prebuilt = kwargs.pop("data", None)
    meta = builder.pop_common_kwargs(kwargs, default_title=method_name.replace("_", " ").title())
    specs = _extract_specs(df, args, kwargs)
    aliases: dict[str, str] = specs["aliases"]
    shape = detect_structural_shape(method_name, has_prebuilt_data=(prebuilt is not None))

    fig, ax = plt.subplots(figsize=meta["figsize"], subplot_kw=({"projection": "polar"} if shape == "polar_radar" else None))

    if shape == "prebuilt":
        getattr(ax, method_name)(prebuilt, **kwargs)
        return builder.style_matplotlib(fig, ax, title=meta["title"], xlabel=meta["xlabel"], ylabel=meta["ylabel"])

    if shape == "pivot_grid" and specs["x"] and specs["y"]:
        grid = build_pivot_grid(df, specs["x"][0], specs["y"][0], specs["z"][0] if specs["z"] else None, bins=int(kwargs.pop("bins", 24)))
        fn = getattr(ax, method_name)
        cs = fn(grid["x"], grid["y"], grid["z"], cmap=kwargs.pop("cmap", "viridis"), **kwargs)
        builder.style_colorbar(fig.colorbar(cs, ax=ax))
        xl = meta["xlabel"] or aliases.get(specs["x"][0], specs["x"][0])
        yl = meta["ylabel"] or aliases.get(specs["y"][0], specs["y"][0])
        return builder.style_matplotlib(fig, ax, title=meta["title"], xlabel=str(xl or ""), ylabel=str(yl or ""), grid=False)

    if shape == "vector_field" and specs["x"] and specs["y"] and specs["u"] and specs["v"]:
        vf = build_vector_field(df, specs["x"][0], specs["y"][0], specs["u"][0], specs["v"][0], bins=int(kwargs.pop("bins", 16)))
        getattr(ax, method_name)(vf["x"], vf["y"], vf["u"], vf["v"], color=meta["color"], **kwargs)
        return builder.style_matplotlib(fig, ax, title=meta["title"], xlabel=specs["x"][0], ylabel=specs["y"][0])

    if shape == "polar_radar":
        m_cols = specs["columns"] or specs["x"]
        rad = build_polar_radar(df, m_cols, by_col=(specs["by"][0] if specs["by"] else None), agg=agg or "mean", aliases=aliases)
        angles = np.linspace(0.0, 2.0 * np.pi, len(m_cols), endpoint=False).tolist()
        angles_closed = angles + [angles[0]]
        for idx, prof in enumerate(rad["profiles"]):
            vals_norm = [v / max(1e-9, ind["max"]) for v, ind in zip(prof["values"], rad["indicators"])]
            col_hex = builder.theme.palette[idx % len(builder.theme.palette)]
            ax.plot(angles_closed, vals_norm + [vals_norm[0]], color=col_hex, linewidth=2.0, label=prof["name"])
            ax.fill(angles_closed, vals_norm + [vals_norm[0]], color=col_hex, alpha=0.18)
        ax.set_xticks(angles)
        ax.set_xticklabels([ind["name"] for ind in rad["indicators"]])
        ax.tick_params(axis="x", pad=14)
        ax.set_ylim(0.0, 1.05)
        ax.legend(loc="upper left")
        return builder.style_matplotlib(fig, ax, title=meta["title"], grid=True, legend_outside=True)

    if not hasattr(Axes, method_name):
        raise AttributeError(f"Plot accessor and matplotlib.axes.Axes have no method {method_name!r}")

    fn = getattr(ax, method_name)
    if specs["x"] and specs["y"] and specs["by"] and agg is not None:
        x_c, y_c, by_c = specs["x"][0], specs["y"][0], specs["by"][0]
        tbl = pa.Table.from_batches(list(df.groupby([x_c, by_c]).agg(y_c, agg)._iter_filtered_batches()))
        xs, bs, ys = tbl.column(x_c).to_pylist(), tbl.column(by_c).to_pylist(), tbl.column(tbl.column_names[-1]).to_pylist()
        grouped: dict[str, tuple[list[Any], list[float]]] = {}
        for xv, bv, yv in zip(xs, bs, ys):
            gx, gy = grouped.setdefault(str(bv), ([], []))
            gx.append(xv)
            gy.append(float(yv) if yv is not None else 0.0)
        for idx, (g_name, (gx, gy)) in enumerate(grouped.items()):
            fn(gx, gy, color=builder.theme.palette[idx % len(builder.theme.palette)], label=g_name, **kwargs)
        ax.legend(title=aliases.get(by_c, by_c))
    elif specs["x"] and specs["y"]:
        x_c, y_c = specs["x"][0], specs["y"][0]
        if agg is not None:
            tbl = pa.Table.from_batches(list(df.groupby(x_c).agg(y_c, agg)._iter_filtered_batches()))
            xv, yv = tbl.column(x_c).to_pylist(), np.asarray(tbl.column(tbl.column_names[-1]).to_pylist(), dtype=np.float64)
        else:
            tbl = pa.Table.from_batches(list(_aggregate.sample(df.select([x_c, y_c]), n=sample_n, random=False)._iter_filtered_batches()))
            xv, yv = tbl.column(x_c).to_pylist(), np.asarray(tbl.column(y_c).to_pylist(), dtype=np.float64)
        is_cat = any(isinstance(v, str) for v in xv)
        x_num = np.arange(len(xv)) if is_cat else np.asarray(xv, dtype=np.float64)
        if method_name == "stem":
            st = fn(x_num, yv, linefmt=meta["color"], markerfmt="o", basefmt=builder.theme.muted, **kwargs)
            st.markerline.set_color(meta["color"])
            st.stemlines.set_color(meta["color"])
            if len(yv) > 0:
                ax.set_ylim(min(0.0, float(np.min(yv)) * 1.15), float(np.max(yv)) * 1.18)
        else:
            kwargs.setdefault("color", meta["color"])
            fn(x_num, yv, **kwargs)
        if is_cat:
            ax.set_xticks(x_num)
            ax.set_xticklabels([str(v) for v in xv], rotation=25, ha="right")
    else:
        fn(*args, **kwargs)

    xl = meta["xlabel"] or (aliases.get(specs["x"][0], specs["x"][0]) if specs["x"] else "")
    yl = meta["ylabel"] or (aliases.get(specs["y"][0], specs["y"][0]) if specs["y"] else "")
    return builder.style_matplotlib(fig, ax, title=meta["title"], xlabel=str(xl or ""), ylabel=str(yl or ""))

def dispatch_plotly_passthrough(df, method_name: str, *args: Any, **kwargs: Any) -> CadwFigure:
    import plotly.express as px
    import plotly.graph_objects as go

    builder = BasePlotBuilder()
    sample_n = int(kwargs.pop("sample_n", 5000))
    agg = kwargs.pop("agg", None)
    prebuilt = kwargs.pop("data", None)
    meta = builder.pop_common_kwargs(kwargs, default_title=method_name.replace("_", " ").title())
    kwargs.pop("figsize", None)
    kwargs.pop("color", None)
    specs = _extract_specs(df, args, kwargs)
    aliases: dict[str, str] = specs["aliases"]
    shape = detect_structural_shape(method_name, has_prebuilt_data=(prebuilt is not None))

    if shape == "prebuilt":
        px_fn = getattr(px, method_name, None)
        if px_fn is not None:
            fig = px_fn(prebuilt, **kwargs)
        else:
            go_cls = getattr(go, method_name, None) or getattr(go, method_name.capitalize())
            fig = go_cls(**prebuilt)
        return builder.style_plotly(fig, title=meta["title"], xlabel=meta["xlabel"], ylabel=meta["ylabel"])

    if shape == "flow_graph" and specs["source"] and specs["target"]:
        fg = build_flow_graph(
            df,
            specs["source"][0],
            specs["target"][0],
            specs["values"][0] if specs["values"] else None,
            agg=agg or "sum",
            top_n=int(kwargs.pop("top_n", 40)),
        )
        from matplotlib.colors import to_rgba
        node_cols = [builder.theme.palette[i % len(builder.theme.palette)] for i in range(len(fg["nodes"]))]
        link_cols = []
        for s_i in fg["sources"]:
            r_c, g_c, b_c, _ = to_rgba(node_cols[int(s_i) % len(node_cols)])
            link_cols.append(f"rgba({int(r_c*255)}, {int(g_c*255)}, {int(b_c*255)}, 0.34)")
        fig = go.Figure(
            go.Sankey(
                node=dict(
                    pad=16,
                    thickness=18,
                    line=dict(color=builder.theme.grid_color, width=0.6),
                    label=fg["nodes"],
                    color=node_cols,
                ),
                link=dict(source=fg["sources"], target=fg["targets"], value=fg["values"], color=link_cols),
            )
        )
        polar_layout = {
            "polar": {
                "bgcolor": "rgba(0,0,0,0)",
                "radialaxis": {"gridcolor": builder.theme.grid_color, "linecolor": builder.theme.grid_color, "tickfont": {"color": builder.theme.subtext_color}},
                "angularaxis": {"gridcolor": builder.theme.grid_color, "linecolor": builder.theme.grid_color, "tickfont": {"color": builder.theme.text_color}},
            }
        }
        return builder.style_plotly(fig, title=meta["title"], extra_layout=polar_layout)

    if shape == "pivot_grid" and specs["x"] and specs["y"]:
        grid = build_pivot_grid(df, specs["x"][0], specs["y"][0], specs["z"][0] if specs["z"] else None, bins=int(kwargs.pop("bins", 24)))
        go_cls = getattr(go, method_name.capitalize(), go.Contour)
        fig = go.Figure(go_cls(x=grid["x"], y=grid["y"], z=grid["z"], colorscale=kwargs.pop("colorscale", "Viridis")))
        xl = meta["xlabel"] or aliases.get(specs["x"][0], specs["x"][0])
        yl = meta["ylabel"] or aliases.get(specs["y"][0], specs["y"][0])
        return builder.style_plotly(fig, title=meta["title"], xlabel=str(xl or ""), ylabel=str(yl or ""))

    if shape == "hierarchy_tree" and specs["path"]:
        val_c = specs["values"][0] if specs["values"] else (specs["y"][0] if specs["y"] else None)
        if val_c is None:
            raise ValueError(f"{method_name}: specify values='<col>' for hierarchical tree aggregation")
        ht = build_hierarchy_tree(df, specs["path"], val_c, agg=agg or "sum", aliases=aliases)
        px_fn = getattr(px, method_name)
        fig = px_fn(
            ht["flat_dict"],
            path=[aliases.get(c, c) for c in specs["path"]],
            values=aliases.get(val_c, val_c),
            color_discrete_sequence=list(builder.theme.palette),
            **kwargs,
        )
        return builder.style_plotly(fig, title=meta["title"])

    if shape == "polar_radar":
        m_cols = specs["columns"] or specs["x"]
        rad = build_polar_radar(df, m_cols, by_col=(specs["by"][0] if specs["by"] else None), agg=agg or "mean", aliases=aliases)
        fig = go.Figure()
        theta = [ind["name"] for ind in rad["indicators"]]
        for idx, prof in enumerate(rad["profiles"]):
            col_hex = builder.theme.palette[idx % len(builder.theme.palette)]
            fig.add_trace(
                go.Scatterpolar(
                    r=prof["values"] + [prof["values"][0]],
                    theta=theta + [theta[0]],
                    fill="toself",
                    name=prof["name"],
                    line=dict(color=col_hex),
                )
            )
        return builder.style_plotly(fig, title=meta["title"])

    px_fn = getattr(px, method_name, None)
    if px_fn is None:
        raise AttributeError(f"Plotly accessor and plotly.express have no method {method_name!r}")

    all_cols = [c for grp in (specs["x"], specs["y"], specs["by"], specs["values"]) for c in grp if c in df.columns]
    tbl = pa.Table.from_batches(list(_aggregate.sample(df.select(all_cols), n=sample_n, random=False)._iter_filtered_batches()))
    aliased_dict = {aliases.get(c, c): tbl.column(c).to_pylist() for c in all_cols}
    px_kw: dict[str, Any] = dict(kwargs)
    if specs["x"]:
        px_kw["x"] = aliases.get(specs["x"][0], specs["x"][0])
    if specs["y"]:
        px_kw["y"] = aliases.get(specs["y"][0], specs["y"][0])
    if specs["by"]:
        px_kw["color"] = aliases.get(specs["by"][0], specs["by"][0])
    px_kw.setdefault("color_discrete_sequence", list(builder.theme.palette))
    fig = px_fn(aliased_dict, **px_kw)
    xl = meta["xlabel"] or (aliases.get(specs["x"][0], specs["x"][0]) if specs["x"] else "")
    yl = meta["ylabel"] or (aliases.get(specs["y"][0], specs["y"][0]) if specs["y"] else "")
    return builder.style_plotly(fig, title=meta["title"], xlabel=str(xl or ""), ylabel=str(yl or ""))

def dispatch_echarts_passthrough(df, series_type: str, *args: Any, **kwargs: Any) -> CadwFigure:
    from cadw.viz.echarts_adapter import _base_option

    builder = BasePlotBuilder()
    sample_n = int(kwargs.pop("sample_n", 5000))
    agg = kwargs.pop("agg", None)
    prebuilt = kwargs.pop("data", None)
    meta = builder.pop_common_kwargs(kwargs, default_title=series_type.replace("_", " ").title())
    specs = _extract_specs(df, args, kwargs)
    aliases: dict[str, str] = specs["aliases"]
    shape = detect_structural_shape(series_type, has_prebuilt_data=(prebuilt is not None))

    opt = _base_option(builder, title=meta["title"], xlabel=meta["xlabel"], ylabel=meta["ylabel"], legend=True)

    if shape == "prebuilt":
        opt["series"] = [{"type": str(series_type), "data": prebuilt, **kwargs}]
        return CadwFigure(backend="echarts", fig=opt)

    if shape == "flow_graph" and specs["source"] and specs["target"]:
        fg = build_flow_graph(
            df,
            specs["source"][0],
            specs["target"][0],
            specs["values"][0] if specs["values"] else None,
            agg=agg or "sum",
            top_n=int(kwargs.pop("top_n", 40)),
        )
        opt.pop("xAxis", None)
        opt.pop("yAxis", None)
        opt["series"] = [{
            "type": "sankey",
            "data": [{"name": nm} for nm in fg["nodes"]],
            "links": [{"source": lk["source"], "target": lk["target"], "value": lk["value"]} for lk in fg["links"]],
        }]
        return CadwFigure(backend="echarts", fig=opt)

    if shape == "hierarchy_tree" and specs["path"]:
        val_c = specs["values"][0] if specs["values"] else (specs["y"][0] if specs["y"] else None)
        if val_c is None:
            raise ValueError(f"{series_type}: specify values='<col>' for hierarchical tree")
        ht = build_hierarchy_tree(df, specs["path"], val_c, agg=agg or "sum", aliases=aliases)
        opt.pop("xAxis", None)
        opt.pop("yAxis", None)
        opt["series"] = [{"type": str(series_type), "data": ht["tree"], **kwargs}]
        return CadwFigure(backend="echarts", fig=opt)

    if shape == "polar_radar":
        m_cols = specs["columns"] or specs["x"]
        rad = build_polar_radar(df, m_cols, by_col=(specs["by"][0] if specs["by"] else None), agg=agg or "mean", aliases=aliases)
        opt.pop("xAxis", None)
        opt.pop("yAxis", None)
        opt["radar"] = {"indicator": rad["indicators"]}
        opt["series"] = [{
            "type": "radar",
            "data": [{"name": p["name"], "value": p["values"]} for p in rad["profiles"]],
        }]
        return CadwFigure(backend="echarts", fig=opt)

    if specs["x"] and specs["y"] and specs["by"] and agg is not None:
        x_c, y_c, by_c = specs["x"][0], specs["y"][0], specs["by"][0]
        tbl = pa.Table.from_batches(list(df.groupby([x_c, by_c]).agg(y_c, agg)._iter_filtered_batches()))
        xs, bs, ys = tbl.column(x_c).to_pylist(), tbl.column(by_c).to_pylist(), tbl.column(tbl.column_names[-1]).to_pylist()
        grouped: dict[str, dict[str, float]] = {}
        for xv, bv, yv in zip(xs, bs, ys):
            grouped.setdefault(str(bv), {})[str(xv)] = round(float(yv), 4) if yv is not None else 0.0
        all_x = sorted({str(v) for v in xs})
        opt["xAxis"]["data"] = all_x
        opt["series"] = [
            {
                "name": grp_name,
                "type": str(series_type),
                "itemStyle": {"color": builder.theme.palette[idx % len(builder.theme.palette)]},
                "data": [mp.get(xc, 0.0) for xc in all_x],
            }
            for idx, (grp_name, mp) in enumerate(grouped.items())
        ]
    elif specs["x"] and specs["y"]:
        x_c, y_c = specs["x"][0], specs["y"][0]
        if agg is not None:
            tbl = pa.Table.from_batches(list(df.groupby(x_c).agg(y_c, agg)._iter_filtered_batches()))
            xv, yv = tbl.column(x_c).to_pylist(), tbl.column(tbl.column_names[-1]).to_pylist()
        else:
            tbl = pa.Table.from_batches(list(_aggregate.sample(df.select([x_c, y_c]), n=sample_n, random=False)._iter_filtered_batches()))
            xv, yv = tbl.column(x_c).to_pylist(), tbl.column(y_c).to_pylist()
        opt["xAxis"]["data"] = [str(v) for v in xv]
        opt["series"] = [{
            "name": aliases.get(y_c, y_c),
            "type": str(series_type),
            "itemStyle": {"color": meta["color"]},
            "data": [round(float(v), 4) if v is not None else 0.0 for v in yv],
        }]
    else:
        opt["series"] = [{"type": str(series_type), **kwargs}]

    return CadwFigure(backend="echarts", fig=opt)
