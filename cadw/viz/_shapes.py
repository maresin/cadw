"""Structural data builders for complex chart topologies (Flow, PivotGrid, Tree, Radar, VectorField)."""
from __future__ import annotations

from typing import Any, Optional

import numpy as np
import pyarrow as pa

from cadw.viz import _aggregate

_SHAPE_BY_METHOD: dict[str, str] = {
    # 1. Flow graphs
    "sankey": "flow_graph",
    "chord": "flow_graph",
    "graph": "flow_graph",
    # 2. 2D gridded surfaces / contours
    "contour": "pivot_grid",
    "contourf": "pivot_grid",
    "pcolormesh": "pivot_grid",
    "imshow": "pivot_grid",
    "surface": "pivot_grid",
    # 3. Hierarchical trees
    "sunburst": "hierarchy_tree",
    "treemap": "hierarchy_tree",
    "icicle": "hierarchy_tree",
    # 4. Polar & radar profiles
    "radar": "polar_radar",
    "line_polar": "polar_radar",
    "barpolar": "polar_radar",
    "scatterpolar": "polar_radar",
    # 5. 2D vector fields
    "quiver": "vector_field",
    "streamplot": "vector_field",
    "barbs": "vector_field",
}

def detect_structural_shape(method_name: str, has_prebuilt_data: bool = False) -> str:
    if has_prebuilt_data:
        return "prebuilt"
    return _SHAPE_BY_METHOD.get(str(method_name), "tabular")

def build_flow_graph(
    df,
    source_col: str,
    target_col: str,
    value_col: Optional[str] = None,
    *,
    agg: str = "sum",
    top_n: int = 40,
) -> dict[str, Any]:
    """Aggregate flat transition rows into indexed nodes and weighted links."""
    for c in (source_col, target_col):
        if c not in df.columns:
            raise KeyError(f"flow_graph: column {c!r} not in df")
    if value_col is not None and value_col not in df.columns:
        raise KeyError(f"flow_graph: column {value_col!r} not in df")

    if value_col is None:
        res_df = df.groupby([source_col, target_col]).agg(source_col, "count")
    else:
        res_df = df.groupby([source_col, target_col]).agg(value_col, agg)

    batches = list(res_df._iter_filtered_batches())
    if not batches:
        return {"nodes": [], "links": [], "sources": [], "targets": [], "values": []}
    tbl = pa.Table.from_batches(batches)
    val_name = tbl.column_names[-1]
    tbl = tbl.sort_by([(val_name, "descending")]).slice(0, max(1, int(top_n)))

    srcs = [str(v) for v in tbl.column(source_col).to_pylist()]
    tgts = [str(v) for v in tbl.column(target_col).to_pylist()]
    vals = [round(float(v), 4) if v is not None else 0.0 for v in tbl.column(val_name).to_pylist()]

    node_names: list[str] = []
    node_idx: dict[str, int] = {}
    for name in srcs + tgts:
        if name not in node_idx:
            node_idx[name] = len(node_names)
            node_names.append(name)

    links = [
        {"source": s, "target": t, "source_idx": node_idx[s], "target_idx": node_idx[t], "value": v}
        for s, t, v in zip(srcs, tgts, vals)
        if s != t and v > 0.0
    ]
    return {
        "nodes": node_names,
        "links": links,
        "sources": [lk["source_idx"] for lk in links],
        "targets": [lk["target_idx"] for lk in links],
        "values": [lk["value"] for lk in links],
    }

def build_pivot_grid(
    df,
    x_col: str,
    y_col: str,
    z_col: Optional[str] = None,
    *,
    bins: int = 24,
) -> dict[str, Any]:
    """Bin flat (x, y, z) columns into a regular 2D matrix Z[ny, nx] in O(bins^2) RAM."""
    cols = [x_col, y_col] + ([z_col] if z_col is not None else [])
    for c in cols:
        if c not in df.columns:
            raise KeyError(f"pivot_grid: column {c!r} not in df")

    b_cnt = max(5, int(bins))
    x_min, x_max = float(df[x_col].min()), float(df[x_col].max())
    y_min, y_max = float(df[y_col].min()), float(df[y_col].max())
    if x_max <= x_min:
        x_max = x_min + 1.0
    if y_max <= y_min:
        y_max = y_min + 1.0

    x_edges = np.linspace(x_min, x_max, b_cnt + 1)
    y_edges = np.linspace(y_min, y_max, b_cnt + 1)
    counts = np.zeros((b_cnt, b_cnt), dtype=np.float64)
    z_sums = np.zeros((b_cnt, b_cnt), dtype=np.float64)

    for b in df.select(cols)._iter_filtered_batches():
        if b.num_rows == 0:
            continue
        xv = b.column(x_col).cast(pa.float64(), safe=False).to_numpy(zero_copy_only=False)
        yv = b.column(y_col).cast(pa.float64(), safe=False).to_numpy(zero_copy_only=False)
        mask = np.isfinite(xv) & np.isfinite(yv)
        if z_col is not None:
            zv = b.column(z_col).cast(pa.float64(), safe=False).to_numpy(zero_copy_only=False)
            mask = mask & np.isfinite(zv)
            zv_m = zv[mask]
        else:
            zv_m = None
        xv_m, yv_m = xv[mask], yv[mask]
        if xv_m.size == 0:
            continue
        h_cnt, _, _ = np.histogram2d(yv_m, xv_m, bins=[y_edges, x_edges])
        counts += h_cnt
        if zv_m is not None:
            h_sum, _, _ = np.histogram2d(yv_m, xv_m, bins=[y_edges, x_edges], weights=zv_m)
            z_sums += h_sum

    z_grid = np.where(counts > 0, z_sums / np.maximum(1.0, counts), 0.0) if z_col is not None else counts
    x_centers = 0.5 * (x_edges[:-1] + x_edges[1:])
    y_centers = 0.5 * (y_edges[:-1] + y_edges[1:])
    return {"x": x_centers, "y": y_centers, "z": z_grid}

def build_hierarchy_tree(
    df,
    path_cols: list[str],
    value_col: str,
    *,
    agg: str = "sum",
    aliases: Optional[dict[str, str]] = None,
) -> dict[str, Any]:
    """Aggregate multi-level path columns into both flat table dict (Plotly) and nested tree (ECharts)."""
    al = aliases or {}
    res_df = df.groupby(path_cols).agg(value_col, agg)
    tbl = pa.Table.from_batches(list(res_df._iter_filtered_batches()))
    val_name = tbl.column_names[-1]

    flat_dict = {al.get(c, c): tbl.column(c).to_pylist() for c in path_cols}
    flat_dict[al.get(value_col, value_col)] = tbl.column(val_name).to_pylist()

    root_children: dict[str, Any] = {}
    rows_path = [tbl.column(c).to_pylist() for c in path_cols]
    rows_val = tbl.column(val_name).to_pylist()
    for r_i, v_raw in enumerate(rows_val):
        val = round(float(v_raw), 4) if v_raw is not None else 0.0
        curr = root_children
        for lvl_i in range(len(path_cols)):
            lbl = str(rows_path[lvl_i][r_i])
            node = curr.setdefault(lbl, {"name": lbl, "value": 0.0, "_children": {}})
            node["value"] = round(node["value"] + val, 4)
            curr = node["_children"]

    def _finalize(mp: dict[str, Any]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for nd in mp.values():
            item: dict[str, Any] = {"name": nd["name"], "value": nd["value"]}
            if nd["_children"]:
                item["children"] = _finalize(nd["_children"])
            out.append(item)
        return out

    return {"flat_dict": flat_dict, "tree": _finalize(root_children)}

def build_polar_radar(
    df,
    metric_cols: list[str],
    *,
    by_col: Optional[str] = None,
    agg: str = "mean",
    top_n: int = 8,
    aliases: Optional[dict[str, str]] = None,
) -> dict[str, Any]:
    """Compute per-group metric profiles and axis maxima for Radar / Polar charts."""
    al = aliases or {}
    for c in metric_cols:
        if c not in df.columns:
            raise KeyError(f"polar_radar: column {c!r} not in df")

    groups: list[tuple[str, Any]]
    if by_col is None:
        groups = [("Profile", df)]
    else:
        labels, _ = _aggregate.bar_agg(df, by_col, agg="count", top_n=top_n)
        groups = [(lbl, df[df[by_col] == lbl]) for lbl in labels]

    profiles: list[dict[str, Any]] = []
    max_per_metric = np.zeros(len(metric_cols), dtype=np.float64)
    for g_name, sub_df in groups:
        if sub_df.count() == 0:
            continue
        vals: list[float] = []
        for m_i, col in enumerate(metric_cols):
            v = float(getattr(sub_df[col], agg)())
            vals.append(round(v, 4))
            max_per_metric[m_i] = max(max_per_metric[m_i], abs(v) * 1.15, 1e-6)
        profiles.append({"name": g_name, "values": vals})

    indicators = [
        {"name": al.get(c, c), "max": round(float(mx), 4)}
        for c, mx in zip(metric_cols, max_per_metric)
    ]
    return {"indicators": indicators, "profiles": profiles}

def build_vector_field(
    df,
    x_col: str,
    y_col: str,
    u_col: str,
    v_col: str,
    *,
    bins: int = 16,
) -> dict[str, Any]:
    """Bin flat (x, y, u, v) observations into regular 2D vector field arrays (X, Y, U, V)."""
    gx = build_pivot_grid(df, x_col, y_col, u_col, bins=bins)
    gy = build_pivot_grid(df, x_col, y_col, v_col, bins=bins)
    xx, yy = np.meshgrid(gx["x"], gx["y"])
    return {"x": xx, "y": yy, "u": gx["z"], "v": gy["z"]}
