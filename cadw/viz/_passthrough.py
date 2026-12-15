"""Universal passthrough bridge from CadwDataFrame to any Matplotlib, Plotly, or ECharts method."""
from __future__ import annotations

from typing import Any, Optional

import numpy as np
import pyarrow as pa

from cadw.viz import _aggregate
from cadw.viz._base import BasePlotBuilder
from cadw.viz._jupyter import CadwFigure
from cadw.viz._lazy import lazy_plt

def _collect_referenced_columns(df_cols: set[str], args: tuple[Any, ...], kwargs: dict[str, Any]) -> list[str]:
    found: list[str] = []
    def _scan(obj: Any) -> None:
        if isinstance(obj, str) and obj in df_cols and obj not in found:
            found.append(obj)
        elif isinstance(obj, (list, tuple)):
            for item in obj:
                _scan(item)
    for a in args:
        _scan(a)
    for k, v in kwargs.items():
        if k not in ("title", "xlabel", "ylabel", "agg", "color", "cmap", "colorscale"):
            _scan(v)
    return found

def _materialize_compact_dict(
    df,
    cols: list[str],
    *,
    agg: Optional[str] = None,
    group_by: Optional[str] = None,
    sample_n: int = 5000,
) -> dict[str, list[Any]]:
    if not cols:
        return {}
    if agg is not None and group_by is not None and group_by in cols:
        val_cols = [c for c in cols if c != group_by]
        if val_cols:
            res_df = df.groupby(group_by).agg(val_cols[0], agg)
            tbl = pa.Table.from_batches(list(res_df._iter_filtered_batches()))
            return {
                group_by: tbl.column(group_by).to_pylist(),
                val_cols[0]: tbl.column(tbl.column_names[-1]).to_pylist(),
            }
    smp = _aggregate.sample(df.select(cols), n=int(sample_n), random=False)
    batches = list(smp._iter_filtered_batches())
    if not batches:
        return {c: [] for c in cols}
    tbl = pa.Table.from_batches(batches)
    return {c: tbl.column(c).to_pylist() for c in cols}

def _resolve_arg(val: Any, data_dict: dict[str, list[Any]]) -> Any:
    if isinstance(val, str) and val in data_dict:
        return np.asarray(data_dict[val])
    return val

def dispatch_matplotlib_passthrough(df, method_name: str, *args: Any, **kwargs: Any) -> CadwFigure:
    plt = lazy_plt("cadw.viz._passthrough")
    from matplotlib.axes import Axes
    if not hasattr(Axes, method_name):
        raise AttributeError(f"Plot accessor and matplotlib.axes.Axes have no method {method_name!r}")

    builder = BasePlotBuilder()
    sample_n = int(kwargs.pop("sample_n", 5000))
    agg = kwargs.pop("agg", None)
    meta = builder.pop_common_kwargs(kwargs, default_title=f"{method_name}")

    df_cols = set(df.columns)
    ref_cols = _collect_referenced_columns(df_cols, args, kwargs)
    group_by = ref_cols[0] if (agg is not None and len(ref_cols) >= 2) else None
    data_dict = _materialize_compact_dict(df, ref_cols, agg=agg, group_by=group_by, sample_n=sample_n)

    resolved_args = tuple(_resolve_arg(a, data_dict) for a in args)
    resolved_kwargs = {k: _resolve_arg(v, data_dict) for k, v in kwargs.items()}

    fig, ax = plt.subplots(figsize=meta["figsize"])
    fn = getattr(ax, method_name)
    fn(*resolved_args, **resolved_kwargs)
    xlabel = meta["xlabel"] or (ref_cols[0] if len(ref_cols) >= 1 else "")
    ylabel = meta["ylabel"] or (ref_cols[1] if len(ref_cols) >= 2 else "")
    return builder.style_matplotlib(fig, ax, title=meta["title"], xlabel=xlabel, ylabel=ylabel)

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
    meta = builder.pop_common_kwargs(kwargs, default_title=f"{method_name}")
    kwargs.pop("figsize", None)
    kwargs.pop("color", None)

    df_cols = set(df.columns)
    ref_cols = _collect_referenced_columns(df_cols, args, kwargs)
    group_by = ref_cols[0] if (agg is not None and len(ref_cols) >= 2) else None
    data_dict = _materialize_compact_dict(df, ref_cols, agg=agg, group_by=group_by, sample_n=sample_n)

    if px_fn is not None:
        fig = px_fn(data_dict, *args, **kwargs)
    else:
        assert go_cls is not None
        resolved_args = tuple(_resolve_arg(a, data_dict) for a in args)
        resolved_kwargs = {k: _resolve_arg(v, data_dict) for k, v in kwargs.items()}
        fig = go_cls(*resolved_args, **resolved_kwargs)
    return builder.style_plotly(fig, title=meta["title"], xlabel=meta["xlabel"], ylabel=meta["ylabel"])

def dispatch_echarts_passthrough(df, series_type: str, *args: Any, **kwargs: Any) -> CadwFigure:
    from cadw.viz.echarts_adapter import _base_option
    builder = BasePlotBuilder()
    sample_n = int(kwargs.pop("sample_n", 5000))
    agg = kwargs.pop("agg", None)
    meta = builder.pop_common_kwargs(kwargs, default_title=f"{series_type}")

    df_cols = set(df.columns)
    ref_cols = _collect_referenced_columns(df_cols, args, kwargs)
    group_by = ref_cols[0] if (agg is not None and len(ref_cols) >= 2) else None
    data_dict = _materialize_compact_dict(df, ref_cols, agg=agg, group_by=group_by, sample_n=sample_n)

    opt = _base_option(builder, title=meta["title"], xlabel=meta["xlabel"], ylabel=meta["ylabel"], legend=True)
    series_cfg: dict[str, Any] = {"type": str(series_type)}
    for k, v in kwargs.items():
        if isinstance(v, str) and v in data_dict:
            series_cfg[k] = data_dict[v]
        else:
            series_cfg[k] = v
    if "data" not in series_cfg and len(ref_cols) >= 2:
        x_col, y_col = ref_cols[0], ref_cols[1]
        opt["xAxis"]["data"] = [str(v) for v in data_dict[x_col]]
        series_cfg["data"] = data_dict[y_col]
    elif "data" not in series_cfg and len(ref_cols) == 1:
        series_cfg["data"] = data_dict[ref_cols[0]]
    opt["series"] = [series_cfg]
    return CadwFigure(backend="echarts", fig=opt)
