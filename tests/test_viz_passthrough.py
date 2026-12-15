import numpy as np
import pyarrow as pa
import pytest

from cadw import CadwDataFrame
from cadw.core.memory_guard import MemoryGuard

def test_universal_passthrough_canonical_args_grouping_and_dict_aliases():
    mg = MemoryGuard(max_memory_mb=16.0)
    df = CadwDataFrame.from_table(
        pa.table({
            "region": pa.array(["North", "North", "South", "South"]),
            "channel": pa.array(["Search", "Social", "Search", "Email"]),
            "revenue": pa.array([120.0, 80.0, 150.0, 60.0]),
            "day": pa.array([1.0, 2.0, 3.0, 4.0]),
        }),
        memory_guard=mg,
    )

    # 1. Categorical Matplotlib stem with dict column aliases & CadwPlotTheme
    fig_m = df.plot.stem(x={"channel": "Канал привлечения"}, y={"revenue": "Выручка ($)"}, agg="sum", title="Stem by Channel")
    png = fig_m._repr_png_()
    assert png is not None and png.startswith(b"\x89PNG")

    # 2. Grouped multi-series passthrough (by=...) in Matplotlib & ECharts
    fig_grp_m = df.plot.step(x="channel", y="revenue", by="region", agg="sum", title="Grouped Step")
    assert fig_grp_m._repr_png_() is not None

    fig_grp_e = df.plot.echarts.effectScatter(x={"channel": "Канал"}, y={"revenue": "Выручка"}, by={"region": "Регион"}, agg="sum")
    assert len(fig_grp_e.option["series"]) == 2
    assert fig_grp_e.option["series"][0]["type"] == "effectScatter"
    assert "effectScatter" in (fig_grp_e._repr_html_() or "")

    # 3. Plotly Express hierarchical sunburst with dict column aliases
    fig_p = df.plot.plotly.sunburst(
        path={"region": "Регион", "channel": "Канал"},
        values={"revenue": "Выручка ($)"},
        agg="sum",
        title="Sunburst with Aliases",
    )
    ht = fig_p.data[0].hovertemplate or ""
    assert "Выручка ($)" in ht

    # 4. Unknown method raises clean AttributeError
    with pytest.raises(AttributeError):
        df.plot.non_existent_plot_xyz("day", "revenue")
