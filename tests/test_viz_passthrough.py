import numpy as np
import pyarrow as pa
import pytest

from cadw import CadwDataFrame
from cadw.core.memory_guard import MemoryGuard

def test_universal_passthrough_to_native_library_methods():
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

    # 1. Native Matplotlib Axes method not explicitly wrapped (e.g., stem)
    fig_m = df.plot.stem("day", "revenue", title="Stem Revenue")
    png = fig_m._repr_png_()
    assert png is not None and png.startswith(b"\x89PNG")

    # 2. Native Plotly Express hierarchical methods (sunburst, treemap)
    fig_p1 = df.plot.plotly.sunburst(path=["region", "channel"], values="revenue", title="Sunburst")
    assert "<div" in (fig_p1._repr_html_() or "")

    fig_p2 = df.plot.plotly.treemap(path=["region", "channel"], values="revenue", title="Treemap")
    assert "<div" in (fig_p2._repr_html_() or "")

    # 3. Native ECharts series type not explicitly wrapped (e.g., pictorialBar / effectScatter)
    fig_e = df.plot.echarts.effectScatter("channel", "revenue", agg="sum", title="Effect Scatter")
    assert fig_e.option["series"][0]["type"] == "effectScatter"
    assert "svg" in (fig_e._repr_html_() or "")

    # 4. Unknown method raises clean AttributeError
    with pytest.raises(AttributeError):
        df.plot.non_existent_plot_xyz("day", "revenue")
