import numpy as np
import pyarrow as pa
import pytest

from cadw import CadwDataFrame
from cadw.core.memory_guard import MemoryGuard

def test_structural_shapes_and_passthrough_dispatcher():
    mg = MemoryGuard(max_memory_mb=16.0)
    rng = np.random.default_rng(77)
    n = 600
    src = np.array(["Landing", "Landing", "Signup", "Trial"])[rng.integers(0, 4, size=n)]
    dst = np.array(["Signup", "Bounce", "Trial", "Paid"])[rng.integers(0, 4, size=n)]
    seg = np.array(["Enterprise", "SMB"])[rng.integers(0, 2, size=n)]
    ltv = np.where(seg == "Enterprise", 120.0, 45.0) + rng.normal(0.0, 10.0, size=n)
    orders = np.where(seg == "Enterprise", 14.0, 5.0) + rng.normal(0.0, 1.5, size=n)
    tenure = np.where(seg == "Enterprise", 24.0, 8.0) + rng.normal(0.0, 2.0, size=n)

    df = CadwDataFrame.from_table(
        pa.table({
            "src": pa.array(src),
            "dst": pa.array(dst),
            "seg": pa.array(seg),
            "ltv": pa.array(ltv),
            "orders": pa.array(orders),
            "tenure": pa.array(tenure),
        }),
        memory_guard=mg,
    )

    # 1. Flow graph (Sankey) built automatically from flat transition columns
    fig_sankey_p = df.plot.plotly.sankey(source="src", target="dst", title="User Flow Sankey")
    assert "<div" in (fig_sankey_p._repr_html_() or "")

    fig_sankey_e = df.plot.echarts.sankey(source="src", target="dst", title="ECharts Sankey")
    assert fig_sankey_e.option["series"][0]["type"] == "sankey"
    assert len(fig_sankey_e.option["series"][0]["links"]) > 0

    # 2. Pivot 2D grid (contourf) built automatically from 3 flat columns
    fig_cont = df.plot.contourf(x="ltv", y="orders", z="tenure", bins=10, title="2D Tenure Contour")
    png = fig_cont._repr_png_()
    assert png is not None and png.startswith(b"\x89PNG")

    # 3. Polar Radar profile with dict aliases & group breakdown
    fig_rad_e = df.plot.echarts.radar(columns={"ltv": "LTV ($)", "orders": "Orders", "tenure": "Tenure"}, by="seg")
    assert fig_rad_e.option["series"][0]["type"] == "radar"
    assert len(fig_rad_e.option["radar"]["indicator"]) == 3

    fig_rad_m = df.plot.radar(columns={"ltv": "LTV ($)", "orders": "Orders", "tenure": "Tenure"}, by="seg")
    assert fig_rad_m._repr_png_() is not None

    # 4. Hierarchical tree (treemap) without explicit agg=
    fig_tree_e = df.plot.echarts.treemap(path=["seg", "src"], values="ltv")
    assert fig_tree_e.option["series"][0]["type"] == "treemap"
    assert len(fig_tree_e.option["series"][0]["data"]) == 2

    # 5. Prebuilt manual structure via data=
    fig_pre = df.plot.echarts.gauge(data=[{"value": 78.5, "name": "SLA %"}], title="SLA Gauge")
    assert fig_pre.option["series"][0]["type"] == "gauge"

    with pytest.raises(AttributeError):
        df.plot.non_existent_plot_xyz("ltv", "orders")
