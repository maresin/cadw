import pyarrow as pa

from cadw import CadwDataFrame
from cadw.core.memory_guard import MemoryGuard
from cadw.viz import get_render_mode, set_render_mode, set_theme

def test_multilingual_cyrillic_and_cjk_labels_and_render_mode_switch():
    mg = MemoryGuard(max_memory_mb=16.0)
    df = CadwDataFrame.from_table(
        pa.table({
            "segment": pa.array(["Корпоративный / 企业客户", "Малый бизнес / 中小企业", "Частные / 个人用户"]),
            "revenue": pa.array([150.0, 85.0, 40.0]),
        }),
        memory_guard=mg,
    )

    set_theme("dark")
    set_render_mode("png")
    assert get_render_mode() == "png"

    fig_m = df.plot.bar({"segment": "Сегмент / 客户细分"}, {"revenue": "Выручка / 收入 (\$)"}, agg="sum", title="Анализ / 收入分析")
    png_m = fig_m._repr_png_()
    assert png_m is not None and png_m.startswith(b"\x89PNG")

    fig_e = df.plot.echarts.bar({"segment": "Сегмент / 客户细分"}, {"revenue": "Выручка / 收入 (\$)"}, agg="sum", title="ECharts / 收入分析")
    html_e = fig_e._repr_html_()
    assert html_e is not None and "收入分析" in html_e and "Сегмент" in html_e

    set_render_mode("interactive")
    set_theme("light")
