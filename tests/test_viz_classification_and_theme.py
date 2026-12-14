import numpy as np
import pyarrow as pa

from cadw import CadwDataFrame
from cadw.core.memory_guard import MemoryGuard
from cadw.viz import CADW_DARK, CADW_LIGHT, get_theme, set_theme
from cadw.viz._aggregate import calibration_agg, roc_pr_agg

def test_viz_theme_classification_curves_and_grouped_box():
    mg = MemoryGuard(max_memory_mb=16.0)
    rng = np.random.default_rng(11)
    n = 20_000
    score = rng.uniform(0.0, 1.0, size=n)
    y_true = (rng.uniform(0.0, 1.0, size=n) < score).astype(np.float64)
    segment = np.array(["enterprise", "smb", "consumer"])[rng.integers(0, 3, size=n)]
    revenue = np.where(segment == "enterprise", 50.0, np.where(segment == "smb", 20.0, 8.0)) + rng.normal(0.0, 3.0, size=n)

    df = CadwDataFrame.from_table(
        pa.table({"segment": pa.array(segment), "revenue": pa.array(revenue), "y": pa.array(y_true), "p": pa.array(score)}),
        memory_guard=mg,
    )

    # 1. Exact streaming metrics: well-calibrated score -> ROC-AUC ~ 0.833, ECE < 0.03
    rp = roc_pr_agg(df, "y", "p", bins=200)
    assert 0.80 < float(rp["roc_auc"]) < 0.87
    assert float(rp["pr_auc"]) > float(rp["pos_rate"])

    cal = calibration_agg(df, "y", "p", bins=10)
    assert float(cal["ece"]) < 0.03

    # 2. Switch to dark theme and render all plots in Matplotlib & Plotly
    try:
        set_theme("dark")
        assert get_theme() == CADW_DARK

        for fig_m in (
            df.plot.roc("y", "p"),
            df.plot.pr("y", "p"),
            df.plot.calibration("y", "p"),
            df.plot.grouped_box("segment", "revenue"),
        ):
            png = fig_m._repr_png_()
            assert png is not None and png.startswith(b"\x89PNG")

        for fig_p in (
            df.plot.plotly.roc("y", "p"),
            df.plot.plotly.pr("y", "p"),
            df.plot.plotly.calibration("y", "p"),
            df.plot.plotly.grouped_box("segment", "revenue"),
        ):
            html = fig_p._repr_html_()
            assert html is not None and "<div" in html
    finally:
        set_theme(CADW_LIGHT)
        assert get_theme() == CADW_LIGHT
