import tempfile
from pathlib import Path

import numpy as np
import pyarrow as pa

from cadw import CadwDataFrame
from cadw.core.memory_guard import MemoryGuard

def test_echarts_backend_renders_all_plot_types():
    mg = MemoryGuard(max_memory_mb=16.0)
    rng = np.random.default_rng(55)
    n = 2000
    t = np.arange(n, dtype=np.float64)
    cat = np.array(["Enterprise", "SMB", "Consumer"])[rng.integers(0, 3, size=n)]
    x = rng.normal(10.0, 2.5, size=n)
    y = 2.0 * x + rng.normal(0.0, 1.0, size=n)
    score = np.clip(1.0 / (1.0 + np.exp(-(x - 10.0))), 0.01, 0.99)
    y_true = (rng.uniform(0.0, 1.0, size=n) < score).astype(np.int64)
    y_pred = (score >= 0.5).astype(np.int64)
    dur = rng.exponential(12.0, size=n)
    ev = (rng.uniform(0.0, 1.0, size=n) < 0.7).astype(np.int64)

    df = CadwDataFrame.from_table(
        pa.table({
            "t": pa.array(t),
            "cat": pa.array(cat),
            "x": pa.array(x),
            "y": pa.array(y),
            "lo": pa.array(y - 1.5),
            "hi": pa.array(y + 1.5),
            "score": pa.array(score),
            "y_true": pa.array(y_true),
            "y_pred": pa.array(y_pred),
            "dur": pa.array(dur),
            "ev": pa.array(ev),
        }),
        memory_guard=mg,
    )

    figs = [
        df.plot.echarts.hist("x"),
        df.plot.echarts.bar("cat", "x", agg="mean"),
        df.plot.echarts.line("t", "x", max_points=200),
        df.plot.echarts.scatter("x", "y", n=300),
        df.plot.echarts.grouped_box("cat", "x"),
        df.plot.echarts.kde("x", by="cat"),
        df.plot.echarts.ecdf("x", by="cat"),
        df.plot.echarts.corr(["x", "y"]),
        df.plot.echarts.waterfall("cat", "x", agg="sum"),
        df.plot.echarts.funnel("cat"),
        df.plot.echarts.pareto("cat", "x", agg="sum"),
        df.plot.echarts.forecast("t", actual_col="y", pred_col="y", lower_col="lo", upper_col="hi", max_points=200),
        df.plot.echarts.residuals("y", "x", n_sample=300),
        df.plot.echarts.roc("y_true", "score"),
        df.plot.echarts.pr("y_true", "score"),
        df.plot.echarts.calibration("y_true", "score"),
        df.plot.echarts.confusion_matrix("y_true", "y_pred"),
        df.plot.echarts.kaplan_meier("dur", "ev", group_col="cat"),
    ]

    for f in figs:
        assert isinstance(f.option, dict) and "series" in f.option
        html = f._repr_html_()
        assert html is not None and "echarts.init" in html

    tmp = Path(tempfile.mkdtemp(prefix="cadw_ec_"))
    html_p = figs[0].save(tmp / "chart.html")
    json_p = figs[0].save(tmp / "chart.json")
    assert html_p.exists() and html_p.stat().st_size > 200
    assert json_p.exists() and json_p.stat().st_size > 50
