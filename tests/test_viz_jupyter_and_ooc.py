import tempfile
from pathlib import Path

import numpy as np
import pyarrow as pa

from cadw import CadwDataFrame
from cadw.core.memory_guard import MemoryGuard, measure_peak_traced
from cadw.dataset import Dataset
from cadw.ops.resample import lttb_downsample

def test_lttb_downsample_preserves_peaks_and_endpoints():
    x = np.arange(10_000, dtype=np.float64)
    y = np.sin(x / 100.0)
    y[3333] = 25.0   # sharp positive spike
    y[7777] = -25.0  # sharp negative spike
    xd, yd = lttb_downsample(x, y, max_points=300)
    assert xd.size == 300 and yd.size == 300
    assert xd[0] == 0.0 and xd[-1] == 9999.0
    assert float(np.max(yd)) == 25.0
    assert float(np.min(yd)) == -25.0

def test_ooc_bar_corr_residuals_and_jupyter_reprs():
    mg = MemoryGuard(max_memory_mb=16.0)
    rng = np.random.default_rng(7)
    n = 100_000
    cats = np.array(["A", "B", "C", "D"])[rng.integers(0, 4, size=n)]
    x1 = rng.normal(0.0, 1.0, size=n)
    x2 = 0.8 * x1 + rng.normal(0.0, 0.6, size=n)
    y_true = 2.5 * x1 - 1.0 * x2 + rng.normal(0.0, 0.2, size=n)
    y_pred = 2.5 * x1 - 1.0 * x2

    tbl = pa.table({
        "cat": pa.array(cats),
        "x1": pa.array(x1),
        "x2": pa.array(x2),
        "y_true": pa.array(y_true),
        "y_pred": pa.array(y_pred),
    })
    ds = Dataset.from_batches(tbl.schema, tbl.to_batches(max_chunksize=5000), tempfile.mkdtemp(prefix="cadw_viz_ooc_"))
    df = CadwDataFrame(ds, memory_guard=mg)

    # 1. Matplotlib bar, corr, residuals -> CadwFigure with _repr_png_ & tuple unpacking
    from cadw.viz._aggregate import corr_matrix
    peak = measure_peak_traced(lambda: corr_matrix(df, ["x1", "x2", "y_true"]))
    assert peak["peak_bytes"] < 8 * 1024 * 1024

    f_bar = df.plot.bar("cat", "y_true", agg="mean")
    png_bytes = f_bar._repr_png_()
    assert png_bytes is not None and png_bytes.startswith(b"\x89PNG")
    fig_m, ax_m = f_bar
    assert fig_m is not None and ax_m is not None

    f_res = df.plot.residuals("y_true", "y_pred", n_sample=1000)
    assert f_res._repr_png_() is not None

    # 2. Plotly bar, corr, residuals -> CadwFigure with _repr_html_ & save
    p_bar = df.plot.plotly.bar("cat", "y_true", agg="sum")
    assert not hasattr(p_bar, "_ipython_display_")
    html_str = p_bar._repr_html_()
    assert html_str is not None and "<div" in html_str

    p_corr = df.plot.plotly.corr(["x1", "x2", "y_true"])
    assert p_corr._repr_html_() is not None

    p_res = df.plot.plotly.residuals("y_true", "y_pred", n_sample=1000)
    out_html = Path(tempfile.mkdtemp(prefix="cadw_viz_out_")) / "res.html"
    p_res.save(out_html)
    assert out_html.exists() and out_html.stat().st_size > 100

def test_line_plot_applies_lttb_downsampling_end_to_end():
    n = 5000
    t = np.arange(n, dtype=np.float64)
    v = np.cos(t / 50.0)
    v[1234] = 42.0
    df = CadwDataFrame.from_table(pa.table({"t": pa.array(t), "v": pa.array(v)}))
    fig_p = df.plot.plotly.line("t", "v", agg="mean", max_points=250)
    assert len(fig_p.data[0].x) == 250
    assert float(np.max(fig_p.data[0].y)) == 42.0
