import numpy as np
import pyarrow as pa

from cadw import CadwDataFrame
from cadw.core.memory_guard import MemoryGuard

def test_business_and_timeseries_plots_matplotlib_and_plotly():
    mg = MemoryGuard(max_memory_mb=16.0)
    rng = np.random.default_rng(31)
    n = 4000
    t = np.arange(n, dtype=np.float64)
    y_true = 10.0 + 3.0 * np.sin(t / 40.0) + rng.normal(0.0, 0.5, size=n)
    y_pred = 10.0 + 3.0 * np.sin(t / 40.0)
    lo = y_pred - 1.0
    hi = y_pred + 1.0

    stages = np.array(["visit", "signup", "trial", "paid"])[rng.choice(4, p=[0.5, 0.25, 0.15, 0.10], size=n)]
    factors = np.array(["base_sales", "upsell", "churn", "discounts"])[rng.integers(0, 4, size=n)]
    delta = np.where(factors == "churn", -2.5, np.where(factors == "discounts", -1.2, 4.0))

    df = CadwDataFrame.from_table(
        pa.table({
            "t": pa.array(t),
            "y_true": pa.array(y_true),
            "y_pred": pa.array(y_pred),
            "lo": pa.array(lo),
            "hi": pa.array(hi),
            "stage": pa.array(stages),
            "factor": pa.array(factors),
            "delta": pa.array(delta),
        }),
        memory_guard=mg,
    )

    for fig_m in (
        df.plot.waterfall("factor", "delta", agg="sum"),
        df.plot.funnel("stage", stages=["visit", "signup", "trial", "paid"]),
        df.plot.pareto("factor", "delta", agg="sum"),
        df.plot.forecast("t", actual_col="y_true", pred_col="y_pred", lower_col="lo", upper_col="hi", max_points=300),
        df.plot.acf_pacf("y_true", nlags=20),
    ):
        png = fig_m._repr_png_()
        assert png is not None and png.startswith(b"\x89PNG")

    for fig_p in (
        df.plot.plotly.waterfall("factor", "delta", agg="sum"),
        df.plot.plotly.funnel("stage", stages=["visit", "signup", "trial", "paid"]),
        df.plot.plotly.pareto("factor", "delta", agg="sum"),
        df.plot.plotly.forecast("t", actual_col="y_true", pred_col="y_pred", lower_col="lo", upper_col="hi", max_points=300),
        df.plot.plotly.acf_pacf("y_true", nlags=20),
    ):
        html = fig_p._repr_html_()
        assert html is not None and "<div" in html
