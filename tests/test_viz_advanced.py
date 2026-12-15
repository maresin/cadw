import numpy as np
import pyarrow as pa

from cadw import CadwDataFrame
from cadw.core.memory_guard import MemoryGuard

def test_joint_missing_cohort_and_qq_plots_across_all_backends():
    mg = MemoryGuard(max_memory_mb=16.0)
    rng = np.random.default_rng(99)
    n = 500
    x = rng.normal(50.0, 10.0, size=n)
    y = 1.8 * x + rng.normal(0.0, 5.0, size=n)
    y_with_nulls = [None if i % 10 == 0 else float(v) for i, v in enumerate(y)]
    cohort = np.array(["2026-Q1", "2026-Q2", "2026-Q3"])[rng.integers(0, 3, size=n)]
    period = rng.integers(0, 4, size=n)

    df = CadwDataFrame.from_table(
        pa.table({
            "x": pa.array(x),
            "y": pa.array(y_with_nulls, type=pa.float64()),
            "cohort": pa.array(cohort),
            "period": pa.array(period),
        }),
        memory_guard=mg,
    )

    # 1. Joint plot
    assert df.plot.joint_plot({"x": "X Metric"}, {"y": "Y Metric"})._repr_png_() is not None
    assert df.plot.plotly.joint_plot("x", "y")._repr_html_() is not None
    assert df.plot.echarts.joint_plot("x", "y")._repr_html_() is not None

    # 2. Missing matrix
    assert df.plot.missing_matrix(["x", "y"])._repr_png_() is not None
    assert df.plot.plotly.missing_matrix(["x", "y"])._repr_html_() is not None
    assert df.plot.echarts.missing_matrix(["x", "y"])._repr_html_() is not None

    # 3. Cohort heatmap
    assert df.plot.cohort_heatmap("cohort", "period", "x", agg="mean")._repr_png_() is not None
    assert df.plot.plotly.cohort_heatmap("cohort", "period", "x", agg="mean")._repr_html_() is not None
    assert df.plot.echarts.cohort_heatmap("cohort", "period", "x", agg="mean")._repr_html_() is not None

    # 4. Q-Q plot
    assert df.plot.qq_plot({"x": "Normal Feature"})._repr_png_() is not None
    assert df.plot.plotly.qq_plot("x")._repr_html_() is not None
    assert df.plot.echarts.qq_plot("x")._repr_html_() is not None
