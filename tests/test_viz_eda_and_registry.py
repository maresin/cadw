import numpy as np
import pyarrow as pa

from cadw import CadwDataFrame
from cadw.core.memory_guard import MemoryGuard
from cadw.viz import BasePlotBuilder, register_plot

def test_eda_plots_and_custom_plot_registry():
    mg = MemoryGuard(max_memory_mb=16.0)
    rng = np.random.default_rng(21)
    n = 15_000
    grp = np.array(["alpha", "beta", "gamma"])[rng.integers(0, 3, size=n)]
    x1 = np.where(grp == "alpha", rng.normal(0.0, 1.0, size=n), rng.normal(3.0, 1.2, size=n))
    x2 = 0.5 * x1 + rng.normal(0.0, 0.8, size=n)
    x3 = rng.uniform(0.0, 10.0, size=n)

    df = CadwDataFrame.from_table(
        pa.table({"grp": pa.array(grp), "x1": pa.array(x1), "x2": pa.array(x2), "x3": pa.array(x3)}),
        memory_guard=mg,
    )

    for fig_m in (
        df.plot.kde("x1", by="grp"),
        df.plot.violin("grp", "x1"),
        df.plot.ecdf("x1", by="grp"),
        df.plot.parallel_coords(["x1", "x2", "x3"], color_col="grp", n_sample=120),
    ):
        png = fig_m._repr_png_()
        assert png is not None and png.startswith(b"\x89PNG")

    for fig_p in (
        df.plot.plotly.kde("x1", by="grp"),
        df.plot.plotly.violin("grp", "x1"),
        df.plot.plotly.ecdf("x1", by="grp"),
        df.plot.plotly.parallel_coords(["x1", "x2", "x3"], color_col="grp", n_sample=120),
    ):
        html = fig_p._repr_html_()
        assert html is not None and "<div" in html

    # Custom extension via register_plot
    def _custom_mpl(dataframe, col: str):
        import matplotlib.pyplot as plt
        b = BasePlotBuilder()
        fig, ax = plt.subplots(figsize=b.theme.figsize)
        ax.plot([0, 1], [0, float(dataframe.count())])
        return b.style_matplotlib(fig, ax, title=f"Custom {col}")

    register_plot("my_custom_metric", matplotlib_fn=_custom_mpl)
    custom_fig = df.plot.my_custom_metric("x1")
    assert custom_fig._repr_png_() is not None
