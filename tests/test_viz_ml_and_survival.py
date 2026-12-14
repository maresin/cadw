import numpy as np
import pyarrow as pa

from cadw import CadwDataFrame
from cadw.core.memory_guard import MemoryGuard

def test_ml_diagnostics_and_survival_plots_matplotlib_and_plotly():
    mg = MemoryGuard(max_memory_mb=16.0)
    rng = np.random.default_rng(41)
    n = 3000
    score = rng.uniform(0.0, 1.0, size=n)
    y_true = (rng.uniform(0.0, 1.0, size=n) < score).astype(np.int64)
    y_pred = (score >= 0.5).astype(np.int64)
    cohort = np.array(["treatment", "control"])[rng.integers(0, 2, size=n)]
    duration = rng.exponential(scale=np.where(cohort == "treatment", 18.0, 10.0), size=n)
    event = (rng.uniform(0.0, 1.0, size=n) < 0.75).astype(np.int64)

    df = CadwDataFrame.from_table(
        pa.table({
            "y_true": pa.array(y_true),
            "y_pred": pa.array(y_pred),
            "score": pa.array(score),
            "cohort": pa.array(cohort),
            "duration": pa.array(duration),
            "event": pa.array(event),
        }),
        memory_guard=mg,
    )

    lc_data = {
        "train_sizes": np.array([200, 600, 1500, 3000], dtype=np.float64),
        "train_scores": np.array([[0.95, 0.94], [0.91, 0.90], [0.89, 0.88], [0.87, 0.87]], dtype=np.float64),
        "val_scores": np.array([[0.76, 0.75], [0.81, 0.80], [0.84, 0.83], [0.85, 0.85]], dtype=np.float64),
    }

    for fig_m in (
        df.plot.confusion_matrix("y_true", "y_pred"),
        df.plot.lift_gain("y_true", "score"),
        df.plot.learning_curve(data=lc_data),
        df.plot.kaplan_meier("duration", "event", group_col="cohort"),
    ):
        png = fig_m._repr_png_()
        assert png is not None and png.startswith(b"\x89PNG")

    for fig_p in (
        df.plot.plotly.confusion_matrix("y_true", "y_pred"),
        df.plot.plotly.lift_gain("y_true", "score"),
        df.plot.plotly.learning_curve(data=lc_data),
        df.plot.plotly.kaplan_meier("duration", "event", group_col="cohort"),
    ):
        html = fig_p._repr_html_()
        assert html is not None and "<div" in html
