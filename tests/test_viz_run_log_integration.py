import numpy as np
import pyarrow as pa

from cadw import CadwDataFrame
from cadw.core.memory_guard import MemoryGuard
from cadw.core.run_log import RunLog

def test_training_and_step_run_log_visualization():
    mg = MemoryGuard(max_memory_mb=16.0)
    rng = np.random.default_rng(88)
    n = 400
    x1 = rng.normal(0, 1, n)
    x2 = rng.normal(0, 1, n)
    y = 2.5 * x1 - 1.5 * x2 + rng.normal(0, 0.2, n)

    df = CadwDataFrame.from_table(
        pa.table({"x1": pa.array(x1), "x2": pa.array(x2), "y": pa.array(y)}),
        memory_guard=mg,
    )

    model = df.fit_linear(["x1", "x2"], "y")
    assert hasattr(model, "run_log_")
    assert len(model.run_log_.steps) >= 1

    fig_prof = df.plot.pipeline_profile()
    assert fig_prof._repr_png_() is not None

    rl: RunLog = model.run_log_
    for it in range(1, 11):
        rl.record_iteration(it, loss=1.0 / it, train_score=1.0 - 0.5 / it, val_score=1.0 - 0.6 / it)
    rl.learning_curve = [
        {"train_size": 100.0, "train_score": 0.91, "val_score": 0.78},
        {"train_size": 250.0, "train_score": 0.89, "val_score": 0.84},
        {"train_size": 400.0, "train_score": 0.88, "val_score": 0.87},
    ]

    assert df.plot.learning_curve()._repr_png_() is not None
    assert df.plot.plotly.learning_curve(model)._repr_html_() is not None
    assert df.plot.loss_curve()._repr_png_() is not None
    assert df.plot.plotly.loss_curve(model)._repr_html_() is not None
