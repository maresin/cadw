import numpy as np
import pyarrow as pa

from cadw import CadwDataFrame
from cadw.core.memory_guard import MemoryGuard
from cadw.ml.opt_step import OptimizationStep
from cadw.ml.linear import LinearRegressor
from cadw.pipeline import Pipeline

def test_universal_optimization_step_pipeline_and_embedded_estimator():
    mg = MemoryGuard(max_memory_mb=32.0)
    tbl = pa.table({
        "region": pa.array(["north", "north", "south", "south"]),
        "x1": pa.array([1.0, 2.0, 3.0, 4.0], type=pa.float64()),
        "expected_return": pa.array([4.0, 3.0, 5.0, 2.0], type=pa.float64()),
        "resource_a": pa.array([2.0, 1.0, 3.0, 1.0], type=pa.float64()),
        "resource_b": pa.array([1.0, 2.0, 1.0, 2.0], type=pa.float64()),
        "variance": pa.array([1.0, 0.5, 2.0, 0.2], type=pa.float64()),
        "cap": pa.array([2.0, 2.0, 2.0, 2.0], type=pa.float64()),
    })
    df = CadwDataFrame.from_table(tbl, memory_guard=mg)

    # 1. Final Model stage inside Pipeline via pipe.add_step(...) and pipe.solve(df)
    step_lp = OptimizationStep(
        objective_col="expected_return",
        sense="maximize",
        constraints=[
            ("resource_a", "<=", 6.0),
            ("resource_b", "<=", 5.0),
            ([1.0, 1.0, 1.0, 1.0], ">=", 2.0),
        ],
        group_constraints=[
            {"group_col": "region", "value_col": "resource_a", "op": "<=", "rhs": {"north": 3.0, "south": 4.0}},
        ],
        lower=0.0,
        upper="cap",
        solver="lp",
        output_col="x_lp",
    )
    pipe_lp = Pipeline(memory_guard=mg)
    pipe_lp.add_step("opt_lp", step_lp)
    out_lp = pipe_lp.fit(df).solve(df)
    x_lp = out_lp["x_lp"].to_numpy()
    assert np.all(x_lp >= -1e-9) and np.all(x_lp <= 2.0 + 1e-9)
    assert float(np.dot([2.0, 1.0, 3.0, 1.0], x_lp)) <= 6.0 + 1e-6
    assert float(np.dot([1.0, 2.0, 1.0, 2.0], x_lp)) <= 5.0 + 1e-6
    assert step_lp.last_objective_ is not None and step_lp.last_objective_ > 10.0

    # 2. Embedded predictor estimator inside OptimizationStep (sklearn meta-estimator style) + QP
    base_est = LinearRegressor(["x1"], "expected_return")
    opt_with_est = OptimizationStep(
        objective_col="y_pred",
        estimator=base_est,
        sense="maximize",
        quad_diag_col="variance",
        constraints=[
            ([1.0, 1.0, 1.0, 1.0], "==", 3.0),
            ("resource_a", "<=", 5.5),
        ],
        lower=0.0,
        upper=1.5,
        solver="qp",
        output_col="x_qp",
    )
    opt_with_est.fit(df, target="expected_return")
    opt_rt = OptimizationStep.from_dict(opt_with_est.to_dict())
    out_qp = opt_rt.solve(df)
    x_qp = out_qp["x_qp"].to_numpy()
    assert abs(float(np.sum(x_qp)) - 3.0) < 1e-4
    assert float(np.dot([2.0, 1.0, 3.0, 1.0], x_qp)) <= 5.5 + 1e-4
