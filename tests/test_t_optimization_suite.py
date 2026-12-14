import numpy as np

from cadw.core.memory_guard import MemoryGuard, measure_peak
from cadw.ml.optimization import (
    CMAESOptimizer,
    NelderMeadOptimizer,
    SMACOptimizer,
    TPEOptimizer,
)

def test_all_t_optimization_optimizers_converge_and_respect_memory():
    mg = MemoryGuard(max_memory_mb=32.0)
    space = {"x": ("float", -2.0, 2.0), "y": ("float", -2.0, 2.0)}

    def _obj(p: dict[str, float]) -> float:
        return -((p["x"] - 0.7) ** 2 + (p["y"] + 0.4) ** 2)

    for opt in (
        NelderMeadOptimizer(space, max_iter=120, maximize=True, memory_guard=mg),
        CMAESOptimizer(space, n_iter=25, maximize=True, memory_guard=mg),
        TPEOptimizer(space, n_initial=12, n_iter=60, maximize=True, memory_guard=mg),
        SMACOptimizer(space, n_initial=12, n_iter=45, maximize=True, memory_guard=mg),
    ):
        res_m = measure_peak(lambda o=opt: o.optimize(_obj))
        best = opt.best_params_
        assert best is not None and opt.best_score_ is not None
        assert opt.best_score_ > -0.15, f"{type(opt).__name__} failed to converge: score={opt.best_score_}"
        assert res_m["total_bytes"] < 8 * 1024 * 1024
