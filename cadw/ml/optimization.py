"""Out-of-core tabular mathematical optimization (LP / MILP / Knapsack) & Bayesian HPO.

Uses SciPy's C++ HiGHS solver (`scipy.optimize.milp` / `linprog`) on compact
streaming-collected vectors under strict MemoryGuard state checks, and provides
a surrogate-guided `BayesianOptimizer` for black-box / HPO search.
"""
from __future__ import annotations

from typing import Any, Callable, Optional, Sequence, cast

import numpy as np
import pyarrow as pa
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csc_matrix

from cadw.core.memory_guard import MemoryGuard
from cadw.dataset import Dataset

class TableOptimizer:
    """Solve large-scale tabular LP / MILP / Knapsack allocation problems via HiGHS."""

    def __init__(
        self,
        objective_col: str,
        *,
        sense: str = "maximize",
        constraints: Optional[Sequence[tuple[str, str, float]]] = None,
        group_col: Optional[str] = None,
        group_max: Optional[dict[Any, float] | float] = None,
        integrality: str = "binary",
        lb: float | str = 0.0,
        ub: float | str = 1.0,
        output_col: str = "decision",
        time_limit: Optional[float] = 30.0,
    ) -> None:
        if sense not in ("maximize", "minimize"):
            raise ValueError(f"TableOptimizer: sense must be 'maximize' or 'minimize'; got {sense!r}")
        if integrality not in ("continuous", "binary", "integer"):
            raise ValueError(f"TableOptimizer: integrality must be 'continuous' | 'binary' | 'integer'; got {integrality!r}")
        self.objective_col = str(objective_col)
        self.sense = sense
        self.constraints = list(constraints) if constraints is not None else []
        self.group_col = group_col
        self.group_max = group_max
        self.integrality = integrality
        self.lb = lb
        self.ub = ub
        self.output_col = str(output_col)
        self.time_limit = time_limit
        self.result_: dict[str, Any] = {}

    def solve(self, df, *, memory_guard: Optional[MemoryGuard] = None):
        """Stream compact vectors from `df`, solve LP/MILP via HiGHS, and stream `decision` column."""
        from cadw import CadwDataFrame

        mg = memory_guard if memory_guard is not None else getattr(df, "_memory_guard", None)
        if mg is None:
            mg = MemoryGuard(max_memory_mb=64)

        n = int(df.count())
        if n == 0:
            raise ValueError("TableOptimizer: empty DataFrame")

        m_cons = len(self.constraints)
        # Check memory needed for objective, bounds, constraint columns, and HiGHS workspace
        est_bytes = n * (3 + m_cons + (1 if self.group_col else 0)) * 8 * 4 + 131_072
        mg.check_state(est_bytes, name="table_optimizer.vectors")

        c_vec = np.empty(n, dtype=np.float64)
        lb_vec = np.empty(n, dtype=np.float64)
        ub_vec = np.empty(n, dtype=np.float64)
        a_cols = [np.empty(n, dtype=np.float64) for _ in range(m_cons)]
        groups: list[Any] = []

        offset = 0
        for b in df._iter_filtered_batches():
            nb = b.num_rows
            if nb == 0:
                continue
            mg.check_batch(b, name="table_optimizer.collect", extra_factor=2.0)
            c_vec[offset : offset + nb] = b.column(self.objective_col).to_numpy(zero_copy_only=False)
            if isinstance(self.lb, str):
                lb_vec[offset : offset + nb] = b.column(self.lb).to_numpy(zero_copy_only=False)
            else:
                lb_vec[offset : offset + nb] = float(self.lb)
            if isinstance(self.ub, str):
                ub_vec[offset : offset + nb] = b.column(self.ub).to_numpy(zero_copy_only=False)
            else:
                ub_vec[offset : offset + nb] = float(self.ub)
            for j, (col_n, _, _) in enumerate(self.constraints):
                a_cols[j][offset : offset + nb] = b.column(col_n).to_numpy(zero_copy_only=False)
            if self.group_col is not None:
                groups.extend(b.column(self.group_col).to_pylist())
            offset += nb

        if self.integrality == "binary":
            lb_vec = np.maximum(lb_vec, 0.0)
            ub_vec = np.minimum(ub_vec, 1.0)
            integ_arr = np.ones(n, dtype=np.uint8)
        elif self.integrality == "integer":
            integ_arr = np.ones(n, dtype=np.uint8)
        else:
            integ_arr = np.zeros(n, dtype=np.uint8)

        c_opt = -c_vec if self.sense == "maximize" else c_vec

        rows_idx: list[np.ndarray] = []
        cols_idx: list[np.ndarray] = []
        vals_list: list[np.ndarray] = []
        con_lb: list[float] = []
        con_ub: list[float] = []
        row_cursor = 0

        for j, (_, op, rhs) in enumerate(self.constraints):
            rows_idx.append(np.full(n, row_cursor, dtype=np.int64))
            cols_idx.append(np.arange(n, dtype=np.int64))
            vals_list.append(a_cols[j])
            if op in ("<=", "<"):
                con_lb.append(-np.inf)
                con_ub.append(float(rhs))
            elif op in (">=", ">"):
                con_lb.append(float(rhs))
                con_ub.append(np.inf)
            elif op in ("==", "="):
                con_lb.append(float(rhs))
                con_ub.append(float(rhs))
            else:
                raise ValueError(f"TableOptimizer: unsupported operator {op!r}")
            row_cursor += 1

        if self.group_col is not None and self.group_max is not None:
            by_grp: dict[Any, list[int]] = {}
            for idx, gv in enumerate(groups):
                by_grp.setdefault(gv, []).append(idx)
            for gv, idxs in by_grp.items():
                limit = (
                    float(self.group_max[gv])
                    if isinstance(self.group_max, dict)
                    else float(self.group_max)
                )
                if isinstance(self.group_max, dict) and gv not in self.group_max:
                    continue
                arr_i = np.asarray(idxs, dtype=np.int64)
                rows_idx.append(np.full(len(arr_i), row_cursor, dtype=np.int64))
                cols_idx.append(arr_i)
                vals_list.append(np.ones(len(arr_i), dtype=np.float64))
                con_lb.append(-np.inf)
                con_ub.append(limit)
                row_cursor += 1

        lin_cons = None
        if row_cursor > 0:
            A_mat = csc_matrix(
                (np.concatenate(vals_list), (np.concatenate(rows_idx), np.concatenate(cols_idx))),
                shape=(row_cursor, n),
            )
            lin_cons = LinearConstraint(A_mat, lb=cast(Any, np.asarray(con_lb)), ub=cast(Any, np.asarray(con_ub)))

        opts: dict[str, Any] = {}
        if self.time_limit is not None:
            opts["time_limit"] = float(self.time_limit)

        res = milp(
            c=c_opt,
            integrality=integ_arr,
            bounds=Bounds(cast(Any, lb_vec), cast(Any, ub_vec)),
            constraints=lin_cons,
            options=opts,
        )
        if res.x is None:
            raise RuntimeError(f"TableOptimizer: solver failed with status={res.status} ({res.message})")

        sol = np.asarray(res.x, dtype=np.float64)
        if self.integrality in ("binary", "integer"):
            sol = np.rint(sol)

        obj_val = float(np.dot(c_vec, sol))
        self.result_ = {
            "status": int(res.status),
            "success": bool(res.success),
            "message": str(res.message),
            "objective_value": obj_val,
            "n_selected": int(np.sum(sol > 0.5)) if self.integrality == "binary" else int(n),
        }

        out_schema = pa.schema([*list(df._dataset.schema), pa.field(self.output_col, pa.float64())])

        def _iter_out():
            pos = 0
            for b in df._iter_filtered_batches():
                nb = b.num_rows
                if nb == 0:
                    continue
                mg.check_batch(b, name="table_optimizer.emit", extra_factor=1.5)
                arrays = [b.column(col) for col in df._columns]
                arrays.append(pa.array(sol[pos : pos + nb], type=pa.float64()))
                pos += nb
                yield pa.RecordBatch.from_arrays(arrays, schema=out_schema)

        ds = Dataset.from_batches(out_schema, _iter_out(), df._new_dataset_dir())
        return CadwDataFrame(ds, memory_guard=mg, spill_dir=getattr(df, "_spill_dir", None))

class BayesianOptimizer:
    """Surrogate-guided Bayesian / Expected-Improvement black-box & HPO optimizer."""

    def __init__(
        self,
        param_space: dict[str, tuple[float, float] | Sequence[Any]],
        *,
        n_initial: int = 5,
        n_iter: int = 15,
        maximize: bool = True,
        random_state: int = 42,
    ) -> None:
        if not param_space:
            raise ValueError("BayesianOptimizer: param_space must be non-empty")
        self.param_space = dict(param_space)
        self.n_initial = max(2, int(n_initial))
        self.n_iter = max(1, int(n_iter))
        self.maximize = bool(maximize)
        self.random_state = int(random_state)
        self.history_: list[dict[str, Any]] = []
        self.best_params_: dict[str, Any] = {}
        self.best_score_: float = float("-inf") if maximize else float("inf")

    def _sample_random(self, rng: np.random.Generator) -> dict[str, Any]:
        cand: dict[str, Any] = {}
        for k, spec in self.param_space.items():
            if isinstance(spec, tuple) and len(spec) == 2 and all(isinstance(v, (int, float)) for v in spec):
                lo, hi = spec
                if isinstance(lo, int) and isinstance(hi, int):
                    cand[k] = int(rng.integers(lo, hi + 1))
                else:
                    cand[k] = float(rng.uniform(float(lo), float(hi)))
            else:
                choices = list(spec)
                cand[k] = choices[int(rng.integers(0, len(choices)))]
        return cand

    def _encode(self, params: dict[str, Any]) -> np.ndarray:
        vec: list[float] = []
        for k, spec in self.param_space.items():
            val = params[k]
            if isinstance(spec, tuple) and len(spec) == 2 and all(isinstance(v, (int, float)) for v in spec):
                lo, hi = float(spec[0]), float(spec[1])
                span = (hi - lo) if hi > lo else 1.0
                vec.append((float(val) - lo) / span)
            else:
                choices = list(spec)
                idx = choices.index(val) if val in choices else 0
                vec.append(float(idx) / max(1, len(choices) - 1))
        return np.asarray(vec, dtype=np.float64)

    def optimize(self, objective_fn: Callable[[dict[str, Any]], float]) -> dict[str, Any]:
        """Run sequential surrogate-guided optimization and return best parameters."""
        from cadw.ops.stats import norm_cdf

        rng = np.random.default_rng(self.random_state)
        X_obs: list[np.ndarray] = []
        y_obs: list[float] = []
        self.history_ = []

        total_evals = self.n_initial + self.n_iter
        for step in range(total_evals):
            if step < self.n_initial or len(X_obs) < 3:
                cand = self._sample_random(rng)
            else:
                X_mat = np.vstack(X_obs)
                y_arr = np.asarray(y_obs, dtype=np.float64)
                if not self.maximize:
                    y_arr = -y_arr
                y_mu, y_sd = float(np.mean(y_arr)), float(np.std(y_arr))
                y_norm = (y_arr - y_mu) / (y_sd if y_sd > 1e-12 else 1.0)

                # Fit RBF Gaussian-Process surrogate with ridge regularization
                K = np.exp(-0.5 * np.maximum(0.0, np.sum(X_mat * X_mat, axis=1, keepdims=True) + np.sum(X_mat * X_mat, axis=1)[None, :] - 2.0 * (X_mat @ X_mat.T)) / 0.25) + 1e-4 * np.eye(len(X_mat))
                alpha_w = np.linalg.solve(K, y_norm)

                pool = [self._sample_random(rng) for _ in range(128)]
                X_pool = np.vstack([self._encode(p) for p in pool])
                K_star = np.exp(-0.5 * np.maximum(0.0, np.sum(X_pool * X_pool, axis=1, keepdims=True) + np.sum(X_mat * X_mat, axis=1)[None, :] - 2.0 * (X_pool @ X_mat.T)) / 0.25)
                mu_pred = K_star @ alpha_w
                v = np.linalg.solve(K, K_star.T)
                var_pred = np.maximum(1e-6, 1.0 - np.sum(K_star * v.T, axis=1))
                sd_pred = np.sqrt(var_pred)

                best_y = float(np.max(y_norm))
                imp = mu_pred - best_y - 0.01
                z = imp / sd_pred
                pdf = np.exp(-0.5 * z * z) / np.sqrt(2.0 * np.pi)
                cdf_z = np.array([norm_cdf(float(zi)) for zi in z], dtype=np.float64)
                ei = imp * cdf_z + sd_pred * pdf
                cand = pool[int(np.argmax(ei))]

            score = float(objective_fn(cand))
            X_obs.append(self._encode(cand))
            y_obs.append(score)
            self.history_.append({"iter": step, "params": dict(cand), "score": score})

            is_better = (score > self.best_score_) if self.maximize else (score < self.best_score_)
            if is_better:
                self.best_score_ = score
                self.best_params_ = dict(cand)

        return dict(self.best_params_)
