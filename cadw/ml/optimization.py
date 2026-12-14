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

class NelderMeadOptimizer:
    """Derivative-free Nelder-Mead simplex optimizer over continuous/discrete param_space."""

    cadw_function = "NelderMeadOptimizer"

    def __init__(
        self,
        param_space: dict[str, tuple[Any, ...]],
        *,
        max_iter: int = 200,
        tol: float = 1e-5,
        maximize: bool = True,
        random_state: int = 42,
        memory_guard: Optional[MemoryGuard] = None,
    ) -> None:
        if not param_space:
            raise ValueError("NelderMeadOptimizer: param_space must be non-empty")
        self.param_space = dict(param_space)
        self.max_iter = int(max_iter)
        self.tol = float(tol)
        self.maximize = bool(maximize)
        self.random_state = int(random_state)
        self.memory_guard = memory_guard
        self.best_params_: Optional[dict[str, Any]] = None
        self.best_score_: Optional[float] = None
        self.history_: list[dict[str, Any]] = []

    def _decode(self, u: np.ndarray) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for j, (name, spec) in enumerate(self.param_space.items()):
            val = float(np.clip(u[j], 0.0, 1.0))
            kind = spec[0]
            if kind == "float":
                lo, hi = float(spec[1]), float(spec[2])
                out[name] = lo + val * (hi - lo)
            elif kind == "int":
                lo, hi = int(spec[1]), int(spec[2])
                out[name] = int(round(lo + val * (hi - lo)))
            elif kind == "categorical":
                choices = list(spec[1])
                idx = min(len(choices) - 1, int(val * len(choices)))
                out[name] = choices[idx]
            else:
                raise ValueError(f"Unsupported spec kind: {kind!r}")
        return out

    def optimize(self, objective_fn: Callable[[dict[str, Any]], float]) -> dict[str, Any]:
        from cadw.ops.optim import minimize_nelder_mead

        d = len(self.param_space)
        if self.memory_guard is not None:
            self.memory_guard.check_state((d + 2) * d * 8 + 1024, name="NelderMeadOptimizer.simplex")
        self.history_ = []
        best_s = float("-inf") if self.maximize else float("inf")
        best_p: dict[str, Any] = self._decode(np.full(d, 0.5))

        def _loss(u: np.ndarray) -> float:
            nonlocal best_s, best_p
            u_c = np.clip(u, 0.0, 1.0)
            p = self._decode(u_c)
            sc = float(objective_fn(p))
            self.history_.append({"iter": len(self.history_), "params": dict(p), "score": sc})
            if (sc > best_s) if self.maximize else (sc < best_s):
                best_s, best_p = sc, dict(p)
            return -sc if self.maximize else sc

        minimize_nelder_mead(_loss, np.full(d, 0.5, dtype=np.float64), max_iter=self.max_iter, tol=self.tol, step=0.2)
        self.best_params_ = best_p
        self.best_score_ = best_s
        return dict(best_p)

class CMAESOptimizer:
    """Covariance Matrix Adaptation Evolution Strategy (Hansen 2006) in pure NumPy."""

    cadw_function = "CMAESOptimizer"

    def __init__(
        self,
        param_space: dict[str, tuple[Any, ...]],
        *,
        n_iter: int = 30,
        population_size: Optional[int] = None,
        sigma0: float = 0.25,
        maximize: bool = True,
        random_state: int = 42,
        memory_guard: Optional[MemoryGuard] = None,
    ) -> None:
        if not param_space:
            raise ValueError("CMAESOptimizer: param_space must be non-empty")
        self.param_space = dict(param_space)
        self.n_iter = int(n_iter)
        self.population_size = population_size
        self.sigma0 = float(sigma0)
        self.maximize = bool(maximize)
        self.random_state = int(random_state)
        self.memory_guard = memory_guard
        self.best_params_: Optional[dict[str, Any]] = None
        self.best_score_: Optional[float] = None
        self.history_: list[dict[str, Any]] = []

    def optimize(self, objective_fn: Callable[[dict[str, Any]], float]) -> dict[str, Any]:
        d = len(self.param_space)
        lam = int(self.population_size) if self.population_size is not None else max(6, 4 + int(3 * np.log(max(2, d))))
        mu = lam // 2
        if self.memory_guard is not None:
            self.memory_guard.check_state((3 * d * d + lam * d) * 8 + 2048, name="CMAESOptimizer.cov")

        weights = np.log(mu + 0.5) - np.log(np.arange(1, mu + 1, dtype=np.float64))
        weights /= np.sum(weights)
        mueff = float(1.0 / np.sum(weights ** 2))

        cc = (4.0 + mueff / d) / (d + 4.0 + 2.0 * mueff / d)
        cs = (mueff + 2.0) / (d + mueff + 5.0)
        c1 = 2.0 / ((d + 1.3) ** 2 + mueff)
        cmu = min(1.0 - c1, 2.0 * (mueff - 2.0 + 1.0 / mueff) / ((d + 2.0) ** 2 + mueff))
        damps = 1.0 + 2.0 * max(0.0, np.sqrt((mueff - 1.0) / (d + 1.0)) - 1.0) + cs
        chiN = np.sqrt(d) * (1.0 - 1.0 / (4.0 * d) + 1.0 / (21.0 * d * d))

        mean = np.full(d, 0.5, dtype=np.float64)
        sigma = self.sigma0
        pc = np.zeros(d, dtype=np.float64)
        ps = np.zeros(d, dtype=np.float64)
        C = np.eye(d, dtype=np.float64)
        B = np.eye(d, dtype=np.float64)
        D_diag = np.ones(d, dtype=np.float64)

        helper = NelderMeadOptimizer(self.param_space, maximize=self.maximize)
        rng = np.random.default_rng(self.random_state)
        self.history_ = []
        best_s = float("-inf") if self.maximize else float("inf")
        best_p: dict[str, Any] = helper._decode(mean)

        for gen in range(self.n_iter):
            arz = rng.normal(size=(lam, d))
            arx = np.clip(mean[None, :] + sigma * (arz @ np.diag(D_diag) @ B.T), 0.0, 1.0)
            losses = np.empty(lam, dtype=np.float64)
            for k in range(lam):
                p = helper._decode(arx[k])
                sc = float(objective_fn(p))
                self.history_.append({"iter": len(self.history_), "params": dict(p), "score": sc})
                if (sc > best_s) if self.maximize else (sc < best_s):
                    best_s, best_p = sc, dict(p)
                losses[k] = -sc if self.maximize else sc

            idx = np.argsort(losses)
            x_sel = arx[idx[:mu]]
            old_mean = mean.copy()
            mean = weights @ x_sel
            y_w = (mean - old_mean) / max(sigma, 1e-12)

            invsqrtC = (B * (1.0 / np.maximum(D_diag, 1e-12))) @ B.T
            ps = (1.0 - cs) * ps + np.sqrt(cs * (2.0 - cs) * mueff) * (invsqrtC @ y_w)
            norm_ps = float(np.linalg.norm(ps))
            hsig = 1.0 if norm_ps / np.sqrt(max(1e-12, 1.0 - (1.0 - cs) ** (2 * (gen + 1)))) / chiN < (1.4 + 2.0 / (d + 1.0)) else 0.0
            pc = (1.0 - cc) * pc + hsig * np.sqrt(cc * (2.0 - cc) * mueff) * y_w

            artmp = (x_sel - old_mean[None, :]) / max(sigma, 1e-12)
            C = (1.0 - c1 - cmu) * C + c1 * (np.outer(pc, pc) + (1.0 - hsig) * cc * (2.0 - cc) * C) + cmu * (artmp.T @ np.diag(weights) @ artmp)
            sigma *= float(np.exp((cs / damps) * (norm_ps / chiN - 1.0)))
            sigma = float(np.clip(sigma, 1e-5, 1.0))

            C = 0.5 * (C + C.T)
            eigvals, B = np.linalg.eigh(C)
            D_diag = np.sqrt(np.maximum(eigvals, 1e-12))

        self.best_params_ = best_p
        self.best_score_ = best_s
        return dict(best_p)

class TPEOptimizer:
    """Tree-structured Parzen Estimator (Bergstra et al. 2011) sequential hyperparameter optimizer."""

    cadw_function = "TPEOptimizer"

    def __init__(
        self,
        param_space: dict[str, tuple[Any, ...]],
        *,
        n_initial: int = 8,
        n_iter: int = 24,
        gamma: float = 0.25,
        n_candidates: int = 64,
        maximize: bool = True,
        random_state: int = 42,
        memory_guard: Optional[MemoryGuard] = None,
    ) -> None:
        if not param_space:
            raise ValueError("TPEOptimizer: param_space must be non-empty")
        self.param_space = dict(param_space)
        self.n_initial = int(n_initial)
        self.n_iter = int(n_iter)
        self.gamma = float(gamma)
        self.n_candidates = int(n_candidates)
        self.maximize = bool(maximize)
        self.random_state = int(random_state)
        self.memory_guard = memory_guard
        self.best_params_: Optional[dict[str, Any]] = None
        self.best_score_: Optional[float] = None
        self.history_: list[dict[str, Any]] = []

    def optimize(self, objective_fn: Callable[[dict[str, Any]], float]) -> dict[str, Any]:
        d = len(self.param_space)
        tot = self.n_initial + self.n_iter
        if self.memory_guard is not None:
            self.memory_guard.check_state((tot + self.n_candidates) * d * 8 + 2048, name="TPEOptimizer.history")

        helper = NelderMeadOptimizer(self.param_space, maximize=self.maximize)
        rng = np.random.default_rng(self.random_state)
        X_obs: list[np.ndarray] = []
        y_obs: list[float] = []
        self.history_ = []
        best_s = float("-inf") if self.maximize else float("inf")
        best_p: dict[str, Any] = helper._decode(np.full(d, 0.5))

        for step in range(tot):
            if step < self.n_initial or len(X_obs) < 4:
                u_cand = rng.uniform(0.0, 1.0, size=d)
            else:
                X_mat = np.vstack(X_obs)
                losses = -np.asarray(y_obs, dtype=np.float64) if self.maximize else np.asarray(y_obs, dtype=np.float64)
                order = np.argsort(losses)
                n_good = max(2, int(np.ceil(self.gamma * len(order))))
                X_good = X_mat[order[:n_good]]
                X_bad = X_mat[order[n_good:]] if len(order) > n_good else X_mat

                bw_g = np.maximum(0.05, 1.06 * np.std(X_good, axis=0) * (len(X_good) ** -0.2))
                bw_b = np.maximum(0.05, 1.06 * np.std(X_bad, axis=0) * (len(X_bad) ** -0.2))

                cands = np.empty((self.n_candidates, d), dtype=np.float64)
                for j in range(d):
                    idx_g = rng.integers(0, len(X_good), size=self.n_candidates)
                    cands[:, j] = np.clip(X_good[idx_g, j] + rng.normal(0.0, bw_g[j], size=self.n_candidates), 0.0, 1.0)

                # Evaluate log(l(x) / g(x)) across independent 1D Parzen KDEs
                log_ratio = np.zeros(self.n_candidates, dtype=np.float64)
                for j in range(d):
                    diff_g = (cands[:, j : j + 1] - X_good[:, j][None, :]) / bw_g[j]
                    l_dens = np.mean(np.exp(-0.5 * diff_g * diff_g) / bw_g[j], axis=1) + 1e-12
                    diff_b = (cands[:, j : j + 1] - X_bad[:, j][None, :]) / bw_b[j]
                    g_dens = np.mean(np.exp(-0.5 * diff_b * diff_b) / bw_b[j], axis=1) + 1e-12
                    log_ratio += np.log(l_dens) - np.log(g_dens)
                u_cand = cands[int(np.argmax(log_ratio))]

            p = helper._decode(u_cand)
            sc = float(objective_fn(p))
            X_obs.append(u_cand)
            y_obs.append(sc)
            self.history_.append({"iter": step, "params": dict(p), "score": sc})
            if (sc > best_s) if self.maximize else (sc < best_s):
                best_s, best_p = sc, dict(p)

        self.best_params_ = best_p
        self.best_score_ = best_s
        return dict(best_p)

class SMACOptimizer:
    """Sequential Model-Based Algorithm Configuration (Hutter et al. 2011) with Random Forest surrogate."""

    cadw_function = "SMACOptimizer"

    def __init__(
        self,
        param_space: dict[str, tuple[Any, ...]],
        *,
        n_initial: int = 8,
        n_iter: int = 20,
        n_trees: int = 12,
        maximize: bool = True,
        random_state: int = 42,
        memory_guard: Optional[MemoryGuard] = None,
    ) -> None:
        if not param_space:
            raise ValueError("SMACOptimizer: param_space must be non-empty")
        self.param_space = dict(param_space)
        self.n_initial = int(n_initial)
        self.n_iter = int(n_iter)
        self.n_trees = int(n_trees)
        self.maximize = bool(maximize)
        self.random_state = int(random_state)
        self.memory_guard = memory_guard
        self.best_params_: Optional[dict[str, Any]] = None
        self.best_score_: Optional[float] = None
        self.history_: list[dict[str, Any]] = []

    @staticmethod
    def _fit_stump_forest(X: np.ndarray, y: np.ndarray, n_trees: int, rng: np.random.Generator) -> list[tuple[int, float, float, float]]:
        n, d = X.shape
        forest: list[tuple[int, float, float, float]] = []
        for _ in range(n_trees):
            boot = rng.integers(0, n, size=n)
            Xb, yb = X[boot], y[boot]
            best_err = float("inf")
            best_split = (0, float(np.median(Xb[:, 0])), float(np.mean(yb)), float(np.mean(yb)))
            feats = rng.choice(d, size=max(1, int(np.sqrt(d))), replace=False)
            for j in feats:
                for thr in np.quantile(Xb[:, j], [0.25, 0.5, 0.75]):
                    m_l = Xb[:, j] <= thr
                    if not np.any(m_l) or np.all(m_l):
                        continue
                    vl, vr = float(np.mean(yb[m_l])), float(np.mean(yb[~m_l]))
                    err = float(np.sum((yb[m_l] - vl) ** 2) + np.sum((yb[~m_l] - vr) ** 2))
                    if err < best_err:
                        best_err = err
                        best_split = (int(j), float(thr), vl, vr)
            forest.append(best_split)
        return forest

    def optimize(self, objective_fn: Callable[[dict[str, Any]], float]) -> dict[str, Any]:
        from cadw.ops.stats import norm_cdf

        d = len(self.param_space)
        tot = self.n_initial + self.n_iter
        if self.memory_guard is not None:
            self.memory_guard.check_state((tot + 128) * d * 8 + self.n_trees * 64 + 2048, name="SMACOptimizer.forest")

        helper = NelderMeadOptimizer(self.param_space, maximize=self.maximize)
        rng = np.random.default_rng(self.random_state)
        X_obs: list[np.ndarray] = []
        y_obs: list[float] = []
        self.history_ = []
        best_s = float("-inf") if self.maximize else float("inf")
        best_p: dict[str, Any] = helper._decode(np.full(d, 0.5))

        for step in range(tot):
            if step < self.n_initial or len(X_obs) < 4:
                u_cand = rng.uniform(0.0, 1.0, size=d)
            else:
                X_mat = np.vstack(X_obs)
                y_arr = np.asarray(y_obs, dtype=np.float64)
                if not self.maximize:
                    y_arr = -y_arr
                forest = self._fit_stump_forest(X_mat, y_arr, self.n_trees, rng)
                cands = rng.uniform(0.0, 1.0, size=(128, d))
                preds = np.empty((128, len(forest)), dtype=np.float64)
                for t_i, (feat_j, thr, vl, vr) in enumerate(forest):
                    preds[:, t_i] = np.where(cands[:, feat_j] <= thr, vl, vr)
                mu = np.mean(preds, axis=1)
                sd = np.maximum(1e-6, np.std(preds, axis=1))
                imp = mu - float(np.max(y_arr)) - 0.01
                z = imp / sd
                pdf = np.exp(-0.5 * z * z) / np.sqrt(2.0 * np.pi)
                cdf_z = np.array([norm_cdf(float(zi)) for zi in z], dtype=np.float64)
                ei = imp * cdf_z + sd * pdf
                u_cand = cands[int(np.argmax(ei))]

            p = helper._decode(u_cand)
            sc = float(objective_fn(p))
            X_obs.append(u_cand)
            y_obs.append(sc)
            self.history_.append({"iter": step, "params": dict(p), "score": sc})
            if (sc > best_s) if self.maximize else (sc < best_s):
                best_s, best_p = sc, dict(p)

        self.best_params_ = best_p
        self.best_score_ = best_s
        return dict(best_p)
