"""Tabular optimization models (LinearOptimizer, QuadraticOptimizer, MILPOptimizer) inheriting from Model."""
from __future__ import annotations

from typing import Any, Optional, Sequence

import numpy as np
import pyarrow as pa

from cadw.core.memory_guard import MemoryGuard
from cadw.steps.base import Model

class TabularOptimizer(Model):
    """Base declarative tabular optimization Model over DataFrame columns or an embedded estimator."""

    cadw_function = "TabularOptimizer"
    is_barrier = True
    _default_solver: str = "auto"

    def __init__(
        self,
        *,
        objective_col: str = "y_pred",
        estimator: Optional[Any] = None,
        sense: str = "maximize",
        quad_diag_col: Optional[str] = None,
        quad_matrix: Optional[np.ndarray | list[list[float]]] = None,
        constraints: Optional[Sequence[tuple[str | Sequence[float] | np.ndarray, str, float]]] = None,
        group_constraints: Optional[Sequence[dict[str, Any]]] = None,
        group_col: Optional[str] = None,
        group_max: Optional[dict[Any, float] | float] = None,
        lower: float | str | Sequence[float] = 0.0,
        upper: float | str | Sequence[float] = np.inf,
        integrality: str | bool = "continuous",
        solver: Optional[str] = None,
        time_limit: Optional[float] = 30.0,
        output_col: str = "decision",
    ) -> None:
        if sense not in ("maximize", "minimize"):
            raise ValueError(f"{type(self).__name__}: sense must be 'maximize' or 'minimize'; got {sense!r}")
        chosen_solver = self._default_solver if solver is None else str(solver)
        if chosen_solver not in ("auto", "lp", "qp", "milp"):
            raise ValueError(f"{type(self).__name__}: solver must be 'auto', 'lp', 'qp', or 'milp'; got {chosen_solver!r}")
        self.objective_col = str(objective_col)
        self.estimator = estimator
        self.sense = str(sense)
        self.quad_diag_col = str(quad_diag_col) if quad_diag_col is not None else None
        self.quad_matrix = np.asarray(quad_matrix, dtype=np.float64) if quad_matrix is not None else None
        self.constraints = list(constraints) if constraints is not None else []
        self.group_constraints = list(group_constraints) if group_constraints is not None else []
        self.group_col = str(group_col) if group_col is not None else None
        self.group_max = group_max
        self.lower = lower
        self.upper = upper
        self.integrality = integrality
        self.solver = chosen_solver
        self.time_limit = time_limit
        self.output_col = str(output_col)
        self.requires_target = self.estimator is not None

        self.last_objective_: Optional[float] = None
        self.last_status_: Optional[str] = None

    def estimate_state_bytes(self, dc=None) -> int:
        n_est = int(getattr(dc, "num_rows", 1000) or 1000)
        n_con = len(self.constraints) + len(self.group_constraints) * 4 + 4
        return int(n_est * n_con * 8 + 4096)

    def state_bytes(self) -> int:
        if self.estimator is not None and hasattr(self.estimator, "state_bytes"):
            return int(self.estimator.state_bytes()) + 1024
        return 1024

    def fit(self, df, target=None, *, memory_guard=None):
        if self.estimator is not None:
            self.estimator.fit(df, target=target)
        return self

    def _collect_columns(self, df, mg: MemoryGuard) -> tuple[int, dict[str, list[Any]]]:
        needed_cols: list[str] = [self.objective_col]
        if self.quad_diag_col is not None:
            needed_cols.append(self.quad_diag_col)
        if isinstance(self.lower, str):
            needed_cols.append(self.lower)
        if isinstance(self.upper, str):
            needed_cols.append(self.upper)
        if isinstance(self.integrality, str) and self.integrality not in ("continuous", "binary", "integer"):
            needed_cols.append(self.integrality)
        for lhs, _, _ in self.constraints:
            if isinstance(lhs, str):
                needed_cols.append(lhs)
        if self.group_col is not None:
            needed_cols.append(self.group_col)
        for gc_spec in self.group_constraints:
            needed_cols.append(str(gc_spec["group_col"]))
            if gc_spec.get("value_col") is not None:
                needed_cols.append(str(gc_spec["value_col"]))

        unique_cols = list(dict.fromkeys(needed_cols))
        col_buffers: dict[str, list[Any]] = {c: [] for c in unique_cols}
        n_rows = 0

        for b in df.select(unique_cols)._iter_filtered_batches():
            nb = b.num_rows
            if nb == 0:
                continue
            n_rows += nb
            mg.check_state(n_rows * max(1, len(unique_cols)) * 8 + 4096, name=f"{type(self).__name__}.vectors")
            for c in unique_cols:
                col_buffers[c].append(b.column(c).to_pylist())

        flat_cols: dict[str, list[Any]] = {c: [v for part in col_buffers[c] for v in part] for c in unique_cols}
        return n_rows, flat_cols

    def solve(self, df):
        from cadw import CadwDataFrame
        from cadw.dataset import Dataset

        work_df = self.estimator.predict(df) if self.estimator is not None else df
        if self.estimator is not None and self.objective_col not in work_df._columns:
            new_cols = [c for c in work_df._columns if c not in df._columns]
            if new_cols:
                self.objective_col = new_cols[-1]

        raw_mg = getattr(work_df, "_memory_guard", None)
        mg: MemoryGuard = raw_mg if isinstance(raw_mg, MemoryGuard) else MemoryGuard()
        n_rows, flat_cols = self._collect_columns(work_df, mg)
        if n_rows == 0:
            raise ValueError(f"{type(self).__name__}: empty DataFrame")

        c_vec = np.asarray(flat_cols[self.objective_col], dtype=np.float64)

        def _resolve_bound(spec) -> np.ndarray:
            if isinstance(spec, str):
                return np.asarray(flat_cols[spec], dtype=np.float64)
            if isinstance(spec, (int, float)):
                return np.full(n_rows, float(spec), dtype=np.float64)
            arr = np.asarray(spec, dtype=np.float64).ravel()
            if arr.size != n_rows:
                raise ValueError(f"{type(self).__name__}: bound length {arr.size} != n_rows {n_rows}")
            return arr

        lo = _resolve_bound(self.lower)
        hi = _resolve_bound(self.upper)

        ub_rows: list[np.ndarray] = []
        ub_rhs: list[float] = []
        eq_rows: list[np.ndarray] = []
        eq_rhs: list[float] = []

        def _add_constraint(row_vec: np.ndarray, op: str, rhs: float) -> None:
            if op == "<=":
                ub_rows.append(row_vec); ub_rhs.append(float(rhs))
            elif op == ">=":
                ub_rows.append(-row_vec); ub_rhs.append(-float(rhs))
            elif op in ("==", "="):
                eq_rows.append(row_vec); eq_rhs.append(float(rhs))
            else:
                raise ValueError(f"{type(self).__name__}: unsupported operator {op!r}")

        for lhs, op, rhs in self.constraints:
            if isinstance(lhs, str):
                r_v = np.asarray(flat_cols[lhs], dtype=np.float64)
            else:
                r_v = np.asarray(lhs, dtype=np.float64).ravel()
                if r_v.size != n_rows:
                    raise ValueError(f"{type(self).__name__}: constraint length {r_v.size} != n_rows {n_rows}")
            _add_constraint(r_v, op, float(rhs))

        eff_group_cons = list(self.group_constraints)
        if self.group_col is not None and self.group_max is not None:
            eff_group_cons.append({"group_col": self.group_col, "op": "<=", "rhs": self.group_max})

        for gc_spec in eff_group_cons:
            g_col = str(gc_spec["group_col"])
            v_col = gc_spec.get("value_col")
            op = str(gc_spec.get("op", "<="))
            rhs_map = gc_spec["rhs"]
            g_vals = flat_cols[g_col]
            v_arr = np.asarray(flat_cols[str(v_col)], dtype=np.float64) if v_col is not None else np.ones(n_rows, dtype=np.float64)
            for g in sorted(set(g_vals), key=str):
                limit = rhs_map[g] if isinstance(rhs_map, dict) and g in rhs_map else (rhs_map.get("*") if isinstance(rhs_map, dict) else float(rhs_map))
                if limit is None:
                    continue
                mask = np.array([1.0 if gv == g else 0.0 for gv in g_vals], dtype=np.float64)
                _add_constraint(mask * v_arr, op, float(limit))

        A_ub = np.vstack(ub_rows) if ub_rows else None
        b_ub = np.array(ub_rhs, dtype=np.float64) if ub_rhs else None
        A_eq = np.vstack(eq_rows) if eq_rows else None
        b_eq = np.array(eq_rhs, dtype=np.float64) if eq_rhs else None

        has_quad = (self.quad_diag_col is not None) or (self.quad_matrix is not None)
        has_int = (isinstance(self.integrality, bool) and self.integrality) or (
            isinstance(self.integrality, str) and self.integrality != "continuous"
        )
        chosen = self.solver
        if chosen == "auto":
            chosen = "milp" if has_int else ("qp" if has_quad else "lp")

        maximize = self.sense == "maximize"
        if chosen == "lp":
            from cadw.ops.optim import solve_lp_simplex
            x_sol, obj_val, ok, status = solve_lp_simplex(
                c_vec, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, lower=lo, upper=hi, maximize=maximize
            )
        elif chosen == "qp":
            from cadw.ops.optim import solve_qp_admm
            q_diag = np.asarray(flat_cols[self.quad_diag_col], dtype=np.float64) if self.quad_diag_col is not None else None
            x_sol, obj_val, ok, status = solve_qp_admm(
                c_vec, Q_diag=q_diag, Q_mat=self.quad_matrix, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, lower=lo, upper=hi, maximize=maximize
            )
        else:
            from cadw.ops.optim import solve_milp_highs
            if isinstance(self.integrality, str) and self.integrality not in ("continuous", "binary", "integer"):
                int_spec: str | np.ndarray = np.asarray(flat_cols[self.integrality], dtype=np.float64)
            elif isinstance(self.integrality, bool):
                int_spec = "binary" if self.integrality else "continuous"
            else:
                int_spec = str(self.integrality)
            x_sol, obj_val, ok, status = solve_milp_highs(
                c_vec, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, lower=lo, upper=hi, integrality=int_spec, maximize=maximize, time_limit=self.time_limit
            )

        if not ok:
            raise RuntimeError(f"{type(self).__name__} ({chosen}): solver failed ({status})")

        self.last_objective_ = float(obj_val)
        self.last_status_ = status
        self.result_ = {"success": bool(ok), "status": status, "fun": float(obj_val), "x": x_sol}

        in_schema = work_df._dataset.schema
        out_fields = [f for f in in_schema if f.name != self.output_col] + [pa.field(self.output_col, pa.float64())]
        out_schema = pa.schema(out_fields)

        def _out_batches():
            offset = 0
            for b in work_df._iter_filtered_batches():
                nb = b.num_rows
                if nb == 0:
                    continue
                sl = x_sol[offset : offset + nb]
                offset += nb
                cols_out = [b.column(f.name) for f in in_schema if f.name != self.output_col] + [pa.array(sl, type=pa.float64())]
                yield pa.RecordBatch.from_arrays(cols_out, schema=out_schema)

        ds_out = Dataset.from_batches(out_schema, _out_batches(), work_df._new_dataset_dir())
        return CadwDataFrame(ds_out, memory_guard=work_df._memory_guard, spill_dir=getattr(work_df, "_spill_dir", None))

    def predict(self, df):
        return self.solve(df)

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": type(self).__name__,
            "params": {
                "objective_col": self.objective_col,
                "estimator": {"type": type(self.estimator).__name__, "payload": self.estimator.to_dict()} if (self.estimator is not None and hasattr(self.estimator, "to_dict")) else None,
                "sense": self.sense,
                "quad_diag_col": self.quad_diag_col,
                "quad_matrix": self.quad_matrix.tolist() if self.quad_matrix is not None else None,
                "constraints": [(lhs.tolist() if isinstance(lhs, np.ndarray) else lhs, op, float(rhs)) for lhs, op, rhs in self.constraints],
                "group_constraints": self.group_constraints,
                "group_col": self.group_col,
                "group_max": self.group_max,
                "lower": self.lower.tolist() if isinstance(self.lower, np.ndarray) else self.lower,
                "upper": self.upper.tolist() if isinstance(self.upper, np.ndarray) else self.upper,
                "integrality": self.integrality,
                "solver": self.solver,
                "time_limit": self.time_limit,
                "output_col": self.output_col,
            },
            "state": {},
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "TabularOptimizer":
        params = dict(d.get("params", {}))
        est_d = params.get("estimator")
        if isinstance(est_d, dict) and "type" in est_d:
            import cadw
            from cadw.pipeline import _STEP_REGISTRY
            t_name = est_d["type"]
            payload = est_d["payload"] if "payload" in est_d else est_d
            step_cls = _STEP_REGISTRY.get(t_name) or getattr(cadw, t_name, None)
            if step_cls is not None and hasattr(step_cls, "from_dict"):
                params["estimator"] = step_cls.from_dict(payload)
        return cls(**params)

class LinearOptimizer(TabularOptimizer):
    """Linear Programming (LP) predictor model solved via native two-phase simplex."""

    cadw_function = "LinearOptimizer"
    _default_solver = "lp"

class QuadraticOptimizer(TabularOptimizer):
    """Quadratic Programming (QP) predictor model solved via native ADMM."""

    cadw_function = "QuadraticOptimizer"
    _default_solver = "qp"

class MILPOptimizer(TabularOptimizer):
    """Mixed-Integer Linear Programming (MILP) predictor model with binary/integer decisions."""

    cadw_function = "MILPOptimizer"
    _default_solver = "milp"

    def __init__(self, *, integrality: str | bool = "binary", upper: float | str | Sequence[float] = 1.0, **kwargs: Any) -> None:
        super().__init__(integrality=integrality, upper=upper, solver="milp", **kwargs)

from cadw.pipeline import register_step_type as _register_step_type

for _cls in (TabularOptimizer, LinearOptimizer, QuadraticOptimizer, MILPOptimizer):
    _register_step_type(_cls.__name__, _cls)

__all__ = ["TabularOptimizer", "LinearOptimizer", "QuadraticOptimizer", "MILPOptimizer"]
