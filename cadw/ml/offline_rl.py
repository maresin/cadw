"""Out-of-core Tabular Offline Reinforcement Learning (FQI, CQL, QEnsemble & OPE).

Trains multi-step Q(s, a) policies from logged `(s, a, r, s', done)` tables
using streaming Bellman target generation and OOC per-action regressors
(`LinearRegressor` or `CADWBoostRegressor`), plus O(1)-RAM ReduceOp OPE.
"""
from __future__ import annotations

from typing import Any, Optional, Sequence

import numpy as np
import pyarrow as pa

from cadw.core.memory_guard import MemoryGuard
from cadw.dataset import Dataset
from cadw.ml.cadwboost import CADWBoostRegressor
from cadw.ml.linear import LinearRegressor
from cadw.ops.reduce import ReduceOp, reduce
from cadw.steps.base import Model

_HEADER_BYTES = 256

class _OPEStatsOp(ReduceOp):
    """Streaming O(1) accumulator for IPS and Self-Normalized IPS policy evaluation."""

    def init(self) -> np.ndarray:
        return np.zeros(4, dtype=np.float64)

    def update(self, state: np.ndarray, batch: pa.RecordBatch) -> np.ndarray:
        w = batch.column(0).to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
        r = batch.column(1).to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
        state[0] += float(len(w))
        state[1] += float(np.sum(w))
        state[2] += float(np.sum(w * r))
        state[3] += float(np.sum(r))
        return state

    def merge(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return a + b

    def finalize(self, state: np.ndarray) -> dict[str, float]:
        n, sum_w, sum_wr, sum_r = float(state[0]), float(state[1]), float(state[2]), float(state[3])
        return {
            "n_transitions": int(n),
            "behavior_value": sum_r / max(1.0, n),
            "ips_value": sum_wr / max(1.0, n),
            "snips_value": (sum_wr / sum_w) if sum_w > 1e-12 else 0.0,
            "effective_sample_size": float(sum_w),
        }

    def state_nbytes(self, state: np.ndarray) -> int:
        return 96

    def estimate_state_nbytes(self) -> int:
        return 96

class OffPolicyEvaluator:
    """Streaming O(1)-RAM Inverse Propensity Scoring (IPS / SNIPS) evaluator."""

    def __init__(self, *, clip_weight: float = 10.0) -> None:
        self.clip_weight = float(clip_weight)

    def evaluate(
        self,
        df,
        *,
        logged_action_col: str,
        target_action_col: str,
        reward_col: str,
        propensity_col: Optional[str] = None,
        default_propensity: float = 0.5,
    ) -> dict[str, float]:
        mg = getattr(df, "_memory_guard", None) or MemoryGuard(max_memory_mb=64)
        clip_w = self.clip_weight

        def _iter_wr():
            sc = pa.schema([pa.field("w", pa.float64()), pa.field("r", pa.float64())])
            for b in df._iter_filtered_batches():
                if b.num_rows == 0:
                    continue
                mg.check_batch(b, name="ope.batch", extra_factor=2.0)
                a_log = b.column(logged_action_col).to_numpy(zero_copy_only=False)
                a_tgt = b.column(target_action_col).to_numpy(zero_copy_only=False)
                rew = b.column(reward_col).to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
                if propensity_col is not None and propensity_col in b.schema.names:
                    prop = np.clip(b.column(propensity_col).to_numpy(zero_copy_only=False).astype(np.float64), 1e-4, 1.0)
                else:
                    prop = np.full(b.num_rows, max(1e-4, float(default_propensity)), dtype=np.float64)
                match = (a_log == a_tgt).astype(np.float64)
                w = np.clip(match / prop, 0.0, clip_w)
                yield pa.RecordBatch.from_arrays([pa.array(w, type=pa.float64()), pa.array(rew, type=pa.float64())], schema=sc)

        return reduce(_iter_wr(), _OPEStatsOp(), mg, log=False)

class FittedQIteration(Model):
    """Out-of-core Fitted Q-Iteration (FQI) for tabular Offline RL."""

    is_barrier = True
    cadw_function = "FittedQIteration"

    __slots__ = (
        "_state_cols",
        "_action_col",
        "_reward_col",
        "_next_state_cols",
        "_done_col",
        "_n_actions",
        "_gamma",
        "_n_iter",
        "_base_regressor",
        "_alpha",
        "_cql_penalty",
        "_output_col",
        "_q_col",
        "_q_models",
    )

    def __init__(
        self,
        state_cols: Sequence[str],
        action_col: str = "action",
        reward_col: str = "reward",
        next_state_cols: Optional[Sequence[str]] = None,
        *,
        done_col: Optional[str] = None,
        n_actions: int = 2,
        gamma: float = 0.95,
        n_iter: int = 6,
        base_regressor: str = "linear",
        alpha: float = 1.0,
        cql_penalty: float = 0.0,
        output_col: str = "best_action",
        q_col: str = "q_value",
    ) -> None:
        if int(n_actions) < 2:
            raise ValueError(f"FittedQIteration: n_actions must be >= 2; got {n_actions}")
        if base_regressor not in ("linear", "cadwboost"):
            raise ValueError(f"FittedQIteration: base_regressor must be 'linear' or 'cadwboost'; got {base_regressor!r}")
        self._state_cols = list(state_cols)
        self._action_col = str(action_col)
        self._reward_col = str(reward_col)
        self._next_state_cols = list(next_state_cols) if next_state_cols is not None else list(state_cols)
        self._done_col = done_col
        self._n_actions = int(n_actions)
        self._gamma = float(gamma)
        self._n_iter = max(1, int(n_iter))
        self._base_regressor = str(base_regressor)
        self._alpha = float(alpha)
        self._cql_penalty = float(cql_penalty)
        self._output_col = str(output_col)
        self._q_col = str(q_col)
        self._q_models: list[Any] = []

    def _make_base_regressor(self) -> Any:
        if self._base_regressor == "cadwboost":
            return CADWBoostRegressor(
                n_estimators=25, max_depth=3, learning_rate=0.1, reg_lambda=self._alpha
            )
        return LinearRegressor(self._state_cols, y_col="__q_target", alpha=self._alpha)

    def _predict_q_matrix(self, df, cols: list[str]) -> list[np.ndarray]:
        n_a = self._n_actions
        if not self._q_models:
            return [np.zeros((b.num_rows, n_a), dtype=np.float64) for b in df._iter_filtered_batches() if b.num_rows > 0]

        per_action_iters = []
        for a_idx in range(n_a):
            m = self._q_models[a_idx]
            if m is None:
                per_action_iters.append(None)
            else:
                sub = df.select(cols).rename(dict(zip(cols, self._state_cols))) if cols != self._state_cols else df
                per_action_iters.append(m.predict(sub)._iter_filtered_batches())

        out_batches: list[np.ndarray] = []
        for b in df._iter_filtered_batches():
            if b.num_rows == 0:
                continue
            q_mat = np.zeros((b.num_rows, n_a), dtype=np.float64)
            for a_idx, it in enumerate(per_action_iters):
                if it is not None:
                    pb = next(it)
                    q_mat[:, a_idx] = pb.column(pb.num_columns - 1).to_numpy(zero_copy_only=False)
            out_batches.append(q_mat)
        return out_batches

    def fit(self, df, target=None, *, memory_guard: Optional[MemoryGuard] = None):
        from cadw import CadwDataFrame

        mg = memory_guard if memory_guard is not None else getattr(df, "_memory_guard", None) or MemoryGuard(max_memory_mb=64)
        mg.check_state(self.estimate_state_bytes(), name="fqi.state")
        n_a = self._n_actions
        self._q_models = []

        for _it in range(self._n_iter):
            next_q_batches = self._predict_q_matrix(df, self._next_state_cols)
            target_schema = pa.schema([
                *[df._dataset.schema.field(c) for c in self._state_cols],
                df._dataset.schema.field(self._action_col),
                pa.field("__q_target", pa.float64()),
            ])

            def _iter_bellman():
                b_idx = 0
                for b in df._iter_filtered_batches():
                    nb = b.num_rows
                    if nb == 0:
                        continue
                    mg.check_batch(b, name="fqi.bellman_batch", extra_factor=2.5)
                    r = b.column(self._reward_col).to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
                    act = b.column(self._action_col).to_numpy(zero_copy_only=False).astype(np.int64, copy=False)
                    done = (
                        b.column(self._done_col).to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
                        if (self._done_col is not None and self._done_col in b.schema.names)
                        else np.zeros(nb, dtype=np.float64)
                    )
                    nq = next_q_batches[b_idx]
                    b_idx += 1
                    y_bellman = r + self._gamma * (1.0 - done) * np.max(nq, axis=1)
                    if self._cql_penalty > 0.0 and self._q_models:
                        lse = np.log(np.sum(np.exp(np.clip(nq, -50.0, 50.0)), axis=1))
                        chosen_q = nq[np.arange(nb), np.clip(act, 0, n_a - 1)]
                        y_bellman = y_bellman - self._cql_penalty * (lse - chosen_q)
                    arrays = [b.column(c) for c in self._state_cols] + [b.column(self._action_col), pa.array(y_bellman, type=pa.float64())]
                    yield pa.RecordBatch.from_arrays(arrays, schema=target_schema)

            bellman_ds = Dataset.from_batches(target_schema, _iter_bellman(), df._new_dataset_dir())
            bellman_df = CadwDataFrame(bellman_ds, memory_guard=mg, spill_dir=getattr(df, "_spill_dir", None))

            new_models: list[Any] = []
            for a_idx in range(n_a):
                sub_a = bellman_df[bellman_df[self._action_col] == a_idx]
                if sub_a.count() < 2:
                    new_models.append(None)
                    continue
                reg = self._make_base_regressor()
                try:
                    reg.fit(sub_a, target="__q_target", memory_guard=mg)
                except TypeError:
                    reg.fit(sub_a, target="__q_target")
                new_models.append(reg)
            self._q_models = new_models

        self._fitted_ = True
        return self

    def predict(self, df):
        if not getattr(self, "_fitted_", False):
            raise RuntimeError("FittedQIteration: call fit() before predict()")
        from cadw import CadwDataFrame

        mg = getattr(df, "_memory_guard", None) or MemoryGuard(max_memory_mb=64)
        q_batches = self._predict_q_matrix(df, self._state_cols)
        out_schema = pa.schema([*list(df._dataset.schema), pa.field(self._output_col, pa.int64()), pa.field(self._q_col, pa.float64())])

        def _iter_out():
            b_idx = 0
            for b in df._iter_filtered_batches():
                if b.num_rows == 0:
                    continue
                mg.check_batch(b, name="fqi.predict", extra_factor=2.0)
                qm = q_batches[b_idx]
                b_idx += 1
                arrays = [b.column(c) for c in df._columns] + [
                    pa.array(np.argmax(qm, axis=1).astype(np.int64), type=pa.int64()),
                    pa.array(np.max(qm, axis=1).astype(np.float64), type=pa.float64()),
                ]
                yield pa.RecordBatch.from_arrays(arrays, schema=out_schema)

        ds = Dataset.from_batches(out_schema, _iter_out(), df._new_dataset_dir())
        return CadwDataFrame(ds, memory_guard=mg, spill_dir=getattr(df, "_spill_dir", None))

    def estimate_state_bytes(self, dc=None) -> int:
        d = max(1, len(self._state_cols))
        per_arm = (65_536 if self._base_regressor == "cadwboost" else (d * d * 8 + d * 8 + 128))
        return _HEADER_BYTES + self._n_actions * per_arm

    def to_dict(self) -> dict[str, Any]:
        return {
            "state_cols": list(self._state_cols), "action_col": self._action_col, "reward_col": self._reward_col,
            "next_state_cols": list(self._next_state_cols), "done_col": self._done_col, "n_actions": self._n_actions,
            "gamma": self._gamma, "n_iter": self._n_iter, "base_regressor": self._base_regressor,
            "alpha": self._alpha, "cql_penalty": self._cql_penalty, "output_col": self._output_col,
            "q_col": self._q_col, "fitted": bool(getattr(self, "_fitted_", False)),
            "q_models": [m.to_dict() if m is not None else None for m in self._q_models],
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "FittedQIteration":
        if "state" in d and isinstance(d["state"], dict):
            d = {**d, **d["state"]}
        reg_kind = str(d.get("base_regressor", "linear"))
        obj = cls(
            state_cols=d["state_cols"], action_col=d.get("action_col", "action"), reward_col=d.get("reward_col", "reward"),
            next_state_cols=d.get("next_state_cols"), done_col=d.get("done_col"), n_actions=int(d.get("n_actions", 2)),
            gamma=float(d.get("gamma", 0.95)), n_iter=int(d.get("n_iter", 6)), base_regressor=reg_kind,
            alpha=float(d.get("alpha", 1.0)), cql_penalty=float(d.get("cql_penalty", 0.0)),
            output_col=d.get("output_col", "best_action"), q_col=d.get("q_col", "q_value"),
        )
        reg_cls = CADWBoostRegressor if reg_kind == "cadwboost" else LinearRegressor
        obj._q_models = [reg_cls.from_dict(md) if md is not None else None for md in d.get("q_models", [])]
        obj._fitted_ = bool(d.get("fitted", False))
        return obj

class ConservativeQIteration(FittedQIteration):
    """SOTA Conservative Q-Iteration (CQL-FQI) backed by CADWBoostRegressor."""

    cadw_function = "ConservativeQIteration"

    def __init__(self, state_cols: Sequence[str], action_col: str = "action", reward_col: str = "reward",
                 next_state_cols: Optional[Sequence[str]] = None, *, done_col: Optional[str] = None,
                 n_actions: int = 2, gamma: float = 0.95, n_iter: int = 6, alpha: float = 1.0,
                 cql_penalty: float = 0.1, output_col: str = "best_action", q_col: str = "q_value") -> None:
        super().__init__(
            state_cols, action_col=action_col, reward_col=reward_col, next_state_cols=next_state_cols,
            done_col=done_col, n_actions=n_actions, gamma=gamma, n_iter=n_iter, base_regressor="cadwboost",
            alpha=alpha, cql_penalty=cql_penalty, output_col=output_col, q_col=q_col,
        )

class QEnsemblePolicy(Model):
    """Heterogeneous Offline RL policy ensemble blending linear FQI + gradient-boosted CQL."""

    is_barrier = True
    cadw_function = "QEnsemblePolicy"

    def __init__(self, state_cols: Sequence[str], action_col: str = "action", reward_col: str = "reward",
                 next_state_cols: Optional[Sequence[str]] = None, *, done_col: Optional[str] = None,
                 n_actions: int = 2, gamma: float = 0.95, n_iter: int = 5,
                 output_col: str = "best_action", q_col: str = "q_value") -> None:
        self._linear_fqi = FittedQIteration(
            state_cols, action_col=action_col, reward_col=reward_col, next_state_cols=next_state_cols,
            done_col=done_col, n_actions=n_actions, gamma=gamma, n_iter=n_iter, base_regressor="linear",
        )
        self._cql_fqi = ConservativeQIteration(
            state_cols, action_col=action_col, reward_col=reward_col, next_state_cols=next_state_cols,
            done_col=done_col, n_actions=n_actions, gamma=gamma, n_iter=n_iter, cql_penalty=0.05,
        )
        self._output_col = str(output_col)
        self._q_col = str(q_col)

    def fit(self, df, target=None, *, memory_guard: Optional[MemoryGuard] = None):
        self._linear_fqi.fit(df, target=target, memory_guard=memory_guard)
        self._cql_fqi.fit(df, target=target, memory_guard=memory_guard)
        self._fitted_ = True
        return self

    def predict(self, df):
        if not getattr(self, "_fitted_", False):
            raise RuntimeError("QEnsemblePolicy: call fit() before predict()")
        from cadw import CadwDataFrame
        mg = getattr(df, "_memory_guard", None) or MemoryGuard(max_memory_mb=64)
        q_lin = self._linear_fqi._predict_q_matrix(df, self._linear_fqi._state_cols)
        q_cql = self._cql_fqi._predict_q_matrix(df, self._cql_fqi._state_cols)
        out_schema = pa.schema([*list(df._dataset.schema), pa.field(self._output_col, pa.int64()), pa.field(self._q_col, pa.float64())])

        def _iter_out():
            b_idx = 0
            for b in df._iter_filtered_batches():
                if b.num_rows == 0:
                    continue
                mg.check_batch(b, name="q_ensemble.predict", extra_factor=2.0)
                qm = 0.5 * (q_lin[b_idx] + q_cql[b_idx])
                b_idx += 1
                arrays = [b.column(c) for c in df._columns] + [
                    pa.array(np.argmax(qm, axis=1).astype(np.int64), type=pa.int64()),
                    pa.array(np.max(qm, axis=1).astype(np.float64), type=pa.float64()),
                ]
                yield pa.RecordBatch.from_arrays(arrays, schema=out_schema)

        ds = Dataset.from_batches(out_schema, _iter_out(), df._new_dataset_dir())
        return CadwDataFrame(ds, memory_guard=mg, spill_dir=getattr(df, "_spill_dir", None))

    def estimate_state_bytes(self, dc=None) -> int:
        return self._linear_fqi.estimate_state_bytes(dc) + self._cql_fqi.estimate_state_bytes(dc)


    def to_dict(self) -> dict[str, Any]:
        return {
            "linear_fqi": self._linear_fqi.to_dict(),
            "cql_fqi": self._cql_fqi.to_dict(),
            "output_col": self._output_col,
            "q_col": self._q_col,
            "fitted": bool(getattr(self, "_fitted_", False)),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "QEnsemblePolicy":
        if "state" in d and isinstance(d["state"], dict):
            d = {**d, **d["state"]}
        lin = FittedQIteration.from_dict(d["linear_fqi"])
        cql = ConservativeQIteration.from_dict(d["cql_fqi"])
        obj = cls(
            lin._state_cols,
            action_col=lin._action_col,
            reward_col=lin._reward_col,
            next_state_cols=lin._next_state_cols,
            done_col=lin._done_col,
            n_actions=lin._n_actions,
            gamma=lin._gamma,
            n_iter=lin._n_iter,
            output_col=d.get("output_col", "best_action"),
            q_col=d.get("q_col", "q_value"),
        )
        obj._linear_fqi = lin
        obj._cql_fqi = cql
        obj._fitted_ = bool(d.get("fitted", False))
        return obj

from cadw.pipeline import register_step_type as _register_step_type
_register_step_type("FittedQIteration", FittedQIteration)
_register_step_type("ConservativeQIteration", ConservativeQIteration)
_register_step_type("QEnsemblePolicy", QEnsemblePolicy)
