"""Bandits (M_bandits) — out-of-core via Reduce (v0.9.143, DEC-058).

Promoted from internal audit prototype. Three policies share a single
ArmStatsOp reducer (cadw.ops.stats.arm_stats).

State is O(n_arms) independent of n (bounded_state: true). Fit is
single-pass streaming; online select/update after fit is O(n_arms).

Reward semantics:
  - EG / UCB1: mean reward (any real value)
  - TS: Bernoulli threshold (reward > 0.5 -> success), Beta posterior
"""
from __future__ import annotations

import sys as _sys
import warnings
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pyarrow as pa

from cadw.core.memory_guard import MemoryGuard
from cadw.dataset import Dataset
from cadw.ml._logging import log_fit
from cadw.ops.stats import ArmStatsOp, arm_stats
from cadw.steps.base import Model


_HEADER_BYTES = 128  # dataclass instance overhead; rng state not counted
                     # (O(1) ~2.5 KB, not scaling with n).


def _state_bytes_recursive(obj, seen=None) -> int:
    """Honest state_bytes for Python containers + numpy arrays."""
    if seen is None:
        seen = set()
    if id(obj) in seen:
        return 0
    seen.add(id(obj))
    if isinstance(obj, dict):
        return (
            _sys.getsizeof(obj)
            + sum(
                _sys.getsizeof(k) + _state_bytes_recursive(v, seen)
                for k, v in obj.items()
            )
        )
    if isinstance(obj, (list, tuple)):
        return _sys.getsizeof(obj) + sum(
            _state_bytes_recursive(v, seen) for v in obj
        )
    if isinstance(obj, np.ndarray):
        return int(obj.nbytes)
    return _sys.getsizeof(obj)


# ---------------------------------------------------------------------------
# Policies (legacy dataclass containers)
# ---------------------------------------------------------------------------

@dataclass
class EpsilonGreedyPolicy:
    """Epsilon-greedy with sqrt-decay epsilon.

    After fit, `select()` returns argmax(q_) with prob 1 - eps, random arm
    with prob eps (eps decays as eps0 / sqrt(1 + pulls/decay)). First
    n_arms pulls are forced exploration (one per arm).
    """
    n_arms: int
    q_: np.ndarray
    n_: np.ndarray
    eps0: float = 0.1
    decay: float = 1.0
    total_pulls: int = 0
    rng: np.random.Generator = field(
        default_factory=lambda: np.random.default_rng(0))

    def state_nbytes(self) -> int:
        return int(self.q_.nbytes + self.n_.nbytes + _HEADER_BYTES)

    def current_eps(self) -> float:
        return float(self.eps0
                     / np.sqrt(1.0 + self.total_pulls / max(self.decay, 1e-9)))

    def select(self, context=None) -> int:
        if self.total_pulls < self.n_arms:
            return int(self.total_pulls)
        if self.rng.random() < self.current_eps():
            return int(self.rng.integers(0, self.n_arms))
        return int(np.argmax(self.q_))

    def update(self, arm: int, reward: float) -> None:
        if arm < 0 or arm >= self.n_arms:
            raise IndexError(f"arm={arm} out of range [0,{self.n_arms})")
        if np.isnan(reward):
            return
        self.total_pulls += 1
        self.n_[arm] += 1
        self.q_[arm] += (reward - self.q_[arm]) / self.n_[arm]


@dataclass
class UCB1Policy:
    """UCB1: argmax(q_ + c * sqrt(2 ln(T+1) / n_))."""
    n_arms: int
    q_: np.ndarray
    n_: np.ndarray
    c: float = 1.0
    rng: np.random.Generator = field(
        default_factory=lambda: np.random.default_rng(0))

    def state_nbytes(self) -> int:
        return int(self.q_.nbytes + self.n_.nbytes + _HEADER_BYTES)

    def ucb_scores(self) -> np.ndarray:
        total = max(int(self.n_.sum()), 1)
        bonus = self.c * np.sqrt(
            2.0 * np.log(total + 1.0) / np.maximum(self.n_, 1))
        scores = self.q_ + bonus
        unexplored = self.n_ == 0
        if unexplored.any():
            scores = scores.copy()
            scores[unexplored] = np.inf
        return scores

    def select(self, context=None) -> int:
        return int(np.argmax(self.ucb_scores()))

    def update(self, arm: int, reward: float) -> None:
        if arm < 0 or arm >= self.n_arms:
            raise IndexError(f"arm={arm} out of range [0,{self.n_arms})")
        if np.isnan(reward):
            return
        self.n_[arm] += 1
        self.q_[arm] += (reward - self.q_[arm]) / self.n_[arm]


@dataclass
class ThompsonSamplingPolicy:
    """Thompson Sampling with Beta(1 + succ, 1 + fail) per arm.

    Assumes Bernoulli rewards. For non-Bernoulli, use EG/UCB1 (mean reward).
    """
    n_arms: int
    q_: np.ndarray
    n_: np.ndarray
    alpha_: np.ndarray
    beta_: np.ndarray
    rng: np.random.Generator = field(
        default_factory=lambda: np.random.default_rng(0))

    def state_nbytes(self) -> int:
        return int(self.q_.nbytes + self.n_.nbytes
                   + self.alpha_.nbytes + self.beta_.nbytes + _HEADER_BYTES)

    def select(self, context=None) -> int:
        theta = self.rng.beta(self.alpha_, self.beta_)
        return int(np.argmax(theta))

    def update(self, arm: int, reward: float) -> None:
        if arm < 0 or arm >= self.n_arms:
            raise IndexError(f"arm={arm} out of range [0,{self.n_arms})")
        if np.isnan(reward):
            return
        self.n_[arm] += 1
        success = 1 if reward > 0.5 else 0
        self.alpha_[arm] += success
        self.beta_[arm] += (1 - success)
        self.q_[arm] += (reward - self.q_[arm]) / self.n_[arm]

# ---------------------------------------------------------------------------
# Fit helpers
# ---------------------------------------------------------------------------

def _infer_n_arms(df, arm_col: str, *, sample_bs: int = 1000) -> int:
    """Sample first batch, n_arms = max(arm)+1. Warn if sparse.

    Rare arms may be missed in the sample; pass n_arms explicitly to
    guarantee coverage.
    """
    try:
        first = next(df._iter_filtered_batches(batch_size=sample_bs))
    except StopIteration:
        raise ValueError("empty dataframe: cannot infer n_arms")
    arr = first.column(arm_col).to_numpy(zero_copy_only=False)
    if len(arr) == 0:
        raise ValueError("empty first batch: cannot infer n_arms")
    n_arms = int(np.max(arr)) + 1
    seen = len(np.unique(arr))
    if seen < n_arms * 0.5:
        warnings.warn(
            f"n_arms inferred as {n_arms} from first batch of "
            f"{first.num_rows} rows, but only {seen} distinct arms seen. "
            f"Rare arms may be missing. Pass n_arms explicitly if known.",
            stacklevel=4,
        )
    return n_arms


def _resolve_batch_size(mg, n_arms: int, track_bernoulli: bool) -> int:
    """Auto-derive batch_size from state estimate via MemoryGuard."""
    state_est = ArmStatsOp(n_arms, track_bernoulli=track_bernoulli).estimate_state_nbytes()
    try:
        bs = mg.get_batch_rows(expansion_factor=3.0, state_bytes=state_est)
    except TypeError:
        bs = mg.get_batch_rows(expansion_factor=3.0)
    return int(bs) if bs else 10_000


def _fit_bandit_stats(
    df, *, arm_col: str, reward_col: str,
    n_arms, track_bernoulli: bool,
    memory_guard, batch_size,
):
    """Single streaming pass via arm_stats. Returns (q, n, succ, n_arms, mg)."""
    mg = memory_guard or getattr(df, "_memory_guard", None) or MemoryGuard(max_memory_mb=512)
    if n_arms is None:
        n_arms = _infer_n_arms(df, arm_col)
    n_arms = int(n_arms)
    if n_arms < 1:
        raise ValueError(f"n_arms must be >= 1, got {n_arms}")

    if batch_size is None:
        batch_size = _resolve_batch_size(mg, n_arms, track_bernoulli)

    def _iter():
        for b in df._iter_filtered_batches(batch_size=batch_size):
            if arm_col != "arm" or reward_col != "reward":
                yield pa.RecordBatch.from_arrays(
                    [b.column(arm_col), b.column(reward_col)],
                    names=["arm", "reward"],
                )
            else:
                yield b

    q, n, succ = arm_stats(
        _iter(), n_arms,
        track_bernoulli=track_bernoulli,
        memory_guard=mg,
    )
    return q, n, succ, n_arms, mg


# ---------------------------------------------------------------------------
# Pattern A Step implementations (inline, streaming OOC)
# ---------------------------------------------------------------------------

class _BaseBanditStep(Model):
    """Base Pattern A inline step for out-of-core Multi-Armed Bandits."""
    is_barrier = True
    _track_bernoulli: bool = False

    def __init__(
        self,
        arm_col: str = "arm",
        reward_col: Optional[str] = "reward",
        *,
        n_arms: Optional[int] = None,
        batch_size: Optional[int] = None,
        seed: int = 0,
        output_col: str = "arm_pred",
    ) -> None:
        if n_arms is not None and int(n_arms) < 1:
            raise ValueError(f"{self.__class__.__name__}: n_arms must be >= 1, got {n_arms}")
        self._arm_col = str(arm_col)
        self._reward_col: Optional[str] = str(reward_col) if reward_col is not None else None
        self._n_arms_init: Optional[int] = int(n_arms) if n_arms is not None else None
        self._batch_size = batch_size
        self._seed = int(seed)
        self._output_col = str(output_col)

        self._n_arms: int = 0
        self._q: Optional[np.ndarray] = None
        self._n: Optional[np.ndarray] = None
        self._rng = np.random.default_rng(self._seed)

    @property
    def n_arms_(self) -> int:
        return self._n_arms

    @property
    def q_(self) -> Optional[np.ndarray]:
        return self._q

    @property
    def n_(self) -> Optional[np.ndarray]:
        return self._n

    def _resolve_cols(self, df, target=None) -> tuple[str, str]:
        if self._arm_col not in df._columns:
            raise KeyError(f"{self.__class__.__name__}: column {self._arm_col!r} not in {df._columns}")
        r_col = self._reward_col if self._reward_col is not None else target
        if r_col is None:
            raise ValueError(f"{self.__class__.__name__}: reward_col (or target) is required")
        if r_col not in df._columns:
            raise KeyError(f"{self.__class__.__name__}: column {r_col!r} not in {df._columns}")
        return self._arm_col, r_col

    def _post_fit_stats(self, q: np.ndarray, n: np.ndarray, succ, n_arms: int) -> None:
        self._n_arms = int(n_arms)
        self._q = np.asarray(q, dtype=np.float64)
        self._n = np.asarray(n, dtype=np.int64)
        self._rng = np.random.default_rng(self._seed)

    def fit(self, df, target=None, *, memory_guard: Optional[MemoryGuard] = None):
        arm_c, rew_c = self._resolve_cols(df, target=target)
        self._reward_col = rew_c
        mg = memory_guard if memory_guard is not None else getattr(df, "_memory_guard", None)

        q, n, succ, n_arms, _ = _fit_bandit_stats(
            df,
            arm_col=arm_c,
            reward_col=rew_c,
            n_arms=self._n_arms_init,
            track_bernoulli=self._track_bernoulli,
            memory_guard=mg,
            batch_size=self._batch_size,
        )
        self._post_fit_stats(q, n, succ, n_arms)
        self._fitted_ = True

        try:
            log_fit(str(self.cadw_function), state_bytes=self.state_bytes())
        except Exception:
            pass
        return self

    def select(self, context=None) -> int:
        raise NotImplementedError

    def update(self, arm: int, reward: float) -> None:
        raise NotImplementedError

    def predict(self, df):
        self._ensure_ready_for("predict")
        orig_schema = df._dataset.schema
        assert orig_schema is not None
        out_fields = [orig_schema.field(c) for c in df._columns]
        out_fields.append(pa.field(self._output_col, pa.int64(), nullable=True))
        out_schema = pa.schema(out_fields)

        def _iter_pred():
            for b in df._iter_filtered_batches(batch_size=self._batch_size):
                m = b.num_rows
                preds = np.fromiter(
                    (self.select() for _ in range(m)),
                    dtype=np.int64,
                    count=m,
                )
                arrays = [b.column(c) for c in df._columns]
                arrays.append(pa.array(preds, type=pa.int64()))
                yield pa.RecordBatch.from_arrays(arrays, schema=out_schema)

        new_ds = Dataset.from_batches(out_schema, _iter_pred(), df._new_dataset_dir())
        return df.__class__(
            new_ds,
            memory_guard=df._memory_guard,
            spill_dir=df._spill_dir,
        )

    def estimate_state_bytes(self, dc) -> int:
        from cadw.core.yaml_formula_model import estimate_card_state_bytes

        n_arms_est = self._n_arms if self._n_arms > 0 else (self._n_arms_init or 10)
        return int(
            estimate_card_state_bytes(
                str(self.cadw_function),
                dc,
                n_arms=int(n_arms_est),
            )
        )

class EpsilonGreedy(_BaseBanditStep):
    """Epsilon-Greedy bandit step with sqrt-decay epsilon (Pattern A — inline)."""
    cadw_function = "fit_epsilon_greedy"
    _track_bernoulli = False

    def __init__(
        self,
        arm_col: str = "arm",
        reward_col: Optional[str] = "reward",
        *,
        n_arms: Optional[int] = None,
        eps0: float = 0.1,
        decay: float = 1.0,
        batch_size: Optional[int] = None,
        seed: int = 0,
        output_col: str = "arm_pred",
    ) -> None:
        super().__init__(
            arm_col=arm_col,
            reward_col=reward_col,
            n_arms=n_arms,
            batch_size=batch_size,
            seed=seed,
            output_col=output_col,
        )
        self._eps0 = float(eps0)
        self._decay = float(decay)
        self._total_pulls: int = 0

    def _post_fit_stats(self, q: np.ndarray, n: np.ndarray, succ, n_arms: int) -> None:
        super()._post_fit_stats(q, n, succ, n_arms)
        assert self._n is not None and self._q is not None
        self._total_pulls = int(self._n.sum())

    def current_eps(self) -> float:
        return float(
            self._eps0 / np.sqrt(1.0 + self._total_pulls / max(self._decay, 1e-9))
        )

    def select(self, context=None) -> int:
        self._ensure_ready_for("select")
        if self._total_pulls < self._n_arms:
            return int(self._total_pulls)
        if self._rng.random() < self.current_eps():
            return int(self._rng.integers(0, self._n_arms))
        return int(np.argmax(self._q))  # type: ignore[index,arg-type,union-attr,call-overload]

    def update(self, arm: int, reward: float) -> None:
        self._ensure_ready_for("update")
        if arm < 0 or arm >= self._n_arms:
            raise IndexError(f"arm={arm} out of range [0,{self._n_arms})")
        if np.isnan(reward):
            return
        self._total_pulls += 1
        self._n[arm] += 1  # type: ignore[index,arg-type,union-attr,call-overload]
        self._q[arm] += (reward - self._q[arm]) / self._n[arm]  # type: ignore[index,arg-type,union-attr,call-overload]

    def state_bytes(self) -> int:
        if self._q is None or self._n is None:
            return 0
        return (
            _state_bytes_recursive(self._arm_col)
            + _state_bytes_recursive(self._reward_col)
            + _state_bytes_recursive(self._q)
            + _state_bytes_recursive(self._n)
        )

    def to_dict(self) -> dict:
        return {
            "arm_col": self._arm_col,
            "reward_col": self._reward_col,
            "n_arms": self._n_arms if self._n_arms > 0 else self._n_arms_init,
            "eps0": self._eps0,
            "decay": self._decay,
            "batch_size": self._batch_size,
            "seed": self._seed,
            "output_col": self._output_col,
            "total_pulls": self._total_pulls,
            "q": self._q.tolist() if self._q is not None else None,
            "n": self._n.tolist() if self._n is not None else None,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "EpsilonGreedy":
        obj = cls(
            arm_col=d.get("arm_col", "arm"),
            reward_col=d.get("reward_col", "reward"),
            n_arms=d.get("n_arms"),
            eps0=d.get("eps0", 0.1),
            decay=d.get("decay", 1.0),
            batch_size=d.get("batch_size"),
            seed=d.get("seed", 0),
            output_col=d.get("output_col", "arm_pred"),
        )
        if d.get("q") is not None and d.get("n") is not None:
            obj._q = np.asarray(d["q"], dtype=np.float64)
            obj._n = np.asarray(d["n"], dtype=np.int64)
            obj._n_arms = int(len(obj._q))
            obj._total_pulls = int(d.get("total_pulls", int(obj._n.sum())))
            obj._fitted_ = True
        return obj


class UCB1(_BaseBanditStep):
    """UCB1 bandit step (Pattern A — inline)."""
    cadw_function = "fit_ucb1"
    _track_bernoulli = False

    def __init__(
        self,
        arm_col: str = "arm",
        reward_col: Optional[str] = "reward",
        *,
        n_arms: Optional[int] = None,
        c: float = 1.0,
        batch_size: Optional[int] = None,
        seed: int = 0,
        output_col: str = "arm_pred",
    ) -> None:
        super().__init__(
            arm_col=arm_col,
            reward_col=reward_col,
            n_arms=n_arms,
            batch_size=batch_size,
            seed=seed,
            output_col=output_col,
        )
        self._c = float(c)

    def ucb_scores(self) -> np.ndarray:
        self._ensure_ready_for("ucb_scores")
        total = max(int(self._n.sum()), 1)  # type: ignore[union-attr,call-overload,arg-type]
        bonus = self._c * np.sqrt(
            2.0 * np.log(total + 1.0) / np.maximum(self._n, 1)  # type: ignore[union-attr,call-overload,arg-type]
        )
        scores = self._q + bonus
        unexplored = self._n == 0
        if unexplored.any():
            scores = scores.copy()
            scores[unexplored] = np.inf
        return scores

    def select(self, context=None) -> int:
        return int(np.argmax(self.ucb_scores()))

    def update(self, arm: int, reward: float) -> None:
        self._ensure_ready_for("update")
        if arm < 0 or arm >= self._n_arms:
            raise IndexError(f"arm={arm} out of range [0,{self._n_arms})")
        if np.isnan(reward):
            return
        self._n[arm] += 1  # type: ignore[index,arg-type,union-attr,call-overload]
        self._q[arm] += (reward - self._q[arm]) / self._n[arm]  # type: ignore[index,arg-type,union-attr,call-overload]

    def state_bytes(self) -> int:
        if self._q is None or self._n is None:
            return 0
        return (
            _state_bytes_recursive(self._arm_col)
            + _state_bytes_recursive(self._reward_col)
            + _state_bytes_recursive(self._q)
            + _state_bytes_recursive(self._n)
        )

    def to_dict(self) -> dict:
        return {
            "arm_col": self._arm_col,
            "reward_col": self._reward_col,
            "n_arms": self._n_arms if self._n_arms > 0 else self._n_arms_init,
            "c": self._c,
            "batch_size": self._batch_size,
            "seed": self._seed,
            "output_col": self._output_col,
            "q": self._q.tolist() if self._q is not None else None,
            "n": self._n.tolist() if self._n is not None else None,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "UCB1":
        obj = cls(
            arm_col=d.get("arm_col", "arm"),
            reward_col=d.get("reward_col", "reward"),
            n_arms=d.get("n_arms"),
            c=d.get("c", 1.0),
            batch_size=d.get("batch_size"),
            seed=d.get("seed", 0),
            output_col=d.get("output_col", "arm_pred"),
        )
        if d.get("q") is not None and d.get("n") is not None:
            obj._q = np.asarray(d["q"], dtype=np.float64)
            obj._n = np.asarray(d["n"], dtype=np.int64)
            obj._n_arms = int(len(obj._q))
            obj._fitted_ = True
        return obj

class ThompsonSampling(_BaseBanditStep):
    """Thompson Sampling bandit step with Beta(1+succ, 1+fail) posterior (Pattern A — inline)."""
    cadw_function = "fit_thompson_sampling"
    _track_bernoulli = True

    def __init__(
        self,
        arm_col: str = "arm",
        reward_col: Optional[str] = "reward",
        *,
        n_arms: Optional[int] = None,
        batch_size: Optional[int] = None,
        seed: int = 0,
        output_col: str = "arm_pred",
    ) -> None:
        super().__init__(
            arm_col=arm_col,
            reward_col=reward_col,
            n_arms=n_arms,
            batch_size=batch_size,
            seed=seed,
            output_col=output_col,
        )
        self._alpha: Optional[np.ndarray] = None
        self._beta: Optional[np.ndarray] = None

    @property
    def alpha_(self) -> Optional[np.ndarray]:
        return self._alpha

    @property
    def beta_(self) -> Optional[np.ndarray]:
        return self._beta

    def _post_fit_stats(self, q: np.ndarray, n: np.ndarray, succ, n_arms: int) -> None:
        super()._post_fit_stats(q, n, succ, n_arms)
        succ_arr = np.asarray(succ, dtype=np.float64)
        self._alpha = 1.0 + succ_arr
        self._beta = 1.0 + (self._n.astype(np.float64) - succ_arr)  # type: ignore[union-attr,call-overload,arg-type]

    def select(self, context=None) -> int:
        self._ensure_ready_for("select")
        theta = self._rng.beta(self._alpha, self._beta)  # type: ignore[index,arg-type,union-attr,call-overload]
        return int(np.argmax(theta))

    def update(self, arm: int, reward: float) -> None:
        self._ensure_ready_for("update")
        if arm < 0 or arm >= self._n_arms:
            raise IndexError(f"arm={arm} out of range [0,{self._n_arms})")
        if np.isnan(reward):
            return
        self._n[arm] += 1  # type: ignore[index,arg-type,union-attr,call-overload]
        success = 1 if reward > 0.5 else 0
        self._alpha[arm] += success  # type: ignore[index,arg-type,union-attr,call-overload]
        self._beta[arm] += (1 - success)  # type: ignore[index,arg-type,union-attr,call-overload]
        self._q[arm] += (reward - self._q[arm]) / self._n[arm]  # type: ignore[index,arg-type,union-attr,call-overload]

    def state_bytes(self) -> int:
        if self._q is None or self._n is None or self._alpha is None or self._beta is None:
            return 0
        return (
            _state_bytes_recursive(self._arm_col)
            + _state_bytes_recursive(self._reward_col)
            + _state_bytes_recursive(self._q)
            + _state_bytes_recursive(self._n)
            + _state_bytes_recursive(self._alpha)
            + _state_bytes_recursive(self._beta)
        )

    def to_dict(self) -> dict:
        return {
            "arm_col": self._arm_col,
            "reward_col": self._reward_col,
            "n_arms": self._n_arms if self._n_arms > 0 else self._n_arms_init,
            "batch_size": self._batch_size,
            "seed": self._seed,
            "output_col": self._output_col,
            "q": self._q.tolist() if self._q is not None else None,
            "n": self._n.tolist() if self._n is not None else None,
            "alpha": self._alpha.tolist() if self._alpha is not None else None,
            "beta": self._beta.tolist() if self._beta is not None else None,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "ThompsonSampling":
        obj = cls(
            arm_col=d.get("arm_col", "arm"),
            reward_col=d.get("reward_col", "reward"),
            n_arms=d.get("n_arms"),
            batch_size=d.get("batch_size"),
            seed=d.get("seed", 0),
            output_col=d.get("output_col", "arm_pred"),
        )
        if d.get("q") is not None and d.get("n") is not None:
            obj._q = np.asarray(d["q"], dtype=np.float64)
            obj._n = np.asarray(d["n"], dtype=np.int64)
            obj._n_arms = int(len(obj._q))
            if d.get("alpha") is not None and d.get("beta") is not None:
                obj._alpha = np.asarray(d["alpha"], dtype=np.float64)
                obj._beta = np.asarray(d["beta"], dtype=np.float64)
            obj._fitted_ = True
        return obj


# ---------------------------------------------------------------------------
# Public fit_* (3 cards — backward-compatible wrappers)
# ---------------------------------------------------------------------------

def fit_epsilon_greedy(
    df, *, arm_col: str, reward_col: str,
    n_arms: int | None = None,
    eps0: float = 0.1, decay: float = 1.0,
    memory_guard=None, batch_size: int | None = None, seed: int = 0,
) -> EpsilonGreedyPolicy:
    """Fit EpsilonGreedy. n_arms=None -> sample-infer (warn if sparse)."""
    step = EpsilonGreedy(
        arm_col=arm_col,
        reward_col=reward_col,
        n_arms=n_arms,
        eps0=eps0,
        decay=decay,
        batch_size=batch_size,
        seed=seed,
    )
    step.fit(df, memory_guard=memory_guard)
    return EpsilonGreedyPolicy(
        n_arms=step.n_arms_,
        q_=step.q_,  # type: ignore[arg-type]
        n_=step.n_,  # type: ignore[arg-type]
        eps0=float(eps0),
        decay=float(decay),
        total_pulls=int(step.n_.sum()),  # type: ignore[union-attr]
        rng=np.random.default_rng(seed),
    )


def fit_ucb1(
    df, *, arm_col: str, reward_col: str,
    n_arms: int | None = None, c: float = 1.0,
    memory_guard=None, batch_size: int | None = None, seed: int = 0,
) -> UCB1Policy:
    """Fit UCB1. n_arms=None -> sample-infer (warn if sparse)."""
    step = UCB1(
        arm_col=arm_col,
        reward_col=reward_col,
        n_arms=n_arms,
        c=c,
        batch_size=batch_size,
        seed=seed,
    )
    step.fit(df, memory_guard=memory_guard)
    return UCB1Policy(
        n_arms=step.n_arms_,
        q_=step.q_,  # type: ignore[arg-type]
        n_=step.n_,  # type: ignore[arg-type]
        c=float(c),
        rng=np.random.default_rng(seed),
    )


def fit_thompson_sampling(
    df, *, arm_col: str, reward_col: str,
    n_arms: int | None = None,
    memory_guard=None, batch_size: int | None = None, seed: int = 0,
) -> ThompsonSamplingPolicy:
    """Fit TS (Bernoulli rewards: reward>0.5 -> success)."""
    step = ThompsonSampling(
        arm_col=arm_col,
        reward_col=reward_col,
        n_arms=n_arms,
        batch_size=batch_size,
        seed=seed,
    )
    step.fit(df, memory_guard=memory_guard)
    return ThompsonSamplingPolicy(
        n_arms=step.n_arms_,
        q_=step.q_,  # type: ignore[arg-type]
        n_=step.n_,  # type: ignore[arg-type]
        alpha_=step.alpha_,  # type: ignore[arg-type]
        beta_=step.beta_,  # type: ignore[arg-type]
        rng=np.random.default_rng(seed),
    )


def _register_bandits():
    """Register bandit steps with Pipeline step registry."""
    try:
        from cadw.pipeline import register_step_type
    except Exception:
        return
    for cls in (EpsilonGreedy, UCB1, ThompsonSampling):
        try:
            register_step_type(cls.__name__, cls)
        except Exception:
            pass


_register_bandits()
