"""LinUCB disjoint linear bandit (D.6.7, v0.9.41).

Reference: Li, Chu, Langford, Schapire, *A Contextual-Bandit Approach to
Personalized News Article Recommendation*, WWW 2010. The per-arm ridge
update is closed form (A_a += x x^T, b_a += r x; theta_a = A_a^-1 b_a),
so the test reference is the analytic ridge solution, not a library.
See DECISION_LOG for algorithm reference.

State is O(K * d^2 + K * d) in the per-arm sufficient statistics
(A_a, b_a), independent of n. Fit streams over batches and updates the
per-arm statistics; no observation is retained.
"""
from __future__ import annotations

from cadw.ml._common import _stack_numeric as _stack_numeric_safe

from typing import Optional, Sequence

import numpy as np
import pyarrow as pa

from cadw.core.memory_guard import MemoryGuard
from cadw.dataset import Dataset
from cadw.ml._logging import log_fit
from cadw.steps.base import Model



class LinUCBModel:
    """Fitted disjoint LinUCB: per-arm A_a, b_a and theta_a."""

    def __init__(self, A, b, feature_cols, params):
        self.A_ = np.asarray(A, dtype=np.float64)
        self.b_ = np.asarray(b, dtype=np.float64)
        self.feature_cols_ = list(feature_cols)
        self.params_ = dict(params)
        self.fitted_ = True

    @property
    def n_arms_(self):
        return int(self.A_.shape[0])

    def state_nbytes(self):
        return int(self.A_.nbytes + self.b_.nbytes + 256)

    def to_dict(self):
        K, d = self.A_.shape[0], self.A_.shape[1]
        return {"n_arms": K, "d": d, "params": self.params_}

    def theta(self):
        """Per-arm ridge coefficients theta_a = A_a^-1 b_a."""
        K = self.A_.shape[0]
        th = np.empty_like(self.b_)
        for a in range(K):
            th[a] = np.linalg.solve(self.A_[a], self.b_[a])
        return th

    def _ucb(self, X, alpha):
        th = self.theta()                      # (K, d)
        K, d = th.shape
        mean = X @ th.T                        # (n, K)
        out = np.empty_like(mean)
        for a in range(K):
            Ainv = np.linalg.inv(self.A_[a])
            # x^T Ainv x for every row, vectorised
            tmp = X @ Ainv
            var = np.einsum("ij,ij->i", tmp, X)
            out[:, a] = mean[:, a] + alpha * np.sqrt(np.maximum(var, 0.0))
        return out

    def predict(self, df, *, alpha=None, memory_guard=None,
                batch_size: "int | None" = None):
        """Per-row UCB scores, shape (n, n_arms)."""
        mg = memory_guard or df._memory_guard
        mg.check_state(int(df.count()) * self.n_arms_ * 8 + self.state_nbytes(), name="linucb.predict")
        al = float(self.params_["alpha"] if alpha is None else alpha)
        # v0.9.110b: derive batch_size (OOC; model state loaded once, not
        # per batch -> state_bytes=0). expansion_factor=3.0 matches
        # _stack_numeric (1x) + _ucb transients (mean + out, up to 2x batch*K).
        if batch_size is None:
            row_size = mg.estimate_row_size_from_schema(df._dataset.schema)
            batch_size = mg.get_batch_rows(
                row_size_bytes=row_size,
                expansion_factor=3.0,
                state_bytes=0,
            )
        else:
            batch_size = int(batch_size)
        out = []
        for b in df._iter_filtered_batches(batch_size=batch_size):
            mg.check_batch(b, name="linucb.predict", extra_factor=3.0)
            out.append(self._ucb(_stack_numeric_safe(b, self.feature_cols_), al))
        return np.vstack(out) if out else np.zeros((0, self.n_arms_))

    def choose(self, df, *, alpha=None, memory_guard=None,
               batch_size: "int | None" = None):
        """Greedy UCB arm per row."""
        s = self.predict(df, alpha=alpha, memory_guard=memory_guard,
                         batch_size=batch_size)
        return np.argmax(s, axis=1).astype(np.int64) if s.size else np.zeros(0, np.int64)


def fit_linucb(df, X_cols, *, arm_col, reward_col, alpha=1.0, l2=1.0,
               memory_guard: Optional[MemoryGuard] = None,
               batch_size: "int | None" = None,
               k_max_hint: "int | None" = None):
    """Fit disjoint LinUCB sufficient statistics by streaming the log.

    OOC: batch_size=None -> derived via MemoryGuard.get_batch_rows.
    K is estimated from the first 1000-row sample (or k_max_hint if given).
    """
    cols = [X_cols] if isinstance(X_cols, str) else list(X_cols)
    if not cols:
        raise ValueError("fit_linucb: X_cols must be non-empty")
    if alpha <= 0:
        raise ValueError("fit_linucb: alpha must be > 0")
    if l2 <= 0:
        raise ValueError("fit_linucb: l2 must be > 0")
    if k_max_hint is not None and int(k_max_hint) < 1:
        raise ValueError("fit_linucb: k_max_hint must be >= 1")
    for c in cols + [arm_col, reward_col]:
        if c not in df._columns:
            raise KeyError(f"fit_linucb: column {c!r} not in {df._columns}")
    mg = memory_guard or df._memory_guard
    d = len(cols)

    # v0.9.110b: estimate K for state_est (K * d^2 + K * d).
    # K is a DATA property, not a parameter (unlike iforest S/n_trees).
    # Strategy (chosen v0.9.110b, see DEC-032):
    #   1. k_max_hint provided -> use directly.
    #   2. else sample first 1000 rows, K_est = (max_arm+1) * 2 (2x safety).
    #   3. empty df -> K_est = 2.
    # SAFETY: batch_size=1000 sample is a probe only (one pass, cheap).
    #   Under-estimate of K is safe: growth check_state (below) fires
    #   before newA alloc. Over-estimate -> smaller batch, slower but safe.
    if k_max_hint is not None:
        k_est = int(k_max_hint)
    else:
        try:
            first = next(df._iter_filtered_batches(batch_size=1000))
        except StopIteration:
            first = None
        if first is None or first.num_rows == 0:
            k_est = 2
        else:
            import pyarrow.compute as pc
            m = pc.max(first.column(arm_col))
            m_val = int(m.as_py()) if m.is_valid and m.as_py() is not None else 0
            k_est = max(2, (m_val + 1) * 2)

    if batch_size is None:
        # state_est = persistent (A, b) + per-arm transients.
        # Formula v1 (predicted, verify by experiment):
        #   2 * batch * row_size              (X stack 1x + X[mask] 1x)
        #   K * d * d * f64                    (A state)
        #   K * d * f64                        (b state)
        #   d * d * f64                        (Xa.T @ Xa temp, one arm)
        #   d * f64                            (Xa.T @ r[mask] temp)
        state_est = (
            k_est * d * d * 8
            + k_est * d * 8
            + d * d * 8
            + d * 8
            + 512
        )
        row_size = mg.estimate_row_size_from_schema(df._dataset.schema)
        # v0.9.110c: expansion_factor=4.0 (coef_batch=3.18 measured;
        # ceil(3.18*1.15)=4 per AI_CONSTITUTION AP23 §5.1 "round up to
        # nearest int"). Guard over-estimates peak by ~25% (safe side:
        # refuse-at-guard rather than silent OOM, §2 p.6).
        batch_size = mg.get_batch_rows(
            row_size_bytes=row_size,
            expansion_factor=4.0,
            state_bytes=state_est,
        )
    else:
        batch_size = int(batch_size)

    A = None
    b = None
    K = 0
    n = 0
    for batch_idx, batch in enumerate(df._iter_filtered_batches(batch_size=batch_size)):
        mg.mark(f"b{batch_idx}.start")
        mg.check_batch(batch, name="linucb.fit", extra_factor=3.0)
        X = _stack_numeric_safe(batch, cols)
        mg.mark(f"b{batch_idx}.after_X")
        if np.isnan(X).any():
            raise ValueError("fit_linucb: nulls in features")
        # v0.9.110b: cast+to_numpy avoids to_pylist Python-object overhead.
        arms = batch.column(arm_col).cast(pa.int64(), safe=False).to_numpy(
            zero_copy_only=False)
        mg.mark(f"b{batch_idx}.after_arms")
        r = _stack_numeric_safe(batch, [reward_col]).ravel()
        mg.mark(f"b{batch_idx}.after_r")
        if np.isnan(r).any():
            raise ValueError("fit_linucb: nulls in reward")
        if arms.size and arms.min() < 0:
            raise ValueError("fit_linucb: arm ids must be >= 0")
        k_here = int(arms.max()) + 1 if arms.size else 0
        if k_here > K:
            # AP4 fix: check_state BEFORE newA alloc (was after).
            from cadw.core.yaml_formula_model import estimate_card_state_bytes
            mg.check_state(
                estimate_card_state_bytes("fit_linucb", df, d_override=d, k=k_here),
                name="linucb.state_grow",
            )
            newA = np.zeros((k_here, d, d), dtype=np.float64)
            newb = np.zeros((k_here, d), dtype=np.float64)
            if K:
                assert A is not None and b is not None
                newA[:K] = A
                newb[:K] = b
            A, b, K = newA, newb, k_here
            mg.mark(f"b{batch_idx}.after_grow")
        assert A is not None and b is not None
        for a in range(K):
            mask = arms == a
            if not mask.any():
                continue
            Xa = X[mask]
            A[a] += Xa.T @ Xa
            b[a] += Xa.T @ r[mask]
        mg.mark(f"b{batch_idx}.end")
        n += X.shape[0]
    if A is None or K == 0:
        raise ValueError("fit_linucb: no observations")
    A = A + float(l2) * np.eye(d)[None, :, :]
    model = LinUCBModel(A, b, cols, {"alpha": alpha, "l2": l2,
                                     "n_arms": K, "n_obs": n})
    log_fit("linucb", state_bytes=model.state_nbytes())
    return model

class LinUCB(Model):
    """Disjoint LinUCB contextual bandit step (Li et al., WWW 2010; Pattern A — inline).

    - fit(df, target=None) -> self: streams bandit logs over batches and
      accumulates per-arm ridge sufficient statistics `A_` `(K, d, d)` and
      `b_` `(K, d)` (`O(K * d^2 + K * d)` state, independent of `n`).
    - predict(df) -> CadwDataFrame: streams feature batches out-of-core and
      appends greedy UCB arm `{output_col}` (`int64`) and max UCB score
      `{score_col}` (`float64`).
    - to_dict() / from_dict(d) — JSON-compatible state serialization.
    """
    is_barrier = True
    cadw_function = "fit_linucb"

    __slots__ = (
        "_X_cols",
        "_arm_col",
        "_reward_col",
        "_alpha",
        "_l2",
        "_batch_size",
        "_k_max_hint",
        "_output_col",
        "_score_col",
        "_A",
        "_b",
        "_n_arms",
        "_n_obs",
    )

    def __init__(
        self,
        X_cols: Optional[Sequence[str] | str] = None,
        *,
        arm_col: str = "arm",
        reward_col: Optional[str] = "r",
        alpha: float = 1.0,
        l2: float = 1.0,
        batch_size: Optional[int] = None,
        k_max_hint: Optional[int] = None,
        output_col: str = "arm_pred",
        score_col: str = "ucb_score",
    ) -> None:
        if float(alpha) <= 0.0:
            raise ValueError("LinUCB: alpha must be > 0")
        if float(l2) <= 0.0:
            raise ValueError("LinUCB: l2 must be > 0")
        if k_max_hint is not None and int(k_max_hint) < 1:
            raise ValueError("LinUCB: k_max_hint must be >= 1")
        if isinstance(X_cols, str):
            self._X_cols: Optional[list[str]] = [X_cols]
        elif X_cols is not None:
            self._X_cols = list(X_cols)
        else:
            self._X_cols = None

        self._arm_col = str(arm_col)
        self._reward_col: Optional[str] = (
            str(reward_col) if reward_col is not None else None
        )
        self._alpha = float(alpha)
        self._l2 = float(l2)
        self._batch_size = batch_size
        self._k_max_hint: Optional[int] = (
            int(k_max_hint) if k_max_hint is not None else None
        )
        self._output_col = str(output_col)
        self._score_col = str(score_col)

        self._A: Optional[np.ndarray] = None
        self._b: Optional[np.ndarray] = None
        self._n_arms: int = 0
        self._n_obs: int = 0

    @property
    def A_(self) -> Optional[np.ndarray]:
        return self._A

    @property
    def b_(self) -> Optional[np.ndarray]:
        return self._b

    @property
    def n_arms_(self) -> int:
        return self._n_arms

    @property
    def n_obs_(self) -> int:
        return self._n_obs

    def _resolve_cols(self, df, target=None) -> tuple[list[str], str]:
        rew_c = self._reward_col if self._reward_col is not None else target
        if rew_c is None:
            raise ValueError("LinUCB: reward_col (or target) is required")
        if self._X_cols is not None:
            cols = list(self._X_cols)
        else:
            orig_schema = df._dataset.schema
            assert orig_schema is not None
            exclude = {self._arm_col, str(rew_c)}
            cols = []
            for c in df._columns:
                if c in exclude:
                    continue
                t = orig_schema.field(c).type
                if pa.types.is_integer(t) or pa.types.is_floating(t):
                    cols.append(c)
        if not cols:
            raise ValueError("LinUCB: X_cols must be non-empty")
        for c in cols + [self._arm_col, str(rew_c)]:
            if c not in df._columns:
                raise KeyError(f"LinUCB: column {c!r} not in {df._columns}")
        return cols, str(rew_c)

    def theta(self) -> np.ndarray:
        self._ensure_ready_for("theta")
        assert self._A is not None and self._b is not None
        K = self._n_arms
        th = np.empty_like(self._b)
        for a in range(K):
            th[a] = np.linalg.solve(self._A[a], self._b[a])
        return th

    def _ucb(self, X: np.ndarray, alpha: float) -> np.ndarray:
        assert self._A is not None and self._b is not None
        th = self.theta()
        K = len(th)
        mean = X @ th.T
        out = np.empty_like(mean)
        for a in range(K):
            Ainv = np.linalg.inv(self._A[a])
            tmp = X @ Ainv
            var = np.einsum("ij,ij->i", tmp, X)
            out[:, a] = mean[:, a] + alpha * np.sqrt(np.maximum(var, 0.0))
        return out

    def fit(self, df, target=None, *, memory_guard: Optional[MemoryGuard] = None):
        cols, rew_c = self._resolve_cols(df, target=target)
        self._X_cols = cols
        self._reward_col = rew_c
        mg = memory_guard if memory_guard is not None else getattr(df, "_memory_guard", None)

        model = fit_linucb(
            df,
            cols,
            arm_col=self._arm_col,
            reward_col=rew_c,
            alpha=self._alpha,
            l2=self._l2,
            memory_guard=mg,
            batch_size=self._batch_size,
            k_max_hint=self._k_max_hint,
        )
        self._A = np.asarray(model.A_, dtype=np.float64).copy()
        self._b = np.asarray(model.b_, dtype=np.float64).copy()
        self._n_arms = int(model.n_arms_)
        self._n_obs = int(model.params_.get("n_obs", 0))
        self._fitted_ = True
        return self

    def ucb_numpy(self, X: np.ndarray, alpha: Optional[float] = None) -> np.ndarray:
        self._ensure_ready_for("ucb_numpy")
        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        al = self._alpha if alpha is None else float(alpha)
        return self._ucb(arr, al)

    def predict_numpy(self, X: np.ndarray, alpha: Optional[float] = None) -> np.ndarray:
        self._ensure_ready_for("predict_numpy")
        scores = self.ucb_numpy(X, alpha=alpha)
        return np.argmax(scores, axis=1).astype(np.int64)

    def predict(self, df):
        self._ensure_ready_for("predict")
        assert self._X_cols is not None and self._A is not None and self._b is not None
        self._ensure_input_columns(self._X_cols, df._columns, operation="predict")

        orig_schema = df._dataset.schema
        assert orig_schema is not None
        out_fields = [orig_schema.field(c) for c in df._columns]
        out_fields.append(pa.field(self._output_col, pa.int64(), nullable=True))
        out_fields.append(pa.field(self._score_col, pa.float64(), nullable=True))
        out_schema = pa.schema(out_fields)

        cols = self._X_cols
        al = self._alpha
        mg = getattr(df, "_memory_guard", None)

        def _iter_pred():
            for b in df._iter_filtered_batches(batch_size=self._batch_size):
                if mg is not None and hasattr(mg, "check_batch"):
                    mg.check_batch(b, name="linucb.predict", extra_factor=3.0)
                scores_b = self._ucb(_stack_numeric_safe(b, cols), al)
                arms_b = np.argmax(scores_b, axis=1).astype(np.int64)
                max_sc_b = np.max(scores_b, axis=1).astype(np.float64)
                arrays = [b.column(c) for c in df._columns]
                arrays.append(pa.array(arms_b, type=pa.int64()))
                arrays.append(pa.array(max_sc_b, type=pa.float64()))
                yield pa.RecordBatch.from_arrays(arrays, schema=out_schema)

        new_ds = Dataset.from_batches(
            out_schema, _iter_pred(), df._new_dataset_dir()
        )
        return df.__class__(
            new_ds,
            memory_guard=df._memory_guard,
            spill_dir=df._spill_dir,
        )

    def estimate_state_bytes(self, dc) -> int:
        from cadw.core.yaml_formula_model import estimate_card_state_bytes

        d = len(self._X_cols) if self._X_cols is not None else max(1, len(dc.schema) - 2)
        k_est = self._n_arms if self._n_arms > 0 else (self._k_max_hint or 4)
        try:
            return int(
                estimate_card_state_bytes(
                    "fit_linucb", dc, d_override=d, k=k_est
                )
            )
        except KeyError:
            return int(k_est * d * d * 8 + k_est * d * 8 + 256)

    def state_bytes(self) -> int:
        if not self._fitted_ or self._A is None or self._b is None:
            return 0
        return int(self._A.nbytes + self._b.nbytes + 256)

    def to_dict(self) -> dict:
        return {
            "X_cols": self._X_cols,
            "arm_col": self._arm_col,
            "reward_col": self._reward_col,
            "alpha": self._alpha,
            "l2": self._l2,
            "batch_size": self._batch_size,
            "k_max_hint": self._k_max_hint,
            "output_col": self._output_col,
            "score_col": self._score_col,
            "n_arms": self._n_arms,
            "n_obs": self._n_obs,
            "A": self._A.tolist() if self._A is not None else None,
            "b": self._b.tolist() if self._b is not None else None,
            "fitted": bool(self._fitted_),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "LinUCB":
        obj = cls(
            X_cols=d.get("X_cols"),
            arm_col=d.get("arm_col", "arm"),
            reward_col=d.get("reward_col", "r"),
            alpha=d.get("alpha", 1.0),
            l2=d.get("l2", 1.0),
            batch_size=d.get("batch_size"),
            k_max_hint=d.get("k_max_hint"),
            output_col=d.get("output_col", "arm_pred"),
            score_col=d.get("score_col", "ucb_score"),
        )
        if d.get("fitted") and d.get("A") is not None and d.get("b") is not None:
            obj._A = np.asarray(d["A"], dtype=np.float64)
            obj._b = np.asarray(d["b"], dtype=np.float64)
            obj._n_arms = int(d.get("n_arms", len(obj._A)))
            obj._n_obs = int(d.get("n_obs", 0))
            obj._fitted_ = True
        return obj


def _register_linucb():
    """Register LinUCB with Pipeline step registry."""
    try:
        from cadw.pipeline import register_step_type
    except Exception:
        return
    try:
        register_step_type(LinUCB.__name__, LinUCB)
    except Exception:
        pass


_register_linucb()
