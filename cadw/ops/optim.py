"""Streaming optimization primitives (v0.9.89).

CADW-native streaming versions of classical training loops: state is
O(d * K) bytes (parameters + accumulators), independent of n.

Contrast with closed-form solutions (e.g. ridge via XTX = O(d^2)),
which force an arbitrary memory-driven cutoff on feature dimension d.
For wide-feature models (ROCKET with n_kernels=10000 → d=20000 →
XTX=3.2 GB), closed-form is a base-case violation
(METHODOLOGY_ALGORITHM_SELECTION.md §1.1).

See docs/ml_tools/METHODOLOGY_ALGORITHM_SELECTION.md §5 (planned
pattern 4: streaming SGD).
- v0.9.156: added grid_search + random_search (L14, P1).
  Consumers: GridSearch, RandomizedSearch (O_eda).
"""
from __future__ import annotations

from typing import Any, Callable, Sequence

from typing import Optional

import numpy as np

from cadw.core.memory_guard import MemoryGuard
from cadw.ops.numeric import sigmoid




def sgd_streaming(
    batch_stream,
    n_features: int,
    n_outputs: int,
    *,
    loss: str = "ridge",
    lam: float = 1.0,
    lr: float = 0.01,
    epochs: int = 30,
    beta: float = 0.9,
    eps: float = 1e-8,
    penalty_mask: Optional[np.ndarray] = None,
    use_rmsprop: bool = True,
    mg: Optional[MemoryGuard] = None,
    name: str = "sgd",
) -> np.ndarray:
    """Streaming SGD + RMSprop. Supports ridge and logistic loss.

    Returns W (n_outputs, d).

    Parameters
    ----------
    batch_stream : callable() -> iterator of (X_b, Y_b)
        X_b: (b, d) float64; Y_b: (b, K) float64 (one-hot or ±1).
        Called once for warm start, then `epochs` times for gradient
        steps. Each call must produce a fresh iterator.
    n_features : int
        Feature dimension d (user-chosen hyperparameter of the caller,
        NOT derived from n). SGD state is O(d), independent of d².
    n_outputs : int
        1 for binary (±1 target), K for one-vs-rest multiclass.

    Loss
    ----
    loss="ridge" (default):
        0.5 * mean((X W^T - Y)^2) + 0.5 * lam * ||W||^2
    loss="logistic":
        mean(-[Y * log(sigmoid(X W^T))
              + (1-Y) * log(1 - sigmoid(X W^T))])
        + 0.5 * lam * ||W||^2
        (Y_b expected in {0, 1}; for ±1 targets, caller transforms
        to 0/1 before passing to batch_stream.)

    Update (gradient-only difference; optimizer identical)
    ------
    z    = X_b @ W^T                           (b, K)
    pred = z (ridge) | sigmoid(z) (logistic)
    grad = (pred - Y_b).T @ X_b / b + lam * W  (K, d)
    h    = beta * h + (1-beta) * grad**2       (K, d)  [RMSprop]
    W   -= lr * grad / (sqrt(h) + eps)

    Warm start
    ----------
    ridge: W_0 = mean(Y^T X) over stream (one gradient step at W=0).
    logistic: W_0 = 0 (standard; mean(Y^T X) would saturate sigmoid
      for ±1 targets and 0/1 targets where class imbalance is high).

    Caller responsibility for lam
    -----------------------------
    To match a closed-form objective `sum_loss + α·||W||²`:
      ridge:    lam = α / n
      logistic: lam = α / n
    (Derivation: f/n where f = -sum_loss + α/2·||W||² gives
    -mean_loss + α/(2n)·||W||². SGD's lam/2·||W||² matches when
    lam = α/n in both cases. Earlier note "2·α/n" was incorrect
    — the factor-2 in logistic's objective is already folded into
    α/2 penalty scale; linear Ridge's alpha is on sum_sq not
    sum_sq/2, so both reduce to lam = α/n.)

    penalty_mask : np.ndarray, optional
        Shape (n_outputs, n_features) or (1, n_features). Multiplicative
        mask on the L2 penalty: grad += lam * W * penalty_mask.
        Use to exempt intercept (mask[:, 0] = 0). Default None → all
        parameters penalized.

    use_rmsprop : bool, default True
        True: RMSprop (h accumulator, per-param adaptive lr). Good for
        ridge (quadratic, well-scaled gradients) and default rocket.
        False: plain GD W -= lr*grad. Required for strongly-regularized
        logistic (RMSprop oscillates at amplitude ~lr when penalty
        dominates gradient; plain GD contracts geometrically at rate
        1 - lr*lam). See _fit_sgd_logistic.

    State
    -----
    W (K, d) + h (K, d) = 2 * K * d * 8 bytes.
    For d=20000, K=1: 320 KB. Independent of n and n_series.

    Determinism
    -----------
    Batch order in batch_stream determines SGD order. Same batch_stream
    → bit-identical result across runs (no random seed involved).
    """
    if loss not in ("ridge", "logistic"):
        raise ValueError(
            f"{name}: loss must be 'ridge' or 'logistic'; got {loss!r}")

    d = n_features
    W = np.zeros((n_outputs, d), dtype=np.float64)
    h = np.zeros((n_outputs, d), dtype=np.float64)
    if mg is not None:
        # Classifier state: W + h + small numpy overhead.
        mg.check_state(2 * d * n_outputs * 8 + d * 8,
                       name=name + ".classifier.state")

    if loss == "ridge":
        # Warm start: W_0 ≈ (1/n) X^T Y (one gradient step at W=0).
        n_seen = 0
        for X_b, Y_b in batch_stream():
            if mg is not None:
                mg.check_state(len(X_b) * d * 8 + n_outputs * d * 8,
                               name=name + ".warm")
            W += Y_b.T @ X_b
            n_seen += X_b.shape[0]
        if n_seen == 0:
            raise ValueError(f"{name}: empty feature stream")
        W /= float(n_seen)
    else:  # logistic — no warm start (Y^T X would saturate sigmoid
           # for ±1 targets or imbalanced 0/1 targets)
        n_seen = 0
        for X_b, _ in batch_stream():
            n_seen += X_b.shape[0]
        if n_seen == 0:
            raise ValueError(f"{name}: empty feature stream")

    for _epoch in range(epochs):
        for X_b, Y_b in batch_stream():
            if mg is not None:
                # Transients: pred (b,K), grad (K,d), h update (K,d).
                # Estimate 3 * (K*d + b*K) * 8 bytes.
                mg.check_state(3 * (n_outputs * d + len(X_b) * n_outputs) * 8,
                               name=name + ".batch")
            z = X_b @ W.T                              # (b, K)
            if loss == "ridge":
                pred = z
            else:  # logistic
                pred = sigmoid(z)
            grad = (pred - Y_b).T @ X_b / max(len(X_b), 1)
            if penalty_mask is not None:
                grad = grad + lam * W * penalty_mask
            else:
                grad = grad + lam * W
            if use_rmsprop:
                h = beta * h + (1.0 - beta) * grad * grad
                W -= lr * grad / (np.sqrt(h) + eps)
            else:
                # Plain GD. Strongly-regularized logistic: RMSprop
                # oscillates at amplitude ~lr (adaptive denominator
                # can't resolve small grads). Plain GD contracts
                # geometrically (rate 1 - lr*lam).
                W -= lr * grad
    return W


# ============================================================================
# Hyperparameter search (v0.9.156, P1 L14)
# ============================================================================

def grid_search(
    param_grid: dict,
    scorer,
    *,
    maximize: bool = True,
    memory_guard=None,
) -> dict:
    """Exhaustive grid search over param combinations.

    Args:
      param_grid: dict[param_name] -> list of candidate values.
      scorer: callable(params_dict) -> float. Called once per combination.
      maximize: True -> pick max(score); False -> min(score).
      memory_guard: optional; checked before storing results (n_combos *
                    ~200 B). Very large grids should be chunked by caller.

    Returns:
      dict with keys:
        best_params: dict, best combination found
        best_score:  float
        results:     list[dict] of {params: dict, score: float}
                     (ordered lexicographically by param names)

    Raises:
      ValueError: empty grid, empty value list, or memory limit exceeded.

    Complexity: n_combos = prod(len(v) for v in param_grid.values()).
    Score computed n_combos times, O(1) state per call.
    """
    if not param_grid:
        raise ValueError("grid_search: param_grid must be non-empty")
    param_names = sorted(param_grid.keys())
    for name in param_names:
        vals = param_grid[name]
        if not hasattr(vals, "__iter__"):
            raise ValueError(f"grid_search: {name} values must be iterable")
        if not list(vals):
            raise ValueError(f"grid_search: {name} has empty value list")

    # Cartesian product
    import itertools
    value_lists = [list(param_grid[n]) for n in param_names]
    total = 1
    for vl in value_lists:
        total *= len(vl)

    if memory_guard is not None:
        memory_guard.check_state(total * 200 + 256, name="grid_search.results")

    results = []
    best_params = None
    best_score = None
    for combo in itertools.product(*value_lists):
        params = dict(zip(param_names, combo))
        score = float(scorer(params))
        results.append({"params": params, "score": score})
        if best_score is None or (
                (maximize and score > best_score)
                or (not maximize and score < best_score)):
            best_score = score
            best_params = params

    return {
        "best_params": best_params,
        "best_score": best_score,
        "results": results,
    }


def random_search(
    param_dist: dict,
    scorer,
    *,
    n_iter: int = 10,
    maximize: bool = True,
    seed: int = 0,
    memory_guard=None,
) -> dict:
    """Random search over param distributions.

    Args:
      param_dist: dict[param_name] -> distribution spec, one of:
        - tuple (a, b):  uniform sample. int if both a, b are ints
                        (rng.integers(a, b+1) inclusive); float otherwise
                        (rng.uniform(a, b)).
        - list:          categorical sample via rng.choice.
        - callable:      rng -> value (advanced custom).
      scorer: callable(params_dict) -> float.
      n_iter: number of samples.
      maximize: True -> pick max(score); False -> min(score).
      seed: RNG seed (reproducibility).
      memory_guard: optional; checked before storing results.

    Returns:
      Same dict schema as grid_search.

    Raises:
      ValueError: empty param_dist, invalid spec, n_iter < 1.
    """
    import numpy as np
    if not param_dist:
        raise ValueError("random_search: param_dist must be non-empty")
    if n_iter < 1:
        raise ValueError(f"random_search: n_iter must be >= 1; got {n_iter}")
    if memory_guard is not None:
        memory_guard.check_state(n_iter * 200 + 256, name="random_search.results")

    rng = np.random.default_rng(seed)
    param_names = sorted(param_dist.keys())
    results = []
    best_params = None
    best_score = None

    for _ in range(n_iter):
        params = {}
        for name in param_names:
            spec = param_dist[name]
            if callable(spec):
                params[name] = spec(rng)
            elif isinstance(spec, tuple) and len(spec) == 2:
                a, b = spec
                if isinstance(a, int) and isinstance(b, int):
                    params[name] = int(rng.integers(a, b + 1))
                else:
                    params[name] = float(rng.uniform(float(a), float(b)))
            elif isinstance(spec, (list, np.ndarray)):
                options = list(spec)
                if not options:
                    raise ValueError(
                        f"random_search: {name} has empty value list")
                idx = int(rng.integers(0, len(options)))
                params[name] = options[idx]
            else:
                raise ValueError(
                    f"random_search: {name} spec must be tuple(a,b), "
                    f"list, or callable; got {type(spec).__name__}")

        score = float(scorer(params))
        results.append({"params": params, "score": score})
        if best_score is None or (
                (maximize and score > best_score)
                or (not maximize and score < best_score)):
            best_score = score
            best_params = params

    return {
        "best_params": best_params,
        "best_score": best_score,
        "results": results,
    }


import pyarrow as _pa
from cadw.ops.reduce import ReduceOp as _ReduceOp
from cadw.ops.batch import column_to_float64 as _col_f64


def _stack_and_validate_binary(batch: _pa.RecordBatch, feature_cols, target_col):
    X = np.column_stack([_col_f64(batch, c) for c in feature_cols])
    y = _col_f64(batch, target_col)
    mask = ~np.isnan(X).any(axis=1) & ~np.isnan(y) & ((y == 0.0) | (y == 1.0))
    return X[mask], y[mask]


class LogisticGradOp(_ReduceOp):

    def batch_memory_factor(self) -> float:
        # 3*batch (X_parts + X + X_masked in _stack_and_validate)
        # + 1*batch allocator; hess adds 4*d^2 separately
        return 4.0


    def __init__(
        self,
        feature_cols: Sequence[str],
        target_col: str,
        beta: np.ndarray,
    ) -> None:
        if not feature_cols:
            raise ValueError("LogisticGradOp: feature_cols must be non-empty")
        self.feature_cols = list(feature_cols)
        self.target_col = target_col
        self.d = len(self.feature_cols) + 1  # + intercept
        self.beta = np.asarray(beta, dtype=np.float64)
        if self.beta.shape != (self.d,):
            raise ValueError(
                f"LogisticGradOp: beta shape {self.beta.shape}, "
                f"expected ({self.d},)"
            )

    def init(self):
        return (
            0,                                # n_valid
            np.zeros(self.d, dtype=np.float64),
            np.zeros((self.d, self.d), dtype=np.float64),
            0.0,                              # log-likelihood
        )

    def update(self, state, batch):
        n, grad, hess, ll = state
        X, y = _stack_and_validate_binary(batch, self.feature_cols, self.target_col)
        if X.shape[0] == 0:
            return state
        X_aug = np.column_stack([np.ones(X.shape[0]), X])  # (B, d)
        # O2b (v0.9.107, DEC-019): X no longer needed once X_aug exists.
        # Frees 1× batch × d; peak in update drops 3× -> 2× batch.
        # Measured: coef a 3.05 -> 2.0.
        del X
        z = X_aug @ self.beta                              # (B,)
        # Numerically stable sigmoid
        p = 0.5 * (1.0 + np.tanh(0.5 * z))                 # (B,)
        w = p * (1.0 - p)                                  # (B,)
        # Grad / hess
        grad_new = X_aug.T @ (p - y)
        hess_new = (X_aug * w[:, None]).T @ X_aug
        # Log-likelihood (clip for numerical stability)
        eps = 1e-15
        p_clip = np.clip(p, eps, 1.0 - eps)
        ll_new = float(
            (y * np.log(p_clip) + (1.0 - y) * np.log(1.0 - p_clip)).sum()
        )
        return (
            n + X_aug.shape[0],   # was X.shape[0] (O2b: X released)
            grad + grad_new,
            hess + hess_new,
            ll + ll_new,
        )

    def merge(self, a, b):
        return (
            a[0] + b[0],
            a[1] + b[1],
            a[2] + b[2],
            a[3] + b[3],
        )

    def state_nbytes(self, state):
        n, grad, hess, ll = state
        return int(grad.nbytes + hess.nbytes + 8 + 8)

    def estimate_state_nbytes(self):
        d = self.d
        return 8 + 8 * d + 8 * d * d + 8

    def finalize(self, state):
        n, grad, hess, ll = state
        return {
            "n": int(n), "grad": grad, "hess": hess, "ll": float(ll),
        }




def minimize_lbfgs(
    fun_and_grad,
    x0: np.ndarray,
    *,
    max_iter: int = 200,
    tol: float = 1e-6,
    m_history: int = 10,
) -> tuple[np.ndarray, float, int, bool]:
    """Two-loop L-BFGS quasi-Newton optimizer with Armijo backtracking (bounded O(m*d) RAM)."""
    x = np.asarray(x0, dtype=np.float64).copy()
    f, g = fun_and_grad(x)
    f = float(f)
    g = np.asarray(g, dtype=np.float64)
    s_hist: list[np.ndarray] = []
    y_hist: list[np.ndarray] = []
    rho_hist: list[float] = []

    for it in range(1, int(max_iter) + 1):
        g_norm = float(np.max(np.abs(g)))
        if not np.isfinite(g_norm) or g_norm <= tol:
            return x, f, it - 1, True

        q = g.copy()
        k_len = len(s_hist)
        alphas = [0.0] * k_len
        for i in range(k_len - 1, -1, -1):
            a_i = rho_hist[i] * float(np.dot(s_hist[i], q))
            alphas[i] = a_i
            q = q - a_i * y_hist[i]

        if k_len > 0:
            gamma = float(np.dot(s_hist[-1], y_hist[-1])) / max(float(np.dot(y_hist[-1], y_hist[-1])), 1e-18)
        else:
            gamma = 1.0 / max(g_norm, 1.0)
        r = gamma * q

        for i in range(k_len):
            beta_i = rho_hist[i] * float(np.dot(y_hist[i], r))
            r = r + s_hist[i] * (alphas[i] - beta_i)

        d_dir = -r
        dg = float(np.dot(d_dir, g))
        if dg >= 0.0:
            d_dir = -g
            dg = -float(np.dot(g, g))
            s_hist.clear(); y_hist.clear(); rho_hist.clear()

        step = 1.0
        f_new, g_new, x_new = f, g, x
        accepted = False
        for _ in range(30):
            x_try = x + step * d_dir
            f_try, g_try = fun_and_grad(x_try)
            f_try = float(f_try)
            if np.isfinite(f_try) and f_try <= f + 1e-4 * step * dg:
                x_new, f_new, g_new = x_try, f_try, np.asarray(g_try, dtype=np.float64)
                accepted = True
                break
            step *= 0.5

        if not accepted:
            return x, f, it, False

        s_k = x_new - x
        y_k = g_new - g
        sy = float(np.dot(s_k, y_k))
        if sy > 1e-14 * float(np.linalg.norm(s_k)) * float(np.linalg.norm(y_k)):
            if len(s_hist) >= m_history:
                s_hist.pop(0); y_hist.pop(0); rho_hist.pop(0)
            s_hist.append(s_k)
            y_hist.append(y_k)
            rho_hist.append(1.0 / sy)

        if abs(f - f_new) <= tol * max(1.0, abs(f)):
            return x_new, f_new, it, True
        x, f, g = x_new, f_new, g_new

    return x, f, int(max_iter), False

def minimize_slbfgs(
    batch_iter_fn,
    x0: np.ndarray,
    *,
    epochs: int = 4,
    lr: float = 0.08,
    m_history: int = 10,
    hessian_period: int = 5,
    damping: float = 0.2,
    tol: float = 1e-6,
) -> tuple[np.ndarray, float, int, bool]:
    """Stochastic L-BFGS (oLBFGS / SQN) with Powell damping over streaming mini-batches."""
    x = np.asarray(x0, dtype=np.float64).copy()
    s_hist: list[np.ndarray] = []
    y_hist: list[np.ndarray] = []
    rho_hist: list[float] = []
    step_t = 0
    last_loss = float("inf")
    prev_x_anchor = x.copy()
    prev_g_anchor: Optional[np.ndarray] = None

    for ep in range(int(epochs)):
        ep_loss = 0.0
        ep_batches = 0
        lr_ep = float(lr) / (1.0 + 0.15 * ep)
        for batch_fg in batch_iter_fn():
            step_t += 1
            loss_b, g_b = batch_fg(x)
            loss_b = float(loss_b)
            g_b = np.asarray(g_b, dtype=np.float64)
            ep_loss += loss_b
            ep_batches += 1

            g_norm = float(np.max(np.abs(g_b)))
            if not np.isfinite(g_norm) or g_norm <= tol:
                return x, loss_b, step_t, True

            # Two-loop L-BFGS curvature scaling
            q = g_b.copy()
            k_len = len(s_hist)
            alphas = [0.0] * k_len
            for i in range(k_len - 1, -1, -1):
                a_i = rho_hist[i] * float(np.dot(s_hist[i], q))
                alphas[i] = a_i
                q = q - a_i * y_hist[i]

            if k_len > 0:
                gamma = float(np.dot(s_hist[-1], y_hist[-1])) / max(float(np.dot(y_hist[-1], y_hist[-1])), 1e-18)
            else:
                gamma = 1.0 / max(g_norm, 1.0)
            r = gamma * q
            for i in range(k_len):
                beta_i = rho_hist[i] * float(np.dot(y_hist[i], r))
                r = r + s_hist[i] * (alphas[i] - beta_i)

            # Update curvature pair every hessian_period steps on the same batch
            if step_t % max(1, int(hessian_period)) == 0:
                if prev_g_anchor is not None:
                    s_k = x - prev_x_anchor
                    y_k = g_b - prev_g_anchor
                    ss = float(np.dot(s_k, s_k))
                    sy = float(np.dot(s_k, y_k))
                    if ss > 1e-18:
                        # Powell damping ensures positive definiteness under stochastic noise
                        if sy < damping * ss:
                            theta = (1.0 - damping) * ss / max(ss - sy, 1e-18)
                            y_k = theta * y_k + (1.0 - theta) * s_k
                            sy = float(np.dot(s_k, y_k))
                        if sy > 1e-14:
                            if len(s_hist) >= m_history:
                                s_hist.pop(0); y_hist.pop(0); rho_hist.pop(0)
                            s_hist.append(s_k)
                            y_hist.append(y_k)
                            rho_hist.append(1.0 / sy)
                prev_x_anchor = x.copy()
                prev_g_anchor = g_b.copy()

            step_vec = lr_ep * r
            step_norm = float(np.linalg.norm(step_vec))
            if step_norm > 2.0:
                step_vec *= 2.0 / step_norm
            x = x - step_vec

        if ep_batches > 0:
            last_loss = ep_loss / float(ep_batches)

    return x, last_loss, step_t, True

class FTRLOptimizer:
    """Follow-The-Regularized-Leader (McMahan et al. 2013) streaming O(d) sparse/online solver."""

    def __init__(self, dim: int, *, alpha: float = 0.1, beta: float = 1.0, l1: float = 1e-3, l2: float = 1e-3) -> None:
        self.dim = int(dim)
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.l1 = float(l1)
        self.l2 = float(l2)
        self.z = np.zeros(self.dim, dtype=np.float64)
        self.n = np.zeros(self.dim, dtype=np.float64)
        self.w = np.zeros(self.dim, dtype=np.float64)

    def weights(self) -> np.ndarray:
        abs_z = np.abs(self.z)
        active = abs_z > self.l1
        w = np.zeros(self.dim, dtype=np.float64)
        if np.any(active):
            denom = (self.beta + np.sqrt(self.n[active])) / self.alpha + self.l2
            w[active] = -(self.z[active] - np.sign(self.z[active]) * self.l1) / denom
        self.w = w
        return w

    def step(self, grad: np.ndarray) -> np.ndarray:
        w = self.weights()
        g = np.asarray(grad, dtype=np.float64)
        sigma = (np.sqrt(self.n + g * g) - np.sqrt(self.n)) / self.alpha
        self.z += g - sigma * w
        self.n += g * g
        return self.weights()

def minimize_frank_wolfe(
    fun_and_grad,
    dim: int,
    *,
    max_iter: int = 200,
    tol: float = 1e-6,
    scale: float = 1.0,
) -> tuple[np.ndarray, float, int]:
    """Conditional Gradient (Frank-Wolfe) over the probability simplex {w >= 0, sum(w) == scale}."""
    d = int(dim)
    x = np.full(d, float(scale) / max(1, d), dtype=np.float64)
    f_val = float("inf")
    for it in range(1, int(max_iter) + 1):
        f_val, g = fun_and_grad(x)
        f_val = float(f_val)
        g = np.asarray(g, dtype=np.float64)
        j_min = int(np.argmin(g))
        s = np.zeros(d, dtype=np.float64)
        s[j_min] = float(scale)
        gap = float(np.dot(g, x - s))
        if gap <= tol:
            return x, f_val, it
        gamma = 2.0 / (it + 2.0)
        x = (1.0 - gamma) * x + gamma * s
    return x, f_val, int(max_iter)

def minimize_nelder_mead(
    fun,
    x0: np.ndarray,
    *,
    max_iter: int = 300,
    tol: float = 1e-6,
    step: float = 0.1,
) -> tuple[np.ndarray, float, int]:
    """Derivative-free Nelder-Mead simplex optimizer in pure NumPy (for non-smooth thresholds/objectives)."""
    x_init = np.asarray(x0, dtype=np.float64).copy()
    d = x_init.size
    simplex = np.vstack([x_init] + [x_init + np.eye(d)[i] * (step if abs(x_init[i]) < 1e-8 else step * abs(x_init[i])) for i in range(d)])
    f_vals = np.array([float(fun(v)) for v in simplex], dtype=np.float64)

    for it in range(1, int(max_iter) + 1):
        order = np.argsort(f_vals)
        simplex = simplex[order]
        f_vals = f_vals[order]
        if float(np.max(np.abs(f_vals[1:] - f_vals[0]))) <= tol and float(np.max(np.abs(simplex[1:] - simplex[0]))) <= tol:
            return simplex[0], float(f_vals[0]), it
        centroid = np.mean(simplex[:-1], axis=0)
        x_r = centroid + (centroid - simplex[-1])
        f_r = float(fun(x_r))
        if f_vals[0] <= f_r < f_vals[-2]:
            simplex[-1], f_vals[-1] = x_r, f_r
        elif f_r < f_vals[0]:
            x_e = centroid + 2.0 * (x_r - centroid)
            f_e = float(fun(x_e))
            if f_e < f_r:
                simplex[-1], f_vals[-1] = x_e, f_e
            else:
                simplex[-1], f_vals[-1] = x_r, f_r
        else:
            x_c = centroid + 0.5 * (simplex[-1] - centroid)
            f_c = float(fun(x_c))
            if f_c < f_vals[-1]:
                simplex[-1], f_vals[-1] = x_c, f_c
            else:
                for i in range(1, d + 1):
                    simplex[i] = simplex[0] + 0.5 * (simplex[i] - simplex[0])
                    f_vals[i] = float(fun(simplex[i]))
    order = np.argsort(f_vals)
    return simplex[order[0]], float(f_vals[order[0]]), int(max_iter)

def solve_lp_simplex(
    c: np.ndarray,
    *,
    A_ub: Optional[np.ndarray] = None,
    b_ub: Optional[np.ndarray] = None,
    A_eq: Optional[np.ndarray] = None,
    b_eq: Optional[np.ndarray] = None,
    lower: Optional[np.ndarray] = None,
    upper: Optional[np.ndarray] = None,
    maximize: bool = False,
    max_iter: int = 5000,
    tol: float = 1e-9,
) -> tuple[np.ndarray, float, bool, str]:
    """Two-phase tableau simplex LP solver with Bland's anti-cycling rule (pure NumPy)."""
    c_vec = np.asarray(c, dtype=np.float64).ravel()
    n = c_vec.size
    if n == 0:
        return np.empty(0, dtype=np.float64), 0.0, True, "empty"

    obj_c = -c_vec if maximize else c_vec.copy()
    lo = np.zeros(n, dtype=np.float64) if lower is None else np.asarray(lower, dtype=np.float64).ravel().copy()
    hi = np.full(n, np.inf, dtype=np.float64) if upper is None else np.asarray(upper, dtype=np.float64).ravel().copy()
    if np.any(lo > hi + tol):
        return np.zeros(n, dtype=np.float64), float("nan"), False, "infeasible bounds"

    rows_A: list[np.ndarray] = []
    rows_b: list[float] = []
    rows_type: list[int] = []  # -1 for <=, 0 for ==, +1 for >=

    if A_ub is not None and b_ub is not None and len(b_ub) > 0:
        Au = np.asarray(A_ub, dtype=np.float64)
        bu = np.asarray(b_ub, dtype=np.float64).ravel() - Au @ lo
        for i in range(Au.shape[0]):
            rows_A.append(Au[i].copy())
            rows_b.append(float(bu[i]))
            rows_type.append(-1)

    if A_eq is not None and b_eq is not None and len(b_eq) > 0:
        Ae = np.asarray(A_eq, dtype=np.float64)
        be = np.asarray(b_eq, dtype=np.float64).ravel() - Ae @ lo
        for i in range(Ae.shape[0]):
            rows_A.append(Ae[i].copy())
            rows_b.append(float(be[i]))
            rows_type.append(0)

    for j in range(n):
        if np.isfinite(hi[j]):
            row = np.zeros(n, dtype=np.float64)
            row[j] = 1.0
            rows_A.append(row)
            rows_b.append(float(hi[j] - lo[j]))
            rows_type.append(-1)

    m = len(rows_A)
    if m == 0:
        if np.any(obj_c < -tol):
            return np.zeros(n, dtype=np.float64), float("nan"), False, "unbounded"
        x_opt = lo.copy()
        return x_opt, float(np.dot(c_vec, x_opt)), True, "optimal"

    for i in range(m):
        if rows_b[i] < 0.0:
            rows_A[i] = -rows_A[i]
            rows_b[i] = -rows_b[i]
            rows_type[i] = -rows_type[i]

    A_mat = np.vstack(rows_A)
    b_vec = np.array(rows_b, dtype=np.float64)
    extra_cols: list[np.ndarray] = []
    art_indices: list[int] = []
    basis = np.empty(m, dtype=np.int64)
    col_idx = n

    for i in range(m):
        rt = rows_type[i]
        if rt == -1:
            col = np.zeros(m, dtype=np.float64); col[i] = 1.0
            extra_cols.append(col); basis[i] = col_idx; col_idx += 1
        elif rt == 1:
            col_s = np.zeros(m, dtype=np.float64); col_s[i] = -1.0
            extra_cols.append(col_s); col_idx += 1
            col_a = np.zeros(m, dtype=np.float64); col_a[i] = 1.0
            extra_cols.append(col_a); basis[i] = col_idx; art_indices.append(col_idx); col_idx += 1
        else:
            col_a = np.zeros(m, dtype=np.float64); col_a[i] = 1.0
            extra_cols.append(col_a); basis[i] = col_idx; art_indices.append(col_idx); col_idx += 1

    M_full = np.column_stack([A_mat] + extra_cols) if extra_cols else A_mat
    n_tot = M_full.shape[1]

    def _run_simplex(tab: np.ndarray, bas: np.ndarray, n_vars: int) -> tuple[bool, str]:
        for _ in range(int(max_iter)):
            rc = tab[-1, :n_vars]
            entering_candidates = np.flatnonzero(rc < -tol)
            if entering_candidates.size == 0:
                return True, "optimal"
            enter = int(entering_candidates[0])
            col_e = tab[:-1, enter]
            pos_mask = col_e > tol
            if not np.any(pos_mask):
                return False, "unbounded"
            ratios = np.where(pos_mask, tab[:-1, -1] / np.where(pos_mask, col_e, 1.0), np.inf)
            min_r = float(np.min(ratios))
            leave_cands = np.flatnonzero(np.abs(ratios - min_r) <= tol)
            leave = int(leave_cands[np.argmin(bas[leave_cands])])
            piv = tab[leave, enter]
            tab[leave, :] /= piv
            for r_i in range(tab.shape[0]):
                if r_i != leave and abs(tab[r_i, enter]) > 0.0:
                    tab[r_i, :] -= tab[r_i, enter] * tab[leave, :]
            bas[leave] = enter
        return False, "max_iter"

    if art_indices:
        tab1 = np.zeros((m + 1, n_tot + 1), dtype=np.float64)
        tab1[:m, :n_tot] = M_full
        tab1[:m, -1] = b_vec
        for a_idx in art_indices:
            tab1[-1, a_idx] = 1.0
        for i in range(m):
            if basis[i] in art_indices:
                tab1[-1, :] -= tab1[i, :]
        ok1, msg1 = _run_simplex(tab1, basis, n_tot)
        if not ok1 or abs(tab1[-1, -1]) > 1e-6:
            return np.zeros(n, dtype=np.float64), float("nan"), False, f"infeasible ({msg1})"
        keep_cols = [j for j in range(n_tot) if j not in set(art_indices)]
        col_remap = {old_j: new_j for new_j, old_j in enumerate(keep_cols)}
        n_clean = len(keep_cols)
        tab2 = np.zeros((m + 1, n_clean + 1), dtype=np.float64)
        tab2[:m, :n_clean] = tab1[:m, keep_cols]
        tab2[:m, -1] = tab1[:m, -1]
        for i in range(m):
            if basis[i] in col_remap:
                basis[i] = col_remap[basis[i]]
    else:
        n_clean = n_tot
        tab2 = np.zeros((m + 1, n_clean + 1), dtype=np.float64)
        tab2[:m, :n_clean] = M_full
        tab2[:m, -1] = b_vec

    tab2[-1, :n] = obj_c
    for i in range(m):
        b_col = basis[i]
        if b_col < n and abs(tab2[-1, b_col]) > 0.0:
            tab2[-1, :] -= tab2[-1, b_col] * tab2[i, :]

    ok2, msg2 = _run_simplex(tab2, basis, n_clean)
    if not ok2:
        return np.zeros(n, dtype=np.float64), float("nan"), False, msg2

    y_sol = np.zeros(n_clean, dtype=np.float64)
    for i in range(m):
        y_sol[basis[i]] = max(0.0, float(tab2[i, -1]))
    x_opt = np.clip(lo + y_sol[:n], lo, hi)
    return x_opt, float(np.dot(c_vec, x_opt)), True, "optimal"

def solve_qp_admm(
    c: np.ndarray,
    *,
    Q_diag: Optional[np.ndarray] = None,
    Q_mat: Optional[np.ndarray] = None,
    A_ub: Optional[np.ndarray] = None,
    b_ub: Optional[np.ndarray] = None,
    A_eq: Optional[np.ndarray] = None,
    b_eq: Optional[np.ndarray] = None,
    lower: Optional[np.ndarray] = None,
    upper: Optional[np.ndarray] = None,
    maximize: bool = False,
    rho: float = 1.0,
    max_iter: int = 800,
    tol: float = 1e-6,
) -> tuple[np.ndarray, float, bool, str]:
    """General convex QP solver via ADMM: opt 0.5 x^T Q x + c^T x s.t. A_ub x <= b_ub, A_eq x = b_eq, lo <= x <= hi."""
    c_vec = np.asarray(c, dtype=np.float64).ravel()
    n = c_vec.size
    if n == 0:
        return np.empty(0, dtype=np.float64), 0.0, True, "empty"

    q_lin = -c_vec if maximize else c_vec.copy()
    lo = np.full(n, -np.inf, dtype=np.float64) if lower is None else np.asarray(lower, dtype=np.float64).ravel()
    hi = np.full(n, np.inf, dtype=np.float64) if upper is None else np.asarray(upper, dtype=np.float64).ravel()

    g_list: list[np.ndarray] = []
    h_list: list[float] = []
    if A_ub is not None and b_ub is not None and len(b_ub) > 0:
        Au = np.asarray(A_ub, dtype=np.float64)
        bu = np.asarray(b_ub, dtype=np.float64).ravel()
        for i in range(Au.shape[0]):
            g_list.append(Au[i]); h_list.append(float(bu[i]))
    for j in range(n):
        if np.isfinite(hi[j]):
            r = np.zeros(n, dtype=np.float64); r[j] = 1.0
            g_list.append(r); h_list.append(float(hi[j]))
        if np.isfinite(lo[j]):
            r = np.zeros(n, dtype=np.float64); r[j] = -1.0
            g_list.append(r); h_list.append(float(-lo[j]))

    has_ub = len(g_list) > 0
    G = np.vstack(g_list) if has_ub else np.zeros((0, n), dtype=np.float64)
    h = np.array(h_list, dtype=np.float64) if has_ub else np.zeros(0, dtype=np.float64)

    has_eq = A_eq is not None and b_eq is not None and len(b_eq) > 0
    Ae = np.asarray(A_eq, dtype=np.float64) if has_eq else np.zeros((0, n), dtype=np.float64)
    be = np.asarray(b_eq, dtype=np.float64).ravel() if has_eq else np.zeros(0, dtype=np.float64)

    P = np.zeros((n, n), dtype=np.float64)
    if Q_diag is not None:
        P[np.diag_indices(n)] += np.maximum(0.0, np.asarray(Q_diag, dtype=np.float64).ravel())
    if Q_mat is not None:
        Qm = np.asarray(Q_mat, dtype=np.float64)
        P += (-Qm if maximize else Qm)

    M_kkt = P.copy()
    M_kkt[np.diag_indices(n)] += 1e-8
    if has_ub:
        M_kkt += rho * (G.T @ G)
    if has_eq:
        M_kkt += rho * (Ae.T @ Ae)
    L_chol = np.linalg.cholesky(M_kkt)

    x = np.clip(np.zeros(n, dtype=np.float64), lo, hi)
    s = np.maximum(0.0, h - G @ x) if has_ub else np.zeros(0, dtype=np.float64)
    u_ub = np.zeros_like(s)
    u_eq = np.zeros_like(be)

    for _ in range(int(max_iter)):
        rhs = -q_lin.copy()
        if has_ub:
            rhs += rho * (G.T @ (h - s - u_ub))
        if has_eq:
            rhs += rho * (Ae.T @ (be - u_eq))
        x_next = np.linalg.solve(L_chol.T, np.linalg.solve(L_chol, rhs))

        r_pri = 0.0
        if has_ub:
            gx = G @ x_next
            s_next = np.maximum(0.0, h - gx - u_ub)
            res_u = gx + s_next - h
            u_ub = u_ub + res_u
            r_pri = max(r_pri, float(np.max(np.abs(res_u))))
            s = s_next
        if has_eq:
            res_e = Ae @ x_next - be
            u_eq = u_eq + res_e
            r_pri = max(r_pri, float(np.max(np.abs(res_e))))

        step_diff = float(np.max(np.abs(x_next - x)))
        x = x_next
        if max(r_pri, step_diff) <= tol:
            break

    x = np.clip(x, lo, hi)
    quad_term = 0.5 * float(x @ P @ x)
    obj_val = float(np.dot(c_vec, x)) - quad_term if maximize else float(np.dot(c_vec, x)) + quad_term
    return x, obj_val, True, "optimal"


def solve_milp_highs(
    c: np.ndarray,
    *,
    A_ub: Optional[np.ndarray] = None,
    b_ub: Optional[np.ndarray] = None,
    A_eq: Optional[np.ndarray] = None,
    b_eq: Optional[np.ndarray] = None,
    lower: Optional[np.ndarray] = None,
    upper: Optional[np.ndarray] = None,
    integrality: str | np.ndarray = "binary",
    maximize: bool = True,
    time_limit: Optional[float] = 30.0,
) -> tuple[np.ndarray, float, bool, str]:
    """Mixed-Integer Linear Programming wrapper over HiGHS (scipy.optimize.milp)."""
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import csc_matrix

    c_vec = np.asarray(c, dtype=np.float64).ravel()
    n = c_vec.size
    if n == 0:
        return np.empty(0, dtype=np.float64), 0.0, True, "empty"
    obj_c = -c_vec if maximize else c_vec.copy()
    lo = np.zeros(n, dtype=np.float64) if lower is None else np.asarray(lower, dtype=np.float64).ravel()
    hi = np.ones(n, dtype=np.float64) if upper is None else np.asarray(upper, dtype=np.float64).ravel()

    if isinstance(integrality, str):
        int_code = 1 if integrality in ("binary", "integer") else 0
        int_arr = np.full(n, int_code, dtype=np.float64)
    else:
        int_arr = np.asarray(integrality, dtype=np.float64).ravel()

    constraints = []
    if A_ub is not None and b_ub is not None and len(b_ub) > 0:
        Au = csc_matrix(np.asarray(A_ub, dtype=np.float64))
        bu = np.asarray(b_ub, dtype=np.float64).ravel()
        lb_u: Any = np.full_like(bu, -np.inf); ub_u: Any = bu
        constraints.append(LinearConstraint(Au, lb_u, ub_u))
    if A_eq is not None and b_eq is not None and len(b_eq) > 0:
        Ae = csc_matrix(np.asarray(A_eq, dtype=np.float64))
        be = np.asarray(b_eq, dtype=np.float64).ravel()
        be_a: Any = be
        constraints.append(LinearConstraint(Ae, be_a, be_a))

    opts: dict[str, Any] = {}
    if time_limit is not None:
        opts["time_limit"] = float(time_limit)
    lo_a: Any = lo; hi_a: Any = hi
    res = milp(c=obj_c, integrality=int_arr, bounds=Bounds(lo_a, hi_a), constraints=constraints, options=opts)
    if not res.success or res.x is None:
        return np.zeros(n, dtype=np.float64), float("nan"), False, str(res.message)
    x_sol = np.asarray(res.x, dtype=np.float64)
    if np.any(int_arr > 0):
        x_sol = np.round(x_sol)
    return x_sol, float(np.dot(c_vec, x_sol)), True, "optimal"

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
