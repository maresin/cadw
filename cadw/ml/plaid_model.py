"""Plaid biclustering (Lazzeroni & Owen 2002, deterministic ALS).

Model: A_ij = sum_l theta_ijl + eps_ij
  theta_ijl = mu_l + alpha_il + beta_jl (row i, col j in layer l)
  theta_ijl = 0                         (otherwise)

Reference: Lazzeroni & Owen 2002, "Plaid models for gene expression
data", Statistica Sinica 12:61-86.

CADW implements a DETERMINISTIC ALS variant of the original Bayesian
MCMC approach (which is stochastic and slow). The additive layer
decomposition is faithful; the inference (ALS vs MCMC) differs.
Documented as "deterministic ALS" in every API call.

Algorithm:
  1. Materialize A (r, c) f64.
  2. residual R = A
  3. For layer l = 0..max_layers-1:
     a. seed = argmax |R|. If |R[seed]| < threshold, break.
     b. R_l = {seed_row}, C_l = {seed_col}. Expand until stable:
        - for each row i not in R_l: if mean|R[i, C_l]| > threshold,
          add i
        - for each col j not in C_l: if mean|R[R_l, j]| > threshold,
          add j
     c. ALS fit (mu, alpha, beta) on R[np.ix_(R_l, C_l)] with
        re-centering per iter. max_als_iters, tol.
     d. theta_l = mu + alpha[:,None] + beta[None,:] on R_l x C_l.
     e. R[np.ix_(R_l, C_l)] -= theta_l
     f. Stop if |R_l| < min_rows OR |C_l| < min_cols OR reduction < tol.
  4. Return layers.

OOC (Pattern #3 intrinsic — iterative dense):
  - A + residual (r*c f64 each): bounded_by_domain {r*c: 1e8}
  - Per-layer ALS: dense submatrix — intrinsic
  - refuse_at_guard {min(r,c): 500}
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np
import pyarrow as pa

from cadw.core.memory_guard import (
    MemoryGuard, MemoryLimitExceeded)
from cadw.core.warnings import SlowOperationWarning
from cadw.dataset import Dataset
from cadw.ml._logging import log_fit
from cadw.steps.base import Model


_MAX_RC_INTRINSIC = 100_000_000  # 1e8; A + R = 1.6 GB f64
_MAX_MIN_RC = 500                # per-layer ALS refuses above


from cadw.ops.batch import batch_to_float64_matrix as _batch_to_X


@dataclass
class PlaidLayer:
    """One layer in Plaid decomposition.

    rows_: tuple[int] — row indices in layer
    cols_: tuple[int] — col indices in layer
    mu_: float
    alpha_: np.ndarray — per-row offsets, shape (len(rows_),)
    beta_: np.ndarray  — per-col offsets, shape (len(cols_),)
    """
    rows_: tuple = ()
    cols_: tuple = ()
    mu_: float = 0.0
    alpha_: Optional[np.ndarray] = None
    beta_: Optional[np.ndarray] = None

    def nbytes(self) -> int:
        sz = 8 + 8  # mu
        if self.alpha_ is not None:
            sz += int(self.alpha_.nbytes)
        if self.beta_ is not None:
            sz += int(self.beta_.nbytes)
        sz += len(self.rows_) * 8 + len(self.cols_) * 8
        return int(sz)


@dataclass
class PlaidResult:
    """Plaid biclustering fit result.

    layers_: list[PlaidLayer]
    A_shape: (r, c)
    n_layers_: len(layers_)
    residual_norm_: ||A - sum_l theta_l||_F
    """
    layers_: list = field(default_factory=list)
    A_shape: tuple = ()
    n_layers_: int = 0
    residual_norm_: float = 0.0
    threshold_: float = 0.5
    max_als_iters_: int = 10

    def state_nbytes(self) -> int:
        sz = 256
        for layer in self.layers_:
            sz += layer.nbytes()
        return int(sz)

    def to_dict(self) -> dict:
        return {
            "A_shape": tuple(self.A_shape),
            "n_layers": int(self.n_layers_),
            "residual_norm": float(self.residual_norm_),
            "threshold": float(self.threshold_),
            "max_als_iters": int(self.max_als_iters_),
            "layers": [
                {"rows": len(l.rows_), "cols": len(l.cols_),
                 "mu": float(l.mu_)}
                for l in self.layers_
            ],
        }


def _als_fit_submatrix(R_sub, max_iters, tol):
    """Fit mu + alpha_i + beta_j to R_sub via alternating LS.

    Returns (mu, alpha, beta). Model:
      R_sub[i,j] ≈ mu + alpha[i] + beta[j]
    with constraint sum(alpha)=0, sum(beta)=0 (absorbed into mu).
    """
    n_r, n_c = R_sub.shape
    if n_r == 0 or n_c == 0:
        return 0.0, np.zeros(n_r), np.zeros(n_c)
    mu = float(R_sub.mean())
    alpha = np.zeros(n_r, dtype=np.float64)
    beta = np.zeros(n_c, dtype=np.float64)
    for _ in range(int(max_iters)):
        alpha_old = alpha.copy()
        beta_old = beta.copy()
        # Fix beta, solve alpha: alpha[i] = mean_j(R - mu - beta)
        alpha = (R_sub - mu - beta[None, :]).mean(axis=1)
        # Fix alpha, solve beta
        beta = (R_sub - mu - alpha[:, None]).mean(axis=0)
        # Re-center (absorb into mu)
        mu_new = mu + float(alpha.mean()) + float(beta.mean())
        alpha -= alpha.mean()
        beta -= beta.mean()
        mu = mu_new
        if (np.linalg.norm(alpha - alpha_old) < tol and
                np.linalg.norm(beta - beta_old) < tol):
            break
    return mu, alpha, beta


def _expand_layer(R, seed_i, seed_j, threshold, min_rows, min_cols,
                   max_expand_iters=100):
    """Grow layer from seed via mean|R| > threshold criterion."""
    r, c = R.shape
    R_l = {seed_i}
    C_l = {seed_j}
    for _ in range(max_expand_iters):
        size_before = len(R_l) + len(C_l)
        # Add rows
        C_list = sorted(C_l)
        sub = np.abs(R[:, C_list])
        row_means = sub.mean(axis=1)
        for i in range(r):
            if i not in R_l and row_means[i] > threshold:
                R_l.add(i)
        # Add cols
        R_list = sorted(R_l)
        sub = np.abs(R[R_list, :])
        col_means = sub.mean(axis=0)
        for j in range(c):
            if j not in C_l and col_means[j] > threshold:
                C_l.add(j)
        if len(R_l) + len(C_l) == size_before:
            break
    return tuple(sorted(R_l)), tuple(sorted(C_l))


def fit_plaid_model(
    df,
    X_cols,
    *,
    max_layers: int = 10,
    min_rows: int = 2,
    min_cols: int = 2,
    threshold: float = 0.5,
    max_als_iters: int = 10,
    tol: float = 1e-4,
    batch_size: Optional[int] = None,
    memory_guard: Optional[MemoryGuard] = None,
) -> PlaidResult:
    """Plaid biclustering (Lazzeroni & Owen 2002, deterministic ALS).

    Args:
      df: CadwDataFrame with numeric X_cols.
      X_cols: list[str].
      max_layers: maximum layers (default 10).
      min_rows, min_cols: minimum layer size (default 2x2).
      threshold: |mean R| cutoff for layer expansion (default 0.5).
      max_als_iters: ALS iterations per layer (default 10).
      tol: ALS convergence tolerance (default 1e-4).
      batch_size, memory_guard: standard.

    Returns PlaidResult with layers_.

    OOC (Pattern #3 intrinsic):
      - A + residual (r*c f64 each): bounded_by_domain {r*c: 1e8}.
      - Per-layer ALS: dense submatrix — intrinsic.
      - refuse_above {min(r,c): 500}.
      - SlowOperationWarning at est > 60s.

    Raises ValueError/KeyError/MemoryLimitExceeded.
    """
    if not X_cols:
        raise ValueError("fit_plaid_model: X_cols is empty")
    X_cols = list(X_cols)
    if max_layers < 1:
        raise ValueError(
            f"fit_plaid_model: max_layers must be >= 1; got {max_layers}")
    if min_rows < 1 or min_cols < 1:
        raise ValueError(
            f"fit_plaid_model: min_rows/min_cols must be >= 1; got "
            f"({min_rows}, {min_cols})")
    if max_als_iters < 1:
        raise ValueError(
            f"fit_plaid_model: max_als_iters must be >= 1; got "
            f"{max_als_iters}")
    missing = [c for c in X_cols if c not in df.columns]
    if missing:
        raise KeyError(
            f"fit_plaid_model: columns missing: {missing}")

    mg = memory_guard or getattr(df, "_memory_guard", None)
    r = int(df.count())
    c = len(X_cols)
    if r < 1 or c < 1:
        raise ValueError(f"need r>=1 and c>=1; got r={r}, c={c}")

    # Intrinsic bound: min(r, c) > 500 -> refuse (per-layer ALS slow)
    if min(r, c) > _MAX_MIN_RC:
        raise MemoryLimitExceeded(
            f"fit_plaid_model: min(r={r}, c={c})={min(r,c)} > "
            f"{_MAX_MIN_RC} (per-layer ALS on dense submatrix; "
            f"O(r*c*max_als_iters) intrinsic). Options: (a) subsample "
            f"rows/cols; (b) reduce max_layers; (c) use Bimax (binary) "
            f"or SpectralBiclustering.",
            model="PlaidModel", params={"r": r, "c": c,
                                        "min_rc": min(r, c)})

    # A + residual: 2 * r * c * 8
    A_bytes = r * c * 8
    state_est = 2 * A_bytes + 256
    if mg is not None and hasattr(mg, "check_state"):
        mg.check_state(state_est, name="plaid.state")

    if batch_size is None:
        batch_size = max(1, min(r, 1000))
    batch_size = max(1, min(int(batch_size), r))

    # AP22 slow-op warning
    est_iters = min(2 ** min(r, c), max_layers * max_als_iters * 10)
    est_time_s = est_iters * r * c / 1e7
    if est_time_s > 60.0:
        import warnings as _w
        _w.warn(
            f"fit_plaid_model: r={r}, c={c}, max_layers={max_layers}, "
            f"max_als_iters={max_als_iters}; estimated ~{est_time_s:.0f}s "
            f"(>{60.0:.0f}s). Options: (a) reduce max_layers; "
            f"(b) reduce max_als_iters; (c) subsample df.",
            SlowOperationWarning,
            stacklevel=2)

    # Pass 1: materialize A
    A_parts = []
    for b in df._iter_filtered_batches(batch_size=batch_size):
        if mg is not None and hasattr(mg, "check_batch"):
            mg.check_batch(b, name="plaid.A", extra_factor=2.0)
        A_parts.append(_batch_to_X(b, X_cols))
    A = (np.vstack(A_parts) if len(A_parts) > 1
         else A_parts[0] if A_parts else np.empty((0, c)))
    if A.shape != (r, c):
        raise RuntimeError(f"A shape mismatch: {A.shape} != ({r},{c})")
    if np.isnan(A).any():
        raise ValueError(
            "fit_plaid_model: A contains NaN; impute first")

    # Pass 2: iterative ALS layers
    R = A.copy()
    layers = []
    for _ in range(int(max_layers)):
        # Find seed = argmax|R|
        abs_R = np.abs(R)
        flat_idx = int(np.argmax(abs_R))
        seed_i, seed_j = np.unravel_index(flat_idx, R.shape)
        if abs_R[seed_i, seed_j] < threshold:
            break  # no significant residual left

        # Expand layer
        R_l, C_l = _expand_layer(
            R, seed_i, seed_j, threshold, min_rows, min_cols)
        if len(R_l) < min_rows or len(C_l) < min_cols:
            break

        # ALS fit
        sub = R[np.ix_(R_l, C_l)]
        mu, alpha, beta = _als_fit_submatrix(sub, max_als_iters, tol)

        # Reduction check
        theta = mu + alpha[:, None] + beta[None, :]
        reduction = float(np.sum(sub * theta))
        if abs(reduction) < tol * len(R_l) * len(C_l):
            break

        # Update residual
        R[np.ix_(R_l, C_l)] -= theta

        layers.append(PlaidLayer(
            rows_=R_l, cols_=C_l,
            mu_=float(mu),
            alpha_=alpha.copy(),
            beta_=beta.copy(),
        ))

    residual_norm = float(np.linalg.norm(R))

    result = PlaidResult(
        layers_=layers,
        A_shape=(int(r), int(c)),
        n_layers_=len(layers),
        residual_norm_=residual_norm,
        threshold_=float(threshold),
        max_als_iters_=int(max_als_iters),
    )

    try:
        log_fit("plaid_model", state_bytes=result.state_nbytes())
    except Exception:
        pass

    return result

class Plaid(Model):
    """Plaid biclustering step (Lazzeroni & Owen 2002, deterministic ALS; Pattern A — inline).

    - fit(df, target=None) -> self: fits additive Plaid layers `theta_ijl = mu_l + alpha_il + beta_jl`
      via deterministic alternating least squares (`layers_`, `residual_norm_`).
    - predict(df) -> CadwDataFrame: streams batches out-of-core, computes layer activation
      scores `{layer_prefix}_{0..L-1}` (`float64`) and dominant bicluster assignment
      `{output_col}` (`int64`, `-1` when no layer exceeds threshold).
    - to_dict() / from_dict(d) — JSON-compatible state serialization.
    """
    is_barrier = True
    cadw_function = "fit_plaid_model"

    __slots__ = (
        "_X_cols",
        "_max_layers",
        "_min_rows",
        "_min_cols",
        "_threshold",
        "_max_als_iters",
        "_tol",
        "_batch_size",
        "_output_col",
        "_layer_prefix",
        "_layers",
        "_A_shape",
        "_residual_norm",
    )

    def __init__(
        self,
        X_cols: Optional[Sequence[str] | str] = None,
        *,
        max_layers: int = 10,
        min_rows: int = 2,
        min_cols: int = 2,
        threshold: float = 0.5,
        max_als_iters: int = 10,
        tol: float = 1e-4,
        batch_size: Optional[int] = None,
        output_col: str = "bicluster",
        layer_prefix: str = "plaid_layer",
    ) -> None:
        if int(max_layers) < 1:
            raise ValueError(f"Plaid: max_layers must be >= 1; got {max_layers}")
        if int(min_rows) < 1 or int(min_cols) < 1:
            raise ValueError(
                f"Plaid: min_rows/min_cols must be >= 1; got ({min_rows}, {min_cols})"
            )
        if int(max_als_iters) < 1:
            raise ValueError(
                f"Plaid: max_als_iters must be >= 1; got {max_als_iters}"
            )
        if isinstance(X_cols, str):
            self._X_cols: Optional[list[str]] = [X_cols]
        elif X_cols is not None:
            self._X_cols = list(X_cols)
        else:
            self._X_cols = None

        self._max_layers = int(max_layers)
        self._min_rows = int(min_rows)
        self._min_cols = int(min_cols)
        self._threshold = float(threshold)
        self._max_als_iters = int(max_als_iters)
        self._tol = float(tol)
        self._batch_size = batch_size
        self._output_col = str(output_col)
        self._layer_prefix = str(layer_prefix)

        self._layers: list[PlaidLayer] = []
        self._A_shape: tuple[int, int] = (0, 0)
        self._residual_norm: float = 0.0

    @property
    def layers_(self) -> list[PlaidLayer]:
        return list(self._layers)

    @property
    def n_layers_(self) -> int:
        return len(self._layers)

    @property
    def residual_norm_(self) -> float:
        return self._residual_norm

    def _resolve_cols(self, df, target=None) -> list[str]:
        if self._X_cols is not None:
            cols = list(self._X_cols)
        else:
            orig_schema = df._dataset.schema
            assert orig_schema is not None
            cols = []
            for c in df._columns:
                if target is not None and c == target:
                    continue
                t = orig_schema.field(c).type
                if pa.types.is_integer(t) or pa.types.is_floating(t):
                    cols.append(c)
        if not cols:
            raise ValueError("Plaid: X_cols is empty")
        return cols

    def fit(self, df, target=None, *, memory_guard: Optional[MemoryGuard] = None):
        cols = self._resolve_cols(df, target=target)
        self._X_cols = cols
        mg = memory_guard if memory_guard is not None else getattr(df, "_memory_guard", None)

        res = fit_plaid_model(
            df,
            cols,
            max_layers=self._max_layers,
            min_rows=self._min_rows,
            min_cols=self._min_cols,
            threshold=self._threshold,
            max_als_iters=self._max_als_iters,
            tol=self._tol,
            batch_size=self._batch_size,
            memory_guard=mg,
        )
        self._layers = [
            PlaidLayer(
                rows_=tuple(layer.rows_),
                cols_=tuple(layer.cols_),
                mu_=float(layer.mu_),
                alpha_=np.asarray(layer.alpha_, dtype=np.float64).copy()
                if layer.alpha_ is not None
                else None,
                beta_=np.asarray(layer.beta_, dtype=np.float64).copy()
                if layer.beta_ is not None
                else None,
            )
            for layer in res.layers_
        ]
        self._A_shape = (int(res.A_shape.item(0)) if isinstance(res.A_shape, np.ndarray) else int(res.A_shape[0]),
                         int(res.A_shape.item(1)) if isinstance(res.A_shape, np.ndarray) else int(res.A_shape[1]))
        self._residual_norm = float(res.residual_norm_)
        self._fitted_ = True
        return self

    def _layer_scores_np(self, X: np.ndarray) -> np.ndarray:
        n = len(X)
        L = len(self._layers)
        if L == 0:
            return np.zeros((n, 1), dtype=np.float64)
        scores = np.zeros((n, L), dtype=np.float64)
        for idx_l, layer in enumerate(self._layers):
            col_idx = np.asarray(layer.cols_, dtype=np.int64)
            if col_idx.size == 0:
                continue
            sub = X[:, col_idx]
            if layer.beta_ is not None and len(layer.beta_) == col_idx.size:
                prof = float(layer.mu_) + np.asarray(layer.beta_, dtype=np.float64)
                denom = float(np.linalg.norm(prof))
                if denom > 1e-12:
                    scores[:, idx_l] = (sub @ prof) / denom
                else:
                    scores[:, idx_l] = sub.mean(axis=1)
            else:
                scores[:, idx_l] = sub.mean(axis=1)
        return scores

    def predict_numpy(self, X: np.ndarray) -> np.ndarray:
        self._ensure_ready_for("predict_numpy")
        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        if len(self._layers) == 0:
            return np.full(len(arr), -1, dtype=np.int64)
        sc = self._layer_scores_np(arr)
        best_idx = np.argmax(sc, axis=1).astype(np.int64)
        best_val = np.max(sc, axis=1)
        return np.where(best_val >= self._threshold, best_idx, -1).astype(np.int64)

    def predict(self, df):
        self._ensure_ready_for("predict")
        assert self._X_cols is not None
        self._ensure_input_columns(self._X_cols, df._columns, operation="predict")

        L = len(self._layers)
        n_score_cols = max(1, L)
        orig_schema = df._dataset.schema
        assert orig_schema is not None
        out_fields = [orig_schema.field(c) for c in df._columns]
        out_fields.append(pa.field(self._output_col, pa.int64(), nullable=True))
        for j in range(n_score_cols):
            out_fields.append(
                pa.field(f"{self._layer_prefix}_{j}", pa.float64(), nullable=True)
            )
        out_schema = pa.schema(out_fields)

        cols = self._X_cols
        thr = self._threshold
        mg = getattr(df, "_memory_guard", None)

        def _iter_pred():
            for b in df._iter_filtered_batches(batch_size=self._batch_size):
                if mg is not None and hasattr(mg, "check_batch"):
                    mg.check_batch(b, name="plaid.predict", extra_factor=2.0)
                X_b = _batch_to_X(b, cols)
                sc_b = self._layer_scores_np(X_b)
                if L == 0:
                    lab_b = np.full(len(X_b), -1, dtype=np.int64)
                else:
                    best_idx = np.argmax(sc_b, axis=1).astype(np.int64)
                    best_val = np.max(sc_b, axis=1)
                    lab_b = np.where(best_val >= thr, best_idx, -1).astype(np.int64)
                arrays = [b.column(c) for c in df._columns]
                arrays.append(pa.array(lab_b, type=pa.int64()))
                for j in range(n_score_cols):
                    arrays.append(pa.array(sc_b[:, j], type=pa.float64()))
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

        d = len(self._X_cols) if self._X_cols is not None else max(1, len(dc.schema))
        try:
            return int(
                estimate_card_state_bytes("fit_plaid_model", dc, d_override=d)
            )
        except KeyError:
            return int(2 * max(1, dc.n_rows) * d * 8 + 256)

    def state_bytes(self) -> int:
        if not self._fitted_:
            return 0
        sz = 256
        for layer in self._layers:
            sz += layer.nbytes()
        return int(sz)

    def to_dict(self) -> dict:
        return {
            "X_cols": self._X_cols,
            "max_layers": self._max_layers,
            "min_rows": self._min_rows,
            "min_cols": self._min_cols,
            "threshold": self._threshold,
            "max_als_iters": self._max_als_iters,
            "tol": self._tol,
            "batch_size": self._batch_size,
            "output_col": self._output_col,
            "layer_prefix": self._layer_prefix,
            "A_shape": list(self._A_shape),
            "residual_norm": float(self._residual_norm),
            "layers": [
                {
                    "rows": [int(r) for r in layer.rows_],
                    "cols": [int(c) for c in layer.cols_],
                    "mu": float(layer.mu_),
                    "alpha": layer.alpha_.tolist() if layer.alpha_ is not None else None,
                    "beta": layer.beta_.tolist() if layer.beta_ is not None else None,
                }
                for layer in self._layers
            ],
            "fitted": bool(self._fitted_),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Plaid":
        obj = cls(
            X_cols=d.get("X_cols"),
            max_layers=d.get("max_layers", 10),
            min_rows=d.get("min_rows", 2),
            min_cols=d.get("min_cols", 2),
            threshold=d.get("threshold", 0.5),
            max_als_iters=d.get("max_als_iters", 10),
            tol=d.get("tol", 1e-4),
            batch_size=d.get("batch_size"),
            output_col=d.get("output_col", "bicluster"),
            layer_prefix=d.get("layer_prefix", "plaid_layer"),
        )
        if d.get("fitted"):
            layers: list[PlaidLayer] = []
            for ld in d.get("layers", []):
                layers.append(
                    PlaidLayer(
                        rows_=tuple(int(r) for r in ld.get("rows", [])),
                        cols_=tuple(int(c) for c in ld.get("cols", [])),
                        mu_=float(ld.get("mu", 0.0)),
                        alpha_=(
                            np.asarray(ld["alpha"], dtype=np.float64)
                            if ld.get("alpha") is not None
                            else None
                        ),
                        beta_=(
                            np.asarray(ld["beta"], dtype=np.float64)
                            if ld.get("beta") is not None
                            else None
                        ),
                    )
                )
            obj._layers = layers
            ash = d.get("A_shape", [0, 0])
            obj._A_shape = (int(ash[0]), int(ash[1])) if len(ash) == 2 else (0, 0)
            obj._residual_norm = float(d.get("residual_norm", 0.0))
            obj._fitted_ = True
        return obj


def _register_plaid():
    """Register Plaid with Pipeline step registry."""
    try:
        from cadw.pipeline import register_step_type
    except Exception:
        return
    try:
        register_step_type(Plaid.__name__, Plaid)
    except Exception:
        pass


_register_plaid()
