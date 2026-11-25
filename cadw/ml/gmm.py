"""GMM density estimation (D.6.8, Phase D, v0.9.31).

Reference: Dempster, Laird, Rubin, *Maximum Likelihood from Incomplete
Data via the EM Algorithm*, JRSS-B 39(1), 1977. See sklearn.mixture.
GaussianMixture (BSD) for the standard API and validation.
Design: docs/decisions/d6_8_gmm_density.md.

Bounded-sample EM: reservoir sample of `max_samples` rows (default
10k), standard EM on the sample. State = O(k*d), independent of N;
scoring is per-batch with check_batch. True per-batch streaming EM
is a future D.6.x item (roadmap).
Diagonal covariance only (full cov is a future D.6.x item).
"""
from __future__ import annotations

import math
from typing import Optional, Sequence

import numpy as np
import pyarrow as pa

from cadw.core.memory_guard import MemoryGuard
from cadw.core.spill import SpillBuffer, AutoResult
from cadw.dataset import Dataset
from cadw.steps.base import Model

from cadw.ops.stats import log_gauss_diag as _log_gauss_diag, gmm_responsibilities as _responsibilities

class GMMModel:
    """Fitted Gaussian Mixture Model (diagonal covariance)."""

    def __init__(self, weights, means, covars, feature_names, n_iter, converged, log_lik):
        self.weights_ = np.asarray(weights, dtype=np.float64)
        self.means_ = np.asarray(means, dtype=np.float64)
        self.covariances_ = np.asarray(covars, dtype=np.float64)
        self.feature_names_ = list(feature_names)
        self.n_components_ = self.weights_.shape[0]
        self.n_iter_ = int(n_iter)
        self.converged_ = bool(converged)
        self.log_likelihood_ = float(log_lik)
        self.fitted_ = True

    def to_dict(self) -> dict:
        return {
            "weights": self.weights_.tolist(),
            "means": self.means_.tolist(),
            "covariances": self.covariances_.tolist(),
            "feature_names": list(self.feature_names_),
            "n_iter": int(self.n_iter_),
            "converged": bool(self.converged_),
            "log_likelihood": float(self.log_likelihood_),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "GMMModel":
        return cls(
            weights=np.asarray(d["weights"], dtype=np.float64),
            means=np.asarray(d["means"], dtype=np.float64),
            covars=np.asarray(d["covariances"], dtype=np.float64),
            feature_names=d["feature_names"],
            n_iter=int(d.get("n_iter", 0)),
            converged=bool(d.get("converged", True)),
            log_lik=float(d.get("log_likelihood", 0.0)),
        )

    def score_samples_numpy(self, X: np.ndarray) -> np.ndarray:
        """Compute per-sample log-likelihood directly on a 2D numpy matrix."""
        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        mask = ~np.isnan(arr).any(axis=1)
        out = np.full(len(arr), np.nan, dtype=np.float64)
        if mask.any():
            _, ll = _responsibilities(
                arr[mask], self.weights_, self.means_, self.covariances_
            )
            out[mask] = ll
        return out

    def predict_numpy(self, X: np.ndarray) -> np.ndarray:
        """Predict component labels directly on a 2D numpy matrix."""
        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        mask = ~np.isnan(arr).any(axis=1)
        out = np.full(len(arr), -1, dtype=np.int64)
        if mask.any():
            r, _ = _responsibilities(
                arr[mask], self.weights_, self.means_, self.covariances_
            )
            out[mask] = np.argmax(r, axis=1)
        return out

    def state_nbytes(self) -> int:
        return int((self.weights_.size + self.means_.size + self.covariances_.size) * 8)

    def _dense_batch(self, b, cols, mg):
        mg.check_batch(b, name="gmm.score_batch", extra_factor=3.0)
        arrays = []
        for c in cols:
            arr = b.column(c)
            if not (pa.types.is_integer(arr.type) or pa.types.is_floating(arr.type)):
                raise TypeError(f"gmm: column {c!r} must be numeric; got {arr.type}")
            arrays.append(arr.cast(pa.float64(), safe=False).to_numpy(zero_copy_only=False))
        return np.column_stack(arrays)

    def score_samples(self, df, X_cols=None, memory_guard=None, *,
                      output: str = "auto",
                      batch_size: "int | None" = None):
        """v0.9.95 (BREAKING): unified CadwDataFrame return. output=
        selects storage strategy only.
        Column: ["log_likelihood"].
        """
        if output not in ("memory", "auto", "disk"):
            raise ValueError(
                f"gmm.score_samples: output must be 'memory', 'auto' "
                f"or 'disk'; got {output!r}")
        cols = list(X_cols) if X_cols is not None else self.feature_names_
        mg = memory_guard or MemoryGuard(max_memory_mb=64)
        schema = pa.schema([("log_likelihood", pa.float64())])

        # v0.9.110g: derive batch_size for streaming predict (OOC).
        if batch_size is None:
            row_size = mg.estimate_row_size_from_schema(df._dataset.schema)
            batch_size = mg.get_batch_rows(
                row_size_bytes=row_size,
                expansion_factor=3.0,
                state_bytes=0,
            )
        else:
            batch_size = int(batch_size)

        if output == "memory":
            ll_parts: list[np.ndarray] = []
        else:
            buf = SpillBuffer(guard=mg, schema=schema, name="gmm.score",
                              spill_ratio=0.0 if output == "disk" else 0.5)

        for b in df._iter_filtered_batches(batch_size=batch_size):
            X = self._dense_batch(b, cols, mg)
            mask = ~np.isnan(X).any(axis=1)
            out = np.full(X.shape[0], np.nan, dtype=np.float64)
            if mask.any():
                _, ll = _responsibilities(X[mask], self.weights_, self.means_, self.covariances_)
                out[mask] = ll
            if output == "memory":
                ll_parts.append(out)
            else:
                rb = pa.RecordBatch.from_arrays(
                    [pa.array(out, type=pa.float64())], schema=schema)
                buf.write_batch(rb)

        if output == "memory":
            arr = np.concatenate(ll_parts) if ll_parts else np.zeros(0)
            raw = pa.table({"log_likelihood": pa.array(arr, type=pa.float64())})
        else:
            raw = buf.finalize()

        from cadw.dataframe import CadwDataFrame
        return CadwDataFrame.from_producer_result(
            raw, col_names=["log_likelihood"], memory_guard=mg)

    def score(self, df, X_cols=None, memory_guard=None, *,
              batch_size: "int | None" = None) -> float:
        """Mean log-likelihood (scalar)."""
        t = self.score_samples(df, X_cols, memory_guard,
                               batch_size=batch_size)
        total = 0.0
        count = 0
        for b in t._iter_filtered_batches():
            arr = b.column("log_likelihood").to_numpy(zero_copy_only=False)
            total += float(np.sum(arr))
            count += int(arr.size)
        return float(total / count) if count > 0 else 0.0

    def predict(self, df, X_cols=None, memory_guard=None, *,
                output: str = "auto",
                batch_size: "int | None" = None):
        """v0.9.95 (BREAKING): unified CadwDataFrame return. output=
        selects storage strategy only.
        Column: ["cluster"] (int64; -1 for null rows).
        """
        if output not in ("memory", "auto", "disk"):
            raise ValueError(
                f"gmm.predict: output must be 'memory', 'auto' or "
                f"'disk'; got {output!r}")
        cols = list(X_cols) if X_cols is not None else self.feature_names_
        mg = memory_guard or MemoryGuard(max_memory_mb=64)
        schema = pa.schema([("cluster", pa.int64())])

        # v0.9.110g: derive batch_size for streaming predict (OOC).
        if batch_size is None:
            row_size = mg.estimate_row_size_from_schema(df._dataset.schema)
            batch_size = mg.get_batch_rows(
                row_size_bytes=row_size,
                expansion_factor=3.0,
                state_bytes=0,
            )
        else:
            batch_size = int(batch_size)

        if output == "memory":
            lab_parts: list[np.ndarray] = []
        else:
            buf = SpillBuffer(guard=mg, schema=schema, name="gmm.predict",
                              spill_ratio=0.0 if output == "disk" else 0.5)

        for b in df._iter_filtered_batches(batch_size=batch_size):
            X = self._dense_batch(b, cols, mg)
            mask = ~np.isnan(X).any(axis=1)
            out = np.full(X.shape[0], -1, dtype=np.int64)
            if mask.any():
                r, _ = _responsibilities(X[mask], self.weights_, self.means_, self.covariances_)
                out[mask] = np.argmax(r, axis=1)
            if output == "memory":
                lab_parts.append(out)
            else:
                rb = pa.RecordBatch.from_arrays(
                    [pa.array(out, type=pa.int64())], schema=schema)
                buf.write_batch(rb)

        if output == "memory":
            arr = np.concatenate(lab_parts) if lab_parts else np.zeros(0, dtype=np.int64)
            raw = pa.table({"cluster": pa.array(arr, type=pa.int64())})
        else:
            raw = buf.finalize()

        from cadw.dataframe import CadwDataFrame
        return CadwDataFrame.from_producer_result(
            raw, col_names=["cluster"], memory_guard=mg)


def _kmeanspp_init(X, k, rng):
    n, d = X.shape
    idx = rng.randint(0, n)
    centers = [X[idx].copy()]
    d2 = np.sum((X - centers[0])**2, axis=1)
    for _ in range(1, k):
        p = d2 / d2.sum()
        idx = int(rng.choice(n, p=p))
        centers.append(X[idx].copy())
        d2 = np.minimum(d2, np.sum((X - centers[-1])**2, axis=1))
    return np.asarray(centers)


def fit_gmm(df, X_cols, *, n_components=3, max_iter=100, tol=1e-4,
            reg_covar=1e-6, max_samples=10_000,
            random_state=None, memory_guard=None,
            batch_size: "int | None" = None) -> GMMModel:
    """Fit a diagonal-covariance GMM via out-of-core EM.

    EM uses a bounded reservoir sample of `max_samples` rows (default
    10k) to run M-steps; per-iteration E-step would need O(N) counts
    otherwise. State = O(k*d) weights+means+variances — independent of N.

    OOC: batch_size=None -> auto-derived. Peak = kmeans++ temp
    (2*S*d*f64) + M-step temp (2*S*d*f64) + reservoir (S*d*f64)
    = 3*S*d*f64, where S=min(n, max_samples). Plus batch term.
    """
    if not X_cols:
        raise ValueError("fit_gmm: X_cols must be non-empty")
    if n_components < 1:
        raise ValueError("fit_gmm: n_components must be >= 1")
    if max_samples < n_components:
        raise ValueError(f"fit_gmm: max_samples ({max_samples}) < n_components ({n_components})")

    mg = memory_guard or MemoryGuard(max_memory_mb=64)
    cols = list(X_cols)
    rng = np.random.RandomState(0 if random_state is None else int(random_state))

    # v0.9.110g: derive batch_size (OOC). state_est:
    #   sample buffer (S*d*f64)              held during EM
    #   + EM M-step temp (4*S*d*f64)         diff + 3 intermediates in cov update
    #   = 5*S*d*f64
    #   + state_nbytes (k*(1+2d)*f64) + 256
    # get_batch_rows adds expansion_factor=3.0 for batch term (coef 2.0
    # physical: arrays list + column_stack; ceil(2.0*1.15)=3.0).
    S = int(max_samples)
    if batch_size is None:
        state_est = (
            5 * S * len(cols) * 8
            + n_components * (1 + 2 * len(cols)) * 8
            + 256
        )
        row_size = mg.estimate_row_size_from_schema(df._dataset.schema)
        batch_size = mg.get_batch_rows(
            row_size_bytes=row_size,
            expansion_factor=3.0,
            state_bytes=state_est,
        )
    else:
        batch_size = int(batch_size)

    # ---- Bounded reservoir sample of max_samples rows ----
    sample = np.empty((S, len(cols)), dtype=np.float64)
    n_seen = 0; n_filled = 0
    for b in df._iter_filtered_batches(batch_size=batch_size):
        mg.check_batch(b, name="gmm.sample", extra_factor=3.0)
        arrays = []
        for c in cols:
            arr = b.column(c)
            if not (pa.types.is_integer(arr.type) or pa.types.is_floating(arr.type)):
                raise TypeError(f"gmm: column {c!r} must be numeric; got {arr.type}")
            arrays.append(arr.cast(pa.float64(), safe=False).to_numpy(zero_copy_only=False))
        X_b = np.column_stack(arrays)
        mask = ~np.isnan(X_b).any(axis=1)
        for row in X_b[mask]:
            if n_filled < S:
                sample[n_filled] = row; n_filled += 1
            else:
                j = int(rng.randint(0, n_seen + 1))
                if j < S:
                    sample[j] = row
            n_seen += 1

    if n_filled < n_components:
        raise ValueError(f"fit_gmm: fewer than n_components={n_components} valid rows")
    X = sample[:n_filled]
    n, d = X.shape

    # ---- Init (k-means++ centers + diagonal variances) ----
    centers = _kmeanspp_init(X, n_components, rng)
    # assign responsibilities by nearest center for initial variances
    d2 = np.stack([np.sum((X - centers[j])**2, axis=1) for j in range(n_components)], axis=1)
    labels = np.argmin(d2, axis=1)
    weights = np.zeros(n_components)
    means = centers.copy()
    covars = np.zeros((n_components, d))
    for j in range(n_components):
        members = X[labels == j]
        weights[j] = max(len(members) / n, 1e-3)
        if len(members) > 0:
            covars[j] = np.var(members, axis=0) + reg_covar
        else:
            covars[j] = np.ones(d) * reg_covar
    weights /= weights.sum()

    prev_ll = -np.inf
    converged = False
    n_iter = 0
    final_ll = 0.0
    for it in range(int(max_iter)):
        n_iter = it + 1
        # ---- E-step on the (bounded) sample ----
        r, ll = _responsibilities(X, weights, means, covars)
        cur_ll = float(ll.sum())
        # ---- M-step ----
        Nk = r.sum(axis=0) + 1e-12
        weights = Nk / n
        for j in range(n_components):
            means[j] = (r[:, j:j+1] * X).sum(axis=0) / Nk[j]
            diff = X - means[j]
            covars[j] = (r[:, j:j+1] * diff * diff).sum(axis=0) / Nk[j] + reg_covar
            covars[j] = np.maximum(covars[j], reg_covar)
        weights /= weights.sum()
        final_ll = cur_ll
        if it > 0 and abs(cur_ll - prev_ll) < tol * max(1.0, abs(prev_ll)):
            converged = True
            break
        prev_ll = cur_ll

    model = GMMModel(weights, means, covars, cols, n_iter, converged, final_ll)
    mg.check_state(model.state_nbytes(), name="gmm.state")
    return model

class GMM(Model):
    """Gaussian Mixture Model clustering & density step (diagonal covariance).

    Pattern C — публичное numpy-ядро.
    Wraps `fit_gmm` and `GMMModel` for Pipeline and standalone Step usage.
    """
    is_barrier = True
    cadw_function = "fit_gmm"

    def __init__(
        self,
        X_cols: Optional[Sequence[str]] = None,
        *,
        n_components: int = 3,
        max_iter: int = 100,
        tol: float = 1e-4,
        reg_covar: float = 1e-6,
        max_samples: int = 10_000,
        random_state: Optional[int] = None,
        batch_size: Optional[int] = None,
        output_col: str = "cluster",
        score_col: str = "log_likelihood",
    ) -> None:
        if isinstance(X_cols, str):
            X_cols = [X_cols]
        self._X_cols: Optional[list[str]] = (
            list(X_cols) if X_cols is not None else None
        )
        self._n_components = int(n_components)
        self._max_iter = int(max_iter)
        self._tol = float(tol)
        self._reg_covar = float(reg_covar)
        self._max_samples = int(max_samples)
        self._random_state = random_state
        self._batch_size = batch_size
        self._output_col = str(output_col)
        self._score_col = str(score_col)
        self._model: Optional[GMMModel] = None

    @property
    def model_(self) -> Optional[GMMModel]:
        return self._model

    @property
    def weights_(self) -> Optional[np.ndarray]:
        return self._model.weights_ if self._model is not None else None

    @property
    def means_(self) -> Optional[np.ndarray]:
        return self._model.means_ if self._model is not None else None

    @property
    def covariances_(self) -> Optional[np.ndarray]:
        return self._model.covariances_ if self._model is not None else None

    def _resolve_cols(self, df) -> list[str]:
        if self._X_cols is not None:
            return list(self._X_cols)
        cols = []
        for c in df.columns:
            t = df._dataset.schema.field(c).type
            if pa.types.is_integer(t) or pa.types.is_floating(t):
                cols.append(c)
        if not cols:
            raise ValueError("GMM: X_cols must be non-empty")
        return cols

    def fit(self, df, target=None, *, memory_guard: Optional[MemoryGuard] = None):
        cols = self._resolve_cols(df)
        self._X_cols = cols
        mg = memory_guard or getattr(df, "_memory_guard", None)
        self._model = fit_gmm(
            df,
            cols,
            n_components=self._n_components,
            max_iter=self._max_iter,
            tol=self._tol,
            reg_covar=self._reg_covar,
            max_samples=self._max_samples,
            random_state=self._random_state,
            memory_guard=mg,
            batch_size=self._batch_size,
        )
        self._fitted_ = True
        return self

    def predict(self, df):
        assert self._X_cols is not None and self._model is not None
        self._ensure_ready_for("predict")
        assert self._X_cols is not None and self._model is not None
        self._ensure_input_columns(
            self._X_cols, df._columns, operation="predict"
        )
        orig_schema = df._dataset.schema
        assert orig_schema is not None
        out_fields = [orig_schema.field(c) for c in df._columns]
        out_fields.append(pa.field(self._output_col, pa.int64(), nullable=True))
        out_fields.append(pa.field(self._score_col, pa.float64(), nullable=True))
        out_schema = pa.schema(out_fields)

        cols = self._X_cols
        model = self._model
        mg = getattr(df, "_memory_guard", None)

        def _iter_pred():
            for b in df._iter_filtered_batches(batch_size=self._batch_size):
                if mg is not None and hasattr(mg, "check_batch"):
                    mg.check_batch(b, name="gmm.predict", extra_factor=3.0)
                arrays_in = []
                for c in cols:
                    arr = b.column(c)
                    arrays_in.append(
                        arr.cast(pa.float64(), safe=False).to_numpy(
                            zero_copy_only=False
                        )
                    )
                X_b = np.column_stack(arrays_in)
                mask = ~np.isnan(X_b).any(axis=1)
                lab_b = np.full(len(X_b), -1, dtype=np.int64)
                ll_b = np.full(len(X_b), np.nan, dtype=np.float64)
                if mask.any():
                    r, ll = _responsibilities(
                        X_b[mask],
                        model.weights_,
                        model.means_,
                        model.covariances_,
                    )
                    lab_b[mask] = np.argmax(r, axis=1)
                    ll_b[mask] = ll
                arrays = [b.column(c) for c in df._columns]
                arrays.append(pa.array(lab_b, type=pa.int64()))
                arrays.append(pa.array(ll_b, type=pa.float64()))
                yield pa.RecordBatch.from_arrays(arrays, schema=out_schema)

        new_ds = Dataset.from_batches(
            out_schema, _iter_pred(), df._new_dataset_dir()
        )
        return df.__class__(
            new_ds,
            memory_guard=df._memory_guard,
            spill_dir=df._spill_dir,
        )

    def predict_numpy(self, X: np.ndarray) -> np.ndarray:
        """Alias to GMMModel.predict_numpy(X)."""
        assert self._model is not None
        self._ensure_ready_for("predict_numpy")
        assert self._model is not None
        return self._model.predict_numpy(X)

    def score_samples_numpy(self, X: np.ndarray) -> np.ndarray:
        """Alias to GMMModel.score_samples_numpy(X)."""
        assert self._model is not None
        self._ensure_ready_for("score_samples_numpy")
        assert self._model is not None
        return self._model.score_samples_numpy(X)

    def estimate_state_bytes(self, dc) -> int:
        from cadw.core.yaml_formula_model import estimate_card_state_bytes

        d = len(self._X_cols) if self._X_cols is not None else len(dc.schema)
        return int(
            estimate_card_state_bytes(
                "fit_gmm",
                dc,
                d_override=d,
                n_components=self._n_components,
                max_samples=self._max_samples,
            )
        )

    def state_bytes(self) -> int:
        if self._model is None:
            return 0
        return int(self._model.state_nbytes())

    def to_dict(self) -> dict:
        out = {
            "X_cols": self._X_cols,
            "n_components": self._n_components,
            "max_iter": self._max_iter,
            "tol": self._tol,
            "reg_covar": self._reg_covar,
            "max_samples": self._max_samples,
            "random_state": self._random_state,
            "batch_size": self._batch_size,
            "output_col": self._output_col,
            "score_col": self._score_col,
        }
        if self._model is not None:
            out["state"] = self._model.to_dict()
        return out

    @classmethod
    def from_dict(cls, d: dict) -> "GMM":
        step = cls(
            X_cols=d.get("X_cols"),
            n_components=d.get("n_components", 3),
            max_iter=d.get("max_iter", 100),
            tol=d.get("tol", 1e-4),
            reg_covar=d.get("reg_covar", 1e-6),
            max_samples=d.get("max_samples", 10_000),
            random_state=d.get("random_state"),
            batch_size=d.get("batch_size"),
            output_col=d.get("output_col", "cluster"),
            score_col=d.get("score_col", "log_likelihood"),
        )
        st = d.get("state")
        if st is not None:
            step._model = GMMModel.from_dict(st)
            step._fitted_ = True
        return step


def _register_gmm():
    """Register GMM with Pipeline step registry."""
    try:
        from cadw.pipeline import register_step_type
    except Exception:
        return
    try:
        register_step_type(GMM.__name__, GMM)
    except Exception:
        pass


_register_gmm()
