"""Randomized SVD / truncated PCA (D.6.4, v0.9.40).

Reference: Halko, Martinsson, Tropp, *Finding Structure with Randomness:
Probabilistic Algorithms for Constructing Approximate Matrix
Decompositions*, SIAM Review 53(2), 2011; scikit-learn TruncatedSVD /
PCA as reference implementation.
See DECISION_LOG for algorithm reference.

Streaming randomized range finder: draw an (d x (k+p)) Gaussian test
matrix, accumulate Y = X @ Omega over mini-batches, then do a small QR/SVD
on the d x (k+p) sketch. The full N x d matrix is never materialised;
state is O(d * (k+p)) plus the running Y. One power iteration by default
for accuracy on decaying spectra.
"""
from __future__ import annotations

from cadw.ml._common import _stack_numeric as _stack_numeric_safe

from typing import Optional, Sequence

import numpy as np
import pyarrow as pa

from cadw.core.memory_guard import MemoryGuard
from cadw.core.spill import SpillArray
from cadw.dataset import Dataset
from cadw.ml._logging import log_fit
from cadw.steps.base import StatefulTransformer


class RandomizedSVDModel:
    """Fitted randomized SVD (PCA-like projection)."""

    def __init__(self, components, singular_values, mean, feature_cols, params):
        self.components_ = np.asarray(components, dtype=np.float64)
        self.singular_values_ = np.asarray(singular_values, dtype=np.float64)
        self.mean_ = np.asarray(mean, dtype=np.float64)
        self.feature_cols_ = list(feature_cols)
        self.params_ = dict(params)
        self.fitted_ = True

    def state_nbytes(self):
        return int(self.components_.nbytes + self.singular_values_.nbytes
                   + self.mean_.nbytes + 256)

    def to_dict(self):
        return {"n_components": len(self.components_),
                "singular_values": self.singular_values_.tolist(),
                "params": self.params_}

    def explained_variance_ratio(self, df, memory_guard=None):
        mg = memory_guard or df._memory_guard
        total = 0.0
        n = 0
        for b in df._iter_filtered_batches():
            if mg is not None and hasattr(mg, "check_batch"):
                mg.check_batch(b, name="randsvd.explained", extra_factor=3.0)
            X = _stack_numeric_safe(b, self.feature_cols_) - self.mean_
            total += float(np.sum(X * X))
            n += len(X)
        ev = self.singular_values_ ** 2
        return ev / max(total, 1e-300) if n else ev

    def transform(self, df, memory_guard=None, *, output: str = "auto"):
        """v0.9.95 (BREAKING): unified CadwDataFrame return.
        output= selects storage strategy only.
        Columns: ["pc0", ..., "pc{k-1}"].
        """
        if output not in ("memory", "auto", "disk"):
            raise ValueError(
                f"randsvd.transform: output must be 'memory', "
                f"'auto' or 'disk'; got {output!r}")
        mg = memory_guard or df._memory_guard
        if mg is None:
            mg = MemoryGuard(max_memory_mb=64)
        k = len(self.components_)
        out: list[np.ndarray] = []
        buf: Optional[SpillArray] = None
        if output != "memory":
            buf = SpillArray(
                guard=mg,
                width=k,
                dtype=np.float64,
                name="randsvd.transform",
                spill_ratio=0.0 if output == "disk" else 0.5,
            )
        for b in df._iter_filtered_batches():
            mg.check_batch(b, name="randsvd.transform", extra_factor=3.0)
            X = _stack_numeric_safe(b, self.feature_cols_) - self.mean_
            proj_b = X @ self.components_.T
            if output == "memory":
                out.append(proj_b)
            else:
                assert buf is not None
                buf.write_array(proj_b)
        if output == "memory":
            raw = np.vstack(out) if out else np.zeros((0, k))
        else:
            assert buf is not None
            raw = buf.finalize()
        from cadw.dataframe import CadwDataFrame
        return CadwDataFrame.from_producer_result(
            raw, col_names=[f"pc{i}" for i in range(k)],
            memory_guard=mg)

def fit_randomized_svd(
    df,
    X_cols,
    *,
    n_components=8,
    n_oversamples=10,
    n_power_iter=1,
    seed=0,
    memory_guard: Optional[MemoryGuard] = None,
    batch_size: "int | None" = None,
):
    """Fit a randomized SVD on the column block X_cols."""
    cols = [X_cols] if isinstance(X_cols, str) else list(X_cols)
    if not cols:
        raise ValueError("fit_randomized_svd: X_cols must be non-empty")
    if n_components < 1:
        raise ValueError("fit_randomized_svd: n_components must be >= 1")
    for c in cols:
        if c not in df._columns:
            raise KeyError(f"fit_randomized_svd: column {c!r} not in {df._columns}")
    mg = memory_guard or df._memory_guard
    d = len(cols)
    p = int(n_oversamples)
    L = min(d, n_components + p)
    if batch_size is None:
        if mg is not None:
            state_est = 5 * d * L * 8 + L * L * 8 + 256
            schema = df._dataset.schema
            assert schema is not None
            row_size = mg.estimate_row_size_from_schema(schema)
            batch_size = mg.get_batch_rows(
                row_size_bytes=row_size,
                expansion_factor=3.0,
                state_bytes=state_est,
            )
        else:
            batch_size = 1000
    else:
        batch_size = int(batch_size)
    rng = np.random.RandomState(seed)
    n = 0
    s = np.zeros(d, dtype=np.float64)
    for b in df._iter_filtered_batches(batch_size=batch_size):
        if mg is not None and hasattr(mg, "check_batch"):
            mg.check_batch(b, name="randsvd.mean", extra_factor=3.0)
        X = _stack_numeric_safe(b, cols)
        if np.isnan(X).any():
            raise ValueError("fit_randomized_svd: nulls in features")
        s += X.sum(axis=0)
        n += len(X)
    if n == 0:
        raise ValueError("fit_randomized_svd: empty input")
    mean = s / n
    omega = rng.normal(size=(d, L))
    Y = np.zeros((d, L), dtype=np.float64)
    for b in df._iter_filtered_batches(batch_size=batch_size):
        if mg is not None and hasattr(mg, "check_batch"):
            mg.check_batch(b, name="randsvd.pass1", extra_factor=3.0)
        X = _stack_numeric_safe(b, cols) - mean
        Y += X.T @ (X @ omega)
    for _ in range(max(0, int(n_power_iter) - 1)):
        Yp = np.zeros((d, L), dtype=np.float64)
        for b in df._iter_filtered_batches(batch_size=batch_size):
            if mg is not None and hasattr(mg, "check_batch"):
                mg.check_batch(b, name="randsvd.power", extra_factor=3.0)
            X = _stack_numeric_safe(b, cols) - mean
            Yp += X.T @ (X @ Y)
        Y = Yp
    Q, _ = np.linalg.qr(Y)
    B = np.zeros((L, L), dtype=np.float64)
    for b in df._iter_filtered_batches(batch_size=batch_size):
        if mg is not None and hasattr(mg, "check_batch"):
            mg.check_batch(b, name="randsvd.pass2", extra_factor=3.0)
        X = _stack_numeric_safe(b, cols) - mean
        XQ = X @ Q
        B += XQ.T @ XQ
    Uhat, sv, _ = np.linalg.svd(B, full_matrices=False)
    U = Q @ Uhat
    k = min(int(n_components), U.shape[1])
    components = U[:, :k].T
    singular_values = np.sqrt(np.maximum(sv[:k], 0.0))
    model = RandomizedSVDModel(
        components,
        singular_values,
        mean,
        cols,
        {
            "n_components": k,
            "n_oversamples": p,
            "n_power_iter": n_power_iter,
            "seed": seed,
        },
    )
    log_fit("randomized_svd", state_bytes=model.state_nbytes())
    if mg is not None and hasattr(mg, "check_state"):
        mg.check_state(model.state_nbytes(), name="randsvd.model")
    return model

class RandomizedSVD(StatefulTransformer):
    """Streaming randomized SVD / truncated PCA step (Halko, Martinsson, Tropp 2011; Pattern A — inline).

    - fit(df, target=None) -> self: accumulates streaming mean and randomized range
      sketch `Y = X @ Omega` with power iterations (`O(d * (k + p))` state:
      `components_`, `singular_values_`, `mean_`).
    - transform(df) -> CadwDataFrame: streams batches out-of-core, projects
      `(X - mean_) @ components_.T`, and appends `{output_prefix}{0..k-1}` (`float64`).
    - to_dict() / from_dict(d) — JSON-compatible state serialization.
    """
    _layer = "intrinsic"
    is_barrier = True
    cadw_function = "fit_randomized_svd"

    __slots__ = (
        "_X_cols",
        "_n_components_init",
        "_n_oversamples",
        "_n_power_iter",
        "_seed",
        "_batch_size",
        "_output_prefix",
        "_components",
        "_singular_values",
        "_mean",
    )

    def __init__(
        self,
        X_cols: Optional[Sequence[str] | str] = None,
        *,
        n_components: int = 8,
        n_oversamples: int = 10,
        n_power_iter: int = 1,
        seed: int = 0,
        batch_size: Optional[int] = None,
        output_prefix: str = "pc",
    ) -> None:
        if int(n_components) < 1:
            raise ValueError("RandomizedSVD: n_components must be >= 1")
        if isinstance(X_cols, str):
            self._X_cols: Optional[list[str]] = [X_cols]
        elif X_cols is not None:
            self._X_cols = list(X_cols)
        else:
            self._X_cols = None

        self._n_components_init = int(n_components)
        self._n_oversamples = int(n_oversamples)
        self._n_power_iter = int(n_power_iter)
        self._seed = int(seed)
        self._batch_size = batch_size
        self._output_prefix = str(output_prefix)

        self._components: Optional[np.ndarray] = None
        self._singular_values: Optional[np.ndarray] = None
        self._mean: Optional[np.ndarray] = None

    @property
    def components_(self) -> Optional[np.ndarray]:
        return self._components

    @property
    def singular_values_(self) -> Optional[np.ndarray]:
        return self._singular_values

    @property
    def mean_(self) -> Optional[np.ndarray]:
        return self._mean

    @property
    def n_components_(self) -> int:
        return int(len(self._components)) if self._components is not None else 0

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
            raise ValueError("RandomizedSVD: X_cols must be non-empty")
        return cols

    def fit(self, df, target=None, *, memory_guard: Optional[MemoryGuard] = None):
        cols = self._resolve_cols(df, target=target)
        self._X_cols = cols
        mg = memory_guard if memory_guard is not None else getattr(df, "_memory_guard", None)

        model = fit_randomized_svd(
            df,
            cols,
            n_components=self._n_components_init,
            n_oversamples=self._n_oversamples,
            n_power_iter=self._n_power_iter,
            seed=self._seed,
            memory_guard=mg,
            batch_size=self._batch_size,
        )
        self._components = np.asarray(model.components_, dtype=np.float64).copy()
        self._singular_values = np.asarray(model.singular_values_, dtype=np.float64).copy()
        self._mean = np.asarray(model.mean_, dtype=np.float64).copy()
        self._fitted_ = True
        return self

    def transform_numpy(self, X: np.ndarray) -> np.ndarray:
        self._ensure_ready_for("transform_numpy")
        assert self._components is not None and self._mean is not None
        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        return np.asarray((arr - self._mean) @ self._components.T, dtype=np.float64)

    def transform(self, df):
        self._ensure_ready_for("transform")
        assert (
            self._X_cols is not None
            and self._components is not None
            and self._mean is not None
        )
        self._ensure_input_columns(self._X_cols, df._columns, operation="transform")

        k = len(self._components)
        orig_schema = df._dataset.schema
        assert orig_schema is not None
        out_fields = [orig_schema.field(c) for c in df._columns]
        for j in range(k):
            out_fields.append(
                pa.field(f"{self._output_prefix}{j}", pa.float64(), nullable=True)
            )
        out_schema = pa.schema(out_fields)

        cols = self._X_cols
        comp_T = self._components.T
        mean = self._mean
        mg = getattr(df, "_memory_guard", None)

        def _iter_pred():
            for b in df._iter_filtered_batches(batch_size=self._batch_size):
                if mg is not None and hasattr(mg, "check_batch"):
                    mg.check_batch(b, name="randsvd.transform", extra_factor=3.0)
                proj_b = np.asarray(
                    (_stack_numeric_safe(b, cols) - mean) @ comp_T, dtype=np.float64
                )
                arrays = [b.column(c) for c in df._columns]
                for j in range(k):
                    arrays.append(pa.array(proj_b[:, j], type=pa.float64()))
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
        k = self.n_components_ if self.n_components_ > 0 else self._n_components_init
        try:
            return int(
                estimate_card_state_bytes(
                    "fit_randomized_svd", dc, d_override=d, k=k, k_est=k
                )
            )
        except KeyError:
            return int(k * d * 8 + k * 8 + d * 8 + 256)

    def state_bytes(self) -> int:
        if (
            not self._fitted_
            or self._components is None
            or self._singular_values is None
            or self._mean is None
        ):
            return 0
        return int(
            self._components.nbytes
            + self._singular_values.nbytes
            + self._mean.nbytes
            + 256
        )

    def to_dict(self) -> dict:
        return {
            "X_cols": self._X_cols,
            "n_components_init": self._n_components_init,
            "n_oversamples": self._n_oversamples,
            "n_power_iter": self._n_power_iter,
            "seed": self._seed,
            "batch_size": self._batch_size,
            "output_prefix": self._output_prefix,
            "components": self._components.tolist() if self._components is not None else None,
            "singular_values": (
                self._singular_values.tolist()
                if self._singular_values is not None
                else None
            ),
            "mean": self._mean.tolist() if self._mean is not None else None,
            "fitted": bool(self._fitted_),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "RandomizedSVD":
        obj = cls(
            X_cols=d.get("X_cols"),
            n_components=d.get("n_components_init", 8),
            n_oversamples=d.get("n_oversamples", 10),
            n_power_iter=d.get("n_power_iter", 1),
            seed=d.get("seed", 0),
            batch_size=d.get("batch_size"),
            output_prefix=d.get("output_prefix", "pc"),
        )
        if d.get("fitted") and d.get("components") is not None:
            obj._components = np.asarray(d["components"], dtype=np.float64)
            obj._singular_values = np.asarray(d["singular_values"], dtype=np.float64)
            obj._mean = np.asarray(d["mean"], dtype=np.float64)
            obj._fitted_ = True
        return obj


def _register_randomized_svd():
    """Register RandomizedSVD with Pipeline step registry."""
    try:
        from cadw.pipeline import register_step_type
    except Exception:
        return
    try:
        register_step_type(RandomizedSVD.__name__, RandomizedSVD)
    except Exception:
        pass


_register_randomized_svd()
