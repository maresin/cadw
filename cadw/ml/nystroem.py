"""Nystroem kernel approximation (sklearn parity, OOC in n).

Nystroem (Williams & Seeger 2001): sample k landmarks, K_mm = kernel on
landmarks, SVD-based normalization_ = U / sqrt(S) @ Vh. Feature map
phi(X) = K(X, landmarks) @ normalization_.T.

Bit-identical to sklearn.kernel_approximation.Nystroem for
n <= _LANDMARK_PERMUTATION_LIMIT (permutation allocation limit).
Above limit: reservoir sampling of landmarks (uniform but not sklearn
parity for same seed) + ApproximationInfo.

State O(model): O(k*d + k^2) = O(n_components^2). RAM O(batch) per
stream; k landmarks collected row-by-row from df.

Closes KernelPCA n>1e4 debt: use fit_nystroem_kernel_map + fit_pca
instead of fit_kernel_pca for large n.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np
from cadw.core.spill import SpillDir
import pyarrow as pa

from cadw.core.approximation import ApproximationInfo
from cadw.core.memory_guard import MemoryGuard
from cadw.dataset import Dataset
from cadw.ml._logging import log_fit
from cadw.ops.batch import batch_to_float64_matrix as _batch_to_X
from cadw.ops.linalg import pairwise_kernel
from cadw.steps.base import StatefulTransformer


_SUPPORTED_KERNELS = ("linear", "rbf", "poly", "laplacian",
                      "sigmoid", "cosine")
_LANDMARK_PERMUTATION_LIMIT = 10_000_000  # 8*limit = 80 MB permutation


def _sample_landmarks_permutation(n_total, k_eff, random_state, batch_size,
                                  df, X_cols, mg):
    """Bit-identical to sklearn: rng.permutation(n)[:k_eff]."""
    rng = np.random.RandomState(random_state)
    inds = rng.permutation(n_total)[:k_eff]
    sorted_positions = np.argsort(inds)
    sorted_inds = inds[sorted_positions]
    basis_sorted = np.empty((k_eff, len(X_cols)), dtype=np.float64)
    row = 0
    sel_pos = 0
    for b in df._iter_filtered_batches(batch_size=batch_size):
        if mg is not None and hasattr(mg, "check_batch"):
            mg.check_batch(b, name="nystroem.X", extra_factor=2.0)
        n_b = b.num_rows
        end = row + n_b
        X_b = _batch_to_X(b, X_cols)
        if np.isnan(X_b).any():
            raise ValueError(
                "fit_nystroem: X contains NaN; impute first (fit_knn_imputer)")
        while sel_pos < k_eff and sorted_inds[sel_pos] < end:
            local = int(sorted_inds[sel_pos] - row)
            basis_sorted[sel_pos] = X_b[local]
            sel_pos += 1
        row = end
        if sel_pos >= k_eff:
            break
    if sel_pos < k_eff:
        raise RuntimeError(
            f"fit_nystroem: only {sel_pos}/{k_eff} landmarks collected")
    basis = np.empty_like(basis_sorted)
    basis[sorted_positions] = basis_sorted
    return basis, inds


def _sample_landmarks_reservoir(n_total, k_eff, random_state, batch_size,
                                df, X_cols, mg):
    """Reservoir sampling (uniform, NOT sklearn parity for same seed)."""
    rng = np.random.RandomState(random_state)
    basis = np.empty((k_eff, len(X_cols)), dtype=np.float64)
    inds = np.empty(k_eff, dtype=np.int64)
    n_seen = 0
    n_filled = 0
    for b in df._iter_filtered_batches(batch_size=batch_size):
        if mg is not None and hasattr(mg, "check_batch"):
            mg.check_batch(b, name="nystroem.X", extra_factor=2.0)
        n_b = b.num_rows
        X_b = _batch_to_X(b, X_cols)
        if np.isnan(X_b).any():
            raise ValueError(
                "fit_nystroem: X contains NaN; impute first (fit_knn_imputer)")
        for i in range(n_b):
            gidx = n_seen + i
            if n_filled < k_eff:
                basis[n_filled] = X_b[i]
                inds[n_filled] = gidx
                n_filled += 1
            else:
                j = rng.randint(0, gidx + 1)
                if j < k_eff:
                    basis[j] = X_b[i]
                    inds[j] = gidx
        n_seen += n_b
    if n_filled < k_eff:
        raise RuntimeError(
            f"fit_nystroem reservoir: only {n_filled}/{k_eff} filled")
    order = np.argsort(inds)
    return basis[order], inds[order]


@dataclass
class NystroemResult:
    """Nystroem kernel approximation fit result."""
    components_: Optional[np.ndarray] = None
    normalization_: Optional[np.ndarray] = None
    component_indices_: Optional[np.ndarray] = None
    kernel: str = "rbf"
    gamma: float = 1.0
    degree: int = 3
    coef0: float = 1.0
    n_components: int = 0
    n_train: int = 0
    X_cols: list = field(default_factory=list)
    approximation: Optional[list] = None

    def state_nbytes(self) -> int:
        if (
            self.components_ is None
            or self.normalization_ is None
            or self.component_indices_ is None
        ):
            return 0
        sz = 256
        sz += int(self.components_.nbytes)
        sz += int(self.normalization_.nbytes)
        sz += int(self.component_indices_.nbytes)
        return int(sz)

    def release_train_state(self) -> None:
        self.components_ = None
        self.normalization_ = None
        self.component_indices_ = None

    def transform(self, df, X_cols=None, *, batch_size=None,
                  memory_guard=None):
        """Feature map for Q (streaming, OOC in n_q). Returns CadwDataFrame."""
        if self.components_ is None or self.normalization_ is None:
            raise RuntimeError(
                "NystroemResult.transform: model released")
        X_cols = list(X_cols) if X_cols is not None else list(self.X_cols)
        if set(X_cols) != set(self.X_cols):
            raise ValueError(
                f"NystroemResult.transform: X_cols mismatch "
                f"(fit: {self.X_cols}, got: {X_cols})")
        X_cols = list(self.X_cols)

        k = self.n_components
        n_q = int(df.count())
        if n_q == 0:
            raise ValueError("NystroemResult.transform: df is empty")

        mg = memory_guard or getattr(df, "_memory_guard", None)
        d = self.components_.shape[1]
        if batch_size is None:
            try:
                avail = mg.available_bytes() if mg is not None else (8 << 20)
            except Exception:
                avail = (8 << 20)
            target = min(8 << 20, avail // 20)
            bsz = max(1, target // max(1, (d + k + 4) * 16))
            bsz = min(int(bsz), n_q)
        else:
            bsz = int(batch_size)
        bsz = max(1, bsz)

        from cadw import CadwDataFrame

        schema = pa.schema([pa.field(f"nys_{i}", pa.float64())
                            for i in range(k)])
        comps = self.components_
        norm_T = self.normalization_.T

        def _iter():
            for qb in df._iter_filtered_batches(batch_size=bsz):
                if mg is not None and hasattr(mg, "check_batch"):
                    mg.check_batch(qb, name="nystroem.Q", extra_factor=3.0)
                Q = _batch_to_X(qb, X_cols)
                if Q.shape[0] == 0:
                    continue
                K_new = pairwise_kernel(
                    Q, comps, kernel=self.kernel,
                    gamma=self.gamma, degree=self.degree,
                    coef0=self.coef0, memory_guard=mg,
                )
                Z = K_new @ norm_T
                cols = [pa.array(Z[:, i], type=pa.float64())
                        for i in range(k)]
                yield pa.RecordBatch.from_arrays(cols, schema=schema)

        ds = Dataset.from_batches(schema, _iter(),
                                  df._new_dataset_dir())
        return CadwDataFrame(ds, memory_guard=mg,
                             spill_dir=getattr(df, "_spill_dir", None))

    def fit_transform(self, df, *, batch_size=None, memory_guard=None, output: str = "memory"):
        """Feature map for training data (supports 'memory', 'dataframe', and 'memmap' via SpillDir)."""
        if self.components_ is None:
            raise RuntimeError(
                "NystroemResult.fit_transform: model released")
        if output not in ("memory", "dataframe", "memmap"):
            raise ValueError(f"NystroemResult.fit_transform: invalid output={output!r}")
        out_df = self.transform(df, X_cols=self.X_cols,
                                batch_size=batch_size,
                                memory_guard=memory_guard)
        if output == "dataframe":
            return out_df
        mg = memory_guard or getattr(df, "_memory_guard", None)
        n_total = int(out_df.count())
        if n_total == 0:
            return np.empty((0, self.n_components), dtype=np.float64)
        if output == "memmap":
            spill = SpillDir(guard=mg, name="nystroem_fit_transform")
            spill.__enter__()
            mm = np.memmap(
                str(spill.path("features.bin")),
                dtype=np.float64,
                mode="w+",
                shape=(n_total, self.n_components),
            )
            offset = 0
            for b in out_df._iter_filtered_batches():
                block = np.column_stack([
                    b.column(f"nys_{i}").to_numpy(zero_copy_only=False)
                    for i in range(self.n_components)
                ])
                mm[offset:offset + len(block)] = block
                offset += len(block)
            mm.flush()
            return mm
        if mg is not None and hasattr(mg, "check_state"):
            mg.check_state(n_total * self.n_components * 8,
                           name="nystroem.fit_transform")
        parts = []
        for b in out_df._iter_filtered_batches():
            parts.append(np.column_stack([
                b.column(f"nys_{i}").to_numpy(zero_copy_only=False)
                for i in range(self.n_components)
            ]))
        return np.vstack(parts) if parts else np.empty((0, self.n_components))


def fit_nystroem_kernel_map(
    df,
    X_cols,
    *,
    n_components: int = 100,
    kernel: str = "rbf",
    gamma: Optional[float] = None,
    degree: int = 3,
    coef0: float = 1.0,
    random_state: Optional[int] = None,
    batch_size: Optional[int] = None,
    memory_guard=None,
    _permutation_limit: Optional[int] = None,
) -> NystroemResult:
    """Fit Nystroem kernel approximation (sklearn parity)."""
    if not X_cols:
        raise ValueError("fit_nystroem: X_cols is empty")
    if n_components < 1:
        raise ValueError(
            f"fit_nystroem: n_components must be >= 1; got {n_components}")
    if kernel not in _SUPPORTED_KERNELS:
        raise ValueError(
            f"fit_nystroem: kernel must be one of {_SUPPORTED_KERNELS}; "
            f"got {kernel!r}")
    if gamma is not None and gamma <= 0:
        raise ValueError(f"fit_nystroem: gamma must be > 0; got {gamma}")
    if degree < 1:
        raise ValueError(f"fit_nystroem: degree must be >= 1; got {degree}")
    missing = [c for c in X_cols if c not in df.columns]
    if missing:
        raise KeyError(
            f"fit_nystroem: columns missing: {missing}; "
            f"available: {df.columns}")

    mg = memory_guard or getattr(df, "_memory_guard", None)
    n_total = int(df.count())
    d = len(X_cols)
    if n_total < 1:
        raise ValueError(f"fit_nystroem: n must be >= 1; got {n_total}")
    if batch_size is None:
        batch_size = max(1, min(n_total, 1000))
    batch_size = max(1, min(int(batch_size), n_total))

    k_eff = min(n_components, n_total)
    if k_eff < n_components:
        warnings.warn(
            f"fit_nystroem: n_components={n_components} > n_samples="
            f"{n_total}; using k={k_eff} (sklearn Nystroem behavior).",
            stacklevel=2,
        )

    gamma_eff = (1.0 / d if gamma is None else float(gamma))
    limit = (_permutation_limit if _permutation_limit is not None
             else _LANDMARK_PERMUTATION_LIMIT)

    approximations = None
    if n_total <= limit:
        basis, component_indices = _sample_landmarks_permutation(
            n_total, k_eff, random_state, batch_size, df, X_cols, mg)
    else:
        basis, component_indices = _sample_landmarks_reservoir(
            n_total, k_eff, random_state, batch_size, df, X_cols, mg)
        approximations = [ApproximationInfo(
            type="subsample",
            axis="n",
            requested=n_total,
            effective=k_eff,
            reason=(
                f"n={n_total} > permutation_limit={limit}: landmarks "
                f"sampled via reservoir (O(k*d) RAM, uniform but NOT "
                f"sklearn parity for same seed)"),
            accuracy_impact=(
                f"k={k_eff} landmarks via reservoir; sklearn parity "
                f"requires n <= {limit}"),
        )]

    if mg is not None and hasattr(mg, "check_state"):
        mg.check_state(k_eff * k_eff * 8 * 2 + k_eff * d * 8,
                       name="nystroem.K_mm")
    K_mm = pairwise_kernel(
        basis, basis, kernel=kernel, gamma=gamma_eff,
        degree=degree, coef0=coef0, memory_guard=mg,
    )
    U, S, Vh = np.linalg.svd(K_mm)
    S = np.clip(S, 1e-12, None)
    normalization_ = (U / np.sqrt(S)[None, :]) @ Vh

    result = NystroemResult(
        components_=basis.astype(np.float64),
        normalization_=normalization_.astype(np.float64),
        component_indices_=component_indices.astype(np.int64),
        kernel=kernel, gamma=float(gamma_eff),
        degree=int(degree), coef0=float(coef0),
        n_components=int(k_eff), n_train=int(n_total),
        X_cols=list(X_cols),
        approximation=approximations,
    )

    try:
        log_fit("nystroem", state_bytes=result.state_nbytes())
    except Exception:
        pass

    return result

class Nystroem(StatefulTransformer):
    """Nystroem kernel approximation feature map step (Williams & Seeger 2001; Pattern A — inline).

    - fit(df, target=None) -> self: samples `k` landmarks and computes SVD
      normalization `(U / sqrt(S)) @ Vh`, storing `components_` `(k, d)`,
      `normalization_` `(k, k)`, and `component_indices_` `(k,)` (`O(k * d + k^2)` state).
    - transform(df) -> CadwDataFrame: streams batches out-of-core, computes
      `phi(X) = K(X, components_) @ normalization_.T`, and appends
      `{output_prefix}_{0..k-1}` (`float64`).
    - to_dict() / from_dict(d) — JSON-compatible state serialization.
    """
    _layer = "intrinsic"
    cadw_function = "fit_nystroem_kernel_map"

    __slots__ = (
        "_X_cols",
        "_n_components_init",
        "_kernel",
        "_gamma",
        "_degree",
        "_coef0",
        "_random_state",
        "_batch_size",
        "_output_prefix",
        "_components",
        "_normalization",
        "_component_indices",
        "_gamma_eff",
        "_n_components",
        "_n_train",
    )

    def __init__(
        self,
        X_cols: Optional[Sequence[str] | str] = None,
        *,
        n_components: int = 100,
        kernel: str = "rbf",
        gamma: Optional[float] = None,
        degree: int = 3,
        coef0: float = 1.0,
        random_state: Optional[int] = None,
        batch_size: Optional[int] = None,
        output_prefix: str = "nys",
    ) -> None:
        if int(n_components) < 1:
            raise ValueError(f"Nystroem: n_components must be >= 1; got {n_components}")
        if kernel not in _SUPPORTED_KERNELS:
            raise ValueError(
                f"Nystroem: kernel must be one of {_SUPPORTED_KERNELS}; got {kernel!r}"
            )
        if gamma is not None and float(gamma) <= 0.0:
            raise ValueError(f"Nystroem: gamma must be > 0; got {gamma}")
        if int(degree) < 1:
            raise ValueError(f"Nystroem: degree must be >= 1; got {degree}")

        if isinstance(X_cols, str):
            self._X_cols: Optional[list[str]] = [X_cols]
        elif X_cols is not None:
            self._X_cols = list(X_cols)
        else:
            self._X_cols = None

        self._n_components_init = int(n_components)
        self._kernel = str(kernel)
        self._gamma: Optional[float] = float(gamma) if gamma is not None else None
        self._degree = int(degree)
        self._coef0 = float(coef0)
        self._random_state = random_state
        self._batch_size = batch_size
        self._output_prefix = str(output_prefix)

        self._components: Optional[np.ndarray] = None
        self._normalization: Optional[np.ndarray] = None
        self._component_indices: Optional[np.ndarray] = None
        self._gamma_eff: float = 1.0
        self._n_components: int = 0
        self._n_train: int = 0

    @property
    def components_(self) -> Optional[np.ndarray]:
        return self._components

    @property
    def normalization_(self) -> Optional[np.ndarray]:
        return self._normalization

    @property
    def component_indices_(self) -> Optional[np.ndarray]:
        return self._component_indices

    @property
    def n_components_(self) -> int:
        return self._n_components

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
            raise ValueError("Nystroem: X_cols is empty")
        return cols

    def fit(self, df, target=None, *, memory_guard: Optional[MemoryGuard] = None):
        cols = self._resolve_cols(df, target=target)
        self._X_cols = cols
        mg = memory_guard if memory_guard is not None else getattr(df, "_memory_guard", None)

        res = fit_nystroem_kernel_map(
            df,
            cols,
            n_components=self._n_components_init,
            kernel=self._kernel,
            gamma=self._gamma,
            degree=self._degree,
            coef0=self._coef0,
            random_state=self._random_state,
            batch_size=self._batch_size,
            memory_guard=mg,
        )
        assert (
            res.components_ is not None
            and res.normalization_ is not None
            and res.component_indices_ is not None
        )
        self._components = np.asarray(res.components_, dtype=np.float64).copy()
        self._normalization = np.asarray(res.normalization_, dtype=np.float64).copy()
        self._component_indices = np.asarray(res.component_indices_, dtype=np.int64).copy()
        self._gamma_eff = float(res.gamma)
        self._n_components = int(res.n_components)
        self._n_train = int(res.n_train)
        self._fitted_ = True
        return self

    def transform_numpy(self, X: np.ndarray) -> np.ndarray:
        self._ensure_ready_for("transform_numpy")
        assert self._components is not None and self._normalization is not None
        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        K_new = pairwise_kernel(
            arr,
            self._components,
            kernel=self._kernel,
            gamma=self._gamma_eff,
            degree=self._degree,
            coef0=self._coef0,
        )
        return np.asarray(K_new @ self._normalization.T, dtype=np.float64)

    def transform(self, df):
        self._ensure_ready_for("transform")
        assert (
            self._X_cols is not None
            and self._components is not None
            and self._normalization is not None
        )
        self._ensure_input_columns(self._X_cols, df._columns, operation="transform")

        k = self._n_components
        orig_schema = df._dataset.schema
        assert orig_schema is not None
        out_fields = [orig_schema.field(c) for c in df._columns]
        for j in range(k):
            out_fields.append(
                pa.field(f"{self._output_prefix}_{j}", pa.float64(), nullable=True)
            )
        out_schema = pa.schema(out_fields)

        cols = self._X_cols
        comps = self._components
        norm_T = self._normalization.T
        kernel = self._kernel
        gamma = self._gamma_eff
        degree = self._degree
        coef0 = self._coef0
        mg = getattr(df, "_memory_guard", None)

        def _iter_pred():
            for b in df._iter_filtered_batches(batch_size=self._batch_size):
                if mg is not None and hasattr(mg, "check_batch"):
                    mg.check_batch(b, name="nystroem.Q", extra_factor=3.0)
                Q = _batch_to_X(b, cols)
                if Q.shape[0] == 0:
                    Z = np.zeros((0, k), dtype=np.float64)
                else:
                    K_new = pairwise_kernel(
                        Q,
                        comps,
                        kernel=kernel,
                        gamma=gamma,
                        degree=degree,
                        coef0=coef0,
                        memory_guard=mg,
                    )
                    Z = K_new @ norm_T
                arrays = [b.column(c) for c in df._columns]
                for j in range(k):
                    arrays.append(pa.array(Z[:, j], type=pa.float64()))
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
        k = self._n_components if self._n_components > 0 else self._n_components_init
        try:
            return int(
                estimate_card_state_bytes(
                    "fit_nystroem_kernel_map", dc, d_override=d, k=k
                )
            )
        except KeyError:
            return int(256 + k * d * 8 + k * k * 8 + k * 8)

    def state_bytes(self) -> int:
        if (
            not self._fitted_
            or self._components is None
            or self._normalization is None
            or self._component_indices is None
        ):
            return 0
        return int(
            256
            + self._components.nbytes
            + self._normalization.nbytes
            + self._component_indices.nbytes
        )

    def to_dict(self) -> dict:
        return {
            "X_cols": self._X_cols,
            "n_components_init": self._n_components_init,
            "kernel": self._kernel,
            "gamma": self._gamma,
            "degree": self._degree,
            "coef0": self._coef0,
            "random_state": self._random_state,
            "batch_size": self._batch_size,
            "output_prefix": self._output_prefix,
            "gamma_eff": self._gamma_eff,
            "n_components": self._n_components,
            "n_train": self._n_train,
            "components": self._components.tolist() if self._components is not None else None,
            "normalization": (
                self._normalization.tolist() if self._normalization is not None else None
            ),
            "component_indices": (
                self._component_indices.tolist()
                if self._component_indices is not None
                else None
            ),
            "fitted": bool(self._fitted_),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Nystroem":
        obj = cls(
            X_cols=d.get("X_cols"),
            n_components=d.get("n_components_init", 100),
            kernel=d.get("kernel", "rbf"),
            gamma=d.get("gamma"),
            degree=d.get("degree", 3),
            coef0=d.get("coef0", 1.0),
            random_state=d.get("random_state"),
            batch_size=d.get("batch_size"),
            output_prefix=d.get("output_prefix", "nys"),
        )
        if d.get("fitted") and d.get("components") is not None:
            obj._components = np.asarray(d["components"], dtype=np.float64)
            obj._normalization = np.asarray(d["normalization"], dtype=np.float64)
            obj._component_indices = np.asarray(d["component_indices"], dtype=np.int64)
            obj._gamma_eff = float(d.get("gamma_eff", 1.0))
            obj._n_components = int(d.get("n_components", len(obj._components)))
            obj._n_train = int(d.get("n_train", 0))
            obj._fitted_ = True
        return obj


def _register_nystroem():
    """Register Nystroem with Pipeline step registry."""
    try:
        from cadw.pipeline import register_step_type
    except Exception:
        return
    try:
        register_step_type(Nystroem.__name__, Nystroem)
    except Exception:
        pass


_register_nystroem()
