"""Kernel PCA (Scholkopf, Smola, Muller 1998; sklearn parity).

Intrinsic O(n^2) fit transient (K = kernel(X, X), eigh). Honest
bounded_by_domain {n: 1e4} per DEC-075: at n > 1e4, fit refuses with
MemoryLimitExceeded (K = 2 * n^2 * f64 bytes; 1.6 GB at n=1e4 for
K + eigh copy).

transform: OOC in n_q via streaming (pairwise_kernel(X_fit, Q_batch)).

Sklearn reference: sklearn.decomposition.KernelPCA (P6 formulas).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np
import pyarrow as pa

from cadw.core.memory_guard import MemoryGuard, MemoryLimitExceeded
from cadw.dataset import Dataset
from cadw.ml._logging import log_fit
from cadw.ops.linalg import pairwise_kernel, eigh_topk
from cadw.steps.base import StatefulTransformer



# Intrinsic bound (DEC-075). n=1e4 -> K = 800 MB; + eigh copy ~1.6 GB.
_MAX_N_INTRINSIC = 10000

_SUPPORTED_KERNELS = ("linear", "rbf", "poly", "laplacian")


def _svd_flip(u: np.ndarray) -> np.ndarray:
    """Deterministic eigenvector signs (sklearn.utils.extmath.svd_flip
    u_based_decision=True: largest-|u[i,j]| in each column becomes +).

    In-place on u (caller owns the array).
    """
    max_abs_rows = np.argmax(np.abs(u), axis=0)
    signs = np.sign(u[max_abs_rows, np.arange(u.shape[1])])
    signs[signs == 0] = 1.0  # all-zero column edge; keep sign
    u *= signs
    return u


class _KernelCenterer:
    """Kernel matrix double-centering (sklearn KernelCenterer parity).

    fit(K): K_fit_rows_ = sum(K, axis=0)/n; K_fit_all_ = sum(K_fit_rows)/n.
    transform(K_new): K_new - K_fit_rows_ - sum(K_new,axis=1)/n + K_fit_all_.
    """

    def __init__(self):
        self.K_fit_rows_: Optional[np.ndarray] = None
        self.K_fit_all_: Optional[float] = None

    def fit(self, K: np.ndarray) -> "_KernelCenterer":
        n = K.shape[0]
        if K.shape[1] != n:
            raise ValueError(
                f"_KernelCenterer.fit: K must be square; got {K.shape}")
        rows_mean = np.asarray(K.sum(axis=0) / n, dtype=np.float64)
        self.K_fit_rows_ = rows_mean
        self.K_fit_all_ = float(rows_mean.sum() / n)
        return self

    def transform(self, K_new: np.ndarray) -> np.ndarray:
        if self.K_fit_rows_ is None or self.K_fit_all_ is None:
            raise RuntimeError("_KernelCenterer.transform before fit")
        n_fit = len(self.K_fit_rows_)
        K_pred_cols = K_new.sum(axis=1, keepdims=True) / n_fit
        return K_new - self.K_fit_rows_ - K_pred_cols + float(self.K_fit_all_)


from cadw.ops.batch import batch_to_float64_matrix as _batch_to_X

@dataclass
class KernelPCAResult:
    """KernelPCA fit result (sklearn parity, intrinsic O(n^2) fit).

    Holds: X_fit (n, d), centerer stats (K_fit_rows (n,), K_fit_all scalar),
    eigenvalues (k,), eigenvectors (n, k). State O(n*d + n*k + n + k).
    `.transform(df)` streaming via pairwise_kernel(X_fit, Q_batch).
    `.fit_transform()` returns ndarray (n, k) — sklearn parity.

    release_train_state() clears X_fit + eigvecs; fit_transform/transform
    raise after.
    """
    X_fit: Optional[np.ndarray] = None
    X_cols: list = field(default_factory=list)
    K_fit_rows: Optional[np.ndarray] = None
    K_fit_all: float = 0.0
    eigenvalues: Optional[np.ndarray] = None
    eigenvectors: Optional[np.ndarray] = None
    n_components: int = 0
    kernel: str = "linear"
    gamma: float = 1.0
    degree: int = 3
    coef0: float = 1.0
    n_train: int = 0

    def state_nbytes(self) -> int:
        if (
            self.X_fit is None
            or self.K_fit_rows is None
            or self.eigenvalues is None
            or self.eigenvectors is None
        ):
            return 0
        sz = 256 + int(self.X_fit.nbytes) + int(self.K_fit_rows.nbytes)
        sz += 8  # K_fit_all scalar
        sz += int(self.eigenvalues.nbytes)
        sz += int(self.eigenvectors.nbytes)
        return int(sz)

    def release_train_state(self) -> None:
        """Clear X_fit + eigvecs (idempotent). transform raises after."""
        self.X_fit = None
        self.eigenvectors = None
        self.K_fit_rows = None

    def fit_transform(self) -> np.ndarray:
        """Training projection (n_train, n_components) = eigvecs * sqrt(eigvals).

        sklearn parity: KernelPCA.fit_transform returns this directly.
        """
        if self.X_fit is None or self.eigenvectors is None or self.eigenvalues is None:
            raise RuntimeError(
                "KernelPCAResult.fit_transform: model released "
                "(call fit_kernel_pca again)")
        return (self.eigenvectors
                * np.sqrt(self.eigenvalues)[None, :]).astype(np.float64)


    def transform(self, df, X_cols=None, *, batch_size=None,
                  memory_guard=None):
        """Project new data Q (OOC in n_q via streaming).

        Returns CadwDataFrame with cols kp_0..kp_{n_components-1}.
        """
        if self.X_fit is None:
            raise RuntimeError(
                "KernelPCAResult.transform: model released "
                "(call fit_kernel_pca again)")
        X_cols = list(X_cols) if X_cols is not None else list(self.X_cols)
        if X_cols != list(self.X_cols):
            # Column order must match; require exact set
            if set(X_cols) != set(self.X_cols):
                raise ValueError(
                    f"KernelPCAResult.transform: X_cols mismatch "
                    f"(fit: {self.X_cols}, got: {X_cols})")
            X_cols = list(self.X_cols)  # reorder

        k = self.n_components
        n_q = int(df.count())
        if n_q == 0:
            raise ValueError("KernelPCAResult.transform: df is empty")

        mg = memory_guard or getattr(df, "_memory_guard", None)
        d = self.X_fit.shape[1]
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

        assert self.eigenvalues is not None and self.eigenvectors is not None
        # Precompute scaled alphas: eigenvectors / sqrt(eigvals) (skip 0)
        nonzero = np.flatnonzero(self.eigenvalues)
        scaled = np.zeros_like(self.eigenvectors)
        scaled[:, nonzero] = (self.eigenvectors[:, nonzero]
                              / np.sqrt(self.eigenvalues[nonzero]))

        centerer = _KernelCenterer()
        centerer.K_fit_rows_ = self.K_fit_rows
        centerer.K_fit_all_ = self.K_fit_all

        from cadw.dataset.dataset import Dataset
        from cadw import CadwDataFrame

        schema = pa.schema([pa.field(f"kp_{i}", pa.float64())
                            for i in range(k)])

        def _iter_q_batches():
            for qb in df._iter_filtered_batches(batch_size=bsz):
                if mg is not None and hasattr(mg, "check_batch"):
                    mg.check_batch(qb, name="kernel_pca.Q",
                                   extra_factor=3.0)
                Q = _batch_to_X(qb, X_cols)  # (b, d)
                if Q.shape[0] == 0:
                    continue
                assert self.X_fit is not None
                # K_new = kernel(Q, X_fit): (b, n_fit)
                K_new = pairwise_kernel(
                    Q, self.X_fit, kernel=self.kernel,
                    gamma=self.gamma, degree=self.degree,
                    coef0=self.coef0, memory_guard=mg,
                )
                K_centered = centerer.transform(K_new)  # (b, n_fit)
                Z = K_centered @ scaled               # (b, k)
                cols = [pa.array(Z[:, i], type=pa.float64())
                        for i in range(k)]
                yield pa.RecordBatch.from_arrays(cols, schema=schema)

        ds = Dataset.from_batches(schema, _iter_q_batches(),
                                   df._new_dataset_dir())
        return CadwDataFrame(ds, memory_guard=mg,
                             spill_dir=getattr(df, "_spill_dir", None))


def fit_kernel_pca(
    df,
    X_cols,
    *,
    n_components: Optional[int] = None,
    kernel: str = "linear",
    gamma: Optional[float] = None,
    degree: int = 3,
    coef0: float = 1.0,
    remove_zero_eig: bool = False,
    batch_size: Optional[int] = None,
    memory_guard=None,
) -> KernelPCAResult:
    """Fit Kernel PCA (sklearn parity; intrinsic O(n^2) fit transient).

    Honest bounded_by_domain {n: 1e4} (DEC-075): K = n*n*f64; + eigh copy.
    Above 1e4, raises MemoryLimitExceeded with actionable options.

    Args:
      df: CadwDataFrame with X_cols numeric.
      X_cols: list[str].
      n_components: k (None -> use all; sklearn drops zero eig then).
      kernel: "linear" (default, sklearn parity) | "rbf" | "poly" |
        "laplacian". (sigmoid/cosine deferred v0.9.201+.)
      gamma: rbf/poly/laplacian; None -> 1/d (sklearn).
      degree, coef0: poly only.
      remove_zero_eig: drop eigenvectors with eigenvalue == 0.

    Returns KernelPCAResult (fit_transform, transform, release).
    """
    if not X_cols:
        raise ValueError("fit_kernel_pca: X_cols is empty")
    if kernel not in _SUPPORTED_KERNELS:
        raise ValueError(
            f"fit_kernel_pca: kernel must be one of {_SUPPORTED_KERNELS}; "
            f"got {kernel!r}")
    if degree < 1:
        raise ValueError(
            f"fit_kernel_pca: degree must be >= 1; got {degree}")
    if gamma is not None and gamma <= 0:
        raise ValueError(
            f"fit_kernel_pca: gamma must be > 0; got {gamma}")
    missing = [c for c in X_cols if c not in df.columns]
    if missing:
        raise KeyError(
            f"fit_kernel_pca: columns missing: {missing}; "
            f"available: {df.columns}")

    mg = memory_guard or getattr(df, "_memory_guard", None)
    n_total = int(df.count())
    d = len(X_cols)
    if n_total < 2:
        raise ValueError(
            f"fit_kernel_pca: need n >= 2; got n={n_total}")

    # Honest intrinsic bound (DEC-075)
    if n_total > _MAX_N_INTRINSIC:
        kernel_gb = 2.0 * n_total * n_total * 8.0 / 1e9
        raise MemoryLimitExceeded(
            f"fit_kernel_pca: n={n_total} > intrinsic bound "
            f"{_MAX_N_INTRINSIC} (O(n^2) kernel + eigh). "
            f"Options: (a) subsample df to n<={_MAX_N_INTRINSIC}; "
            f"(b) use Nystroem approximation (v0.9.201+); "
            f"(c) if physical RAM allows, expected fit transient "
            f"~{kernel_gb:.1f} GB (raise MemoryGuard budget).",
            model="KernelPCA", params={"n": n_total, "d": d},
        )

    if batch_size is None:
        batch_size = max(1, min(n_total, 1000))
    batch_size = max(1, min(int(batch_size), n_total))

    # Pass 1: X -> in-memory (bounded by n<=1e4)
    X_parts = []
    for b in df._iter_filtered_batches(batch_size=batch_size):
        if mg is not None and hasattr(mg, "check_batch"):
            mg.check_batch(b, name="kernel_pca.X", extra_factor=2.0)
        X_parts.append(_batch_to_X(b, X_cols))
    X_fit = (np.vstack(X_parts) if len(X_parts) > 1
             else X_parts[0] if X_parts else np.empty((0, d)))

    if X_fit.shape[0] != n_total:
        raise RuntimeError(
            f"fit_kernel_pca: X rows mismatch "
            f"({X_fit.shape[0]} != {n_total})")
    if np.isnan(X_fit).any():
        raise ValueError(
            "fit_kernel_pca: X contains NaN; impute first "
            "(fit_knn_imputer) or use complete-case.")

    # Effective gamma
    gamma_eff = (1.0 / d if gamma is None else float(gamma))

    # Pass 2: K = kernel(X, X) — intrinsic O(n^2)
    if mg is not None and hasattr(mg, "check_state"):
        mg.check_state(
            n_total * n_total * 8 * 2, name="kernel_pca.K_fit_transient")
    K = pairwise_kernel(
        X_fit, X_fit, kernel=kernel, gamma=gamma_eff,
        degree=degree, coef0=coef0, memory_guard=mg,
    )

    # Centerer
    centerer = _KernelCenterer().fit(K)
    K_centered = centerer.transform(K)
    del K

    # Determine n_components
    if n_components is None:
        n_comp = n_total  # all dims (zeros dropped below)
    else:
        n_comp = min(n_total, int(n_components))
        if n_comp < 1:
            raise ValueError(
                f"fit_kernel_pca: n_components must be >= 1; "
                f"got {n_components}")

    eigvals, eigvecs = eigh_topk(K_centered, n_comp, which="LA",
                                  memory_guard=mg)
    # sklearn _check_psd_eigenvalues(enable_warnings=False) parity (P7c):
    #   1. clip negatives to 0
    #   2. clip small positives (0 < λ < small_pos_ratio * max_λ) to 0
    #      small_pos_ratio = 1e-12 (float64)
    # This makes remove_zero_eig / n_components=None keep only real rank.
    eigvals = np.maximum(eigvals, 0.0)
    if eigvals.size > 0:
        max_eig = float(eigvals.max())
        small_pos_ratio = 1e-12
        tol = small_pos_ratio * max_eig
        eigvals = np.where(
            (eigvals > 0) & (eigvals < tol), 0.0, eigvals)
    # Deterministic sign (sklearn svd_flip)
    eigvecs = _svd_flip(eigvecs)
    # Sort desc (already from eigh_topk LA)
    # Drop zero eigenvalues (sklearn: remove_zero_eig OR n_components=None)
    if remove_zero_eig or n_components is None:
        mask = eigvals > 0
        eigvals = eigvals[mask]
        eigvecs = eigvecs[:, mask]
    k_eff = eigvals.shape[0]
    if k_eff < 1:
        raise ValueError(
            "fit_kernel_pca: all eigenvalues are zero; data may be "
            "constant (variance too low)")

    assert centerer.K_fit_all_ is not None
    result = KernelPCAResult(
        X_fit=X_fit,
        X_cols=list(X_cols),
        K_fit_rows=centerer.K_fit_rows_,
        K_fit_all=float(centerer.K_fit_all_),
        eigenvalues=eigvals.astype(np.float64),
        eigenvectors=eigvecs.astype(np.float64),
        n_components=int(k_eff),
        kernel=kernel,
        gamma=float(gamma_eff),
        degree=int(degree),
        coef0=float(coef0),
        n_train=int(n_total),
    )

    try:
        log_fit("kernel_pca", state_bytes=result.state_nbytes())
    except Exception:
        pass

    return result

class KernelPCA(StatefulTransformer):
    """Kernel PCA transformer step (Scholkopf, Smola, Muller 1998; Pattern A — inline).

    - fit(df, target=None) -> self: computes centered Gram matrix K = kernel(X, X),
      extracts top eigenvectors via `eigh_topk` + `_svd_flip`, and stores
      `X_fit_`, `K_fit_rows_`, `K_fit_all_`, `eigenvalues_`, and `eigenvectors_`.
    - transform(df) -> CadwDataFrame: streams batches and appends kernel principal
      components `{output_prefix}_{0..k-1}` (`float64`) out-of-core via
      `pairwise_kernel(Q, X_fit)`.
    - to_dict() / from_dict(d) — JSON-compatible state serialization.
    """
    _layer = "intrinsic"
    cadw_function = "fit_kernel_pca"

    __slots__ = (
        "_X_cols",
        "_n_components_init",
        "_kernel",
        "_gamma_init",
        "_degree",
        "_coef0",
        "_remove_zero_eig",
        "_batch_size",
        "_output_prefix",
        "_X_fit",
        "_K_fit_rows",
        "_K_fit_all",
        "_eigenvalues",
        "_eigenvectors",
        "_n_components",
        "_gamma",
        "_n_train",
    )

    def __init__(
        self,
        X_cols: Optional[Sequence[str] | str] = None,
        *,
        n_components: Optional[int] = None,
        kernel: str = "linear",
        gamma: Optional[float] = None,
        degree: int = 3,
        coef0: float = 1.0,
        remove_zero_eig: bool = False,
        batch_size: Optional[int] = None,
        output_prefix: str = "kp",
    ) -> None:
        if kernel not in _SUPPORTED_KERNELS:
            raise ValueError(
                f"KernelPCA: kernel must be one of {_SUPPORTED_KERNELS}; got {kernel!r}"
            )
        if int(degree) < 1:
            raise ValueError(f"KernelPCA: degree must be >= 1; got {degree}")
        if gamma is not None and float(gamma) <= 0.0:
            raise ValueError(f"KernelPCA: gamma must be > 0; got {gamma}")
        if n_components is not None and int(n_components) < 1:
            raise ValueError(
                f"KernelPCA: n_components must be >= 1; got {n_components}"
            )
        if isinstance(X_cols, str):
            self._X_cols: Optional[list[str]] = [X_cols]
        elif X_cols is not None:
            self._X_cols = list(X_cols)
        else:
            self._X_cols = None

        self._n_components_init: Optional[int] = (
            int(n_components) if n_components is not None else None
        )
        self._kernel = str(kernel)
        self._gamma_init: Optional[float] = (
            float(gamma) if gamma is not None else None
        )
        self._degree = int(degree)
        self._coef0 = float(coef0)
        self._remove_zero_eig = bool(remove_zero_eig)
        self._batch_size = batch_size
        self._output_prefix = str(output_prefix)

        self._X_fit: Optional[np.ndarray] = None
        self._K_fit_rows: Optional[np.ndarray] = None
        self._K_fit_all: float = 0.0
        self._eigenvalues: Optional[np.ndarray] = None
        self._eigenvectors: Optional[np.ndarray] = None
        self._n_components: int = 0
        self._gamma: float = 1.0
        self._n_train: int = 0

    @property
    def X_fit_(self) -> Optional[np.ndarray]:
        return self._X_fit

    @property
    def eigenvalues_(self) -> Optional[np.ndarray]:
        return self._eigenvalues

    @property
    def eigenvectors_(self) -> Optional[np.ndarray]:
        return self._eigenvectors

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
            raise ValueError("KernelPCA: X_cols must be non-empty")
        missing = [c for c in cols if c not in df._columns]
        if missing:
            raise KeyError(
                f"KernelPCA: columns missing: {missing}; available: {df._columns}"
            )
        return cols

    def fit(self, df, target=None, *, memory_guard: Optional[MemoryGuard] = None):
        cols = self._resolve_cols(df, target=target)
        self._X_cols = cols
        mg = memory_guard if memory_guard is not None else getattr(df, "_memory_guard", None)

        res = fit_kernel_pca(
            df,
            cols,
            n_components=self._n_components_init,
            kernel=self._kernel,
            gamma=self._gamma_init,
            degree=self._degree,
            coef0=self._coef0,
            remove_zero_eig=self._remove_zero_eig,
            batch_size=self._batch_size,
            memory_guard=mg,
        )
        assert (
            res.X_fit is not None
            and res.K_fit_rows is not None
            and res.eigenvalues is not None
            and res.eigenvectors is not None
        )
        self._X_fit = res.X_fit.copy()
        self._K_fit_rows = res.K_fit_rows.copy()
        self._K_fit_all = float(res.K_fit_all)
        self._eigenvalues = res.eigenvalues.copy()
        self._eigenvectors = res.eigenvectors.copy()
        self._n_components = int(res.n_components)
        self._gamma = float(res.gamma)
        self._n_train = int(res.n_train)
        self._fitted_ = True
        return self

    def fit_transform(self) -> np.ndarray:
        self._ensure_ready_for("fit_transform")
        assert self._eigenvectors is not None and self._eigenvalues is not None
        return (
            self._eigenvectors * np.sqrt(self._eigenvalues)[None, :]
        ).astype(np.float64)

    def transform(self, df):
        self._ensure_ready_for("transform")
        assert (
            self._X_cols is not None
            and self._X_fit is not None
            and self._K_fit_rows is not None
            and self._eigenvalues is not None
            and self._eigenvectors is not None
        )
        self._ensure_input_columns(
            self._X_cols, df._columns, operation="transform"
        )
        k = self._n_components
        orig_schema = df._dataset.schema
        assert orig_schema is not None
        out_fields = [orig_schema.field(c) for c in df._columns]
        for i in range(k):
            out_fields.append(
                pa.field(f"{self._output_prefix}_{i}", pa.float64(), nullable=True)
            )
        out_schema = pa.schema(out_fields)

        nonzero = np.flatnonzero(self._eigenvalues)
        scaled = np.zeros_like(self._eigenvectors)
        scaled[:, nonzero] = (
            self._eigenvectors[:, nonzero] / np.sqrt(self._eigenvalues[nonzero])
        )

        centerer = _KernelCenterer()
        centerer.K_fit_rows_ = self._K_fit_rows
        centerer.K_fit_all_ = self._K_fit_all

        cols = self._X_cols
        X_fit = self._X_fit
        kernel = self._kernel
        gamma = self._gamma
        degree = self._degree
        coef0 = self._coef0
        mg = getattr(df, "_memory_guard", None)

        def _iter_pred():
            for qb in df._iter_filtered_batches(batch_size=self._batch_size):
                if mg is not None and hasattr(mg, "check_batch"):
                    mg.check_batch(qb, name="kernel_pca.Q", extra_factor=3.0)
                Q = _batch_to_X(qb, cols)
                m = len(Q)
                if m == 0:
                    Z = np.zeros((0, k), dtype=np.float64)
                else:
                    K_new = pairwise_kernel(
                        Q,
                        X_fit,
                        kernel=kernel,
                        gamma=gamma,
                        degree=degree,
                        coef0=coef0,
                        memory_guard=mg,
                    )
                    K_centered = centerer.transform(K_new)
                    Z = K_centered @ scaled
                arrays = [qb.column(c) for c in df._columns]
                for i in range(k):
                    arrays.append(pa.array(Z[:, i], type=pa.float64()))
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
        k_est = self._n_components_init if self._n_components_init is not None else min(d, 10)
        try:
            return int(
                estimate_card_state_bytes(
                    "fit_kernel_pca",
                    dc,
                    d_override=d,
                    n_components=k_est,
                    k_est=k_est,
                )
            )
        except KeyError:
            n = max(1, int(dc.n_rows))
            return int(256 + n * d * 8 + n * 8 + k_est * 8 + n * k_est * 8)

    def state_bytes(self) -> int:
        if (
            not self._fitted_
            or self._X_fit is None
            or self._K_fit_rows is None
            or self._eigenvalues is None
            or self._eigenvectors is None
        ):
            return 0
        cols_b = sum(len(c) + 56 for c in (self._X_cols or ())) + 64
        return int(
            256
            + cols_b
            + self._X_fit.nbytes
            + self._K_fit_rows.nbytes
            + 8
            + self._eigenvalues.nbytes
            + self._eigenvectors.nbytes
        )

    def to_dict(self) -> dict:
        return {
            "X_cols": self._X_cols,
            "n_components_init": self._n_components_init,
            "kernel": self._kernel,
            "gamma_init": self._gamma_init,
            "degree": self._degree,
            "coef0": self._coef0,
            "remove_zero_eig": self._remove_zero_eig,
            "batch_size": self._batch_size,
            "output_prefix": self._output_prefix,
            "n_components": self._n_components,
            "gamma": self._gamma,
            "n_train": self._n_train,
            "K_fit_all": self._K_fit_all,
            "X_fit": self._X_fit.tolist() if self._X_fit is not None else None,
            "K_fit_rows": (
                self._K_fit_rows.tolist() if self._K_fit_rows is not None else None
            ),
            "eigenvalues": (
                self._eigenvalues.tolist() if self._eigenvalues is not None else None
            ),
            "eigenvectors": (
                self._eigenvectors.tolist() if self._eigenvectors is not None else None
            ),
            "fitted": bool(self._fitted_),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "KernelPCA":
        obj = cls(
            X_cols=d.get("X_cols"),
            n_components=d.get("n_components_init"),
            kernel=d.get("kernel", "linear"),
            gamma=d.get("gamma_init"),
            degree=d.get("degree", 3),
            coef0=d.get("coef0", 1.0),
            remove_zero_eig=d.get("remove_zero_eig", False),
            batch_size=d.get("batch_size"),
            output_prefix=d.get("output_prefix", "kp"),
        )
        if d.get("fitted") and d.get("X_fit") is not None:
            obj._X_fit = np.asarray(d["X_fit"], dtype=np.float64)
            obj._K_fit_rows = np.asarray(d["K_fit_rows"], dtype=np.float64)
            obj._K_fit_all = float(d.get("K_fit_all", 0.0))
            obj._eigenvalues = np.asarray(d["eigenvalues"], dtype=np.float64)
            obj._eigenvectors = np.asarray(d["eigenvectors"], dtype=np.float64)
            obj._n_components = int(d.get("n_components", len(obj._eigenvalues)))
            obj._gamma = float(d.get("gamma", 1.0))
            obj._n_train = int(d.get("n_train", len(obj._X_fit)))
            obj._fitted_ = True
        return obj


def _register_kernel_pca():
    """Register KernelPCA with Pipeline step registry."""
    try:
        from cadw.pipeline import register_step_type
    except Exception:
        return
    try:
        register_step_type(KernelPCA.__name__, KernelPCA)
    except Exception:
        pass


_register_kernel_pca()
