
"""Principal Component Analysis (v0.7.2).

Composition: Reduce (CovarianceOp) → eigh. Peak RAM = batch + O(d²).

Model:
    Fit: cov (d×d), mean (d), eigh → components (k, d).
    Transform: (X - mean) @ components.T.
    Inverse: Z @ components + mean.

    sklearn.PCA-compatible attributes:
    - components_               (k, d)
    - mean_                     (d,)
    - explained_variance_       (k,)
    - explained_variance_ratio_ (k,)
    - singular_values_          (k,)
"""
from __future__ import annotations

from cadw.steps.base import Transformer

from cadw.ml._common import _column_to_f64, _stack_numeric

from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional, Sequence, overload

import numpy as np
import pyarrow as pa

from cadw.core.memory_guard import MemoryGuard
from cadw.ops.reduce import reduce
from cadw.ops.reduce import CovarianceMeanOp

if TYPE_CHECKING:  # v0.9.9 (B2): forward-annotation only
    from cadw.dataframe import CadwDataFrame



@dataclass
class PCA:
    """Fitted PCA model (sklearn.PCA-compatible attributes).

    v0.9.9 (B4): PCA is a *fitted-model* class — constructor takes
    all fitted attributes; `n_components` is NOT an __init__ kwarg.
    Use `fit_pca(df, X_cols, n_components=...)` (or
    `CadwDataFrame.fit_pca(...)`) to produce a PCA instance.
    """

    components_: np.ndarray             # (k, d)
    mean_: np.ndarray                   # (d,)
    explained_variance_: np.ndarray     # (k,)
    explained_variance_ratio_: np.ndarray  # (k,)
    singular_values_: np.ndarray        # (k,)
    feature_names_: list[str]
    n_components_: int
    n_samples_: int
    n_features_in_: int
    fitted_: bool = True
    method_: str = "exact"   # v0.9.93: "exact" | "randomized"

    def to_dict(self) -> dict:
        return {
            "components": self.components_.tolist(),
            "mean": self.mean_.tolist(),
            "explained_variance": self.explained_variance_.tolist(),
            "explained_variance_ratio": (
                self.explained_variance_ratio_.tolist()
            ),
            "singular_values": self.singular_values_.tolist(),
            "feature_names": self.feature_names_,
            "n_components": int(self.n_components_),
            "n_samples": int(self.n_samples_),
            "method": getattr(self, "method_", "exact"),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "PCA":
        """v0.9.239: symmetric with to_dict (used by PCAProjector.from_dict).

        Dataclass fields restored 1:1. n_features_in_ = len(feature_names)
        (derived, not stored in to_dict — symmetric roundtrip).
        """
        return cls(
            components_=np.asarray(d["components"], dtype=np.float64),
            mean_=np.asarray(d["mean"], dtype=np.float64),
            explained_variance_=np.asarray(
                d["explained_variance"], dtype=np.float64),
            explained_variance_ratio_=np.asarray(
                d["explained_variance_ratio"], dtype=np.float64),
            singular_values_=np.asarray(
                d["singular_values"], dtype=np.float64),
            feature_names_=list(d["feature_names"]),
            n_components_=int(d["n_components"]),
            n_samples_=int(d["n_samples"]),
            n_features_in_=len(d["feature_names"]),
            fitted_=True,
            method_=d.get("method", "exact"),
        )

    def state_nbytes(self) -> int:
        """Persistent state RAM (bytes).

        v0.9.138: formula from code (AP23). Stored:
          components_ (k*d*f64) + mean_ (d*f64)
          + explained_variance_ (k*f64)
          + explained_variance_ratio_ (k*f64)
          + singular_values_ (k*f64) + header 256.
        """
        return int(
            self.components_.nbytes + self.mean_.nbytes
            + self.explained_variance_.nbytes
            + self.explained_variance_ratio_.nbytes
            + self.singular_values_.nbytes + 256)

    def _check_features(self, X: np.ndarray) -> None:
        if X.shape[1] != self.n_features_in_:
            raise ValueError(
                f"PCA: X has {X.shape[1]} features, "
                f"expected {self.n_features_in_}"
            )

    @overload
    def transform(self, X: np.ndarray) -> np.ndarray: ...

    @overload
    def transform(self, X: "CadwDataFrame") -> "CadwDataFrame": ...

    def transform(self, X):
        """Project X to principal component space.

        - np.ndarray (n, d) → (n, k)
        - CadwDataFrame → CadwDataFrame with `pc0..pc{k-1}` columns.
          Rows with null feature → null PC values.
        """
        if isinstance(X, np.ndarray):
            if X.ndim == 1:
                X = X.reshape(1, -1)
            self._check_features(X)
            return (X - self.mean_) @ self.components_.T

        from cadw.dataframe import CadwDataFrame
        from cadw.dataset import Dataset
        if not isinstance(X, CadwDataFrame):
            raise TypeError(
                f"transform: X must be np.ndarray or CadwDataFrame; "
                f"got {type(X).__name__}"
            )
        for c in self.feature_names_:
            if c not in X.columns:
                raise KeyError(f"transform: column {c!r} not in df")

        orig_schema = X._dataset.schema
        assert orig_schema is not None
        out_fields = [orig_schema.field(c) for c in X._columns]
        for i in range(self.n_components_):
            out_fields.append(pa.field(f"pc{i}", pa.float64(), nullable=True))
        out_schema = pa.schema(out_fields)
        mean = self.mean_
        comp = self.components_

        def _iter_transform():
            for b in X._iter_filtered_batches():
                Xm = _stack_numeric(b, self.feature_names_)
                n = len(Xm)
                proj = np.full((n, self.n_components_), np.nan, dtype=np.float64)
                mask = ~np.isnan(Xm).any(axis=1)
                if mask.any():
                    Xv = Xm[mask]
                    proj[mask] = (Xv - mean) @ comp.T
                arrays = [b.column(c) for c in X._columns]
                for i in range(self.n_components_):
                    col_np = proj[:, i]
                    null_mask = np.asarray(np.isnan(col_np), dtype=np.bool_)
                    arr = pa.array(
                        col_np, type=pa.float64(),
                        mask=null_mask if bool(null_mask.any()) else None,
                    )
                    arrays.append(arr)
                yield pa.RecordBatch.from_arrays(arrays, schema=out_schema)

        new_ds = Dataset.from_batches(
            out_schema, _iter_transform(), X._new_dataset_dir()
        )
        return CadwDataFrame(
            new_ds,
            memory_guard=X._memory_guard,
            spill_dir=X._spill_dir,
        )

    def fit_transform(self, df) -> "CadwDataFrame":
        """Fit on df, then transform. For CadwDataFrame input returns df
        with `pc0..pc{k-1}` columns (original columns preserved)."""
        self._fit_df = df  # noqa (for callers who use both)
        return self.transform(df)

    def inverse_transform(self, Z):
        """Reconstruct feature space from PC space.

        - np.ndarray (n, k) → (n, d)
        - CadwDataFrame with pc0..pc{k-1} → CadwDataFrame with feature
          columns overwritten (reconstructed values, float64).
        """
        if isinstance(Z, np.ndarray):
            if Z.ndim == 1:
                Z = Z.reshape(1, -1)
            if Z.shape[1] != self.n_components_:
                raise ValueError(
                    f"inverse_transform: Z has {Z.shape[1]} components, "
                    f"expected {self.n_components_}"
                )
            return Z @ self.components_ + self.mean_

        from cadw.dataframe import CadwDataFrame
        from cadw.dataset import Dataset
        if not isinstance(Z, CadwDataFrame):
            raise TypeError(
                f"inverse_transform: Z must be np.ndarray or CadwDataFrame; "
                f"got {type(Z).__name__}"
            )
        pc_cols = [f"pc{i}" for i in range(self.n_components_)]
        for c in pc_cols:
            if c not in Z.columns:
                raise KeyError(f"inverse_transform: column {c!r} not in df")

        orig_schema = Z._dataset.schema
        assert orig_schema is not None
        existing_features = set(self.feature_names_) & set(Z._columns)
        passthrough_cols = [
            c for c in Z._columns if c not in existing_features
        ]
        out_fields = [orig_schema.field(c) for c in passthrough_cols]
        for name in self.feature_names_:
            out_fields.append(pa.field(name, pa.float64(), nullable=True))
        out_schema = pa.schema(out_fields)
        comp = self.components_
        mean = self.mean_

        def _iter_inv():
            for b in Z._iter_filtered_batches():
                Zm = np.column_stack(
                    [_column_to_f64(b.column(c)) for c in pc_cols]
                )
                n = len(Zm)
                recon = np.full((n, self.n_features_in_), np.nan,
                                dtype=np.float64)
                mask = ~np.isnan(Zm).any(axis=1)
                if mask.any():
                    recon[mask] = Zm[mask] @ comp + mean
                arrays = [b.column(c) for c in passthrough_cols]
                for i in range(self.n_features_in_):
                    col_np = recon[:, i]
                    null_mask = np.asarray(np.isnan(col_np), dtype=np.bool_)
                    arr = pa.array(
                        col_np, type=pa.float64(),
                        mask=null_mask if bool(null_mask.any()) else None,
                    )
                    arrays.append(arr)
                yield pa.RecordBatch.from_arrays(arrays, schema=out_schema)

        new_ds = Dataset.from_batches(
            out_schema, _iter_inv(), Z._new_dataset_dir()
        )
        return CadwDataFrame(
            new_ds,
            memory_guard=Z._memory_guard,
            spill_dir=Z._spill_dir,
        )


def _fit_pca_randomized(df, X_cols, k, mg, n_oversamples, random_state):
    """Randomized SVD wrapper returning PCA-compatible model.

    Uses cadw.ml.randsvd.fit_randomized_svd (already OOC via Reduce +
    power iterations on (n, k) state). Convert its output to PCA
    convention:
      components_       <- randsvd.components_  (k, d)
      mean_             <- randsvd.mean_        (d,)
      singular_values_  <- randsvd.singular_values_  (k,)
      explained_var_    <- singular_values^2 / (n-1)  [sample var]
      explained_var_ratio_ <- singular_values^2 / sum_all_sv^2
    The last requires one extra pass for total sum of squared centered X
    (trace(cov)·(n-1)); randsvd.explained_variance_ratio() provides it.

    Covariance_ is not exposed on PCA; only components/ev/ratios.
    Deterministic given random_state.
    """
    from cadw.ml.randsvd import fit_randomized_svd

    svd = fit_randomized_svd(
        df, X_cols, n_components=int(k),
        n_oversamples=int(n_oversamples),
        seed=int(random_state),
        memory_guard=mg)

    # n_samples for sample-variance conversion.
    # v0.9.138 (DEC-023 pattern): auto-derive batch_size if None.
    # CovarianceMeanOp state = cov(d,d) + mean(d) = d*d*8 + d*8.
    n_samples = 0
    for b in df._iter_filtered_batches(batch_size=1000):
        n_samples += b.num_rows

    if n_samples < 2:
        raise ValueError(
            f"fit_pca: need at least 2 valid rows; got {n_samples}")

    sv = np.asarray(svd.singular_values_, dtype=np.float64)
    ev = (sv ** 2) / max(n_samples - 1, 1)
    ratio = svd.explained_variance_ratio(df, memory_guard=mg)
    ratio = np.asarray(ratio, dtype=np.float64)
    if ratio.size > 0 and ratio.sum() > 1e-12:
        total_var = float(ev.sum() / ratio.sum())
    else:
        total_var = float(ev.sum())
    if total_var > 0.0:
        ev_ratio = ev / total_var
    else:
        ev_ratio = np.zeros_like(ev)

    from cadw.ml._logging import log_fit
    log_fit("pca",
            state_bytes=int(svd.components_.nbytes + sv.nbytes))

    return PCA(
        components_=svd.components_,
        mean_=svd.mean_,
        explained_variance_=ev,
        explained_variance_ratio_=ev_ratio,
        singular_values_=sv,
        feature_names_=list(X_cols),
        n_components_=int(k),
        n_samples_=int(n_samples),
        n_features_in_=len(X_cols),
        method_="randomized",
    )


def fit_pca(
    df,
    X_cols,
    n_components: Optional[int] = None,
    *,
    method: str = "auto",
    n_oversamples: int = 10,
    random_state: int = 0,
    batch_size: "int | None" = None,
    memory_guard: Optional[MemoryGuard] = None,
) -> PCA:
    """Fit PCA via Reduce(CovarianceOp) + eigh.

    - X_cols: numeric feature columns.
    - n_components: k (default = len(X_cols)).
    - memory_guard: default df._memory_guard.

    Peak RAM = batch + O(d²). Independent of N.

    Raises: ValueError, KeyError, TypeError as in fit_linear.
    """
    if isinstance(X_cols, str):
        X_cols = [X_cols]
    else:
        X_cols = list(X_cols)
    if not X_cols:
        raise ValueError("fit_pca: X_cols must be non-empty")
    for c in X_cols:
        if c not in df.columns:
            raise KeyError(f"fit_pca: column {c!r} not in df")

    schema = df._dataset.schema
    assert schema is not None
    for c in X_cols:
        t = schema.field(c).type
        if not (pa.types.is_integer(t) or pa.types.is_floating(t)):
            raise TypeError(
                f"fit_pca: column {c!r} has type {t}; "
                f"numeric required (use encode_categorical for strings)"
            )

    d = len(X_cols)
    if n_components is None:
        k = d
    else:
        if not isinstance(n_components, int):
            raise TypeError(
                f"fit_pca: n_components must be int or None; "
                f"got {type(n_components).__name__}"
            )
        if not (1 <= n_components <= d):
            raise ValueError(
                f"fit_pca: n_components must be in [1, {d}]; "
                f"got {n_components}"
            )
        k = n_components

    mg = memory_guard or df._memory_guard

    # v0.9.93: method routing.
    if method not in ("auto", "exact", "randomized"):
        raise ValueError(
            f"fit_pca: method must be 'auto'|'exact'|'randomized'; "
            f"got {method!r}")
    if method == "auto":
        if mg is None or d <= 1000:
            method = "exact"
        else:
            est_closed = 3 * d * d * 8
            avail_fn = getattr(mg, "available_bytes", None)
            if callable(avail_fn):
                try:
                    avail = int(avail_fn())  # type: ignore[arg-type]
                    method = (
                        "randomized"
                        if est_closed > int(avail * 0.5)
                        else "exact"
                    )
                except Exception:
                    method = "exact"
            else:
                method = "exact"

    if method == "randomized":
        if n_oversamples < 0:
            raise ValueError(
                f"fit_pca: n_oversamples must be >= 0; got {n_oversamples}")
        return _fit_pca_randomized(
            df, X_cols, k, mg, n_oversamples, random_state)

    # v0.8.0: CovarianceMeanOp returns cov + mean + n in one pass.
    # 2× I/O reduction vs v0.7.2 (which re-scanned for mean).
    op = CovarianceMeanOp(X_cols)
    if mg is None:
        mg = MemoryGuard(max_memory_mb=64)
    res = reduce(df._iter_filtered_batches(batch_size=batch_size),
                 op, mg, log=False)

    cov = res["cov"]
    mean = res["mean"]
    n_valid = res["n"]

    if n_valid < 2:
        raise ValueError(
            f"fit_pca: need at least 2 valid rows; got {n_valid}"
        )

    # eigendecomposition: eigh returns ascending eigenvalues
    # v0.9.138: G2 — guard before eigh. eigh allocates (d,) eigvals
    # + (d,d) eigvecs = 2*d*d*8 + d*8. Without this, tight guard
    # silently OOMs at d=1000+ (cov 8MB, eigh adds 16MB).
    if mg is not None:
        try:
            mg.check_state(int(2 * d * d * 8 + d * 8),
                           name="pca.eigh")
        except AttributeError:
            pass  # duck-typed guard without check_state
    eigvals, eigvecs = np.linalg.eigh(cov)
    # Sort descending
    order = np.argsort(eigvals)[::-1]
    eigvals = eigvals[order]
    eigvecs = eigvecs[:, order]

    # Take top k
    explained_variance = eigvals[:k]
    components = eigvecs[:, :k].T  # (k, d)
    total_var = eigvals.sum()
    if total_var > 0:
        explained_variance_ratio = explained_variance / total_var
    else:
        explained_variance_ratio = np.zeros(k, dtype=np.float64)

    # singular_values_ = sqrt(eigenvalue × (n-1)) — sklearn convention
    singular_values = np.sqrt(np.maximum(explained_variance * (n_valid - 1), 0))

    # v0.9.34 (A9): uniform ML log. PCA is one-shot (eigendecomp).
    from cadw.ml._logging import log_fit
    log_fit("pca", state_bytes=int(components.nbytes + explained_variance.nbytes))
    return PCA(
        components_=components,
        mean_=mean,
        explained_variance_=explained_variance,
        explained_variance_ratio_=explained_variance_ratio,
        singular_values_=singular_values,
        feature_names_=list(X_cols),
        n_components_=int(k),
        n_samples_=int(n_valid),
        n_features_in_=int(d),
        method_="exact",
    )


class PCAProjector(Transformer):
    """Barrier PCA transformer step (standalone + Pipeline).

    Pattern C — публичное numpy-ядро.
    Wraps `fit_pca` and `PCA` for Pipeline and standalone Step usage.
    """
    _layer = "intrinsic"
    is_barrier = True
    cadw_function = "fit_pca"

    def __init__(self, X_cols=None, n_components=None, batch_size=None,
                 output_prefix="pc"):
        if n_components is None:
            raise ValueError("PCAProjector: n_components required")
        self._X_cols = X_cols  # None | str (fnmatch) | list[str|int]
        self._n_components = int(n_components)
        self._batch_size = batch_size
        self._output_prefix = str(output_prefix)
        self._model: Optional[PCA] = None
        self._feature_names_: Optional[list[str]] = None

    @property
    def model_(self) -> Optional[PCA]:
        return self._model

    def _resolve_feature_names(self, names, target=None) -> list[str]:
        # target unused (PCA is unsupervised), kept for API parity
        spec = self._X_cols
        if spec is None:
            return list(names)
        if isinstance(spec, str):
            import fnmatch
            return [c for c in names if fnmatch.fnmatchcase(c, spec)]
        out: list[str] = []
        for s in spec:
            if isinstance(s, int):
                out.append(names[s])
            else:
                if s not in names:
                    raise KeyError(f"PCAProjector: {s!r} not in {names}")
                out.append(s)
        return out

    def _resolve_features(self, names) -> list[str]:
        return self._resolve_feature_names(names)

    def output_schema(self, input_schema: pa.Schema) -> pa.Schema:
        drop = set(
            self._feature_names_
            or self._resolve_features(list(input_schema.names))
        )
        fields = [f for f in input_schema if f.name not in drop]
        for i in range(self._n_components):
            fields.append(
                pa.field(f"{self._output_prefix}{i}", pa.float64(), nullable=True)
            )
        return pa.schema(fields)

    def _formula_extras(self) -> dict:
        d = (
            len(self._feature_names_)
            if self._feature_names_
            else (len(self._X_cols) if isinstance(self._X_cols, list) else 1)
        )
        return {
            "d": d,
            "k": int(self._n_components),
            "n_components": int(self._n_components),
        }

    def fit(self, df, target=None, *, memory_guard: Optional[MemoryGuard] = None):
        self._feature_names_ = self._resolve_features(list(df._columns))
        _params = self._plan_batch(df)
        mg = memory_guard if memory_guard is not None else getattr(df, "_memory_guard", None)
        self._model = fit_pca(
            df,
            self._feature_names_,
            n_components=self._n_components,
            memory_guard=mg,
            batch_size=self._batch_size,
        )
        self._fitted_ = True
        return self

    def transform_numpy(self, X: np.ndarray) -> np.ndarray:
        self._ensure_ready_for("transform_numpy")
        assert self._model is not None
        return np.asarray(self._model.transform(X), dtype=np.float64)

    def inverse_transform_numpy(self, Z: np.ndarray) -> np.ndarray:
        self._ensure_ready_for("inverse_transform_numpy")
        assert self._model is not None
        return np.asarray(self._model.inverse_transform(Z), dtype=np.float64)

    def transform(self, df: "CadwDataFrame") -> "CadwDataFrame":
        self._ensure_ready_for("transform")
        assert self._model is not None and self._feature_names_ is not None
        self._ensure_input_columns(self._feature_names_, df._columns)
        out = self._model.transform(df)
        if self._output_prefix != "pc":
            renames = {
                f"pc{i}": f"{self._output_prefix}{i}"
                for i in range(self._n_components)
            }
            out = out.rename(renames)
        return out

    def estimate_state_bytes(self, dc) -> int:
        from cadw.core.yaml_formula_model import estimate_card_state_bytes

        if self._feature_names_ is not None:
            d = len(self._feature_names_)
        elif isinstance(self._X_cols, list):
            d = len(self._X_cols)
        else:
            d = max(1, len(dc.schema))
        k = self._n_components
        return int(
            estimate_card_state_bytes("fit_pca", dc, d_override=d, k=k, k_est=k)
        )

    def state_bytes(self) -> int:
        if self._model is None:
            return 0
        return int(self._model.state_nbytes())

    def to_dict(self) -> dict:
        out = {
            "X_cols": self._X_cols,
            "n_components": self._n_components,
            "batch_size": self._batch_size,
            "output_prefix": self._output_prefix,
            "feature_names_": self._feature_names_,
        }
        if self._model is not None:
            out["state"] = self._model.to_dict()
        return out

    @classmethod
    def from_dict(cls, d: dict) -> "PCAProjector":
        step = cls(
            d.get("X_cols"),
            d.get("n_components"),
            batch_size=d.get("batch_size"),
            output_prefix=d.get("output_prefix", "pc"),
        )
        step._feature_names_ = d.get("feature_names_")
        if "state" in d:
            step._model = PCA.from_dict(d["state"])
            if step._feature_names_ is None and step._X_cols is None:
                step._feature_names_ = list(step._model.feature_names_)
            step._fitted_ = True
        return step


def _register_pca():
    """Register PCAProjector with Pipeline step registry."""
    try:
        from cadw.pipeline import register_step_type
    except Exception:
        return
    try:
        register_step_type(PCAProjector.__name__, PCAProjector)
    except Exception:
        pass


_register_pca()

