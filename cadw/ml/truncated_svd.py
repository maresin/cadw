"""Truncated SVD (sklearn parity, algorithm='arpack' via svd_topk).

Sklearn TruncatedSVD(algorithm='arpack', tol=0) parity (P1/P3):
  singular_values_: same
  components_: V.T (after svd_flip)
  explained_variance_: np.var(X @ V, axis=0)
  explained_variance_ratio_: explained_variance_ / np.var(X, axis=0).sum()
  transform: X @ components_.T

algorithm='randomized' (sklearn default) deferred v0.9.206 (power
iteration impl; svd_topk is exact arpack-equivalent).

Pattern #1 (ROADMAP §OOC by primitive): batch-layer, axis=n_rows.
svd_topk does chunked Gram; fit+transform stream df via _iter_filtered_batches.
State O(model) = O(d·k + k). bounded_by_domain {d: 1e4} (from svd_topk).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np
import pyarrow as pa

from cadw.core.memory_guard import MemoryGuard
from cadw.core.spill import SpillArray
from cadw.dataset import Dataset
from cadw.ml._logging import log_fit
from cadw.ops.batch import batch_to_float64_matrix as _batch_to_X
from cadw.ops.linalg import svd_topk
from cadw.steps.base import StatefulTransformer


@dataclass
class TruncatedSVDResult:
    """TruncatedSVD fit result (sklearn parity, algorithm='arpack').

    components_ (k, d) = V.T
    singular_values_ (k,) descending
    explained_variance_ (k,)
    explained_variance_ratio_ (k,)

    transform(df) -> CadwDataFrame with cols svd_0..svd_{k-1}, OOC in n
    via SpillArray + stream.
    """
    components_: Optional[np.ndarray] = None
    singular_values_: Optional[np.ndarray] = None
    explained_variance_: Optional[np.ndarray] = None
    explained_variance_ratio_: Optional[np.ndarray] = None
    X_cols: list = field(default_factory=list)
    n_components: int = 0
    n_train: int = 0
    algorithm: str = "arpack"
    n_features_in_: int = 0

    def state_nbytes(self) -> int:
        if self.components_ is None:
            return 0
        sz = 256
        sz += int(self.components_.nbytes)
        if self.singular_values_ is not None:
            sz += int(self.singular_values_.nbytes)
        if self.explained_variance_ is not None:
            sz += int(self.explained_variance_.nbytes)
        if self.explained_variance_ratio_ is not None:
            sz += int(self.explained_variance_ratio_.nbytes)
        return int(sz)

    def release_train_state(self) -> None:
        """Clear components_ etc. (idempotent). transform raises after."""
        self.components_ = None
        self.singular_values_ = None
        self.explained_variance_ = None
        self.explained_variance_ratio_ = None

    def transform(self, df, X_cols=None, *, batch_size=None,
                  memory_guard=None, output="auto"):
        """Project Q (n_q, d) -> (n_q, n_components) via X @ components_.T.

        Streaming: OOC in n_q via SpillArray. Returns CadwDataFrame.
        """
        if self.components_ is None:
            raise RuntimeError(
                "TruncatedSVDResult.transform: model released")
        X_cols = list(X_cols) if X_cols is not None else list(self.X_cols)
        if set(X_cols) != set(self.X_cols):
            raise ValueError(
                f"TruncatedSVDResult.transform: X_cols mismatch "
                f"(fit: {self.X_cols}, got: {X_cols})")
        X_cols = list(self.X_cols)  # reorder to fit order

        k = self.n_components
        n_q = int(df.count())
        if n_q == 0:
            raise ValueError("TruncatedSVDResult.transform: df is empty")

        mg = memory_guard or getattr(df, "_memory_guard", None)
        d = len(X_cols)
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

        spill_ratio = {"memory": 1.0, "auto": 0.5, "disk": 0.0}.get(
            output, 0.5)
        buf = SpillArray(
            guard=mg, width=k, dtype=np.float64,
            name="truncated_svd.transform", spill_ratio=spill_ratio)

        Xt = self.components_  # (k, d)
        for b in df._iter_filtered_batches(batch_size=bsz):
            if mg is not None and hasattr(mg, "check_batch"):
                mg.check_batch(b, name="truncated_svd.Q", extra_factor=3.0)
            X_b = _batch_to_X(b, X_cols)
            if len(X_b) == 0:
                continue
            Z_b = X_b @ Xt.T  # (b, k)
            buf.write_array(Z_b)
        result = buf.finalize()

        from cadw.dataset.dataset import Dataset as _InternalDataset
        from cadw import CadwDataFrame
        schema = pa.schema([pa.field(f"svd_{i}", pa.float64())
                            for i in range(k)])

        if isinstance(result, np.ndarray):
            cols = {f"svd_{i}": pa.array(result[:, i], type=pa.float64())
                    for i in range(k)}
            return CadwDataFrame.from_table(
                pa.table(cols), memory_guard=mg,
                spill_dir=getattr(df, "_spill_dir", None))

        def _iter_z():
            for chunk in result:  # type: ignore[union-attr]
                arr = np.asarray(chunk)
                if arr.ndim == 1:
                    arr = arr[:, None]
                cols = [pa.array(arr[:, i], type=pa.float64())
                        for i in range(k)]
                yield pa.RecordBatch.from_arrays(cols, schema=schema)

        ds = _InternalDataset.from_batches(schema, _iter_z(), df._new_dataset_dir())
        return CadwDataFrame(ds, memory_guard=mg,
                             spill_dir=getattr(df, "_spill_dir", None))

    def fit_transform(self, df, X_cols=None, *, batch_size=None,
                      memory_guard=None, output="auto"):
        """Sklearn parity: fit_transform = transform (components_ fixed)."""
        return self.transform(df, X_cols=X_cols,
                                batch_size=batch_size,
                                memory_guard=memory_guard,
                                output=output)

def fit_truncated_svd(
    df,
    X_cols,
    n_components: int = 2,
    *,
    algorithm: str = "arpack",
    random_state: Optional[int] = None,
    batch_size: Optional[int] = None,
    memory_guard=None,
) -> TruncatedSVDResult:
    """Fit TruncatedSVD (sklearn parity, algorithm='arpack' only).

    Args:
      df: CadwDataFrame with X_cols numeric (no NaN).
      X_cols: list[str].
      n_components: k (2 <= k <= min(n, d); sklearn default 2).
      algorithm: "arpack" only (CADW default; exact, bit-identical to
        sklearn algorithm='arpack', tol=0). "randomized" deferred v0.9.206.
      random_state: unused for arpack (eigh_topk is exact); kept for API
        compat.
      batch_size, memory_guard: standard.

    Returns TruncatedSVDResult.

    Sklearn TruncatedSVD(algorithm='arpack', tol=0) parity:
      singular_values_: atol 1e-9
      components_: atol 1e-9
      explained_variance_, explained_variance_ratio_: atol 1e-9

    Pattern #1 (batch-layer, axis=n_rows): svd_topk chunked Gram +
    two streaming stats passes for explained variance; state O(model).
    """
    if algorithm != "arpack":
        raise ValueError(
            f"fit_truncated_svd: algorithm must be 'arpack' "
            f"(CADW: exact parity); 'randomized' deferred v0.9.206; "
            f"got {algorithm!r}")
    if not X_cols:
        raise ValueError("fit_truncated_svd: X_cols is empty")
    if n_components < 1:
        raise ValueError(
            f"fit_truncated_svd: n_components must be >= 1; "
            f"got {n_components}")
    missing = [c for c in X_cols if c not in df.columns]
    if missing:
        raise KeyError(
            f"fit_truncated_svd: columns missing: {missing}; "
            f"available: {df.columns}")

    mg = memory_guard or getattr(df, "_memory_guard", None)
    n_total = int(df.count())
    d = len(X_cols)
    k = int(n_components)
    if n_total < 1 or k > min(n_total, d):
        raise ValueError(
            f"fit_truncated_svd: need 1 <= k <= min(n={n_total}, d={d}); "
            f"got k={k}")
    if batch_size is None:
        batch_size = max(1, min(n_total, 1000))
    batch_size = max(1, min(int(batch_size), n_total))

    # Pass 1: svd_topk (chunked Gram + eigh + svd_flip) -> V, sigma
    _U, sigma, V = svd_topk(
        df, X_cols, k, compute_u=False,
        batch_size=batch_size, memory_guard=mg)
    components_ = V.T.copy()  # (k, d)

    # Pass 2: explained_variance_ = var(X @ V, axis=0)  [chunked]
    # Pass 3: full_var = np.var(X, axis=0).sum()        [chunked]
    # Combine into 1 stream: accumulate Z stats + X stats per batch.
    z_s1 = np.zeros(k, dtype=np.float64)
    z_s2 = np.zeros(k, dtype=np.float64)
    x_s1 = np.zeros(d, dtype=np.float64)
    x_s2 = np.zeros(d, dtype=np.float64)
    n_processed = 0
    for b in df._iter_filtered_batches(batch_size=batch_size):
        if mg is not None and hasattr(mg, "check_batch"):
            mg.check_batch(b, name="truncated_svd.fit", extra_factor=3.0)
        X_b = _batch_to_X(b, X_cols)
        if len(X_b) == 0:
            continue
        Z_b = X_b @ V  # (b, k); V (d, k)
        z_s1 += Z_b.sum(axis=0)
        z_s2 += (Z_b * Z_b).sum(axis=0)
        x_s1 += X_b.sum(axis=0)
        x_s2 += (X_b * X_b).sum(axis=0)
        n_processed += len(X_b)
    if n_processed != n_total:
        raise RuntimeError(
            f"fit_truncated_svd: X rows mismatch "
            f"({n_processed} != {n_total})")

    n = float(n_total)
    mean_z = z_s1 / n
    var_z = np.maximum(z_s2 / n - mean_z * mean_z, 0.0)
    mean_x = x_s1 / n
    var_x = np.maximum(x_s2 / n - mean_x * mean_x, 0.0)
    full_var = float(var_x.sum())
    if full_var <= 0.0:
        exp_var_ratio = np.zeros(k, dtype=np.float64)
    else:
        exp_var_ratio = var_z / full_var

    result = TruncatedSVDResult(
        components_=components_,
        singular_values_=sigma.astype(np.float64),
        explained_variance_=var_z.astype(np.float64),
        explained_variance_ratio_=exp_var_ratio.astype(np.float64),
        X_cols=list(X_cols),
        n_components=k,
        n_train=int(n_total),
        algorithm="arpack",
        n_features_in_=int(d),
    )

    try:
        log_fit("truncated_svd", state_bytes=result.state_nbytes())
    except Exception:
        pass

    return result

class TruncatedSVD(StatefulTransformer):
    """Truncated SVD dimensionality reduction step (arpack parity via svd_topk; Pattern A — inline).

    - fit(df, target=None) -> self: accumulates chunked Gram matrix via `svd_topk`
      and streaming variance stats, storing `components_` `(k, d)`,
      `singular_values_` `(k,)`, `explained_variance_` `(k,)`, and
      `explained_variance_ratio_` `(k,)` (`O(d * k + k)` bounded state).
    - transform(df) -> CadwDataFrame: streams batches out-of-core, projects
      `X_b @ components_.T`, and appends `{output_prefix}{0..k-1}` (`float64`,
      default `svd_0..svd_{k-1}`).
    - to_dict() / from_dict(d) — JSON-compatible state serialization.
    """
    _layer = "intrinsic"
    is_barrier = True
    cadw_function = "fit_truncated_svd"

    __slots__ = (
        "_X_cols",
        "_n_components",
        "_algorithm",
        "_random_state",
        "_batch_size",
        "_output_prefix",
        "_components",
        "_singular_values",
        "_explained_variance",
        "_explained_variance_ratio",
        "_n_features_in",
    )

    def __init__(
        self,
        X_cols: Optional[Sequence[str] | str] = None,
        n_components: int = 2,
        *,
        algorithm: str = "arpack",
        random_state: Optional[int] = None,
        batch_size: Optional[int] = None,
        output_prefix: str = "svd_",
    ) -> None:
        if algorithm != "arpack":
            raise ValueError(
                f"TruncatedSVD: algorithm must be 'arpack'; got {algorithm!r}"
            )
        if int(n_components) < 1:
            raise ValueError(
                f"TruncatedSVD: n_components must be >= 1; got {n_components}"
            )
        if isinstance(X_cols, str):
            self._X_cols: Optional[list[str]] = [X_cols]
        elif X_cols is not None:
            self._X_cols = list(X_cols)
        else:
            self._X_cols = None

        self._n_components = int(n_components)
        self._algorithm = str(algorithm)
        self._random_state = random_state
        self._batch_size = batch_size
        self._output_prefix = str(output_prefix)

        self._components: Optional[np.ndarray] = None
        self._singular_values: Optional[np.ndarray] = None
        self._explained_variance: Optional[np.ndarray] = None
        self._explained_variance_ratio: Optional[np.ndarray] = None
        self._n_features_in: int = 0

    @property
    def components_(self) -> Optional[np.ndarray]:
        return self._components

    @property
    def singular_values_(self) -> Optional[np.ndarray]:
        return self._singular_values

    @property
    def explained_variance_(self) -> Optional[np.ndarray]:
        return self._explained_variance

    @property
    def explained_variance_ratio_(self) -> Optional[np.ndarray]:
        return self._explained_variance_ratio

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
            raise ValueError("TruncatedSVD: X_cols is empty")
        return cols

    def fit(self, df, target=None, *, memory_guard: Optional[MemoryGuard] = None):
        cols = self._resolve_cols(df, target=target)
        self._X_cols = cols
        mg = memory_guard if memory_guard is not None else getattr(df, "_memory_guard", None)

        res = fit_truncated_svd(
            df,
            cols,
            n_components=self._n_components,
            algorithm=self._algorithm,
            random_state=self._random_state,
            batch_size=self._batch_size,
            memory_guard=mg,
        )
        assert (
            res.components_ is not None
            and res.singular_values_ is not None
            and res.explained_variance_ is not None
            and res.explained_variance_ratio_ is not None
        )
        self._components = np.asarray(res.components_, dtype=np.float64).copy()
        self._singular_values = np.asarray(res.singular_values_, dtype=np.float64).copy()
        self._explained_variance = np.asarray(res.explained_variance_, dtype=np.float64).copy()
        self._explained_variance_ratio = np.asarray(
            res.explained_variance_ratio_, dtype=np.float64
        ).copy()
        self._n_features_in = int(res.n_features_in_)
        self._fitted_ = True
        return self

    def transform_numpy(self, X: np.ndarray) -> np.ndarray:
        self._ensure_ready_for("transform_numpy")
        assert self._components is not None
        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        return np.asarray(arr @ self._components.T, dtype=np.float64)

    def transform(self, df):
        self._ensure_ready_for("transform")
        assert self._X_cols is not None and self._components is not None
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
        mg = getattr(df, "_memory_guard", None)

        def _iter_svd():
            for b in df._iter_filtered_batches(batch_size=self._batch_size):
                if mg is not None and hasattr(mg, "check_batch"):
                    mg.check_batch(b, name="truncated_svd.transform", extra_factor=3.0)
                proj_b = np.asarray(_batch_to_X(b, cols) @ comp_T, dtype=np.float64)
                arrays = [b.column(c) for c in df._columns]
                for j in range(k):
                    arrays.append(pa.array(proj_b[:, j], type=pa.float64()))
                yield pa.RecordBatch.from_arrays(arrays, schema=out_schema)

        new_ds = Dataset.from_batches(
            out_schema, _iter_svd(), df._new_dataset_dir()
        )
        return df.__class__(
            new_ds,
            memory_guard=df._memory_guard,
            spill_dir=df._spill_dir,
        )

    def estimate_state_bytes(self, dc) -> int:
        from cadw.core.yaml_formula_model import estimate_card_state_bytes

        d = len(self._X_cols) if self._X_cols is not None else max(1, len(dc.schema))
        k = self._n_components
        try:
            return int(
                estimate_card_state_bytes(
                    "fit_truncated_svd", dc, d_override=d, k=k, k_est=k
                )
            )
        except KeyError:
            return int(k * d * 8 + 3 * k * 8 + 256)

    def state_bytes(self) -> int:
        if (
            not self._fitted_
            or self._components is None
            or self._singular_values is None
            or self._explained_variance is None
            or self._explained_variance_ratio is None
        ):
            return 0
        return int(
            256
            + self._components.nbytes
            + self._singular_values.nbytes
            + self._explained_variance.nbytes
            + self._explained_variance_ratio.nbytes
        )

    def to_dict(self) -> dict:
        return {
            "X_cols": self._X_cols,
            "n_components": self._n_components,
            "algorithm": self._algorithm,
            "random_state": self._random_state,
            "batch_size": self._batch_size,
            "output_prefix": self._output_prefix,
            "n_features_in": self._n_features_in,
            "components": (
                self._components.tolist() if self._components is not None else None
            ),
            "singular_values": (
                self._singular_values.tolist()
                if self._singular_values is not None
                else None
            ),
            "explained_variance": (
                self._explained_variance.tolist()
                if self._explained_variance is not None
                else None
            ),
            "explained_variance_ratio": (
                self._explained_variance_ratio.tolist()
                if self._explained_variance_ratio is not None
                else None
            ),
            "fitted": bool(self._fitted_),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "TruncatedSVD":
        obj = cls(
            X_cols=d.get("X_cols"),
            n_components=d.get("n_components", 2),
            algorithm=d.get("algorithm", "arpack"),
            random_state=d.get("random_state"),
            batch_size=d.get("batch_size"),
            output_prefix=d.get("output_prefix", "svd_"),
        )
        if d.get("fitted") and d.get("components") is not None:
            obj._components = np.asarray(d["components"], dtype=np.float64)
            obj._singular_values = np.asarray(d["singular_values"], dtype=np.float64)
            obj._explained_variance = np.asarray(
                d["explained_variance"], dtype=np.float64
            )
            obj._explained_variance_ratio = np.asarray(
                d["explained_variance_ratio"], dtype=np.float64
            )
            obj._n_features_in = int(d.get("n_features_in", len(obj._components.T)))
            obj._fitted_ = True
        return obj


def _register_truncated_svd():
    """Register TruncatedSVD with Pipeline step registry."""
    try:
        from cadw.pipeline import register_step_type
    except Exception:
        return
    try:
        register_step_type(TruncatedSVD.__name__, TruncatedSVD)
    except Exception:
        pass


_register_truncated_svd()

