"""Kernel Density Estimation (Gaussian kernel) — out-of-core.

Promoted from internal audit prototype (DEC-058).
See N_density.yaml::KernelDensity card.

Fit: reservoir-sample K centers in ONE streaming pass (vectorized
per batch). bandwidth from Silverman's rule (or user-supplied).
Score: log p(x) = logsumexp_i(-||x-c_i||^2/(2h^2)) - log K
                  - d*log(h*sqrt(2*pi)).

bounded_state: true (K*d user params). Center matrix spills to SpillDir
when K*d*8 > state_limit_bytes; scoring streams chunks.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Optional, Sequence

import numpy as np
import pyarrow as pa

from cadw.core.memory_guard import MemoryGuard
from cadw.core.spill import (
    SpillDir, array_schema, array_to_record_batch, record_batch_to_numpy,
    spill_array_writer, spill_array_reader,
)
from cadw.dataset import Dataset
from cadw.ml._logging import log_fit
from cadw.ops.sampling import batch_to_features, reservoir_sample
from cadw.steps.base import Model



_HEADER_BYTES = 128
_SPILLED_HEADER_BYTES = 256


def _silverman_bandwidth(X: np.ndarray) -> float:
    """Silverman's rule of thumb, averaged over dims (inline, P3)."""
    n, d = X.shape
    if n < 2:
        return 1.0
    std = float(np.nanstd(X, axis=0).mean())
    if not np.isfinite(std) or std <= 0:
        std = 1.0
    return float(std * n ** (-1.0 / (d + 4.0)))


@dataclass
class KernelDensityModel:
    centers_: Optional[np.ndarray]          # None when spilled
    centers_path_: Optional[Path]          # set when spilled
    bandwidth_: float
    n_features_: int
    feature_names_: list
    n_centers_: int
    n_seen_: int
    _spill_dir: Optional[SpillDir] = None

    def state_nbytes(self) -> int:
        if self.centers_ is not None:
            return int(self.centers_.nbytes + _HEADER_BYTES)
        return int(_SPILLED_HEADER_BYTES)

    def _iter_center_chunks(
        self, chunk_rows: int = 4096,
    ) -> Iterator[np.ndarray]:
        if self.centers_ is not None:
            for i in range(0, self.centers_.shape[0], chunk_rows):
                yield self.centers_[i:i + chunk_rows]
            return
        assert self.centers_path_ is not None
        with spill_array_reader(self.centers_path_) as r:
            buf = []
            cur = 0
            for rb in r:
                arr = record_batch_to_numpy(rb)
                buf.append(arr); cur += arr.shape[0]
                if cur >= chunk_rows:
                    yield np.vstack(buf); buf = []; cur = 0
            if buf:
                yield np.vstack(buf)

    def _log_density_batch(
        self, X: np.ndarray, *, memory_guard: Optional[MemoryGuard] = None,
    ) -> np.ndarray:
        n_q, d = X.shape
        if d != self.n_features_:
            raise ValueError(
                f"X has {d} features, model expects {self.n_features_}")
        h = self.bandwidth_
        log_kernel_const = -d * np.log(h * np.sqrt(2.0 * np.pi))
        logsumexp = np.full(n_q, -np.inf, dtype=np.float64)
        for C in self._iter_center_chunks():
            if memory_guard is not None:
                memory_guard.check_state(
                    n_q * C.shape[0] * 8, name="kernel_density.logpdf_chunk")
            x2 = (X * X).sum(axis=1)[:, None]
            c2 = (C * C).sum(axis=1)[None, :]
            d2 = x2 + c2 - 2.0 * X @ C.T
            d2 = np.maximum(d2, 0.0)
            lk = -d2 / (2.0 * h * h)
            chunk_lse = np.logaddexp.reduce(lk, axis=1)
            logsumexp = np.logaddexp(logsumexp, chunk_lse)
        return logsumexp - np.log(self.n_centers_) + log_kernel_const

    def score_samples(
        self,
        df, *,
        batch_size: int | None = None,
        memory_guard=None,
    ) -> Iterator[np.ndarray]:
        """Stream per-batch log-densities (shape (n_batch,)).

        Caller controls iteration; RAM O(batch + batch*K_chunk). Streaming.
        """
        mg = memory_guard or df._memory_guard
        cols = list(self.feature_names_)
        for batch in df._iter_filtered_batches(batch_size=batch_size):
            X = batch_to_features(batch, cols)
            if X.shape[0] == 0:
                yield np.empty(0, dtype=np.float64)
                continue
            yield self._log_density_batch(X, memory_guard=mg)

    def score(
        self, df, *, batch_size: int | None = None, memory_guard=None,
    ) -> float:
        """Mean log-likelihood over df (streaming; O(batch) RAM)."""
        total = 0.0; n = 0
        for arr in self.score_samples(
                df, batch_size=batch_size, memory_guard=memory_guard):
            total += float(arr.sum()); n += int(arr.size)
        return total / n if n else float("nan")

    def cleanup(self) -> None:
        if self._spill_dir is not None:
            self._spill_dir.__exit__(None, None, None)
            self._spill_dir = None


def fit_kernel_density(
    df, *,
    feature_cols: Sequence[str] | None = None,
    n_centers: int = 4096,
    bandwidth: Optional[float] = None,
    memory_guard=None,
    batch_size: int | None = None,
    seed: int = 0,
    spill_dir: Path | None = None,
) -> KernelDensityModel:
    """Fit Gaussian KDE on feature_cols.

    feature_cols=None -> all columns.
    n_centers: reservoir size (user param). bandwidth=None -> Silverman.
    Centers spill to disk when K*d*8 > state_limit_bytes.
    """
    if n_centers < 1:
        raise ValueError(f"n_centers must be >= 1, got {n_centers}")
    mg = memory_guard or MemoryGuard(max_memory_mb=512)

    # infer columns from first batch
    try:
        first = next(df._iter_filtered_batches(batch_size=1000))
    except StopIteration:
        raise ValueError("fit_kernel_density: empty input")
    if first.num_rows == 0:
        raise ValueError("fit_kernel_density: empty first batch")
    if feature_cols is None:
        feature_cols = list(first.schema.names)
    feature_cols = list(feature_cols)
    d = len(feature_cols)
    if d < 1:
        raise ValueError(f"fit_kernel_density: d must be >= 1, got {d}")

    centers, n_seen = reservoir_sample(
        df._iter_filtered_batches(batch_size=batch_size),
        feature_cols, n_centers, seed=seed, memory_guard=mg,
    )
    K = centers.shape[0]
    h = float(bandwidth) if bandwidth is not None else _silverman_bandwidth(centers)
    if h <= 0:
        raise ValueError(f"bandwidth must be > 0, got {h}")

    centers_bytes = 8 * K * d
    need_spill = centers_bytes > mg.state_limit_bytes

    if not need_spill:
        from cadw.core.yaml_formula_model import estimate_card_state_bytes
        mg.check_state(estimate_card_state_bytes("fit_kernel_density", df, d_override=d, S=n_centers), name="kernel_density.centers")
        return KernelDensityModel(
            centers_=centers, centers_path_=None, bandwidth_=h,
            n_features_=d, feature_names_=feature_cols,
            n_centers_=K, n_seen_=n_seen,
        )

    # spill
    if spill_dir is not None:
        sdir = SpillDir(guard=mg, name="kde_centers", path=spill_dir)
    else:
        sdir = SpillDir(guard=mg, name="kde_centers")
    sdir.__enter__()
    path = sdir.path("centers.arrow")
    schema = array_schema((K, d), np.float64)
    try:
        with spill_array_writer(path, schema) as w:
            chunk = 4096
            for i in range(0, K, chunk):
                w.write_batch(array_to_record_batch(centers[i:i + chunk]))
    except BaseException:
        sdir.__exit__(None, None, None)
        raise

    return KernelDensityModel(
        centers_=None, centers_path_=path, bandwidth_=h,
        n_features_=d, feature_names_=feature_cols,
        n_centers_=K, n_seen_=n_seen, _spill_dir=sdir,
    )

class KernelDensity(Model):
    """Out-of-core Gaussian Kernel Density Estimation step (Pattern A — inline).

    - fit(df, target=None) -> self: reservoir-samples up to `n_centers` rows in
      one streaming pass and sets `bandwidth_` (user-supplied or Silverman's
      rule of thumb).
    - predict(df) -> CadwDataFrame: streams batches and appends `{output_col}`
      (float64 log-density `log p(x)`) out-of-core via chunked logsumexp.
    - to_dict() / from_dict(d) — JSON-compatible state serialization.
    """
    is_barrier = True
    cadw_function = "fit_kernel_density"

    __slots__ = (
        "_feature_cols",
        "_n_centers_init",
        "_bandwidth_init",
        "_batch_size",
        "_seed",
        "_output_col",
        "_centers",
        "_bandwidth",
        "_n_features",
        "_n_centers",
        "_n_seen",
    )

    def __init__(
        self,
        feature_cols: Optional[Sequence[str] | str] = None,
        *,
        n_centers: int = 4096,
        bandwidth: Optional[float] = None,
        batch_size: Optional[int] = None,
        seed: int = 0,
        output_col: str = "log_density",
    ) -> None:
        if int(n_centers) < 1:
            raise ValueError(f"KernelDensity: n_centers must be >= 1, got {n_centers}")
        if bandwidth is not None and float(bandwidth) <= 0.0:
            raise ValueError(f"KernelDensity: bandwidth must be > 0, got {bandwidth}")
        if isinstance(feature_cols, str):
            self._feature_cols: Optional[list[str]] = [feature_cols]
        elif feature_cols is not None:
            self._feature_cols = list(feature_cols)
        else:
            self._feature_cols = None

        self._n_centers_init = int(n_centers)
        self._bandwidth_init: Optional[float] = (
            float(bandwidth) if bandwidth is not None else None
        )
        self._batch_size = batch_size
        self._seed = int(seed)
        self._output_col = str(output_col)

        self._centers: Optional[np.ndarray] = None
        self._bandwidth: float = 1.0
        self._n_features: int = 0
        self._n_centers: int = 0
        self._n_seen: int = 0

    @property
    def centers_(self) -> Optional[np.ndarray]:
        return self._centers

    @property
    def bandwidth_(self) -> float:
        return self._bandwidth

    @property
    def feature_cols_(self) -> list[str]:
        return list(self._feature_cols) if self._feature_cols is not None else []

    def _resolve_cols(self, df, target=None) -> list[str]:
        if self._feature_cols is not None:
            cols = list(self._feature_cols)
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
            raise ValueError("KernelDensity: feature_cols must be non-empty")
        for c in cols:
            if c not in df._columns:
                raise KeyError(f"KernelDensity: column {c!r} not in {df._columns}")
        return cols

    def _log_density_matrix(
        self, X: np.ndarray, *, memory_guard: Optional[MemoryGuard] = None, chunk_rows: int = 4096
    ) -> np.ndarray:
        assert self._centers is not None
        n_q, d = X.shape
        if d != self._n_features:
            raise ValueError(f"X has {d} features, model expects {self._n_features}")
        if n_q == 0:
            return np.empty(0, dtype=np.float64)
        h = self._bandwidth
        log_kernel_const = -d * np.log(h * np.sqrt(2.0 * np.pi))
        logsumexp = np.full(n_q, -np.inf, dtype=np.float64)
        centers = self._centers
        for i in range(0, len(centers), chunk_rows):
            C = centers[i:i + chunk_rows]
            if memory_guard is not None and hasattr(memory_guard, "check_state"):
                memory_guard.check_state(
                    n_q * len(C) * 8, name="kernel_density.logpdf_chunk"
                )
            x2 = (X * X).sum(axis=1)[:, None]
            c2 = (C * C).sum(axis=1)[None, :]
            d2 = np.maximum(x2 + c2 - 2.0 * (X @ C.T), 0.0)
            lk = -d2 / (2.0 * h * h)
            chunk_lse = np.logaddexp.reduce(lk, axis=1)
            logsumexp = np.logaddexp(logsumexp, chunk_lse)
        return logsumexp - np.log(max(1, self._n_centers)) + log_kernel_const

    def fit(self, df, target=None, *, memory_guard: Optional[MemoryGuard] = None):
        cols = self._resolve_cols(df, target=target)
        self._feature_cols = cols
        mg = memory_guard if memory_guard is not None else getattr(df, "_memory_guard", None)
        if mg is None:
            mg = MemoryGuard(max_memory_mb=512)

        d = len(cols)
        from cadw.core.yaml_formula_model import estimate_card_state_bytes

        try:
            est = estimate_card_state_bytes(
                "fit_kernel_density", df, d_override=d, S=self._n_centers_init
            )
        except KeyError:
            est = int(8 * self._n_centers_init * d + _HEADER_BYTES)
        if hasattr(mg, "check_state"):
            mg.check_state(est, name="kernel_density.centers")

        centers, n_seen = reservoir_sample(
            df._iter_filtered_batches(batch_size=self._batch_size),
            cols,
            self._n_centers_init,
            seed=self._seed,
            memory_guard=mg,
        )
        K = int(len(centers))
        if K < 1:
            raise ValueError("KernelDensity: empty input")
        h = (
            float(self._bandwidth_init)
            if self._bandwidth_init is not None
            else _silverman_bandwidth(centers)
        )
        if h <= 0.0:
            raise ValueError(f"KernelDensity: bandwidth must be > 0, got {h}")

        self._centers = np.asarray(centers, dtype=np.float64)
        self._bandwidth = float(h)
        self._n_features = int(d)
        self._n_centers = int(K)
        self._n_seen = int(n_seen)
        self._fitted_ = True

        try:
            log_fit("kernel_density", state_bytes=self.state_bytes())
        except Exception:
            pass
        return self

    def score_samples_numpy(self, X: np.ndarray) -> np.ndarray:
        self._ensure_ready_for("score_samples_numpy")
        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        return self._log_density_matrix(arr)

    def predict(self, df):
        self._ensure_ready_for("predict")
        assert self._feature_cols is not None and self._centers is not None
        self._ensure_input_columns(
            self._feature_cols, df._columns, operation="predict"
        )
        orig_schema = df._dataset.schema
        assert orig_schema is not None
        out_fields = [orig_schema.field(c) for c in df._columns]
        out_fields.append(pa.field(self._output_col, pa.float64(), nullable=True))
        out_schema = pa.schema(out_fields)

        cols = self._feature_cols
        mg = getattr(df, "_memory_guard", None)

        def _iter_pred():
            for b in df._iter_filtered_batches(batch_size=self._batch_size):
                if mg is not None and hasattr(mg, "check_batch"):
                    mg.check_batch(b, name="kernel_density.predict", extra_factor=2.0)
                X_b = batch_to_features(b, cols)
                ll_b = self._log_density_matrix(X_b, memory_guard=mg)
                arrays = [b.column(c) for c in df._columns]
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

    def estimate_state_bytes(self, dc) -> int:
        from cadw.core.yaml_formula_model import estimate_card_state_bytes

        d = len(self._feature_cols) if self._feature_cols is not None else max(1, len(dc.schema))
        try:
            return int(
                estimate_card_state_bytes(
                    "fit_kernel_density", dc, d_override=d, S=self._n_centers_init
                )
            )
        except KeyError:
            return int(8 * self._n_centers_init * d + _HEADER_BYTES)

    def state_bytes(self) -> int:
        if not self._fitted_ or self._centers is None:
            return 0
        cols_b = sum(len(c) + 56 for c in (self._feature_cols or ())) + 64
        return int(self._centers.nbytes + cols_b + _HEADER_BYTES)

    def to_dict(self) -> dict:
        return {
            "feature_cols": self._feature_cols,
            "n_centers_init": self._n_centers_init,
            "bandwidth_init": self._bandwidth_init,
            "batch_size": self._batch_size,
            "seed": self._seed,
            "output_col": self._output_col,
            "bandwidth": self._bandwidth,
            "n_features": self._n_features,
            "n_centers": self._n_centers,
            "n_seen": self._n_seen,
            "centers": self._centers.tolist() if self._centers is not None else None,
            "fitted": bool(self._fitted_),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "KernelDensity":
        obj = cls(
            feature_cols=d.get("feature_cols"),
            n_centers=d.get("n_centers_init", 4096),
            bandwidth=d.get("bandwidth_init"),
            batch_size=d.get("batch_size"),
            seed=d.get("seed", 0),
            output_col=d.get("output_col", "log_density"),
        )
        if d.get("fitted") and d.get("centers") is not None:
            obj._centers = np.asarray(d["centers"], dtype=np.float64)
            obj._bandwidth = float(d.get("bandwidth", 1.0))
            obj._n_features = int(d.get("n_features", obj._centers.shape[1]))
            obj._n_centers = int(d.get("n_centers", len(obj._centers)))
            obj._n_seen = int(d.get("n_seen", obj._n_centers))
            obj._fitted_ = True
        return obj


def _register_kernel_density():
    """Register KernelDensity with Pipeline step registry."""
    try:
        from cadw.pipeline import register_step_type
    except Exception:
        return
    try:
        register_step_type(KernelDensity.__name__, KernelDensity)
    except Exception:
        pass


_register_kernel_density()
