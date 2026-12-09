"""ReservoirSample — uniform sample of k rows, one pass (v0.9.143-batch5).

Promoted from internal audit prototype (DEC-058).
See O_eda.yaml::ReservoirSample card.

State = k'*d*f64 (reservoir matrix) + 256. Bounded by k (user param).
Fit: single streaming pass via cadw.ops.sampling.reservoir_sample.

bounded_state: true (k*d user params). n-independent (Algorithm R/L
treats each arriving item independently; state does not grow with n).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator, Optional, Sequence

import numpy as np
import pyarrow as pa

from cadw.core.memory_guard import MemoryGuard
from cadw.dataset import Dataset
from cadw.ops.sampling import reservoir_sample
from cadw.steps.base import StatefulTransformer


_HEADER_BYTES = 256


@dataclass
class ReservoirSampleModel:
    sample_: np.ndarray           # (k', d) float64
    feature_names_: list[str]
    k_: int                       # requested k
    n_seen_: int
    seed_: int

    def state_nbytes(self) -> int:
        return int(self.sample_.nbytes + _HEADER_BYTES)

    def sample_batches(
        self, batch_size: int = 4096,
    ) -> Iterator[pa.RecordBatch]:
        """Yield sample as RecordBatch chunks (streaming consumption)."""
        d = len(self.feature_names_)
        for i in range(0, len(self.sample_), batch_size):
            chunk = self.sample_[i:i + batch_size]
            yield pa.RecordBatch.from_arrays(
                [pa.array(chunk[:, j], type=pa.float64()) for j in range(d)],
                names=self.feature_names_,
            )


def fit_reservoir_sample(
    df, *,
    feature_cols: Sequence[str] | None = None,
    k: int = 1000,
    seed: int = 0,
    memory_guard=None,
    batch_size: int | None = None,
) -> ReservoirSampleModel:
    """Uniform reservoir sample of k rows (one streaming pass).

    feature_cols=None -> all columns (numeric only; non-numeric raises
    TypeError from to_numpy).
    """
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    mg = memory_guard or MemoryGuard(max_memory_mb=512)

    try:
        first = next(df._iter_filtered_batches(batch_size=1000))
    except StopIteration:
        raise ValueError("fit_reservoir_sample: empty input")
    if first.num_rows == 0:
        raise ValueError("fit_reservoir_sample: empty first batch")
    if feature_cols is None:
        feature_cols = list(first.schema.names)
    feature_cols = list(feature_cols)
    d = len(feature_cols)
    if d < 1:
        raise ValueError(f"d must be >= 1, got {d}")

    sample, n_seen = reservoir_sample(
        df._iter_filtered_batches(batch_size=batch_size),
        feature_cols, k,
        seed=seed, memory_guard=mg,
    )
    return ReservoirSampleModel(
        sample_=sample,
        feature_names_=feature_cols,
        k_=k, n_seen_=n_seen, seed_=seed,
    )

class ReservoirSample(StatefulTransformer):
    """Uniform streaming reservoir sampling step (Algorithm R/L; Pattern A — inline).

    - fit(df, target=None) -> self: performs a single streaming pass over `df`
      via `reservoir_sample` to collect up to `k` uniform rows in `sample_`
      `(k', d)` (`O(k * d)` bounded state, independent of `n`).
    - transform(df) -> CadwDataFrame: emits the retained `sample_` reservoir
      as a `CadwDataFrame` in chunks of `batch_size` (`float64`).
    - to_dict() / from_dict(d) — JSON-compatible state serialization.
    """
    is_barrier = True
    cadw_function = "fit_reservoir_sample"

    __slots__ = (
        "_feature_cols",
        "_k",
        "_seed",
        "_batch_size",
        "_sample",
        "_feature_names",
        "_n_seen",
    )

    def __init__(
        self,
        feature_cols: Optional[Sequence[str] | str] = None,
        *,
        k: int = 1000,
        seed: int = 0,
        batch_size: Optional[int] = None,
    ) -> None:
        if int(k) < 1:
            raise ValueError(f"ReservoirSample: k must be >= 1, got {k}")
        if isinstance(feature_cols, str):
            self._feature_cols: Optional[list[str]] = [feature_cols]
        elif feature_cols is not None:
            self._feature_cols = list(feature_cols)
        else:
            self._feature_cols = None

        self._k = int(k)
        self._seed = int(seed)
        self._batch_size = batch_size

        self._sample: Optional[np.ndarray] = None
        self._feature_names: Optional[list[str]] = None
        self._n_seen: int = 0

    @property
    def sample_(self) -> Optional[np.ndarray]:
        return self._sample

    @property
    def feature_names_(self) -> Optional[list[str]]:
        return self._feature_names

    @property
    def n_seen_(self) -> int:
        return self._n_seen

    def fit(self, df, target=None, *, memory_guard: Optional[MemoryGuard] = None):
        mg = memory_guard if memory_guard is not None else getattr(df, "_memory_guard", None)
        model = fit_reservoir_sample(
            df,
            feature_cols=self._feature_cols,
            k=self._k,
            seed=self._seed,
            memory_guard=mg,
            batch_size=self._batch_size,
        )
        self._sample = np.asarray(model.sample_, dtype=np.float64).copy()
        self._feature_names = list(model.feature_names_)
        self._n_seen = int(model.n_seen_)
        self._fitted_ = True
        return self

    def transform_numpy(self, X: Optional[np.ndarray] = None) -> np.ndarray:
        self._ensure_ready_for("transform_numpy")
        assert self._sample is not None
        return self._sample.copy()

    def transform(self, df):
        self._ensure_ready_for("transform")
        assert self._sample is not None and self._feature_names is not None

        cols = self._feature_names
        d = len(cols)
        sample = self._sample
        bsz = int(self._batch_size) if self._batch_size is not None else 4096
        bsz = max(1, bsz)
        out_schema = pa.schema(
            [pa.field(c, pa.float64(), nullable=True) for c in cols]
        )

        def _iter_sample():
            for i in range(0, len(sample), bsz):
                chunk = sample[i : i + bsz]
                yield pa.RecordBatch.from_arrays(
                    [pa.array(chunk[:, j], type=pa.float64()) for j in range(d)],
                    schema=out_schema,
                )

        new_ds = Dataset.from_batches(
            out_schema, _iter_sample(), df._new_dataset_dir()
        )
        return df.__class__(
            new_ds,
            memory_guard=df._memory_guard,
            spill_dir=df._spill_dir,
        )

    def estimate_state_bytes(self, dc) -> int:
        from cadw.core.yaml_formula_model import estimate_card_state_bytes

        if self._feature_names is not None:
            d = len(self._feature_names)
        elif self._feature_cols is not None:
            d = len(self._feature_cols)
        else:
            d = max(1, len(dc.schema))
        try:
            return int(
                estimate_card_state_bytes(
                    "fit_reservoir_sample", dc, d_override=d, k=self._k
                )
            )
        except KeyError:
            return int(self._k * d * 8 + _HEADER_BYTES)

    def state_bytes(self) -> int:
        if not self._fitted_ or self._sample is None:
            return 0
        return int(self._sample.nbytes + _HEADER_BYTES)

    def to_dict(self) -> dict:
        return {
            "feature_cols": self._feature_cols,
            "k": self._k,
            "seed": self._seed,
            "batch_size": self._batch_size,
            "feature_names": self._feature_names,
            "n_seen": self._n_seen,
            "sample": self._sample.tolist() if self._sample is not None else None,
            "fitted": bool(self._fitted_),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "ReservoirSample":
        obj = cls(
            feature_cols=d.get("feature_cols"),
            k=d.get("k", 1000),
            seed=d.get("seed", 0),
            batch_size=d.get("batch_size"),
        )
        if d.get("fitted") and d.get("sample") is not None:
            obj._sample = np.asarray(d["sample"], dtype=np.float64)
            obj._feature_names = list(d.get("feature_names") or d.get("feature_cols") or [])
            obj._n_seen = int(d.get("n_seen", len(obj._sample)))
            obj._fitted_ = True
        return obj


def _register_reservoir_sample():
    """Register ReservoirSample with Pipeline step registry."""
    try:
        from cadw.pipeline import register_step_type
    except Exception:
        return
    try:
        register_step_type(ReservoirSample.__name__, ReservoirSample)
    except Exception:
        pass


_register_reservoir_sample()
