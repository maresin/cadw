"""Matrix Profile (D.1.2, Phase D, v0.9.35) — streaming z-normalized.

Reference: Yeh et al., Matrix Profile I, ICDM 2016 (arXiv:1701.02795);
Zhu et al., Matrix Profile II, ICDM 2016 (arXiv:1612.00835); STUMPY docs
(BSD) for the API contract.

Bounded-state design (project constraint: <=1 batch in RAM): the full
STAMP algorithm keeps O(N) for the profile. Here we keep a reservoir
sample of S z-normalized subsequences (default 4096) and run exact block
STOMP over that sample. State = O(S*w), independent of N. The profile is
approximate w.r.t. the whole series and sample_fraction_ records that.

Discord score = mP / sqrt(2w): larger = more anomalous (max 2.0).
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import pyarrow as pa

from cadw.core.memory_guard import MemoryGuard
from cadw.dataset import Dataset
from cadw.ml._logging import log_fit
from cadw.steps.base import Model

_SUBSEQ_BYTES = 8


def _znorm_rows(X):
    mu = X.mean(axis=1, keepdims=True)
    sd = X.std(axis=1, keepdims=True)
    sd = np.where(sd < 1e-12, 1.0, sd)
    out = (X - mu) / sd
    out[np.abs(X - mu).max(axis=1) < 1e-12] = 0.0
    return out


def _sliding_view(arr, w):
    n = arr.shape[0]
    if n < w:
        return np.zeros((0, w), dtype=np.float64)
    arr = np.ascontiguousarray(arr, dtype=np.float64)
    s = arr.strides[0]
    return np.lib.stride_tricks.as_strided(
        arr, shape=(n - w + 1, w), strides=(s, s), writeable=False)


class MatrixProfileModel:
    """Bounded matrix profile over a reservoir sample of subsequences."""

    def __init__(self, profile, index, ref_zn, window, n_seen):
        self.profile_ = np.asarray(profile, dtype=np.float64)
        self.index_ = np.asarray(index, dtype=np.int64)
        self.ref_zn_ = np.asarray(ref_zn, dtype=np.float64)
        self.window_ = int(window)
        self.sample_size_ = int(self.profile_.shape[0])
        self.n_seen_ = int(n_seen)
        self.sample_fraction_ = self.sample_size_ / max(1, int(n_seen))
        self.fitted_ = True

    def state_nbytes(self):
        return int(self.profile_.nbytes + self.index_.nbytes + self.ref_zn_.nbytes)

    def discord_scores(self):
        """Largest profile value = most anomalous (never repeats anywhere)."""
        return self.profile_ / np.sqrt(2.0 * self.window_)

    def top_discords(self, k=5):
        sc = self.discord_scores()
        order = np.argsort(-sc)[: int(k)]
        return [(int(i), float(sc[i])) for i in order]

    def to_dict(self):
        return {"window": self.window_, "sample_size": self.sample_size_,
                "n_seen": self.n_seen_, "sample_fraction": self.sample_fraction_,
                "profile": self.profile_.tolist(), "index": self.index_.tolist()}

    def transform(self, df, value_col, memory_guard=None):
        """Nearest-neighbour distance of each incoming subsequence to the sample."""
        mg = memory_guard or MemoryGuard(max_memory_mb=64)
        ref = self.ref_zn_
        rsq = (ref * ref).sum(axis=1)
        out = []
        for b in df._iter_filtered_batches():
            mg.check_batch(b, name="matrix_profile.transform", extra_factor=3.0)
            x = b.column(value_col).cast(pa.float64(), safe=False).to_numpy(zero_copy_only=False)
            if np.isnan(x).any():
                raise ValueError("matrix_profile: nulls in value column")
            V = _sliding_view(x, self.window_)
            if V.shape[0] == 0:
                out.append(np.zeros(0))
                continue
            Z = _znorm_rows(V)
            d2 = ((Z * Z).sum(axis=1)[:, None] + rsq[None, :] - 2.0 * (Z @ ref.T))
            out.append(np.sqrt(np.maximum(d2.min(axis=1), 0.0)))
        prof = np.concatenate(out) if out else np.zeros(0)
        return pa.table({"matrix_profile": pa.array(prof, type=pa.float64())})


def fit_matrix_profile(df, value_col, *, window=32, max_samples=4096,
                       random_state=0, memory_guard=None):
    """Bounded-state matrix profile (z-normalized Euclidean distance).

    Pass 1: reservoir-sample up to max_samples subsequences of length window
    (deterministic given the seed). Pass 2: exact block STOMP over the sample,
    chunked so peak RAM stays O(block * S).

    State: O(S*w). Raises MemoryLimitExceeded if that exceeds the budget.
    """
    if value_col not in df._columns:
        raise KeyError(f"matrix_profile: column {value_col!r} not in {df._columns}")
    w = int(window)
    if w < 4:
        raise ValueError("matrix_profile: window must be >= 4")
    S = int(max_samples)
    if S < 8:
        raise ValueError("matrix_profile: max_samples must be >= 8")
    mg = memory_guard or getattr(df, "_memory_guard", None)
    if mg is not None and hasattr(mg, "check_state"):
        mg.check_state(S * w * _SUBSEQ_BYTES, name="matrix_profile.sample")
    rng = np.random.RandomState(0 if random_state is None else int(random_state))
    samp = np.empty((S, w), dtype=np.float64)
    filled = 0
    seen = 0
    for b in df._iter_filtered_batches():
        if mg is not None and hasattr(mg, "check_batch"):
            mg.check_batch(b, name="matrix_profile.pass1", extra_factor=2.0)
        x = b.column(value_col).cast(pa.float64(), safe=False).to_numpy(zero_copy_only=False)
        if np.isnan(x).any():
            raise ValueError("matrix_profile: nulls in value column")
        V = _sliding_view(x, w)
        for j in range(V.shape[0]):
            seen += 1
            if filled < S:
                samp[filled] = V[j]
                filled += 1
            else:
                r = int(rng.randint(0, seen))
                if r < S:
                    samp[r] = V[j]
    if filled < 8:
        raise ValueError(f"matrix_profile: only {filled} subsequences; need >= 8")
    ref = _znorm_rows(samp[:filled])
    n = ref.shape[0]
    prof = np.full(n, np.inf)
    idx = np.full(n, -1, dtype=np.int64)
    sq = (ref * ref).sum(axis=1)
    block = max(16, min(256, int(32_000_000 // max(1, n * 8))))
    for i0 in range(0, n, block):
        i1 = min(n, i0 + block)
        d2 = sq[i0:i1, None] + sq[None, :] - 2.0 * (ref[i0:i1] @ ref.T)
        np.maximum(d2, 0.0, out=d2)
        for r in range(i1 - i0):
            d2[r, i0 + r] = np.inf
        j = np.argmin(d2, axis=1)
        prof[i0:i1] = np.sqrt(d2[np.arange(i1 - i0), j])
        idx[i0:i1] = j
        log_fit("matrix_profile", iter_i=i1, iter_n=n,
                loss=float(np.nanmean(prof[:i1])), state_bytes=n * w * 8)
    return MatrixProfileModel(prof, idx, ref, w, seen)


class MatrixProfile(Model):
    """Bounded-state z-normalized Matrix Profile anomaly detection step (Pattern A — inline).

    Yeh et al., ICDM 2016; Zhu et al., ICDM 2016.
    - fit(df, target=None) -> self: reservoir-samples up to `max_samples`
      subsequences of length `window` and runs block STOMP over the sample,
      storing `profile_`, `index_`, and `ref_zn_` (`O(S * w)` state, independent of `N`).
    - predict(df) -> CadwDataFrame: streams batches with `(window - 1)` overlap
      context and appends `{output_col}` (`float64` nearest-neighbor z-norm distance)
      and `{score_col}` (`float64` normalized discord score `mP / sqrt(2w)`).
    - to_dict() / from_dict(d) — JSON-compatible state serialization.
    """
    _layer = "intrinsic"
    is_barrier = True
    cadw_function = "fit_matrix_profile"

    __slots__ = (
        "_value_col",
        "_window",
        "_max_samples",
        "_random_state",
        "_batch_size",
        "_output_col",
        "_score_col",
        "_profile",
        "_index",
        "_ref_zn",
        "_n_seen",
    )

    def __init__(
        self,
        value_col: Optional[str] = None,
        *,
        window: int = 32,
        max_samples: int = 4096,
        random_state: Optional[int] = 0,
        batch_size: Optional[int] = None,
        output_col: str = "matrix_profile",
        score_col: str = "discord_score",
    ) -> None:
        if int(window) < 4:
            raise ValueError("MatrixProfile: window must be >= 4")
        if int(max_samples) < 8:
            raise ValueError("MatrixProfile: max_samples must be >= 8")
        self._value_col: Optional[str] = str(value_col) if value_col is not None else None
        self._window = int(window)
        self._max_samples = int(max_samples)
        self._random_state = random_state
        self._batch_size = batch_size
        self._output_col = str(output_col)
        self._score_col = str(score_col)

        self._profile: Optional[np.ndarray] = None
        self._index: Optional[np.ndarray] = None
        self._ref_zn: Optional[np.ndarray] = None
        self._n_seen: int = 0

    @property
    def profile_(self) -> Optional[np.ndarray]:
        return self._profile

    @property
    def index_(self) -> Optional[np.ndarray]:
        return self._index

    @property
    def ref_zn_(self) -> Optional[np.ndarray]:
        return self._ref_zn

    @property
    def n_seen_(self) -> int:
        return self._n_seen

    def discord_scores(self) -> np.ndarray:
        self._ensure_ready_for("discord_scores")
        assert self._profile is not None
        return np.asarray(self._profile / np.sqrt(2.0 * self._window), dtype=np.float64)

    def _resolve_col(self, df, target=None) -> str:
        col = self._value_col if self._value_col is not None else target
        if col is None:
            raise ValueError("MatrixProfile: value_col (or target) is required")
        if col not in df._columns:
            raise KeyError(f"MatrixProfile: column {col!r} not in {df._columns}")
        return str(col)

    def fit(self, df, target=None, *, memory_guard: Optional[MemoryGuard] = None):
        col = self._resolve_col(df, target=target)
        self._value_col = col
        w = self._window
        S = self._max_samples
        mg = memory_guard if memory_guard is not None else getattr(df, "_memory_guard", None)
        if mg is not None and hasattr(mg, "check_state"):
            mg.check_state(S * w * _SUBSEQ_BYTES, name="matrix_profile.sample")

        rng = np.random.RandomState(
            0 if self._random_state is None else int(self._random_state)
        )
        samp = np.empty((S, w), dtype=np.float64)
        filled = 0
        seen = 0
        prev_tail = np.empty(0, dtype=np.float64)
        for b in df._iter_filtered_batches(batch_size=self._batch_size):
            if mg is not None and hasattr(mg, "check_batch"):
                mg.check_batch(b, name="matrix_profile.pass1", extra_factor=2.0)
            x = np.asarray(
                b.column(col)
                .cast(pa.float64(), safe=False)
                .to_numpy(zero_copy_only=False),
                dtype=np.float64,
            )
            if np.isnan(x).any():
                raise ValueError("MatrixProfile: nulls in value column")
            if len(x) == 0:
                continue
            ext = np.concatenate([prev_tail, x]) if len(prev_tail) > 0 else x
            V = _sliding_view(ext, w)
            for j in range(len(V)):
                seen += 1
                if filled < S:
                    samp[filled] = V[j]
                    filled += 1
                else:
                    r = int(rng.randint(0, seen))
                    if r < S:
                        samp[r] = V[j]
            keep = w - 1
            prev_tail = ext[-keep:].copy() if len(ext) >= keep else ext.copy()

        if filled < 8:
            raise ValueError(f"MatrixProfile: only {filled} subsequences; need >= 8")

        ref = _znorm_rows(samp[:filled])
        n = len(ref)
        prof = np.full(n, np.inf, dtype=np.float64)
        idx = np.full(n, -1, dtype=np.int64)
        sq = (ref * ref).sum(axis=1)
        block = max(16, min(256, int(32_000_000 // max(1, n * 8))))
        for i0 in range(0, n, block):
            i1 = min(n, i0 + block)
            d2 = sq[i0:i1, None] + sq[None, :] - 2.0 * (ref[i0:i1] @ ref.T)
            np.maximum(d2, 0.0, out=d2)
            for r in range(i1 - i0):
                d2[r, i0 + r] = np.inf
            j = np.argmin(d2, axis=1)
            prof[i0:i1] = np.sqrt(d2[np.arange(i1 - i0), j])
            idx[i0:i1] = j
            log_fit(
                "matrix_profile",
                iter_i=i1,
                iter_n=n,
                loss=float(np.nanmean(prof[:i1])),
                state_bytes=n * w * 8,
            )

        self._profile = prof
        self._index = idx
        self._ref_zn = ref
        self._n_seen = int(seen)
        self._fitted_ = True
        return self

    def predict(self, df):
        self._ensure_ready_for("predict")
        assert (
            self._value_col is not None
            and self._ref_zn is not None
            and self._profile is not None
        )
        self._ensure_input_columns([self._value_col], df._columns, operation="predict")

        orig_schema = df._dataset.schema
        assert orig_schema is not None
        out_fields = [orig_schema.field(c) for c in df._columns]
        out_fields.append(pa.field(self._output_col, pa.float64(), nullable=True))
        out_fields.append(pa.field(self._score_col, pa.float64(), nullable=True))
        out_schema = pa.schema(out_fields)

        col = self._value_col
        w = self._window
        ref = self._ref_zn
        rsq = (ref * ref).sum(axis=1)
        scale = float(np.sqrt(2.0 * w))
        mg = getattr(df, "_memory_guard", None)

        def _iter_pred():
            prev_tail = np.empty(0, dtype=np.float64)
            for b in df._iter_filtered_batches(batch_size=self._batch_size):
                if mg is not None and hasattr(mg, "check_batch"):
                    mg.check_batch(b, name="matrix_profile.transform", extra_factor=3.0)
                x = np.asarray(
                    b.column(col)
                    .cast(pa.float64(), safe=False)
                    .to_numpy(zero_copy_only=False),
                    dtype=np.float64,
                )
                if np.isnan(x).any():
                    raise ValueError("MatrixProfile: nulls in value column")
                nb = len(x)
                if nb == 0:
                    mp_b = np.zeros(0, dtype=np.float64)
                else:
                    ext = np.concatenate([prev_tail, x]) if len(prev_tail) > 0 else x
                    if len(ext) < w:
                        pad = np.pad(ext, (w - len(ext), 0), mode="edge")
                        V = _sliding_view(pad, w)
                    else:
                        V = _sliding_view(ext, w)
                    Z = _znorm_rows(V)
                    d2 = (Z * Z).sum(axis=1)[:, None] + rsq[None, :] - 2.0 * (Z @ ref.T)
                    dists = np.sqrt(np.maximum(d2.min(axis=1), 0.0))
                    if len(prev_tail) >= w - 1:
                        mp_b = dists[-nb:]
                    else:
                        mp_b = np.empty(nb, dtype=np.float64)
                        for idx_row in range(nb):
                            pos = len(prev_tail) + idx_row
                            w_idx = max(0, pos - w + 1)
                            w_idx = min(w_idx, len(dists) - 1)
                            mp_b[idx_row] = dists[w_idx]

                    keep = w - 1
                    prev_tail = ext[-keep:].copy() if len(ext) >= keep else ext.copy()

                sc_b = (mp_b / scale).astype(np.float64)
                arrays = [b.column(c) for c in df._columns]
                arrays.append(pa.array(mp_b, type=pa.float64()))
                arrays.append(pa.array(sc_b, type=pa.float64()))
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

        try:
            return int(
                estimate_card_state_bytes(
                    "fit_matrix_profile",
                    dc,
                    S=self._max_samples,
                    w=self._window,
                )
            )
        except KeyError:
            return int(self._max_samples * (self._window + 2) * 8)

    def state_bytes(self) -> int:
        if (
            not self._fitted_
            or self._profile is None
            or self._index is None
            or self._ref_zn is None
        ):
            return 0
        return int(
            self._profile.nbytes + self._index.nbytes + self._ref_zn.nbytes
        )

    def to_dict(self) -> dict:
        return {
            "value_col": self._value_col,
            "window": self._window,
            "max_samples": self._max_samples,
            "random_state": self._random_state,
            "batch_size": self._batch_size,
            "output_col": self._output_col,
            "score_col": self._score_col,
            "n_seen": self._n_seen,
            "profile": self._profile.tolist() if self._profile is not None else None,
            "index": self._index.tolist() if self._index is not None else None,
            "ref_zn": self._ref_zn.tolist() if self._ref_zn is not None else None,
            "fitted": bool(self._fitted_),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "MatrixProfile":
        obj = cls(
            value_col=d.get("value_col"),
            window=d.get("window", 32),
            max_samples=d.get("max_samples", 4096),
            random_state=d.get("random_state", 0),
            batch_size=d.get("batch_size"),
            output_col=d.get("output_col", "matrix_profile"),
            score_col=d.get("score_col", "discord_score"),
        )
        if d.get("fitted") and d.get("ref_zn") is not None:
            obj._profile = np.asarray(d["profile"], dtype=np.float64)
            obj._index = np.asarray(d["index"], dtype=np.int64)
            obj._ref_zn = np.asarray(d["ref_zn"], dtype=np.float64)
            obj._n_seen = int(d.get("n_seen", len(obj._profile)))
            obj._fitted_ = True
        return obj


def _register_matrix_profile():
    """Register MatrixProfile with Pipeline step registry."""
    try:
        from cadw.pipeline import register_step_type
    except Exception:
        return
    try:
        register_step_type(MatrixProfile.__name__, MatrixProfile)
    except Exception:
        pass


_register_matrix_profile()
