"""Multi-label kNN with Bayesian prior (Zhang & Zhou 2007).

Reference: Zhang, M.-L., & Zhou, Z.-H. (2007). ML-KNN: A lazy learning
approach to multi-label learning. Pattern Recognition, 40(7), 2038-2048.

Training:
  1. Reservoir-sample X||Y (Algorithm R); n_train = min(max_samples, n_seen).
  2. For each training x_i, find k nearest neighbours (self-excluded),
     count C_j = number of neighbours with label_j = 1.
  3. Build Laplace-smoothed conditional tables:
       P_pos[j, c] = P(C_j=c | y_j=1) = (s + n_pos_j_c) / (s*(k+1) + n_pos_j)
       P_neg[j, c] = P(C_j=c | y_j=0) = (s + n_neg_j_c) / (s*(k+1) + n_neg_j)
       prior[j]    = (s + n_pos_j)    / (2*s + n_train)

Prediction:
  For test x, kNN -> C_j; y_j=1 iff prior[j]*P_pos[j,C_j] >
                                 (1-prior[j])*P_neg[j,C_j].

OOC: state O(max_samples*(d+L)); bounded by hyperparams, not n.
Fit peak = O(max_samples*(d+L)) state + O(max_samples*phase1_chunk)
  Phase-1 transient from knn_query merged_d + O(batch*row_size)
  reservoir input. All bounded by hyperparams, NOT n.
Predict: batched input (batch_size derived), n-sized output guarded
  by mg.check_state(n_total*L*8) before np.empty (predict_batched:
  false — materializes; documented).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np
import pyarrow as pa

from cadw.core.memory_guard import MemoryGuard
from cadw.dataset import Dataset
from cadw.ml._logging import log_fit
from cadw.ops.linalg import knn_query
from cadw.ops.sampling import reservoir_sample
from cadw.steps.base import Model

# Phase 1 knn_query chunk size. Explicit bound so ram_formula is
# honest about merged_d transient (max_samples * phase1_chunk * 8).
_PHASE1_CHUNK_DEFAULT = 500


from cadw.ops.batch import batch_to_float64_matrix as _stack_X


def _build_conditional_tables(
    train_X: np.ndarray,
    train_Y: np.ndarray,
    k: int,
    smoothing: float,
    phase1_chunk: int,
    mg: Optional[MemoryGuard],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Phase 1: build (prior, P_pos, P_neg) from training data."""
    n_train, d = train_X.shape
    L = train_Y.shape[1]
    if n_train < k + 1:
        raise ValueError(
            f"ML-kNN: need at least k+1={k + 1} train samples, "
            f"got {n_train}")

    # k+1 nearest of each train_X (self at [:,0] with dist 0)
    nbr_idx, _ = knn_query(
        train_X, train_X, k + 1, return_dist=True,
        metric="euclidean", memory_guard=mg,
        chunk_size=int(phase1_chunk))
    nbr_idx = nbr_idx[:, 1:]  # drop self -> (n_train, k)

    # C[j,c] counts: for each sample, count positive labels in k neighbours
    neighbor_Y = train_Y[nbr_idx]  # (n_train, k, L) float64 (from reservoir)
    C = neighbor_Y.sum(axis=1).astype(np.int64)  # (n_train, L) int

    n_pos = train_Y.sum(axis=0).astype(np.float64)  # (L,)
    prior = (smoothing + n_pos) / (2.0 * smoothing + float(n_train))

    P_pos = np.zeros((L, k + 1), dtype=np.float64)
    P_neg = np.zeros((L, k + 1), dtype=np.float64)
    for j in range(L):
        yj = train_Y[:, j]
        Cj = C[:, j]
        n_pos_j = float(n_pos[j])
        n_neg_j = float(n_train) - n_pos_j
        for c in range(k + 1):
            mask_c = (Cj == c)
            n_pos_j_c = int(((yj == 1) & mask_c).sum())
            n_neg_j_c = int(((yj == 0) & mask_c).sum())
            P_pos[j, c] = (
                (smoothing + n_pos_j_c)
                / (smoothing * (k + 1) + n_pos_j))
            P_neg[j, c] = (
                (smoothing + n_neg_j_c)
                / (smoothing * (k + 1) + n_neg_j))
    return prior, P_pos, P_neg


@dataclass
class MLkNNModel:
    """ML-kNN (Zhang & Zhou 2007). State O(max_samples*(d+L))."""
    train_X_: np.ndarray
    train_Y_: np.ndarray
    prior_: np.ndarray
    P_pos_: np.ndarray
    P_neg_: np.ndarray
    k_: int
    smoothing_: float
    feature_names_: list
    label_names_: list
    n_train_: int
    seed_: int

    def state_nbytes(self) -> int:
        """State = reservoir (X||Y) + conditional tables + prior + header."""
        n_train, d = self.train_X_.shape
        L = self.train_Y_.shape[1]
        return int(
            n_train * (d + L) * 8
            + L * (self.k_ + 1) * 8 * 2
            + L * 8
            + 256
        )

    def _batch_posterior(self, X, mg):
        """Compute (b, L) posterior P(y_j=1|x) for one batch.

        Per-batch transient (all guarded):
          nbr_idx:     b * k * i64   (knn_query.state guards within;
                                      return_dist=False -> no dist alloc)
          neighbor_Y:  b * k * L * f64  (fancy index allocates)
          C:           b * L * i64
          out:         b * L * f64
        All bounded by batch_size (predict kwarg, default 1000).
        """
        b = X.shape[0]
        L = len(self.label_names_)
        # Guard batch transient BEFORE fancy-index neighbor_Y alloc.
        mg.check_state(
            b * (self.k_ * 16 + self.k_ * L * 8 + L * 8 * 2) + 256,
            name="mlknn.predict.batch_transient")
        nbr_idx = np.asarray(
            knn_query(
                self.train_X_, X, self.k_, return_dist=False,
                metric="euclidean", memory_guard=mg),
            dtype=np.int64,
        )  # (b, k) int64; no dist
        neighbor_Y = self.train_Y_[nbr_idx]  # (b, k, L) fancy-index alloc
        C = neighbor_Y.sum(axis=1).astype(np.int64)  # (b, L)
        out = np.empty((X.shape[0], L), dtype=np.float64)
        for j in range(L):
            p1 = self.prior_[j] * self.P_pos_[j, C[:, j]]
            p0 = (1.0 - self.prior_[j]) * self.P_neg_[j, C[:, j]]
            out[:, j] = p1 / (p1 + p0 + 1e-30)
        return out

    def predict_proba(self, df, *, memory_guard: Optional[MemoryGuard] = None,
                      batch_size: Optional[int] = None):
        """Return CadwDataFrame {label}_proba per label (float64) via streaming Dataset."""
        from cadw import CadwDataFrame
        mg = memory_guard or df._memory_guard
        for c in self.feature_names_:
            if c not in df._columns:
                raise KeyError(f"predict: column {c!r} not in df")
        L = len(self.label_names_)
        out_schema = pa.schema([
            pa.field(f"{self.label_names_[j]}_proba", pa.float64())
            for j in range(L)
        ])
        _bs = batch_size if batch_size is not None else 1000

        def _iter():
            for b in df._iter_filtered_batches(batch_size=_bs):
                if b.num_rows == 0:
                    continue
                mg.check_batch(b, name="mlknn.predict_proba", extra_factor=2.0)
                X = _stack_X(b, self.feature_names_)
                post = self._batch_posterior(X, mg)
                arrays = [pa.array(post[:, j], type=pa.float64()) for j in range(L)]
                yield pa.RecordBatch.from_arrays(arrays, schema=out_schema)

        ds = Dataset.from_batches(out_schema, _iter(), df._new_dataset_dir())
        return CadwDataFrame(ds, memory_guard=mg, spill_dir=getattr(df, "_spill_dir", None))

    def predict(self, df, *, memory_guard: Optional[MemoryGuard] = None,
                batch_size: Optional[int] = None):
        """Return CadwDataFrame {label}_pred per label (int64, 0/1) via streaming Dataset."""
        from cadw import CadwDataFrame
        mg = memory_guard or df._memory_guard
        for c in self.feature_names_:
            if c not in df._columns:
                raise KeyError(f"predict: column {c!r} not in df")
        L = len(self.label_names_)
        out_schema = pa.schema([
            pa.field(f"{self.label_names_[j]}_pred", pa.int64())
            for j in range(L)
        ])
        _bs = batch_size if batch_size is not None else 1000

        def _iter():
            for b in df._iter_filtered_batches(batch_size=_bs):
                if b.num_rows == 0:
                    continue
                mg.check_batch(b, name="mlknn.predict", extra_factor=2.0)
                X = _stack_X(b, self.feature_names_)
                post = self._batch_posterior(X, mg)
                preds = (post > 0.5).astype(np.int64)
                arrays = [pa.array(preds[:, j], type=pa.int64()) for j in range(L)]
                yield pa.RecordBatch.from_arrays(arrays, schema=out_schema)

        ds = Dataset.from_batches(out_schema, _iter(), df._new_dataset_dir())
        return CadwDataFrame(ds, memory_guard=mg, spill_dir=getattr(df, "_spill_dir", None))


def fit_knn_multilabel(
    df,
    X_cols: "str | Sequence[str]",
    y_cols: "str | Sequence[str]",
    *,
    k: int = 3,
    max_samples: int = 1000,
    smoothing: float = 1.0,
    seed: int = 0,
    phase1_chunk: int = _PHASE1_CHUNK_DEFAULT,
    memory_guard: Optional[MemoryGuard] = None,
    batch_size: "int | None" = None,
) -> MLkNNModel:
    """Fit multi-label kNN (Zhang & Zhou 2007), OOC in n.

    Args:
      df: CadwDataFrame.
      X_cols: feature columns (numeric).
      y_cols: label columns (0/1, int or float).
      k: neighbours used at both fit (self+ k) and predict (k).
      max_samples: reservoir size; >= k+1.
      smoothing: Laplace smoothing; > 0. Default 1.0 (paper).
      seed: reservoir deterministic.
      memory_guard, batch_size: standard.
    """
    if isinstance(X_cols, str):
        X_cols = [X_cols]
    if isinstance(y_cols, str):
        y_cols = [y_cols]
    X_cols = list(X_cols)
    y_cols = list(y_cols)
    if not X_cols:
        raise ValueError("fit_knn_multilabel: X_cols is empty")
    if not y_cols:
        raise ValueError("fit_knn_multilabel: y_cols is empty")
    overlap = set(X_cols) & set(y_cols)
    if overlap:
        raise ValueError(
            f"fit_knn_multilabel: X/y overlap: {sorted(overlap)}")
    if k < 1:
        raise ValueError(f"fit_knn_multilabel: k >= 1; got {k}")
    if max_samples < k + 1:
        raise ValueError(
            f"fit_knn_multilabel: max_samples >= k+1 ({k + 1}); "
            f"got {max_samples}")
    if smoothing <= 0:
        raise ValueError(
            f"fit_knn_multilabel: smoothing > 0; got {smoothing}")

    for c in X_cols + y_cols:
        if c not in df.columns:
            raise KeyError(f"fit_knn_multilabel: column {c!r} not in df")

    schema = df._dataset.schema
    assert schema is not None
    for c in X_cols:
        t = schema.field(c).type
        if not (pa.types.is_integer(t) or pa.types.is_floating(t)):
            raise TypeError(
                f"fit_knn_multilabel: X column {c!r} has type {t}; "
                f"numeric required")

    mg = memory_guard or df._memory_guard
    d = len(X_cols)
    L = len(y_cols)

    if batch_size is None:
        batch_size = 1000
    batch_size = max(1, int(batch_size))

    # State guard: max_samples * (d+L) f64 bounded by hyperparams
    from cadw.core.yaml_formula_model import estimate_card_state_bytes
    if mg is not None and hasattr(mg, "check_state"):
        mg.check_state(
            estimate_card_state_bytes("fit_knn_multilabel", df, d_override=d, max_samples=max_samples, L=L, k=k),
            name="mlknn.state")

    # Reservoir over X||Y (single pass); batch-check via wrapper.
    def _checked_batches():
        for b in df._iter_filtered_batches(batch_size=batch_size):
            if mg is not None and hasattr(mg, "check_batch"):
                mg.check_batch(b, name="mlknn.reservoir_batch",
                               extra_factor=2.5)
            yield b

    feature_cols_all = list(X_cols) + list(y_cols)
    sample, n_seen = reservoir_sample(
        _checked_batches(), feature_cols_all, max_samples,
        seed=seed, memory_guard=mg)

    if n_seen < k + 1:
        raise ValueError(
            f"fit_knn_multilabel: n_seen={n_seen} < k+1={k + 1}")

    train_X = sample[:, :d].copy()
    train_Y = sample[:, d:d + L].copy()

    if not np.all((train_Y == 0) | (train_Y == 1)):
        raise ValueError(
            "fit_knn_multilabel: y_cols must be binary (0/1); "
            f"got range [{train_Y.min()}, {train_Y.max()}]")

    if phase1_chunk < 1:
        raise ValueError(
            f"fit_knn_multilabel: phase1_chunk >= 1; got {phase1_chunk}")

    prior, P_pos, P_neg = _build_conditional_tables(
        train_X, train_Y, k, smoothing, int(phase1_chunk), mg)

    model = MLkNNModel(
        train_X_=train_X,
        train_Y_=train_Y,
        prior_=prior,
        P_pos_=P_pos,
        P_neg_=P_neg,
        k_=int(k),
        smoothing_=float(smoothing),
        feature_names_=list(X_cols),
        label_names_=list(y_cols),
        n_train_=int(train_X.shape[0]),
        seed_=int(seed),
    )
    log_fit("mlknn", state_bytes=model.state_nbytes())
    return model

class MLkNN(Model):
    """Multi-label k-Nearest Neighbors step with Bayesian prior (Zhang & Zhou 2007).

    Pattern A — inline implementation:
    - fit(df, target=None) -> self: reservoir-samples up to `max_samples` rows of
      `X_cols || y_cols` (`O(max_samples * (d + L))` state), queries `k` nearest
      neighbours (`knn_query`), and builds Laplace-smoothed tables (`prior_`,
      `P_pos_`, `P_neg_`).
    - predict(df) -> CadwDataFrame: streams batches out-of-core via `Dataset.from_batches`
      and appends `{label}_pred` (`int64`, and `{label}_proba` if `include_proba=True`).
    - to_dict() / from_dict(d) — JSON-compatible state serialization.
    """
    is_barrier = True
    cadw_function = "fit_knn_multilabel"

    __slots__ = (
        "_X_cols",
        "_y_cols",
        "_k",
        "_max_samples",
        "_smoothing",
        "_seed",
        "_phase1_chunk",
        "_batch_size",
        "_include_proba",
        "_train_X",
        "_train_Y",
        "_prior",
        "_P_pos",
        "_P_neg",
        "_n_train",
    )

    def __init__(
        self,
        X_cols: Optional[Sequence[str] | str] = None,
        y_cols: Optional[Sequence[str] | str] = None,
        *,
        k: int = 3,
        max_samples: int = 1000,
        smoothing: float = 1.0,
        seed: int = 0,
        phase1_chunk: int = _PHASE1_CHUNK_DEFAULT,
        batch_size: Optional[int] = None,
        include_proba: bool = False,
    ) -> None:
        if int(k) < 1:
            raise ValueError(f"MLkNN: k must be >= 1; got {k}")
        if int(max_samples) < int(k) + 1:
            raise ValueError(
                f"MLkNN: max_samples must be >= k+1 ({int(k) + 1}); got {max_samples}"
            )
        if float(smoothing) <= 0.0:
            raise ValueError(f"MLkNN: smoothing must be > 0; got {smoothing}")
        if int(phase1_chunk) < 1:
            raise ValueError(f"MLkNN: phase1_chunk must be >= 1; got {phase1_chunk}")

        if isinstance(X_cols, str):
            self._X_cols: Optional[list[str]] = [X_cols]
        elif X_cols is not None:
            self._X_cols = list(X_cols)
        else:
            self._X_cols = None

        if isinstance(y_cols, str):
            self._y_cols: Optional[list[str]] = [y_cols]
        elif y_cols is not None:
            self._y_cols = list(y_cols)
        else:
            self._y_cols = None

        self._k = int(k)
        self._max_samples = int(max_samples)
        self._smoothing = float(smoothing)
        self._seed = int(seed)
        self._phase1_chunk = int(phase1_chunk)
        self._batch_size = batch_size
        self._include_proba = bool(include_proba)

        self._train_X: Optional[np.ndarray] = None
        self._train_Y: Optional[np.ndarray] = None
        self._prior: Optional[np.ndarray] = None
        self._P_pos: Optional[np.ndarray] = None
        self._P_neg: Optional[np.ndarray] = None
        self._n_train: int = 0

    @property
    def train_X_(self) -> Optional[np.ndarray]:
        return self._train_X

    @property
    def train_Y_(self) -> Optional[np.ndarray]:
        return self._train_Y

    @property
    def prior_(self) -> Optional[np.ndarray]:
        return self._prior

    @property
    def P_pos_(self) -> Optional[np.ndarray]:
        return self._P_pos

    @property
    def P_neg_(self) -> Optional[np.ndarray]:
        return self._P_neg

    @property
    def feature_names_(self) -> list[str]:
        return list(self._X_cols) if self._X_cols is not None else []

    @property
    def label_names_(self) -> list[str]:
        return list(self._y_cols) if self._y_cols is not None else []

    def _resolve_cols(self, df, target=None) -> tuple[list[str], list[str]]:
        if self._y_cols is not None:
            y_cols = list(self._y_cols)
        elif isinstance(target, str):
            y_cols = [target]
        elif target is not None:
            y_cols = list(target)
        else:
            raise ValueError("MLkNN: y_cols (or target) is required")

        if self._X_cols is not None:
            x_cols = list(self._X_cols)
        else:
            y_set = set(y_cols)
            orig_schema = df._dataset.schema
            assert orig_schema is not None
            x_cols = []
            for c in df._columns:
                if c in y_set:
                    continue
                t = orig_schema.field(c).type
                if pa.types.is_integer(t) or pa.types.is_floating(t):
                    x_cols.append(c)

        if not x_cols:
            raise ValueError("MLkNN: X_cols is empty")
        if not y_cols:
            raise ValueError("MLkNN: y_cols is empty")
        overlap = set(x_cols) & set(y_cols)
        if overlap:
            raise ValueError(f"MLkNN: X/y overlap: {sorted(overlap)}")
        for c in x_cols + y_cols:
            if c not in df._columns:
                raise KeyError(f"MLkNN: column {c!r} not in {df._columns}")
        return x_cols, y_cols

    def fit(self, df, target=None, *, memory_guard: Optional[MemoryGuard] = None):
        x_cols, y_cols = self._resolve_cols(df, target=target)
        self._X_cols = x_cols
        self._y_cols = y_cols
        mg = memory_guard if memory_guard is not None else getattr(df, "_memory_guard", None)

        model = fit_knn_multilabel(
            df,
            x_cols,
            y_cols,
            k=self._k,
            max_samples=self._max_samples,
            smoothing=self._smoothing,
            seed=self._seed,
            phase1_chunk=self._phase1_chunk,
            memory_guard=mg,
            batch_size=self._batch_size,
        )
        self._train_X = model.train_X_.copy()
        self._train_Y = model.train_Y_.copy()
        self._prior = model.prior_.copy()
        self._P_pos = model.P_pos_.copy()
        self._P_neg = model.P_neg_.copy()
        self._n_train = int(model.n_train_)
        self._fitted_ = True
        return self

    def _batch_posterior(
        self, X: np.ndarray, mg: Optional[MemoryGuard]
    ) -> np.ndarray:
        assert (
            self._train_X is not None
            and self._train_Y is not None
            and self._prior is not None
            and self._P_pos is not None
            and self._P_neg is not None
        )
        b = int(X.shape[0])
        label_names = self.label_names_
        L = len(label_names)
        if mg is not None and hasattr(mg, "check_state"):
            mg.check_state(
                b * (self._k * 16 + self._k * L * 8 + L * 8 * 2) + 256,
                name="mlknn.predict.batch_transient",
            )
        nbr_idx = np.asarray(
            knn_query(
                self._train_X,
                X,
                self._k,
                return_dist=False,
                metric="euclidean",
                memory_guard=mg,
            ),
            dtype=np.int64,
        )
        neighbor_Y = self._train_Y[nbr_idx]
        C = neighbor_Y.sum(axis=1).astype(np.int64)
        out = np.empty((b, L), dtype=np.float64)
        for j in range(L):
            p1 = self._prior[j] * self._P_pos[j, C[:, j]]
            p0 = (1.0 - self._prior[j]) * self._P_neg[j, C[:, j]]
            out[:, j] = p1 / (p1 + p0 + 1e-30)
        return out

    def predict(self, df):
        self._ensure_ready_for("predict")
        assert (
            self._X_cols is not None
            and self._train_X is not None
            and self._train_Y is not None
            and self._prior is not None
            and self._P_pos is not None
            and self._P_neg is not None
        )
        self._ensure_input_columns(self._X_cols, df._columns, operation="predict")

        label_names = self.label_names_
        orig_schema = df._dataset.schema
        assert orig_schema is not None
        out_fields = [orig_schema.field(c) for c in df._columns]
        for lbl in label_names:
            out_fields.append(
                pa.field(f"{lbl}_pred", pa.int64(), nullable=True)
            )
        out_schema = pa.schema(out_fields)

        cols = self._X_cols
        L = len(label_names)
        mg = getattr(df, "_memory_guard", None)
        bsz = self._batch_size if self._batch_size is not None else 1000

        def _iter_pred():
            for b in df._iter_filtered_batches(batch_size=bsz):
                if mg is not None and hasattr(mg, "check_batch"):
                    mg.check_batch(b, name="mlknn.predict", extra_factor=2.0)
                X_b = _stack_X(b, cols)
                post = self._batch_posterior(X_b, mg)
                preds = (post > 0.5).astype(np.int64)
                arrays = [b.column(c) for c in df._columns]
                for j in range(L):
                    arrays.append(pa.array(preds[:, j], type=pa.int64()))
                yield pa.RecordBatch.from_arrays(arrays, schema=out_schema)

        new_ds = Dataset.from_batches(
            out_schema, _iter_pred(), df._new_dataset_dir()
        )
        return df.__class__(
            new_ds,
            memory_guard=df._memory_guard,
            spill_dir=df._spill_dir,
        )

    def predict_proba_numpy(self, X: np.ndarray) -> np.ndarray:
        self._ensure_ready_for("predict_proba_numpy")
        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        return self._batch_posterior(arr, None)

    def predict_numpy(self, X: np.ndarray) -> np.ndarray:
        self._ensure_ready_for("predict_numpy")
        post = self.predict_proba_numpy(X)
        return np.asarray((post > 0.5).astype(np.int64), dtype=np.int64)

    def estimate_state_bytes(self, dc) -> int:
        from cadw.core.yaml_formula_model import estimate_card_state_bytes

        d = len(self._X_cols) if self._X_cols is not None else max(1, len(dc.schema) - 1)
        L = len(self._y_cols) if self._y_cols is not None else 1
        try:
            return int(
                estimate_card_state_bytes(
                    "fit_knn_multilabel",
                    dc,
                    d_override=d,
                    max_samples=self._max_samples,
                    L=L,
                    k=self._k,
                )
            )
        except KeyError:
            return int(
                self._max_samples * (d + L) * 8
                + L * (self._k + 1) * 16
                + L * 8
                + 256
            )

    def state_bytes(self) -> int:
        if (
            not self._fitted_
            or self._train_X is None
            or self._train_Y is None
            or self._prior is None
            or self._P_pos is None
            or self._P_neg is None
        ):
            return 0
        n_train, d = self._train_X.shape
        L = int(self._train_Y.shape[1])
        return int(
            n_train * (d + L) * 8
            + L * (self._k + 1) * 8 * 2
            + L * 8
            + 256
        )

    def to_dict(self) -> dict:
        return {
            "X_cols": self._X_cols,
            "y_cols": self._y_cols,
            "k": self._k,
            "max_samples": self._max_samples,
            "smoothing": self._smoothing,
            "seed": self._seed,
            "phase1_chunk": self._phase1_chunk,
            "batch_size": self._batch_size,
            "label_names": self.label_names_,
            "n_train": self._n_train,
            "train_X": self._train_X.tolist() if self._train_X is not None else None,
            "train_Y": self._train_Y.tolist() if self._train_Y is not None else None,
            "prior": self._prior.tolist() if self._prior is not None else None,
            "P_pos": self._P_pos.tolist() if self._P_pos is not None else None,
            "P_neg": self._P_neg.tolist() if self._P_neg is not None else None,
            "fitted": bool(self._fitted_),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "MLkNN":
        obj = cls(
            X_cols=d.get("X_cols"),
            y_cols=d.get("y_cols") or d.get("label_names"),
            k=d.get("k", 3),
            max_samples=d.get("max_samples", 1000),
            smoothing=d.get("smoothing", 1.0),
            seed=d.get("seed", 0),
            phase1_chunk=d.get("phase1_chunk", _PHASE1_CHUNK_DEFAULT),
            batch_size=d.get("batch_size"),
        )
        if d.get("fitted") and d.get("train_X") is not None:
            obj._train_X = np.asarray(d["train_X"], dtype=np.float64)
            obj._train_Y = np.asarray(d["train_Y"], dtype=np.float64)
            obj._prior = np.asarray(d["prior"], dtype=np.float64)
            obj._P_pos = np.asarray(d["P_pos"], dtype=np.float64)
            obj._P_neg = np.asarray(d["P_neg"], dtype=np.float64)
            obj._n_train = int(d.get("n_train", len(obj._train_X)))
            obj._fitted_ = True
        return obj

def _register_mlknn():
    """Register MLkNN with Pipeline step registry."""
    try:
        from cadw.pipeline import register_step_type
    except Exception:
        return
    try:
        register_step_type(MLkNN.__name__, MLkNN)
    except Exception:
        pass


_register_mlknn()
