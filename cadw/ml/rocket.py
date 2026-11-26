"""ROCKET: Random Convolutional Kernel Transform (D.4.x, v0.9.89).

Reference: Dempster, Petitjean, Webb, *ROCKET: Exceptionally fast and
accurate time series classification using random convolutional kernels*,
DMKD 2020.

CADW design (v0.9.89, OOC in n_kernels):

Kernel bank (state O(model), seeded): n_kernels random (weight ~ N(0,1),
bias ~ U(-1,1), dilation ∈ {1,2,4,...,max_dilation}).

Feature extraction (per series, streaming via cadw.ml._series.iter_series):
  For each dilation group, vectorized conv via strided windows:
      idx     = arange(n_out)[:, None] + arange(kernel_len)[None, :] * d
      windows = x[idx]                          (n_out, kernel_len)
      conv    = windows @ W_d.T + b_d[None, :]  (n_out, K_d)
      ppv     = (conv > 0).mean(axis=0)         (K_d,)
      max_    = conv.max(axis=0)                (K_d,)
  → 2 features per kernel → (2 * n_kernels,) feature vector per series.

Feature matrix (O(n_series * 2 * n_kernels * 8) on disk):
  SpillDir + ArrowIPCBatchWriter, each row = np.tobytes() blob.
  Reader reconstructs via np.frombuffer.

Classifier (state O(d * K), ANY d, ANY n_series):
  Streaming SGD ridge with RMSprop (cadw.ops.optim.sgd_streaming).
  State ~2 * d * K * 8 bytes (W + h).
  For d = 20000 (n_kernels=10000), binary: ~320 KB.
"""
from __future__ import annotations

from typing import Callable, Iterator, Optional, Tuple

import numpy as np
import pyarrow as pa

from cadw.core.memory_guard import MemoryGuard
from cadw.core.spill import SpillDir
from cadw.dataset import Dataset
from cadw.io.batch_reader import ArrowIPCBatchReader
from cadw.io.batch_writer import ArrowIPCBatchWriter
from cadw.ml._logging import log_fit
from cadw.ml._series import iter_series
from cadw.ops.optim import sgd_streaming
from cadw.steps.base import Model


KERNEL_LEN = 9


def make_kernels(
    num_kernels: int = 1000,
    kernel_len: int = KERNEL_LEN,
    seed: int = 0,
    max_dilation: int = 32,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """ROCKET kernel bank: (W (K, kernel_len), b (K,), dilations (K,))."""
    if num_kernels < 1:
        raise ValueError("make_kernels: num_kernels must be >= 1")
    if kernel_len < 1:
        raise ValueError("make_kernels: kernel_len must be >= 1")
    if max_dilation < 1:
        raise ValueError("make_kernels: max_dilation must be >= 1")
    rng = np.random.RandomState(seed)
    W = rng.randn(num_kernels, kernel_len).astype(np.float64)
    b = rng.uniform(-1.0, 1.0, size=num_kernels).astype(np.float64)
    allowed_list: list[int] = []
    d = 1
    while d <= max_dilation:
        allowed_list.append(d)
        d *= 2
    allowed = np.array(allowed_list, dtype=np.int64)
    dilations = rng.choice(allowed, size=num_kernels).astype(np.int64)
    return W, b, dilations


def _rocket_features_series(
    x: np.ndarray,
    W: np.ndarray,
    b: np.ndarray,
    dilations: np.ndarray,
    kernel_len: int,
    mg: MemoryGuard,
    name: str,
) -> np.ndarray:
    """(n_kernels, 2) PPV+MAX per series. Guarded per dilation group."""
    K, L = len(W), x.size
    feats = np.zeros((K, 2), dtype=np.float64)
    if L <= 0:
        return feats
    for d in np.unique(dilations):
        mask = dilations == d
        K_d = int(mask.sum())
        W_d = W[mask]
        b_d = b[mask]
        n_out = L - (kernel_len - 1) * int(d)
        if n_out <= 0:
            continue
        mg.check_state(
            2 * n_out * kernel_len * 8 + 2 * n_out * K_d * 8,
            name=name + ".conv",
        )
        idx = (
            np.arange(n_out, dtype=np.int64)[:, None]
            + np.arange(kernel_len, dtype=np.int64)[None, :] * int(d)
        )
        windows = x[idx]
        conv = windows @ W_d.T + b_d[None, :]
        feats[mask, 0] = (conv > 0.0).mean(axis=0)
        feats[mask, 1] = conv.max(axis=0)
    return feats


def _feature_schema() -> pa.Schema:
    return pa.schema([pa.field("features", pa.binary())])


def _write_rows(
    writer: ArrowIPCBatchWriter,
    rows: list,
    n_features: int,
    mg: MemoryGuard,
    name: str,
) -> None:
    """Write a list of feature rows to disk as one ArrowIPC batch."""
    n = len(rows)
    mg.check_state(2 * n * n_features * 8, name=name + ".write")
    blobs = [r.tobytes() for r in rows]
    rb = pa.RecordBatch.from_arrays(
        [pa.array(blobs, type=pa.binary())], schema=_feature_schema()
    )
    writer.write_batch(rb)


def _read_batch(
    batch: pa.RecordBatch,
    n_features: int,
    mg: MemoryGuard,
    name: str,
) -> np.ndarray:
    """Reconstruct (b, n_features) float64 matrix from ArrowIPC batch."""
    n = batch.num_rows
    mg.check_batch(batch, name=name + ".read", extra_factor=3.0)
    rows = batch.column("features").to_pylist()
    out = np.empty((n, n_features), dtype=np.float64)
    for i, r in enumerate(rows):
        assert r is not None
        out[i] = np.frombuffer(r, dtype=np.float64)
    return out


def _accumulate_features_to_spill(
    df,
    value_col: str,
    id_col: Optional[str],
    W: np.ndarray,
    b: np.ndarray,
    dilations: np.ndarray,
    kernel_len: int,
    mg: MemoryGuard,
    name: str,
    sdir: SpillDir,
) -> Tuple[str, int]:
    """Stream series → compute features → write ArrowIPC to sdir."""
    path = str(sdir.path(name + "_features.arrow"))
    writer = ArrowIPCBatchWriter(path, _feature_schema())
    n_features = len(W) * 2
    write_rows = max(
        1, mg.get_write_batch_size() // max(1, n_features * 8)
    )
    buf: list = []
    n_series = 0
    try:
        for _sid, x in iter_series(df, value_col, id_col, mg, name):
            f = _rocket_features_series(
                x, W, b, dilations, kernel_len, mg, name
            )
            buf.append(f.reshape(-1))
            n_series += 1
            if len(buf) >= write_rows:
                _write_rows(writer, buf, n_features, mg, name)
                buf = []
        if buf:
            _write_rows(writer, buf, n_features, mg, name)
    finally:
        writer.close()
    return path, n_series


def _feature_stream(
    path: str,
    n_features: int,
    mg: MemoryGuard,
    name: str,
) -> Callable[[], Iterator[Tuple[np.ndarray, int]]]:
    """Return callable producing fresh iterators over the feature file."""
    def _iter() -> Iterator[Tuple[np.ndarray, int]]:
        reader = ArrowIPCBatchReader(path, columns=["features"])
        try:
            idx = 0
            for batch in reader:
                X_b = _read_batch(batch, n_features, mg, name)
                yield X_b, idx
                idx += len(X_b)
        finally:
            reader.close()
    return _iter


class RocketModel:
    """Fitted ROCKET feature transform + SGD ridge classifier."""

    def __init__(
        self,
        W,
        b,
        dilations,
        kernel_len,
        weights,
        classes,
        value_col,
        id_col,
        params,
    ):
        self.W_ = W
        self.b_ = b
        self.dilations_ = dilations
        self.kernel_len_ = kernel_len
        self.weights_ = weights
        self.classes_ = classes
        self.value_col_ = value_col
        self.id_col_ = id_col
        self.params_ = dict(params)
        self.fitted_ = True

    def state_nbytes(self) -> int:
        kernel = (self.W_.size + self.b_.size + self.dilations_.size) * 8
        clf = self.weights_.size * 8
        return int(kernel + clf + 4096)

    def to_dict(self) -> dict:
        return {
            "params": self.params_,
            "value_col": self.value_col_,
            "id_col": self.id_col_,
            "num_kernels": len(self.W_),
            "kernel_len": int(self.kernel_len_),
            "classes": self.classes_,
        }

    def predict(self, df, memory_guard=None) -> np.ndarray:
        mg = memory_guard or df._memory_guard
        if mg is None:
            mg = MemoryGuard(max_memory_mb=64)
        mg.check_state(self.state_nbytes(), name="rocket.predict.state")
        preds = []
        for _sid, x in iter_series(
            df, self.value_col_, self.id_col_, mg, "rocket.predict"
        ):
            f = _rocket_features_series(
                x,
                self.W_,
                self.b_,
                self.dilations_,
                self.kernel_len_,
                mg,
                "rocket.predict",
            )
            scores = self.weights_ @ f.reshape(-1)
            if len(self.classes_) == 2 and len(scores) == 1:
                preds.append(self.classes_[1 if scores.item(0) > 0.0 else 0])
            else:
                preds.append(self.classes_[int(np.argmax(scores))])
        return np.array(preds)


def fit_rocket(
    df,
    value_col: str,
    target_col: str,
    *,
    id_col: Optional[str] = None,
    num_kernels: int = 1000,
    kernel_len: int = KERNEL_LEN,
    seed: int = 0,
    max_dilation: int = 32,
    ridge_lambda: float = 1.0,
    sgd_lr: float = 0.01,
    sgd_epochs: int = 30,
    memory_guard: Optional[MemoryGuard] = None,
) -> RocketModel:
    """Fit ROCKET: stream features → SpillDir → SGD ridge (OOC in n_kernels)."""
    if value_col not in df._columns:
        raise KeyError(f"fit_rocket: column {value_col!r} not in {df._columns}")
    if target_col not in df._columns:
        raise KeyError(f"fit_rocket: column {target_col!r} not in {df._columns}")
    if id_col is not None and id_col not in df._columns:
        raise KeyError(f"fit_rocket: column {id_col!r} not in {df._columns}")

    mg = memory_guard or df._memory_guard
    if mg is None:
        mg = MemoryGuard(max_memory_mb=64)

    kernel_bytes = (num_kernels * kernel_len + 2 * num_kernels) * 8
    mg.check_state(kernel_bytes, name="rocket.kernels")
    W, b, dilations = make_kernels(
        num_kernels, kernel_len, seed, max_dilation
    )
    n_features = num_kernels * 2

    labels = []
    cur_id = None
    prev_id = object()
    for b_ in df._iter_filtered_batches():
        mg.check_batch(b_, name="rocket.labels", extra_factor=3.0)
        if id_col is None:
            arr = b_.column(target_col).to_pylist()
            if arr and cur_id is None:
                labels.append(arr.pop(0))
                cur_id = 0
            continue
        ids = b_.column(id_col).to_pylist()
        tgts = b_.column(target_col).to_pylist()
        i, n = 0, b_.num_rows
        while i < n:
            j = i
            while j < n and ids[j] == ids[i]:
                j += 1
            if ids[i] != prev_id:
                labels.append(tgts[i])
                prev_id = ids[i]
            i = j
    y_raw = np.asarray(labels)
    classes = np.unique(y_raw)
    K = int(classes.size)
    if K < 2:
        raise ValueError(f"fit_rocket: need >= 2 classes, got {K}")
    y_idx = np.searchsorted(classes, y_raw)

    if K == 2:
        Y_target = (2.0 * y_idx - 1.0).reshape(-1, 1)
        n_outputs = 1
    else:
        Y_target = np.zeros((y_idx.size, K), dtype=np.float64)
        Y_target[np.arange(y_idx.size), y_idx] = 1.0
        n_outputs = K

    mg.check_state(
        2 * n_features * n_outputs * 8
        + n_features * 8
        + y_idx.size * n_outputs * 8,
        name="rocket.fit.state",
    )

    with SpillDir(guard=mg, name="rocket") as sdir:
        fpath, n_series = _accumulate_features_to_spill(
            df,
            value_col,
            id_col,
            W,
            b,
            dilations,
            kernel_len,
            mg,
            "rocket.fit",
            sdir,
        )
        if n_series != y_idx.size:
            raise RuntimeError(
                f"fit_rocket: feature rows ({n_series}) != labels "
                f"({y_idx.size})"
            )
        stream_iter = _feature_stream(fpath, n_features, mg, "rocket.fit")

        def _batches():
            for X_b, idx in stream_iter():
                yield X_b, Y_target[idx: idx + len(X_b)]

        weights = sgd_streaming(
            _batches,
            n_features,
            n_outputs,
            lam=ridge_lambda,
            lr=sgd_lr,
            epochs=sgd_epochs,
            mg=mg,
            name="rocket.fit",
        )

    model = RocketModel(
        W,
        b,
        dilations,
        kernel_len,
        weights,
        classes,
        value_col,
        id_col,
        {
            "num_kernels": num_kernels,
            "kernel_len": kernel_len,
            "seed": seed,
            "max_dilation": max_dilation,
            "ridge_lambda": ridge_lambda,
            "sgd_lr": sgd_lr,
            "sgd_epochs": sgd_epochs,
        },
    )
    log_fit("rocket", state_bytes=model.state_nbytes())
    mg.check_state(model.state_nbytes(), name="rocket.model")
    return model

class ROCKET(Model):
    """Random Convolutional Kernel Transform time-series classifier step (Dempster et al. 2020; Pattern A — inline).

    - fit(df, target=None) -> self: generates random dilated length-`kernel_len`
      kernels `(W_, b_, dilations_)`, streams PPV+MAX features to SpillDir, and
      trains an `O(d * K)` streaming SGD ridge classifier `weights_`.
    - predict(df) -> CadwDataFrame: streams series out-of-core via `iter_series`
      and emits predicted class `{output_col}` (preserving `id_col` when specified).
    - to_dict() / from_dict(d) — JSON-compatible state serialization.
    """
    is_barrier = True
    cadw_function = "fit_rocket"

    __slots__ = (
        "_value_col",
        "_target_col",
        "_id_col",
        "_num_kernels",
        "_kernel_len",
        "_seed",
        "_max_dilation",
        "_ridge_lambda",
        "_sgd_lr",
        "_sgd_epochs",
        "_output_col",
        "_W",
        "_b",
        "_dilations",
        "_weights",
        "_classes",
    )

    def __init__(
        self,
        value_col: Optional[str] = None,
        target_col: Optional[str] = None,
        *,
        id_col: Optional[str] = None,
        num_kernels: int = 1000,
        kernel_len: int = KERNEL_LEN,
        seed: int = 0,
        max_dilation: int = 32,
        ridge_lambda: float = 1.0,
        sgd_lr: float = 0.01,
        sgd_epochs: int = 30,
        output_col: str = "class_pred",
    ) -> None:
        if int(num_kernels) < 1:
            raise ValueError("ROCKET: num_kernels must be >= 1")
        if int(kernel_len) < 1:
            raise ValueError("ROCKET: kernel_len must be >= 1")
        if int(max_dilation) < 1:
            raise ValueError("ROCKET: max_dilation must be >= 1")

        self._value_col: Optional[str] = str(value_col) if value_col is not None else None
        self._target_col: Optional[str] = str(target_col) if target_col is not None else None
        self._id_col: Optional[str] = str(id_col) if id_col is not None else None
        self._num_kernels = int(num_kernels)
        self._kernel_len = int(kernel_len)
        self._seed = int(seed)
        self._max_dilation = int(max_dilation)
        self._ridge_lambda = float(ridge_lambda)
        self._sgd_lr = float(sgd_lr)
        self._sgd_epochs = int(sgd_epochs)
        self._output_col = str(output_col)

        self._W: Optional[np.ndarray] = None
        self._b: Optional[np.ndarray] = None
        self._dilations: Optional[np.ndarray] = None
        self._weights: Optional[np.ndarray] = None
        self._classes: Optional[np.ndarray] = None

    @property
    def weights_(self) -> Optional[np.ndarray]:
        return self._weights

    @property
    def classes_(self) -> Optional[np.ndarray]:
        return self._classes

    def _resolve_cols(self, df, target=None) -> tuple[str, str]:
        t_col = self._target_col if self._target_col is not None else target
        if t_col is None:
            raise ValueError("ROCKET: target_col (or target) is required")
        if self._value_col is not None:
            v_col = self._value_col
        else:
            orig_schema = df._dataset.schema
            assert orig_schema is not None
            exclude = {str(t_col)}
            if self._id_col is not None:
                exclude.add(self._id_col)
            v_col = None
            for c in df._columns:
                if c in exclude:
                    continue
                t = orig_schema.field(c).type
                if pa.types.is_integer(t) or pa.types.is_floating(t):
                    v_col = c
                    break
            if v_col is None:
                raise ValueError("ROCKET: value_col is required")
        return str(v_col), str(t_col)

    def fit(self, df, target=None, *, memory_guard: Optional[MemoryGuard] = None):
        v_col, t_col = self._resolve_cols(df, target=target)
        self._value_col = v_col
        self._target_col = t_col
        mg = memory_guard if memory_guard is not None else getattr(df, "_memory_guard", None)

        model = fit_rocket(
            df,
            v_col,
            t_col,
            id_col=self._id_col,
            num_kernels=self._num_kernels,
            kernel_len=self._kernel_len,
            seed=self._seed,
            max_dilation=self._max_dilation,
            ridge_lambda=self._ridge_lambda,
            sgd_lr=self._sgd_lr,
            sgd_epochs=self._sgd_epochs,
            memory_guard=mg,
        )
        self._W = np.asarray(model.W_, dtype=np.float64).copy()
        self._b = np.asarray(model.b_, dtype=np.float64).copy()
        self._dilations = np.asarray(model.dilations_, dtype=np.int64).copy()
        self._weights = np.asarray(model.weights_, dtype=np.float64).copy()
        self._classes = np.asarray(model.classes_).copy()
        self._fitted_ = True
        return self

    def _predict_one_series(self, x: np.ndarray, mg: MemoryGuard):
        assert (
            self._W is not None
            and self._b is not None
            and self._dilations is not None
            and self._weights is not None
            and self._classes is not None
        )
        f = _rocket_features_series(
            x,
            self._W,
            self._b,
            self._dilations,
            self._kernel_len,
            mg,
            "rocket.predict",
        )
        scores = self._weights @ f.reshape(-1)
        if len(self._classes) == 2 and len(scores) == 1:
            return self._classes[1 if scores.item(0) > 0.0 else 0]
        return self._classes[int(np.argmax(scores))]

    def predict_numpy(self, series: np.ndarray) -> np.ndarray:
        self._ensure_ready_for("predict_numpy")
        arr = np.asarray(series, dtype=np.float64).ravel()
        mg = MemoryGuard(max_memory_mb=64)
        pred = self._predict_one_series(arr, mg)
        return np.array([pred])

    def predict(self, df):
        self._ensure_ready_for("predict")
        assert (
            self._value_col is not None
            and self._W is not None
            and self._b is not None
            and self._dilations is not None
            and self._weights is not None
            and self._classes is not None
        )
        req_cols = [self._value_col] + ([self._id_col] if self._id_col is not None else [])
        self._ensure_input_columns(req_cols, df._columns, operation="predict")

        mg = getattr(df, "_memory_guard", None)
        if mg is None:
            mg = MemoryGuard(max_memory_mb=64)
        mg.check_state(self.state_bytes(), name="rocket.predict.state")

        orig_schema = df._dataset.schema
        assert orig_schema is not None
        pred_pa_type = pa.array(self._classes).type
        out_fields: list[pa.Field] = []
        if self._id_col is not None:
            out_fields.append(orig_schema.field(self._id_col))
        out_fields.append(pa.field(self._output_col, pred_pa_type, nullable=True))
        out_schema = pa.schema(out_fields)

        val_col = self._value_col
        id_col = self._id_col

        def _iter_pred():
            for sid, x in iter_series(df, val_col, id_col, mg, "rocket.predict"):
                pred_val = self._predict_one_series(x, mg)
                arrays: list[pa.Array] = []
                if id_col is not None:
                    arrays.append(
                        pa.array([sid], type=orig_schema.field(id_col).type)
                    )
                arrays.append(pa.array([pred_val], type=pred_pa_type))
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
                    "fit_rocket", dc, num_kernels=self._num_kernels
                )
            )
        except KeyError:
            kernel = (self._num_kernels * self._kernel_len + 2 * self._num_kernels) * 8
            clf = 2 * self._num_kernels * 8
            return int(kernel + clf + 4096)

    def state_bytes(self) -> int:
        if (
            not self._fitted_
            or self._W is None
            or self._b is None
            or self._dilations is None
            or self._weights is None
        ):
            return 0
        kernel = (self._W.size + self._b.size + self._dilations.size) * 8
        clf = self._weights.size * 8
        return int(kernel + clf + 4096)

    def to_dict(self) -> dict:
        return {
            "value_col": self._value_col,
            "target_col": self._target_col,
            "id_col": self._id_col,
            "num_kernels": self._num_kernels,
            "kernel_len": self._kernel_len,
            "seed": self._seed,
            "max_dilation": self._max_dilation,
            "ridge_lambda": self._ridge_lambda,
            "sgd_lr": self._sgd_lr,
            "sgd_epochs": self._sgd_epochs,
            "output_col": self._output_col,
            "W": self._W.tolist() if self._W is not None else None,
            "b": self._b.tolist() if self._b is not None else None,
            "dilations": self._dilations.tolist() if self._dilations is not None else None,
            "weights": self._weights.tolist() if self._weights is not None else None,
            "classes": self._classes.tolist() if self._classes is not None else None,
            "fitted": bool(self._fitted_),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "ROCKET":
        obj = cls(
            value_col=d.get("value_col"),
            target_col=d.get("target_col"),
            id_col=d.get("id_col"),
            num_kernels=d.get("num_kernels", 1000),
            kernel_len=d.get("kernel_len", KERNEL_LEN),
            seed=d.get("seed", 0),
            max_dilation=d.get("max_dilation", 32),
            ridge_lambda=d.get("ridge_lambda", 1.0),
            sgd_lr=d.get("sgd_lr", 0.01),
            sgd_epochs=d.get("sgd_epochs", 30),
            output_col=d.get("output_col", "class_pred"),
        )
        if d.get("fitted") and d.get("W") is not None:
            obj._W = np.asarray(d["W"], dtype=np.float64)
            obj._b = np.asarray(d["b"], dtype=np.float64)
            obj._dilations = np.asarray(d["dilations"], dtype=np.int64)
            obj._weights = np.asarray(d["weights"], dtype=np.float64)
            obj._classes = np.asarray(d["classes"])
            obj._fitted_ = True
        return obj


def _register_rocket():
    """Register ROCKET with Pipeline step registry."""
    try:
        from cadw.pipeline import register_step_type
    except Exception:
        return
    try:
        register_step_type(ROCKET.__name__, ROCKET)
    except Exception:
        pass


_register_rocket()
