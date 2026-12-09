"""Autoencoder (MLP): reconstruction-based DL anomaly detection.

Simple MLP encoder-decoder trained on sliding windows with SGD + momentum.
Anomaly score per window = reconstruction MSE; aggregated to timestamps
via max/mean.

Closes the D3.1 cell "DL from scratch + reconstruction" with a trainable
neural network, complementing Sub-PCA (linear) and EIF (tree-based).
Not PaAno (patch-CNN + memory bank, torch-based SOTA); PaAno-like is
deferred (requires backprop through 1D conv + triplet loss + memory
bank, ~3x implementation risk).

Trained in-sample (unsupervised): no labels needed. Window z-normalised
to zero mean unit std before encoding; reconstruction evaluated on
z-normalised windows to remove scale bias.

Pure numpy — no sklearn/scipy/torch in cadw/ (AST-guard
test_no_bench_deps_in_core.py).
"""
from __future__ import annotations

from dataclasses import dataclass
import sys as _sys
from typing import Optional

import numpy as np
import pyarrow as pa

from cadw.ts.sub_pca import _map_max, _map_mean, _prepare_windows

from cadw.core.memory_guard import MemoryGuard, probe_limit_mb as _probe_memory_limit_mb
from cadw.dataset import Dataset
from cadw.ml._logging import log_fit
from cadw.ml._nn_init import _xavier_init
from cadw.ops.stats import znormalize_rows as _znormalize_rows
from cadw.steps.base import Model


def _state_bytes_recursive(obj, seen=None) -> int:
    """Honest state_bytes for Python containers + numpy arrays."""
    if seen is None:
        seen = set()
    if id(obj) in seen:
        return 0
    seen.add(id(obj))
    if isinstance(obj, dict):
        return (
            _sys.getsizeof(obj)
            + sum(
                _sys.getsizeof(k) + _state_bytes_recursive(v, seen)
                for k, v in obj.items()
            )
        )
    if isinstance(obj, (list, tuple)):
        return _sys.getsizeof(obj) + sum(
            _state_bytes_recursive(v, seen) for v in obj
        )
    if isinstance(obj, np.ndarray):
        return int(obj.nbytes)
    return _sys.getsizeof(obj)


@dataclass
class AutoencoderResult:
    decision_scores: np.ndarray
    labels: np.ndarray
    threshold: float
    window_scores: np.ndarray
    training_losses: list
    window_size: int
    hidden_size: int
    latent_size: int
    n_epochs: int
    lr: float
    batch_size: int
    contamination: float
    aggregate: str
    reconstruction_error: str
    encoder_weights: list
    decoder_weights: list
    normalization: str

    def state_nbytes(self) -> int:
        """Persistent state: decision_scores(n f64) + labels(n i64)
        + window_scores(n_w f64) + training_losses(n_epochs py_float)
        + encoder_weights + decoder_weights + header.

        v0.9.115: honest O(n). Formula:
        3*n*f64 + n_epochs*32
        + (2*window_size*hidden_size + 2*hidden_size
           + 2*hidden_size*latent_size + window_size + latent_size)*f64
        + 264.
        bounded_by_domain n<=1e6 (~24 MB at n=1e6).
        """
        enc_b = sum(getattr(w, "nbytes", 0) for w in self.encoder_weights)
        dec_b = sum(getattr(w, "nbytes", 0) for w in self.decoder_weights)
        losses_b = len(self.training_losses) * 32
        return int(
            self.decision_scores.nbytes
            + self.labels.nbytes
            + self.window_scores.nbytes
            + losses_b + enc_b + dec_b
            + 8 + 256
        )


def _forward(X: np.ndarray, W1, b1, W2, b2, W3, b3, W4, b4):
    h1 = np.maximum(X @ W1 + b1, 0.0)
    z = h1 @ W2 + b2
    h2 = np.maximum(z @ W3 + b3, 0.0)
    x_hat = h2 @ W4 + b4
    return x_hat, (h1, z, h2)


def _backward(X, x_hat, cache, W1, W2, W3, W4):
    h1, z, h2 = cache
    B, w = X.shape
    d_xhat = 2.0 * (x_hat - X) / (B * w)
    dW4 = h2.T @ d_xhat
    db4 = d_xhat.sum(axis=0)
    dh2 = d_xhat @ W4.T
    dh2 = dh2 * (h2 > 0.0)
    dW3 = z.T @ dh2
    db3 = dh2.sum(axis=0)
    dz = dh2 @ W3.T
    dW2 = h1.T @ dz
    db2 = dz.sum(axis=0)
    dh1 = dz @ W2.T
    dh1 = dh1 * (h1 > 0.0)
    dW1 = X.T @ dh1
    db1 = dh1.sum(axis=0)
    return dW1, db1, dW2, db2, dW3, db3, dW4, db4


def _resolve_chunk_nw_ae(d: int, batch_size: int, guard=None) -> int:
    """v0.9.91-S6d: inference chunk size, 8 MB target.

    Per-window: chunk buffer (d*8) + forward temp (d*8 * 3) ~ 4*d*8.
    Floor at batch_size (training mini-batch unaffected by chunk).
    """
    default_target = 8 * 1024 * 1024
    target_bytes = default_target
    if guard is not None:
        sl = getattr(guard, "state_limit_bytes", None)
        if isinstance(sl, (int, float)) and sl > 0:
            target_bytes = min(int(target_bytes), max(1, int(sl) // 8))
    bytes_per_window = 8 * max(int(d), 1) * 4
    n = max(int(batch_size), target_bytes // bytes_per_window)
    return min(10_000, n)


def _iter_window_chunks_ae(series, w, chunk_nw):
    """Yield (chunk(nb, w*c), start) from 1D or 2D series. stride=1."""
    X = np.asarray(series, dtype=np.float64)
    if X.ndim == 1:
        X_ = X[:, None]
    else:
        X_ = X
    n, c = X_.shape
    n_w = n - w + 1
    if n_w < 1:
        return
    offsets = np.arange(w, dtype=np.int64)
    for start in range(0, n_w, chunk_nw):
        end = min(start + chunk_nw, n_w)
        abs_starts = np.arange(start, end, dtype=np.int64)
        idx = abs_starts[:, None] + offsets[None, :]
        yield X_[idx].reshape(end - start, w * c), start

def _fetch_windows_ae(series, indices, w, c, normalization):
    """Extract (bs, w*c) batch by row-indices (fancy indexing).

    Per-row normalize if normalization="window" — bit-identical to
    pre-S6d `_znormalize_rows(windows)[batch_idx]` (row-independent).
    """
    X = np.asarray(series, dtype=np.float64)
    if X.ndim == 1:
        X_ = X[:, None]
    else:
        X_ = X
    idx = indices[:, None] + np.arange(w, dtype=np.int64)[None, :]
    Xb = X_[idx].reshape(len(indices), w * c)
    if normalization == "window":
        Xb = _znormalize_rows(Xb)
    return Xb


def fit_autoencoder(
    df_or_series, value_col=None, *,
    window_size: int = 50, hidden_size: int = 32, latent_size: int = 8,
    n_epochs: int = 30, lr: float = 0.01, batch_size: int = 64,
    momentum: float = 0.9, contamination: float = 0.1,
    aggregate: str = "max", reconstruction_error: str = "mean",
    normalization: str = "none", random_state: int | None = 42,
    guard=None, output: str = "memory", io_batch_size: "int | None" = None,
) -> AutoencoderResult:
    """MLP autoencoder (v0.9.115 dual dispatch).

    df path: fit_autoencoder(df, value_col, io_batch_size=None)
    (io_batch_size controls df-iterator; batch_size stays SGD mini-batch).

    output="memory"|"auto" -> in-memory; "disk" -> NotImplementedError
    (SpillArray v0.9.116+, DEC-013).
    """
    if output not in ("memory", "auto"):
        raise NotImplementedError(
            f"fit_autoencoder: output={output!r} not supported "
            f"(decision_scores is O(n) ndarray; SpillArray v0.9.116+, DEC-013)")
    is_df = (hasattr(df_or_series, "_iter_filtered_batches")
             and hasattr(df_or_series, "_columns"))
    if is_df:
        if value_col is None:
            raise ValueError("fit_autoencoder: value_col required when df is passed")
        if value_col not in df_or_series._columns:
            raise KeyError(
                f"fit_autoencoder: column {value_col!r} not in {df_or_series._columns}")
        return _fit_autoencoder_df(
            df_or_series, value_col,
            window_size=window_size, hidden_size=hidden_size,
            latent_size=latent_size, n_epochs=n_epochs, lr=lr,
            batch_size=batch_size, momentum=momentum,
            contamination=contamination, aggregate=aggregate,
            reconstruction_error=reconstruction_error,
            normalization=normalization, random_state=random_state,
            guard=guard, io_batch_size=io_batch_size)
    if value_col is not None:
        raise ValueError("fit_autoencoder: value_col only used with df input")
    return _fit_autoencoder_series(
        df_or_series,
        window_size=window_size, hidden_size=hidden_size,
        latent_size=latent_size, n_epochs=n_epochs, lr=lr,
        batch_size=batch_size, momentum=momentum,
        contamination=contamination, aggregate=aggregate,
        reconstruction_error=reconstruction_error,
        normalization=normalization, random_state=random_state, guard=guard)


def _fit_autoencoder_series(series, *, window_size, hidden_size, latent_size,
                             n_epochs, lr, batch_size, momentum,
                             contamination, aggregate, reconstruction_error,
                             normalization, random_state, guard):
    return _fit_autoencoder_series_impl(
        series,
        window_size=window_size, hidden_size=hidden_size,
        latent_size=latent_size, n_epochs=n_epochs, lr=lr,
        batch_size=batch_size, momentum=momentum,
        contamination=contamination, aggregate=aggregate,
        reconstruction_error=reconstruction_error,
        normalization=normalization, random_state=random_state, guard=guard)


def _fit_autoencoder_df(df, value_col, *, window_size, hidden_size,
                         latent_size, n_epochs, lr, batch_size, momentum,
                         contamination, aggregate, reconstruction_error,
                         normalization, random_state, guard, io_batch_size=None):
    mg = guard if guard is not None else getattr(df, "_memory_guard", None)
    if mg is not None and hasattr(mg, "check_state"):
        mg.check_state(int(df.count()) * 8, name="autoencoder.series")
    parts = []
    for b in df._iter_filtered_batches(batch_size=io_batch_size):
        if mg is not None and hasattr(mg, "check_batch"):
            mg.check_batch(b, name="autoencoder.batch", extra_factor=2.0)
        x_b = b.column(value_col).cast(
            pa.float64(), safe=False).to_numpy(zero_copy_only=False)
        if x_b.size > 0:
            parts.append(x_b)
    if not parts:
        raise ValueError(f"fit_autoencoder: column {value_col!r} is empty")
    series = np.concatenate(parts) if len(parts) > 1 else parts[0]
    return _fit_autoencoder_series(
        series,
        window_size=window_size, hidden_size=hidden_size,
        latent_size=latent_size, n_epochs=n_epochs, lr=lr,
        batch_size=batch_size, momentum=momentum,
        contamination=contamination, aggregate=aggregate,
        reconstruction_error=reconstruction_error,
        normalization=normalization, random_state=random_state, guard=mg)


def _fit_autoencoder_series_impl(
    series: np.ndarray,
    *,
    window_size: int = 50,
    hidden_size: int = 32,
    latent_size: int = 8,
    n_epochs: int = 30,
    lr: float = 0.01,
    batch_size: int = 64,
    momentum: float = 0.9,
    contamination: float = 0.1,
    aggregate: str = "max",
    reconstruction_error: str = "mean",
    normalization: str = "none",
    random_state: int | None = 42,
    guard=None,
) -> AutoencoderResult:
    """MLP autoencoder for TS anomaly detection."""
    _arr = np.asarray(series)
    n_pre = int(len(_arr)) if _arr.ndim >= 1 else 0
    c_pre = 1 if _arr.ndim == 1 else int(np.prod(_arr.shape[1:]))
    if n_pre < window_size:
        raise ValueError(
            f"series length {n_pre} < window_size {window_size}")
    if hidden_size < 1 or latent_size < 1:
        raise ValueError(
            f"hidden_size and latent_size must be >= 1 "
            f"(got {hidden_size}, {latent_size})")
    if aggregate not in ("max", "mean"):
        raise ValueError(
            f"aggregate must be 'max' or 'mean', got {aggregate!r}")
    if n_epochs < 1 or batch_size < 1:
        raise ValueError(
            f"n_epochs and batch_size must be >= 1 "
            f"(got {n_epochs}, {batch_size})")
    n_w_pre = n_pre - window_size + 1
    d_pre = window_size * c_pre

    has_check_state = (
        guard is not None and hasattr(guard, "check_state")
        and callable(guard.check_state)
    )

    if not has_check_state:
        # --- Old path (back-compat, bit-identical) ---
        if guard is not None:
            est_bytes = 8 * n_w_pre * d_pre * 4
            limit_mb = _probe_memory_limit_mb(guard)
            if limit_mb is not None and limit_mb > 0:
                if est_bytes > limit_mb * 1024 * 1024:
                    from cadw.core.memory_guard import MemoryLimitExceeded
                    raise MemoryLimitExceeded(
                        f"Autoencoder estimated {est_bytes} bytes > "
                        f"guard {limit_mb * 1024 * 1024:.0f} bytes")

        windows, n, c = _prepare_windows(series, window_size, stride=1)
        n_w = len(windows)
        d = windows.shape[1]

        if normalization == "none":
            X = windows
        elif normalization == "window":
            X = _znormalize_rows(windows)
        else:
            raise ValueError(
                f"normalization must be 'none'|'window', "
                f"got {normalization!r}")

        rng = np.random.default_rng(random_state)
        W1 = _xavier_init(d, hidden_size, rng)
        b1 = np.zeros(hidden_size)
        W2 = _xavier_init(hidden_size, latent_size, rng)
        b2 = np.zeros(latent_size)
        W3 = _xavier_init(latent_size, hidden_size, rng)
        b3 = np.zeros(hidden_size)
        W4 = _xavier_init(hidden_size, d, rng)
        b4 = np.zeros(d)

        params = [W1, b1, W2, b2, W3, b3, W4, b4]
        velocities = [np.zeros_like(p) for p in params]

        training_losses = []
        n_batches = max(1, n_w // batch_size)
        for epoch in range(n_epochs):
            indices = rng.permutation(n_w)
            epoch_loss = 0.0
            for b in range(n_batches):
                batch_idx = indices[b * batch_size:(b + 1) * batch_size]
                if len(batch_idx) == 0:
                    continue
                Xb = X[batch_idx]
                x_hat, cache = _forward(Xb, *params)
                loss = float(np.mean((x_hat - Xb) ** 2))
                epoch_loss += loss
                grads = _backward(Xb, x_hat, cache, W1, W2, W3, W4)
                for p, g, v in zip(params, grads, velocities):
                    v_new = momentum * v - lr * g
                    p += v_new
                    v[:] = v_new
            training_losses.append(epoch_loss / n_batches)

        x_hat_all, _ = _forward(X, *params)
        resid_sq = (x_hat_all - X) ** 2
        if reconstruction_error == "mean":
            window_scores = np.mean(resid_sq, axis=1)
        elif reconstruction_error == "median":
            window_scores = np.median(resid_sq, axis=1)
        else:
            raise ValueError(
                f"reconstruction_error must be 'mean' or 'median', "
                f"got {reconstruction_error!r}")
    else:
        # --- Chunked OOC path (real MemoryGuard) ---
        n = n_pre
        c = c_pre
        d = d_pre
        n_w = n_w_pre
        if normalization not in ("none", "window"):
            raise ValueError(
                f"normalization must be 'none'|'window', "
                f"got {normalization!r}")
        if reconstruction_error not in ("mean", "median"):
            raise ValueError(
                f"reconstruction_error must be 'mean' or 'median', "
                f"got {reconstruction_error!r}")

        chunk_nw = _resolve_chunk_nw_ae(d, batch_size, guard)

        est_bytes = (16 * n_w
                     + batch_size * d * 8 * 6
                     + (d * hidden_size + hidden_size
                        + hidden_size * latent_size + latent_size
                        + latent_size * hidden_size + hidden_size
                        + hidden_size * d + d) * 8 * 2)
        guard.check_state(  # type: ignore[union-attr]
            est_bytes, name="autoencoder.chunked")

        rng = np.random.default_rng(random_state)
        W1 = _xavier_init(d, hidden_size, rng)
        b1 = np.zeros(hidden_size)
        W2 = _xavier_init(hidden_size, latent_size, rng)
        b2 = np.zeros(latent_size)
        W3 = _xavier_init(latent_size, hidden_size, rng)
        b3 = np.zeros(hidden_size)
        W4 = _xavier_init(hidden_size, d, rng)
        b4 = np.zeros(d)

        params = [W1, b1, W2, b2, W3, b3, W4, b4]
        velocities = [np.zeros_like(p) for p in params]

        training_losses = []
        n_batches = max(1, n_w // batch_size)
        for epoch in range(n_epochs):
            indices = rng.permutation(n_w)
            epoch_loss = 0.0
            for b in range(n_batches):
                batch_idx = indices[b * batch_size:(b + 1) * batch_size]
                if len(batch_idx) == 0:
                    continue
                Xb = _fetch_windows_ae(
                    series, batch_idx, window_size, c, normalization)
                x_hat, cache = _forward(Xb, *params)
                loss = float(np.mean((x_hat - Xb) ** 2))
                epoch_loss += loss
                grads = _backward(Xb, x_hat, cache, W1, W2, W3, W4)
                for p, g, v in zip(params, grads, velocities):
                    v_new = momentum * v - lr * g
                    p += v_new
                    v[:] = v_new
            training_losses.append(epoch_loss / n_batches)

        # Chunked inference: (n_w, d) intermediate eliminated.
        window_scores = np.empty(n_w, dtype=np.float64)
        for chunk, start in _iter_window_chunks_ae(
                series, window_size, chunk_nw):
            nb = len(chunk)
            Xc = chunk if normalization == "none" else _znormalize_rows(chunk)
            x_hat_c, _ = _forward(Xc, *params)
            resid_sq_c = (x_hat_c - Xc) ** 2
            if reconstruction_error == "mean":
                window_scores[start:start + nb] = np.mean(
                    resid_sq_c, axis=1)
            else:
                window_scores[start:start + nb] = np.median(
                    resid_sq_c, axis=1)

    # --- Common: aggregate + threshold + labels ---
    if aggregate == "max":
        scores = _map_max(window_scores, window_size, n, stride=1)
    else:
        scores = _map_mean(window_scores, window_size, n, stride=1)

    threshold = float(np.percentile(
        scores, 100.0 * (1.0 - contamination)))
    labels = (scores > threshold).astype(int)

    return AutoencoderResult(
        decision_scores=scores,
        labels=labels,
        threshold=threshold,
        window_scores=window_scores,
        training_losses=training_losses,
        window_size=window_size,
        hidden_size=hidden_size,
        latent_size=latent_size,
        n_epochs=n_epochs,
        lr=lr,
        batch_size=batch_size,
        contamination=contamination,
        aggregate=aggregate,
        reconstruction_error=reconstruction_error,
        encoder_weights=[W1.copy(), b1.copy(), W2.copy(), b2.copy()],
        decoder_weights=[W3.copy(), b3.copy(), W4.copy(), b4.copy()],
        normalization=normalization,
    )

class Autoencoder(Model):
    """MLP Autoencoder anomaly detection step (Pattern A — inline).

    - fit(df, target=None) -> self: trains 2-layer MLP encoder-decoder on
      sliding windows of `value_col` (or `target` if `value_col` is None)
      and stores learned weights + anomaly threshold_.
    - predict(df) -> CadwDataFrame: scores sliding windows in chunks and
      appends `{score_col}` (float64) and `{label_col}` (int64).
    - to_dict() / from_dict(d) — JSON-compatible state serialization.
    """
    _layer = "intrinsic"
    is_barrier = True
    cadw_function = "fit_autoencoder"

    __slots__ = (
        "_value_col",
        "_window_size",
        "_hidden_size",
        "_latent_size",
        "_n_epochs",
        "_lr",
        "_batch_size",
        "_momentum",
        "_contamination",
        "_aggregate",
        "_reconstruction_error",
        "_normalization",
        "_random_state",
        "_io_batch_size",
        "_score_col",
        "_label_col",
        "_encoder_weights",
        "_decoder_weights",
        "_threshold",
        "_training_losses",
    )

    def __init__(
        self,
        value_col: Optional[str] = None,
        *,
        window_size: int = 50,
        hidden_size: int = 32,
        latent_size: int = 8,
        n_epochs: int = 30,
        lr: float = 0.01,
        batch_size: int = 64,
        momentum: float = 0.9,
        contamination: float = 0.1,
        aggregate: str = "max",
        reconstruction_error: str = "mean",
        normalization: str = "none",
        random_state: Optional[int] = 42,
        io_batch_size: Optional[int] = None,
        score_col: str = "anomaly_score",
        label_col: str = "anomaly_label",
    ) -> None:
        if window_size < 1:
            raise ValueError(f"Autoencoder: window_size must be >= 1; got {window_size}")
        if hidden_size < 1 or latent_size < 1:
            raise ValueError(
                f"Autoencoder: hidden_size and latent_size must be >= 1 "
                f"(got {hidden_size}, {latent_size})"
            )
        if aggregate not in ("max", "mean"):
            raise ValueError(f"Autoencoder: aggregate must be 'max' or 'mean'; got {aggregate!r}")
        if reconstruction_error not in ("mean", "median"):
            raise ValueError(
                f"Autoencoder: reconstruction_error must be 'mean' or 'median'; "
                f"got {reconstruction_error!r}"
            )
        if normalization not in ("none", "window"):
            raise ValueError(
                f"Autoencoder: normalization must be 'none' or 'window'; got {normalization!r}"
            )
        if n_epochs < 1 or batch_size < 1:
            raise ValueError(
                f"Autoencoder: n_epochs and batch_size must be >= 1 "
                f"(got {n_epochs}, {batch_size})"
            )
        self._value_col: Optional[str] = value_col
        self._window_size = int(window_size)
        self._hidden_size = int(hidden_size)
        self._latent_size = int(latent_size)
        self._n_epochs = int(n_epochs)
        self._lr = float(lr)
        self._batch_size = int(batch_size)
        self._momentum = float(momentum)
        self._contamination = float(contamination)
        self._aggregate = aggregate
        self._reconstruction_error = reconstruction_error
        self._normalization = normalization
        self._random_state = random_state
        self._io_batch_size = io_batch_size
        self._score_col = str(score_col)
        self._label_col = str(label_col)

        self._encoder_weights: Optional[list[np.ndarray]] = None
        self._decoder_weights: Optional[list[np.ndarray]] = None
        self._threshold: float = 0.0
        self._training_losses: list[float] = []

    @property
    def threshold_(self) -> float:
        return self._threshold

    @property
    def training_losses_(self) -> list[float]:
        return list(self._training_losses)

    def _resolve_col(self, df, target=None) -> str:
        col = self._value_col if self._value_col is not None else target
        if col is None:
            raise ValueError("Autoencoder: value_col (or target) is required")
        if col not in df._columns:
            raise KeyError(f"Autoencoder: column {col!r} not in {df._columns}")
        return col

    def fit(self, df, target=None, *, memory_guard: Optional[MemoryGuard] = None):
        col = self._resolve_col(df, target=target)
        self._value_col = col
        mg = memory_guard if memory_guard is not None else getattr(df, "_memory_guard", None)

        res = _fit_autoencoder_df(
            df,
            col,
            window_size=self._window_size,
            hidden_size=self._hidden_size,
            latent_size=self._latent_size,
            n_epochs=self._n_epochs,
            lr=self._lr,
            batch_size=self._batch_size,
            momentum=self._momentum,
            contamination=self._contamination,
            aggregate=self._aggregate,
            reconstruction_error=self._reconstruction_error,
            normalization=self._normalization,
            random_state=self._random_state,
            guard=mg,
            io_batch_size=self._io_batch_size,
        )
        self._encoder_weights = [w.copy() for w in res.encoder_weights]
        self._decoder_weights = [w.copy() for w in res.decoder_weights]
        self._threshold = float(res.threshold)
        self._training_losses = [float(x) for x in res.training_losses]
        self._fitted_ = True

        try:
            log_fit("autoencoder", state_bytes=self.state_bytes())
        except Exception:
            pass
        return self

    def predict(self, df):
        assert self._value_col is not None
        self._ensure_ready_for("predict")
        assert self._value_col is not None
        self._ensure_input_columns([self._value_col], df._columns, operation="predict")

        mg = getattr(df, "_memory_guard", None)
        parts = []
        for b in df._iter_filtered_batches(batch_size=self._io_batch_size):
            if mg is not None and hasattr(mg, "check_batch"):
                mg.check_batch(b, name="autoencoder.predict_batch", extra_factor=2.0)
            x_b = b.column(self._value_col).cast(
                pa.float64(), safe=False
            ).to_numpy(zero_copy_only=False)
            if x_b.size > 0:
                parts.append(x_b)
        if not parts:
            raise ValueError(f"Autoencoder.predict: column {self._value_col!r} is empty")
        series = np.concatenate(parts) if len(parts) > 1 else parts[0]
        n = int(len(series))
        if n < self._window_size:
            raise ValueError(
                f"Autoencoder.predict: series length {n} < window_size {self._window_size}"
            )

        n_w = n - self._window_size + 1
        chunk_nw = _resolve_chunk_nw_ae(self._window_size, self._batch_size, mg)
        assert self._encoder_weights is not None and self._decoder_weights is not None
        W1, b1, W2, b2 = self._encoder_weights
        W3, b3, W4, b4 = self._decoder_weights
        params = [W1, b1, W2, b2, W3, b3, W4, b4]
        window_scores = np.empty(n_w, dtype=np.float64)
        for chunk, start in _iter_window_chunks_ae(series, self._window_size, chunk_nw):
            nb = len(chunk)
            Xc = chunk if self._normalization == "none" else _znormalize_rows(chunk)
            x_hat_c, _ = _forward(Xc, *params)
            resid_sq_c = (x_hat_c - Xc) ** 2
            if self._reconstruction_error == "mean":
                window_scores[start:start + nb] = np.mean(resid_sq_c, axis=1)
            else:
                window_scores[start:start + nb] = np.median(resid_sq_c, axis=1)

        if self._aggregate == "max":
            scores = _map_max(window_scores, self._window_size, n, stride=1)
        else:
            scores = _map_mean(window_scores, self._window_size, n, stride=1)
        labels = (scores > self._threshold).astype(np.int64)

        orig_schema = df._dataset.schema
        assert orig_schema is not None
        out_fields = [orig_schema.field(c) for c in df._columns]
        out_fields.append(pa.field(self._score_col, pa.float64(), nullable=True))
        out_fields.append(pa.field(self._label_col, pa.int64(), nullable=True))
        out_schema = pa.schema(out_fields)

        def _iter_out():
            offset = 0
            for b in df._iter_filtered_batches(batch_size=self._io_batch_size):
                m = b.num_rows
                arrays = [b.column(c) for c in df._columns]
                arrays.append(pa.array(scores[offset:offset + m], type=pa.float64()))
                arrays.append(pa.array(labels[offset:offset + m], type=pa.int64()))
                offset += m
                yield pa.RecordBatch.from_arrays(arrays, schema=out_schema)

        new_ds = Dataset.from_batches(out_schema, _iter_out(), df._new_dataset_dir())
        return df.__class__(
            new_ds,
            memory_guard=df._memory_guard,
            spill_dir=df._spill_dir,
        )

    def estimate_state_bytes(self, dc) -> int:
        from cadw.core.yaml_formula_model import estimate_card_state_bytes

        return int(
            estimate_card_state_bytes(
                "fit_autoencoder",
                dc,
                window_size=self._window_size,
                hidden_size=self._hidden_size,
                latent_size=self._latent_size,
                n_epochs=self._n_epochs,
            )
        )

    def state_bytes(self) -> int:
        if self._encoder_weights is None or self._decoder_weights is None:
            return 0
        return (
            _state_bytes_recursive(self._value_col)
            + _state_bytes_recursive(self._encoder_weights)
            + _state_bytes_recursive(self._decoder_weights)
            + _state_bytes_recursive(self._training_losses)
            + _state_bytes_recursive(self._threshold)
        )

    def to_dict(self) -> dict:
        return {
            "value_col": self._value_col,
            "window_size": self._window_size,
            "hidden_size": self._hidden_size,
            "latent_size": self._latent_size,
            "n_epochs": self._n_epochs,
            "lr": self._lr,
            "batch_size": self._batch_size,
            "momentum": self._momentum,
            "contamination": self._contamination,
            "aggregate": self._aggregate,
            "reconstruction_error": self._reconstruction_error,
            "normalization": self._normalization,
            "random_state": self._random_state,
            "io_batch_size": self._io_batch_size,
            "score_col": self._score_col,
            "label_col": self._label_col,
            "encoder_weights": (
                [w.tolist() for w in self._encoder_weights]
                if self._encoder_weights is not None
                else None
            ),
            "decoder_weights": (
                [w.tolist() for w in self._decoder_weights]
                if self._decoder_weights is not None
                else None
            ),
            "threshold": self._threshold,
            "training_losses": list(self._training_losses),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Autoencoder":
        obj = cls(
            value_col=d.get("value_col"),
            window_size=d.get("window_size", 50),
            hidden_size=d.get("hidden_size", 32),
            latent_size=d.get("latent_size", 8),
            n_epochs=d.get("n_epochs", 30),
            lr=d.get("lr", 0.01),
            batch_size=d.get("batch_size", 64),
            momentum=d.get("momentum", 0.9),
            contamination=d.get("contamination", 0.1),
            aggregate=d.get("aggregate", "max"),
            reconstruction_error=d.get("reconstruction_error", "mean"),
            normalization=d.get("normalization", "none"),
            random_state=d.get("random_state", 42),
            io_batch_size=d.get("io_batch_size"),
            score_col=d.get("score_col", "anomaly_score"),
            label_col=d.get("label_col", "anomaly_label"),
        )
        if d.get("encoder_weights") is not None and d.get("decoder_weights") is not None:
            obj._encoder_weights = [
                np.asarray(w, dtype=np.float64) for w in d["encoder_weights"]
            ]
            obj._decoder_weights = [
                np.asarray(w, dtype=np.float64) for w in d["decoder_weights"]
            ]
            obj._threshold = float(d.get("threshold", 0.0))
            obj._training_losses = [float(x) for x in d.get("training_losses", [])]
            obj._fitted_ = True
        return obj


def _register_autoencoder():
    """Register Autoencoder with Pipeline step registry."""
    try:
        from cadw.pipeline import register_step_type
    except Exception:
        return
    try:
        register_step_type(Autoencoder.__name__, Autoencoder)
    except Exception:
        pass


_register_autoencoder()
