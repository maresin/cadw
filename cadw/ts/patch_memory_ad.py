"""PatchMemoryAD: PaAno-inspired patch+memory-bank anomaly detection.

Inspired by PaAno (ICLR 2026): patch-based representation + memory bank
of normal patterns + triplet loss for anomaly discrimination.

Architecture (documented deviations from PaAno paper):
  1. Windowing: (n,) -> (n_w, window_size).
  2. Patch extraction: split window into non-overlapping patches of
     length patch_len; flatten -> (n_w, n_patches*patch_len).
  3. Encoder: 2-layer MLP (flattened -> hidden ReLU -> latent).
     DEVIATION: PaAno uses patch-wise 1D-CNN; we use MLP on flattened
     patches — same "patch-based representation" but no conv backprop
     (which is bug-prone in pure numpy; MLP backward already validated
     by v0.9.61 autoencoder).
  4. Memory bank: M=100 slots x latent_dim, initialized to random
     normal-window latents (after first epoch of encoder warmup).
  5. Training: triplet loss per window:
       z = encode(x)
       pos_idx = argmin_k ||z - mem[k]||²
       neg_idx = argmax_k ||z - mem[k]||²
       loss = max(0, ||z - pos||² - ||z - neg||² + margin)
     Backprop to encoder; update mem[pos_idx] with z (momentum α=0.1).
  6. Scoring: anomaly_score(x) = min_k ||encode(x) - mem[k]||².
     Aggregate to timestamps via max/mean.

Other deviations:
  - Single-scale patches (PaAno: multi-scale 8/16/32).
  - Single head (PaAno: multi-head).
  - Trained in-sample (unsupervised).

NORMALIZATION (v0.9.63-fix2, per HYDRA SIGMOD 2026 + PaAno ICLR 2026):
  HYDRA §1: "while normalization reduces scale bias and can enhance
  anomaly detectability, it may also suppress amplitude-driven
  anomalies (e.g., spikes), such normalization inadvertently attenuates
  the large magnitude deviations that signal anomalous behavior."
  PaAno normalises each PATCH (instance norm, patch_len 8-16), NOT the
  whole window — a spike in a 10-point patch stays an outlier; a spike
  in a 50-point flattened window is diluted.
  Default "none": preserves amplitude spikes (ablation: recall 1.0 on
  noisy sigma=0.5; z-norm "window" gave recall 0.0).
  Options: "none" | "window" (old) | "patch" (PaAno-faithful, best for
  drift/scale-shifted series).

USE CASE (updated): point/amplitude anomaly specialist with
normalization="none"; with "patch" normalization also handles
scale-shifted series. Segment anomalies: earlier version (with window
z-norm) missed them; "none" improves segment detection too. Prefer
KMeansAD, Sub-PCA (mean aggregation), or CUSUM when segment
boundaries matter.

Pure numpy — no sklearn/scipy/torch in cadw/ (AST-guard
test_no_bench_deps_in_core.py).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pyarrow as pa

from .sub_pca import _map_max, _map_mean

# v0.9.133 (DEC-054): _znormalize_rows -> cadw.ops.numeric;
#                    _xavier_init -> cadw.ml._common.
from cadw.core.memory_guard import MemoryGuard
from cadw.dataset import Dataset
from cadw.ops.stats import znormalize_rows as _znormalize_rows
from cadw.ops.linalg import sq_dists as _sq_dists
from cadw.ml._nn_init import _xavier_init
from cadw.steps.base import Model



@dataclass
class PatchMemoryADResult:
    decision_scores: np.ndarray
    labels: np.ndarray
    threshold: float
    window_scores: np.ndarray
    training_losses: list
    memory_bank: np.ndarray
    window_size: int
    patch_len: int
    hidden_size: int
    latent_size: int
    n_memory: int
    n_epochs: int
    lr: float
    momentum: float
    triplet_margin: float
    contamination: float
    aggregate: str
    encoder_weights: list
    normalization: str

    def state_nbytes(self) -> int:
        """Persistent state: decision_scores(n f64) + labels(n i64)
        + window_scores(n_w f64) + training_losses(n_epochs py_float)
        + memory_bank(n_memory*latent f64) + encoder_weights(W1+b1+W2+b2)
        + header.

        v0.9.115: honest O(n) (CoxPH-precedent). Formula:
        3*n*f64 + n_epochs*32 + n_memory*latent_size*f64
        + (window_size*hidden_size + hidden_size
           + hidden_size*latent_size + latent_size)*f64 + 264.
        bounded_by_domain n<=1e6 accepts this (~24 MB at n=1e6).
        """
        weights_bytes = sum(
            getattr(w, "nbytes", 0) for w in self.encoder_weights)
        losses_bytes = len(self.training_losses) * 32  # 8 ptr + 24 py_float
        return int(
            self.decision_scores.nbytes
            + self.labels.nbytes
            + self.window_scores.nbytes
            + losses_bytes
            + self.memory_bank.nbytes
            + weights_bytes
            + 8    # threshold
            + 256  # dataclass header
        )


from cadw.core.spill import SpillDir


# v0.9.130 (DEC-054): _probe_memory_limit_mb -> 
# cadw.core.memory_guard.probe_limit_mb (single source of truth).
from cadw.core.memory_guard import probe_limit_mb as _probe_memory_limit_mb


# v0.9.87-P4d (audit HIGH-1 full fix): streaming patch_memory_ad.
# X_norm(n_w, d) written to SpillDir (Arrow IPC, 1 row per batch for
# random access via ArrowIPCBatchReader.get_batch(i)). Peak RAM
# O(chunk*d) for write, O(d) per read in training, O(chunk*d) for
# inference chunks, O(n) output. See METHODOLOGY §5, PRIMITIVES §5.


def _iter_x_window_chunks_pma(x: np.ndarray, window_size: int,
                              chunk_nw: int):
    """Yield (chunk(nb, w), start) chunks from 1D x — bounded."""
    n = len(x)
    n_w = n - window_size + 1
    if n_w < 1:
        return
    offsets = np.arange(window_size, dtype=np.int64)
    for start in range(0, n_w, chunk_nw):
        end = min(start + chunk_nw, n_w)
        abs_starts = np.arange(start, end, dtype=np.int64)
        idx = abs_starts[:, None] + offsets[None, :]
        yield x[idx], start


def _resolve_chunk_nw_pma(d_patches: int, guard=None) -> int:
    """Chunk size so per-chunk peak RAM stays within budget."""
    default_target = 8 * 1024 * 1024
    target_bytes = default_target
    if guard is not None:
        state_limit = getattr(guard, "state_limit_bytes", None)
        if (isinstance(state_limit, (int, float))
                and state_limit > 0):
            target_bytes = min(int(target_bytes),
                               max(1, int(state_limit) // 8))
    bytes_per_window = 8 * max(int(d_patches), 1) * 6
    n = max(100, target_bytes // bytes_per_window)
    return min(10_000, n)


def _extract_patches(windows: np.ndarray, patch_len: int) -> np.ndarray:
    """(n_w, w) -> (n_w, n_patches*patch_len). Patches concatenated."""
    n_w, w = windows.shape
    if w % patch_len != 0:
        # Truncate to multiple of patch_len
        w_used = (w // patch_len) * patch_len
        windows = windows[:, :w_used]
        w = w_used
    n_patches = w // patch_len
    reshaped = windows.reshape(n_w, n_patches, patch_len)
    return reshaped.reshape(n_w, n_patches * patch_len)


def _encode(X: np.ndarray, W1, b1, W2, b2):
    h = np.maximum(X @ W1 + b1, 0.0)
    z = h @ W2 + b2
    return z, h


def _encode_backward(dz: np.ndarray, X: np.ndarray, h: np.ndarray,
                     W2: np.ndarray) -> tuple:
    """Backprop through encoder given dz (grad wrt z). Returns param grads."""
    dW2 = h.T @ dz
    db2 = dz.sum(axis=0)
    dh = dz @ W2.T
    dh = dh * (h > 0.0)
    dW1 = X.T @ dh
    db1 = dh.sum(axis=0)
    return dW1, db1, dW2, db2









def fit_patch_memory_ad(
    df_or_series,
    value_col=None,
    *,
    window_size: int = 50,
    patch_len: int = 10,
    hidden_size: int = 32,
    latent_size: int = 16,
    n_memory: int = 100,
    n_epochs: int = 10,
    lr: float = 0.005,
    memory_momentum: float = 0.1,
    triplet_margin: float = 0.5,
    contamination: float = 0.1,
    aggregate: str = "max",
    normalization: str = "none",
    random_state: int | None = 42,
    guard=None,
    output: str = "memory",
    batch_size: "int | None" = None,
) -> PatchMemoryADResult:
    """PatchMemoryAD anomaly detection (v0.9.115 dual dispatch).

    df path (new, v0.9.115):
        fit_patch_memory_ad(df, value_col)  # collects series -> impl

    Legacy np.ndarray path (back-compat):
        fit_patch_memory_ad(series)  # in-memory, equivalent to output="memory"

    output="memory"|"auto" -> in-memory. "disk" -> NotImplementedError
    (SpillArray for O(n) decision_scores is v0.9.116+, DEC-013).
    """
    if output not in ("memory", "auto"):
        raise NotImplementedError(
            f"fit_patch_memory_ad: output={output!r} not supported "
            f"(decision_scores is O(n) ndarray; SpillArray for PMA "
            f"is v0.9.116+, DEC-013)")
    is_df = (hasattr(df_or_series, "_iter_filtered_batches")
             and hasattr(df_or_series, "_columns"))
    if is_df:
        if value_col is None:
            raise ValueError(
                "fit_patch_memory_ad: value_col required when df is passed")
        if value_col not in df_or_series._columns:
            raise KeyError(
                f"fit_patch_memory_ad: column {value_col!r} not in "
                f"{df_or_series._columns}")
        return _fit_patch_memory_ad_df(
            df_or_series, value_col,
            window_size=window_size, patch_len=patch_len,
            hidden_size=hidden_size, latent_size=latent_size,
            n_memory=n_memory, n_epochs=n_epochs, lr=lr,
            memory_momentum=memory_momentum,
            triplet_margin=triplet_margin,
            contamination=contamination, aggregate=aggregate,
            normalization=normalization, random_state=random_state,
            guard=guard, batch_size=batch_size,
        )
    if value_col is not None:
        raise ValueError(
            "fit_patch_memory_ad: value_col only used with df input; "
            "omit for np.ndarray")
    return _fit_patch_memory_ad_series(
        df_or_series,
        window_size=window_size, patch_len=patch_len,
        hidden_size=hidden_size, latent_size=latent_size,
        n_memory=n_memory, n_epochs=n_epochs, lr=lr,
        memory_momentum=memory_momentum,
        triplet_margin=triplet_margin,
        contamination=contamination, aggregate=aggregate,
        normalization=normalization, random_state=random_state,
        guard=guard,
    )


def _fit_patch_memory_ad_series(series, *, window_size, patch_len,
                                 hidden_size, latent_size, n_memory,
                                 n_epochs, lr, memory_momentum,
                                 triplet_margin, contamination,
                                 aggregate, normalization, random_state,
                                 guard):
    """np.ndarray path (output= handled by public dispatcher)."""
    return _fit_patch_memory_ad_series_impl(
        series,
        window_size=window_size, patch_len=patch_len,
        hidden_size=hidden_size, latent_size=latent_size,
        n_memory=n_memory, n_epochs=n_epochs, lr=lr,
        memory_momentum=memory_momentum,
        triplet_margin=triplet_margin,
        contamination=contamination, aggregate=aggregate,
        normalization=normalization, random_state=random_state,
        guard=guard,
    )


def _fit_patch_memory_ad_df(df, value_col, *, window_size, patch_len,
                             hidden_size, latent_size, n_memory,
                             n_epochs, lr, memory_momentum,
                             triplet_margin, contamination,
                             aggregate, normalization, random_state,
                             guard, batch_size=None):
    """df path; collects series to ndarray then calls series path."""
    mg = guard if guard is not None else getattr(df, "_memory_guard", None)
    parts = []
    for b in df._iter_filtered_batches(batch_size=batch_size):
        if mg is not None and hasattr(mg, "check_batch"):
            mg.check_batch(b, name="pma.batch", extra_factor=2.0)
        x_b = b.column(value_col).cast(
            pa.float64(), safe=False).to_numpy(zero_copy_only=False)
        if x_b.size > 0:
            parts.append(x_b)
    if not parts:
        raise ValueError(
            f"fit_patch_memory_ad: column {value_col!r} is empty")
    series = np.concatenate(parts) if len(parts) > 1 else parts[0]
    return _fit_patch_memory_ad_series(
        series,
        window_size=window_size, patch_len=patch_len,
        hidden_size=hidden_size, latent_size=latent_size,
        n_memory=n_memory, n_epochs=n_epochs, lr=lr,
        memory_momentum=memory_momentum,
        triplet_margin=triplet_margin,
        contamination=contamination, aggregate=aggregate,
        normalization=normalization, random_state=random_state,
        guard=mg,
    )


def _fit_patch_memory_ad_series_impl(
    series: np.ndarray,
    *,
    window_size: int = 50,
    patch_len: int = 10,
    hidden_size: int = 32,
    latent_size: int = 16,
    n_memory: int = 100,
    n_epochs: int = 10,
    lr: float = 0.005,
    memory_momentum: float = 0.1,
    triplet_margin: float = 0.5,
    contamination: float = 0.1,
    aggregate: str = "max",
    normalization: str = "none",
    random_state: int | None = 42,
    guard=None,
) -> PatchMemoryADResult:
    """PatchMemoryAD anomaly detection.

    See module docstring for architecture and deviations.
    """
    x = np.asarray(series, dtype=np.float64).ravel()
    n = len(x)
    if n < window_size:
        raise ValueError(
            f"series length {n} < window_size {window_size}")
    if window_size % patch_len != 0:
        raise ValueError(
            f"window_size ({window_size}) must be a multiple of "
            f"patch_len ({patch_len})")
    if n_memory < 2:
        raise ValueError(f"n_memory must be >= 2, got {n_memory}")
    if aggregate not in ("max", "mean"):
        raise ValueError(
            f"aggregate must be 'max' or 'mean', got {aggregate!r}")

    n_w = n - window_size + 1
    if n_w < 10:
        raise ValueError(f"too few windows ({n_w}) for training")

    # v0.9.87-P4d (audit HIGH-1 full fix): per-chunk buffers +
    # output arrays (bounded) + model params. X_norm is memmap-backed
    # (OS page cache); Python-side peak is O(chunk_nw*d).
    _npw = max(1, window_size // patch_len)
    _d_patches = _npw * patch_len
    _chunk_nw = _resolve_chunk_nw_pma(_d_patches, guard)
    if guard is not None:
        per_chunk = _chunk_nw * _d_patches * 8 * 6
        output_phase = (n_w + n) * 8 * 2
        model_params = (_d_patches * hidden_size + hidden_size
                        + hidden_size * latent_size + latent_size) * 8 * 2
        mem_params = n_memory * latent_size * 8 * 2
        est_bytes = int(max(per_chunk, output_phase)
                        + model_params + mem_params)
        if hasattr(guard, "check_state") and callable(guard.check_state):
            guard.check_state(est_bytes, name="patch_memory_ad.state")
        else:
            limit_mb = _probe_memory_limit_mb(guard)
            if limit_mb is not None and limit_mb > 0:
                if est_bytes > limit_mb * 1024 * 1024:
                    from cadw.core.memory_guard import MemoryLimitExceeded
                    raise MemoryLimitExceeded(
                        f"PatchMemoryAD estimated {est_bytes} bytes > "
                        f"guard {limit_mb * 1024 * 1024:.0f} bytes")

    # v0.9.87-P4d: X_norm is memmap-backed (OS page cache, O(1)
    # random row access for the training loop). Python-side peak RAM
    # is O(chunk_nw*d). Bit-identical output vs pre-P4d (same RNG
    # sequence, same per-row math, same order).
    d = _d_patches

    with SpillDir(guard=guard, name="patch_memory_ad") as _sdir:
        _mmap_path = _sdir.path("X_norm.bin")
        X_norm_mmap = np.memmap(
            str(_mmap_path), dtype=np.float64, mode="w+",
            shape=(n_w, d))

        # Fill memmap via streaming chunks (no full (n_w, w) alloc).
        for _chunk, _start in _iter_x_window_chunks_pma(
                x, window_size, _chunk_nw):
            X_patches_chunk = _extract_patches(_chunk, patch_len)
            if X_patches_chunk.shape[1] != d:
                raise RuntimeError(
                    f"_extract_patches returned d={X_patches_chunk.shape[1]}"
                    f" != {d} (internal inconsistency)")
            # v0.9.63-fix2: normalization semantics preserved.
            if normalization == "none":
                X_norm_chunk = X_patches_chunk
            elif normalization == "window":
                X_norm_chunk = _znormalize_rows(X_patches_chunk)
            elif normalization == "patch":
                npw = window_size // patch_len
                p2 = X_patches_chunk.reshape(
                    X_patches_chunk.shape[0], npw, patch_len)
                mu = p2.mean(axis=2, keepdims=True)
                sd = p2.std(axis=2, keepdims=True)
                sd = np.where(sd < 1e-12, 1.0, sd)
                X_norm_chunk = ((p2 - mu) / sd).reshape(
                    X_patches_chunk.shape)
            else:
                raise ValueError(
                    f"normalization must be 'none'|'window'|'patch', "
                    f"got {normalization!r}")
            nb = X_norm_chunk.shape[0]
            X_norm_mmap[_start:_start + nb] = X_norm_chunk
        X_norm_mmap.flush()

        rng = np.random.default_rng(random_state)

        W1 = _xavier_init(d, hidden_size, rng)
        b1 = np.zeros(hidden_size)
        W2 = _xavier_init(hidden_size, latent_size, rng)
        b2 = np.zeros(latent_size)

        mem = rng.standard_normal((n_memory, latent_size)) * 0.1

        warmup_idx = rng.choice(
            n_w, size=min(n_memory, n_w), replace=False)
        X_warmup = np.asarray(X_norm_mmap[warmup_idx])
        z_warmup, _ = _encode(X_warmup, W1, b1, W2, b2)
        if len(warmup_idx) < n_memory:
            pad = rng.standard_normal(
                (n_memory - len(warmup_idx), latent_size)) * 0.1
            mem = np.vstack([z_warmup, pad])
        else:
            mem = z_warmup.copy()

        velocities = [np.zeros_like(p) for p in (W1, b1, W2, b2)]
        training_losses = []

        for epoch in range(n_epochs):
            idx = rng.permutation(n_w)
            epoch_loss = 0.0
            n_updates = 0
            for i in idx:
                xi = X_norm_mmap[int(i):int(i) + 1]  # (1, d) view
                z, h = _encode(xi, W1, b1, W2, b2)
                z_flat = z[0]
                dists = _sq_dists(z, mem)[0]
                pos_idx = int(np.argmin(dists))
                neg_idx = int(np.argmax(dists))
                pos_vec = mem[pos_idx]
                neg_vec = mem[neg_idx]
                d_pos = float(np.sum((z_flat - pos_vec) ** 2))
                d_neg = float(np.sum((z_flat - neg_vec) ** 2))
                loss = max(0.0, d_pos - d_neg + triplet_margin)
                epoch_loss += loss

                if loss > 0.0:
                    grad_z = 2.0 * (neg_vec - pos_vec)
                    dz = grad_z.reshape(1, -1)
                    dW1, db1, dW2, db2 = _encode_backward(
                        dz, xi, h, W2)
                    for p, g, v in zip((W1, b1, W2, b2),
                                       (dW1, db1, dW2, db2),
                                       velocities):
                        v_new = 0.9 * v - lr * g
                        p += v_new
                        v[:] = v_new
                    n_updates += 1

                mem[pos_idx] = ((1.0 - memory_momentum) * mem[pos_idx]
                                + memory_momentum * z_flat)

            training_losses.append(epoch_loss / max(n_updates, 1))

        # Inference: streaming chunks over memmap.
        window_scores = np.empty(n_w, dtype=np.float64)
        for _start in range(0, n_w, _chunk_nw):
            _end = min(_start + _chunk_nw, n_w)
            xi = np.asarray(X_norm_mmap[_start:_end])
            z_b, _ = _encode(xi, W1, b1, W2, b2)
            dists_b = _sq_dists(z_b, mem)
            window_scores[_start:_end] = dists_b.min(axis=1)

        del X_norm_mmap  # flush + release memmap handle before cleanup

    if aggregate == "max":
        scores = _map_max(window_scores, window_size, n, stride=1)
    else:
        scores = _map_mean(window_scores, window_size, n, stride=1)

    threshold = float(np.percentile(
        scores, 100.0 * (1.0 - contamination)))
    out_labels = (scores > threshold).astype(int)

    return PatchMemoryADResult(
        decision_scores=scores,
        labels=out_labels,
        threshold=threshold,
        window_scores=window_scores,
        training_losses=training_losses,
        memory_bank=mem.copy(),
        window_size=window_size,
        patch_len=patch_len,
        hidden_size=hidden_size,
        latent_size=latent_size,
        n_memory=n_memory,
        n_epochs=n_epochs,
        lr=lr,
        momentum=memory_momentum,
        triplet_margin=triplet_margin,
        contamination=contamination,
        aggregate=aggregate,
        encoder_weights=[W1.copy(), b1.copy(), W2.copy(), b2.copy()],
        normalization=normalization,
    )

class PatchMemoryAD(Model):
    """PaAno-inspired patch + memory-bank time-series anomaly detection step (Pattern A — inline).

    - fit(df, target=None) -> self: trains 2-layer patch MLP encoder (`W1, b1, W2, b2`),
      normal-pattern `memory_bank_` `(n_memory, latent_size)`, and quantile `threshold_`
      via triplet loss on `value_col` (`O(d_patches * hidden + n_memory * latent)` model state).
    - predict(df) -> CadwDataFrame: streams batches out-of-core with `(window_size - 1)`
      overlap context and appends `{score_col}` (`float64`) and `{label_col}` (`int64`).
    - to_dict() / from_dict(d) — JSON-compatible state serialization.
    """
    _layer = "window"
    is_barrier = True
    cadw_function = "fit_patch_memory_ad"

    __slots__ = (
        "_value_col",
        "_window_size",
        "_patch_len",
        "_hidden_size",
        "_latent_size",
        "_n_memory",
        "_n_epochs",
        "_lr",
        "_memory_momentum",
        "_triplet_margin",
        "_contamination",
        "_aggregate",
        "_normalization",
        "_random_state",
        "_batch_size",
        "_score_col",
        "_label_col",
        "_memory_bank",
        "_encoder_weights",
        "_threshold",
    )

    def __init__(
        self,
        value_col: Optional[str] = None,
        *,
        window_size: int = 50,
        patch_len: int = 10,
        hidden_size: int = 32,
        latent_size: int = 16,
        n_memory: int = 100,
        n_epochs: int = 10,
        lr: float = 0.005,
        memory_momentum: float = 0.1,
        triplet_margin: float = 0.5,
        contamination: float = 0.1,
        aggregate: str = "max",
        normalization: str = "none",
        random_state: Optional[int] = 42,
        batch_size: Optional[int] = None,
        score_col: str = "anomaly_score",
        label_col: str = "anomaly_label",
    ) -> None:
        if int(window_size) % int(patch_len) != 0:
            raise ValueError(
                f"PatchMemoryAD: window_size ({window_size}) must be a multiple of "
                f"patch_len ({patch_len})"
            )
        if int(n_memory) < 2:
            raise ValueError(f"PatchMemoryAD: n_memory must be >= 2, got {n_memory}")
        if aggregate not in ("max", "mean"):
            raise ValueError(
                f"PatchMemoryAD: aggregate must be 'max' or 'mean', got {aggregate!r}"
            )
        if normalization not in ("none", "window", "patch"):
            raise ValueError(
                f"PatchMemoryAD: normalization must be 'none'|'window'|'patch', "
                f"got {normalization!r}"
            )

        self._value_col: Optional[str] = str(value_col) if value_col is not None else None
        self._window_size = int(window_size)
        self._patch_len = int(patch_len)
        self._hidden_size = int(hidden_size)
        self._latent_size = int(latent_size)
        self._n_memory = int(n_memory)
        self._n_epochs = int(n_epochs)
        self._lr = float(lr)
        self._memory_momentum = float(memory_momentum)
        self._triplet_margin = float(triplet_margin)
        self._contamination = float(contamination)
        self._aggregate = str(aggregate)
        self._normalization = str(normalization)
        self._random_state = random_state
        self._batch_size = batch_size
        self._score_col = str(score_col)
        self._label_col = str(label_col)

        self._memory_bank: Optional[np.ndarray] = None
        self._encoder_weights: Optional[list[np.ndarray]] = None
        self._threshold: float = 0.0

    @property
    def memory_bank_(self) -> Optional[np.ndarray]:
        return self._memory_bank

    @property
    def encoder_weights_(self) -> Optional[list[np.ndarray]]:
        return self._encoder_weights

    @property
    def threshold_(self) -> float:
        return self._threshold

    def _resolve_col(self, df, target=None) -> str:
        col = self._value_col if self._value_col is not None else target
        if col is None:
            raise ValueError("PatchMemoryAD: value_col (or target) is required")
        if col not in df._columns:
            raise KeyError(f"PatchMemoryAD: column {col!r} not in {df._columns}")
        return str(col)

    def fit(self, df, target=None, *, memory_guard: Optional[MemoryGuard] = None):
        col = self._resolve_col(df, target=target)
        self._value_col = col
        mg = memory_guard if memory_guard is not None else getattr(df, "_memory_guard", None)

        res = _fit_patch_memory_ad_df(
            df,
            col,
            window_size=self._window_size,
            patch_len=self._patch_len,
            hidden_size=self._hidden_size,
            latent_size=self._latent_size,
            n_memory=self._n_memory,
            n_epochs=self._n_epochs,
            lr=self._lr,
            memory_momentum=self._memory_momentum,
            triplet_margin=self._triplet_margin,
            contamination=self._contamination,
            aggregate=self._aggregate,
            normalization=self._normalization,
            random_state=self._random_state,
            guard=mg,
            batch_size=self._batch_size,
        )
        self._memory_bank = np.asarray(res.memory_bank, dtype=np.float64).copy()
        self._encoder_weights = [
            np.asarray(w, dtype=np.float64).copy() for w in res.encoder_weights
        ]
        self._threshold = float(res.threshold)
        self._fitted_ = True
        return self

    def _score_windows_np(self, windows: np.ndarray) -> np.ndarray:
        assert self._memory_bank is not None and self._encoder_weights is not None
        W1, b1, W2, b2 = self._encoder_weights
        patches = _extract_patches(windows, self._patch_len)
        if self._normalization == "none":
            X_norm = patches
        elif self._normalization == "window":
            X_norm = _znormalize_rows(patches)
        else:
            npw = self._window_size // self._patch_len
            p2 = patches.reshape(len(patches), npw, self._patch_len)
            mu = p2.mean(axis=2, keepdims=True)
            sd = p2.std(axis=2, keepdims=True)
            sd = np.where(sd < 1e-12, 1.0, sd)
            X_norm = ((p2 - mu) / sd).reshape(patches.shape)
        z, _ = _encode(X_norm, W1, b1, W2, b2)
        dists = _sq_dists(z, self._memory_bank)
        return np.asarray(dists.min(axis=1), dtype=np.float64)

    def predict_numpy(self, series: np.ndarray) -> np.ndarray:
        self._ensure_ready_for("predict_numpy")
        x = np.asarray(series, dtype=np.float64).ravel()
        n = len(x)
        w = self._window_size
        if n < w:
            pad = np.pad(x, (w - n, 0), mode="edge")
            wins = pad.reshape(1, w)
            ws = self._score_windows_np(wins)
            return np.full(n, float(ws.item(0)), dtype=np.float64)
        n_w = n - w + 1
        offsets = np.arange(w, dtype=np.int64)
        idx = np.arange(n_w, dtype=np.int64)[:, None] + offsets[None, :]
        ws = self._score_windows_np(x[idx])
        if self._aggregate == "max":
            scores = _map_max(ws, w, n, stride=1)
        else:
            scores = _map_mean(ws, w, n, stride=1)
        return np.asarray(scores, dtype=np.float64)

    def predict(self, df):
        self._ensure_ready_for("predict")
        assert (
            self._value_col is not None
            and self._memory_bank is not None
            and self._encoder_weights is not None
        )
        self._ensure_input_columns([self._value_col], df._columns, operation="predict")

        orig_schema = df._dataset.schema
        assert orig_schema is not None
        out_fields = [orig_schema.field(c) for c in df._columns]
        out_fields.append(pa.field(self._score_col, pa.float64(), nullable=True))
        out_fields.append(pa.field(self._label_col, pa.int64(), nullable=True))
        out_schema = pa.schema(out_fields)

        col = self._value_col
        w = self._window_size
        thr = self._threshold
        agg = self._aggregate
        mg = getattr(df, "_memory_guard", None)

        def _iter_pred():
            offsets = np.arange(w, dtype=np.int64)
            halo = w - 1
            buf_x = np.empty(0, dtype=np.float64)
            pending_batches: list[tuple[pa.RecordBatch, int]] = []
            emitted_prefix = 0

            def _score_segment(seg: np.ndarray) -> np.ndarray:
                n_seg = len(seg)
                if n_seg < w:
                    pad = np.pad(seg, (w - n_seg, 0), mode="edge")
                    ws = self._score_windows_np(pad.reshape(1, w))
                    return np.full(n_seg, float(ws.item(0)), dtype=np.float64)
                n_w = n_seg - w + 1
                idx = np.arange(n_w, dtype=np.int64)[:, None] + offsets[None, :]
                ws = self._score_windows_np(seg[idx])
                if agg == "max":
                    return np.asarray(_map_max(ws, w, n_seg, stride=1), dtype=np.float64)
                return np.asarray(_map_mean(ws, w, n_seg, stride=1), dtype=np.float64)

            for b in df._iter_filtered_batches(batch_size=self._batch_size):
                if mg is not None and hasattr(mg, "check_batch"):
                    mg.check_batch(b, name="pma.predict", extra_factor=2.0)
                x = np.asarray(
                    b.column(col)
                    .cast(pa.float64(), safe=False)
                    .to_numpy(zero_copy_only=False),
                    dtype=np.float64,
                )
                nb = len(x)
                buf_x = np.concatenate([buf_x, x]) if len(buf_x) > 0 else x
                pending_batches.append((b, nb))

                # Emit any pending batch whose right lookahead `halo = w - 1` is complete
                while pending_batches:
                    first_b, first_nb = pending_batches[0]
                    ready_end = emitted_prefix + first_nb
                    if len(buf_x) - ready_end < halo:
                        break
                    sc_all = _score_segment(buf_x[: ready_end + halo])
                    sc_b = sc_all[emitted_prefix:ready_end]
                    lab_b = (sc_b > thr).astype(np.int64)
                    arrays = [first_b.column(c) for c in df._columns]
                    arrays.append(pa.array(sc_b, type=pa.float64()))
                    arrays.append(pa.array(lab_b, type=pa.int64()))
                    yield pa.RecordBatch.from_arrays(arrays, schema=out_schema)
                    pending_batches.pop(0)
                    trim = max(0, ready_end - halo)
                    if trim > 0:
                        buf_x = buf_x[trim:]
                        emitted_prefix = ready_end - trim
                    else:
                        emitted_prefix = ready_end

            if pending_batches:
                sc_all = _score_segment(buf_x)
                cursor = emitted_prefix
                for rem_b, rem_nb in pending_batches:
                    sc_b = sc_all[cursor : cursor + rem_nb]
                    cursor += rem_nb
                    lab_b = (sc_b > thr).astype(np.int64)
                    arrays = [rem_b.column(c) for c in df._columns]
                    arrays.append(pa.array(sc_b, type=pa.float64()))
                    arrays.append(pa.array(lab_b, type=pa.int64()))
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
                    "fit_patch_memory_ad",
                    dc,
                    w=self._window_size,
                    hidden_size=self._hidden_size,
                    latent_size=self._latent_size,
                    n_memory=self._n_memory,
                    n_epochs=self._n_epochs,
                )
            )
        except KeyError:
            d_p = max(1, self._window_size // self._patch_len) * self._patch_len
            w_b = (
                d_p * self._hidden_size
                + self._hidden_size
                + self._hidden_size * self._latent_size
                + self._latent_size
            ) * 8
            return int(w_b + self._n_memory * self._latent_size * 8 + 264)

    def state_bytes(self) -> int:
        if (
            not self._fitted_
            or self._memory_bank is None
            or self._encoder_weights is None
        ):
            return 0
        weights_bytes = sum(int(w.nbytes) for w in self._encoder_weights)
        return int(self._memory_bank.nbytes + weights_bytes + 8 + 256)

    def to_dict(self) -> dict:
        return {
            "value_col": self._value_col,
            "window_size": self._window_size,
            "patch_len": self._patch_len,
            "hidden_size": self._hidden_size,
            "latent_size": self._latent_size,
            "n_memory": self._n_memory,
            "n_epochs": self._n_epochs,
            "lr": self._lr,
            "memory_momentum": self._memory_momentum,
            "triplet_margin": self._triplet_margin,
            "contamination": self._contamination,
            "aggregate": self._aggregate,
            "normalization": self._normalization,
            "random_state": self._random_state,
            "batch_size": self._batch_size,
            "score_col": self._score_col,
            "label_col": self._label_col,
            "threshold": float(self._threshold),
            "memory_bank": (
                self._memory_bank.tolist() if self._memory_bank is not None else None
            ),
            "encoder_weights": (
                [w.tolist() for w in self._encoder_weights]
                if self._encoder_weights is not None
                else None
            ),
            "fitted": bool(self._fitted_),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "PatchMemoryAD":
        obj = cls(
            value_col=d.get("value_col"),
            window_size=d.get("window_size", 50),
            patch_len=d.get("patch_len", 10),
            hidden_size=d.get("hidden_size", 32),
            latent_size=d.get("latent_size", 16),
            n_memory=d.get("n_memory", 100),
            n_epochs=d.get("n_epochs", 10),
            lr=d.get("lr", 0.005),
            memory_momentum=d.get("memory_momentum", 0.1),
            triplet_margin=d.get("triplet_margin", 0.5),
            contamination=d.get("contamination", 0.1),
            aggregate=d.get("aggregate", "max"),
            normalization=d.get("normalization", "none"),
            random_state=d.get("random_state", 42),
            batch_size=d.get("batch_size"),
            score_col=d.get("score_col", "anomaly_score"),
            label_col=d.get("label_col", "anomaly_label"),
        )
        if (
            d.get("fitted")
            and d.get("memory_bank") is not None
            and d.get("encoder_weights") is not None
        ):
            obj._memory_bank = np.asarray(d["memory_bank"], dtype=np.float64)
            obj._encoder_weights = [
                np.asarray(w, dtype=np.float64) for w in d["encoder_weights"]
            ]
            obj._threshold = float(d.get("threshold", 0.0))
            obj._fitted_ = True
        return obj


def _register_patch_memory_ad():
    """Register PatchMemoryAD with Pipeline step registry."""
    try:
        from cadw.pipeline import register_step_type
    except Exception:
        return
    try:
        register_step_type(PatchMemoryAD.__name__, PatchMemoryAD)
    except Exception:
        pass


_register_patch_memory_ad()
