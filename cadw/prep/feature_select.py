"""Feature selection: mutual information, variance, Boruta (D.6.1).

Reference: Kraskov, Stoegbauer, Grassberger, *Estimating Mutual Information*,
Phys. Rev. E 69, 066138, 2004 (MI estimator reference; CADW uses native
histogram MI, not the kNN variant); Kursa, Rudnicki, *Feature Selection
with the Boruta Package*, J. Stat. Softw. 36(11), 2010 (Boruta shadow
features). See DECISION_LOG for algorithm reference.

v0.9.43: sklearn/scipy imports removed. Native histogram MI replaces
kNN MI; ranking preserved (contract "top-k = sklearn"), absolute values
differ (documented in d6_1 notes).

Three selectors share one interface over CadwDataFrame:

  mutual_info       - histogram MI (native numpy); classification and regression.
  variance_threshold- variance filter (constant / quasi-constant drop).
  boruta            - shadow-feature loop on the in-tree GBDT importance;
                      keeps only features that beat all shadows.

All selectors stream the dataframe once into a bounded numpy matrix
(O(n*d)) and then run entirely on numpy; there is no extra state.
"""
from __future__ import annotations

from cadw.ml._common import _stack_numeric as _stack_numeric_safe

from typing import Optional, Sequence

import numpy as np
import pyarrow as pa
import sys as _sys

from cadw.core.memory_guard import MemoryGuard
from cadw.core.spill import SpillDir
from cadw.ml._logging import log_fit
from cadw.dataset import Dataset
from cadw.steps.base import StatefulTransformer



def _collect(df, cols, y_col, mg, name, max_rows=None):
    Xs, ys = [], []
    n = 0
    cap = max_rows
    for b in df._iter_filtered_batches():
        if cap is not None and n >= cap:
            break
        if cap is not None:
            take = min(b.num_rows, cap - n)
        else:
            take = b.num_rows
        if take < b.num_rows:
            b = b.slice(0, take)
        mg.check_batch(b, name=name, extra_factor=3.0)
        # v0.9.90-S3 (G2): pre-check BEFORE append.
        n += b.num_rows
        mg.check_state(n * (len(cols) * 8 + 8), name=name + ".state")
        Xs.append(_stack_numeric_safe(b, cols))
        ys.append(b.column(y_col).cast(pa.float64(), safe=False)
                  .to_numpy(zero_copy_only=False))
    if n == 0:
        raise ValueError("feature_select: empty input")
    return np.vstack(Xs), np.concatenate(ys)



# ============================================================================
# v0.9.170 (S2b): OOC collect via SpillDir memmap + chunked selectors.
# Replaces AP2 `_collect` (Xs.append + np.vstack) for variance / mutual_info.
# Boruta still uses AP2 `_collect` (needs hstack(X|shadows); v0.9.172+).
# ============================================================================

_COLLECT_CHUNK = 50_000  # rows per MI / variance pass


def _collect_mm(df, cols, y_col, mg, name):
    """Stream df -> X_mm (n, d) + y_mm (n,) on disk via SpillDir.

    Returns (X_mm, y_mm, n, sdir). Caller MUST `del X_mm, y_mm; sdir.__exit__`.
    Peak: O(batch * (d + 1)) — truly OOC in n.
    Null check: per batch (before memmap write). Guard: check_batch per batch.
    """
    n = df.count()
    if n == 0:
        raise ValueError("feature_select: empty input")
    sdir = SpillDir(guard=mg, name=f"{name}_collect")
    sdir.__enter__()
    try:
        X_mm = np.memmap(sdir.path("X.bin"), dtype=np.float64,
                          mode="w+", shape=(n, len(cols)))
        y_mm = np.memmap(sdir.path("y.bin"), dtype=np.float64,
                          mode="w+", shape=(n,))
        idx = 0
        for b in df._iter_filtered_batches():
            mg.check_batch(b, name=name, extra_factor=3.0)
            X_b = _stack_numeric_safe(b, cols)
            y_b = (b.column(y_col).cast(pa.float64(), safe=False)
                   .to_numpy(zero_copy_only=False).astype(np.float64, copy=False))
            b_n = X_b.shape[0]
            if np.isnan(X_b).any() or np.isnan(y_b).any():
                raise ValueError("feature_select: nulls in features or target")
            X_mm[idx:idx + b_n] = X_b
            y_mm[idx:idx + b_n] = y_b
            idx += b_n
            del X_b, y_b
        X_mm.flush()
        y_mm.flush()
        return X_mm, y_mm, n, sdir
    except BaseException:
        sdir.__exit__(None, None, None)
        raise


def _variance_selector_chunked(X_mm, threshold, mg):
    """Chunked 2-pass variance (sum + sum_sq). Peak O(chunk * d)."""
    n, d = X_mm.shape
    s1 = np.zeros(d, dtype=np.float64)
    s2 = np.zeros(d, dtype=np.float64)
    for i in range(0, n, _COLLECT_CHUNK):
        end = min(i + _COLLECT_CHUNK, n)
        block = np.asarray(X_mm[i:end])
        s1 += block.sum(axis=0)
        s2 += (block * block).sum(axis=0)
    mean = s1 / n
    var = s2 / n - mean * mean
    var = np.maximum(var, 0.0)
    sel = [j for j in range(d) if var[j] > threshold]
    return var, sel


def _prepare_y_setup(y_mm, n, n_bins):
    """Scan y in chunks: discrete (unique) or continuous (quantile edges)."""
    uniq_acc = np.empty(0, dtype=np.float64)
    for i in range(0, n, _COLLECT_CHUNK):
        end = min(i + _COLLECT_CHUNK, n)
        y_blk = np.asarray(y_mm[i:end])
        uniq_acc = np.union1d(uniq_acc, np.unique(y_blk))
        if len(uniq_acc) > n_bins:
            break
    if len(uniq_acc) <= n_bins:
        return ("discrete", uniq_acc)
    # Continuous: strided sample
    stride = max(1, n // 5000)
    y_sample = np.asarray(y_mm[::stride])
    y_edges = np.unique(np.quantile(y_sample, np.linspace(0, 1, n_bins + 1)))
    return ("continuous", y_edges)


def _histogram_mi_chunked(X_mm, y_mm, n, j, *, y_setup, n_bins, mg):
    """Chunked 2-pass histogram MI for one column j. Peak O(chunk * 16)."""
    # Pass 1: x_edges from strided sample
    stride = max(1, n // 5000)
    x_sample = np.asarray(X_mm[::stride, j])
    x_edges = np.unique(np.quantile(x_sample, np.linspace(0, 1, n_bins + 1)))
    if len(x_edges) < 2:
        return 0.0
    nx = len(x_edges) - 1
    x_cut = x_edges[1:-1]

    kind, payload = y_setup
    if kind == "discrete":
        y_unique = payload
        ny = max(len(y_unique), 1)
    else:
        y_edges = payload
        ny = max(len(y_edges) - 1, 1)

    joint = np.zeros((nx, ny), dtype=np.float64)
    for i in range(0, n, _COLLECT_CHUNK):
        end = min(i + _COLLECT_CHUNK, n)
        x_blk = np.asarray(X_mm[i:end, j])
        y_blk = np.asarray(y_mm[i:end])
        x_idx = np.digitize(x_blk, x_cut)
        if kind == "discrete":
            y_idx = np.searchsorted(y_unique, y_blk)
            y_idx = np.clip(y_idx, 0, ny - 1)
        else:
            y_idx = np.digitize(y_blk, y_edges[1:-1])
        np.add.at(joint, (x_idx, y_idx), 1.0)
    total = joint.sum()
    if total == 0:
        return 0.0
    joint /= total
    px = joint.sum(axis=1, keepdims=True)
    py = joint.sum(axis=0, keepdims=True)
    outer = px @ py
    nz = joint > 0
    mi = float(np.sum(joint[nz] * np.log(joint[nz] / outer[nz])))
    return max(mi, 0.0)


def _mi_all_columns_chunked(X_mm, y_mm, n, mg, n_bins=None):
    """Chunked MI for all columns. Peak O(chunk * d + n_bins^2)."""
    if n_bins is None:
        n_bins = max(5, min(50, int(n ** (1.0 / 3.0))))
    y_setup = _prepare_y_setup(y_mm, n, n_bins)
    kind, payload = y_setup
    if kind == "continuous" and len(payload) < 2:
        return np.zeros(X_mm.shape[1], dtype=np.float64)
    if kind == "discrete" and len(payload) < 1:
        return np.zeros(X_mm.shape[1], dtype=np.float64)
    d = X_mm.shape[1]
    scores = np.zeros(d, dtype=np.float64)
    for j in range(d):
        mg.check_state(
            _COLLECT_CHUNK * 16 + 4096,
            name=f"feature_select.mi_col_{j}",
        )
        scores[j] = _histogram_mi_chunked(
            X_mm, y_mm, n, j, y_setup=y_setup, n_bins=n_bins, mg=mg,
        )
    return scores


def _entropy_from_counts(counts):
    p = counts[counts > 0].astype(np.float64) / counts.sum()
    return float(-np.sum(p * np.log(p)))


def _histogram_mi(x, y, n_bins=None, mg=None):
    """Histogram-based MI estimate in nats (native numpy, v0.9.43).

    Replaces the v0.9.40 kNN MI estimator. That estimator was a hidden
    runtime dependency: sklearn/scipy imported lazily inside the function,
    but on the DEFAULT `method='mutual_info'` path, so any user without
    dev extras got ImportError.

    Trade-off vs kNN MI: ranking (informative > noise) preserved
    (contract spec: "top-k = sklearn"); absolute values differ (histogram
    underestimates continuous-continuous MI at finite n); 10-100x faster;
    O(n_bins^2) joint histogram + O(n) workspace.

    Adaptive bins: n^(1/3), capped 5..50. x: quantile bins. y: treated
    as discrete if unique count <= n_bins, else quantile-binned.
    """
    x = np.asarray(x, dtype=np.float64).ravel()
    n = x.shape[0]
    if n < 8:
        return 0.0
    if n_bins is None:
        n_bins = max(5, min(50, int(n ** (1.0 / 3.0))))
    if mg is not None:
        # np.quantile uses partition() with O(n) workspace; joint histogram
        # is O(n_bins^2). _collect upstream already guards the X matrix,
        # but this explicit check_state makes the per-column cost honest
        # (AST guard v0.9.43 requires a marker before np.quantile).
        mg.check_state(
            int(16 * n + 16 * n_bins * n_bins + 1024),
            name="histogram_mi",
        )

    y_arr = np.asarray(y).ravel()
    y_unique = np.unique(y_arr)
    is_discrete_y = len(y_unique) <= n_bins

    x_edges = np.unique(np.quantile(x, np.linspace(0, 1, n_bins + 1)))
    if len(x_edges) < 2:
        return 0.0
    x_idx = np.digitize(x, x_edges[1:-1])

    if is_discrete_y:
        y_idx = np.searchsorted(y_unique, y_arr)
        ny = len(y_unique)
    else:
        y_f = y_arr.astype(np.float64)
        y_edges = np.unique(np.quantile(y_f, np.linspace(0, 1, n_bins + 1)))
        if len(y_edges) < 2:
            return 0.0
        y_idx = np.digitize(y_f, y_edges[1:-1])
        ny = len(y_edges) - 1

    nx = len(x_edges) - 1
    joint = np.zeros((nx, ny), dtype=np.float64)
    np.add.at(joint, (x_idx, y_idx), 1.0)
    joint /= joint.sum()
    px = joint.sum(axis=1, keepdims=True)
    py = joint.sum(axis=0, keepdims=True)
    outer = px @ py
    nz = joint > 0
    mi = float(np.sum(joint[nz] * np.log(joint[nz] / outer[nz])))
    return max(mi, 0.0)


def _mutual_info_native(x, y, k=3, task="classification", mg=None):
    """Histogram MI. `k` and `task` accepted for API compat (unused)."""
    return _histogram_mi(x, y, mg=mg)


class FeatureSelectorModel:
    """Fitted feature selector: scores, ranking, kept subset."""

    def __init__(self, method, feature_cols, scores, selected, params):
        self.method_ = method
        self.feature_cols_ = list(feature_cols)
        self.scores_ = np.asarray(scores, dtype=np.float64)
        self.selected_ = list(selected)
        self.params_ = dict(params)
        self.fitted_ = True

    def state_nbytes(self):
        return int(self.scores_.nbytes + 512)

    def to_dict(self):
        return {"method": self.method_, "feature_cols": self.feature_cols_,
                "scores": self.scores_.tolist(),
                "selected": self.selected_, "params": self.params_}

    def transform(self, df, memory_guard=None):
        """Return a CadwDataFrame restricted to the selected columns."""
        mg = memory_guard or df._memory_guard
        parts = []
        for b in df._iter_filtered_batches():
            mg.check_batch(b, name="feature_select.transform", extra_factor=3.0)
            parts.append(b.select(self.selected_))
        if not parts:
            return df
        from cadw import CadwDataFrame
        return CadwDataFrame.from_table(pa.Table.from_batches(parts))


def _variance_selector(X, threshold):
    v = X.var(axis=0)
    return v, [i for i, val in enumerate(v) if val > threshold]


def _boruta_selector(X, y, rng, n_estimators, max_iter):
    """Boruta: compare each feature GBDT split-count importance to shadows."""
    from cadw.ml.gbdt import fit_gbdt_classifier
    from cadw import CadwDataFrame
    n, d = X.shape
    kept = np.ones(d, dtype=bool)
    for _ in range(int(max_iter)):
        shadows = np.column_stack([rng.permutation(X[:, j]) for j in range(d)])
        Xa = np.hstack([X, shadows])
        cols = [f"__f{j}" for j in range(Xa.shape[1])]
        d_ = {c: pa.array(Xa[:, j]) for j, c in enumerate(cols)}
        d_["__y"] = pa.array(y, type=pa.float64())  # type: ignore[call-overload,arg-type]
        sub = CadwDataFrame.from_table(pa.table(d_))
        m = fit_gbdt_classifier(sub, cols, "__y", n_estimators=n_estimators,
                                max_depth=3)
        imp = np.zeros(Xa.shape[1], dtype=np.float64)
        for tree in getattr(m, "trees_", []):
            structure = tree.get("structure") or {}
            for nid, spec in structure.items():
                if spec is None:
                    continue
                j = int(spec[0])
                if 0 <= j < Xa.shape[1]:
                    imp[j] += 1.0
        real = imp[:d]
        shadow = imp[d:]
        best_shadow = float(shadow.max()) if shadow.size else 0.0
        for j in range(d):
            if kept[j] and real[j] <= best_shadow:
                kept[j] = False
    return np.arange(d), kept.astype(bool)

from cadw.ml._common import _state_bytes_recursive


class FeatureSelector(StatefulTransformer):
    """Feature selection transformer step (mutual_info / variance / boruta) (Pattern A — inline).

    - fit(df, target=None) -> self: runs OOC memmap histogram MI, variance
      thresholding, or Boruta shadow-feature selection over `X_cols` against
      `y_col` (or `target`), storing `scores_` and `selected_`.
    - transform(df) -> CadwDataFrame: streams batches out-of-core keeping
      `selected_` features (plus any non-feature columns such as target).
    - to_dict() / from_dict(d) — JSON-compatible state serialization.
    """
    cadw_function = "fit_feature_select"

    __slots__ = (
        "_X_cols",
        "_y_col",
        "_method",
        "_task",
        "_variance_threshold",
        "_top_k",
        "_max_iter",
        "_n_estimators",
        "_seed",
        "_max_samples",
        "_batch_size",
        "_scores",
        "_selected",
    )

    def __init__(
        self,
        X_cols: Optional[Sequence[str]] = None,
        y_col: Optional[str] = None,
        *,
        method: str = "mutual_info",
        task: str = "classification",
        variance_threshold: float = 0.0,
        top_k: Optional[int] = None,
        max_iter: int = 20,
        n_estimators: int = 50,
        seed: int = 0,
        max_samples: Optional[int] = None,
        batch_size: Optional[int] = None,
    ) -> None:
        if method not in ("mutual_info", "variance", "boruta"):
            raise ValueError(
                f"FeatureSelector: method must be 'mutual_info', 'variance' or 'boruta'; got {method!r}"
            )
        if task not in ("classification", "regression"):
            raise ValueError(
                f"FeatureSelector: task must be 'classification' or 'regression'; got {task!r}"
            )
        if isinstance(X_cols, str):
            X_cols = [X_cols]
        self._X_cols: Optional[list[str]] = (
            list(X_cols) if X_cols is not None else None
        )
        self._y_col: Optional[str] = y_col
        self._method = str(method)
        self._task = str(task)
        self._variance_threshold = float(variance_threshold)
        self._top_k: Optional[int] = int(top_k) if top_k is not None else None
        self._max_iter = int(max_iter)
        self._n_estimators = int(n_estimators)
        self._seed = int(seed)
        self._max_samples: Optional[int] = (
            int(max_samples) if max_samples is not None else None
        )
        self._batch_size = batch_size

        self._scores: Optional[np.ndarray] = None
        self._selected: list[str] = []

    @property
    def scores_(self) -> Optional[np.ndarray]:
        return self._scores

    @property
    def selected_(self) -> list[str]:
        return list(self._selected)

    @property
    def feature_cols_(self) -> list[str]:
        return list(self._X_cols) if self._X_cols is not None else []

    def _resolve_cols(self, df, target=None) -> tuple[list[str], str]:
        y_c = self._y_col if self._y_col is not None else target
        if y_c is None:
            raise ValueError("FeatureSelector: y_col (or target) is required")
        if self._X_cols is not None:
            cols = list(self._X_cols)
        else:
            cols = []
            for c in df._columns:
                if c == y_c:
                    continue
                t = df._dataset.schema.field(c).type
                if pa.types.is_integer(t) or pa.types.is_floating(t):
                    cols.append(c)
        if not cols:
            raise ValueError("FeatureSelector: X_cols must be non-empty")
        for c in cols + [y_c]:
            if c not in df._columns:
                raise KeyError(
                    f"FeatureSelector: column {c!r} not in {df._columns}"
                )
        return cols, y_c

    def fit(self, df, target=None, *, memory_guard: Optional[MemoryGuard] = None):
        cols, y_c = self._resolve_cols(df, target=target)
        self._X_cols = cols
        self._y_col = y_c

        mg = memory_guard if memory_guard is not None else getattr(df, "_memory_guard", None)
        if mg is None:
            mg = MemoryGuard(max_memory_mb=512)

        if self._method == "boruta":
            n_total = df.count()
            cap = int(self._max_samples) if self._max_samples is not None else 20000
            if self._max_samples is None and n_total > cap:
                import warnings
                warnings.warn(
                    f"FeatureSelector (boruta): subsampling to {cap} rows "
                    f"(n={n_total}). Pass max_samples=N to override.",
                    stacklevel=2,
                )
            X, y = _collect(df, cols, y_c, mg, "feature_select.boruta", max_rows=cap)
            if np.isnan(X).any() or np.isnan(y).any():
                raise ValueError("feature_select: nulls in features or target")
            rng = np.random.RandomState(self._seed)
            _, kept = _boruta_selector(
                X, y, rng, self._n_estimators, self._max_iter
            )
            scores = kept.astype(np.float64)
            sel = [j for j in range(X.shape[1]) if kept[j]]
        else:
            X_mm, y_mm, n, sdir = _collect_mm(
                df, cols, y_c, mg, "feature_select.pass1"
            )
            try:
                if self._method == "variance":
                    scores, sel = _variance_selector_chunked(
                        X_mm, self._variance_threshold, mg
                    )
                else:
                    scores = _mi_all_columns_chunked(X_mm, y_mm, n, mg)
                    sel = list(np.argsort(-scores))
            finally:
                del X_mm, y_mm
                sdir.__exit__(None, None, None)

        selected = [cols[j] for j in sel]
        if self._top_k is not None:
            selected = selected[:max(0, self._top_k)]

        self._scores = np.asarray(scores, dtype=np.float64)
        self._selected = selected
        self._fitted_ = True

        try:
            log_fit("feature_select", state_bytes=self.state_bytes())
        except Exception:
            pass
        mg.check_state(self.state_bytes(), name="feature_select.model")
        return self

    def transform(self, df):
        assert self._X_cols is not None
        self._ensure_ready_for("transform")
        assert self._X_cols is not None
        self._ensure_input_columns(
            self._selected, df._columns, operation="transform"
        )
        feat_set = set(self._X_cols or ())
        keep_cols = []
        selected_inserted = False
        for c in df._columns:
            if c in feat_set:
                if not selected_inserted:
                    keep_cols.extend(self._selected)
                    selected_inserted = True
            else:
                keep_cols.append(c)
        if not selected_inserted:
            keep_cols.extend(self._selected)

        orig_schema = df._dataset.schema
        assert orig_schema is not None
        out_schema = pa.schema([orig_schema.field(c) for c in keep_cols])
        mg = getattr(df, "_memory_guard", None)

        def _iter_out():
            for b in df._iter_filtered_batches(batch_size=self._batch_size):
                if mg is not None and hasattr(mg, "check_batch"):
                    mg.check_batch(
                        b, name="feature_select.transform", extra_factor=3.0
                    )
                yield b.select(keep_cols)

        new_ds = Dataset.from_batches(
            out_schema, _iter_out(), df._new_dataset_dir()
        )
        return df.__class__(
            new_ds,
            memory_guard=df._memory_guard,
            spill_dir=df._spill_dir,
        )

    def estimate_state_bytes(self, dc) -> int:
        from cadw.core.yaml_formula_model import estimate_card_state_bytes

        d = len(self._X_cols) if self._X_cols is not None else max(1, len(dc.schema) - 1)
        return int(
            estimate_card_state_bytes(
                "fit_feature_select",
                dc,
                d_override=d,
                n_estimators=self._n_estimators,
            )
        )

    def state_bytes(self) -> int:
        if not self._fitted_ or self._scores is None:
            return 0
        cols_b = sum(len(c) + 56 for c in (self._X_cols or ())) + 64
        sel_b = sum(len(c) + 56 for c in self._selected) + 64
        return int(cols_b + sel_b + self._scores.nbytes + 64)

    def to_dict(self) -> dict:
        return {
            "X_cols": self._X_cols,
            "y_col": self._y_col,
            "method": self._method,
            "task": self._task,
            "variance_threshold": self._variance_threshold,
            "top_k": self._top_k,
            "max_iter": self._max_iter,
            "n_estimators": self._n_estimators,
            "seed": self._seed,
            "max_samples": self._max_samples,
            "batch_size": self._batch_size,
            "scores": (
                self._scores.tolist() if self._scores is not None else None
            ),
            "selected": list(self._selected),
            "fitted": bool(self._fitted_),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "FeatureSelector":
        obj = cls(
            X_cols=d.get("X_cols"),
            y_col=d.get("y_col"),
            method=d.get("method", "mutual_info"),
            task=d.get("task", "classification"),
            variance_threshold=d.get("variance_threshold", 0.0),
            top_k=d.get("top_k"),
            max_iter=d.get("max_iter", 20),
            n_estimators=d.get("n_estimators", 50),
            seed=d.get("seed", 0),
            max_samples=d.get("max_samples"),
            batch_size=d.get("batch_size"),
        )
        if d.get("fitted") and d.get("scores") is not None:
            obj._scores = np.asarray(d["scores"], dtype=np.float64)
            obj._selected = list(d.get("selected", []))
            obj._fitted_ = True
        return obj


def fit_feature_select(df, X_cols, y_col, *, method="mutual_info",
                        task="classification", variance_threshold=0.0,
                        max_iter=20, n_estimators=50, seed=0,
                        max_samples: int | None = None,
                        memory_guard: Optional[MemoryGuard] = None):
    """Fit a feature selector: 'mutual_info', 'variance', or 'boruta'.

    Compatibility wrapper around FeatureSelector step.
    """
    step = FeatureSelector(
        X_cols=X_cols,
        y_col=y_col,
        method=method,
        task=task,
        variance_threshold=variance_threshold,
        max_iter=max_iter,
        n_estimators=n_estimators,
        seed=seed,
        max_samples=max_samples,
    )
    step.fit(df, memory_guard=memory_guard)
    return FeatureSelectorModel(
        method,
        step.feature_cols_,
        step.scores_,
        step.selected_,
        {
            "task": task,
            "variance_threshold": variance_threshold,
            "max_iter": max_iter,
            "n_estimators": n_estimators,
            "seed": seed,
        },
    )


def _register_feature_select():
    """Register FeatureSelector with Pipeline step registry."""
    try:
        from cadw.pipeline import register_step_type
    except Exception:
        return
    try:
        register_step_type(FeatureSelector.__name__, FeatureSelector)
    except Exception:
        pass


_register_feature_select()

from typing import Any, Optional, Sequence

class SelectKBest(StatefulTransformer):
    """Streaming O(d)-RAM univariate statistical feature selector (f_regression, f_classif, chi2)."""

    is_barrier = True
    _streamable = False
    cadw_function = "SelectKBest"

    def __init__(
        self,
        feature_cols: Optional[Sequence[str]] = None,
        *,
        y_col: str = "target",
        score_func: str = "f_regression",
        k: int = 10,
        percentile: Optional[float] = None,
    ) -> None:
        if score_func not in ("f_regression", "f_classif", "chi2"):
            raise ValueError(f"SelectKBest: score_func must be 'f_regression', 'f_classif', or 'chi2'; got {score_func!r}")
        if int(k) < 1:
            raise ValueError(f"SelectKBest: k must be >= 1; got {k}")
        if percentile is not None and not (0.0 < float(percentile) <= 100.0):
            raise ValueError(f"SelectKBest: percentile must be in (0, 100]; got {percentile}")
        self.feature_cols: Optional[list[str]] = list(feature_cols) if feature_cols is not None else None
        self.y_col = str(y_col)
        self.score_func = str(score_func)
        self.k = int(k)
        self.percentile = float(percentile) if percentile is not None else None
        self.scores_: dict[str, float] = {}
        self.selected_features_: list[str] = []

    def _resolve_features(self, df) -> list[str]:
        if self.feature_cols is not None:
            for c in self.feature_cols:
                if c not in df.columns:
                    raise KeyError(f"SelectKBest: unknown feature {c!r}")
            return list(self.feature_cols)
        schema = df._dataset.schema
        assert schema is not None
        return [
            c for c in df.columns
            if c != self.y_col and (pa.types.is_integer(schema.field(c).type) or pa.types.is_floating(schema.field(c).type))
        ]

    def fit(self, df, target=None, *, memory_guard: Optional[MemoryGuard] = None):
        mg = memory_guard if memory_guard is not None else getattr(df, "_memory_guard", None) or MemoryGuard(max_memory_mb=64)
        if isinstance(target, str) and target:
            self.y_col = target
        if self.y_col not in df.columns:
            raise KeyError(f"SelectKBest: target column {self.y_col!r} not found")
        cols = self._resolve_features(df)
        self.feature_cols = cols
        d = len(cols)
        mg.check_state(256 + d * 64, name="select_k_best.state")

        if self.score_func == "f_regression":
            n_tot = 0.0
            sx = np.zeros(d, dtype=np.float64)
            sxx = np.zeros(d, dtype=np.float64)
            sy = 0.0
            syy = 0.0
            sxy = np.zeros(d, dtype=np.float64)
            for b in df.select([*cols, self.y_col])._iter_filtered_batches():
                if b.num_rows == 0:
                    continue
                mg.check_batch(b, name="select_k_best.batch", extra_factor=1.5)
                y_arr = b.column(self.y_col).to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
                X_mat = np.column_stack([b.column(c).to_numpy(zero_copy_only=False).astype(np.float64, copy=False) for c in cols])
                valid = ~np.isnan(y_arr) & ~np.any(np.isnan(X_mat), axis=1)
                if not np.any(valid):
                    continue
                Xv = X_mat[valid]
                yv = y_arr[valid]
                n_tot += float(len(yv))
                sx += np.sum(Xv, axis=0)
                sxx += np.sum(Xv * Xv, axis=0)
                sy += float(np.sum(yv))
                syy += float(np.sum(yv * yv))
                sxy += Xv.T @ yv
            if n_tot > 2.0:
                cov = sxy - (sx * sy) / n_tot
                var_x = np.maximum(sxx - (sx * sx) / n_tot, 1e-18)
                var_y = max(syy - (sy * sy) / n_tot, 1e-18)
                r2 = np.clip((cov * cov) / (var_x * var_y), 0.0, 1.0 - 1e-12)
                f_vals = (r2 / (1.0 - r2)) * (n_tot - 2.0)
            else:
                f_vals = np.zeros(d, dtype=np.float64)
        else:
            cls_n: dict[Any, float] = {}
            cls_sx: dict[Any, np.ndarray] = {}
            cls_sxx: dict[Any, np.ndarray] = {}
            for b in df.select([*cols, self.y_col])._iter_filtered_batches():
                if b.num_rows == 0:
                    continue
                mg.check_batch(b, name="select_k_best.batch", extra_factor=1.5)
                ys = b.column(self.y_col).to_pylist()
                X_mat = np.column_stack([b.column(c).to_numpy(zero_copy_only=False).astype(np.float64, copy=False) for c in cols])
                if self.score_func == "chi2" and np.any(X_mat < 0.0):
                    raise ValueError("SelectKBest(score_func='chi2'): input features must be non-negative")
                for row_i, lbl in enumerate(ys):
                    row_x = X_mat[row_i]
                    if lbl is None or np.any(np.isnan(row_x)):
                        continue
                    cls_n[lbl] = cls_n.get(lbl, 0.0) + 1.0
                    if lbl not in cls_sx:
                        cls_sx[lbl] = row_x.copy()
                        cls_sxx[lbl] = row_x * row_x
                    else:
                        cls_sx[lbl] += row_x
                        cls_sxx[lbl] += row_x * row_x
            n_tot = sum(cls_n.values())
            k_cls = len(cls_n)
            if self.score_func == "chi2":
                tot_sx = sum(cls_sx.values(), np.zeros(d, dtype=np.float64))
                chi2_vals = np.zeros(d, dtype=np.float64)
                for lbl, cnt_c in cls_n.items():
                    expected = tot_sx * (cnt_c / max(n_tot, 1.0))
                    chi2_vals += ((cls_sx[lbl] - expected) ** 2) / np.maximum(expected, 1e-18)
                f_vals = chi2_vals
            else:
                if n_tot > k_cls and k_cls >= 2:
                    tot_sx = sum(cls_sx.values(), np.zeros(d, dtype=np.float64))
                    grand_mean = tot_sx / n_tot
                    ss_between = np.zeros(d, dtype=np.float64)
                    ss_within = np.zeros(d, dtype=np.float64)
                    for lbl, cnt_c in cls_n.items():
                        mean_c = cls_sx[lbl] / cnt_c
                        ss_between += cnt_c * ((mean_c - grand_mean) ** 2)
                        ss_within += np.maximum(cls_sxx[lbl] - cnt_c * (mean_c ** 2), 0.0)
                    ms_b = ss_between / max(k_cls - 1, 1)
                    ms_w = np.maximum(ss_within / max(n_tot - k_cls, 1.0), 1e-18)
                    f_vals = ms_b / ms_w
                else:
                    f_vals = np.zeros(d, dtype=np.float64)

        self.scores_ = {c: float(f_vals[i]) for i, c in enumerate(cols)}
        n_keep = max(1, int(np.ceil(d * (self.percentile / 100.0)))) if self.percentile is not None else min(self.k, d)
        ranked = sorted(cols, key=lambda c: self.scores_[c], reverse=True)
        keep_set = set(ranked[:n_keep])
        self.selected_features_ = [c for c in cols if c in keep_set]
        self._fitted_ = True
        return self

    def _out_schema(self, schema: pa.Schema) -> pa.Schema:
        drop_set = set(self.feature_cols or []) - set(self.selected_features_)
        return pa.schema([pa.field(f.name, f.type, nullable=True) for f in schema if f.name not in drop_set])

    def transform_batches(self, batches, schema: pa.Schema):
        if not getattr(self, "_fitted_", False):
            raise RuntimeError("SelectKBest: call fit() before transform()")
        out_schema = self._out_schema(schema)
        for b in batches:
            yield pa.RecordBatch.from_arrays([b.column(f.name) for f in out_schema], schema=out_schema)

    def transform(self, df):
        from cadw import CadwDataFrame
        mg = getattr(df, "_memory_guard", None) or MemoryGuard(max_memory_mb=64)
        out_schema = self._out_schema(df._dataset.schema)
        ds = Dataset.from_batches(out_schema, self.transform_batches(df._iter_filtered_batches(), df._dataset.schema), df._new_dataset_dir())
        return CadwDataFrame(ds, memory_guard=mg, spill_dir=getattr(df, "_spill_dir", None))

    def state_bytes(self) -> int:
        return 256 + len(self.scores_) * 64 if self.scores_ else 0

    def estimate_state_bytes(self, dc=None) -> int:
        d = len(self.feature_cols) if self.feature_cols else (len(getattr(dc, "columns", ())) or 8)
        return 256 + d * 64

    def to_dict(self) -> dict[str, Any]:
        return {
            "feature_cols": list(self.feature_cols) if self.feature_cols is not None else None,
            "y_col": self.y_col, "score_func": self.score_func, "k": self.k,
            "percentile": self.percentile, "scores": dict(self.scores_),
            "selected_features": list(self.selected_features_), "fitted": bool(getattr(self, "_fitted_", False)),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "SelectKBest":
        if "state" in d and isinstance(d["state"], dict):
            d = {**d, **d["state"]}
        obj = cls(
            feature_cols=d.get("feature_cols"), y_col=d.get("y_col", "target"),
            score_func=d.get("score_func", "f_regression"), k=int(d.get("k", 10)),
            percentile=d.get("percentile"),
        )
        obj.scores_ = {k: float(v) for k, v in d.get("scores", {}).items()}
        obj.selected_features_ = list(d.get("selected_features", []))
        obj._fitted_ = bool(d.get("fitted", False))
        return obj

class CorrelationFilter(StatefulTransformer):
    """Streaming O(d^2)-RAM collinearity filter removing redundant features with |r_ij| > threshold."""

    is_barrier = True
    _streamable = False
    cadw_function = "CorrelationFilter"

    def __init__(self, feature_cols: Optional[Sequence[str]] = None, *, threshold: float = 0.95) -> None:
        if not (0.0 < float(threshold) <= 1.0):
            raise ValueError(f"CorrelationFilter: threshold must be in (0, 1]; got {threshold}")
        self.feature_cols: Optional[list[str]] = list(feature_cols) if feature_cols is not None else None
        self.threshold = float(threshold)
        self.dropped_features_: list[str] = []
        self.selected_features_: list[str] = []

    def fit(self, df, target=None, *, memory_guard: Optional[MemoryGuard] = None):
        mg = memory_guard if memory_guard is not None else getattr(df, "_memory_guard", None) or MemoryGuard(max_memory_mb=64)
        schema = df._dataset.schema
        assert schema is not None
        cols = list(self.feature_cols) if self.feature_cols is not None else [
            c for c in df.columns if pa.types.is_integer(schema.field(c).type) or pa.types.is_floating(schema.field(c).type)
        ]
        self.feature_cols = cols
        d = len(cols)
        mg.check_state(256 + d * d * 8 + d * 16, name="correlation_filter.state")

        n_tot = 0.0
        sx = np.zeros(d, dtype=np.float64)
        xtx = np.zeros((d, d), dtype=np.float64)
        for b in df.select(cols)._iter_filtered_batches():
            if b.num_rows == 0:
                continue
            mg.check_batch(b, name="correlation_filter.batch", extra_factor=1.5)
            X_mat = np.column_stack([b.column(c).to_numpy(zero_copy_only=False).astype(np.float64, copy=False) for c in cols])
            valid = ~np.any(np.isnan(X_mat), axis=1)
            if not np.any(valid):
                continue
            Xv = X_mat[valid]
            n_tot += float(Xv.shape[0])
            sx += np.sum(Xv, axis=0)
            xtx += Xv.T @ Xv

        if n_tot > 1.0:
            cov = xtx - np.outer(sx, sx) / n_tot
            std = np.sqrt(np.maximum(np.diag(cov), 1e-18))
            corr = np.abs(cov / np.outer(std, std))
        else:
            corr = np.eye(d, dtype=np.float64)

        drop_idx: set[int] = set()
        for i in range(d):
            if i in drop_idx:
                continue
            for j in range(i + 1, d):
                if j not in drop_idx and corr[i, j] > self.threshold:
                    drop_idx.add(j)

        self.dropped_features_ = [cols[i] for i in sorted(drop_idx)]
        self.selected_features_ = [cols[i] for i in range(d) if i not in drop_idx]
        self._fitted_ = True
        return self

    def transform_batches(self, batches, schema: pa.Schema):
        if not getattr(self, "_fitted_", False):
            raise RuntimeError("CorrelationFilter: call fit() before transform()")
        drop_set = set(self.dropped_features_)
        out_schema = pa.schema([pa.field(f.name, f.type, nullable=True) for f in schema if f.name not in drop_set])
        for b in batches:
            yield pa.RecordBatch.from_arrays([b.column(f.name) for f in out_schema], schema=out_schema)

    def transform(self, df):
        from cadw import CadwDataFrame
        mg = getattr(df, "_memory_guard", None) or MemoryGuard(max_memory_mb=64)
        drop_set = set(self.dropped_features_)
        out_schema = pa.schema([pa.field(f.name, f.type, nullable=True) for f in df._dataset.schema if f.name not in drop_set])
        ds = Dataset.from_batches(out_schema, self.transform_batches(df._iter_filtered_batches(), df._dataset.schema), df._new_dataset_dir())
        return CadwDataFrame(ds, memory_guard=mg, spill_dir=getattr(df, "_spill_dir", None))

    def state_bytes(self) -> int:
        return 256 + len(self.selected_features_) * 32 if getattr(self, "_fitted_", False) else 0

    def estimate_state_bytes(self, dc=None) -> int:
        d = len(self.feature_cols) if self.feature_cols else (len(getattr(dc, "columns", ())) or 8)
        return 256 + d * d * 8 + d * 16

    def to_dict(self) -> dict[str, Any]:
        return {
            "feature_cols": list(self.feature_cols) if self.feature_cols is not None else None,
            "threshold": self.threshold, "dropped_features": list(self.dropped_features_),
            "selected_features": list(self.selected_features_), "fitted": bool(getattr(self, "_fitted_", False)),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "CorrelationFilter":
        if "state" in d and isinstance(d["state"], dict):
            d = {**d, **d["state"]}
        obj = cls(feature_cols=d.get("feature_cols"), threshold=float(d.get("threshold", 0.95)))
        obj.dropped_features_ = list(d.get("dropped_features", []))
        obj.selected_features_ = list(d.get("selected_features", []))
        obj._fitted_ = bool(d.get("fitted", False))
        return obj

class SelectFromModel(StatefulTransformer):
    """Meta-transformer selecting features based on estimator feature_importances_ or |coef_|."""

    is_barrier = True
    _streamable = False
    cadw_function = "SelectFromModel"

    def __init__(
        self,
        estimator: Any,
        *,
        feature_cols: Optional[Sequence[str]] = None,
        threshold: float | str = "mean",
        max_features: Optional[int] = None,
    ) -> None:
        self.estimator = estimator
        self.feature_cols: Optional[list[str]] = list(feature_cols) if feature_cols is not None else None
        self.threshold = threshold
        self.max_features = int(max_features) if max_features is not None else None
        self.importances_: dict[str, float] = {}
        self.selected_features_: list[str] = []

    def fit(self, df, target=None, *, memory_guard: Optional[MemoryGuard] = None):
        if not getattr(self.estimator, "_fitted_", False) and hasattr(self.estimator, "fit"):
            self.estimator.fit(df, target=target)
        cols = list(self.feature_cols) if self.feature_cols is not None else list(
            getattr(self.estimator, "feature_cols", None) or getattr(self.estimator, "_feature_cols", None) or []
        )
        self.feature_cols = cols
        raw_imp = getattr(self.estimator, "feature_importances_", None)
        if raw_imp is None:
            coef = getattr(self.estimator, "coef_", None)
            if coef is None and hasattr(self.estimator, "_model"):
                coef = getattr(self.estimator._model, "coef_", None)
            if coef is not None:
                c_arr = np.asarray(coef, dtype=np.float64)
                raw_imp = np.mean(np.abs(c_arr), axis=0) if c_arr.ndim > 1 else np.abs(c_arr)
        if raw_imp is None:
            raw_imp = np.ones(len(cols), dtype=np.float64)
        imp_arr = np.asarray(raw_imp, dtype=np.float64).ravel()
        self.importances_ = {c: float(imp_arr[i]) for i, c in enumerate(cols[: len(imp_arr)])}
        vals = np.array(list(self.importances_.values()), dtype=np.float64)
        if len(vals) == 0:
            self.selected_features_ = list(cols)
        else:
            thr = (float(np.median(vals)) if self.threshold == "median" else float(np.mean(vals))) if isinstance(self.threshold, str) else float(self.threshold)
            kept = [c for c in cols if self.importances_.get(c, 0.0) >= thr]
            if not kept:
                kept = [max(cols, key=lambda c: self.importances_.get(c, 0.0))]
            if self.max_features is not None and len(kept) > self.max_features:
                kept_ranked = sorted(kept, key=lambda c: self.importances_.get(c, 0.0), reverse=True)[: self.max_features]
                kept_set = set(kept_ranked)
                kept = [c for c in cols if c in kept_set]
            self.selected_features_ = kept
        self._fitted_ = True
        return self

    def transform_batches(self, batches, schema: pa.Schema):
        if not getattr(self, "_fitted_", False):
            raise RuntimeError("SelectFromModel: call fit() before transform()")
        drop_set = set(self.feature_cols or []) - set(self.selected_features_)
        out_schema = pa.schema([pa.field(f.name, f.type, nullable=True) for f in schema if f.name not in drop_set])
        for b in batches:
            yield pa.RecordBatch.from_arrays([b.column(f.name) for f in out_schema], schema=out_schema)

    def transform(self, df):
        from cadw import CadwDataFrame
        mg = getattr(df, "_memory_guard", None) or MemoryGuard(max_memory_mb=64)
        drop_set = set(self.feature_cols or []) - set(self.selected_features_)
        out_schema = pa.schema([pa.field(f.name, f.type, nullable=True) for f in df._dataset.schema if f.name not in drop_set])
        ds = Dataset.from_batches(out_schema, self.transform_batches(df._iter_filtered_batches(), df._dataset.schema), df._new_dataset_dir())
        return CadwDataFrame(ds, memory_guard=mg, spill_dir=getattr(df, "_spill_dir", None))

    def state_bytes(self) -> int:
        return 256 + len(self.importances_) * 64 if self.importances_ else 0

    def estimate_state_bytes(self, dc=None) -> int:
        d = len(self.feature_cols) if self.feature_cols else (len(getattr(dc, "columns", ())) or 8)
        return 256 + d * 64

    def to_dict(self) -> dict[str, Any]:
        return {
            "feature_cols": list(self.feature_cols) if self.feature_cols is not None else None,
            "threshold": self.threshold, "max_features": self.max_features,
            "importances": dict(self.importances_), "selected_features": list(self.selected_features_),
            "fitted": bool(getattr(self, "_fitted_", False)),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "SelectFromModel":
        if "state" in d and isinstance(d["state"], dict):
            d = {**d, **d["state"]}
        obj = cls(estimator=None, feature_cols=d.get("feature_cols"), threshold=d.get("threshold", "mean"), max_features=d.get("max_features"))
        obj.importances_ = {k: float(v) for k, v in d.get("importances", {}).items()}
        obj.selected_features_ = list(d.get("selected_features", []))
        obj._fitted_ = bool(d.get("fitted", False))
        return obj

from cadw.pipeline import register_step_type as _register_step_type
_register_step_type("SelectKBest", SelectKBest)
_register_step_type("CorrelationFilter", CorrelationFilter)
_register_step_type("SelectFromModel", SelectFromModel)

class RFE(StatefulTransformer):
    """Recursive Feature Elimination (Guyon et al. 2002) over OOC estimators."""

    is_barrier = True
    _streamable = False
    cadw_function = "RFE"

    def __init__(
        self,
        estimator: Any,
        *,
        feature_cols: Optional[Sequence[str]] = None,
        y_col: str = "target",
        n_features_to_select: int = 5,
        step: int = 1,
    ) -> None:
        if int(n_features_to_select) < 1:
            raise ValueError(f"RFE: n_features_to_select must be >= 1; got {n_features_to_select}")
        if int(step) < 1:
            raise ValueError(f"RFE: step must be >= 1; got {step}")
        self.estimator = estimator
        self.feature_cols: Optional[list[str]] = list(feature_cols) if feature_cols is not None else None
        self.y_col = str(y_col)
        self.n_features_to_select = int(n_features_to_select)
        self.step = int(step)
        self.ranking_: dict[str, int] = {}
        self.selected_features_: list[str] = []

    def _clone_and_fit(self, df, cols: list[str], target_col: str) -> np.ndarray:
        import copy
        est = copy.deepcopy(self.estimator)
        for attr in ("X_cols", "_X_cols", "x_cols", "_x_cols", "feature_cols", "_feature_cols", "columns"):
            if hasattr(est, attr):
                setattr(est, attr, list(cols))
        if hasattr(est, "_spec") and isinstance(getattr(est, "_spec"), dict):
            est._spec["x_cols"] = list(cols)
        for y_attr in ("y_col", "_y_col"):
            if hasattr(est, y_attr):
                setattr(est, y_attr, target_col)
        if hasattr(est, "_fitted_"):
            setattr(est, "_fitted_", False)
        est.fit(df.select([*cols, target_col]), target=target_col)
        raw_imp = getattr(est, "feature_importances_", None)
        if raw_imp is None:
            coef = getattr(est, "coef_", None)
            if coef is None and hasattr(est, "_model"):
                coef = getattr(est._model, "coef_", None)
            if coef is not None:
                c_arr = np.asarray(coef, dtype=np.float64)
                raw_imp = np.mean(np.abs(c_arr), axis=0) if c_arr.ndim > 1 else np.abs(c_arr)
        if raw_imp is None:
            raw_imp = np.ones(len(cols), dtype=np.float64)
        return np.asarray(raw_imp, dtype=np.float64).ravel()[: len(cols)]

    def fit(self, df, target=None, *, memory_guard: Optional[MemoryGuard] = None):
        if isinstance(target, str) and target:
            self.y_col = target
        schema = df._dataset.schema
        assert schema is not None
        cols = list(self.feature_cols) if self.feature_cols is not None else [
            c for c in df.columns
            if c != self.y_col and (pa.types.is_integer(schema.field(c).type) or pa.types.is_floating(schema.field(c).type))
        ]
        self.feature_cols = cols
        remaining = list(cols)
        ranks = {c: 1 for c in cols}
        n_target = min(self.n_features_to_select, len(cols))

        while len(remaining) > n_target:
            imp = self._clone_and_fit(df, remaining, self.y_col)
            n_drop = min(self.step, len(remaining) - n_target)
            order = np.argsort(imp)
            drop_set = {remaining[int(i)] for i in order[:n_drop]}
            for c in drop_set:
                ranks[c] = len(remaining)
            remaining = [c for c in remaining if c not in drop_set]

        self.ranking_ = ranks
        self.selected_features_ = remaining
        self._fitted_ = True
        return self

    def transform_batches(self, batches, schema: pa.Schema):
        if not getattr(self, "_fitted_", False):
            raise RuntimeError("RFE: call fit() before transform()")
        drop_set = set(self.feature_cols or []) - set(self.selected_features_)
        out_schema = pa.schema([pa.field(f.name, f.type, nullable=True) for f in schema if f.name not in drop_set])
        for b in batches:
            yield pa.RecordBatch.from_arrays([b.column(f.name) for f in out_schema], schema=out_schema)

    def transform(self, df):
        from cadw import CadwDataFrame
        mg = getattr(df, "_memory_guard", None) or MemoryGuard(max_memory_mb=64)
        drop_set = set(self.feature_cols or []) - set(self.selected_features_)
        out_schema = pa.schema([pa.field(f.name, f.type, nullable=True) for f in df._dataset.schema if f.name not in drop_set])
        ds = Dataset.from_batches(out_schema, self.transform_batches(df._iter_filtered_batches(), df._dataset.schema), df._new_dataset_dir())
        return CadwDataFrame(ds, memory_guard=mg, spill_dir=getattr(df, "_spill_dir", None))

    def state_bytes(self) -> int:
        return 256 + len(self.ranking_) * 64 if self.ranking_ else 0

    def estimate_state_bytes(self, dc=None) -> int:
        d = len(self.feature_cols) if self.feature_cols else (len(getattr(dc, "columns", ())) or 8)
        return 256 + d * 64

    def to_dict(self) -> dict[str, Any]:
        return {
            "feature_cols": list(self.feature_cols) if self.feature_cols is not None else None,
            "y_col": self.y_col, "n_features_to_select": self.n_features_to_select,
            "step": self.step, "ranking": dict(self.ranking_),
            "selected_features": list(self.selected_features_), "fitted": bool(getattr(self, "_fitted_", False)),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "RFE":
        if "state" in d and isinstance(d["state"], dict):
            d = {**d, **d["state"]}
        obj = cls(
            estimator=None, feature_cols=d.get("feature_cols"), y_col=d.get("y_col", "target"),
            n_features_to_select=int(d.get("n_features_to_select", 5)), step=int(d.get("step", 1)),
        )
        obj.ranking_ = {k: int(v) for k, v in d.get("ranking", {}).items()}
        obj.selected_features_ = list(d.get("selected_features", []))
        obj._fitted_ = bool(d.get("fitted", False))
        return obj

class MRMRSelector(StatefulTransformer):
    """Streaming O(d^2)-RAM Minimum Redundancy Maximum Relevance selector (Peng et al. 2005)."""

    is_barrier = True
    _streamable = False
    cadw_function = "MRMRSelector"

    def __init__(
        self,
        feature_cols: Optional[Sequence[str]] = None,
        *,
        y_col: str = "target",
        k: int = 10,
    ) -> None:
        if int(k) < 1:
            raise ValueError(f"MRMRSelector: k must be >= 1; got {k}")
        self.feature_cols: Optional[list[str]] = list(feature_cols) if feature_cols is not None else None
        self.y_col = str(y_col)
        self.k = int(k)
        self.scores_: dict[str, float] = {}
        self.selected_features_: list[str] = []

    def fit(self, df, target=None, *, memory_guard: Optional[MemoryGuard] = None):
        mg = memory_guard if memory_guard is not None else getattr(df, "_memory_guard", None) or MemoryGuard(max_memory_mb=64)
        if isinstance(target, str) and target:
            self.y_col = target
        schema = df._dataset.schema
        assert schema is not None
        cols = list(self.feature_cols) if self.feature_cols is not None else [
            c for c in df.columns
            if c != self.y_col and (pa.types.is_integer(schema.field(c).type) or pa.types.is_floating(schema.field(c).type))
        ]
        self.feature_cols = cols
        d = len(cols)
        mg.check_state(256 + d * d * 8 + d * 32, name="mrmr_selector.state")

        n_tot = 0.0
        sx = np.zeros(d, dtype=np.float64)
        xtx = np.zeros((d, d), dtype=np.float64)
        sy = 0.0
        syy = 0.0
        sxy = np.zeros(d, dtype=np.float64)
        for b in df.select([*cols, self.y_col])._iter_filtered_batches():
            if b.num_rows == 0:
                continue
            mg.check_batch(b, name="mrmr_selector.batch", extra_factor=1.5)
            y_arr = b.column(self.y_col).to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
            X_mat = np.column_stack([b.column(c).to_numpy(zero_copy_only=False).astype(np.float64, copy=False) for c in cols])
            valid = ~np.isnan(y_arr) & ~np.any(np.isnan(X_mat), axis=1)
            if not np.any(valid):
                continue
            Xv = X_mat[valid]
            yv = y_arr[valid]
            n_tot += float(len(yv))
            sx += np.sum(Xv, axis=0)
            xtx += Xv.T @ Xv
            sy += float(np.sum(yv))
            syy += float(np.sum(yv * yv))
            sxy += Xv.T @ yv

        if n_tot > 2.0:
            cov_xx = xtx - np.outer(sx, sx) / n_tot
            var_x = np.maximum(np.diag(cov_xx), 1e-18)
            std_x = np.sqrt(var_x)
            corr_xx = np.abs(cov_xx / np.outer(std_x, std_x))
            cov_xy = sxy - (sx * sy) / n_tot
            var_y = max(syy - (sy * sy) / n_tot, 1e-18)
            r2 = np.clip((cov_xy * cov_xy) / (var_x * var_y), 0.0, 1.0 - 1e-12)
            rel = (r2 / (1.0 - r2)) * (n_tot - 2.0)
        else:
            corr_xx = np.eye(d, dtype=np.float64)
            rel = np.zeros(d, dtype=np.float64)

        n_keep = min(self.k, d)
        selected_idx: list[int] = []
        cand_idx = set(range(d))
        self.scores_ = {}
        for _step in range(n_keep):
            best_j = -1
            best_val = -np.inf
            for j in cand_idx:
                red = float(np.mean([corr_xx[j, s] for s in selected_idx])) if selected_idx else 0.0
                score = float(rel[j]) / (red + 1e-3)
                if score > best_val:
                    best_val = score
                    best_j = j
            if best_j < 0:
                break
            selected_idx.append(best_j)
            cand_idx.remove(best_j)
            self.scores_[cols[best_j]] = best_val

        keep_set = set(selected_idx)
        self.selected_features_ = [cols[i] for i in range(d) if i in keep_set]
        self._fitted_ = True
        return self

    def transform_batches(self, batches, schema: pa.Schema):
        if not getattr(self, "_fitted_", False):
            raise RuntimeError("MRMRSelector: call fit() before transform()")
        drop_set = set(self.feature_cols or []) - set(self.selected_features_)
        out_schema = pa.schema([pa.field(f.name, f.type, nullable=True) for f in schema if f.name not in drop_set])
        for b in batches:
            yield pa.RecordBatch.from_arrays([b.column(f.name) for f in out_schema], schema=out_schema)

    def transform(self, df):
        from cadw import CadwDataFrame
        mg = getattr(df, "_memory_guard", None) or MemoryGuard(max_memory_mb=64)
        drop_set = set(self.feature_cols or []) - set(self.selected_features_)
        out_schema = pa.schema([pa.field(f.name, f.type, nullable=True) for f in df._dataset.schema if f.name not in drop_set])
        ds = Dataset.from_batches(out_schema, self.transform_batches(df._iter_filtered_batches(), df._dataset.schema), df._new_dataset_dir())
        return CadwDataFrame(ds, memory_guard=mg, spill_dir=getattr(df, "_spill_dir", None))

    def state_bytes(self) -> int:
        return 256 + len(self.scores_) * 64 if self.scores_ else 0

    def estimate_state_bytes(self, dc=None) -> int:
        d = len(self.feature_cols) if self.feature_cols else (len(getattr(dc, "columns", ())) or 8)
        return 256 + d * d * 8 + d * 32

    def to_dict(self) -> dict[str, Any]:
        return {
            "feature_cols": list(self.feature_cols) if self.feature_cols is not None else None,
            "y_col": self.y_col, "k": self.k, "scores": dict(self.scores_),
            "selected_features": list(self.selected_features_), "fitted": bool(getattr(self, "_fitted_", False)),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "MRMRSelector":
        if "state" in d and isinstance(d["state"], dict):
            d = {**d, **d["state"]}
        obj = cls(feature_cols=d.get("feature_cols"), y_col=d.get("y_col", "target"), k=int(d.get("k", 10)))
        obj.scores_ = {k: float(v) for k, v in d.get("scores", {}).items()}
        obj.selected_features_ = list(d.get("selected_features", []))
        obj._fitted_ = bool(d.get("fitted", False))
        return obj

_register_step_type("RFE", RFE)
_register_step_type("MRMRSelector", MRMRSelector)
