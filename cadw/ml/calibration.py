"""Probability calibration: Platt scaling and isotonic regression (D.4.6, v0.9.39).

Reference: Platt, *Probabilistic Outputs for Support Vector Machines and
Comparisons to Regularized Likelihood Methods*, Advances in Large Margin
Classifiers, 2000 (Platt scaling); Zadrozny, Elkan, *Transforming Classifier
Scores into Accurate Multiclass Probability Estimates*, KDD 2002 (isotonic
calibration); Niculescu-Mizil, Caruana, *Predicting Good Probabilities With
Supervised Learning*, ICML 2005 (Brier score / ECE).
See DECISION_LOG for algorithm reference.

Works on top of any binary classifier exposing `predict_proba(X)` and is
exposed here as a wrapper around the in-tree GBDT binary classifier. Both
calibrators are fit on a held-out slice (or the full set, per the caller).
RAM: O(n) score vector + O(1) isotonic breakpoints.
"""
from __future__ import annotations

from cadw.ml._common import _stack_numeric as _stack_numeric_safe

from typing import Optional, Sequence

import numpy as np
import pyarrow as pa

from cadw.core.memory_guard import MemoryGuard
from cadw.ml._logging import log_fit
import base64
import pickle
from cadw.dataset import Dataset
from cadw.steps.base import Model



def _collect(df, cols, y_col, mg, name):
    Xs, ys = [], []
    n = 0
    for b in df._iter_filtered_batches():
        mg.check_batch(b, name=name, extra_factor=3.0)
        # v0.9.90-S3 (G2): pre-check BEFORE append.
        n += b.num_rows
        mg.check_state(n * (len(cols) * 8 + 8), name=name + ".state")
        Xs.append(_stack_numeric_safe(b, cols))
        ys.append(b.column(y_col).cast(pa.float64(), safe=False)
                  .to_numpy(zero_copy_only=False))
    if n == 0:
        raise ValueError("calibration: empty input")
    return np.vstack(Xs), np.concatenate(ys)


# v0.9.131 (DEC-054): numerically stable sigmoid from
# cadw.ops.optim (handles overflow for |z|>>0 without RuntimeWarning).
from cadw.ops.numeric import sigmoid as _sigmoid



def _fit_platt(scores, y, max_iter=100, tol=1e-8):
    """Platt scaling: p = sigmoid(A * score + B) fit by Newton IRLS."""
    scores = np.asarray(scores, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    A, B = 1.0, 0.0
    eps = 1e-12
    for _ in range(max_iter):
        p = _sigmoid(A * scores + B)
        w = p * (1.0 - p) + eps
        gA = np.sum((p - y) * scores)
        gB = np.sum(p - y)
        hAA = np.sum(w * scores * scores) + eps
        hAB = np.sum(w * scores)
        hBB = np.sum(w) + eps
        det = hAA * hBB - hAB * hAB
        if det <= 0:
            break
        dA = (hBB * gA - hAB * gB) / det
        dB = (hAA * gB - hAB * gA) / det
        A -= dA; B -= dB
        if abs(dA) < tol and abs(dB) < tol:
            break
    return float(A), float(B)


def _fit_isotonic(scores, y, n_bins=256):
    """Isotonic regression (PAVA) on a binned score grid."""
    scores = np.asarray(scores, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    order = np.argsort(scores, kind="stable")
    s, yy = scores[order], y[order]
    # bin by equal-count quantiles
    n = s.size
    bins = max(2, min(n_bins, n))
    edges = np.linspace(0, n, bins + 1, dtype=np.int64)
    bx, by = [], []
    for i in range(bins):
        lo, hi = edges[i], edges[i + 1]
        if hi <= lo:
            continue
        bx.append(float(s[lo:hi].mean()))
        by.append(float(yy[lo:hi].mean()))
    bx = np.array(bx); by = np.array(by)
    # PAVA
    w = np.diff(edges)[:len(by)].astype(np.float64)
    vals = by.copy(); wts = w.copy()
    i = 0
    while i < len(vals) - 1:
        if vals[i] > vals[i + 1]:
            new_v = (vals[i] * wts[i] + vals[i + 1] * wts[i + 1]) / (wts[i] + wts[i + 1])
            vals[i] = new_v; wts[i] = wts[i] + wts[i + 1]
            vals = np.delete(vals, i + 1); wts = np.delete(wts, i + 1)
            bx = np.delete(bx, i + 1)
            i = max(0, i - 1)
        else:
            i += 1
    return bx, vals


def _apply_isotonic(scores, bx, vals):
    return np.interp(np.asarray(scores, dtype=np.float64), bx, vals)


def brier_score(y_true, proba):
    """Mean squared error between probability and outcome."""
    y = np.asarray(y_true, dtype=np.float64)
    p = np.asarray(proba, dtype=np.float64)
    if y.size == 0 or y.size != p.size:
        raise ValueError("brier_score: y and proba must be equal non-zero length")
    return float(np.mean((p - y) ** 2))


def expected_calibration_error(y_true, proba, n_bins=10):
    """Equal-frequency ECE (Niculescu-Mizil & Caruana 2005)."""
    y = np.asarray(y_true, dtype=np.float64)
    p = np.asarray(proba, dtype=np.float64)
    if y.size == 0 or y.size != p.size:
        raise ValueError("expected_calibration_error: y and proba must be equal non-zero length")
    order = np.argsort(p, kind="stable")
    p_s, y_s = p[order], y[order]
    n = p_s.size
    bins = max(2, min(n_bins, n))
    edges = np.linspace(0, n, bins + 1, dtype=np.int64)
    ece = 0.0
    for i in range(bins):
        lo, hi = edges[i], edges[i + 1]
        if hi <= lo:
            continue
        w = (hi - lo) / n
        conf = p_s[lo:hi].mean()
        acc = y_s[lo:hi].mean()
        ece += w * abs(conf - acc)
    return float(ece)

from cadw.ops.batch import resolve_batch_size as _resolve_bs


def _fit_platt_batched(df, base, cols, y_col, mg, max_iter=100, tol=1e-8, batch_size=None):
    A, B = 1.0, 0.0
    eps = 1e-12
    for _ in range(max_iter):
        gA = gB = hAB = 0.0
        hAA = hBB = eps
        for b in df._iter_filtered_batches(batch_size=batch_size):
            mg.check_batch(b, name="calibration.platt", extra_factor=3.0)
            s = base.predict_proba(_stack_numeric_safe(b, cols))
            yv = b.column(y_col).cast(pa.float64(), safe=False).to_numpy(zero_copy_only=False)
            p = _sigmoid(A * s + B)
            w = p * (1.0 - p) + eps
            gA += float(np.sum((p - yv) * s))
            gB += float(np.sum(p - yv))
            hAA += float(np.sum(w * s * s))
            hAB += float(np.sum(w * s))
            hBB += float(np.sum(w))
        det = hAA * hBB - hAB * hAB
        if det <= 0:
            break
        dA = (hBB * gA - hAB * gB) / det
        dB = (hAA * gB - hAB * gA) / det
        A -= dA
        B -= dB
        if abs(dA) < tol and abs(dB) < tol:
            break
    return float(A), float(B)

def _fit_isotonic_ooc(df, base, cols, y_col, mg, n_bins=256, batch_size=None):
    import shutil, uuid
    from pathlib import Path as _Path
    from cadw.ops.sort import external_sort
    from cadw.io.batch_reader import ArrowIPCBatchReader
    work_dir = _Path(getattr(df, "_spill_dir", None) or "/tmp") / f"cal_iso_{uuid.uuid4().hex[:8]}"
    work_dir.mkdir(parents=True, exist_ok=True)
    try:
        n_rows = 0
        def _iter_pairs():
            nonlocal n_rows
            for b in df._iter_filtered_batches(batch_size=batch_size):
                mg.check_batch(b, name="calibration.iso.scan", extra_factor=3.0)
                s = base.predict_proba(_stack_numeric_safe(b, cols))
                yv = b.column(y_col).cast(pa.float64(), safe=False).to_numpy(zero_copy_only=False)
                if s.size > 0:
                    n_rows += int(s.size)
                    yield pa.RecordBatch.from_arrays(
                        [pa.array(s, type=pa.float64()), pa.array(yv, type=pa.float64())],
                        names=["__s", "__y"],
                    )
        sorted_path = external_sort(_iter_pairs(), ["__s"], ["__y"],
                                    mg, work_dir, ascending=True, log=False)
        bins = max(2, min(n_bins, n_rows))
        edges = np.linspace(0, n_rows, bins + 1, dtype=np.int64)
        bin_s = np.zeros(bins, dtype=np.float64)
        bin_y = np.zeros(bins, dtype=np.float64)
        bin_c = np.zeros(bins, dtype=np.int64)
        reader = ArrowIPCBatchReader(str(sorted_path), columns=["__s", "__y"])
        pos = 0
        try:
            for b in reader:
                mg.check_batch(b, name="calibration.iso.bin", extra_factor=2.0)
                s_arr = b.column("__s").to_numpy(zero_copy_only=False)
                y_arr = b.column("__y").to_numpy(zero_copy_only=False)
                nb = int(s_arr.size)
                end = pos + nb
                b_lo = max(0, min(int(np.searchsorted(edges, pos, side="right")) - 1, bins - 1))
                b_hi = max(0, min(int(np.searchsorted(edges, end - 1, side="right")) - 1, bins - 1))
                for bi in range(b_lo, b_hi + 1):
                    lo = max(pos, int(edges[bi])) - pos
                    hi = min(end, int(edges[bi + 1])) - pos
                    if hi > lo:
                        bin_s[bi] += float(np.sum(s_arr[lo:hi]))
                        bin_y[bi] += float(np.sum(y_arr[lo:hi]))
                        bin_c[bi] += int(hi - lo)
                pos = end
        finally:
            reader.close()
        bx = np.array([bin_s[bi] / bin_c[bi] for bi in range(bins) if bin_c[bi] > 0], dtype=np.float64)
        vals = np.array([bin_y[bi] / bin_c[bi] for bi in range(bins) if bin_c[bi] > 0], dtype=np.float64)
        wts = np.array([float(bin_c[bi]) for bi in range(bins) if bin_c[bi] > 0], dtype=np.float64)
        i = 0
        while i < len(vals) - 1:
            if vals[i] > vals[i + 1]:
                new_v = (vals[i] * wts[i] + vals[i + 1] * wts[i + 1]) / (wts[i] + wts[i + 1])
                vals[i] = new_v
                wts[i] = wts[i] + wts[i + 1]
                vals = np.delete(vals, i + 1)
                wts = np.delete(wts, i + 1)
                bx = np.delete(bx, i + 1)
                i = max(0, i - 1)
            else:
                i += 1
        return bx, vals
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


class CalibratedModel:
    """Platt- or isotonic-calibrated wrapper around a fitted binary classifier."""

    def __init__(self, base, method, A, B, iso_x, iso_y, feature_cols, y_col,
                 params):
        self.base_ = base
        self.method_ = method
        self.A_ = A
        self.B_ = B
        self.iso_x_ = iso_x
        self.iso_y_ = iso_y
        self.feature_cols_ = list(feature_cols)
        self.y_col_ = y_col
        self.params_ = dict(params)
        self.fitted_ = True

    def state_nbytes(self):
        base = self.base_.state_nbytes() if hasattr(self.base_, "state_nbytes") else 0
        iso = 0 if self.iso_x_ is None else int(self.iso_x_.nbytes + self.iso_y_.nbytes)
        return int(base + iso + 512)

    def to_dict(self):
        if hasattr(self.base_, "to_dict") and hasattr(self.base_.__class__, "from_dict"):
            base_payload = {
                "kind": "dict",
                "module": self.base_.__class__.__module__,
                "qualname": self.base_.__class__.__name__,
                "data": self.base_.to_dict(),
            }
        else:
            raw_bytes = pickle.dumps(self.base_)
            base_payload = {
                "kind": "pickle_b64",
                "data": base64.b64encode(raw_bytes).decode("ascii"),
            }
        return {
            "method": self.method_,
            "params": self.params_,
            "A": self.A_,
            "B": self.B_,
            "iso_points": 0 if self.iso_x_ is None else len(self.iso_x_),
            "iso_x": self.iso_x_.tolist() if self.iso_x_ is not None else None,
            "iso_y": self.iso_y_.tolist() if self.iso_y_ is not None else None,
            "feature_cols": list(self.feature_cols_),
            "y_col": self.y_col_,
            "base": base_payload,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "CalibratedModel":
        bp = d["base"]
        if bp["kind"] == "dict":
            import importlib
            mod = importlib.import_module(bp["module"])
            base_cls = getattr(mod, bp["qualname"])
            base = base_cls.from_dict(bp["data"])
        else:
            base = pickle.loads(base64.b64decode(bp["data"].encode("ascii")))
        iso_x = np.asarray(d["iso_x"], dtype=np.float64) if d.get("iso_x") is not None else None
        iso_y = np.asarray(d["iso_y"], dtype=np.float64) if d.get("iso_y") is not None else None
        return cls(
            base=base,
            method=d["method"],
            A=d.get("A"),
            B=d.get("B"),
            iso_x=iso_x,
            iso_y=iso_y,
            feature_cols=d["feature_cols"],
            y_col=d["y_col"],
            params=d.get("params", {}),
        )

    def predict_proba_numpy(self, X: np.ndarray) -> np.ndarray:
        """Predict calibrated probabilities directly on a 2D numpy feature matrix."""
        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        raw = self.base_.predict_proba(arr)
        if self.method_ == "platt":
            return _sigmoid(self.A_ * raw + self.B_)
        return _apply_isotonic(raw, self.iso_x_, self.iso_y_)

    def predict_numpy(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        """Predict binary class labels directly on a 2D numpy feature matrix."""
        p = self.predict_proba_numpy(X)
        return (p >= threshold).astype(np.int64)

    def _raw_proba(self, df, mg):
        out = []
        for b in df._iter_filtered_batches():
            mg.check_batch(b, name="calibration.predict", extra_factor=3.0)
            out.append(self.base_.predict_proba(_stack_numeric_safe(b, self.feature_cols_)))
        return np.concatenate(out) if out else np.zeros(0)

    def predict_proba(self, df, memory_guard=None):
        mg = memory_guard or df._memory_guard
        raw = self._raw_proba(df, mg)
        if self.method_ == "platt":
            return _sigmoid(self.A_ * raw + self.B_)
        return _apply_isotonic(raw, self.iso_x_, self.iso_y_)

    def predict(self, df, memory_guard=None, threshold=0.5):
        p = self.predict_proba(df, memory_guard)
        return (p >= threshold).astype(np.int64)

    def brier(self, df, memory_guard=None, *, batch_size=None):
        mg = memory_guard or df._memory_guard
        bsz = _resolve_bs(df, mg, batch_size, state_bytes=self.state_nbytes())
        sq_sum = 0.0
        n_total = 0
        for b in df._iter_filtered_batches(batch_size=bsz):
            mg.check_batch(b, name="calibration.brier", extra_factor=3.0)
            raw = self.base_.predict_proba(_stack_numeric_safe(b, self.feature_cols_))
            p = _sigmoid(self.A_ * raw + self.B_) if self.method_ == "platt" else _apply_isotonic(raw, self.iso_x_, self.iso_y_)
            yb = b.column(self.y_col_).cast(pa.float64(), safe=False).to_numpy(zero_copy_only=False)
            sq_sum += float(np.sum((p - yb) ** 2))
            n_total += int(p.size)
        if n_total == 0:
            raise ValueError("brier_score: y and proba must be equal non-zero length")
        return float(sq_sum / n_total)

    def ece(self, df, memory_guard=None, n_bins=10):
        mg = memory_guard or df._memory_guard
        y = []
        for b in df._iter_filtered_batches():
            mg.check_batch(b, name="calibration.ece", extra_factor=3.0)
            y.append(b.column(self.y_col_).cast(pa.float64(), safe=False)
                     .to_numpy(zero_copy_only=False))
        return expected_calibration_error(np.concatenate(y),
                                          self.predict_proba(df, mg), n_bins)


def fit_calibration(df, X_cols, y_col, *, method="platt", n_estimators=50,
                    max_depth=3, learning_rate=0.1, n_bins=256,
                    batch_size=None,
                    memory_guard: Optional[MemoryGuard] = None):
    """Fit a binary GBDT classifier and calibrate its probabilities (OOC)."""
    if method not in ("platt", "isotonic"):
        raise ValueError(f"fit_calibration: method must be 'platt' or 'isotonic', got {method!r}")
    cols = [X_cols] if isinstance(X_cols, str) else list(X_cols)
    if not cols:
        raise ValueError("fit_calibration: X_cols must be non-empty")
    for c in cols + [y_col]:
        if c not in df._columns:
            raise KeyError(f"fit_calibration: column {c!r} not in {df._columns}")
    mg = memory_guard or df._memory_guard
    from cadw.ml.gbdt import fit_gbdt_classifier
    base = fit_gbdt_classifier(df, cols, y_col, n_estimators=n_estimators,
                               max_depth=max_depth, learning_rate=learning_rate,
                               memory_guard=mg)
    bsz = _resolve_bs(df, mg, batch_size, state_bytes=base.state_nbytes() + 512)
    n_rows = 0
    seen_vals = set()
    for b in df._iter_filtered_batches(batch_size=bsz):
        mg.check_batch(b, name="calibration.fit_scan", extra_factor=3.0)
        yv = b.column(y_col).cast(pa.float64(), safe=False).to_numpy(zero_copy_only=False)
        n_rows += int(yv.size)
        for v in np.unique(yv):
            seen_vals.add(float(v))
    if n_rows == 0:
        raise ValueError("fit_calibration: empty input")
    uniq = np.array(sorted(seen_vals), dtype=np.float64)
    if not np.array_equal(uniq, np.array([0.0, 1.0])):
        raise ValueError(f"fit_calibration: y must be binary 0/1; got {uniq.tolist()}")
    A = B = None
    iso_x = iso_y = None
    if method == "platt":
        A, B = _fit_platt_batched(df, base, cols, y_col, mg, batch_size=bsz)
    else:
        iso_x, iso_y = _fit_isotonic_ooc(df, base, cols, y_col, mg, n_bins=n_bins, batch_size=bsz)
    model = CalibratedModel(base, method, A, B, iso_x, iso_y, cols, y_col,
                            {"n_estimators": n_estimators,
                             "max_depth": max_depth,
                             "learning_rate": learning_rate,
                             "n_bins": n_bins})
    log_fit("calibration", state_bytes=model.state_nbytes())
    mg.check_state(model.state_nbytes(), name="calibration.model")
    return model

class ProbabilityCalibrator(Model):
    """Probability calibration step (Platt scaling / Isotonic regression).

    Pattern C — публичное numpy-ядро.
    Wraps `fit_calibration` and `CalibratedModel` for Pipeline and standalone Step usage.
    """
    is_barrier = True
    cadw_function = "fit_calibration"

    def __init__(
        self,
        X_cols: Optional[Sequence[str]] = None,
        y_col: Optional[str] = None,
        *,
        method: str = "platt",
        n_estimators: int = 50,
        max_depth: int = 3,
        learning_rate: float = 0.1,
        n_bins: int = 256,
        batch_size: Optional[int] = None,
        threshold: float = 0.5,
        output_col: str = "pred",
        proba_col: str = "proba",
    ) -> None:
        if isinstance(X_cols, str):
            X_cols = [X_cols]
        self._X_cols: Optional[list[str]] = (
            list(X_cols) if X_cols is not None else None
        )
        self._y_col: Optional[str] = y_col
        self._method = method
        self._n_estimators = int(n_estimators)
        self._max_depth = int(max_depth)
        self._learning_rate = float(learning_rate)
        self._n_bins = int(n_bins)
        self._batch_size = batch_size
        self._threshold = float(threshold)
        self._output_col = str(output_col)
        self._proba_col = str(proba_col)
        self._model: Optional[CalibratedModel] = None

    @property
    def model_(self) -> Optional[CalibratedModel]:
        return self._model

    def _resolve_cols(self, df, target=None) -> tuple[list[str], str]:
        y_c = self._y_col if self._y_col is not None else target
        if y_c is None:
            raise ValueError("ProbabilityCalibrator: y_col (or target) is required")
        if self._X_cols is not None:
            return list(self._X_cols), y_c
        cols = []
        for c in df.columns:
            if c == y_c:
                continue
            t = df._dataset.schema.field(c).type
            if pa.types.is_integer(t) or pa.types.is_floating(t):
                cols.append(c)
        if not cols:
            raise ValueError("ProbabilityCalibrator: X_cols must be non-empty")
        return cols, y_c

    def fit(self, df, target=None, *, memory_guard: Optional[MemoryGuard] = None):
        cols, y_c = self._resolve_cols(df, target=target)
        self._X_cols = cols
        self._y_col = y_c
        mg = memory_guard or getattr(df, "_memory_guard", None)
        self._model = fit_calibration(
            df,
            cols,
            y_c,
            method=self._method,
            n_estimators=self._n_estimators,
            max_depth=self._max_depth,
            learning_rate=self._learning_rate,
            n_bins=self._n_bins,
            batch_size=self._batch_size,
            memory_guard=mg,
        )
        self._fitted_ = True
        return self

    def predict(self, df):
        assert self._X_cols is not None and self._model is not None
        self._ensure_ready_for("predict")
        assert self._X_cols is not None and self._model is not None
        self._ensure_input_columns(
            self._X_cols, df._columns, operation="predict"
        )
        orig_schema = df._dataset.schema
        assert orig_schema is not None
        out_fields = [orig_schema.field(c) for c in df._columns]
        out_fields.append(pa.field(self._output_col, pa.int64(), nullable=True))
        out_fields.append(pa.field(self._proba_col, pa.float64(), nullable=True))
        out_schema = pa.schema(out_fields)

        cols = self._X_cols
        model = self._model
        thresh = self._threshold
        mg = getattr(df, "_memory_guard", None)

        def _iter_pred():
            for b in df._iter_filtered_batches(batch_size=self._batch_size):
                if mg is not None and hasattr(mg, "check_batch"):
                    mg.check_batch(b, name="calibration.predict", extra_factor=3.0)
                X_b = _stack_numeric_safe(b, cols)
                proba_b = model.predict_proba_numpy(X_b)
                pred_b = (proba_b >= thresh).astype(np.int64)
                arrays = [b.column(c) for c in df._columns]
                arrays.append(pa.array(pred_b, type=pa.int64()))
                arrays.append(pa.array(proba_b, type=pa.float64()))
                yield pa.RecordBatch.from_arrays(arrays, schema=out_schema)

        new_ds = Dataset.from_batches(
            out_schema, _iter_pred(), df._new_dataset_dir()
        )
        return df.__class__(
            new_ds,
            memory_guard=df._memory_guard,
            spill_dir=df._spill_dir,
        )

    def predict_numpy(self, X: np.ndarray) -> np.ndarray:
        """Alias to CalibratedModel.predict_numpy(X)."""
        assert self._model is not None
        self._ensure_ready_for("predict_numpy")
        assert self._model is not None
        return self._model.predict_numpy(X, threshold=self._threshold)

    def predict_proba_numpy(self, X: np.ndarray) -> np.ndarray:
        """Alias to CalibratedModel.predict_proba_numpy(X)."""
        assert self._model is not None
        self._ensure_ready_for("predict_proba_numpy")
        assert self._model is not None
        return self._model.predict_proba_numpy(X)

    def estimate_state_bytes(self, dc) -> int:
        from cadw.core.yaml_formula_model import estimate_card_state_bytes

        d = len(self._X_cols) if self._X_cols is not None else max(1, len(dc.schema) - 1)
        for card_name in ("fit_calibration", f"fit_{self._method}_calibration"):
            try:
                return int(
                    estimate_card_state_bytes(
                        card_name,
                        dc,
                        d_override=d,
                        n_estimators=self._n_estimators,
                        max_depth=self._max_depth,
                        n_bins=self._n_bins,
                    )
                )
            except KeyError:
                continue
        base_est = int(
            estimate_card_state_bytes(
                "fit_gbdt_classifier",
                dc,
                d_override=d,
                n_estimators=self._n_estimators,
                max_depth=self._max_depth,
            )
        )
        iso_est = int(self._n_bins) * 16 if self._method == "isotonic" else 0
        return base_est + iso_est + 512

    def state_bytes(self) -> int:
        if self._model is None:
            return 0
        return int(self._model.state_nbytes())

    def to_dict(self) -> dict:
        out = {
            "X_cols": self._X_cols,
            "y_col": self._y_col,
            "method": self._method,
            "n_estimators": self._n_estimators,
            "max_depth": self._max_depth,
            "learning_rate": self._learning_rate,
            "n_bins": self._n_bins,
            "batch_size": self._batch_size,
            "threshold": self._threshold,
            "output_col": self._output_col,
            "proba_col": self._proba_col,
        }
        if self._model is not None:
            out["state"] = self._model.to_dict()
        return out

    @classmethod
    def from_dict(cls, d: dict) -> "ProbabilityCalibrator":
        step = cls(
            X_cols=d.get("X_cols"),
            y_col=d.get("y_col"),
            method=d.get("method", "platt"),
            n_estimators=d.get("n_estimators", 50),
            max_depth=d.get("max_depth", 3),
            learning_rate=d.get("learning_rate", 0.1),
            n_bins=d.get("n_bins", 256),
            batch_size=d.get("batch_size"),
            threshold=d.get("threshold", 0.5),
            output_col=d.get("output_col", "pred"),
            proba_col=d.get("proba_col", "proba"),
        )
        st = d.get("state")
        if st is not None:
            step._model = CalibratedModel.from_dict(st)
            step._fitted_ = True
        return step


def _register_calibration():
    """Register ProbabilityCalibrator with Pipeline step registry."""
    try:
        from cadw.pipeline import register_step_type
    except Exception:
        return
    try:
        register_step_type(ProbabilityCalibrator.__name__, ProbabilityCalibrator)
    except Exception:
        pass


_register_calibration()
