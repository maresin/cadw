"""Heterogeneous Out-of-Core Anomaly Detection Ensemble (v0.9.275).

Combines detectors of diverse inductive biases (e.g., IsolationForest [trees] +
LOF [local density] + GMM [probabilistic density]) with streaming O(1) score
z-normalization via ReduceOp and bounded-memory threshold estimation.
"""
from __future__ import annotations

import copy
import importlib
from typing import Any, Optional, Sequence

import numpy as np
import pyarrow as pa

from cadw.core.memory_guard import MemoryGuard
from cadw.dataset import Dataset
from cadw.ops.reduce import ReduceOp, reduce
from cadw.steps.base import Model


_HEADER_BYTES = 256


class _MomentsOp(ReduceOp):
    """Streaming Welford mean/std accumulator for 1-D detector scores (O(1) RAM)."""

    def init(self):
        return (0, 0.0, 0.0)

    def update(self, state, batch: pa.RecordBatch):
        n, mean, m2 = state
        arr = batch.column(0).to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
        finite = arr[np.isfinite(arr)]
        for x in finite:
            n += 1
            delta = float(x) - mean
            mean += delta / n
            delta2 = float(x) - mean
            m2 += delta * delta2
        return (n, mean, m2)

    def merge(self, a, b):
        n_a, mean_a, m2_a = a
        n_b, mean_b, m2_b = b
        if n_a == 0:
            return b
        if n_b == 0:
            return a
        n = n_a + n_b
        delta = mean_b - mean_a
        mean = mean_a + delta * (n_b / n)
        m2 = m2_a + m2_b + delta * delta * (n_a * n_b / n)
        return (n, mean, m2)

    def finalize(self, state):
        n, mean, m2 = state
        if n < 2:
            return float(mean), 1.0
        std = float(np.sqrt(max(m2 / (n - 1), 1e-12)))
        return float(mean), std if std > 1e-12 else 1.0

    def state_nbytes(self, state) -> int:
        return 64

    def estimate_state_nbytes(self) -> int:
        return 64


class _QuantileReservoirOp(ReduceOp):
    """Bounded-memory reservoir sampler (max 4096 floats) for threshold estimation."""

    def __init__(self, cap: int = 4096, seed: int = 42) -> None:
        self.cap = int(cap)
        self.seed = int(seed)

    def init(self):
        return (0, [], np.random.default_rng(self.seed))

    def update(self, state, batch: pa.RecordBatch):
        seen, buf, rng = state
        arr = batch.column(0).to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
        for val in arr:
            v = float(val)
            if not np.isfinite(v):
                continue
            seen += 1
            if len(buf) < self.cap:
                buf.append(v)
            else:
                j = int(rng.integers(0, seen))
                if j < self.cap:
                    buf[j] = v
        return (seen, buf, rng)

    def merge(self, a, b):
        seen_a, buf_a, rng = a
        seen_b, buf_b, _ = b
        merged = (buf_a + buf_b)[: self.cap]
        return (seen_a + seen_b, merged, rng)

    def finalize(self, state):
        _, buf, _ = state
        return np.asarray(buf, dtype=np.float64)

    def state_nbytes(self, state) -> int:
        _, buf, _ = state
        return 128 + len(buf) * 8

    def estimate_state_nbytes(self) -> int:
        return 128 + self.cap * 8


def _clone_detector(det: Any) -> Any:
    if hasattr(det, "to_dict") and hasattr(type(det), "from_dict"):
        d = det.to_dict()
        d.pop("fitted", None)
        d.pop("state", None)
        return type(det).from_dict(d)
    return copy.deepcopy(det)


def _infer_score_col_and_sign(det: Any) -> tuple[str, float]:
    """Infer score column name and orientation (+1: higher=anomaly, -1: lower=anomaly)."""
    cls_name = type(det).__name__
    if hasattr(det, "_score_col") and det._score_col:
        sc = str(det._score_col)
    elif hasattr(det, "score_col") and det.score_col:
        sc = str(det.score_col)
    elif cls_name == "GMM":
        sc = "log_likelihood"
    elif cls_name == "LOF":
        sc = "lof_score"
    else:
        sc = "anomaly_score"
    sign = -1.0 if ("log_likelihood" in sc or cls_name == "GMM") else 1.0
    return sc, sign


def _default_heterogeneous_detectors(
    X_cols: Optional[Sequence[str]],
    contamination: float,
    random_state: Optional[int],
    batch_size: Optional[int],
) -> list[tuple[str, Any, float]]:
    from cadw.ml.iforest import IsolationForest
    from cadw.ml.lof import LOF
    from cadw.ml.gmm import GMM

    cols = list(X_cols) if X_cols is not None else None
    return [
        (
            "iforest",
            IsolationForest(
                X_cols=cols,
                n_trees=50,
                contamination=contamination,
                random_state=random_state,
                batch_size=batch_size,
            ),
            1.0,
        ),
        (
            "lof",
            LOF(
                X_cols=cols,
                k=15,
                contamination=contamination,
                batch_size=batch_size,
            ),
            1.0,
        ),
        (
            "gmm",
            GMM(
                X_cols=cols,
                n_components=3,
                random_state=random_state,
                batch_size=batch_size,
            ),
            -1.0,
        ),
    ]


class AnomalyEnsemble(Model):
    """Heterogeneous out-of-core anomaly detection ensemble step.

    Combines detectors from distinct model families (by default:
    IsolationForest [trees] + LOF [local density] + GMM [probabilistic density])
    via streaming Welford z-score calibration and weighted mean/max aggregation.
    """

    is_barrier = True
    requires_target = False
    cadw_function = "fit_anomaly_ensemble"

    __slots__ = (
        "_X_cols",
        "_detector_specs",
        "_weights",
        "_combination",
        "_contamination",
        "_random_state",
        "_batch_size",
        "_score_col",
        "_label_col",
        "_fitted_detectors",
        "_score_stats",
        "_threshold",
    )

    def __init__(
        self,
        X_cols: Optional[Sequence[str] | str] = None,
        *,
        detectors: Optional[Sequence[tuple]] = None,
        weights: Optional[Sequence[float]] = None,
        combination: str = "mean",
        contamination: float = 0.1,
        random_state: Optional[int] = 42,
        batch_size: Optional[int] = None,
        score_col: str = "anomaly_score",
        label_col: str = "is_outlier",
    ) -> None:
        if combination not in ("mean", "max"):
            raise ValueError(f"AnomalyEnsemble: combination must be 'mean'|'max'; got {combination!r}")
        if not (0.0 < float(contamination) < 0.5):
            raise ValueError(f"AnomalyEnsemble: contamination must be in (0, 0.5); got {contamination}")

        if isinstance(X_cols, str):
            self._X_cols: Optional[list[str]] = [X_cols]
        elif X_cols is not None:
            self._X_cols = list(X_cols)
        else:
            self._X_cols = None

        self._detector_specs: Optional[list[tuple]] = list(detectors) if detectors is not None else None
        self._weights: Optional[list[float]] = [float(w) for w in weights] if weights is not None else None
        self._combination = str(combination)
        self._contamination = float(contamination)
        self._random_state = random_state
        self._batch_size = batch_size
        self._score_col = str(score_col)
        self._label_col = str(label_col)

        self._fitted_detectors: list[tuple[str, Any, str, float]] = []
        self._score_stats: list[tuple[float, float]] = []
        self._threshold: float = 0.0

    @property
    def detectors_(self) -> list[tuple[str, Any]]:
        return [(name, det) for name, det, _, _ in self._fitted_detectors]

    @property
    def threshold_(self) -> float:
        return float(self._threshold)

    def _resolve_cols(self, df) -> list[str]:
        if self._X_cols is not None:
            return list(self._X_cols)
        schema = df._dataset.schema
        assert schema is not None
        cols = [
            c for c in df._columns
            if pa.types.is_integer(schema.field(c).type) or pa.types.is_floating(schema.field(c).type)
        ]
        if not cols:
            raise ValueError("AnomalyEnsemble: no numeric feature columns found")
        return cols

    def _build_detector_list(self, cols: list[str]) -> list[tuple[str, Any, str, float]]:
        if self._detector_specs is None:
            raw = _default_heterogeneous_detectors(
                cols, self._contamination, self._random_state, self._batch_size
            )
        else:
            raw = list(self._detector_specs)
        if not raw:
            raise ValueError("AnomalyEnsemble: detectors must be non-empty")

        built: list[tuple[str, Any, str, float]] = []
        for item in raw:
            if len(item) == 2:
                name, det = item
                sc, sign = _infer_score_col_and_sign(det)
            elif len(item) == 3:
                name, det, sign_or_col = item
                if isinstance(sign_or_col, (int, float)):
                    sc, _ = _infer_score_col_and_sign(det)
                    sign = float(sign_or_col)
                else:
                    sc = str(sign_or_col)
                    sign = -1.0 if "log_likelihood" in sc else 1.0
            else:
                raise ValueError(f"AnomalyEnsemble: invalid detector tuple {item!r}")
            clone = _clone_detector(det)
            if hasattr(clone, "_X_cols"):
                clone._X_cols = list(cols)
            built.append((str(name), clone, sc, float(sign)))
        return built

    def _normalized_weights(self, k: int) -> np.ndarray:
        if self._weights is None:
            return np.full(k, 1.0 / k, dtype=np.float64)
        if len(self._weights) != k:
            raise ValueError(f"AnomalyEnsemble: len(weights)={len(self._weights)} != n_detectors={k}")
        w = np.asarray(self._weights, dtype=np.float64)
        s = float(w.sum())
        if s <= 0.0:
            raise ValueError("AnomalyEnsemble: sum of weights must be positive")
        return w / s

    def fit(self, df, target=None, *, memory_guard: Optional[MemoryGuard] = None):
        cols = self._resolve_cols(df)
        self._X_cols = cols
        mg = memory_guard if memory_guard is not None else getattr(df, "_memory_guard", None)
        if mg is None:
            mg = MemoryGuard(max_memory_mb=64)

        det_list = self._build_detector_list(cols)
        fitted: list[tuple[str, Any, str, float]] = []
        stats: list[tuple[float, float]] = []

        for name, det, sc, sign in det_list:
            try:
                det.fit(df, memory_guard=mg)
            except TypeError:
                det.fit(df)
            pred_df = det.predict(df)

            def _iter_oriented(pdf=pred_df, col=sc, s=sign):
                schema = pa.schema([pa.field("score", pa.float64())])
                for b in pdf._iter_filtered_batches():
                    arr = b.column(col).to_numpy(zero_copy_only=False).astype(np.float64, copy=False) * s
                    yield pa.RecordBatch.from_arrays([pa.array(arr, type=pa.float64())], schema=schema)

            mean_s, std_s = reduce(_iter_oriented(), _MomentsOp(), mg, log=False)
            fitted.append((name, det, sc, sign))
            stats.append((mean_s, std_s))

        self._fitted_detectors = fitted
        self._score_stats = stats

        def _iter_combined():
            schema = pa.schema([pa.field("ens_score", pa.float64())])
            scored_df = self._predict_scores_only(df, mg)
            for b in scored_df._iter_filtered_batches():
                yield pa.RecordBatch.from_arrays([b.column(self._score_col)], schema=schema)

        sample_scores = reduce(
            _iter_combined(),
            _QuantileReservoirOp(cap=4096, seed=self._random_state or 42),
            mg,
            log=False,
        )
        if len(sample_scores) > 0:
            self._threshold = float(np.quantile(sample_scores, 1.0 - self._contamination))
        else:
            self._threshold = 0.0

        self._fitted_ = True
        return self

    def _predict_scores_only(self, df, mg: MemoryGuard):
        from cadw import CadwDataFrame
        k = len(self._fitted_detectors)
        weights = self._normalized_weights(k)
        pred_dfs = [det.predict(df) for _, det, _, _ in self._fitted_detectors]
        iters = [pdf._iter_filtered_batches() for pdf in pred_dfs]

        out_schema = pa.schema([pa.field(self._score_col, pa.float64())])

        def _iter_ens():
            while True:
                batches = []
                for it in iters:
                    b = next(it, None)
                    if b is not None:
                        batches.append(b)
                if not batches:
                    break
                if len(batches) != k:
                    raise RuntimeError("AnomalyEnsemble: detector batch count mismatch")
                n_b = batches[0].num_rows
                if n_b == 0:
                    continue
                z_mat = np.empty((n_b, k), dtype=np.float64)
                for j, ((_, _, sc, sign), (mean_s, std_s), b) in enumerate(
                    zip(self._fitted_detectors, self._score_stats, batches)
                ):
                    raw = b.column(sc).to_numpy(zero_copy_only=False).astype(np.float64, copy=False) * sign
                    z_mat[:, j] = (raw - mean_s) / std_s
                if self._combination == "mean":
                    ens = z_mat @ weights
                else:
                    ens = np.max(z_mat, axis=1)
                yield pa.RecordBatch.from_arrays(
                    [pa.array(ens, type=pa.float64())], schema=out_schema
                )

        ds = Dataset.from_batches(out_schema, _iter_ens(), df._new_dataset_dir())
        return CadwDataFrame(ds, memory_guard=mg, spill_dir=getattr(df, "_spill_dir", None))

    def predict(self, df):
        if not getattr(self, "_fitted_", False):
            raise RuntimeError("AnomalyEnsemble: call fit() before predict()")
        from cadw import CadwDataFrame
        mg = getattr(df, "_memory_guard", None) or MemoryGuard(max_memory_mb=64)
        scores_df = self._predict_scores_only(df, mg)

        out_schema = pa.schema([
            *list(df._dataset.schema),
            pa.field(self._score_col, pa.float64()),
            pa.field(self._label_col, pa.int64()),
        ])

        def _iter_out():
            for orig_b, sc_b in zip(df._iter_filtered_batches(), scores_df._iter_filtered_batches()):
                mg.check_batch(orig_b, name="anomaly_ensemble.predict", extra_factor=2.0)
                sc_arr = sc_b.column(self._score_col).to_numpy(zero_copy_only=False)
                lbl_arr = (sc_arr >= self._threshold).astype(np.int64)
                arrays = [orig_b.column(c) for c in df._columns]
                arrays.append(pa.array(sc_arr, type=pa.float64()))
                arrays.append(pa.array(lbl_arr, type=pa.int64()))
                yield pa.RecordBatch.from_arrays(arrays, schema=out_schema)

        ds = Dataset.from_batches(out_schema, _iter_out(), df._new_dataset_dir())
        return CadwDataFrame(ds, memory_guard=mg, spill_dir=getattr(df, "_spill_dir", None))

    def estimate_state_bytes(self, dc=None) -> int:
        if dc is None:
            from cadw.core.models import DataChars
            dc = DataChars(n_rows=100, schema=pa.schema([]), row_size_bytes=32)
        total = _HEADER_BYTES + len(self._score_stats) * 32
        for _, det, _, _ in self._fitted_detectors:
            fn = getattr(det, "estimate_state_bytes", None)
            if callable(fn):
                try:
                    total += int(fn(dc))  # type: ignore[arg-type]
                except TypeError:
                    total += int(fn())  # type: ignore[arg-type]
        return total

    def to_dict(self) -> dict[str, Any]:
        det_payloads = []
        for name, det, sc, sign in self._fitted_detectors:
            cls = type(det)
            det_payloads.append({
                "name": name,
                "module": cls.__module__,
                "qualname": cls.__name__,
                "score_col": sc,
                "sign": sign,
                "state": det.to_dict() if hasattr(det, "to_dict") else {},
            })
        return {
            "X_cols": list(self._X_cols) if self._X_cols is not None else None,
            "weights": list(self._weights) if self._weights is not None else None,
            "combination": self._combination,
            "contamination": self._contamination,
            "random_state": self._random_state,
            "batch_size": self._batch_size,
            "score_col": self._score_col,
            "label_col": self._label_col,
            "fitted": bool(getattr(self, "_fitted_", False)),
            "detectors": det_payloads,
            "score_stats": [list(s) for s in self._score_stats],
            "threshold": self._threshold,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "AnomalyEnsemble":
        if "state" in d and isinstance(d["state"], dict):
            merged = dict(d)
            merged.update(d["state"])
            d = merged
        obj = cls(
            X_cols=d.get("X_cols"),
            weights=d.get("weights"),
            combination=d.get("combination", "mean"),
            contamination=d.get("contamination", 0.1),
            random_state=d.get("random_state", 42),
            batch_size=d.get("batch_size"),
            score_col=d.get("score_col", "anomaly_score"),
            label_col=d.get("label_col", "is_outlier"),
        )
        fitted_list: list[tuple[str, Any, str, float]] = []
        for item in d.get("detectors", []):
            mod = importlib.import_module(item["module"])
            det_cls = getattr(mod, item["qualname"])
            det = det_cls.from_dict(item.get("state", {}))
            fitted_list.append((item["name"], det, item["score_col"], float(item["sign"])))
        obj._fitted_detectors = fitted_list
        obj._score_stats = [(float(m), float(s)) for m, s in d.get("score_stats", [])]
        obj._threshold = float(d.get("threshold", 0.0))
        obj._fitted_ = bool(d.get("fitted", False))
        return obj


def fit_anomaly_ensemble(
    df,
    X_cols: Optional[Sequence[str] | str] = None,
    *,
    detectors: Optional[Sequence[tuple]] = None,
    weights: Optional[Sequence[float]] = None,
    combination: str = "mean",
    contamination: float = 0.1,
    random_state: Optional[int] = 42,
    batch_size: Optional[int] = None,
    score_col: str = "anomaly_score",
    label_col: str = "is_outlier",
    memory_guard: Optional[MemoryGuard] = None,
) -> AnomalyEnsemble:
    """Fit a heterogeneous out-of-core AnomalyEnsemble on CadwDataFrame."""
    ens = AnomalyEnsemble(
        X_cols=X_cols,
        detectors=detectors,
        weights=weights,
        combination=combination,
        contamination=contamination,
        random_state=random_state,
        batch_size=batch_size,
        score_col=score_col,
        label_col=label_col,
    )
    return ens.fit(df, memory_guard=memory_guard)


from cadw.pipeline import register_step_type as _register_step_type
_register_step_type("AnomalyEnsemble", AnomalyEnsemble)
