"""Fairness metrics (D.1.4, Phase D, v0.9.35).

Group-wise confusion-matrix metrics from a single streaming pass:
demographic parity (DP), equal opportunity (EO, = TPR gap), FPR gap,
disparate impact.

Reference: Hardt, Price, Srebro, *Equality of Opportunity in
Supervised Learning*, NeurIPS 2016 (arXiv:1610.02413); fairlearn
`MetricFrame` formulas (BSD). See docs + .pingis/algorithm_notes/
d1_4_fairness.md.

Design: one Reduce-style pass. Per batch we build 0/1 masks and
`group_by(sensitive).aggregate(sum)` in Arrow — no row loops, no
.to_pylist() over rows. State is a per-group 4-counter dict, O(K)
with K = number of sensitive groups, independent of N.
"""
from __future__ import annotations

import sys as _sys
from typing import Optional

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from cadw.core.memory_guard import MemoryGuard
from cadw.dataset import Dataset
from cadw.ml._logging import log_fit
from cadw.steps.base import Model


_GROUP_OVERHEAD = 160  # bytes per group entry (dict + list + str key)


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


class FairnessReport:
    """Per-group confusion counts + fairness gaps."""

    def __init__(self, groups: dict, metrics: dict, n: int):
        self.groups = groups
        self.metrics = metrics
        self.n_ = int(n)
        self.fitted_ = True

    def to_dict(self) -> dict:
        return {
            "n": self.n_,
            "groups": {str(k): dict(v) for k, v in self.groups.items()},
            "metrics": dict(self.metrics),
        }

    def state_nbytes(self) -> int:
        return len(self.groups) * _GROUP_OVERHEAD

    def __repr__(self) -> str:
        m = self.metrics
        return (
            f"FairnessReport(groups={len(self.groups)}, "
            f"dp={m.get('demographic_parity_difference'):.4f}, "
            f"eo={m.get('equal_opportunity_difference'):.4f})"
        )


def _binary_int(b, col: str, extra: float) -> pa.Array:
    """Validate a 0/1 column and return int64 mask-ready array."""
    arr = b.column(col)
    if not (
        pa.types.is_integer(arr.type)
        or pa.types.is_floating(arr.type)
        or pa.types.is_boolean(arr.type)
    ):
        raise TypeError(
            f"fairness: column {col!r} must be numeric/bool; got {arr.type}"
        )
    if pa.types.is_boolean(arr.type):
        arr = arr.cast(pa.int64())
    else:
        arr = arr.cast(pa.int64(), safe=False)
    if arr.null_count:
        raise ValueError(
            f"fairness: column {col!r} has nulls; fill or filter first"
        )
    mm = pc.min_max(arr)
    lo, hi = mm["min"].as_py(), mm["max"].as_py()
    if lo < 0 or hi > 1:
        raise ValueError(
            f"fairness: column {col!r} must be binary 0/1; got [{lo}, {hi}]"
        )
    return arr


def _iter_group_counts(df, cols, mg, batch_size: Optional[int] = None):
    """Yield per-batch (group_value -> [tn, fp, fn, tp]) dicts."""
    sens, yt_col, yp_col = cols
    for b in df._iter_filtered_batches(batch_size=batch_size):
        if mg is not None and hasattr(mg, "check_batch"):
            mg.check_batch(b, name="fairness.batch", extra_factor=3.0)
        yt = _binary_int(b, yt_col, 2.0)
        yp = _binary_int(b, yp_col, 2.0)
        s = b.column(sens)
        if s.null_count:
            raise ValueError(f"fairness: sensitive column {sens!r} has nulls")
        tp = pc.and_(pc.equal(yt, pa.scalar(1, pa.int64())), pc.equal(yp, pa.scalar(1, pa.int64()))).cast(pa.int64())
        fp = pc.and_(pc.equal(yt, pa.scalar(0, pa.int64())), pc.equal(yp, pa.scalar(1, pa.int64()))).cast(pa.int64())
        fn = pc.and_(pc.equal(yt, pa.scalar(1, pa.int64())), pc.equal(yp, pa.scalar(0, pa.int64()))).cast(pa.int64())
        tn = pc.and_(pc.equal(yt, pa.scalar(0, pa.int64())), pc.equal(yp, pa.scalar(0, pa.int64()))).cast(pa.int64())
        tbl = pa.table({"g": s, "tp": tp, "fp": fp, "fn": fn, "tn": tn})
        agg = tbl.group_by("g").aggregate([
            ("tn", "sum"), ("fp", "sum"), ("fn", "sum"), ("tp", "sum"),
        ])
        gcol = agg.column("g")
        vals = {
            name: agg.column(name + "_sum").to_numpy(zero_copy_only=False)
            for name in ("tn", "fp", "fn", "tp")
        }
        keys = gcol.to_pylist()
        out = {}
        for i, k in enumerate(keys):
            out[k] = [
                int(vals["tn"][i]),
                int(vals["fp"][i]),
                int(vals["fn"][i]),
                int(vals["tp"][i]),
            ]
        yield out

class FairnessAudit(Model):
    """Group-wise fairness audit step (DP / EO / FPR gap / DI) (Pattern A — inline).

    - fit(df, target=None) -> self: single-pass streaming Arrow group_by
      aggregation over `sensitive_col`, `y_true_col` (or `target`), and
      `y_pred_col`, storing per-group confusion counts and fairness gaps.
    - predict(df) -> CadwDataFrame: streams batches and appends `{output_col}`
      (float64 primary fairness metric) out-of-core.
    - to_dict() / from_dict(d) — JSON-compatible state serialization.
    """
    is_barrier = True
    cadw_function = "fairness_metrics"

    __slots__ = (
        "_sensitive_col",
        "_y_true_col",
        "_y_pred_col",
        "_metric_key",
        "_batch_size",
        "_output_col",
        "_groups",
        "_metrics",
        "_n_rows",
    )

    def __init__(
        self,
        sensitive_col: str = "sensitive",
        y_true_col: Optional[str] = None,
        y_pred_col: str = "y_pred",
        *,
        metric_key: str = "demographic_parity_difference",
        batch_size: Optional[int] = None,
        output_col: str = "fairness_dp_diff",
    ) -> None:
        self._sensitive_col = str(sensitive_col)
        self._y_true_col: Optional[str] = y_true_col
        self._y_pred_col = str(y_pred_col)
        self._metric_key = str(metric_key)
        self._batch_size = batch_size
        self._output_col = str(output_col)

        self._groups: dict = {}
        self._metrics: dict[str, float] = {}
        self._n_rows: int = 0

    @property
    def groups_(self) -> dict:
        return {k: dict(v) for k, v in self._groups.items()}

    @property
    def metrics_(self) -> dict[str, float]:
        return dict(self._metrics)

    @property
    def n_rows_(self) -> int:
        return self._n_rows

    def _resolve_cols(self, df, target=None) -> tuple[str, str, str]:
        yt_c = self._y_true_col if self._y_true_col is not None else target
        if yt_c is None:
            raise ValueError("FairnessAudit: y_true_col (or target) is required")
        for c, lbl in (
            (self._sensitive_col, "sensitive_col"),
            (yt_c, "y_true_col"),
            (self._y_pred_col, "y_pred_col"),
        ):
            if c not in df._columns:
                raise KeyError(f"fairness: {lbl} {c!r} not in {df._columns}")
        return self._sensitive_col, yt_c, self._y_pred_col

    def fit(self, df, target=None, *, memory_guard: Optional[MemoryGuard] = None):
        sens_c, yt_c, yp_c = self._resolve_cols(df, target=target)
        self._y_true_col = yt_c
        mg = memory_guard if memory_guard is not None else getattr(df, "_memory_guard", None)

        acc: dict = {}
        n_total = 0
        for part in _iter_group_counts(
            df, (sens_c, yt_c, yp_c), mg, batch_size=self._batch_size
        ):
            for k, v in part.items():
                cur = acc.get(k)
                if cur is None:
                    acc[k] = v
                else:
                    for j in range(4):
                        cur[j] += v[j]
            n_total += sum(sum(v) for v in part.values())
            if mg is not None and hasattr(mg, "check_state"):
                mg.check_state(
                    len(acc) * _GROUP_OVERHEAD, name="fairness.groups"
                )
        if not acc:
            raise ValueError("fairness: no rows")

        groups: dict = {}
        for k in sorted(acc, key=lambda x: str(x)):
            tn, fp, fn, tp = acc[k]
            n = tn + fp + fn + tp
            pos = tp + fn
            neg = tn + fp
            groups[k] = {
                "n": n,
                "tn": tn,
                "fp": fp,
                "fn": fn,
                "tp": tp,
                "ppr": (tp + fp) / n if n else float("nan"),
                "tpr": tp / pos if pos else float("nan"),
                "fpr": fp / neg if neg else float("nan"),
            }

        ppr = np.array([g["ppr"] for g in groups.values()], dtype=float)
        tpr = np.array([g["tpr"] for g in groups.values()], dtype=float)
        fpr = np.array([g["fpr"] for g in groups.values()], dtype=float)
        metrics = {
            "demographic_parity_difference": float(
                np.nanmax(ppr) - np.nanmin(ppr)
            ),
            "equal_opportunity_difference": float(
                np.nanmax(tpr) - np.nanmin(tpr)
            ),
            "tpr_gap": float(np.nanmax(tpr) - np.nanmin(tpr)),
            "fpr_gap": float(np.nanmax(fpr) - np.nanmin(fpr)),
        }
        hi = float(np.nanmax(ppr))
        metrics["disparate_impact"] = (
            float(np.nanmin(ppr) / hi) if hi > 0 else float("nan")
        )

        self._groups = groups
        self._metrics = metrics
        self._n_rows = int(n_total)
        self._fitted_ = True

        try:
            log_fit("fairness", state_bytes=self.state_bytes())
        except Exception:
            pass
        return self

    def predict(self, df):
        self._ensure_ready_for("predict")
        self._ensure_input_columns(
            [self._sensitive_col, self._y_pred_col],
            df._columns,
            operation="predict",
        )
        val = float(self._metrics.get(self._metric_key, 0.0))

        orig_schema = df._dataset.schema
        assert orig_schema is not None
        out_fields = [orig_schema.field(c) for c in df._columns]
        out_fields.append(pa.field(self._output_col, pa.float64(), nullable=True))
        out_schema = pa.schema(out_fields)

        mg = getattr(df, "_memory_guard", None)

        def _iter_out():
            for b in df._iter_filtered_batches(batch_size=self._batch_size):
                if mg is not None and hasattr(mg, "check_batch"):
                    mg.check_batch(b, name="fairness.predict", extra_factor=2.0)
                m = b.num_rows
                arrays = [b.column(c) for c in df._columns]
                arrays.append(
                    pa.array(np.full(m, val, dtype=np.float64), type=pa.float64())
                )
                yield pa.RecordBatch.from_arrays(arrays, schema=out_schema)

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

        k_groups = max(len(self._groups), 2)
        try:
            return int(
                estimate_card_state_bytes(
                    "fairness_metrics", dc, n_groups=k_groups
                )
            )
        except KeyError:
            return int(k_groups * _GROUP_OVERHEAD + 128)

    def state_bytes(self) -> int:
        if not self._fitted_:
            return 0
        return (
            _state_bytes_recursive(self._sensitive_col)
            + _state_bytes_recursive(self._y_true_col)
            + _state_bytes_recursive(self._y_pred_col)
            + len(self._groups) * _GROUP_OVERHEAD
            + 64
        )

    def to_dict(self) -> dict:
        return {
            "sensitive_col": self._sensitive_col,
            "y_true_col": self._y_true_col,
            "y_pred_col": self._y_pred_col,
            "metric_key": self._metric_key,
            "batch_size": self._batch_size,
            "output_col": self._output_col,
            "n_rows": self._n_rows,
            "groups": {str(k): dict(v) for k, v in self._groups.items()},
            "metrics": dict(self._metrics),
            "fitted": bool(self._fitted_),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "FairnessAudit":
        obj = cls(
            sensitive_col=d.get("sensitive_col", "sensitive"),
            y_true_col=d.get("y_true_col"),
            y_pred_col=d.get("y_pred_col", "y_pred"),
            metric_key=d.get("metric_key", "demographic_parity_difference"),
            batch_size=d.get("batch_size"),
            output_col=d.get("output_col", "fairness_dp_diff"),
        )
        if d.get("fitted"):
            obj._n_rows = int(d.get("n_rows", 0))
            obj._groups = {
                str(k): dict(v) for k, v in d.get("groups", {}).items()
            }
            obj._metrics = {
                str(k): float(v) for k, v in d.get("metrics", {}).items()
            }
            obj._fitted_ = True
        return obj


def fairness_metrics(
    df,
    *,
    sensitive_col: str,
    y_true_col: str,
    y_pred_col: str,
    memory_guard: Optional[MemoryGuard] = None,
) -> FairnessReport:
    """Streaming group fairness metrics (DP / EO / TPR gap / FPR gap).

    Compatibility wrapper around FairnessAudit step.
    """
    step = FairnessAudit(
        sensitive_col=sensitive_col,
        y_true_col=y_true_col,
        y_pred_col=y_pred_col,
    )
    step.fit(df, memory_guard=memory_guard)
    return FairnessReport(step.groups_, step.metrics_, step.n_rows_)


def _register_fairness():
    """Register FairnessAudit with Pipeline step registry."""
    try:
        from cadw.pipeline import register_step_type
    except Exception:
        return
    try:
        register_step_type(FairnessAudit.__name__, FairnessAudit)
    except Exception:
        pass


_register_fairness()
