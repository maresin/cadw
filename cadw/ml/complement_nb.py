"""Complement Naive Bayes (Rennie et al. 2003) — out-of-core.

Promoted from internal audit prototype (DEC-058).
See J_nlp.yaml::ComplementNB card.

State: (C, V) int64 class-term counts + (C,) totals = O(C*V).
Fit: single streaming Reduce pass over COO (doc_id, term_id, count, label).
Predict: streaming argmin of complement log-likelihood.

bounded_state: true (C*V user params). Not OOC in V: refuses at guard
if C*V*8 > state_limit_bytes (honest per AI_CONSTITUTION §2 p.6).
"""
from __future__ import annotations

import sys as _sys
import warnings
from dataclasses import dataclass
from typing import Iterator, Optional

import numpy as np
import pyarrow as pa

from cadw.core.memory_guard import MemoryGuard, MemoryLimitExceeded
from cadw.dataset import Dataset
from cadw.ml._logging import log_fit
from cadw.ops.reduce import ReduceOp, reduce
from cadw.steps.base import Model


_HEADER_BYTES = 256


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


class _CNBStatsOp(ReduceOp):
    """Per-class term counts: state = (C, V) int64 dense + (C,) totals."""

    def __init__(
        self, n_classes: int, vocab_size: int, *,
        label_col: str = "label",
        term_col: str = "term_id",
        count_col: str = "count",
        memory_guard=None,
    ) -> None:
        if n_classes < 1 or vocab_size < 1:
            raise ValueError("n_classes and vocab_size must be >= 1")
        self.n_classes = int(n_classes)
        self.vocab_size = int(vocab_size)
        self.label_col = label_col
        self.term_col = term_col
        self.count_col = count_col
        self._mg = memory_guard

    def estimate_state_nbytes(self) -> int:
        return int(8 * self.n_classes * self.vocab_size
                   + 8 * self.n_classes + _HEADER_BYTES)

    def init(self):
        if self._mg is not None:
            self._mg.check_state(
                self.estimate_state_nbytes(), name="complement_nb.init")
        return {
            "counts": np.zeros((self.n_classes, self.vocab_size),
                               dtype=np.int64),
            "totals": np.zeros(self.n_classes, dtype=np.int64),
        }

    def update(self, state, batch: pa.RecordBatch):
        if batch.num_rows == 0:
            return state
        labels = np.asarray(
            batch.column(self.label_col).to_numpy(zero_copy_only=False),
            dtype=np.int64)
        terms = np.asarray(
            batch.column(self.term_col).to_numpy(zero_copy_only=False),
            dtype=np.int64)
        cnts = np.asarray(
            batch.column(self.count_col).to_numpy(zero_copy_only=False),
            dtype=np.int64)
        valid = ((labels >= 0) & (labels < self.n_classes)
                 & (terms >= 0) & (terms < self.vocab_size))
        if not valid.all():
            labels = labels[valid]; terms = terms[valid]; cnts = cnts[valid]
        if labels.size == 0:
            return state
        idx = labels * self.vocab_size + terms
        np.add.at(state["counts"].reshape(-1), idx, cnts)
        np.add.at(state["totals"], labels, cnts)
        return state

    def merge(self, a, b):
        return {
            "counts": a["counts"] + b["counts"],
            "totals": a["totals"] + b["totals"],
        }

    def state_nbytes(self, state) -> int:
        return int(state["counts"].nbytes + state["totals"].nbytes
                   + _HEADER_BYTES)

    def finalize(self, state):
        return state

@dataclass
class ComplementNBModel:
    classes_: np.ndarray               # (C,) int64
    feature_log_prob_: np.ndarray      # (C, V) f64
    class_log_prior_: np.ndarray       # (C,) f64
    class_totals_: np.ndarray          # (C,) int64
    vocab_size_: int
    n_classes_: int
    alpha_: float

    def state_nbytes(self) -> int:
        return int(self.feature_log_prob_.nbytes
                   + self.class_log_prior_.nbytes
                   + self.class_totals_.nbytes
                   + self.classes_.nbytes
                   + _HEADER_BYTES)

    def predict_batches(
        self,
        df, *,
        term_col: str = "term_id",
        count_col: str = "count",
        doc_col: str = "doc_id",
        batch_size: int | None = None,
        memory_guard=None,
    ) -> Iterator[pa.RecordBatch]:
        """Stream per-batch predicted labels (argmin complement score)."""
        mg = memory_guard or df._memory_guard
        V = self.vocab_size_
        log_prior = self.class_log_prior_
        log_prob = self.feature_log_prob_
        for batch in df._iter_filtered_batches(batch_size=batch_size):
            if batch.num_rows == 0:
                continue
            n = batch.num_rows
            mg.check_state(n * V * 8, name="complement_nb.predict_batch")
            terms = np.asarray(
                batch.column(term_col).to_numpy(zero_copy_only=False),
                dtype=np.int64)
            cnts = np.asarray(
                batch.column(count_col).to_numpy(zero_copy_only=False),
                dtype=np.float64)
            if doc_col in batch.schema.names:
                doc_ids = np.asarray(
                    batch.column(doc_col).to_numpy(zero_copy_only=False),
                    dtype=np.int64)
            else:
                doc_ids = np.zeros(terms.shape[0], dtype=np.int64)
            n_docs = int(doc_ids.max()) + 1 if doc_ids.size else 0
            X = np.zeros((n_docs, V), dtype=np.float64)
            np.add.at(X, (doc_ids, terms), cnts)
            scores = X @ log_prob.T + log_prior
            pred = np.argmin(scores, axis=1).astype(np.int64)
            yield pa.RecordBatch.from_arrays(
                [pa.array(pred, type=pa.int64())],
                names=["predicted_label"],
            )


def _infer_class_vocab(
    df, *, label_col: str, term_col: str,
    n_classes: Optional[int], vocab_size: Optional[int],
    sample_bs: int = 2000,
) -> tuple[int, int]:
    """Sample first batch -> infer missing (n_classes, vocab_size)."""
    try:
        first = next(df._iter_filtered_batches(batch_size=sample_bs))
    except StopIteration:
        raise ValueError("complement_nb: empty dataframe")
    labels = first.column(label_col).to_numpy(zero_copy_only=False)
    terms = first.column(term_col).to_numpy(zero_copy_only=False)
    if n_classes is None:
        if len(labels) == 0:
            raise ValueError("complement_nb: empty label column")
        n_classes = int(np.max(labels)) + 1
        seen = len(np.unique(labels))
        if seen < n_classes * 0.5:
            warnings.warn(
                f"n_classes inferred as {n_classes} from first batch of "
                f"{first.num_rows} rows, but only {seen} distinct labels "
                f"seen. Pass n_classes explicitly if known.",
                stacklevel=4,
            )
    if vocab_size is None:
        if len(terms) == 0:
            raise ValueError("complement_nb: empty term column")
        vocab_size = int(np.max(terms)) + 1
        seen = len(np.unique(terms))
        if seen < vocab_size * 0.5:
            warnings.warn(
                f"vocab_size inferred as {vocab_size} from first batch of "
                f"{first.num_rows} rows, but only {seen} distinct terms "
                f"seen. Pass vocab_size explicitly if known.",
                stacklevel=4,
            )
    return int(n_classes), int(vocab_size)


def _resolve_batch_size(mg, C: int, V: int) -> int:
    """Auto-derive batch_size from guard budget."""
    from cadw.core.yaml_formula_model import estimate_card_state_bytes
    from cadw.core.models import DataChars
    state_bytes = estimate_card_state_bytes(
        "fit_complement_nb",
        DataChars(n_rows=1, row_size_bytes=24, schema=pa.schema([pa.field("t", pa.int64())])),
        n_classes=C,
        vocab_size=V,
    )
    avail = mg.available_bytes() if callable(mg.available_bytes) else mg.available_bytes
    budget = int(avail) - state_bytes  # type: ignore[arg-type]
    if budget < 64:
        raise MemoryLimitExceeded(
            f"complement_nb: state {state_bytes} B (C={C}, V={V}) exceeds "
            f"guard budget {avail} B. Increase memory_guard "
            f"or reduce (n_classes, vocab_size)."
        )
    per_row = 5 * 8
    return max(1, int(budget // per_row))

class ComplementNB(Model):
    """Complement Naive Bayes classifier step (Rennie et al. 2003) (Pattern A — inline).

    - fit(df, target=None) -> self: single-pass streaming Reduce over COO
      (term_col, count_col, label_col) to learn complement feature_log_prob_
      and class_log_prior_.
    - predict(df) -> CadwDataFrame: streams per-row complement argmin scores
      and appends `{output_col}` (int64) out-of-core.
    - to_dict() / from_dict(d) — JSON-compatible state serialization.
    """
    is_barrier = True
    cadw_function = "fit_complement_nb"

    __slots__ = (
        "_label_col",
        "_term_col",
        "_count_col",
        "_n_classes_init",
        "_vocab_size_init",
        "_alpha",
        "_batch_size",
        "_output_col",
        "_classes",
        "_feature_log_prob",
        "_class_log_prior",
        "_class_totals",
        "_vocab_size",
        "_n_classes",
    )

    def __init__(
        self,
        label_col: Optional[str] = "label",
        *,
        term_col: str = "term_id",
        count_col: str = "count",
        n_classes: Optional[int] = None,
        vocab_size: Optional[int] = None,
        alpha: float = 1.0,
        batch_size: Optional[int] = None,
        output_col: str = "predicted_label",
    ) -> None:
        if float(alpha) <= 0:
            raise ValueError(f"ComplementNB: alpha must be > 0, got {alpha}")
        self._label_col: Optional[str] = label_col
        self._term_col = str(term_col)
        self._count_col = str(count_col)
        self._n_classes_init: Optional[int] = (
            int(n_classes) if n_classes is not None else None
        )
        self._vocab_size_init: Optional[int] = (
            int(vocab_size) if vocab_size is not None else None
        )
        self._alpha = float(alpha)
        self._batch_size = batch_size
        self._output_col = str(output_col)

        self._classes: Optional[np.ndarray] = None
        self._feature_log_prob: Optional[np.ndarray] = None
        self._class_log_prior: Optional[np.ndarray] = None
        self._class_totals: Optional[np.ndarray] = None
        self._vocab_size: int = 0
        self._n_classes: int = 0

    @property
    def classes_(self) -> Optional[np.ndarray]:
        return self._classes

    @property
    def feature_log_prob_(self) -> Optional[np.ndarray]:
        return self._feature_log_prob

    @property
    def class_log_prior_(self) -> Optional[np.ndarray]:
        return self._class_log_prior

    @property
    def class_totals_(self) -> Optional[np.ndarray]:
        return self._class_totals

    @property
    def vocab_size_(self) -> int:
        return self._vocab_size

    @property
    def n_classes_(self) -> int:
        return self._n_classes

    def _resolve_label_col(self, df, target=None) -> str:
        col = self._label_col if self._label_col is not None else target
        if col is None:
            raise ValueError("ComplementNB: label_col (or target) is required")
        if col not in df._columns:
            raise KeyError(f"ComplementNB: column {col!r} not in {df._columns}")
        return col

    def fit(self, df, target=None, *, memory_guard: Optional[MemoryGuard] = None):
        lbl_col = self._resolve_label_col(df, target=target)
        self._label_col = lbl_col
        for c in (self._term_col, self._count_col):
            if c not in df._columns:
                raise KeyError(f"ComplementNB: column {c!r} not in {df._columns}")

        mg = (
            memory_guard
            if memory_guard is not None
            else getattr(df, "_memory_guard", None)
        )
        if mg is None:
            mg = MemoryGuard(max_memory_mb=512)

        C, V = _infer_class_vocab(
            df,
            label_col=lbl_col,
            term_col=self._term_col,
            n_classes=self._n_classes_init,
            vocab_size=self._vocab_size_init,
        )
        est = 8 * C * V + 8 * C + _HEADER_BYTES
        if est > mg.state_limit_bytes:
            raise MemoryLimitExceeded(
                f"ComplementNB: dense C*V state ({est} B) > state_limit "
                f"({mg.state_limit_bytes} B); use smaller vocab or spill "
                f"variant (v0.9.144+)."
            )
        mg.check_state(est, name="complement_nb.preflight")

        bs = self._batch_size
        if bs is None:
            bs = _resolve_batch_size(mg, C, V)

        op = _CNBStatsOp(
            C,
            V,
            label_col=lbl_col,
            term_col=self._term_col,
            count_col=self._count_col,
            memory_guard=mg,
        )
        stats = reduce(
            df._iter_filtered_batches(batch_size=bs), op, mg, log=False
        )
        counts = stats["counts"]
        totals = stats["totals"]
        col_total = counts.sum(axis=0)
        grand_total = int(totals.sum())
        comp_counts = col_total[None, :] - counts
        comp_total = grand_total - totals
        w = np.log(
            (self._alpha + comp_counts)
            / (self._alpha * V + comp_total[:, None])
        )
        class_log_prior = np.log(
            np.maximum(totals, 1) / max(grand_total, 1)
        )

        self._classes = np.arange(C, dtype=np.int64)
        self._feature_log_prob = w.astype(np.float64)
        self._class_log_prior = class_log_prior.astype(np.float64)
        self._class_totals = totals.copy()
        self._vocab_size = int(V)
        self._n_classes = int(C)
        self._fitted_ = True

        try:
            log_fit("complement_nb", state_bytes=self.state_bytes())
        except Exception:
            pass
        return self

    def predict(self, df):
        assert self._class_log_prior is not None and self._feature_log_prob is not None
        self._ensure_ready_for("predict")
        assert self._class_log_prior is not None and self._feature_log_prob is not None
        self._ensure_input_columns(
            [self._term_col, self._count_col], df._columns, operation="predict"
        )
        orig_schema = df._dataset.schema
        assert orig_schema is not None
        out_fields = [orig_schema.field(c) for c in df._columns]
        out_fields.append(pa.field(self._output_col, pa.int64(), nullable=True))
        out_schema = pa.schema(out_fields)

        t_col = self._term_col
        c_col = self._count_col
        V = self._vocab_size
        log_prob = self._feature_log_prob
        log_prior = self._class_log_prior
        mg = getattr(df, "_memory_guard", None)

        def _iter_pred():
            for b in df._iter_filtered_batches(batch_size=self._batch_size):
                if mg is not None and hasattr(mg, "check_batch"):
                    mg.check_batch(b, name="complement_nb.predict", extra_factor=2.0)
                terms = np.asarray(
                    b.column(t_col).to_numpy(zero_copy_only=False),
                    dtype=np.int64,
                )
                cnts = np.asarray(
                    b.column(c_col).to_numpy(zero_copy_only=False),
                    dtype=np.float64,
                )
                n = len(terms)
                pred = np.zeros(n, dtype=np.int64)
                if n > 0:
                    valid = (terms >= 0) & (terms < V) & ~np.isnan(cnts)
                    scores = np.broadcast_to(log_prior, (n, len(log_prior))).copy()
                    if valid.any():
                        scores[valid] += (
                            cnts[valid, None] * log_prob[:, terms[valid]].T
                        )
                    pred = np.argmin(scores, axis=1).astype(np.int64)
                arrays = [b.column(c) for c in df._columns]
                arrays.append(pa.array(pred, type=pa.int64()))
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

        C = self._n_classes if self._n_classes > 0 else (self._n_classes_init or 2)
        V = self._vocab_size if self._vocab_size > 0 else (self._vocab_size_init or 100)
        return int(
            estimate_card_state_bytes(
                "fit_complement_nb",
                dc,
                n_classes=int(C),
                vocab_size=int(V),
            )
        )

    def state_bytes(self) -> int:
        if self._feature_log_prob is None:
            return 0
        return (
            _state_bytes_recursive(self._label_col)
            + _state_bytes_recursive(self._term_col)
            + _state_bytes_recursive(self._count_col)
            + _state_bytes_recursive(self._classes)
            + _state_bytes_recursive(self._feature_log_prob)
            + _state_bytes_recursive(self._class_log_prior)
            + _state_bytes_recursive(self._class_totals)
        )

    def to_dict(self) -> dict:
        return {
            "label_col": self._label_col,
            "term_col": self._term_col,
            "count_col": self._count_col,
            "n_classes": self._n_classes if self._n_classes > 0 else self._n_classes_init,
            "vocab_size": self._vocab_size if self._vocab_size > 0 else self._vocab_size_init,
            "alpha": self._alpha,
            "batch_size": self._batch_size,
            "output_col": self._output_col,
            "classes": self._classes.tolist() if self._classes is not None else None,
            "feature_log_prob": (
                self._feature_log_prob.tolist()
                if self._feature_log_prob is not None
                else None
            ),
            "class_log_prior": (
                self._class_log_prior.tolist()
                if self._class_log_prior is not None
                else None
            ),
            "class_totals": (
                self._class_totals.tolist()
                if self._class_totals is not None
                else None
            ),
            "fitted": bool(self._fitted_),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "ComplementNB":
        obj = cls(
            label_col=d.get("label_col", "label"),
            term_col=d.get("term_col", "term_id"),
            count_col=d.get("count_col", "count"),
            n_classes=d.get("n_classes"),
            vocab_size=d.get("vocab_size"),
            alpha=d.get("alpha", 1.0),
            batch_size=d.get("batch_size"),
            output_col=d.get("output_col", "predicted_label"),
        )
        if d.get("fitted") and d.get("feature_log_prob") is not None:
            obj._classes = np.asarray(d["classes"], dtype=np.int64)
            obj._feature_log_prob = np.asarray(d["feature_log_prob"], dtype=np.float64)
            obj._class_log_prior = np.asarray(d["class_log_prior"], dtype=np.float64)
            obj._class_totals = np.asarray(d["class_totals"], dtype=np.int64)
            obj._n_classes = int(len(obj._classes))
            obj._vocab_size = int(obj._feature_log_prob.size // max(1, obj._n_classes))
            obj._fitted_ = True
        return obj


def fit_complement_nb(
    df, *,
    label_col: str = "label",
    term_col: str = "term_id",
    count_col: str = "count",
    n_classes: Optional[int] = None,
    vocab_size: Optional[int] = None,
    alpha: float = 1.0,
    memory_guard=None,
    batch_size: int | None = None,
) -> ComplementNBModel:
    """Fit Complement NB on COO doc-term matrix with per-doc labels.

    Compatibility wrapper around ComplementNB step.
    """
    step = ComplementNB(
        label_col=label_col,
        term_col=term_col,
        count_col=count_col,
        n_classes=n_classes,
        vocab_size=vocab_size,
        alpha=alpha,
        batch_size=batch_size,
    )
    step.fit(df, memory_guard=memory_guard)
    assert step.classes_ is not None and step.feature_log_prob_ is not None and step.class_log_prior_ is not None and step.class_totals_ is not None
    return ComplementNBModel(
        classes_=step.classes_,
        feature_log_prob_=step.feature_log_prob_,
        class_log_prior_=step.class_log_prior_,
        class_totals_=step.class_totals_,
        vocab_size_=step.vocab_size_,
        n_classes_=step.n_classes_,
        alpha_=float(alpha),
    )


def _register_complement_nb():
    """Register ComplementNB with Pipeline step registry."""
    try:
        from cadw.pipeline import register_step_type
    except Exception:
        return
    try:
        register_step_type(ComplementNB.__name__, ComplementNB)
    except Exception:
        pass


_register_complement_nb()
