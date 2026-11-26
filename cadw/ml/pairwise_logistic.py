"""Pairwise logistic LTR (RankNet, Burges et al. 2005).

Reference: Burges, Shaked, Renshaw, Lazier, Deeds, Hamilton, Hullender
(2005). Learning to rank using gradient descent. ICML.

Fit: per-query SGD on pairwise logistic loss.
  s_i = coef·x_i, P_ij = sigmoid(sigma*(s_i - s_j))
  dL/dcoef += (1 - P_ij) * (x_i - x_j) for y_i > y_j

  Equivalent to coef -= lr * (X_q.T @ ranknet_grad(s_q, y_q, sigma)) / n_q
  where ranknet_grad returns per-item gradient of pairwise loss.

OOC:
  state  = coef_(d)*f64 + 256B header  (O(d) hyperparam, not n)
  fit    = O(max_query_size * d)  per-query X_q + scores + grad
         + O(batch * row_size)  sorted-stream read transient
  predict = O(n_total * f64) output materialized (predict_batched:
            false, honest; guard.check_state before np.empty)

Query grouping: external_sort by qid (P20 precedent fit_lambdamart).
Each query group iterated as one unit; max_query_size guards against
pathological giant queries (refuses cleanly at guard, honest).
"""
from __future__ import annotations

from dataclasses import dataclass
import shutil
import tempfile
from typing import Optional, Sequence

import numpy as np
import pyarrow as pa

from cadw.core.memory_guard import MemoryGuard, MemoryLimitExceeded
from cadw.dataset import Dataset
from cadw.io.batch_reader import ArrowIPCBatchReader
from cadw.ml._logging import log_fit
from cadw.ml._ltr_common import ranknet_grad
from cadw.ops.batch import batch_to_float64_matrix as _stack_X
from cadw.ops.sort import external_sort
from cadw.steps.base import Model


_MAX_QUERY_SIZE_DEFAULT = 1000
_MERGE_FAN_IN_DEFAULT = 4
_SORT_READ_BATCH_DEFAULT = 500


def _iter_query_groups(sorted_path, qid_col, cols, mg):
    """Yield (qid, X_q, y_q) per query from a sorted stream."""
    X_cols = cols[2:]
    reader = ArrowIPCBatchReader(str(sorted_path), columns=cols)
    pending_qid = None
    pending_X = []
    pending_y = []

    def _flush(qid, Xs, ys):
        if not Xs:
            return None
        X_q = np.concatenate(Xs, axis=0) if len(Xs) > 1 else Xs[0]
        y_q = np.concatenate(ys, axis=0) if len(ys) > 1 else ys[0]
        return (qid, X_q, y_q)

    try:
        for b in reader:
            if mg is not None and hasattr(mg, "check_batch"):
                mg.check_batch(b, name="pairwise_logistic.group_batch",
                               extra_factor=2.5)
            qids = b.column(qid_col).to_numpy(zero_copy_only=False)
            y = b.column(cols[1]).cast(
                pa.float64(), safe=False).to_numpy(zero_copy_only=False)
            X = _stack_X(b, X_cols)
            if qids.size == 0:
                continue
            boundaries = [0]
            diffs = np.flatnonzero(qids[1:] != qids[:-1]) + 1
            boundaries.extend(diffs.tolist())
            boundaries.append(qids.size)
            for i in range(len(boundaries) - 1):
                s, e = boundaries[i], boundaries[i + 1]
                qid = qids[s]
                if pending_qid is not None and qid != pending_qid:
                    out = _flush(pending_qid, pending_X, pending_y)
                    if out is not None:
                        yield out
                    pending_X = []
                    pending_y = []
                pending_qid = qid
                pending_X.append(X[s:e])
                pending_y.append(y[s:e])
        if pending_qid is not None and pending_X:
            out = _flush(pending_qid, pending_X, pending_y)
            if out is not None:
                yield out
    finally:
        reader.close()


@dataclass
class PairwiseLogisticModel:
    """RankNet linear scorer. State = coef_(d)*f64 + 256B."""
    coef_: np.ndarray
    feature_names_: list
    query_col_: str
    relevance_col_: str
    sigma_: float
    lr_: float
    n_epochs_: int
    n_queries_: int
    max_query_size_: int
    final_loss_: float

    def state_nbytes(self) -> int:
        return int(self.coef_.nbytes + 256)

    def predict(self, df, *, memory_guard: Optional[MemoryGuard] = None,
                batch_size: Optional[int] = None):
        """Score each row: returns CadwDataFrame {relevance_col}_score."""
        from cadw import CadwDataFrame
        mg = memory_guard or df._memory_guard
        for c in self.feature_names_:
            if c not in df._columns:
                raise KeyError(f"predict: column {c!r} not in df")
        n_total = int(df.count())
        if mg is not None and hasattr(mg, "check_state"):
            mg.check_state(n_total * 8 + 256,
                           name="pairwise_logistic.predict_output")
        out = np.empty(n_total, dtype=np.float64)
        off = 0
        _bs = batch_size if batch_size is not None else 1000
        for b in df._iter_filtered_batches(batch_size=_bs):
            if mg is not None and hasattr(mg, "check_batch"):
                mg.check_batch(b, name="pairwise_logistic.predict",
                               extra_factor=2.0)
            X = _stack_X(b, self.feature_names_)
            out[off:off + b.num_rows] = X @ self.coef_
            off += b.num_rows
        if off != n_total:
            out = out[:off]
        return CadwDataFrame.from_table(
            pa.table({f"{self.relevance_col_}_score":
                      pa.array(out, type=pa.float64())}),
            memory_guard=mg)

def fit_pairwise_logistic(
    df,
    X_cols: "str | Sequence[str]",
    qid_col: str,
    relevance_col: str,
    *,
    sigma: float = 1.0,
    n_epochs: int = 20,
    lr: float = 0.01,
    max_query_size: int = _MAX_QUERY_SIZE_DEFAULT,
    merge_fan_in: int = _MERGE_FAN_IN_DEFAULT,
    sort_read_batch_size: int = _SORT_READ_BATCH_DEFAULT,
    phase1_buffer_bytes: "int | None" = None,
    memory_guard: Optional[MemoryGuard] = None,
    batch_size: "int | None" = None,
) -> PairwiseLogisticModel:
    """Fit RankNet (pairwise logistic on preference pairs), OOC in n."""
    if isinstance(X_cols, str):
        X_cols = [X_cols]
    X_cols = list(X_cols)
    if not X_cols:
        raise ValueError("fit_pairwise_logistic: X_cols is empty")
    if qid_col in X_cols or relevance_col in X_cols:
        raise ValueError(
            f"fit_pairwise_logistic: {qid_col!r} or {relevance_col!r} "
            f"must not be in X_cols")
    if qid_col == relevance_col:
        raise ValueError(
            "fit_pairwise_logistic: qid_col == relevance_col")
    if sigma <= 0:
        raise ValueError(
            f"fit_pairwise_logistic: sigma > 0; got {sigma}")
    if n_epochs < 1:
        raise ValueError(
            f"fit_pairwise_logistic: n_epochs >= 1; got {n_epochs}")
    if lr <= 0:
        raise ValueError(
            f"fit_pairwise_logistic: lr > 0; got {lr}")
    if max_query_size < 2:
        raise ValueError(
            f"fit_pairwise_logistic: max_query_size >= 2; got {max_query_size}")
    if merge_fan_in < 2:
        raise ValueError(
            f"fit_pairwise_logistic: merge_fan_in >= 2; got {merge_fan_in}")
    if sort_read_batch_size < 1:
        raise ValueError(
            f"fit_pairwise_logistic: sort_read_batch_size >= 1; "
            f"got {sort_read_batch_size}")
    if phase1_buffer_bytes is not None and phase1_buffer_bytes < 1:
        raise ValueError(
            f"fit_pairwise_logistic: phase1_buffer_bytes >= 1; "
            f"got {phase1_buffer_bytes}")

    for c in X_cols + [qid_col, relevance_col]:
        if c not in df.columns:
            raise KeyError(f"fit_pairwise_logistic: column {c!r} not in df")

    schema = df._dataset.schema
    assert schema is not None
    for c in X_cols:
        t = schema.field(c).type
        if not (pa.types.is_integer(t) or pa.types.is_floating(t)):
            raise TypeError(
                f"fit_pairwise_logistic: X column {c!r} has type {t}; "
                f"numeric required")
    for c in [qid_col, relevance_col]:
        t = schema.field(c).type
        if not (pa.types.is_integer(t) or pa.types.is_floating(t)):
            raise TypeError(
                f"fit_pairwise_logistic: {c!r} has type {t}; "
                f"numeric required")

    mg = memory_guard or df._memory_guard
    if mg is None:
        mg = MemoryGuard(max_memory_mb=64)
    d = len(X_cols)
    n_total = int(df.count())
    if n_total == 0:
        raise ValueError("fit_pairwise_logistic: empty input")
    if batch_size is None:
        batch_size = 1000
    batch_size = max(1, int(batch_size))

    from cadw.core.yaml_formula_model import estimate_card_state_bytes
    mg.check_state(
        estimate_card_state_bytes("fit_pairwise_logistic", df, d_override=d),
        name="pairwise_logistic.state",
    )
    coef = np.zeros(d, dtype=np.float64)

    sort_dir = tempfile.mkdtemp(prefix="pairwise_logistic_sort_")
    try:
        cols_sorted = [qid_col, relevance_col] + X_cols
        _p1_buffer = phase1_buffer_bytes
        if _p1_buffer is None:
            _p1_buffer = 2 * int(max_query_size) * (d + 2) * 8
        sorted_path = external_sort(
            df._iter_filtered_batches(batch_size=batch_size),
            [qid_col], cols_sorted,
            mg, sort_dir, ascending=True, log=False,
            merge_fan_in=int(merge_fan_in),
            read_batch_size=int(sort_read_batch_size),
            max_buffer_bytes=int(_p1_buffer))

        n_queries = 0
        max_size_seen = 0
        for qid, X_q, y_q in _iter_query_groups(
                sorted_path, qid_col, cols_sorted, mg):
            n_queries += 1
            gs = len(X_q)
            if gs > max_query_size:
                raise MemoryLimitExceeded(
                    f"fit_pairwise_logistic: query {qid!r} has {gs} rows "
                    f"> max_query_size={max_query_size}. RankNet pairs are "
                    f"O(n_q^2); raise max_query_size (with proportional "
                    f"RAM cost) or re-split queries. Honest refuse.")
            if gs > max_size_seen:
                max_size_seen = gs
        if n_queries < 2:
            raise ValueError(
                f"fit_pairwise_logistic: need >= 2 queries; "
                f"got n_queries={n_queries}")

        final_loss = float("nan")
        for epoch in range(int(n_epochs)):
            epoch_loss = 0.0
            epoch_queries = 0
            for qid, X_q, y_q in _iter_query_groups(
                    sorted_path, qid_col, cols_sorted, mg):
                n_q = len(X_q)
                if n_q < 2:
                    continue
                mg.check_state(
                    n_q * 8 * 2 + 256,
                    name="pairwise_logistic.query_transient")
                s = X_q @ coef
                grad = ranknet_grad(s, y_q, sigma=float(sigma))
                coef += lr * (X_q.T @ grad) / n_q
                epoch_loss += 0.5 * float(np.mean(grad ** 2))
                epoch_queries += 1
            final_loss = epoch_loss / max(epoch_queries, 1)
            log_fit("pairwise_logistic", iter_i=epoch + 1,
                    iter_n=int(n_epochs), loss=final_loss,
                    state_bytes=int(d * 8 + 256))

        model = PairwiseLogisticModel(
            coef_=coef,
            feature_names_=list(X_cols),
            query_col_=qid_col,
            relevance_col_=relevance_col,
            sigma_=float(sigma),
            lr_=float(lr),
            n_epochs_=int(n_epochs),
            n_queries_=int(n_queries),
            max_query_size_=int(max_size_seen),
            final_loss_=float(final_loss),
        )
        log_fit("pairwise_logistic", state_bytes=model.state_nbytes())
        return model
    finally:
        shutil.rmtree(sort_dir, ignore_errors=True)

class PairwiseLogistic(Model):
    """Pairwise logistic Learning-to-Rank step (RankNet, Burges et al. 2005; Pattern A — inline).

    - fit(df, target=None) -> self: external-sorts queries by `qid_col`,
      enforces `max_query_size`, and fits linear scorer weights `coef_` `(d,)`
      via per-query RankNet SGD (`O(d)` state).
    - predict(df) -> CadwDataFrame: streams batches out-of-core and appends
      relevance scores `{output_col}` (`float64`, default `"{relevance_col}_score"`).
    - to_dict() / from_dict(d) — JSON-compatible state serialization.
    """
    is_barrier = True
    cadw_function = "fit_pairwise_logistic"

    __slots__ = (
        "_X_cols",
        "_qid_col",
        "_relevance_col",
        "_sigma",
        "_n_epochs",
        "_lr",
        "_max_query_size",
        "_merge_fan_in",
        "_sort_read_batch_size",
        "_phase1_buffer_bytes",
        "_batch_size",
        "_output_col",
        "_coef",
        "_n_queries",
        "_max_query_size_seen",
        "_final_loss",
    )

    def __init__(
        self,
        X_cols: Optional[Sequence[str] | str] = None,
        qid_col: str = "qid",
        relevance_col: Optional[str] = None,
        *,
        sigma: float = 1.0,
        n_epochs: int = 20,
        lr: float = 0.01,
        max_query_size: int = _MAX_QUERY_SIZE_DEFAULT,
        merge_fan_in: int = _MERGE_FAN_IN_DEFAULT,
        sort_read_batch_size: int = _SORT_READ_BATCH_DEFAULT,
        phase1_buffer_bytes: Optional[int] = None,
        batch_size: Optional[int] = None,
        output_col: Optional[str] = None,
    ) -> None:
        if isinstance(X_cols, str):
            self._X_cols: Optional[list[str]] = [X_cols]
        elif X_cols is not None:
            self._X_cols = list(X_cols)
        else:
            self._X_cols = None

        self._qid_col = str(qid_col)
        self._relevance_col: Optional[str] = (
            str(relevance_col) if relevance_col is not None else None
        )
        self._sigma = float(sigma)
        self._n_epochs = int(n_epochs)
        self._lr = float(lr)
        self._max_query_size = int(max_query_size)
        self._merge_fan_in = int(merge_fan_in)
        self._sort_read_batch_size = int(sort_read_batch_size)
        self._phase1_buffer_bytes: Optional[int] = (
            int(phase1_buffer_bytes) if phase1_buffer_bytes is not None else None
        )
        self._batch_size = batch_size
        self._output_col: Optional[str] = (
            str(output_col) if output_col is not None else None
        )

        self._coef: Optional[np.ndarray] = None
        self._n_queries: int = 0
        self._max_query_size_seen: int = 0
        self._final_loss: float = float("nan")

    @property
    def coef_(self) -> Optional[np.ndarray]:
        return self._coef

    @property
    def n_queries_(self) -> int:
        return self._n_queries

    def _resolve_cols(self, df, target=None) -> tuple[list[str], str]:
        rel_c = self._relevance_col if self._relevance_col is not None else target
        if rel_c is None:
            raise ValueError("PairwiseLogistic: relevance_col (or target) is required")
        if self._X_cols is not None:
            cols = list(self._X_cols)
        else:
            orig_schema = df._dataset.schema
            assert orig_schema is not None
            exclude = {self._qid_col, str(rel_c)}
            cols = []
            for c in df._columns:
                if c in exclude:
                    continue
                t = orig_schema.field(c).type
                if pa.types.is_integer(t) or pa.types.is_floating(t):
                    cols.append(c)
        if not cols:
            raise ValueError("PairwiseLogistic: X_cols is empty")
        return cols, str(rel_c)

    def fit(self, df, target=None, *, memory_guard: Optional[MemoryGuard] = None):
        cols, rel_c = self._resolve_cols(df, target=target)
        self._X_cols = cols
        self._relevance_col = rel_c
        if self._output_col is None:
            self._output_col = f"{rel_c}_score"
        mg = memory_guard if memory_guard is not None else getattr(df, "_memory_guard", None)

        model = fit_pairwise_logistic(
            df,
            cols,
            self._qid_col,
            rel_c,
            sigma=self._sigma,
            n_epochs=self._n_epochs,
            lr=self._lr,
            max_query_size=self._max_query_size,
            merge_fan_in=self._merge_fan_in,
            sort_read_batch_size=self._sort_read_batch_size,
            phase1_buffer_bytes=self._phase1_buffer_bytes,
            memory_guard=mg,
            batch_size=self._batch_size,
        )
        self._coef = np.asarray(model.coef_, dtype=np.float64).copy()
        self._n_queries = int(model.n_queries_)
        self._max_query_size_seen = int(model.max_query_size_)
        self._final_loss = float(model.final_loss_)
        self._fitted_ = True
        return self

    def predict_numpy(self, X: np.ndarray) -> np.ndarray:
        self._ensure_ready_for("predict_numpy")
        assert self._coef is not None
        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        return np.asarray(arr @ self._coef, dtype=np.float64)

    def predict(self, df):
        self._ensure_ready_for("predict")
        assert self._X_cols is not None and self._coef is not None
        self._ensure_input_columns(self._X_cols, df._columns, operation="predict")

        out_col = self._output_col or f"{self._relevance_col or 'rel'}_score"
        orig_schema = df._dataset.schema
        assert orig_schema is not None
        out_fields = [orig_schema.field(c) for c in df._columns]
        out_fields.append(pa.field(out_col, pa.float64(), nullable=True))
        out_schema = pa.schema(out_fields)

        cols = self._X_cols
        coef = self._coef
        mg = getattr(df, "_memory_guard", None)

        def _iter_pred():
            for b in df._iter_filtered_batches(batch_size=self._batch_size):
                if mg is not None and hasattr(mg, "check_batch"):
                    mg.check_batch(b, name="pairwise_logistic.predict", extra_factor=2.0)
                scores_b = np.asarray(_stack_X(b, cols) @ coef, dtype=np.float64)
                arrays = [b.column(c) for c in df._columns]
                arrays.append(pa.array(scores_b, type=pa.float64()))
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

        d = len(self._X_cols) if self._X_cols is not None else max(1, len(dc.schema) - 2)
        try:
            return int(
                estimate_card_state_bytes(
                    "fit_pairwise_logistic", dc, d_override=d
                )
            )
        except KeyError:
            return int(d * 8 + 256)

    def state_bytes(self) -> int:
        if not self._fitted_ or self._coef is None:
            return 0
        return int(self._coef.nbytes + 256)

    def to_dict(self) -> dict:
        return {
            "X_cols": self._X_cols,
            "qid_col": self._qid_col,
            "relevance_col": self._relevance_col,
            "sigma": self._sigma,
            "n_epochs": self._n_epochs,
            "lr": self._lr,
            "max_query_size": self._max_query_size,
            "merge_fan_in": self._merge_fan_in,
            "sort_read_batch_size": self._sort_read_batch_size,
            "phase1_buffer_bytes": self._phase1_buffer_bytes,
            "batch_size": self._batch_size,
            "output_col": self._output_col,
            "n_queries": self._n_queries,
            "max_query_size_seen": self._max_query_size_seen,
            "final_loss": (
                None if np.isnan(self._final_loss) else float(self._final_loss)
            ),
            "coef": self._coef.tolist() if self._coef is not None else None,
            "fitted": bool(self._fitted_),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "PairwiseLogistic":
        obj = cls(
            X_cols=d.get("X_cols"),
            qid_col=d.get("qid_col", "qid"),
            relevance_col=d.get("relevance_col"),
            sigma=d.get("sigma", 1.0),
            n_epochs=d.get("n_epochs", 20),
            lr=d.get("lr", 0.01),
            max_query_size=d.get("max_query_size", _MAX_QUERY_SIZE_DEFAULT),
            merge_fan_in=d.get("merge_fan_in", _MERGE_FAN_IN_DEFAULT),
            sort_read_batch_size=d.get("sort_read_batch_size", _SORT_READ_BATCH_DEFAULT),
            phase1_buffer_bytes=d.get("phase1_buffer_bytes"),
            batch_size=d.get("batch_size"),
            output_col=d.get("output_col"),
        )
        if d.get("fitted") and d.get("coef") is not None:
            obj._coef = np.asarray(d["coef"], dtype=np.float64)
            obj._n_queries = int(d.get("n_queries", 0))
            obj._max_query_size_seen = int(d.get("max_query_size_seen", 0))
            fl = d.get("final_loss")
            obj._final_loss = float(fl) if fl is not None else float("nan")
            obj._fitted_ = True
        return obj


def _register_pairwise_logistic():
    """Register PairwiseLogistic with Pipeline step registry."""
    try:
        from cadw.pipeline import register_step_type
    except Exception:
        return
    try:
        register_step_type(PairwiseLogistic.__name__, PairwiseLogistic)
    except Exception:
        pass


_register_pairwise_logistic()
