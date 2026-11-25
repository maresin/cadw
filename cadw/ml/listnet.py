"""ListNet (Cao et al. 2007): listwise probabilistic LTR.

Reference: Cao, Qin, Liu, Tsai, Li (2007). Learning to rank: from
pairwise approach to listwise approach. ICML.

Top-1 listwise loss (softmax cross-entropy):
  P_y = softmax(y)       (over items in one query)
  P_s = softmax(s)       (s_i = coef·x_i)
  L   = -Σ_i P_y(i) · log P_s(i)
  ∂L/∂s_k = P_s(k) - P_y(k)  (positive CE gradient)

`listnet_grad(s, y)` returns **positive CE gradient** (P31: source
is softmax(s) - softmax(y) = ∂L/∂s; docstring claim of 'negative'
was wrong). So SGD step:
  coef -= lr * X_q.T @ listnet_grad(s_q, y_q) / n_q

Query grouping: external_sort by qid_col (PairwiseLogistic precedent).
Per-query transient O(n_q·d); output n-sized, guarded (predict_batched:
false, honest materialization).

OOC: state = coef_(d)*f64 + 256B header = O(d) (hyperparam, not n).
Fit peak = O(max_query_size·d) + O(max_query_size·d) (external_sort
Phase 1 bounded via max_buffer_bytes) + O(batch·row_size) (input read).
Not bounded_by_domain — bounded_state via max_query_size + phase1_buf.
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
from cadw.ml._logging import log_fit
from cadw.ml._ltr_common import listnet_grad
from cadw.ml.pairwise_logistic import (
    _iter_query_groups, _stack_X,
    _MAX_QUERY_SIZE_DEFAULT, _MERGE_FAN_IN_DEFAULT,
    _SORT_READ_BATCH_DEFAULT,
)
from cadw.ops.sort import external_sort
from cadw.steps.base import Model



def _ce_per_query(s: np.ndarray, y: np.ndarray) -> float:
    """Listwise CE(P_y || P_s) with stable softmax; log(0) floored at 1e-30."""
    s_max = float(s.max())
    ss = np.exp(s - s_max)
    ss /= ss.sum()
    y_max = float(y.max())
    sy = np.exp(y - y_max)
    sy /= sy.sum()
    return -float((sy * np.log(ss + 1e-30)).sum())


@dataclass
class ListNetModel:
    """ListNet linear scorer. State = coef_(d)*f64 + 256B."""
    coef_: np.ndarray
    feature_names_: list
    query_col_: str
    relevance_col_: str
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
        mg.check_state(n_total * 8 + 256,
                       name="listnet.predict_output")
        out = np.empty(n_total, dtype=np.float64)
        off = 0
        _bs = batch_size if batch_size is not None else 1000
        for b in df._iter_filtered_batches(batch_size=_bs):
            mg.check_batch(b, name="listnet.predict", extra_factor=2.0)
            X = _stack_X(b, self.feature_names_)
            out[off:off + b.num_rows] = X @ self.coef_
            off += b.num_rows
        if off != n_total:
            out = out[:off]
        return CadwDataFrame.from_table(
            pa.table({f"{self.relevance_col_}_score":
                      pa.array(out, type=pa.float64())}),
            memory_guard=mg)


def fit_listnet(
    df,
    X_cols: "str | Sequence[str]",
    qid_col: str,
    relevance_col: str,
    *,
    n_epochs: int = 20,
    lr: float = 0.01,
    max_query_size: int = _MAX_QUERY_SIZE_DEFAULT,
    merge_fan_in: int = _MERGE_FAN_IN_DEFAULT,
    sort_read_batch_size: int = _SORT_READ_BATCH_DEFAULT,
    phase1_buffer_bytes: "int | None" = None,
    memory_guard: Optional[MemoryGuard] = None,
    batch_size: "int | None" = None,
) -> ListNetModel:
    """Fit ListNet (listwise softmax CE on per-query items), OOC in n.

    Args:
      df: CadwDataFrame.
      X_cols: feature columns (numeric).
      qid_col: query/group identifier column.
      relevance_col: relevance labels (numeric; softmax applied
        per-query, so absolute scale irrelevant, only relative).
      n_epochs: SGD passes over sorted queries. Default 20.
      lr: learning rate (>0). Default 0.01.
      max_query_size: guard; refuse if any query has more rows.
      merge_fan_in, sort_read_batch_size, phase1_buffer_bytes:
        external_sort controls (mirror PairwiseLogistic).
      memory_guard, batch_size: standard.
    """
    if isinstance(X_cols, str):
        X_cols = [X_cols]
    X_cols = list(X_cols)
    if not X_cols:
        raise ValueError("fit_listnet: X_cols is empty")
    if qid_col in X_cols or relevance_col in X_cols:
        raise ValueError(
            f"fit_listnet: {qid_col!r} or {relevance_col!r} "
            f"must not be in X_cols")
    if qid_col == relevance_col:
        raise ValueError("fit_listnet: qid_col == relevance_col")
    if n_epochs < 1:
        raise ValueError(
            f"fit_listnet: n_epochs >= 1; got {n_epochs}")
    if lr <= 0:
        raise ValueError(
            f"fit_listnet: lr > 0; got {lr}")
    if max_query_size < 2:
        raise ValueError(
            f"fit_listnet: max_query_size >= 2; got {max_query_size}")
    if merge_fan_in < 2:
        raise ValueError(
            f"fit_listnet: merge_fan_in >= 2; got {merge_fan_in}")
    if sort_read_batch_size < 1:
        raise ValueError(
            f"fit_listnet: sort_read_batch_size >= 1; "
            f"got {sort_read_batch_size}")
    if phase1_buffer_bytes is not None and phase1_buffer_bytes < 1:
        raise ValueError(
            f"fit_listnet: phase1_buffer_bytes >= 1; "
            f"got {phase1_buffer_bytes}")

    for c in X_cols + [qid_col, relevance_col]:
        if c not in df.columns:
            raise KeyError(f"fit_listnet: column {c!r} not in df")

    schema = df._dataset.schema
    assert schema is not None
    for c in X_cols:
        t = schema.field(c).type
        if not (pa.types.is_integer(t) or pa.types.is_floating(t)):
            raise TypeError(
                f"fit_listnet: X column {c!r} has type {t}; "
                f"numeric required")
    for c in [qid_col, relevance_col]:
        t = schema.field(c).type
        if not (pa.types.is_integer(t) or pa.types.is_floating(t)):
            raise TypeError(
                f"fit_listnet: {c!r} has type {t}; numeric required")

    mg = memory_guard or df._memory_guard
    d = len(X_cols)
    n_total = int(df.count())
    if n_total == 0:
        raise ValueError("fit_listnet: empty input")
    if batch_size is None:
        batch_size = 1000
    batch_size = max(1, int(batch_size))

    mg.check_state(d * 8 + 256, name="listnet.state")
    coef = np.zeros(d, dtype=np.float64)

    sort_dir = tempfile.mkdtemp(prefix="listnet_sort_")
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

        # Validation pass
        n_queries = 0
        max_size_seen = 0
        for qid, X_q, y_q in _iter_query_groups(
                sorted_path, qid_col, cols_sorted, mg):
            n_queries += 1
            gs = X_q.shape[0]
            if gs > max_query_size:
                raise MemoryLimitExceeded(
                    f"fit_listnet: query {qid!r} has {gs} rows "
                    f"> max_query_size={max_query_size}. ListNet "
                    f"softmax is O(n_q) but per-query transient "
                    f"X_q·d grows; raise max_query_size or re-split "
                    f"queries.")
            if gs > max_size_seen:
                max_size_seen = gs
        if n_queries < 2:
            raise ValueError(
                f"fit_listnet: need >= 2 queries; got {n_queries}")

        # SGD epochs
        final_loss = float("nan")
        for epoch in range(int(n_epochs)):
            epoch_loss = 0.0
            epoch_queries = 0
            for qid, X_q, y_q in _iter_query_groups(
                    sorted_path, qid_col, cols_sorted, mg):
                n_q = X_q.shape[0]
                if n_q < 2:
                    continue
                mg.check_state(
                    n_q * 8 * 2 + 256,
                    name="listnet.query_transient")
                s = X_q @ coef
                # P31: listnet_grad returns POSITIVE CE gradient
                # (softmax(s) - softmax(y) = ∂L/∂s). Different
                # convention from ranknet_grad (which returns
                # negative direction-to-move, per P20). SGD step
                # for positive grad is MINUS lr * X.T @ grad.
                grad = listnet_grad(s, y_q)  # ∂L/∂s
                coef -= lr * (X_q.T @ grad) / n_q
                epoch_loss += _ce_per_query(s, y_q)
                epoch_queries += 1
            final_loss = epoch_loss / max(epoch_queries, 1)
            log_fit("listnet", iter_i=epoch + 1,
                    iter_n=int(n_epochs), loss=final_loss,
                    state_bytes=int(d * 8 + 256))

        model = ListNetModel(
            coef_=coef,
            feature_names_=list(X_cols),
            query_col_=qid_col,
            relevance_col_=relevance_col,
            lr_=float(lr),
            n_epochs_=int(n_epochs),
            n_queries_=int(n_queries),
            max_query_size_=int(max_size_seen),
            final_loss_=float(final_loss),
        )
        log_fit("listnet", state_bytes=model.state_nbytes())
        return model
    finally:
        shutil.rmtree(sort_dir, ignore_errors=True)

class ListNet(Model):
    """ListNet listwise probabilistic LTR step (Cao et al., ICML 2007; Pattern A — inline).

    - fit(df, target=None) -> self: sorts queries out-of-core via `external_sort`
      by `qid_col` and optimizes listwise softmax cross-entropy via SGD, storing
      `coef_` `(d,)` (`O(d)` state, independent of `n`).
    - predict(df) -> CadwDataFrame: streams batches out-of-core and appends
      ranking scores `{output_col}` (`float64`).
    - to_dict() / from_dict(d) — JSON-compatible state serialization.
    """
    is_barrier = True
    cadw_function = "fit_listnet"

    __slots__ = (
        "_X_cols",
        "_qid_col",
        "_relevance_col",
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
        relevance_col: Optional[str] = "rel",
        *,
        n_epochs: int = 20,
        lr: float = 0.01,
        max_query_size: int = _MAX_QUERY_SIZE_DEFAULT,
        merge_fan_in: int = _MERGE_FAN_IN_DEFAULT,
        sort_read_batch_size: int = _SORT_READ_BATCH_DEFAULT,
        phase1_buffer_bytes: Optional[int] = None,
        batch_size: Optional[int] = None,
        output_col: str = "score",
    ) -> None:
        if int(n_epochs) < 1:
            raise ValueError(f"ListNet: n_epochs >= 1; got {n_epochs}")
        if float(lr) <= 0.0:
            raise ValueError(f"ListNet: lr > 0; got {lr}")
        if int(max_query_size) < 2:
            raise ValueError(f"ListNet: max_query_size >= 2; got {max_query_size}")
        if int(merge_fan_in) < 2:
            raise ValueError(f"ListNet: merge_fan_in >= 2; got {merge_fan_in}")
        if int(sort_read_batch_size) < 1:
            raise ValueError(
                f"ListNet: sort_read_batch_size >= 1; got {sort_read_batch_size}"
            )
        if phase1_buffer_bytes is not None and int(phase1_buffer_bytes) < 1:
            raise ValueError(
                f"ListNet: phase1_buffer_bytes >= 1; got {phase1_buffer_bytes}"
            )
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
        self._n_epochs = int(n_epochs)
        self._lr = float(lr)
        self._max_query_size = int(max_query_size)
        self._merge_fan_in = int(merge_fan_in)
        self._sort_read_batch_size = int(sort_read_batch_size)
        self._phase1_buffer_bytes: Optional[int] = (
            int(phase1_buffer_bytes) if phase1_buffer_bytes is not None else None
        )
        self._batch_size = batch_size
        self._output_col = str(output_col)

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

    @property
    def final_loss_(self) -> float:
        return self._final_loss

    def _resolve_cols(self, df, target=None) -> tuple[list[str], str]:
        rel_c = self._relevance_col if self._relevance_col is not None else target
        if rel_c is None:
            raise ValueError("ListNet: relevance_col (or target) is required")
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
            raise ValueError("ListNet: X_cols is empty")
        return cols, str(rel_c)

    def fit(self, df, target=None, *, memory_guard: Optional[MemoryGuard] = None):
        cols, rel_c = self._resolve_cols(df, target=target)
        self._X_cols = cols
        self._relevance_col = rel_c
        mg = memory_guard if memory_guard is not None else getattr(df, "_memory_guard", None)

        model = fit_listnet(
            df,
            cols,
            self._qid_col,
            rel_c,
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

        orig_schema = df._dataset.schema
        assert orig_schema is not None
        out_fields = [orig_schema.field(c) for c in df._columns]
        out_fields.append(pa.field(self._output_col, pa.float64(), nullable=True))
        out_schema = pa.schema(out_fields)

        cols = self._X_cols
        coef = self._coef
        mg = getattr(df, "_memory_guard", None)

        def _iter_pred():
            for b in df._iter_filtered_batches(batch_size=self._batch_size):
                if mg is not None and hasattr(mg, "check_batch"):
                    mg.check_batch(b, name="listnet.predict", extra_factor=2.0)
                sc_b = np.asarray(_stack_X(b, cols) @ coef, dtype=np.float64)
                arrays = [b.column(c) for c in df._columns]
                arrays.append(pa.array(sc_b, type=pa.float64()))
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
                estimate_card_state_bytes("fit_listnet", dc, d_override=d)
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
            "final_loss": self._final_loss,
            "coef": self._coef.tolist() if self._coef is not None else None,
            "fitted": bool(self._fitted_),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "ListNet":
        obj = cls(
            X_cols=d.get("X_cols"),
            qid_col=d.get("qid_col", "qid"),
            relevance_col=d.get("relevance_col", "rel"),
            n_epochs=d.get("n_epochs", 20),
            lr=d.get("lr", 0.01),
            max_query_size=d.get("max_query_size", _MAX_QUERY_SIZE_DEFAULT),
            merge_fan_in=d.get("merge_fan_in", _MERGE_FAN_IN_DEFAULT),
            sort_read_batch_size=d.get("sort_read_batch_size", _SORT_READ_BATCH_DEFAULT),
            phase1_buffer_bytes=d.get("phase1_buffer_bytes"),
            batch_size=d.get("batch_size"),
            output_col=d.get("output_col", "score"),
        )
        if d.get("fitted") and d.get("coef") is not None:
            obj._coef = np.asarray(d["coef"], dtype=np.float64)
            obj._n_queries = int(d.get("n_queries", 0))
            obj._max_query_size_seen = int(d.get("max_query_size_seen", 0))
            obj._final_loss = float(d.get("final_loss", float("nan")))
            obj._fitted_ = True
        return obj


def _register_listnet():
    """Register ListNet with Pipeline step registry."""
    try:
        from cadw.pipeline import register_step_type
    except Exception:
        return
    try:
        register_step_type(ListNet.__name__, ListNet)
    except Exception:
        pass


_register_listnet()
