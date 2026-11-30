"""NMF (Lee & Seung 1999/2001) — out-of-core via mini-batch.

Promoted from internal audit prototype (DEC-058). Two YAML consumers
share this function: C_dim_reduction.yaml::NMF (baseline) and
J_nlp.yaml::NMF (sota).

Input: COO columns (doc_col, term_col, count_col). For text input,
build COO via tfidf.fit(...).transform_sparse(...) first.

State = H (k x V), O(k*V), bounded. Fit is multi-pass streaming:
each pass iterates df._iter_filtered_batches() and updates H via
cadw.ops.linalg.nmf_mu. W_b (batch doc-topic) is per-batch only.

bounded_state: true (H). Not OOC in V (V must fit in state_limit;
raises MemoryLimitExceeded otherwise — refuse-at-guard, honest).
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Iterator, Optional

import numpy as np
import pyarrow as pa

from cadw.core.memory_guard import MemoryGuard, MemoryLimitExceeded
from cadw.dataset import Dataset
from cadw.ops.linalg import nmf_mu
from cadw.steps.base import StatefulTransformer


_HEADER_BYTES = 128


def _coo_to_dense(
    batch: pa.RecordBatch,
    *,
    doc_col: str,
    term_col: str,
    count_col: str,
    V: int,
    mg=None,
) -> tuple[np.ndarray, int, int]:
    """Convert COO batch to dense (n_docs_in_batch, V).

    Returns (X, min_doc_id, n_docs_in_batch).
    min_doc_id is returned so the caller can stream W with original ids.
    """
    docs = np.asarray(
        batch.column(doc_col).to_numpy(zero_copy_only=False), dtype=np.int64
    )
    terms = np.asarray(
        batch.column(term_col).to_numpy(zero_copy_only=False), dtype=np.int64
    )
    cnts = np.asarray(
        batch.column(count_col).to_numpy(zero_copy_only=False), dtype=np.float64
    )
    if docs.size == 0:
        if mg is not None:
            mg.check_state(0, name="nmf.coo.empty")
        return np.zeros((0, V), dtype=np.float64), 0, 0
    d_min = int(docs.min())
    d_max = int(docs.max())
    n = d_max - d_min + 1
    if mg is not None:
        mg.check_state(n * V * 8, name="nmf.coo.dense")
    X = np.zeros((n, V), dtype=np.float64)
    np.add.at(X, (docs - d_min, terms), cnts)
    return X, d_min, n


def _infer_vocab_size(df, term_col: str, *, sample_bs: int = 2000) -> int:
    """Sample first batch -> vocab_size = max(term_id)+1. Warn if sparse."""
    try:
        first = next(df._iter_filtered_batches(batch_size=sample_bs))
    except StopIteration:
        raise ValueError("empty dataframe: cannot infer vocab_size")
    terms = first.column(term_col).to_numpy(zero_copy_only=False)
    if len(terms) == 0:
        raise ValueError("empty first batch: cannot infer vocab_size")
    V = int(np.max(terms)) + 1
    seen = len(np.unique(terms))
    if seen < V * 0.5:
        warnings.warn(
            f"vocab_size inferred as {V} from first batch of "
            f"{first.num_rows} rows, but only {seen} distinct terms seen. "
            f"Rare terms may be missing. Pass vocab_size explicitly if known.",
            stacklevel=4,
        )
    return V


def _resolve_batch_size(mg, V: int, k: int) -> int:
    """Auto-derive batch_size from MemoryGuard."""
    state_bytes = k * V * 8 + _HEADER_BYTES
    avail = int(mg.available_bytes())
    budget = avail - state_bytes
    if budget < V * 8:
        raise MemoryLimitExceeded(
            f"nmf: vocab_size={V} (dense batch row = {V*8} B) does not fit "
            f"with state H (k*V*8 = {state_bytes} B); budget = "
            f"{avail} B. Increase memory_guard or reduce V."
        )
    per_row = V * 8 + k * 8 + 24
    return max(1, int(budget // per_row))


@dataclass
class NMFModel:
    """Fitted NMF: X ≈ W · H, W >= 0, H >= 0."""
    components_: np.ndarray
    n_features_: int
    k_: int
    reconstruction_error_: float
    n_iter_: int
    eps_: float = 1e-10

    def state_nbytes(self) -> int:
        return int(self.components_.nbytes + _HEADER_BYTES)

    def transform_batches(
        self,
        df,
        *,
        doc_col: str,
        term_col: str,
        count_col: str,
        batch_size: int | None = None,
        memory_guard=None,
    ) -> Iterator[pa.RecordBatch]:
        """Stream per-batch W (b x k) given H."""
        mg = memory_guard or df._memory_guard
        H = self.components_
        k = self.k_
        HtH_inv = np.linalg.inv(H @ H.T + self.eps_ * np.eye(k, dtype=H.dtype))
        for b in df._iter_filtered_batches(batch_size=batch_size):
            if mg is not None and hasattr(mg, "check_state"):
                mg.check_state(
                    b.num_rows * self.n_features_ * 8 + b.num_rows * k * 8,
                    name="nmf.transform.batch",
                )
            X, _, _ = _coo_to_dense(
                b,
                doc_col=doc_col,
                term_col=term_col,
                count_col=count_col,
                V=self.n_features_,
                mg=mg,
            )
            if X.shape == 0:
                continue
            W_b = np.maximum(X @ H.T @ HtH_inv, 0.0)
            yield pa.RecordBatch.from_arrays(
                [pa.array(W_b[:, j], type=pa.float64()) for j in range(k)],
                names=[f"w{j}" for j in range(k)],
            )

def fit_nmf(
    df,
    *,
    doc_col: str,
    term_col: str,
    count_col: str,
    n_components: int,
    vocab_size: int | None = None,
    n_epochs: int = 30,
    memory_guard=None,
    batch_size: int | None = None,
    seed: int = 0,
    eps: float = 1e-10,
) -> NMFModel:
    """Fit NMF on a COO doc-term matrix (streaming mini-batch mu)."""
    if n_components < 1:
        raise ValueError(f"n_components must be >= 1, got {n_components}")
    mg = memory_guard or MemoryGuard(max_memory_mb=512)
    if vocab_size is None:
        V = _infer_vocab_size(df, term_col)
    else:
        V = int(vocab_size)
    if V < 1:
        raise ValueError(f"vocab_size must be >= 1, got {V}")
    k = int(n_components)

    from cadw.core.yaml_formula_model import estimate_card_state_bytes

    state_bytes = estimate_card_state_bytes(
        "fit_nmf", df, k=k, k_est=k, V=V, d_override=V
    )
    mg.check_state(state_bytes, name="nmf.H")

    if batch_size is None:
        batch_size = _resolve_batch_size(mg, V, k)

    rng = np.random.default_rng(seed)
    H = rng.random((k, V)).astype(np.float64) + 0.1

    for _epoch in range(n_epochs):
        for b in df._iter_filtered_batches(batch_size=batch_size):
            if b.num_rows == 0:
                continue
            mg.check_state(b.num_rows * V * 8, name="nmf.dense_X")
            X, _d_min, _n = _coo_to_dense(
                b,
                doc_col=doc_col,
                term_col=term_col,
                count_col=count_col,
                V=V,
                mg=mg,
            )
            if X.shape == 0:
                continue
            H = nmf_mu(X, H, eps=eps)

    model = NMFModel(
        components_=H,
        n_features_=V,
        k_=k,
        reconstruction_error_=0.0,
        n_iter_=n_epochs,
        eps_=eps,
    )
    return model


class NMF(StatefulTransformer):
    """Out-of-core mini-batch Non-negative Matrix Factorization step (Pattern A — inline).

    Lee & Seung 1999/2001.
    - fit(df, target=None) -> self: streams COO `(doc_col, term_col, count_col)`
      batches and updates `components_` `H` `(k, V)` via multiplicative updates
      (`nmf_mu`), storing `O(k * V)` state.
    - transform(df) -> CadwDataFrame: streams COO batches out-of-core, projects
      onto `H`, and emits document-topic weights `{output_prefix}_{0..k-1}`
      (`float64`).
    - to_dict() / from_dict(d) — JSON-compatible state serialization.
    """
    _layer = "intrinsic"
    cadw_function = "fit_nmf"

    __slots__ = (
        "_n_components",
        "_doc_col",
        "_term_col",
        "_count_col",
        "_vocab_size",
        "_n_epochs",
        "_batch_size",
        "_seed",
        "_eps",
        "_output_prefix",
        "_components",
        "_n_features",
    )

    def __init__(
        self,
        n_components: int = 8,
        *,
        doc_col: str = "doc",
        term_col: str = "term",
        count_col: str = "cnt",
        vocab_size: Optional[int] = None,
        n_epochs: int = 30,
        batch_size: Optional[int] = None,
        seed: int = 0,
        eps: float = 1e-10,
        output_prefix: str = "nmf",
    ) -> None:
        if int(n_components) < 1:
            raise ValueError(f"NMF: n_components must be >= 1, got {n_components}")
        self._n_components = int(n_components)
        self._doc_col = str(doc_col)
        self._term_col = str(term_col)
        self._count_col = str(count_col)
        self._vocab_size: Optional[int] = int(vocab_size) if vocab_size is not None else None
        self._n_epochs = int(n_epochs)
        self._batch_size = batch_size
        self._seed = int(seed)
        self._eps = float(eps)
        self._output_prefix = str(output_prefix)

        self._components: Optional[np.ndarray] = None
        self._n_features: int = 0

    @property
    def components_(self) -> Optional[np.ndarray]:
        return self._components

    @property
    def n_features_(self) -> int:
        return self._n_features

    @property
    def k_(self) -> int:
        return self._n_components

    def fit(self, df, target=None, *, memory_guard: Optional[MemoryGuard] = None):
        self._ensure_input_columns(
            [self._doc_col, self._term_col, self._count_col],
            df._columns,
            operation="fit",
        )
        mg = memory_guard if memory_guard is not None else getattr(df, "_memory_guard", None)

        model = fit_nmf(
            df,
            doc_col=self._doc_col,
            term_col=self._term_col,
            count_col=self._count_col,
            n_components=self._n_components,
            vocab_size=self._vocab_size,
            n_epochs=self._n_epochs,
            memory_guard=mg,
            batch_size=self._batch_size,
            seed=self._seed,
            eps=self._eps,
        )
        self._components = np.asarray(model.components_, dtype=np.float64).copy()
        self._n_features = int(model.n_features_)
        self._fitted_ = True
        return self

    def transform_numpy(self, X: np.ndarray) -> np.ndarray:
        self._ensure_ready_for("transform_numpy")
        assert self._components is not None
        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        H = self._components
        k = self._n_components
        HtH_inv = np.linalg.inv(H @ H.T + self._eps * np.eye(k, dtype=H.dtype))
        return np.asarray(np.maximum(arr @ H.T @ HtH_inv, 0.0), dtype=np.float64)

    def transform(self, df):
        self._ensure_ready_for("transform")
        assert self._components is not None
        self._ensure_input_columns(
            [self._doc_col, self._term_col, self._count_col],
            df._columns,
            operation="transform",
        )

        k = self._n_components
        V = self._n_features
        H = self._components
        HtH_inv = np.linalg.inv(H @ H.T + self._eps * np.eye(k, dtype=H.dtype))
        out_schema = pa.schema(
            [pa.field(f"{self._output_prefix}_{j}", pa.float64(), nullable=True) for j in range(k)]
        )

        doc_col = self._doc_col
        term_col = self._term_col
        count_col = self._count_col
        mg = getattr(df, "_memory_guard", None)

        def _iter_pred():
            for b in df._iter_filtered_batches(batch_size=self._batch_size):
                if mg is not None and hasattr(mg, "check_state"):
                    mg.check_state(
                        b.num_rows * V * 8 + b.num_rows * k * 8,
                        name="nmf.transform.batch",
                    )
                X, _, _ = _coo_to_dense(
                    b,
                    doc_col=doc_col,
                    term_col=term_col,
                    count_col=count_col,
                    V=V,
                    mg=mg,
                )
                if X.shape == 0:
                    continue
                W_b = np.maximum(X @ H.T @ HtH_inv, 0.0)
                yield pa.RecordBatch.from_arrays(
                    [pa.array(W_b[:, j], type=pa.float64()) for j in range(k)],
                    schema=out_schema,
                )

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

        V = self._n_features if self._n_features > 0 else (self._vocab_size or 1000)
        k = self._n_components
        try:
            return int(
                estimate_card_state_bytes(
                    "fit_nmf", dc, k=k, k_est=k, V=V, d_override=V
                )
            )
        except KeyError:
            return int(k * V * 8 + _HEADER_BYTES)

    def state_bytes(self) -> int:
        if not self._fitted_ or self._components is None:
            return 0
        return int(self._components.nbytes + _HEADER_BYTES)

    def to_dict(self) -> dict:
        return {
            "n_components": self._n_components,
            "doc_col": self._doc_col,
            "term_col": self._term_col,
            "count_col": self._count_col,
            "vocab_size": self._vocab_size,
            "n_epochs": self._n_epochs,
            "batch_size": self._batch_size,
            "seed": self._seed,
            "eps": self._eps,
            "output_prefix": self._output_prefix,
            "n_features": self._n_features,
            "components": self._components.tolist() if self._components is not None else None,
            "fitted": bool(self._fitted_),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "NMF":
        obj = cls(
            n_components=d.get("n_components", 8),
            doc_col=d.get("doc_col", "doc"),
            term_col=d.get("term_col", "term"),
            count_col=d.get("count_col", "cnt"),
            vocab_size=d.get("vocab_size"),
            n_epochs=d.get("n_epochs", 30),
            batch_size=d.get("batch_size"),
            seed=d.get("seed", 0),
            eps=d.get("eps", 1e-10),
            output_prefix=d.get("output_prefix", "nmf"),
        )
        if d.get("fitted") and d.get("components") is not None:
            obj._components = np.asarray(d["components"], dtype=np.float64)
            obj._n_features = int(d.get("n_features", obj._components.shape))
            obj._fitted_ = True
        return obj


def _register_nmf():
    """Register NMF with Pipeline step registry."""
    try:
        from cadw.pipeline import register_step_type
    except Exception:
        return
    try:
        register_step_type(NMF.__name__, NMF)
    except Exception:
        pass


_register_nmf()
