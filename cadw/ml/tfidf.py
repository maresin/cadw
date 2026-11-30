"""Streaming TF-IDF vectorizer (D.6.9, v0.9.41).

Reference: Salton, Buckley, *Term-Weighting Approaches in Automatic Text
Retrieval*, Information Processing & Management 24(5), 1988. Reference
implementation in tests: sklearn TfidfVectorizer (Pedregosa et al., JMLR
12, 2011).
See DECISION_LOG for algorithm reference.

Two passes over the text column: pass 1 builds the document-frequency
vector (and the vocabulary for a bounded vocab_size), pass 2 applies the
sublinear/idf weighting. State is O(V) (idf + vocabulary), independent of
the number of documents. Sparse documents are produced as (indices,
values) pairs per row so a dense D x V matrix is never materialised.
"""
from __future__ import annotations

import math
from typing import Optional, Sequence

import numpy as np
import pyarrow as pa

from cadw.core.memory_guard import MemoryGuard
from cadw.core.spill import SpillArray, AutoArrayResult, SpillBuffer
from cadw.dataset import Dataset
from cadw.ml._logging import log_fit
from cadw.ml.lda import (
    tokenize,
    _build_vocab_k_spill,
    _estimate_k_tokens,
)
from cadw.steps.base import StatefulTransformer


# v0.9.98: sparse row schema for transform_sparse (CSR-like).
# int32 for indices (vocab_size default 1e4; max 2^31), float64 for
# values (matches _row() dtype → sklearn reference bit-identical).
SPARSE_SCHEMA = pa.schema([
    pa.field("indices", pa.list_(pa.int32())),
    pa.field("values",  pa.list_(pa.float64())),
])


class TfidfModel:
    """Fitted TF-IDF: idf vector, vocabulary, transform -> sparse rows."""

    def __init__(self, vocab, idf, params):
        self.vocab_ = list(vocab)
        self._index = {w: i for i, w in enumerate(self.vocab_)}
        self.idf_ = np.asarray(idf, dtype=np.float64)
        self.params_ = dict(params)
        self.fitted_ = True

    def state_nbytes(self):
        """Persistent state: idf(V f64) + vocab(list[str]) + _index(dict) + 512.

        v0.9.117 (DEC-040): honest upper bound. Prior 8*V underestimated
        vocab strings + _index dict. Verified via test_state_nbytes_exact
        (bit-exact against formula `d*f64 + d*list_ptr_bytes +
        d*py_str_overhead_bytes + d*avg_word_len + d*dict_entry_bytes + 512`).

        avg_word_len=24: conservative upper bound on token length (tokenize
        filters len>1; 24 covers ~99.9% of natural-language tokens).
        """
        V = len(self.vocab_)
        return int(
            V * 8                  # idf_.nbytes
            + V * 8                # vocab_ list_ptr
            + V * 49               # py_str_overhead_bytes
            + V * 24               # avg_word_len (upper bound)
            + V * 116              # _index dict_entry_bytes
            + 512                  # header
        )

    def to_dict(self):
        return {"vocab_size": len(self.vocab_), "params": self.params_}

    def _row(self, text, norm):
        tf = {}
        for tok in tokenize(text):
            j = self._index.get(tok)
            if j is not None:
                tf[j] = tf.get(j, 0) + 1
        if not tf:
            return np.zeros(0, np.int64), np.zeros(0)
        idx = np.fromiter(tf.keys(), dtype=np.int64, count=len(tf))
        cnt = np.fromiter(tf.values(), dtype=np.float64, count=len(tf))
        if self.params_["sublinear_tf"]:
            cnt = 1.0 + np.log(cnt)
        val = cnt * self.idf_[idx]
        if norm == "l2":
            nrm = np.sqrt(np.sum(val * val))
            if nrm > 0:
                val = val / nrm
        elif norm == "l1":
            nrm = np.sum(np.abs(val))
            if nrm > 0:
                val = val / nrm
        order = np.argsort(idx)
        return idx[order], val[order]

    def transform(self, df, *, text_col, norm="l2", memory_guard=None):
        """Yield (indices, values) sparse rows per document."""
        mg = memory_guard or df._memory_guard
        if mg is None:
            mg = MemoryGuard(max_memory_mb=64)
        rows = []
        for b in df._iter_filtered_batches():
            mg.check_batch(b, name="tfidf.transform", extra_factor=3.0)
            for t in b.column(text_col).to_pylist():
                rows.append(self._row(t, norm))
        return rows

    def transform_iter(self, df, *, text_col, norm="l2",
                        batch_size=None, memory_guard=None):
        """v0.9.212: streaming CSR batches (b, V) per df batch.

        Unlike transform() which returns list[tuple(indices, values)]
        (O(n) RAM), this yields scipy.sparse.csr_matrix (b, V) per
        input batch — OOC in n. Used by fit_lsa and sparse consumers.
        """
        import scipy.sparse as sp
        mg = memory_guard or df._memory_guard
        V = len(self.vocab_)
        for b in df._iter_filtered_batches(batch_size=batch_size):
            if mg is not None and hasattr(mg, "check_batch"):
                mg.check_batch(b, name="tfidf.transform_iter",
                               extra_factor=3.0)
            texts = b.column(text_col).to_pylist()
            rows = [self._row(t, norm) for t in texts]
            indptr = np.zeros(len(rows) + 1, dtype=np.int64)
            idx_parts = []
            val_parts = []
            for i, (idx, val) in enumerate(rows):
                idx_parts.append(idx)
                val_parts.append(val)
                indptr[i + 1] = indptr[i] + len(idx)
            if idx_parts:
                indices = (np.concatenate(idx_parts)
                           if len(idx_parts) > 1 else idx_parts[0])
                data = (np.concatenate(val_parts)
                        if len(val_parts) > 1 else val_parts[0])
            else:
                indices = np.zeros(0, dtype=np.int64)
                data = np.zeros(0, dtype=np.float64)
            yield sp.csr_matrix(
                (data, indices, indptr), shape=(len(rows), V))

    def transform_sparse(self, df, *, text_col, norm="l2",
                         memory_guard=None, output: str = "auto"):
        """Sparse (CSR-like) rows, spillable via SpillBuffer.

        v0.9.98. Returns one (indices, values) pair per document. Each
        pair is a CSR-style row of the D x V matrix; zero entries are
        omitted. RAM is O(batch * avg_nnz_per_doc) when output is
        "auto" or "disk"; only output="memory" holds O(D) RAM.

        NOT a CadwDataFrame: list-typed columns break the tabular
        contract (sort/groupby/join do not apply to list cells). This
        is an explicit exception to v0.9.95 unified-CadwDataFrame.
        For a tabular return use transform_dense(output=...) instead.

        Parameters
        ----------
        df : CadwDataFrame
        text_col : str
        norm : {"l2", "l1", None}, default "l2"
            Passed to _row().
        memory_guard : MemoryGuard | None
            Default: df._memory_guard.
        output : {"memory", "auto", "disk"}, default "auto"

            "memory" -> list[tuple[np.ndarray int64, np.ndarray float64]]
                        (backward-compat with transform())
            "auto"   -> AutoResult; iterable pa.RecordBatch
                        with SPARSE_SCHEMA (in-memory if fits budget)
            "disk"   -> AutoResult (OnDiskResult; forces spill)

        Returns
        -------
        list[tuple] when output="memory"; AutoResult otherwise.

        Raises
        ------
        ValueError
            output not in {"memory", "auto", "disk"}.
        KeyError
            text_col not in df.columns.
        """
        if output not in ("memory", "auto", "disk"):
            raise ValueError(
                f"tfidf.transform_sparse: output must be 'memory', "
                f"'auto' or 'disk'; got {output!r}")
        if text_col not in df.columns:
            raise KeyError(
                f"tfidf.transform_sparse: {text_col!r} not in {df.columns}")

        mg = memory_guard or df._memory_guard
        if mg is None:
            mg = MemoryGuard(max_memory_mb=64)

        if output == "memory":
            rows = []
            for b in df._iter_filtered_batches():
                mg.check_batch(b, name="tfidf.transform_sparse",
                               extra_factor=3.0)
                for t in b.column(text_col).to_pylist():
                    rows.append(self._row(t, norm))
            return rows

        buf = SpillBuffer(
            guard=mg,
            schema=SPARSE_SCHEMA,
            name="tfidf.sparse",
            spill_ratio=0.0 if output == "disk" else 0.5,
        )
        for b in df._iter_filtered_batches():
            mg.check_batch(b, name="tfidf.transform_sparse",
                           extra_factor=3.0)
            texts = b.column(text_col).to_pylist()
            idx_lists = []
            val_lists = []
            for t in texts:
                idx, val = self._row(t, norm)
                idx_lists.append(idx.astype(np.int32).tolist())
                val_lists.append(val.tolist())
            rb = pa.RecordBatch.from_arrays([
                pa.array(idx_lists, type=pa.list_(pa.int32())),
                pa.array(val_lists, type=pa.list_(pa.float64())),
            ], schema=SPARSE_SCHEMA)
            buf.write_batch(rb)
        return buf.finalize()

    def transform_dense(self, df, *, text_col, norm="l2",
                        memory_guard=None, output: str = "auto"):
        """Dense D x V matrix (small inputs / tests only).

        v0.9.95 (BREAKING): unified CadwDataFrame return.
        output= selects storage strategy only.
        Columns: ["c0", ..., "c{V-1}"].
        """
        if output not in ("memory", "auto", "disk"):
            raise ValueError(
                f"tfidf.transform_dense: output must be 'memory', "
                f"'auto' or 'disk'; got {output!r}")
        mg = memory_guard or df._memory_guard
        V = len(self.vocab_)

        if output == "memory":
            out = []
            for b in df._iter_filtered_batches():
                mg.check_batch(b, name="tfidf.transform_dense",
                               extra_factor=3.0)
                for t in b.column(text_col).to_pylist():
                    idx, val = self._row(t, norm)
                    row = np.zeros(V)
                    row[idx] = val
                    out.append(row)
            raw = np.vstack(out) if out else np.zeros((0, V))
        else:
            buf = SpillArray(guard=mg, width=V, dtype=np.float64,
                             name="tfidf.dense",
                             spill_ratio=0.0 if output == "disk" else 0.5)
            for b in df._iter_filtered_batches():
                mg.check_batch(b, name="tfidf.transform_dense",
                               extra_factor=3.0)
                texts = b.column(text_col).to_pylist()
                mat = np.zeros((len(texts), V))
                for i, t in enumerate(texts):
                    idx, val = self._row(t, norm)
                    mat[i, idx] = val
                buf.write_array(mat)
            raw = buf.finalize()

        # v0.9.95 (BREAKING): unified CadwDataFrame return.
        from cadw.dataframe import CadwDataFrame
        return CadwDataFrame.from_producer_result(
            raw, col_names=[f"c{i}" for i in range(V)],
            memory_guard=mg)


def fit_tfidf(df, text_col, *, vocab_size=10000, sublinear_tf=True,
              min_df=1, norm: Optional[str] = "l2",
              memory_guard: Optional[MemoryGuard] = None,
              spill_dir=None, num_partitions=None, batch_size=None):
    """Fit IDF weights by streaming the document-frequency vector."""
    if vocab_size < 2:
        raise ValueError("fit_tfidf: vocab_size must be >= 2")
    if min_df < 1:
        raise ValueError("fit_tfidf: min_df must be >= 1")
    if norm not in ("l2", "l1", None):
        raise ValueError("fit_tfidf: norm must be 'l2', 'l1' or None")
    if text_col not in df._columns:
        raise KeyError(f"fit_tfidf: column {text_col!r} not in {df._columns}")
    mg = memory_guard or df._memory_guard
    if mg is None:
        mg = MemoryGuard(max_memory_mb=64)

    # v0.9.117: auto-detect K-spill + explicit override.
    _k_est_cached = None
    _auto_kspill = False
    if spill_dir is None and num_partitions is None:
        _k_est_cached, _ = _estimate_k_tokens(
            df, text_col, batch_size=batch_size, mg=mg)
        _threshold = max(1, mg.state_limit_bytes // 96 // 2)
        if _k_est_cached > _threshold:
            _auto_kspill = True

    if spill_dir is None and num_partitions is None and not _auto_kspill:
        # Legacy unbounded path (back-compat, bit-identical).
        dfc = {}
        n = 0
        for b in df._iter_filtered_batches(batch_size=batch_size):
            mg.check_batch(b, name="tfidf.fit", extra_factor=3.0)
            mg.check_state(
                (len(dfc) + b.num_rows) * 96 + 1024, name="tfidf.state")
            for t in b.column(text_col).to_pylist():
                n += 1
                for tok in set(tokenize(t)):
                    dfc[tok] = dfc.get(tok, 0) + 1
        if n == 0:
            raise ValueError("fit_tfidf: empty input")
        items = [(w, c) for w, c in dfc.items() if c >= min_df]
        items.sort(key=lambda kv: (-kv[1], kv[0]))
        items = items[:vocab_size]
        vocab = [w for w, _ in items]
        dfv = np.array([c for _, c in items], dtype=np.float64)
    else:
        # K-spill (manual or auto).
        import shutil, tempfile
        n = 0
        for b in df._iter_filtered_batches(batch_size=batch_size):
            n += b.num_rows
        if n == 0:
            raise ValueError("fit_tfidf: empty input")
        _cleanup = spill_dir is None
        _spill = spill_dir if spill_dir is not None else tempfile.mkdtemp(
            prefix="tfidf_kspill_")
        try:
            if num_partitions is None:
                _k_est = _k_est_cached
                if _k_est is None:
                    _k_est, _ = _estimate_k_tokens(
                        df, text_col, batch_size=batch_size, mg=mg)
                if _k_est <= 0:
                    num_partitions = 2
                else:
                    from cadw.ops.shuffle import estimate_num_partitions
                    num_partitions = max(2, estimate_num_partitions(
                        _k_est, mg.state_limit_bytes))
            vocab, dfv_list = _build_vocab_k_spill(
                df, text_col, vocab_size, mg, _spill,
                num_partitions, min_df=min_df, batch_size=batch_size)
            dfv = np.array(dfv_list, dtype=np.float64)
        finally:
            if _cleanup:
                shutil.rmtree(_spill, ignore_errors=True)

    if len(vocab) < 2:
        raise ValueError("fit_tfidf: vocabulary has fewer than 2 tokens")
    idf = np.log((1.0 + n) / (1.0 + dfv)) + 1.0
    model = TfidfModel(vocab, idf, {"sublinear_tf": bool(sublinear_tf),
                                    "min_df": min_df, "norm": norm,
                                    "n_docs": n})
    log_fit("tfidf", state_bytes=model.state_nbytes())
    mg.check_state(model.state_nbytes(), name="tfidf.model")
    return model

class TfidfVectorizer(StatefulTransformer):
    """Streaming TF-IDF vectorizer step (Salton & Buckley 1988; Pattern A — inline).

    - fit(df, target=None) -> self: streams document-frequency counts (with
      automatic K-spill partitioning when vocabulary exceeds state budget) and
      fits `vocab_` and `idf_` (`O(V)` bounded state, independent of `n`).
    - transform(df) -> CadwDataFrame: streams batches out-of-core and appends
      TF-IDF feature columns `{output_prefix}{0..V-1}` (`float64`, default `c0..c{V-1}`).
    - to_dict() / from_dict(d) — JSON-compatible state serialization.
    """
    _layer = "intrinsic"
    is_barrier = True
    cadw_function = "fit_tfidf"

    __slots__ = (
        "_text_col",
        "_vocab_size",
        "_sublinear_tf",
        "_min_df",
        "_norm",
        "_spill_dir",
        "_num_partitions",
        "_batch_size",
        "_output_prefix",
        "_vocab",
        "_index",
        "_idf",
        "_n_docs",
    )

    def __init__(
        self,
        text_col: Optional[str] = None,
        *,
        vocab_size: int = 10000,
        sublinear_tf: bool = True,
        min_df: int = 1,
        norm: Optional[str] = "l2",
        spill_dir: Optional[str] = None,
        num_partitions: Optional[int] = None,
        batch_size: Optional[int] = None,
        output_prefix: str = "c",
    ) -> None:
        if int(vocab_size) < 2:
            raise ValueError("TfidfVectorizer: vocab_size must be >= 2")
        if int(min_df) < 1:
            raise ValueError("TfidfVectorizer: min_df must be >= 1")
        if norm not in ("l2", "l1", None):
            raise ValueError("TfidfVectorizer: norm must be 'l2', 'l1' or None")

        self._text_col: Optional[str] = str(text_col) if text_col is not None else None
        self._vocab_size = int(vocab_size)
        self._sublinear_tf = bool(sublinear_tf)
        self._min_df = int(min_df)
        self._norm: Optional[str] = str(norm) if norm is not None else None
        self._spill_dir = spill_dir
        self._num_partitions = num_partitions
        self._batch_size = batch_size
        self._output_prefix = str(output_prefix)

        self._vocab: Optional[list[str]] = None
        self._index: dict[str, int] = {}
        self._idf: Optional[np.ndarray] = None
        self._n_docs: int = 0

    @property
    def vocab_(self) -> Optional[list[str]]:
        return list(self._vocab) if self._vocab is not None else None

    @property
    def idf_(self) -> Optional[np.ndarray]:
        return self._idf

    def _resolve_col(self, df, target=None) -> str:
        col = self._text_col if self._text_col is not None else target
        if col is None:
            orig_schema = df._dataset.schema
            assert orig_schema is not None
            for c in df._columns:
                t = orig_schema.field(c).type
                if pa.types.is_string(t) or pa.types.is_large_string(t):
                    col = c
                    break
        if col is None:
            raise ValueError("TfidfVectorizer: text_col is required")
        return str(col)

    def fit(self, df, target=None, *, memory_guard: Optional[MemoryGuard] = None):
        col = self._resolve_col(df, target=target)
        self._text_col = col
        mg = memory_guard if memory_guard is not None else getattr(df, "_memory_guard", None)

        model = fit_tfidf(
            df,
            col,
            vocab_size=self._vocab_size,
            sublinear_tf=self._sublinear_tf,
            min_df=self._min_df,
            norm=self._norm,
            memory_guard=mg,
            spill_dir=self._spill_dir,
            num_partitions=self._num_partitions,
            batch_size=self._batch_size,
        )
        self._vocab = list(model.vocab_)
        self._index = {w: i for i, w in enumerate(self._vocab)}
        self._idf = np.asarray(model.idf_, dtype=np.float64).copy()
        self._n_docs = int(model.params_.get("n_docs", 0))
        self._fitted_ = True
        return self

    def _vectorize_row(self, text: Optional[str]) -> tuple[np.ndarray, np.ndarray]:
        assert self._idf is not None
        if not text:
            return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.float64)
        tf: dict[int, int] = {}
        for tok in tokenize(text):
            j = self._index.get(tok)
            if j is not None:
                tf[j] = tf.get(j, 0) + 1
        if not tf:
            return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.float64)
        idx = np.fromiter(tf.keys(), dtype=np.int64, count=len(tf))
        cnt = np.fromiter(tf.values(), dtype=np.float64, count=len(tf))
        if self._sublinear_tf:
            cnt = 1.0 + np.log(cnt)
        val = cnt * self._idf[idx]
        if self._norm == "l2":
            nrm = float(np.sqrt(np.sum(val * val)))
            if nrm > 0.0:
                val = val / nrm
        elif self._norm == "l1":
            nrm = float(np.sum(np.abs(val)))
            if nrm > 0.0:
                val = val / nrm
        order = np.argsort(idx)
        return idx[order], val[order]

    def transform_numpy(self, texts: Sequence[str]) -> np.ndarray:
        self._ensure_ready_for("transform_numpy")
        assert self._vocab is not None and self._idf is not None
        V = len(self._vocab)
        mat = np.zeros((len(texts), V), dtype=np.float64)
        for i, t in enumerate(texts):
            idx, val = self._vectorize_row(t)
            mat[i, idx] = val
        return mat

    def transform(self, df):
        self._ensure_ready_for("transform")
        assert (
            self._text_col is not None
            and self._vocab is not None
            and self._idf is not None
        )
        self._ensure_input_columns([self._text_col], df._columns, operation="transform")

        V = len(self._vocab)
        orig_schema = df._dataset.schema
        assert orig_schema is not None
        out_fields = [orig_schema.field(c) for c in df._columns]
        for j in range(V):
            out_fields.append(
                pa.field(f"{self._output_prefix}{j}", pa.float64(), nullable=True)
            )
        out_schema = pa.schema(out_fields)

        col = self._text_col
        mg = getattr(df, "_memory_guard", None)

        def _iter_tfidf():
            for b in df._iter_filtered_batches(batch_size=self._batch_size):
                if mg is not None and hasattr(mg, "check_batch"):
                    mg.check_batch(b, name="tfidf.transform", extra_factor=3.0)
                texts = b.column(col).to_pylist()
                mat = np.zeros((len(texts), V), dtype=np.float64)
                for i, t in enumerate(texts):
                    idx, val = self._vectorize_row(t)
                    mat[i, idx] = val
                arrays = [b.column(c) for c in df._columns]
                for j in range(V):
                    arrays.append(pa.array(mat[:, j], type=pa.float64()))
                yield pa.RecordBatch.from_arrays(arrays, schema=out_schema)

        new_ds = Dataset.from_batches(
            out_schema, _iter_tfidf(), df._new_dataset_dir()
        )
        return df.__class__(
            new_ds,
            memory_guard=df._memory_guard,
            spill_dir=df._spill_dir,
        )

    def estimate_state_bytes(self, dc) -> int:
        from cadw.core.yaml_formula_model import estimate_card_state_bytes

        V = len(self._vocab) if self._vocab is not None else self._vocab_size
        try:
            return int(
                estimate_card_state_bytes(
                    "fit_tfidf", dc, d_override=V, vocab_size=V
                )
            )
        except KeyError:
            return int(V * 205 + 512)

    def state_bytes(self) -> int:
        if not self._fitted_ or self._vocab is None or self._idf is None:
            return 0
        V = len(self._vocab)
        return int(V * 8 + V * 8 + V * 49 + V * 24 + V * 116 + 512)

    def to_dict(self) -> dict:
        return {
            "text_col": self._text_col,
            "vocab_size": self._vocab_size,
            "sublinear_tf": self._sublinear_tf,
            "min_df": self._min_df,
            "norm": self._norm,
            "spill_dir": self._spill_dir,
            "num_partitions": self._num_partitions,
            "batch_size": self._batch_size,
            "output_prefix": self._output_prefix,
            "n_docs": self._n_docs,
            "vocab": list(self._vocab) if self._vocab is not None else None,
            "idf": self._idf.tolist() if self._idf is not None else None,
            "fitted": bool(self._fitted_),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "TfidfVectorizer":
        obj = cls(
            text_col=d.get("text_col"),
            vocab_size=d.get("vocab_size", 10000),
            sublinear_tf=d.get("sublinear_tf", True),
            min_df=d.get("min_df", 1),
            norm=d.get("norm", "l2"),
            spill_dir=d.get("spill_dir"),
            num_partitions=d.get("num_partitions"),
            batch_size=d.get("batch_size"),
            output_prefix=d.get("output_prefix", "c"),
        )
        if (
            d.get("fitted")
            and d.get("vocab") is not None
            and d.get("idf") is not None
        ):
            obj._vocab = [str(w) for w in d["vocab"]]
            obj._index = {w: i for i, w in enumerate(obj._vocab)}
            obj._idf = np.asarray(d["idf"], dtype=np.float64)
            obj._n_docs = int(d.get("n_docs", 0))
            obj._fitted_ = True
        return obj


def _register_tfidf():
    """Register TfidfVectorizer with Pipeline step registry."""
    try:
        from cadw.pipeline import register_step_type
    except Exception:
        return
    try:
        register_step_type(TfidfVectorizer.__name__, TfidfVectorizer)
    except Exception:
        pass


_register_tfidf()
