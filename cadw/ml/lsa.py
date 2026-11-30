"""Latent Semantic Analysis (TF-IDF + sparse randomized SVD).

Kluger/Deerwester 1990: TF-IDF doc-term matrix reduced by truncated
SVD to k dense factors (LSA / LSI embedding).

Pipeline:
  1. fit_tfidf(df, text_col, vocab_size) — streaming TF-IDF
  2. transform_iter (yields csr (b, V) batches)
  3. Randomized SVD on sparse via Y = X^T X Omega (V, L) — Halko 2011
  4. components_ (k, V), singular_values_ (k,)

OOC (Pattern #1 batch-layer, axis=n):
  - state = V*L*f64*2 (Y, Q) + L*L*f64 (B) + 256. Independent of n.
  - bounded_by_domain {V: 1e5}: V*L + L^2 at V=1e5, L~110 = 88 MB.
  - transform: X @ components.T per batch -> SpillArray (OOC in n).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pyarrow as pa

from cadw.core.memory_guard import MemoryGuard
from cadw.core.spill import SpillArray
from cadw.dataset import Dataset
from cadw.ml._logging import log_fit
from cadw.ml.tfidf import fit_tfidf, TfidfModel
from cadw.steps.base import StatefulTransformer


@dataclass
class LsaModel:
    """LSA fit result.

    components_: (k, V) f64 — top-k right singular vectors of TF-IDF.
    singular_values_: (k,) f64 — sigma values.
    tfidf_model_: fitted TfidfModel (needed for transform of new df).
    transform(df) -> CadwDataFrame (n, k) with columns lsa_0..lsa_{k-1}.
    """
    components_: Optional[np.ndarray] = None
    singular_values_: Optional[np.ndarray] = None
    tfidf_model_: Optional[TfidfModel] = None
    text_col: str = ""
    n_components_: int = 0
    vocab_size_: int = 0
    n_docs_: int = 0

    def state_nbytes(self) -> int:
        sz = 256
        if self.components_ is not None:
            sz += int(self.components_.nbytes)
        if self.singular_values_ is not None:
            sz += int(self.singular_values_.nbytes)
        if self.tfidf_model_ is not None:
            sz += int(self.tfidf_model_.state_nbytes())
        return int(sz)

    def release_train_state(self) -> None:
        """Idempotent. Drops components_/singular_values_; transform raises."""
        self.components_ = None
        self.singular_values_ = None
        # tfidf_model_ kept (would be needed for transform; dropping it too
        # means transform raises cleanly via None check below).
        self.tfidf_model_ = None

    def to_dict(self) -> dict:
        return {
            "n_components": int(self.n_components_),
            "vocab_size": int(self.vocab_size_),
            "n_docs": int(self.n_docs_),
            "singular_values": (self.singular_values_.tolist()
                                if self.singular_values_ is not None else []),
        }

    def transform(self, df, *, text_col=None, batch_size=None,
                  memory_guard=None, output="auto"):
        """Project df -> (n, k) LSA embedding (OOC in n via SpillArray)."""
        if self.components_ is None or self.tfidf_model_ is None:
            raise RuntimeError("LsaModel.transform: model released")
        text_col = text_col or self.text_col
        mg = memory_guard or getattr(df, "_memory_guard", None)
        if mg is None:
            mg = MemoryGuard(max_memory_mb=64)
        k = self.n_components_
        spill_ratio = {"memory": 1.0, "auto": 0.5, "disk": 0.0}.get(
            output, 0.5)
        buf = SpillArray(guard=mg, width=k, dtype=np.float64,
                         name="lsa.transform", spill_ratio=spill_ratio)
        comp_T = self.components_.T  # (V, k)
        for M_b in self.tfidf_model_.transform_iter(
                df, text_col=text_col, batch_size=batch_size,
                memory_guard=mg):
            Z_b = M_b @ comp_T
            to_arr = getattr(Z_b, "toarray", None)
            if callable(to_arr):
                Z_b = to_arr()
            buf.write_array(np.asarray(Z_b, dtype=np.float64))
        result = buf.finalize()

        # Wrap as CadwDataFrame (spill-aware)
        from cadw.dataset.dataset import Dataset
        from cadw import CadwDataFrame
        schema = pa.schema([pa.field(f"lsa_{j}", pa.float64())
                            for j in range(k)])

        # If AutoArrayResult is in-memory, wrap directly; else stream.
        if hasattr(result, "shape"):
            Z = np.asarray(result)
            cols = {f"lsa_{j}": pa.array(Z[:, j], type=pa.float64())
                    for j in range(k)}
            return CadwDataFrame.from_table(
                pa.table(cols), memory_guard=mg,
                spill_dir=getattr(df, "_spill_dir", None))

        def _iter_z():
            for chunk in result:
                arr = np.asarray(chunk)
                if arr.ndim == 1:
                    arr = arr[:, None]
                yield pa.RecordBatch.from_arrays(
                    [pa.array(arr[:, j], pa.float64()) for j in range(k)],
                    schema=schema)

        ds = Dataset.from_batches(schema, _iter_z(), df._new_dataset_dir())
        return CadwDataFrame(ds, memory_guard=mg,
                             spill_dir=getattr(df, "_spill_dir", None))


def _fit_randomized_svd_sparse(M_iter_factory, V, k, n_oversamples,
                                 n_power_iter, seed, mg):
    """Randomized SVD on sparse (n, V) matrix via Y = X^T X Omega.

    Returns (components (k, V), singular_values (k,)).

    OOC: state = V*L*8*2 + L*L*8 + 256. Independent of n.
    M_iter_factory: callable returning fresh iterator of csr (b, V) batches.
    """
    L = min(V, k + n_oversamples)
    state_est = V * L * 8 * 2 + L * L * 8 + 256
    if mg is not None and hasattr(mg, "check_state"):
        mg.check_state(state_est, name="lsa.svd.state")

    rng = np.random.RandomState(seed)
    omega = rng.normal(size=(V, L))

    def _batches():
        for M_b in M_iter_factory():
            b_rows = M_b.shape[0]
            if mg is not None and hasattr(mg, "check_state"):
                mg.check_state(b_rows * L * 8 * 3 + 256,
                               name="lsa.svd.batch")
            yield M_b

    # Init Y = X^T X Omega (V, L)
    Y = np.zeros((V, L), dtype=np.float64)
    for M_b in _batches():
        Xomega = M_b @ omega
        if hasattr(Xomega, "toarray"):
            Xomega = Xomega.toarray()
        Y += M_b.T @ Xomega  # (V, b) @ (b, L) = (V, L)

    # Power iterations (each: Q=qr(Y), Y_next = X^T X Q)
    for _ in range(max(0, int(n_power_iter) - 1)):
        Q_cur, _ = np.linalg.qr(Y)
        Y_next = np.zeros((V, L), dtype=np.float64)
        for M_b in _batches():
            XQ = M_b @ Q_cur
            if hasattr(XQ, "toarray"):
                XQ = XQ.toarray()
            Y_next += M_b.T @ XQ
        Y = Y_next

    Q, _ = np.linalg.qr(Y)  # (V, L)

    # B = XQ^T XQ (L, L)
    B = np.zeros((L, L), dtype=np.float64)
    for M_b in _batches():
        XQ = M_b @ Q
        if hasattr(XQ, "toarray"):
            XQ = XQ.toarray()
        B += XQ.T @ XQ

    Uhat, sv, _ = np.linalg.svd(B, full_matrices=False)
    U = Q @ Uhat  # (V, L)
    k_use = min(int(k), U.shape[1])
    components = U[:, :k_use].T  # (k_use, V)
    singular_values = np.sqrt(np.maximum(sv[:k_use], 0.0))
    return components, singular_values


def fit_lsa(
    df,
    text_col,
    *,
    n_components: int = 100,
    vocab_size: int = 10000,
    sublinear_tf: bool = True,
    n_oversamples: int = 10,
    n_power_iter: int = 4,
    seed: int = 0,
    batch_size: Optional[int] = None,
    memory_guard: Optional[MemoryGuard] = None,
) -> LsaModel:
    """LSA (TF-IDF + randomized SVD) with OOC in n.

    Args:
      df: CadwDataFrame with `text_col` string column.
      text_col: str column name.
      n_components: k (target embedding dim, default 100).
      vocab_size: max TF-IDF vocab (default 10000).
      sublinear_tf: 1+log(tf) (default True; sklearn default False).
      n_oversamples: Halko oversample count (default 10).
      n_power_iter: power iterations (default 4; Halko q=4 for stability).
      seed: RNG seed for Omega (deterministic).
      batch_size: df batch rows (auto if None).
      memory_guard: optional.

    Returns LsaModel.

    Sklearn parity: TruncatedSVD(n_components=k, random_state=seed).fit
    on sklearn TfidfVectorizer with same vocab_size/sublinear_tf/norm.

    OOC (Pattern #1 batch-layer, axis=n):
      state = V*L*f64*2 + L*L*f64 + 256. Independent of n.
      bounded_by_domain {V: 1e5} (88 MB at V=1e5, L~110).

    Raises ValueError / KeyError / MemoryLimitExceeded.
    """
    if not isinstance(text_col, str) or not text_col:
        raise ValueError("fit_lsa: text_col must be non-empty str")
    if n_components < 1:
        raise ValueError(
            f"fit_lsa: n_components must be >= 1; got {n_components}")
    if vocab_size < n_components:
        raise ValueError(
            f"fit_lsa: vocab_size={vocab_size} < n_components="
            f"{n_components}")
    if text_col not in df.columns:
        raise KeyError(
            f"fit_lsa: column {text_col!r} not in {df.columns}")

    mg = memory_guard or getattr(df, "_memory_guard", None)
    n = int(df.count())
    if n < 1:
        raise ValueError("fit_lsa: empty df")

    # AP22: n_power_iter * 2 + initial + B = ~2*n_power_iter+2 passes.
    # Warn if est compute > 60s (rough: 1e6 rows/sec/iter * V_fraction).
    _est_passes = 2 * int(n_power_iter) + 2
    _est_time_s = (n / 1e6) * _est_passes * float(vocab_size) ** 0.3
    if _est_time_s > 60.0:
        import warnings
        from cadw.core.warnings import SlowOperationWarning
        warnings.warn(
            f"fit_lsa: n={n}, {_est_passes} passes over data; "
            f"estimated ~{_est_time_s:.0f}s (>{60.0:.0f}s threshold). "
            f"Options: (a) reduce n_power_iter; (b) reduce vocab_size; "
            f"(c) sample df.",
            SlowOperationWarning,
            stacklevel=2)

    # Pass 1: fit TF-IDF (streams internally)
    tfidf_model = fit_tfidf(
        df, text_col, vocab_size=vocab_size, sublinear_tf=sublinear_tf,
        memory_guard=mg, batch_size=batch_size)
    V = len(tfidf_model.vocab_)
    if V < n_components:
        raise ValueError(
            f"fit_lsa: learned vocab_size={V} < n_components="
            f"{n_components}; increase vocab_size or reduce n_components")

    # Pass 2+: sparse randomized SVD
    def _M_iter():
        return tfidf_model.transform_iter(
            df, text_col=text_col, batch_size=batch_size,
            memory_guard=mg)

    components, singular_values = _fit_randomized_svd_sparse(
        _M_iter, V, n_components, n_oversamples, n_power_iter, seed, mg)

    model = LsaModel(
        components_=components,
        singular_values_=singular_values,
        tfidf_model_=tfidf_model,
        text_col=text_col,
        n_components_=int(n_components),
        vocab_size_=int(V),
        n_docs_=int(n),
    )

    try:
        log_fit("lsa", state_bytes=model.state_nbytes())
    except Exception:
        pass

    return model

class LSA(StatefulTransformer):
    """Latent Semantic Analysis transformer step (TF-IDF + sparse randomized SVD; Pattern A — inline).

    Deerwester et al., 1990; Halko, Martinsson, Tropp, 2011.
    - fit(df, target=None) -> self: fits streaming TF-IDF vocabulary and runs
      sparse randomized SVD `Y = X^T X Omega` on `text_col`, storing
      `components_` `(k, V)`, `singular_values_` `(k,)`, `vocab_`, and `idf_`.
    - transform(df) -> CadwDataFrame: streams batches out-of-core, projects
      TF-IDF vectors onto `components_.T`, and appends `{output_prefix}_{0..k-1}`
      (`float64`).
    - to_dict() / from_dict(d) — self-contained JSON state serialization.
    """
    _layer = "intrinsic"
    cadw_function = "fit_lsa"

    __slots__ = (
        "_text_col",
        "_n_components_init",
        "_vocab_size_init",
        "_sublinear_tf",
        "_n_oversamples",
        "_n_power_iter",
        "_seed",
        "_batch_size",
        "_output_prefix",
        "_components",
        "_singular_values",
        "_vocab",
        "_idf",
        "_n_components",
        "_n_docs",
    )

    def __init__(
        self,
        text_col: Optional[str] = None,
        *,
        n_components: int = 100,
        vocab_size: int = 10000,
        sublinear_tf: bool = True,
        n_oversamples: int = 10,
        n_power_iter: int = 4,
        seed: int = 0,
        batch_size: Optional[int] = None,
        output_prefix: str = "lsa",
    ) -> None:
        if int(n_components) < 1:
            raise ValueError(f"LSA: n_components must be >= 1; got {n_components}")
        if int(vocab_size) < int(n_components):
            raise ValueError(
                f"LSA: vocab_size={vocab_size} < n_components={n_components}"
            )
        self._text_col: Optional[str] = str(text_col) if text_col is not None else None
        self._n_components_init = int(n_components)
        self._vocab_size_init = int(vocab_size)
        self._sublinear_tf = bool(sublinear_tf)
        self._n_oversamples = int(n_oversamples)
        self._n_power_iter = int(n_power_iter)
        self._seed = int(seed)
        self._batch_size = batch_size
        self._output_prefix = str(output_prefix)

        self._components: Optional[np.ndarray] = None
        self._singular_values: Optional[np.ndarray] = None
        self._vocab: list[str] = []
        self._idf: Optional[np.ndarray] = None
        self._n_components: int = 0
        self._n_docs: int = 0

    @property
    def components_(self) -> Optional[np.ndarray]:
        return self._components

    @property
    def singular_values_(self) -> Optional[np.ndarray]:
        return self._singular_values

    @property
    def vocab_(self) -> list[str]:
        return list(self._vocab)

    @property
    def n_components_(self) -> int:
        return self._n_components

    def _resolve_text_col(self, df) -> str:
        if self._text_col is not None:
            col = self._text_col
        else:
            orig_schema = df._dataset.schema
            assert orig_schema is not None
            col = None
            for c in df._columns:
                t = orig_schema.field(c).type
                if pa.types.is_string(t) or pa.types.is_large_string(t):
                    col = c
                    break
            if col is None:
                raise ValueError("LSA: text_col must be non-empty str")
        if col not in df._columns:
            raise KeyError(f"LSA: column {col!r} not in {df._columns}")
        return str(col)

    def fit(self, df, target=None, *, memory_guard: Optional[MemoryGuard] = None):
        col = self._resolve_text_col(df)
        self._text_col = col
        mg = memory_guard if memory_guard is not None else getattr(df, "_memory_guard", None)

        model = fit_lsa(
            df,
            col,
            n_components=self._n_components_init,
            vocab_size=self._vocab_size_init,
            sublinear_tf=self._sublinear_tf,
            n_oversamples=self._n_oversamples,
            n_power_iter=self._n_power_iter,
            seed=self._seed,
            batch_size=self._batch_size,
            memory_guard=mg,
        )
        assert (
            model.components_ is not None
            and model.singular_values_ is not None
            and model.tfidf_model_ is not None
        )
        self._components = np.asarray(model.components_, dtype=np.float64).copy()
        self._singular_values = np.asarray(model.singular_values_, dtype=np.float64).copy()
        self._vocab = list(model.tfidf_model_.vocab_)
        self._idf = np.asarray(model.tfidf_model_.idf_, dtype=np.float64).copy()
        self._n_components = int(model.n_components_)
        self._n_docs = int(model.n_docs_)
        self._fitted_ = True
        return self

    def transform(self, df):
        self._ensure_ready_for("transform")
        assert (
            self._text_col is not None
            and self._components is not None
            and self._idf is not None
        )
        self._ensure_input_columns([self._text_col], df._columns, operation="transform")

        k = self._n_components
        orig_schema = df._dataset.schema
        assert orig_schema is not None
        out_fields = [orig_schema.field(c) for c in df._columns]
        for j in range(k):
            out_fields.append(
                pa.field(f"{self._output_prefix}_{j}", pa.float64(), nullable=True)
            )
        out_schema = pa.schema(out_fields)

        col = self._text_col
        comp_T = self._components.T
        tfidf_helper = TfidfModel(
            vocab=list(self._vocab),
            idf=self._idf,
            params={"sublinear_tf": self._sublinear_tf},
        )
        mg = getattr(df, "_memory_guard", None)

        def _iter_pred():
            for b, M_b in zip(
                df._iter_filtered_batches(batch_size=self._batch_size),
                tfidf_helper.transform_iter(
                    df,
                    text_col=col,
                    batch_size=self._batch_size,
                    memory_guard=mg,
                ),
            ):
                if mg is not None and hasattr(mg, "check_batch"):
                    mg.check_batch(b, name="lsa.transform", extra_factor=2.0)
                Z_b = M_b @ comp_T
                to_arr = getattr(Z_b, "toarray", None)
                if callable(to_arr):
                    Z_b = to_arr()
                Z_arr = np.asarray(Z_b, dtype=np.float64)
                arrays = [b.column(c) for c in df._columns]
                for j in range(k):
                    arrays.append(pa.array(Z_arr[:, j], type=pa.float64()))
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

        V = len(self._vocab) if self._vocab else self._vocab_size_init
        try:
            return int(
                estimate_card_state_bytes(
                    "fit_lsa",
                    dc,
                    d_override=V,
                    k=self._n_components_init,
                    n_oversamples=self._n_oversamples,
                )
            )
        except KeyError:
            L = min(V, self._n_components_init + self._n_oversamples)
            return int(V * L * 8 * 2 + L * L * 8 + 256)

    def state_bytes(self) -> int:
        if (
            not self._fitted_
            or self._components is None
            or self._singular_values is None
            or self._idf is None
        ):
            return 0
        tfidf_helper = TfidfModel(
            vocab=self._vocab,
            idf=self._idf,
            params={"sublinear_tf": self._sublinear_tf},
        )
        return int(
            256
            + self._components.nbytes
            + self._singular_values.nbytes
            + tfidf_helper.state_nbytes()
        )

    def to_dict(self) -> dict:
        return {
            "text_col": self._text_col,
            "n_components_init": self._n_components_init,
            "vocab_size_init": self._vocab_size_init,
            "sublinear_tf": self._sublinear_tf,
            "n_oversamples": self._n_oversamples,
            "n_power_iter": self._n_power_iter,
            "seed": self._seed,
            "batch_size": self._batch_size,
            "output_prefix": self._output_prefix,
            "n_components": self._n_components,
            "n_docs": self._n_docs,
            "vocab": list(self._vocab),
            "idf": self._idf.tolist() if self._idf is not None else None,
            "components": self._components.tolist() if self._components is not None else None,
            "singular_values": (
                self._singular_values.tolist()
                if self._singular_values is not None
                else None
            ),
            "fitted": bool(self._fitted_),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "LSA":
        obj = cls(
            text_col=d.get("text_col"),
            n_components=d.get("n_components_init", 100),
            vocab_size=d.get("vocab_size_init", 10000),
            sublinear_tf=d.get("sublinear_tf", True),
            n_oversamples=d.get("n_oversamples", 10),
            n_power_iter=d.get("n_power_iter", 4),
            seed=d.get("seed", 0),
            batch_size=d.get("batch_size"),
            output_prefix=d.get("output_prefix", "lsa"),
        )
        if d.get("fitted") and d.get("components") is not None:
            obj._components = np.asarray(d["components"], dtype=np.float64)
            obj._singular_values = np.asarray(d["singular_values"], dtype=np.float64)
            obj._vocab = list(d.get("vocab", []))
            obj._idf = np.asarray(d["idf"], dtype=np.float64)
            obj._n_components = int(d.get("n_components", len(obj._singular_values)))
            obj._n_docs = int(d.get("n_docs", 0))
            obj._fitted_ = True
        return obj


def _register_lsa():
    """Register LSA with Pipeline step registry."""
    try:
        from cadw.pipeline import register_step_type
    except Exception:
        return
    try:
        register_step_type(LSA.__name__, LSA)
    except Exception:
        pass


_register_lsa()
