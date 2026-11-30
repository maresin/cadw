"""Hybrid matrix factorization + content features (D.2.3, v0.9.36).

Reference: Forbes, Zhu, *Content-Boosted Collaborative Filtering for
Improved Recommendations*, UAI 2001 (the "content-boosted" idea);
Melville, Mooney, Nagarajan, *Content-Boosted Collaborative Filtering*,
AAAI 2002; Schein et al., *Methods and Metrics for Cold-Start
Recommendations*, SIGIR 2002 (hybrid for cold start). See
internal algorithm note.

Design: item factors from D.2.2 ALS are extended with content features.
For each item we build a content vector (numeric item features, or a
TF-IDF-like hashed text vector computed on the fly), project it with a
learned linear map, and concatenate:

    item_repr = mf_item_factors + B @ content        (both k-dim)

B is fitted by ridge regression from content to MF item factors on the
items that have interactions — i.e. content is learned to predict the
collaborative signal, which is exactly content-boosting. Cold items
(no interactions) get a content-only representation, so they are
rankable. The user side is unchanged, so scoring is still a dot product.

Why this should beat ALS-only: for cold/low-interaction items the MF
factor is noise; the content projection is a regularized estimate of the
same signal from item metadata.
"""
from __future__ import annotations

import sys as _sys
from typing import Optional, Sequence

import numpy as np
import pyarrow as pa

from cadw.core.memory_guard import MemoryGuard
from cadw.dataset import Dataset
from cadw.ml._logging import log_fit
from cadw.ml.als import ALSModel, fit_als
from cadw.steps.base import Model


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


def _content_matrix(df, item_col, content_cols, items_order):
    """Dense content matrix in items_order (mean-centred, unit-scaled)."""
    pos = {v: j for j, v in enumerate(items_order)}
    C = np.zeros((len(items_order), len(content_cols)), dtype=np.float64)
    seen = np.zeros(len(items_order), dtype=bool)
    for b in df._iter_filtered_batches():
        it = b.column(item_col).to_numpy(zero_copy_only=False)
        vals = [
            b.column(c).cast(pa.float64(), safe=False).to_numpy(zero_copy_only=False)
            for c in content_cols
        ]
        for row, key in enumerate(it.tolist()):
            j = pos.get(key)
            if j is None:
                continue
            C[j] = [v[row] for v in vals]
            seen[j] = True
    mu = C[seen].mean(axis=0) if seen.any() else np.zeros(C.shape[1])
    sd = C[seen].std(axis=0) if seen.any() else np.ones(C.shape[1])
    sd = np.where(sd < 1e-12, 1.0, sd)
    C = (C - mu) / sd
    C[~seen] = 0.0
    return C, seen


class HybridMFModel:
    """ALS factors extended with a learned content projection."""

    def __init__(self, base: ALSModel, B, C, c_cols, ridge, params):
        self.base_ = base
        self.B_ = np.asarray(B, dtype=np.float64)
        self.C_ = np.asarray(C, dtype=np.float64)
        self.content_cols_ = list(c_cols)
        self.ridge_ = float(ridge)
        self.params_ = dict(params)
        self.fitted_ = True

    def state_nbytes(self):
        return int(self.base_.state_nbytes() + self.B_.nbytes + self.C_.nbytes)

    def _item_repr(self):
        """MF item factor + content residual (both k-dimensional).

        The content map predicts the MF factor from item content; adding
        that prediction as a residual keeps the representation in the same
        k-dim user space (so scoring is still one dot product) and shrinks
        the noise in the MF factor for low-interaction items.
        """
        return self.base_.item_factors_ + self.C_ @ self.B_

    def scores(self, user, items=None):
        ui = self.base_._u_pos[user]
        R = self._item_repr()
        if items is None:
            return R @ self.base_.user_factors_[ui]
        pos = [self.base_._i_pos[i] for i in items]
        return R[pos] @ self.base_.user_factors_[ui]

    def recommend(self, user, n=10, exclude=None):
        sc = self.scores(user)
        if exclude:
            for i in exclude:
                p = self.base_._i_pos.get(i)
                if p is not None:
                    sc[p] = -np.inf
        order = np.argsort(-sc)[: int(n)]
        return [(self.base_.item_index_[j], float(sc[j])) for j in order]

    def content_only_scores(self, user, content_rows):
        """Cold start: score never-seen items from content alone."""
        C = np.asarray(content_rows, dtype=np.float64)
        ui = self.base_._u_pos[user]
        return (C @ self.B_) @ self.base_.user_factors_[ui]

    def to_dict(self):
        return {
            "params": self.params_,
            "ridge": self.ridge_,
            "content_cols": self.content_cols_,
            "n_items": len(self.base_.item_index_),
            "k_mf": int(self.base_.item_factors_.shape[1]),
            "k_content": int(self.B_.shape[1]),
        }


def fit_hybrid_mf(
    df,
    user_col,
    item_col,
    content_cols,
    *,
    n_factors=16,
    n_iter=10,
    reg=0.1,
    alpha=40.0,
    ridge=1.0,
    seed=0,
    memory_guard: Optional[MemoryGuard] = None,
) -> HybridMFModel:
    """Fit ALS, then ridge-regress item content onto MF item factors."""
    cols = [content_cols] if isinstance(content_cols, str) else list(content_cols)
    if not cols:
        raise ValueError("fit_hybrid_mf: content_cols must be non-empty")
    for c in cols:
        if c not in df._columns:
            raise KeyError(f"fit_hybrid_mf: content column {c!r} not in {df._columns}")
    mg = memory_guard or df._memory_guard
    base = fit_als(
        df,
        user_col,
        item_col,
        n_factors=n_factors,
        n_iter=n_iter,
        reg=reg,
        alpha=alpha,
        seed=seed,
        memory_guard=mg,
    )
    # v0.9.90-S3 (G2): pre-check BEFORE _content_matrix allocates.
    n_items = len(base.item_index_)
    if mg is not None:
        mg.check_state(n_items * len(cols) * 8, name="hybrid_mf.content")
    C, seen = _content_matrix(df, item_col, cols, base.item_index_)
    Y = base.item_factors_
    # ridge: B = (C_w^T C_w + lambda I)^-1 C_w^T Y_w over items with interactions
    Cw = C[seen]
    Yw = Y[seen]
    A = Cw.T @ Cw + float(ridge) * np.eye(C.shape[1])
    B = np.linalg.solve(A, Cw.T @ Yw)
    log_fit(
        "hybrid_mf",
        loss=float(np.mean((Cw @ B - Yw) ** 2)),
        state_bytes=C.nbytes + B.nbytes,
    )
    return HybridMFModel(
        base,
        B,
        C,
        cols,
        ridge,
        {
            "n_factors": n_factors,
            "n_iter": n_iter,
            "reg": reg,
            "alpha": alpha,
            "ridge": ridge,
            "seed": seed,
        },
    )

class HybridMF(Model):
    """Content-boosted Hybrid Matrix Factorization step (Pattern A — inline).

    - fit(df, target=None) -> self: fits implicit ALS collaborative factors and
      learns linear ridge projection `B_` from item `content_cols` onto MF item
      factors, storing `base_`, `B_`, and normalized content matrix `C_`.
    - predict(df) -> CadwDataFrame: streams `(user_col, item_col)` batches and
      appends hybrid dot-product scores `{output_col}` (float64) out-of-core.
    - to_dict() / from_dict(d) — JSON-compatible state serialization.
    """
    _layer = "intrinsic"
    is_barrier = True
    cadw_function = "fit_hybrid_mf"

    __slots__ = (
        "_user_col",
        "_item_col",
        "_content_cols",
        "_n_factors",
        "_n_iter",
        "_reg",
        "_alpha",
        "_ridge",
        "_seed",
        "_batch_size",
        "_output_col",
        "_base",
        "_B",
        "_C",
    )

    def __init__(
        self,
        user_col: str = "user",
        item_col: str = "item",
        content_cols: Optional[Sequence[str] | str] = None,
        *,
        n_factors: int = 16,
        n_iter: int = 10,
        reg: float = 0.1,
        alpha: float = 40.0,
        ridge: float = 1.0,
        seed: int = 0,
        batch_size: Optional[int] = None,
        output_col: str = "score",
    ) -> None:
        if isinstance(content_cols, str):
            self._content_cols: Optional[list[str]] = [content_cols]
        elif content_cols is not None:
            self._content_cols = list(content_cols)
        else:
            self._content_cols = None

        self._user_col = str(user_col)
        self._item_col = str(item_col)
        self._n_factors = int(n_factors)
        self._n_iter = int(n_iter)
        self._reg = float(reg)
        self._alpha = float(alpha)
        self._ridge = float(ridge)
        self._seed = int(seed)
        self._batch_size = batch_size
        self._output_col = str(output_col)

        self._base: Optional[ALSModel] = None
        self._B: Optional[np.ndarray] = None
        self._C: Optional[np.ndarray] = None

    @property
    def base_(self) -> Optional[ALSModel]:
        return self._base

    @property
    def B_(self) -> Optional[np.ndarray]:
        return self._B

    @property
    def C_(self) -> Optional[np.ndarray]:
        return self._C

    @property
    def content_cols_(self) -> list[str]:
        return list(self._content_cols) if self._content_cols is not None else []

    def _resolve_content_cols(self, df) -> list[str]:
        if self._content_cols is not None:
            cols = list(self._content_cols)
        else:
            exclude = {self._user_col, self._item_col}
            cols = []
            for c in df._columns:
                if c in exclude:
                    continue
                t = df._dataset.schema.field(c).type
                if pa.types.is_integer(t) or pa.types.is_floating(t):
                    cols.append(c)
        if not cols:
            raise ValueError("HybridMF: content_cols must be non-empty")
        for c in [self._user_col, self._item_col] + cols:
            if c not in df._columns:
                raise KeyError(f"HybridMF: column {c!r} not in {df._columns}")
        return cols

    def fit(self, df, target=None, *, memory_guard: Optional[MemoryGuard] = None):
        cols = self._resolve_content_cols(df)
        self._content_cols = cols
        mg = memory_guard if memory_guard is not None else getattr(df, "_memory_guard", None)

        base = fit_als(
            df,
            self._user_col,
            self._item_col,
            n_factors=self._n_factors,
            n_iter=self._n_iter,
            reg=self._reg,
            alpha=self._alpha,
            seed=self._seed,
            memory_guard=mg,
        )
        n_items = len(base.item_index_)
        if mg is not None and hasattr(mg, "check_state"):
            mg.check_state(n_items * len(cols) * 8, name="hybrid_mf.content")

        C, seen = _content_matrix(df, self._item_col, cols, base.item_index_)
        Y = base.item_factors_
        Cw = C[seen]
        Yw = Y[seen]
        A = Cw.T @ Cw + float(self._ridge) * np.eye(C.shape[1])
        B = np.linalg.solve(A, Cw.T @ Yw)

        self._base = base
        self._B = np.asarray(B, dtype=np.float64)
        self._C = np.asarray(C, dtype=np.float64)
        self._fitted_ = True

        try:
            log_fit(
                "hybrid_mf",
                loss=float(np.mean((Cw @ B - Yw) ** 2)),
                state_bytes=self.state_bytes(),
            )
        except Exception:
            pass
        return self

    def _item_repr(self) -> np.ndarray:
        assert self._base is not None and self._C is not None and self._B is not None
        return self._base.item_factors_ + self._C @ self._B

    def scores(self, user, items=None) -> np.ndarray:
        self._ensure_ready_for("scores")
        assert self._base is not None
        ui = self._base._u_pos[user]
        R = self._item_repr()
        if items is None:
            return R @ self._base.user_factors_[ui]
        pos = [self._base._i_pos[i] for i in items]
        return R[pos] @ self._base.user_factors_[ui]

    def recommend(self, user, n: int = 10, exclude=None) -> list[tuple]:
        self._ensure_ready_for("recommend")
        assert self._base is not None
        sc = self.scores(user)
        if exclude:
            for i in exclude:
                p = self._base._i_pos.get(i)
                if p is not None:
                    sc[p] = -np.inf
        order = np.argsort(-sc)[: int(n)]
        return [(self._base.item_index_[j], float(sc[j])) for j in order]

    def content_only_scores(self, user, content_rows) -> np.ndarray:
        self._ensure_ready_for("content_only_scores")
        assert self._base is not None and self._B is not None
        C = np.asarray(content_rows, dtype=np.float64)
        ui = self._base._u_pos[user]
        return (C @ self._B) @ self._base.user_factors_[ui]

    def predict(self, df):
        self._ensure_ready_for("predict")
        assert self._base is not None and self._B is not None and self._C is not None
        self._ensure_input_columns(
            [self._user_col, self._item_col], df._columns, operation="predict"
        )
        orig_schema = df._dataset.schema
        assert orig_schema is not None
        out_fields = [orig_schema.field(c) for c in df._columns]
        out_fields.append(pa.field(self._output_col, pa.float64(), nullable=True))
        out_schema = pa.schema(out_fields)

        user_col = self._user_col
        item_col = self._item_col
        base = self._base
        R = self._item_repr()
        U = base.user_factors_
        u_pos = base._u_pos
        i_pos = base._i_pos
        mg = getattr(df, "_memory_guard", None)

        def _iter_pred():
            for b in df._iter_filtered_batches(batch_size=self._batch_size):
                if mg is not None and hasattr(mg, "check_batch"):
                    mg.check_batch(b, name="hybrid_mf.predict", extra_factor=2.0)
                users = b.column(user_col).to_pylist()
                items = b.column(item_col).to_pylist()
                m = len(users)
                sc_b = np.zeros(m, dtype=np.float64)
                for idx in range(m):
                    ui = u_pos.get(users[idx])
                    ii = i_pos.get(items[idx])
                    if ui is not None and ii is not None:
                        sc_b.put(idx, float(np.dot(R[ii], U[ui])))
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

        n_c = len(self._content_cols) if self._content_cols is not None else max(1, len(dc.schema) - 2)
        return int(
            estimate_card_state_bytes(
                "fit_hybrid_mf",
                dc,
                n_factors=self._n_factors,
                k_content=n_c,
            )
        )

    def state_bytes(self) -> int:
        if not self._fitted_ or self._base is None or self._B is None or self._C is None:
            return 0
        return int(self._base.state_nbytes() + self._B.nbytes + self._C.nbytes)

    def to_dict(self) -> dict:
        base_dict = None
        if self._base is not None:
            base_dict = {
                "user_col": self._base.user_col_,
                "item_col": self._base.item_col_,
                "user_index": list(self._base.user_index_),
                "item_index": list(self._base.item_index_),
                "user_factors": self._base.user_factors_.tolist(),
                "item_factors": self._base.item_factors_.tolist(),
                "params": dict(self._base.params_),
            }
        return {
            "user_col": self._user_col,
            "item_col": self._item_col,
            "content_cols": self._content_cols,
            "n_factors": self._n_factors,
            "n_iter": self._n_iter,
            "reg": self._reg,
            "alpha": self._alpha,
            "ridge": self._ridge,
            "seed": self._seed,
            "batch_size": self._batch_size,
            "output_col": self._output_col,
            "base": base_dict,
            "B": self._B.tolist() if self._B is not None else None,
            "C": self._C.tolist() if self._C is not None else None,
            "fitted": bool(self._fitted_),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "HybridMF":
        obj = cls(
            user_col=d.get("user_col", "user"),
            item_col=d.get("item_col", "item"),
            content_cols=d.get("content_cols"),
            n_factors=d.get("n_factors", 16),
            n_iter=d.get("n_iter", 10),
            reg=d.get("reg", 0.1),
            alpha=d.get("alpha", 40.0),
            ridge=d.get("ridge", 1.0),
            seed=d.get("seed", 0),
            batch_size=d.get("batch_size"),
            output_col=d.get("output_col", "score"),
        )
        if d.get("fitted") and d.get("base") is not None and d.get("B") is not None and d.get("C") is not None:
            bd = d["base"]
            obj._base = ALSModel(
                user_col=bd["user_col"],
                item_col=bd["item_col"],
                user_index=list(bd["user_index"]),
                item_index=list(bd["item_index"]),
                user_factors=np.asarray(bd["user_factors"], dtype=np.float64),
                item_factors=np.asarray(bd["item_factors"], dtype=np.float64),
                params=dict(bd.get("params", {})),
            )
            obj._B = np.asarray(d["B"], dtype=np.float64)
            obj._C = np.asarray(d["C"], dtype=np.float64)
            obj._fitted_ = True
        return obj


def _register_hybrid_mf():
    """Register HybridMF with Pipeline step registry."""
    try:
        from cadw.pipeline import register_step_type
    except Exception:
        return
    try:
        register_step_type(HybridMF.__name__, HybridMF)
    except Exception:
        pass


_register_hybrid_mf()
