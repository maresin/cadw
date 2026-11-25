"""Implicit-feedback ALS (D.2.2, Phase D, v0.9.36).

Reference: Hu, Koren, Volinsky, ICDM 2008; implicit.cpu.als (BSD) API.
See DECISION_LOG for algorithm reference.

Out-of-core: the matrix is never materialized. Each sweep sorts the
interactions by user with external_sort, streams the sorted run, and
solves one k x k system per user. State O((U+I)*k) = model, not data.
"""
from __future__ import annotations

import tempfile
from typing import Optional

import numpy as np
import pyarrow as pa

from cadw.core.memory_guard import MemoryGuard
from cadw.ml._logging import log_fit
from cadw.ops.sort import external_sort, read_sorted
from cadw.steps.base import Model


def _iter_user_groups(path, cols):
    """Yield (user, items_array, weights_array) from a user-sorted run."""
    cur = None
    items, wts = [], []
    for b in read_sorted(path, columns=list(cols)):
        u = b.column("u").to_numpy(zero_copy_only=False)
        it = b.column("i").to_numpy(zero_copy_only=False)
        w = b.column("w").to_numpy(zero_copy_only=False)
        for a, bb, c in zip(u, it, w):
            if cur is None:
                cur = a
            elif a != cur:
                yield cur, np.asarray(items, dtype=np.int64), np.asarray(wts, dtype=np.float64)
                items, wts = [], []
                cur = a
            items.append(bb); wts.append(c)
    if cur is not None:
        yield cur, np.asarray(items, dtype=np.int64), np.asarray(wts, dtype=np.float64)


class ALSModel:
    """Implicit-feedback ALS factors."""

    def __init__(self, user_factors, item_factors, user_index, item_index, params,
                 user_col: str = "u", item_col: str = "i"):
        self.user_factors_ = np.asarray(user_factors, dtype=np.float64)
        self.item_factors_ = np.asarray(item_factors, dtype=np.float64)
        self.user_index_ = list(user_index)
        self.item_index_ = list(item_index)
        self._u_pos = {u: i for i, u in enumerate(self.user_index_)}
        self._i_pos = {v: i for i, v in enumerate(self.item_index_)}
        self.params_ = dict(params)
        self.user_col_ = user_col
        self.item_col_ = item_col
        self.fitted_ = True

    def state_nbytes(self):
        """Full model state: factors + index lists + pos dicts + header.

        v0.9.112 (Batch 1, DEC-033): pre-fix returned only factors
        (~30% of actual state at small k), causing MemoryGuard to
        under-estimate peak by ~6x — unsafe for batch sizing.
        Index lists + pos dicts are O(U+I), bounded by cardinality
        not n — still OOC.
        """
        from cadw.ml._memory_estimate import _load_constants
        c = _load_constants()
        dict_b = int(c.get("dict_entry_bytes", 116))
        str_b = int(c.get("py_str_overhead_bytes", 49))
        n_entries = len(self.user_index_) + len(self.item_index_)
        return int(
            self.user_factors_.nbytes
            + self.item_factors_.nbytes
            + n_entries * (dict_b + str_b)
            + 256
        )

    def to_dict(self):
        return {
            "params": self.params_,
            "n_users": len(self.user_index_),
            "n_items": len(self.item_index_),
            "k": int(self.user_factors_.shape[1]),
            "user_col": self.user_col_,
            "item_col": self.item_col_,
            "user_index": list(self.user_index_),
            "item_index": list(self.item_index_),
            "user_factors": self.user_factors_.tolist(),
            "item_factors": self.item_factors_.tolist(),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "ALSModel":
        return cls(
            user_factors=np.asarray(d["user_factors"], dtype=np.float64),
            item_factors=np.asarray(d["item_factors"], dtype=np.float64),
            user_index=d["user_index"],
            item_index=d["item_index"],
            params=d.get("params", {}),
            user_col=d.get("user_col", "u"),
            item_col=d.get("item_col", "i"),
        )

    def scores(self, user, items=None):
        """Score items for a user.

        `items=None`: scores for all train items, shape `(n_train_items,)`.
        `items=[...]`: scores in caller order, shape `(len(items),)`.
        Unknown user or unseen item -> `-inf` (no KeyError), matching the
        "cold item ranks last" convention. Fixed v0.9.46-fix1 (was KeyError).
        """
        ui = self._u_pos.get(user)
        if ui is None:
            shape = (len(items),) if items is not None else (self.item_factors_.shape[0],)
            return np.full(shape, -np.inf, dtype=np.float64)
        if items is None:
            return self.item_factors_ @ self.user_factors_[ui]
        out = np.full(len(items), -np.inf, dtype=np.float64)
        hit_j, hit_pos = [], []
        for j, item in enumerate(items):
            pos = self._i_pos.get(item)
            if pos is not None:
                hit_j.append(j)
                hit_pos.append(pos)
        if hit_pos:
            vals = self.item_factors_[hit_pos] @ self.user_factors_[ui]
            for j, v in zip(hit_j, vals):
                out[j] = v
        return out

    def recommend(self, user, n=10, exclude=None):
        sc = self.scores(user)
        if exclude:
            for i in exclude:
                p = self._i_pos.get(i)
                if p is not None:
                    sc[p] = -np.inf
        order = np.argsort(-sc)[: int(n)]
        return [(self.item_index_[j], float(sc[j])) for j in order]

    def predict(self, X, *, user_col: Optional[str] = None, item_col: Optional[str] = None,
                output_col: str = "score_pred"):
        """Predict interaction scores.

        - np.ndarray (n, 2) of (user_id, item_id) -> np.ndarray (n,) float64
        - CadwDataFrame -> CadwDataFrame with added `{output_col}` (float64)
        """
        if isinstance(X, np.ndarray):
            if X.ndim == 1:
                X = X.reshape(1, -1)
            if X.shape[1] != 2:
                raise ValueError(
                    f"ALSModel.predict: expected 2 columns (user, item), got {X.shape[1]}"
                )
            out = np.full(X.shape[0], -np.inf, dtype=np.float64)
            for idx in range(X.shape[0]):
                ui = self._u_pos.get(X[idx, 0])
                ii = self._i_pos.get(X[idx, 1])
                if ui is not None and ii is not None:
                    out[idx] = float(self.user_factors_[ui] @ self.item_factors_[ii])
            return out

        from cadw.dataframe import CadwDataFrame
        from cadw.dataset import Dataset

        if not isinstance(X, CadwDataFrame):
            raise TypeError(
                f"ALSModel.predict: X must be np.ndarray or CadwDataFrame; got {type(X).__name__}"
            )
        u_col = user_col or self.user_col_
        i_col = item_col or self.item_col_
        for c in (u_col, i_col):
            if c not in X.columns:
                raise KeyError(f"ALSModel.predict: column {c!r} not in df")

        orig_schema = X._dataset.schema
        assert orig_schema is not None
        out_fields = [orig_schema.field(c) for c in X._columns]
        out_fields.append(pa.field(output_col, pa.float64(), nullable=True))
        out_schema = pa.schema(out_fields)

        u_pos = self._u_pos
        i_pos = self._i_pos
        U_fac = self.user_factors_
        I_fac = self.item_factors_

        def _iter_pred():
            for b in X._iter_filtered_batches():
                u_list = b.column(u_col).to_pylist()
                i_list = b.column(i_col).to_pylist()
                n = len(u_list)
                preds = np.full(n, -np.inf, dtype=np.float64)
                hit_idx = []
                hit_u = []
                hit_i = []
                for idx, (uv, iv) in enumerate(zip(u_list, i_list)):
                    up = u_pos.get(uv)
                    ip = i_pos.get(iv)
                    if up is not None and ip is not None:
                        hit_idx.append(idx)
                        hit_u.append(up)
                        hit_i.append(ip)
                if hit_idx:
                    dots = np.einsum("ij,ij->i", U_fac[hit_u], I_fac[hit_i])
                    preds[hit_idx] = dots
                arrays = [b.column(c) for c in X._columns]
                arrays.append(pa.array(preds, type=pa.float64()))
                yield pa.RecordBatch.from_arrays(arrays, schema=out_schema)

        new_ds = Dataset.from_batches(
            out_schema, _iter_pred(), X._new_dataset_dir()
        )
        return CadwDataFrame(
            new_ds,
            memory_guard=X._memory_guard,
            spill_dir=X._spill_dir,
        )


def _objective_streaming(df, X, Y, u_pos, i_pos, user_col, item_col,
                         alpha, reg, mg, batch_size=None):
    """Implicit-feedback objective, streamed over events (v0.9.87).

    Same formula as pre-fix `_objective`: uniform (1 + alpha) weighting
    (weight_col is only used in _solve_user/iter path, not in this
    loss). Bit-identical to in-RAM version up to float summation order.

    sum_{(u,i)} (1 + alpha) * (1 - x_u.y_i)^2 + reg*(||X||^2+||Y||^2)
    The unobserved mass is a constant w.r.t. the factors, so this is
    the Hu-Koren-Volinsky objective that actually moves.

    RAM: O(batch * k) per batch (X[up], Y[ip] fancy index); independent
    of n. Pre-fix held n-sized u_arr/i_arr in RAM alongside u_pos/i_pos
    dicts — silent OOM at n > ~1e7.
    """
    loss_events = 0.0
    for b in df._iter_filtered_batches(batch_size=batch_size):
        mg.check_batch(b, name="als.objective", extra_factor=8.0)
        n = b.num_rows
        if n == 0:
            continue
        u = b.column(user_col).to_pylist()
        i = b.column(item_col).to_pylist()
        up = np.fromiter((u_pos[v] for v in u), dtype=np.int64, count=n)
        ip = np.fromiter((i_pos[v] for v in i), dtype=np.int64, count=n)
        dot = np.einsum("ij,ij->i", X[up], Y[ip])
        loss_events += float(np.sum((1.0 + alpha) * (1.0 - dot) ** 2))
    loss_reg = float(reg * (np.sum(X * X) + np.sum(Y * Y)))
    return loss_events + loss_reg


def _gram(Y):
    return Y.T @ Y


def _solve_user(Yty, Y, items, weights, alpha, reg):
    """One implicit-ALS user update. c = 1 + alpha*w."""
    k = Y.shape[1]
    A = Yty + reg * np.eye(k)
    b = np.zeros(k)
    c = 1.0 + alpha * weights
    for idx, ci in zip(items, c):
        y = Y[idx]
        A += (ci - 1.0) * np.outer(y, y)
        b += ci * y
    return np.linalg.solve(A, b)

def fit_als(df, user_col, item_col, *, weight_col=None, n_factors=16,
            n_iter=10, reg=0.1, alpha=40.0, seed=0,
            memory_guard: Optional[MemoryGuard] = None,
            batch_size: "int | None" = None):
    """Fit implicit-feedback ALS out-of-core (sort by user/item per sweep).

    v0.9.112 (DEC-033): `batch_size` kwarg. None (default) derives from
    MemoryGuard (row_size from schema, expansion_factor 8.0 matches
    check_batch(extra_factor=8.0), state_bytes 0 for discovery — U/I
    unknown before first scan). Propagated to all _iter_filtered_batches
    calls; enables true O(batch) on n axis.
    """
    cols = [user_col, item_col]
    for c in cols + ([weight_col] if weight_col else []):
        if c not in df._columns:
            raise KeyError(f"fit_als: column {c!r} not in {df._columns}")
    mg = memory_guard or df._memory_guard
    if n_factors < 1 or n_iter < 1:
        raise ValueError("fit_als: n_factors and n_iter must be >= 1")
    # v0.9.112: derive batch_size for OOC. state_bytes=0 for discovery
    # (U/I unknown until first scan); later iterations reuse same batch.
    if batch_size is None:
        _row_size = mg.estimate_row_size_from_schema(df._dataset.schema)
        batch_size = mg.get_batch_rows(
            row_size_bytes=_row_size,
            expansion_factor=8.0,
            state_bytes=0,
        )
    rng = np.random.RandomState(int(seed))
    spill = tempfile.mkdtemp(prefix="cadw_als_")

    # v0.9.87-P5a-fix-als: streaming set for unique user/item values.
    # Pre-fix: users/items list accum (O(n)) + np.concatenate (O(n))
    # + np.unique (O(n log n) sort) — ~3n floats @ n=1e8 = silent OOM,
    # guard was only factor state (U+I)*k. Post-fix: O(U + I) Python
    # set state (bounded by cardinality), no n-sized arrays.
    u_set: set = set()
    i_set: set = set()
    n_seen = 0
    for b in df._iter_filtered_batches(batch_size=batch_size):
        mg.check_batch(b, name="als.dict", extra_factor=8.0)
        u_set.update(b.column(user_col).to_pylist())
        i_set.update(b.column(item_col).to_pylist())
        n_seen += b.num_rows
    if n_seen == 0:
        raise ValueError("fit_als: empty input")
    u_vals = np.asarray(sorted(u_set))
    i_vals = np.asarray(sorted(i_set))
    U, I = len(u_vals), len(i_vals)
    from cadw.core.yaml_formula_model import estimate_card_state_bytes
    mg.check_state(estimate_card_state_bytes("fit_als", df, U=U, I=I, n_factors=n_factors), name="als.state")
    u_pos = {v: j for j, v in enumerate(u_vals.tolist())}
    i_pos = {v: j for j, v in enumerate(i_vals.tolist())}

    X = rng.uniform(0.0, 0.01, size=(U, n_factors))
    Y = rng.uniform(0.0, 0.01, size=(I, n_factors))

    def _sorted_batches(by_user):
        """Emit u = group key, i = partner (position space)."""
        for b in df._iter_filtered_batches(batch_size=batch_size):
            u = b.column(user_col).to_numpy(zero_copy_only=False)
            i = b.column(item_col).to_numpy(zero_copy_only=False)
            w = (b.column(weight_col).cast(pa.float64(), safe=False)
                 .to_numpy(zero_copy_only=False) if weight_col else np.ones(len(u)))
            up = np.array([u_pos[v] for v in u.tolist()], dtype=np.int64)
            ip = np.array([i_pos[v] for v in i.tolist()], dtype=np.int64)
            if by_user:
                yield pa.record_batch({"u": pa.array(up), "i": pa.array(ip),
                                       "w": pa.array(w)})
            else:
                yield pa.record_batch({"u": pa.array(ip), "i": pa.array(up),
                                       "w": pa.array(w)})

    upath = external_sort(_sorted_batches(True), ["u"], ["u", "i", "w"],
                          mg, spill + "/u", log=False)
    ipath = external_sort(_sorted_batches(False), ["u"], ["u", "i", "w"],
                          mg, spill + "/i", log=False)

    for it in range(int(n_iter)):
        Yty = _gram(Y)
        for u, its, ws in _iter_user_groups(upath, ["u", "i", "w"]):
            X[u] = _solve_user(Yty, Y, its, ws, alpha, reg)
        Xtx = _gram(X)
        for i, us, ws in _iter_user_groups(ipath, ["u", "i", "w"]):
            Y[i] = _solve_user(Xtx, X, us, ws, alpha, reg)
        loss = _objective_streaming(
            df, X, Y, u_pos, i_pos, user_col, item_col,
            alpha, reg, mg,
            batch_size=batch_size)
        log_fit("als", iter_i=it + 1, iter_n=int(n_iter), loss=loss,
                state_bytes=(U + I) * n_factors * 8)
    model = ALSModel(
        X, Y, u_vals.tolist(), i_vals.tolist(),
        {"n_factors": n_factors, "n_iter": n_iter, "reg": reg,
         "alpha": alpha, "seed": seed},
        user_col=user_col,
        item_col=item_col,
    )
    return model


class ALS(Model):
    """Implicit-feedback ALS collaborative filtering step.

    Pattern C — публичное numpy-ядро.
    Wraps `fit_als` and `ALSModel` for Pipeline and standalone Step usage.
    """
    is_barrier = True
    cadw_function = "fit_als"

    def __init__(
        self,
        user_col: str,
        item_col: str,
        *,
        weight_col: Optional[str] = None,
        output_col: str = "score_pred",
        **kwargs,
    ) -> None:
        self._user_col = user_col
        self._item_col = item_col
        self._weight_col = weight_col
        self._output_col = str(output_col)
        self._kwargs = dict(kwargs)
        self._model: Optional[ALSModel] = None

    @property
    def model_(self) -> Optional[ALSModel]:
        return self._model

    def fit(self, df, target=None, *, memory_guard: Optional[MemoryGuard] = None):
        w_col = self._weight_col if self._weight_col is not None else target
        mg = memory_guard or getattr(df, "_memory_guard", None)
        self._model = fit_als(
            df,
            self._user_col,
            self._item_col,
            weight_col=w_col,
            memory_guard=mg,
            **self._kwargs,
        )
        self._fitted_ = True
        return self

    def predict(self, df):
        assert self._model is not None
        self._ensure_ready_for("predict")
        assert self._model is not None
        self._ensure_input_columns(
            [self._user_col, self._item_col], df._columns, operation="predict"
        )
        return self._model.predict(
            df,
            user_col=self._user_col,
            item_col=self._item_col,
            output_col=self._output_col,
        )

    def predict_numpy(self, X: np.ndarray) -> np.ndarray:
        """Alias to ALSModel.predict(np.ndarray)."""
        assert self._model is not None
        self._ensure_ready_for("predict_numpy")
        assert self._model is not None
        return np.asarray(self._model.predict(X))

    def scores(self, user, items=None) -> np.ndarray:
        assert self._model is not None
        self._ensure_ready_for("scores")
        assert self._model is not None
        return self._model.scores(user, items=items)

    def recommend(self, user, n: int = 10, exclude=None):
        assert self._model is not None
        self._ensure_ready_for("recommend")
        assert self._model is not None
        return self._model.recommend(user, n=n, exclude=exclude)

    def estimate_state_bytes(self, dc) -> int:
        from cadw.core.yaml_formula_model import estimate_card_state_bytes

        n_factors = int(self._kwargs.get("n_factors", 16))
        u_est = int(getattr(dc, "k_est", None) or max(1, min(int(dc.n_rows or 1), 100)))
        i_est = u_est
        return int(
            estimate_card_state_bytes(
                "fit_als", dc, U=u_est, I=i_est, n_factors=n_factors
            )
        )

    def state_bytes(self) -> int:
        if self._model is None:
            return 0
        return int(self._model.state_nbytes())

    def to_dict(self) -> dict:
        out = {
            "user_col": self._user_col,
            "item_col": self._item_col,
            "weight_col": self._weight_col,
            "output_col": self._output_col,
            "kwargs": dict(self._kwargs),
        }
        if self._model is not None:
            out["state"] = self._model.to_dict()
        return out

    @classmethod
    def from_dict(cls, d: dict) -> "ALS":
        step = cls(
            user_col=d["user_col"],
            item_col=d["item_col"],
            weight_col=d.get("weight_col"),
            output_col=d.get("output_col", "score_pred"),
            **d.get("kwargs", {}),
        )
        st = d.get("state")
        if st is not None:
            step._model = ALSModel.from_dict(st)
            step._fitted_ = True
        return step


def _register_als():
    """Register ALS with Pipeline step registry."""
    try:
        from cadw.pipeline import register_step_type
    except Exception:
        return
    try:
        register_step_type(ALS.__name__, ALS)
    except Exception:
        pass


_register_als()
