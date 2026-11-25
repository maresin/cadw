"""BIRCH CF-tree streaming clustering (D.5.4, v0.9.40).

Reference: Zhang, Ramakrishnan, Livny, *BIRCH: An Efficient Data Clustering
Method for Very Large Databases*, SIGMOD 1996.
See DECISION_LOG for algorithm reference.

CF = (N, LS, SS) is the sufficient statistic of a sub-cluster: N points,
vector sum LS, sum of squares SS. Streaming insertion walks the tree from
the root to the closest child whose radius after insertion stays below
`threshold`; if no child absorbs the point a new leaf CF is created and the
node is split when its fan-out exceeds `branching_factor`. On close() the
leaf CFs are agglomerated into k final clusters (the paper's phase 3).

State is O(#CF nodes) in `(2d+1)` floats per node, independent of N. No
point is retained after insertion -- the whole model is the tree itself.
"""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
import pyarrow as pa

from cadw.core.memory_guard import MemoryGuard
from cadw.dataset import Dataset
from cadw.ml._common import _stack_numeric as _stack_numeric_safe
from cadw.ml._logging import log_fit
from cadw.steps.base import Model


class _CF:
    """A cluster feature: (N, LS, SS)."""

    __slots__ = ("n", "ls", "ss", "children")

    def __init__(self, d):
        self.n = 0.0
        self.ls = np.zeros(d, dtype=np.float64)
        self.ss = np.zeros(d, dtype=np.float64)
        self.children = []

    @property
    def centroid(self):
        return self.ls / max(self.n, 1e-300)

    def radius_after(self, x):
        """Radius of the sub-cluster if x were added."""
        n2 = self.n + 1
        ls2 = self.ls + x
        ss2 = self.ss + x * x
        mu2 = ls2 / n2
        mse = float(np.sum(ss2) / n2 - np.sum(mu2 * mu2))
        return float(np.sqrt(max(mse, 0.0)))

    def add(self, x):
        self.n += 1
        self.ls += x
        self.ss += x * x

    def absorb(self, other):
        self.n += other.n
        self.ls += other.ls
        self.ss += other.ss


class _Node:
    """A leaf node holding CFs; kept simple with one level for the model."""

    __slots__ = ("entries", "branching_factor")

    def __init__(self, branching_factor):
        self.entries = []
        self.branching_factor = int(branching_factor)


def _node_to_dict(node: _Node) -> dict:
    return {
        "branching_factor": int(node.branching_factor),
        "entries": [
            {
                "n": float(cf.n),
                "ls": cf.ls.tolist(),
                "ss": cf.ss.tolist(),
                "children": [_node_to_dict(ch) for ch in cf.children],
            }
            for cf in node.entries
        ],
    }


def _node_from_dict(d: dict, dim: int) -> _Node:
    node = _Node(int(d.get("branching_factor", 50)))
    for item in d.get("entries", []):
        cf = _CF(dim)
        cf.n = float(item["n"])
        cf.ls = np.asarray(item["ls"], dtype=np.float64)
        cf.ss = np.asarray(item["ss"], dtype=np.float64)
        cf.children = [_node_from_dict(ch, dim) for ch in item.get("children", [])]
        node.entries.append(cf)
    return node


class BIRCHModel:
    """Fitted BIRCH model: leaf CFs, final centroids and labels."""

    def __init__(self, cf_root, n_clusters, centers, feature_cols, params):
        self.cf_root_ = cf_root
        self.n_clusters_ = int(n_clusters)
        self.centers_ = np.asarray(centers, dtype=np.float64)
        self.feature_cols_ = list(feature_cols)
        self.params_ = dict(params)
        self.fitted_ = True

    def _cf_count(self):
        return int(sum(1 for _ in self._iter_cfs()))

    def _iter_cfs(self):
        stack = [self.cf_root_]
        while stack:
            node = stack.pop()
            for cf in node.entries:
                yield cf
                if cf.children:
                    stack.extend(cf.children)

    def state_nbytes(self):
        _, d = self.centers_.shape
        per_cf = (2 * d + 1) * 8 + 32
        return int(self._cf_count() * per_cf + self.centers_.nbytes + 512)

    def to_dict(self):
        return {
            "n_clusters": self.n_clusters_,
            "n_cf": self._cf_count(),
            "params": self.params_,
            "feature_cols": list(self.feature_cols_),
            "centers": self.centers_.tolist(),
            "cf_root": _node_to_dict(self.cf_root_),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "BIRCHModel":
        centers = np.asarray(d["centers"], dtype=np.float64)
        _, dim = centers.shape
        cf_root = _node_from_dict(d["cf_root"], dim)
        return cls(
            cf_root=cf_root,
            n_clusters=int(d["n_clusters"]),
            centers=centers,
            feature_cols=d["feature_cols"],
            params=d.get("params", {}),
        )

    def _assign(self, X):
        d2 = (np.sum(X * X, axis=1)[:, None]
              - 2.0 * X @ self.centers_.T
              + np.sum(self.centers_ * self.centers_, axis=1)[None, :])
        return np.argmin(np.maximum(d2, 0.0), axis=1).astype(np.int64)

    def predict_numpy(self, X: np.ndarray) -> np.ndarray:
        """Predict cluster labels directly on a 2D numpy feature matrix."""
        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        return self._assign(arr)

    def predict(self, df, memory_guard=None):
        if isinstance(df, np.ndarray):
            return self.predict_numpy(df)
        mg = memory_guard or df._memory_guard
        out = []
        for b in df._iter_filtered_batches():
            mg.check_batch(b, name="birch.predict", extra_factor=3.0)
            out.append(self._assign(_stack_numeric_safe(b, self.feature_cols_)))
        return np.concatenate(out) if out else np.zeros(0, dtype=np.int64)

def _insert(root, x, threshold, branching_factor, d):
    """Streaming insert of one point into a one-level CF tree."""
    entries = root.entries
    if entries:
        n = np.fromiter((c.n for c in entries), dtype=np.float64, count=len(entries))
        LS = np.array([c.ls for c in entries], dtype=np.float64)
        SS = np.array([c.ss for c in entries], dtype=np.float64)
        n2 = n + 1.0
        ls2 = LS + x
        ss2 = SS + x * x
        mu2 = ls2 / n2[:, None]
        mse = ss2.sum(axis=1) / n2 - (mu2 * mu2).sum(axis=1)
        r = np.sqrt(np.maximum(mse, 0.0))
        ok = r <= threshold
        if ok.any():
            r_masked = np.where(ok, r, np.inf)
            best = int(np.argmin(r_masked))
            entries[best].add(x)
            return
    cf = _CF(d)
    cf.add(x)
    entries.append(cf)
    if len(entries) > branching_factor:
        centers = np.array([c.centroid for c in entries])
        n_e = len(entries)
        best_dist = np.inf
        best_i, best_j = 0, 1
        for i in range(n_e - 1):
            d2_i = np.sum((centers[i + 1:] - centers[i]) ** 2, axis=1)
            j_local = int(np.argmin(d2_i))
            if d2_i[j_local] < best_dist:
                best_dist = d2_i[j_local]
                best_i, best_j = i, i + 1 + j_local
        entries[best_i].absorb(entries[best_j])
        del entries[best_j]


def fit_birch(df, X_cols, *, n_clusters=8, threshold=0.5,
              branching_factor=50, max_iter=20,
              memory_guard: Optional[MemoryGuard] = None,
              batch_size: "int | None" = None):
    """Fit a BIRCH CF tree streaming over the input, then agglomerate."""
    cols = [X_cols] if isinstance(X_cols, str) else list(X_cols)
    if not cols:
        raise ValueError("fit_birch: X_cols must be non-empty")
    if n_clusters < 1:
        raise ValueError("fit_birch: n_clusters must be >= 1")
    if threshold <= 0:
        raise ValueError("fit_birch: threshold must be > 0")
    if branching_factor < 2:
        raise ValueError("fit_birch: branching_factor must be >= 2")
    for c in cols:
        if c not in df._columns:
            raise KeyError(f"fit_birch: column {c!r} not in {df._columns}")
    mg = memory_guard or df._memory_guard
    d = len(cols)
    if batch_size is None:
        k_bound = min(int(n_clusters), int(branching_factor))
        state_est = int(
            branching_factor * ((2 * d + 1) * 8 + 32)
            + k_bound * d * 8
            + 512
        )
        row_size = mg.estimate_row_size_from_schema(df._dataset.schema)
        batch_size = mg.get_batch_rows(
            row_size_bytes=row_size,
            expansion_factor=3.0,
            state_bytes=state_est,
        )
    root = _Node(branching_factor)
    n = 0
    for b in df._iter_filtered_batches(batch_size=batch_size):
        mg.check_batch(b, name="birch.fit", extra_factor=3.0)
        X = _stack_numeric_safe(b, cols)
        if np.isnan(X).any():
            raise ValueError("fit_birch: nulls in features")
        for row in X:
            _insert(root, row, threshold, branching_factor, d)
            n += 1
        mg.check_state(len(root.entries) * (2 * d + 1) * 8 + 256,
                       name="birch.state")
    if n == 0:
        raise ValueError("fit_birch: empty input")
    cfs = list(root.entries)
    if not cfs:
        raise ValueError("fit_birch: no CFs built")
    k = min(int(n_clusters), len(cfs))
    cents = np.array([c.centroid for c in cfs])
    wts = np.array([c.n for c in cfs])
    rng = np.random.RandomState(0)
    order = np.argsort(-wts)
    centers = [cents[order[0]]]
    for _ in range(1, k):
        d2 = np.min(np.sum((cents[:, None, :] - np.array(centers)[None, :, :]) ** 2,
                           axis=2), axis=1)
        probs = d2 * wts
        s = probs.sum()
        if s <= 0:
            j = int(rng.randint(len(cents)))
        else:
            j = int(rng.choice(len(cents), p=probs / s))
        centers.append(cents[j])
    centers = np.array(centers)
    for _ in range(int(max_iter)):
        d2 = (np.sum(cents * cents, axis=1)[:, None]
              - 2.0 * cents @ centers.T
              + np.sum(centers * centers, axis=1)[None, :])
        lab = np.argmin(np.maximum(d2, 0.0), axis=1)
        new = centers.copy()
        for j in range(k):
            mask = lab == j
            if mask.any():
                new[j] = (cents[mask] * wts[mask, None]).sum(axis=0) / wts[mask].sum()
        if np.allclose(new, centers):
            centers = new
            break
        centers = new
    model = BIRCHModel(root, k, centers, cols,
                       {"n_clusters": k, "threshold": threshold,
                        "branching_factor": branching_factor,
                        "max_iter": max_iter})
    log_fit("birch", state_bytes=model.state_nbytes())
    mg.check_state(model.state_nbytes(), name="birch.model")
    return model


class BIRCH(Model):
    """BIRCH CF-tree streaming clustering step.

    Pattern C — публичное numpy-ядро.
    Wraps `fit_birch` and `BIRCHModel` for Pipeline and standalone Step usage.
    """
    is_barrier = True
    cadw_function = "fit_birch"

    def __init__(
        self,
        X_cols: Optional[Sequence[str]] = None,
        *,
        n_clusters: int = 8,
        threshold: float = 0.5,
        branching_factor: int = 50,
        max_iter: int = 20,
        batch_size: Optional[int] = None,
        output_col: str = "cluster",
    ) -> None:
        if isinstance(X_cols, str):
            X_cols = [X_cols]
        self._X_cols: Optional[list[str]] = (
            list(X_cols) if X_cols is not None else None
        )
        self._n_clusters = int(n_clusters)
        self._threshold = float(threshold)
        self._branching_factor = int(branching_factor)
        self._max_iter = int(max_iter)
        self._batch_size = batch_size
        self._output_col = str(output_col)
        self._model: Optional[BIRCHModel] = None

    @property
    def model_(self) -> Optional[BIRCHModel]:
        return self._model

    @property
    def centers_(self) -> Optional[np.ndarray]:
        return self._model.centers_ if self._model is not None else None

    @property
    def n_clusters_(self) -> int:
        return self._model.n_clusters_ if self._model is not None else 0

    def _resolve_cols(self, df) -> list[str]:
        if self._X_cols is not None:
            return list(self._X_cols)
        cols = []
        for c in df.columns:
            t = df._dataset.schema.field(c).type
            if pa.types.is_integer(t) or pa.types.is_floating(t):
                cols.append(c)
        if not cols:
            raise ValueError("BIRCH: X_cols must be non-empty")
        return cols

    def fit(self, df, target=None, *, memory_guard: Optional[MemoryGuard] = None):
        cols = self._resolve_cols(df)
        self._X_cols = cols
        mg = memory_guard or getattr(df, "_memory_guard", None)
        self._model = fit_birch(
            df,
            cols,
            n_clusters=self._n_clusters,
            threshold=self._threshold,
            branching_factor=self._branching_factor,
            max_iter=self._max_iter,
            memory_guard=mg,
            batch_size=self._batch_size,
        )
        self._fitted_ = True
        return self

    def predict(self, df):
        assert self._X_cols is not None and self._model is not None
        self._ensure_ready_for("predict")
        assert self._X_cols is not None and self._model is not None
        self._ensure_input_columns(
            self._X_cols, df._columns, operation="predict"
        )
        orig_schema = df._dataset.schema
        assert orig_schema is not None
        out_fields = [orig_schema.field(c) for c in df._columns]
        out_fields.append(pa.field(self._output_col, pa.int64(), nullable=True))
        out_schema = pa.schema(out_fields)

        cols = self._X_cols
        model = self._model
        mg = getattr(df, "_memory_guard", None)

        def _iter_pred():
            for b in df._iter_filtered_batches(batch_size=self._batch_size):
                if mg is not None and hasattr(mg, "check_batch"):
                    mg.check_batch(b, name="birch.predict", extra_factor=3.0)
                X_b = _stack_numeric_safe(b, cols)
                preds = model._assign(X_b)
                arrays = [b.column(c) for c in df._columns]
                arrays.append(pa.array(preds, type=pa.int64()))
                yield pa.RecordBatch.from_arrays(arrays, schema=out_schema)

        new_ds = Dataset.from_batches(
            out_schema, _iter_pred(), df._new_dataset_dir()
        )
        return df.__class__(
            new_ds,
            memory_guard=df._memory_guard,
            spill_dir=df._spill_dir,
        )

    def predict_numpy(self, X: np.ndarray) -> np.ndarray:
        """Alias to BIRCHModel.predict_numpy(X)."""
        assert self._model is not None
        self._ensure_ready_for("predict_numpy")
        assert self._model is not None
        return self._model.predict_numpy(X)

    def estimate_state_bytes(self, dc) -> int:
        from cadw.core.yaml_formula_model import estimate_card_state_bytes

        d = len(self._X_cols) if self._X_cols is not None else len(dc.schema)
        return int(
            estimate_card_state_bytes(
                "fit_birch",
                dc,
                d_override=d,
                n_clusters=self._n_clusters,
                branching_factor=self._branching_factor,
            )
        )

    def state_bytes(self) -> int:
        if self._model is None:
            return 0
        return int(self._model.state_nbytes())

    def to_dict(self) -> dict:
        out = {
            "X_cols": self._X_cols,
            "n_clusters": self._n_clusters,
            "threshold": self._threshold,
            "branching_factor": self._branching_factor,
            "max_iter": self._max_iter,
            "batch_size": self._batch_size,
            "output_col": self._output_col,
        }
        if self._model is not None:
            out["state"] = self._model.to_dict()
        return out

    @classmethod
    def from_dict(cls, d: dict) -> "BIRCH":
        step = cls(
            X_cols=d.get("X_cols"),
            n_clusters=d.get("n_clusters", 8),
            threshold=d.get("threshold", 0.5),
            branching_factor=d.get("branching_factor", 50),
            max_iter=d.get("max_iter", 20),
            batch_size=d.get("batch_size"),
            output_col=d.get("output_col", "cluster"),
        )
        st = d.get("state")
        if st is not None:
            step._model = BIRCHModel.from_dict(st)
            step._fitted_ = True
        return step


def _register_birch():
    """Register BIRCH with Pipeline step registry."""
    try:
        from cadw.pipeline import register_step_type
    except Exception:
        return
    try:
        register_step_type(BIRCH.__name__, BIRCH)
    except Exception:
        pass


_register_birch()
