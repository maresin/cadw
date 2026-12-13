"""Heterogeneous Out-of-Core Consensus Clustering Ensemble.

Combines clustering models of diverse inductive biases (by default:
KMeans [centroid] + BIRCH [hierarchical CF-tree] + GMM [probabilistic])
via streaming O(K^2) contingency-matrix label alignment (Hungarian matching)
and batch-wise majority voting with consensus confidence scores.
"""
from __future__ import annotations

import copy
import importlib
from typing import Any, Optional, Sequence

import numpy as np
import pyarrow as pa
def linear_sum_assignment(cost_matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact Hungarian (Jonker-Volgenant) minimum-weight assignment in pure NumPy."""
    C = np.asarray(cost_matrix, dtype=np.float64)
    if C.ndim != 2:
        raise ValueError("cost_matrix must be 2D")
    n_rows, n_cols = C.shape
    if n_rows == 0 or n_cols == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    transposed = n_rows > n_cols
    if transposed:
        C = C.T
        n_rows, n_cols = C.shape
    u = np.zeros(n_rows + 1, dtype=np.float64)
    v = np.zeros(n_cols + 1, dtype=np.float64)
    p = np.zeros(n_cols + 1, dtype=np.int64)
    way = np.zeros(n_cols + 1, dtype=np.int64)
    for i in range(1, n_rows + 1):
        p[0] = i
        j0 = 0
        minv = np.full(n_cols + 1, np.inf, dtype=np.float64)
        used = np.zeros(n_cols + 1, dtype=bool)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = np.inf
            j1 = 0
            row_c = C[i0 - 1]
            for j in range(1, n_cols + 1):
                if not used[j]:
                    cur = row_c[j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(n_cols + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break
    row_ind = np.empty(n_rows, dtype=np.int64)
    col_ind = np.empty(n_rows, dtype=np.int64)
    for j in range(1, n_cols + 1):
        if p[j] > 0:
            row_ind[p[j] - 1] = p[j] - 1
            col_ind[p[j] - 1] = j - 1
    if transposed:
        return col_ind, row_ind
    return row_ind, col_ind

from cadw.core.memory_guard import MemoryGuard
from cadw.dataset import Dataset
from cadw.ops.reduce import ReduceOp, reduce
from cadw.steps.base import Model

_HEADER_BYTES = 256


class _ContingencyOp(ReduceOp):
    """Streaming O(K^2) contingency matrix accumulator for label alignment."""

    def __init__(self, k_ref: int, k_other: int) -> None:
        self.k_ref = int(k_ref)
        self.k_other = int(k_other)

    def init(self) -> np.ndarray:
        return np.zeros((self.k_ref, self.k_other), dtype=np.int64)

    def update(self, state: np.ndarray, batch: pa.RecordBatch) -> np.ndarray:
        ref = batch.column(0).to_numpy(zero_copy_only=False).astype(np.int64, copy=False)
        oth = batch.column(1).to_numpy(zero_copy_only=False).astype(np.int64, copy=False)
        mask = (ref >= 0) & (ref < self.k_ref) & (oth >= 0) & (oth < self.k_other)
        if np.any(mask):
            np.add.at(state, (ref[mask], oth[mask]), 1)
        return state

    def merge(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return a + b

    def finalize(self, state: np.ndarray) -> np.ndarray:
        return state

    def state_nbytes(self, state: np.ndarray) -> int:
        return int(state.nbytes) + 64

    def estimate_state_nbytes(self) -> int:
        return self.k_ref * self.k_other * 8 + 64


def _clone_clusterer(est: Any) -> Any:
    if hasattr(est, "to_dict") and hasattr(type(est), "from_dict"):
        d = est.to_dict()
        d.pop("fitted", None)
        d.pop("state", None)
        return type(est).from_dict(d)
    return copy.deepcopy(est)


def _infer_label_col(est: Any) -> str:
    if hasattr(est, "_output_col") and est._output_col:
        return str(est._output_col)
    if hasattr(est, "output_col") and est.output_col:
        return str(est.output_col)
    return "cluster"


def _default_heterogeneous_clusterers(
    X_cols: Optional[Sequence[str]],
    n_clusters: int,
    random_state: Optional[int],
    batch_size: Optional[int],
) -> list[tuple[str, Any]]:
    from cadw.ml.kmeans import KMeans
    from cadw.ml.birch import BIRCH
    from cadw.ml.gmm import GMM

    cols = list(X_cols) if X_cols is not None else None
    seed = int(random_state) if random_state is not None else 42
    return [
        ("kmeans", KMeans(X_cols=cols, k=n_clusters, seed=seed, batch_size=batch_size)),
        ("birch", BIRCH(X_cols=cols, n_clusters=n_clusters, batch_size=batch_size)),
        ("gmm", GMM(X_cols=cols, n_components=n_clusters, random_state=seed, batch_size=batch_size)),
    ]


class ConsensusClustering(Model):
    """Heterogeneous out-of-core consensus clustering ensemble step.

    Combines diverse clustering families (default: KMeans + BIRCH + GMM),
    aligns cluster IDs to a reference partition using streaming O(K^2)
    Hungarian matching, and outputs majority-vote cluster labels + confidence.
    """

    is_barrier = True
    requires_target = False
    cadw_function = "fit_consensus_clustering"

    __slots__ = (
        "_X_cols",
        "_clusterer_specs",
        "_n_clusters",
        "_weights",
        "_random_state",
        "_batch_size",
        "_output_col",
        "_confidence_col",
        "_fitted_clusterers",
        "_label_maps",
    )

    def __init__(
        self,
        X_cols: Optional[Sequence[str] | str] = None,
        *,
        n_clusters: int = 3,
        clusterers: Optional[Sequence[tuple[str, Any]]] = None,
        weights: Optional[Sequence[float]] = None,
        random_state: Optional[int] = 42,
        batch_size: Optional[int] = None,
        output_col: str = "cluster",
        confidence_col: str = "consensus_confidence",
    ) -> None:
        if int(n_clusters) < 2:
            raise ValueError(f"ConsensusClustering: n_clusters must be >= 2; got {n_clusters}")
        if isinstance(X_cols, str):
            self._X_cols: Optional[list[str]] = [X_cols]
        elif X_cols is not None:
            self._X_cols = list(X_cols)
        else:
            self._X_cols = None

        self._n_clusters = int(n_clusters)
        self._clusterer_specs: Optional[list[tuple[str, Any]]] = (
            [(str(n), est) for n, est in clusterers] if clusterers is not None else None
        )
        self._weights: Optional[list[float]] = [float(w) for w in weights] if weights is not None else None
        self._random_state = random_state
        self._batch_size = batch_size
        self._output_col = str(output_col)
        self._confidence_col = str(confidence_col)

        self._fitted_clusterers: list[tuple[str, Any, str]] = []
        self._label_maps: list[list[int]] = []

    @property
    def clusterers_(self) -> list[tuple[str, Any]]:
        return [(name, est) for name, est, _ in self._fitted_clusterers]

    def _resolve_cols(self, df) -> list[str]:
        if self._X_cols is not None:
            return list(self._X_cols)
        schema = df._dataset.schema
        assert schema is not None
        cols = [
            c for c in df._columns
            if pa.types.is_integer(schema.field(c).type) or pa.types.is_floating(schema.field(c).type)
        ]
        if not cols:
            raise ValueError("ConsensusClustering: no numeric feature columns found")
        return cols

    def _normalized_weights(self, m: int) -> np.ndarray:
        if self._weights is None:
            return np.full(m, 1.0 / m, dtype=np.float64)
        if len(self._weights) != m:
            raise ValueError(f"ConsensusClustering: len(weights)={len(self._weights)} != n_clusterers={m}")
        w = np.asarray(self._weights, dtype=np.float64)
        s = float(w.sum())
        if s <= 0.0:
            raise ValueError("ConsensusClustering: sum of weights must be positive")
        return w / s

    def fit(self, df, target=None, *, memory_guard: Optional[MemoryGuard] = None):
        cols = self._resolve_cols(df)
        self._X_cols = cols
        mg = memory_guard if memory_guard is not None else getattr(df, "_memory_guard", None)
        if mg is None:
            mg = MemoryGuard(max_memory_mb=64)

        raw_specs = (
            self._clusterer_specs
            if self._clusterer_specs is not None
            else _default_heterogeneous_clusterers(cols, self._n_clusters, self._random_state, self._batch_size)
        )
        if not raw_specs:
            raise ValueError("ConsensusClustering: clusterers must be non-empty")

        fitted: list[tuple[str, Any, str]] = []
        pred_dfs = []
        for name, est in raw_specs:
            clone = _clone_clusterer(est)
            if hasattr(clone, "_X_cols"):
                clone._X_cols = list(cols)
            try:
                clone.fit(df, memory_guard=mg)
            except TypeError:
                clone.fit(df)
            lcol = _infer_label_col(clone)
            fitted.append((str(name), clone, lcol))
            pred_dfs.append(clone.predict(df))

        k = self._n_clusters
        label_maps: list[list[int]] = [list(range(k))]
        ref_df, ref_col = pred_dfs[0], fitted[0][2]

        for j in range(1, len(fitted)):
            oth_df, oth_col = pred_dfs[j], fitted[j][2]

            def _iter_pairs(rdf=ref_df, rcol=ref_col, odf=oth_df, ocol=oth_col):
                pair_schema = pa.schema([pa.field("r", pa.int64()), pa.field("o", pa.int64())])
                for rb, ob in zip(rdf._iter_filtered_batches(), odf._iter_filtered_batches()):
                    yield pa.RecordBatch.from_arrays(
                        [rb.column(rcol), ob.column(ocol)], schema=pair_schema
                    )

            cont = reduce(_iter_pairs(), _ContingencyOp(k, k), mg, log=False)
            row_ind, col_ind = linear_sum_assignment(-cont)
            mapping = list(range(k))
            for r_id, c_id in zip(row_ind, col_ind):
                mapping[int(c_id)] = int(r_id)
            label_maps.append(mapping)

        self._fitted_clusterers = fitted
        self._label_maps = label_maps
        self._fitted_ = True
        return self

    def predict(self, df):
        if not getattr(self, "_fitted_", False):
            raise RuntimeError("ConsensusClustering: call fit() before predict()")
        from cadw import CadwDataFrame
        mg = getattr(df, "_memory_guard", None) or MemoryGuard(max_memory_mb=64)
        m = len(self._fitted_clusterers)
        k = self._n_clusters
        weights = self._normalized_weights(m)

        pred_dfs = [est.predict(df) for _, est, _ in self._fitted_clusterers]
        iters = [pdf._iter_filtered_batches() for pdf in pred_dfs]

        out_schema = pa.schema([
            *list(df._dataset.schema),
            pa.field(self._output_col, pa.int64()),
            pa.field(self._confidence_col, pa.float64()),
        ])

        def _iter_out():
            for orig_b in df._iter_filtered_batches():
                mg.check_batch(orig_b, name="consensus_clustering.predict", extra_factor=2.0)
                n_b = orig_b.num_rows
                member_batches = [next(it) for it in iters]
                if n_b == 0:
                    continue
                votes = np.zeros((n_b, k), dtype=np.float64)
                for j, ((_, _, lcol), lmap, mb) in enumerate(
                    zip(self._fitted_clusterers, self._label_maps, member_batches)
                ):
                    raw_lbl = mb.column(lcol).to_numpy(zero_copy_only=False).astype(np.int64, copy=False)
                    lut = np.asarray(lmap, dtype=np.int64)
                    valid = (raw_lbl >= 0) & (raw_lbl < k)
                    aligned = np.where(valid, lut[np.clip(raw_lbl, 0, k - 1)], -1)
                    for cid in range(k):
                        votes[aligned == cid, cid] += weights[j]

                best_cluster = np.argmax(votes, axis=1).astype(np.int64)
                confidence = np.max(votes, axis=1).astype(np.float64)
                arrays = [orig_b.column(c) for c in df._columns]
                arrays.append(pa.array(best_cluster, type=pa.int64()))
                arrays.append(pa.array(confidence, type=pa.float64()))
                yield pa.RecordBatch.from_arrays(arrays, schema=out_schema)

        ds = Dataset.from_batches(out_schema, _iter_out(), df._new_dataset_dir())
        return CadwDataFrame(ds, memory_guard=mg, spill_dir=getattr(df, "_spill_dir", None))

    def estimate_state_bytes(self, dc=None) -> int:
        if dc is None:
            from cadw.core.models import DataChars
            dc = DataChars(n_rows=100, schema=pa.schema([]), row_size_bytes=32)
        total = _HEADER_BYTES + len(self._label_maps) * self._n_clusters * 8
        for _, est, _ in self._fitted_clusterers:
            fn = getattr(est, "estimate_state_bytes", None)
            if callable(fn):
                try:
                    total += int(fn(dc))  # type: ignore[arg-type]
                except TypeError:
                    total += int(fn())  # type: ignore[arg-type]
        return total

    def to_dict(self) -> dict[str, Any]:
        members = []
        for name, est, lcol in self._fitted_clusterers:
            cls = type(est)
            members.append({
                "name": name,
                "module": cls.__module__,
                "qualname": cls.__name__,
                "label_col": lcol,
                "state": est.to_dict() if hasattr(est, "to_dict") else {},
            })
        return {
            "X_cols": list(self._X_cols) if self._X_cols is not None else None,
            "n_clusters": self._n_clusters,
            "weights": list(self._weights) if self._weights is not None else None,
            "random_state": self._random_state,
            "batch_size": self._batch_size,
            "output_col": self._output_col,
            "confidence_col": self._confidence_col,
            "fitted": bool(getattr(self, "_fitted_", False)),
            "clusterers": members,
            "label_maps": [list(m) for m in self._label_maps],
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "ConsensusClustering":
        if "state" in d and isinstance(d["state"], dict):
            merged = dict(d)
            merged.update(d["state"])
            d = merged
        obj = cls(
            X_cols=d.get("X_cols"),
            n_clusters=int(d.get("n_clusters", 3)),
            weights=d.get("weights"),
            random_state=d.get("random_state", 42),
            batch_size=d.get("batch_size"),
            output_col=d.get("output_col", "cluster"),
            confidence_col=d.get("confidence_col", "consensus_confidence"),
        )
        fitted_list: list[tuple[str, Any, str]] = []
        for item in d.get("clusterers", []):
            mod = importlib.import_module(item["module"])
            est_cls = getattr(mod, item["qualname"])
            est = est_cls.from_dict(item.get("state", {}))
            fitted_list.append((item["name"], est, item["label_col"]))
        obj._fitted_clusterers = fitted_list
        obj._label_maps = [[int(x) for x in m] for m in d.get("label_maps", [])]
        obj._fitted_ = bool(d.get("fitted", False))
        return obj


def fit_consensus_clustering(
    df,
    X_cols: Optional[Sequence[str] | str] = None,
    *,
    n_clusters: int = 3,
    clusterers: Optional[Sequence[tuple[str, Any]]] = None,
    weights: Optional[Sequence[float]] = None,
    random_state: Optional[int] = 42,
    batch_size: Optional[int] = None,
    output_col: str = "cluster",
    confidence_col: str = "consensus_confidence",
    memory_guard: Optional[MemoryGuard] = None,
) -> ConsensusClustering:
    """Fit a heterogeneous out-of-core ConsensusClustering ensemble on CadwDataFrame."""
    ens = ConsensusClustering(
        X_cols=X_cols,
        n_clusters=n_clusters,
        clusterers=clusterers,
        weights=weights,
        random_state=random_state,
        batch_size=batch_size,
        output_col=output_col,
        confidence_col=confidence_col,
    )
    return ens.fit(df, memory_guard=memory_guard)


from cadw.pipeline import register_step_type as _register_step_type
_register_step_type("ConsensusClustering", ConsensusClustering)
