"""LambdaMART / lambdarank (D.2.1, Phase D, v0.9.35).

Reference: Burges, *From RankNet to LambdaRank to LambdaMART: An
Overview*, MSR-TR-2010-82; Wu, Burges, Svore, Gao, *Adapting Boosting
for Rank: A Progress Report*, ECIR 2010. LightGBM `objective=lambdarank`
(MIT) is the API reference; LETOR 4.0 / MSLR-WEB10K are the benchmark
sets. See DECISION_LOG for algorithm reference.

Implementation notes:
- Graded relevance y in {0,1,...,k}; queries given by a query column.
- Per iteration: compute lambda gradients and hessians for every document
  from all pairs within a query (O(n_q^2) per query — LETOR queries are
  tens of documents), then fit one regression tree to (lambda, hessian)
  on uniformly-binned features (v0.9.87-P2b-full: uniform bins replace
  pre-P2b quantile edges; same-version determinism preserved).
- State (v0.9.87-P2b-full): ALL n-sized state on SpillDir-backed
  memmap — codes (uint8), y / scores / grad / hess (float64),
  node_id (int32). Tree build is level-synchronous BFS via ReduceOps
  (_AllNodeHistOpCodes_LM / _AssignLeavesOpCodes_LM / _LeafValuesOp_LM);
  no per-row arange over full n, no codes[idx, j] fancy indexing on
  full-n. RAM = O(batch*d + n_nodes*d*bins).
- KNOWN GAP (P2b-full-2 backlog): query grouping uses a Python dict
  (O(n_q) keys + O(n) Python-int row-index values, ~36n transient peak
  at dict-to-array conversion). For n_q > ~1M, use external_sort by
  query. Refuses at guard for very large n.
"""
from __future__ import annotations

import shutil
import tempfile
from typing import Optional, Sequence

import numpy as np
import pyarrow as pa

from cadw.core.memory_guard import MemoryGuard
from cadw.dataset import Dataset
from cadw.ml._logging import log_fit
from cadw.steps.base import Model
from cadw.core.spill import SpillDir
from cadw.ops.reduce import reduce, ReduceOp
from cadw.ops.sort import external_sort
from cadw.ml.gbdt import (
    _binning_pass,
    _find_best_split,
)
from cadw.ml._common import _column_to_f64, _stack_numeric


def _dcg(gains, k):
    gains = np.asarray(gains, dtype=np.float64)[:k]
    if gains.size == 0:
        return 0.0
    disc = 1.0 / np.log2(np.arange(2, gains.size + 2))
    return float((gains * disc).sum())


def ndcg_at_k(y, scores, k=10):
    """NDCG@k for one query."""
    y = np.asarray(y, dtype=np.float64)
    order = np.argsort(-np.asarray(scores, dtype=np.float64), kind="stable")
    gains = 2.0 ** y - 1.0
    ideal = _dcg(np.sort(gains)[::-1], k)
    if ideal <= 0:
        return 1.0
    return _dcg(gains[order], k) / ideal


def _lambda_gradients(scores, y, k, sigma):
    """LambdaRank gradients + hessians for one query, vectorized O(n^2).

    For every pair i<j (only the upper triangle is used):
        dNDCG_ij = |(2^y_i - 2^y_j) * (disc[rank_i] - disc[rank_j])|
        p_ij     = 1 / (1 + exp(s_i - s_j))
        rho_ij   = sigma * p_ij * dNDCG_ij * sign(y_i - y_j)
    lambda_i = sum_j rho_ij - sum_j rho_ji ; hess_i = sum_j w_ij.
    """
    n = scores.shape[0]
    if n < 2:
        return np.zeros(n), np.zeros(n)
    gains = 2.0 ** np.asarray(y, dtype=np.float64) - 1.0
    order = np.argsort(-scores, kind="stable")
    rank = np.empty(n, dtype=np.int64)
    rank[order] = np.arange(n)
    disc = 1.0 / np.log2(np.arange(2, n + 2))
    d = disc[rank]
    diff = scores[:, None] - scores[None, :]
    P = 1.0 / (1.0 + np.exp(np.clip(diff, -50.0, 50.0)))
    D = np.abs(gains[:, None] - gains[None, :]) * np.abs(d[:, None] - d[None, :])
    Y = np.sign(np.asarray(y, dtype=np.float64)[:, None]
                - np.asarray(y, dtype=np.float64)[None, :])
    upper = np.triu(np.ones((n, n), dtype=bool), 1)
    rho = np.where(upper, sigma * P * D * Y, 0.0)
    w = np.where(upper, sigma * sigma * P * (1.0 - P) * D, 0.0)
    lam = rho.sum(axis=1) - rho.sum(axis=0)
    hess = w.sum(axis=1) + w.sum(axis=0)
    return lam, hess


def _bin_features(X, bins, memory_guard=None):
    """Quantile binning -> uint8 codes (n, d) + bin edges.

    `np.quantile` is O(n log n) in a copy of one column at a time; the
    state check runs first so an oversized X raises instead of allocating.
    """
    n, d = X.shape
    if memory_guard is not None:
        memory_guard.check_state(n * d * 8, name="lambdamart.binning")
    codes = np.empty((n, d), dtype=np.uint8)
    edges = []
    for j in range(d):
        col = X[:, j]
        qs = np.unique(np.quantile(col, np.linspace(0, 1, bins + 1)[1:-1]))
        if qs.size > 254:
            qs = qs[:254]
        e = np.concatenate(([-np.inf], qs, [np.inf]))
        edges.append(e)
        codes[:, j] = np.clip(np.searchsorted(e, col, side="right") - 1,
                              0, len(e) - 2).astype(np.uint8)
    return codes, edges


def _apply_edges(col, e):
    return np.clip(np.searchsorted(e, col, side="right") - 1,
                   0, len(e) - 2).astype(np.uint8)


class _Node:
    __slots__ = ("feat", "thr", "left", "right", "value")

    def __init__(self):
        self.feat = -1
        self.thr = 0
        self.left: Optional[_Node] = None
        self.right: Optional[_Node] = None
        self.value = 0.0


def _build_tree(codes, grad, hess, idx, depth, max_depth, min_child_weight,
                reg_lambda, nbins):
    node = _Node()
    G = grad[idx].sum()
    H = hess[idx].sum()
    node.value = -G / (H + reg_lambda)
    if depth >= max_depth or idx.size < 2 * min_child_weight:
        return node
    d = codes.shape[1]
    best = (0.0, -1, -1)
    parent = G * G / (H + reg_lambda)
    for j in range(d):
        gsum = np.bincount(codes[idx, j], weights=grad[idx], minlength=nbins)
        hsum = np.bincount(codes[idx, j], weights=hess[idx], minlength=nbins)
        gl = np.cumsum(gsum)[:-1]
        hl = np.cumsum(hsum)[:-1]
        gr = G - gl
        hr = H - hl
        gain = gl * gl / (hl + reg_lambda) + gr * gr / (hr + reg_lambda) - parent
        gain = np.where((hl >= min_child_weight) & (hr >= min_child_weight),
                        gain, -np.inf)
        k = int(np.argmax(gain))
        if gain[k] > best[0]:
            best = (float(gain[k]), j, k)
    if best[1] < 0:
        return node
    _, j, k = best
    mask = codes[idx, j] <= k
    if not mask.any() or mask.all():
        return node
    node.feat = j
    node.thr = k
    node.left = _build_tree(codes, grad, hess, idx[mask], depth + 1,
                            max_depth, min_child_weight, reg_lambda, nbins)
    node.right = _build_tree(codes, grad, hess, idx[~mask], depth + 1,
                             max_depth, min_child_weight, reg_lambda, nbins)
    return node


def _predict_tree(node, codes):
    out = np.empty(codes.shape[0], dtype=np.float64)
    stack = [(node, np.arange(codes.shape[0]))]
    while stack:
        n, rows = stack.pop()
        if n.feat < 0:
            out[rows] = n.value
            continue
        go_left = codes[rows, n.feat] <= n.thr
        stack.append((n.left, rows[go_left]))
        stack.append((n.right, rows[~go_left]))
    return out


def _predict_tree_chunked(node, codes_mm, chunk_size=10000):
    """P2b-full: chunked predict over memmap codes. Bit-identical to
    _predict_tree (same values, same leaf assignment order per chunk)."""
    n = codes_mm.shape[0]
    out = np.empty(n, dtype=np.float64)
    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        out[start:end] = _predict_tree(
            node, np.asarray(codes_mm[start:end]))
    return out


def _accumulate_tree_into_memmap(node, codes_mm, scores_mm, lr,
                                  chunk_size=10000):
    """P2b-full: scores_mm += lr * predict(codes_mm) in chunks."""
    n = codes_mm.shape[0]
    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        codes_c = np.asarray(codes_mm[start:end])
        out_c = _predict_tree(node, codes_c)
        scores_c = np.asarray(scores_mm[start:end]).copy()
        scores_c += lr * out_c
        scores_mm[start:end] = scores_c


def _dict_to_node(tree_struct, leaf_values, nid):
    """P2b-full: reconstruct _Node tree from dict + leaf_values."""
    node = _Node()
    spec = tree_struct.get(nid)
    if spec is None:
        node.value = float(leaf_values.get(nid, 0.0))
        return node
    j, thr, left_id, right_id = spec[:4]
    node.feat = int(j)
    node.thr = int(thr)
    node.left = _dict_to_node(tree_struct, leaf_values, int(left_id))
    node.right = _dict_to_node(tree_struct, leaf_values, int(right_id))
    return node


# ============================================================
# P2b-full-2: streaming query grouping via external_sort.
# Removes Python dict accumulation (was O(n_q) keys + O(n)
# Python-int values = ~36n transient peak). Data sorted by query
# once; boundaries captured as int64 offsets (n_q+1 entries).
# ============================================================


class _SortedStream:
    """Duck-typed df over an external_sort output file."""

    def __init__(self, path, n_total, columns):
        self.path = path
        self._n_total = int(n_total)
        self._columns = list(columns)

    def count(self) -> int:
        return self._n_total

    def _iter_filtered_batches(self, batch_size=None):
        """Yield RecordBatches from the external_sort output.

        batch_size kwarg is accepted for CadwDataFrame API compatibility
        (gbdt._binning_pass calls with batch_size=...) but IGNORED: IPC
        format has fixed batch boundaries from sort-time. Memory guard
        in _binning_pass handles whatever size arrives via Reduce.

        P26e / v0.9.229-e: was TypeError on batch_size= -> 11 test fails.
        """
        from cadw.io.batch_reader import ArrowIPCBatchReader
        reader = ArrowIPCBatchReader(str(self.path), None)
        try:
            for b in reader:
                yield b
        finally:
            reader.close()


# ============================================================
# P2b-full: ReduceOps + BFS tree build (level-synchronous).
# Adapted from cadw/ml/gbdt.py _AllNodeHistOpCodes / _AssignLeavesOpCodes
# / _LeafValuesOp for single-class LambdaMART (no per-class loop).
# ============================================================


class _AllNodeHistOpCodes_LM(ReduceOp):
    """Per-node histogram from pre-binned codes (single-class LM)."""

    def __init__(self, feature_cols, node_ids, bins):
        self.feature_cols = list(feature_cols)
        self.f = len(feature_cols)
        self.node_ids = list(node_ids)
        self.node_to_slot = {nid: i for i, nid in enumerate(node_ids)}
        self.bins = int(bins)
        self.S = len(node_ids)

    def init(self):
        return (
            np.zeros((self.S, self.f, self.bins), dtype=np.float64),
            np.zeros((self.S, self.f, self.bins), dtype=np.float64),
            np.zeros(self.S, dtype=np.float64),
            np.zeros(self.S, dtype=np.float64),
            np.zeros(self.S, dtype=np.int64),
        )

    def update(self, state, batch):
        gh, hh, gt, ht, nt = state
        n = batch.num_rows
        if n == 0:
            return state
        codes = np.stack(
            [batch.column(f"__code_{j}").to_numpy(zero_copy_only=False)
             for j in range(self.f)], axis=1)
        nan_mask = batch.column("__nan_mask").to_numpy(zero_copy_only=False)
        g = _column_to_f64(batch.column("__g"))
        h = _column_to_f64(batch.column("__h"))
        nid_arr = batch.column("__node_id").to_numpy(zero_copy_only=False)
        for nid, slot in self.node_to_slot.items():
            m = nid_arr == nid
            if not m.any():
                continue
            m_valid = m & ~nan_mask
            if not m_valid.any():
                continue
            gn = g[m_valid]
            hn = h[m_valid]
            gt[slot] += float(gn.sum())
            ht[slot] += float(hn.sum())
            nt[slot] += int(m_valid.sum())
            codes_valid = codes[m_valid]
            for j in range(self.f):
                b_idx = codes_valid[:, j]
                gh[slot, j] += np.bincount(
                    b_idx, weights=gn, minlength=self.bins)
                hh[slot, j] += np.bincount(
                    b_idx, weights=hn, minlength=self.bins)
        return state

    def merge(self, a, b):
        return tuple(x + y for x, y in zip(a, b))

    def state_nbytes(self, state):
        return int(sum(x.nbytes for x in state) + 128)

    def estimate_state_nbytes(self):
        return int(2 * self.S * self.f * self.bins * 8 + 256)

    def batch_memory_factor(self):
        return 4.0

    def finalize(self, state):
        gh, hh, gt, ht, nt = state
        return {"g_hist": gh, "h_hist": hh,
                "g_tot": gt, "h_tot": ht, "n_tot": nt}


class _AssignLeavesOpCodes_LM(ReduceOp):
    """Assign node_id per row from codes + current tree structure."""

    def __init__(self, feature_cols, tree, root_id=0):
        self.feature_cols = list(feature_cols)
        self.f = len(feature_cols)
        self.tree = dict(tree)
        self.root_id = int(root_id)

    def init(self):
        return []

    def update(self, state, batch):
        n = batch.num_rows
        codes = np.stack(
            [batch.column(f"__code_{j}").to_numpy(zero_copy_only=False)
             for j in range(self.f)], axis=1)
        nan_mask = batch.column("__nan_mask").to_numpy(zero_copy_only=False)
        node_id = np.full(n, self.root_id, dtype=np.int32)
        for _ in range(32):
            any_change = False
            for nid, spec in self.tree.items():
                if spec is None:
                    continue
                j, thr, left, right = spec[:4]
                m = (node_id == nid) & ~nan_mask
                if not m.any():
                    continue
                new_ids = np.where(
                    codes[m, j] <= thr, int(left), int(right)).astype(np.int32)
                node_id[m] = new_ids
                any_change = True
            if not any_change:
                break
        state.append(node_id)
        return state

    def merge(self, a, b):
        return a + b

    def state_nbytes(self, state):
        return int(sum(x.nbytes for x in state) + 8)

    def estimate_state_nbytes(self):
        return 0

    def batch_memory_factor(self):
        return 4.0

    def finalize(self, state):
        if not state:
            return np.zeros(0, dtype=np.int32)
        return np.concatenate(state).astype(np.int32)


class _LeafValuesOp_LM(ReduceOp):
    """Per-leaf gradient/hessian sum -> Newton step."""

    def __init__(self, reg_lambda=1.0):
        self.reg_lambda = float(reg_lambda)

    def init(self):
        return {}

    def update(self, state, batch):
        g = _column_to_f64(batch.column("__g"))
        h = _column_to_f64(batch.column("__h"))
        nid_arr = batch.column("__node_id").to_numpy(zero_copy_only=False)
        for nid in np.unique(nid_arr):
            m = nid_arr == nid
            key = int(nid)
            sg, sh = state.get(key, (0.0, 0.0))
            state[key] = (sg + float(g[m].sum()), sh + float(h[m].sum()))
        return state

    def merge(self, a, b):
        result = dict(a)
        for k, (g, h) in b.items():
            og, oh = result.get(k, (0.0, 0.0))
            result[k] = (og + g, oh + h)
        return result

    def state_nbytes(self, state):
        return 16 * max(1, len(state))

    def estimate_state_nbytes(self):
        return 0

    def batch_memory_factor(self):
        return 3.5

    def finalize(self, state):
        return {k: -g / (h + self.reg_lambda)
                for k, (g, h) in state.items()}


def _iter_lm_enriched(df, X_cols, grad_mm, hess_mm, node_id_mm,
                      codes_mm, nan_mask):
    """Yield batches with __code_*, __g, __h, __node_id, __nan_mask."""
    off = 0
    d = len(X_cols)
    for b in df._iter_filtered_batches():
        n = b.num_rows
        codes_b = np.asarray(codes_mm[off:off + n])
        nm_b = np.asarray(nan_mask[off:off + n])
        g = np.where(~nm_b, np.asarray(grad_mm[off:off + n]), 0.0)
        h = np.where(~nm_b, np.asarray(hess_mm[off:off + n]), 0.0)
        nid = np.asarray(node_id_mm[off:off + n])
        cols = [pa.array(codes_b[:, j], type=pa.uint8())
                for j in range(d)]
        cols += [pa.array(g, type=pa.float64()),
                 pa.array(h, type=pa.float64()),
                 pa.array(nid, type=pa.int32()),
                 pa.array(nm_b)]
        names = ([f"__code_{j}" for j in range(d)]
                 + ["__g", "__h", "__node_id", "__nan_mask"])
        yield pa.RecordBatch.from_arrays(cols, names=names)
        off += n


def _iter_x_with_codes_lm(df, X_cols, codes_mm, nan_mask):
    """Codes + nan_mask only (for _AssignLeavesOpCodes_LM)."""
    off = 0
    d = len(X_cols)
    for b in df._iter_filtered_batches():
        n = b.num_rows
        codes_b = np.asarray(codes_mm[off:off + n])
        nm_b = np.asarray(nan_mask[off:off + n])
        code_cols = [pa.array(codes_b[:, j], type=pa.uint8())
                     for j in range(d)]
        code_names = [f"__code_{j}" for j in range(d)]
        yield pa.RecordBatch.from_arrays(
            code_cols + [pa.array(nm_b)],
            names=code_names + ["__nan_mask"],
        )
        off += n


def _iter_lm_for_leaves(df, X_cols, grad_mm, hess_mm, node_id_mm):
    """__g, __h, __node_id only (for _LeafValuesOp_LM)."""
    off = 0
    for b in df._iter_filtered_batches():
        n = b.num_rows
        g = np.asarray(grad_mm[off:off + n])
        h = np.asarray(hess_mm[off:off + n])
        nid = np.asarray(node_id_mm[off:off + n])
        yield pa.RecordBatch.from_arrays(
            [pa.array(g, type=pa.float64()),
             pa.array(h, type=pa.float64()),
             pa.array(nid, type=pa.int32())],
            names=["__g", "__h", "__node_id"],
        )
        off += n


def _build_tree_bfs(df, X_cols, codes_mm, grad_mm, hess_mm,
                    nan_mask, node_id_mm, mg, *, max_depth,
                    min_child_weight, reg_lambda, nbins):
    """Level-synchronous tree build via ReduceOps (P2b-full).

    Replaces DFS _build_tree. Same math (bincount-based histogram +
    _find_best_split per node), bit-identical to DFS within float
    summation order (~1e-15). True OOC: RAM = O(batch·d + n_nodes·d·bins).
    """
    tree: dict[int, Optional[tuple[int, int, int, int, float]]] = {0: None}
    next_node_id = 1

    # Reset node_id_mm to root=0 (all rows start at root)
    node_id_mm[:] = 0
    node_id_mm.flush()

    for level in range(int(max_depth)):
        internal = [nid for nid, t in tree.items() if t is None]
        if not internal:
            break

        hist_op = _AllNodeHistOpCodes_LM(X_cols, internal, nbins)
        hist_res = reduce(
            _iter_lm_enriched(
                df, X_cols, grad_mm, hess_mm, node_id_mm,
                codes_mm, nan_mask),
            hist_op, mg, log=False,
        )
        gh = hist_res["g_hist"]
        hh = hist_res["h_hist"]
        gt = hist_res["g_tot"]
        ht = hist_res["h_tot"]
        nt = hist_res["n_tot"]

        for slot, nid in enumerate(internal):
            if ht[slot] < float(min_child_weight) * 2:
                continue
            best = _find_best_split(
                slot, gh[slot], hh[slot],
                float(gt[slot]), float(ht[slot]), int(nt[slot]),
                nbins, float(min_child_weight), 0.0,
                float(reg_lambda))
            if best is None:
                continue
            j, thr, gain = best
            if gain <= 0.0:
                continue
            left_id = next_node_id
            right_id = next_node_id + 1
            next_node_id += 2
            tree[nid] = (int(j), int(thr), int(left_id), int(right_id),
                         float(gain))
            tree[left_id] = None
            tree[right_id] = None

        # Reassign node_id per row using current tree state
        assign_op = _AssignLeavesOpCodes_LM(X_cols, tree)
        leaf_list = reduce(
            _iter_x_with_codes_lm(df, X_cols, codes_mm, nan_mask),
            assign_op, mg, log=False,
        )
        new_nid = (np.concatenate(leaf_list) if isinstance(leaf_list, list)
                   and leaf_list else np.asarray(leaf_list, dtype=np.int32))
        node_id_mm[:] = new_nid.astype(np.int32)
        node_id_mm.flush()

    # Finalize leaf values
    lv_op = _LeafValuesOp_LM(reg_lambda=float(reg_lambda))
    leaf_values = reduce(
        _iter_lm_for_leaves(df, X_cols, grad_mm, hess_mm, node_id_mm),
        lv_op, mg, log=False,
    )
    return tree, leaf_values


class LambdaMARTModel:
    """Gradient-boosted ranker with the LambdaRank gradient.

    v0.9.87-P2b-full: uses uniform binning (mn/mx/bins) not quantile
    edges. Predict path matches gbdt _binning_pass formula. Documented
    deviation from pre-P2b (which used quantile bins); same-version
    determinism preserved.
    """

    def __init__(self, trees, mn, mx, bins, base_score, n_features, params):
        self.trees_ = trees
        self.mn_ = np.asarray(mn, dtype=np.float64)
        self.mx_ = np.asarray(mx, dtype=np.float64)
        self.range_ = np.where(self.mx_ - self.mn_ > 0,
                               self.mx_ - self.mn_, 1.0)
        self.bins_ = int(bins)
        self.base_score_ = float(base_score)
        self.n_features_ = int(n_features)
        self.params_ = dict(params)
        self.feature_names_: list[str] = []
        self.fitted_ = True

    def state_nbytes(self):
        n_nodes = 0
        for t in self.trees_:
            stack = [t]
            while stack:
                nd = stack.pop()
                n_nodes += 1
                if nd.left is not None:
                    stack.append(nd.left)
                    stack.append(nd.right)
        return int(n_nodes * 96 + self.n_features_ * 4096)

    def _raw(self, X):
        """Predict via uniform binning (v0.9.87-P2b-full)."""
        X = np.asarray(X, dtype=np.float64)
        n, d = X.shape
        with np.errstate(divide="ignore", invalid="ignore"):
            codes = np.clip(
                ((X - self.mn_) / self.range_ * self.bins_).astype(np.int64),
                0, self.bins_ - 1).astype(np.uint8)
        s = np.full(n, self.base_score_, dtype=np.float64)
        for t in self.trees_:
            s += _predict_tree(t, codes)
        return s

    def predict(self, df, X_cols=None):
        cols = list(X_cols) if X_cols is not None else list(self.feature_names_)
        parts = []
        for b in df._iter_filtered_batches():
            parts.append(self._raw(_stack_numeric(b, cols)))
        arr = np.concatenate(parts) if parts else np.zeros(0)
        return pa.table({"score": pa.array(arr, type=pa.float64())})

    def predict_numpy(self, X: np.ndarray) -> np.ndarray:
        """Predict ranking scores directly on a 2D numpy matrix."""
        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        return np.asarray(self._raw(arr), dtype=np.float64)

    def to_dict(self) -> dict:
        def _ser_node(nd: Optional[_Node]) -> Optional[dict]:
            if nd is None:
                return None
            return {
                "feat": int(nd.feat),
                "thr": int(nd.thr),
                "value": float(nd.value),
                "left": _ser_node(nd.left),
                "right": _ser_node(nd.right),
            }

        return {
            "n_features": self.n_features_,
            "base_score": self.base_score_,
            "params": dict(self.params_),
            "mn": self.mn_.tolist(),
            "mx": self.mx_.tolist(),
            "bins": self.bins_,
            "feature_names": list(getattr(self, "feature_names_", [])),
            "trees": [_ser_node(t) for t in self.trees_],
        }

    @classmethod
    def from_dict(cls, d: dict) -> "LambdaMARTModel":
        def _deser_node(td: Optional[dict]) -> Optional[_Node]:
            if td is None:
                return None
            nd = _Node()
            nd.feat = int(td["feat"])
            nd.thr = int(td["thr"])
            nd.value = float(td["value"])
            nd.left = _deser_node(td.get("left"))
            nd.right = _deser_node(td.get("right"))
            return nd

        trees = [_deser_node(td) for td in d.get("trees", [])]
        m = cls(
            trees=trees,
            mn=np.asarray(d["mn"], dtype=np.float64),
            mx=np.asarray(d["mx"], dtype=np.float64),
            bins=int(d["bins"]),
            base_score=float(d["base_score"]),
            n_features=int(d["n_features"]),
            params=dict(d.get("params", {})),
        )
        m.feature_names_ = list(d.get("feature_names", []))
        return m

def fit_lambdamart(df, X_cols, y_col, query_col, *, n_estimators=100,
                   max_depth=3, learning_rate=0.1, bins=32, sigma=1.0,
                   min_child_weight=1.0, reg_lambda=1.0, ndcg_k=10,
                   memory_guard: Optional[MemoryGuard] = None):
    """Fit a LambdaMART ranker, true out-of-core (v0.9.87-P2b-full-2).

    All n-sized state is SpillDir-backed memmap: codes (uint8), y
    (float64), scores/grad/hess (float64), node_id (int32). Query
    grouping via external_sort by query_col; group boundaries are
    int64 offsets (n_q+1). No Python dict, no Python ints per row.

    Tree build is level-synchronous BFS via ReduceOps; all iterators
    walk the sorted stream so memmaps and batch boundaries stay in
    sync. RAM = O(batch*d + n_nodes*d*bins) — bounded by batch and
    tree size, independent of n.

    Uniform binning (mn/mx/bins) replaces pre-P2b quantile edges;
    documented in CHANGELOG. Same-version determinism preserved.
    """
    cols = [X_cols] if isinstance(X_cols, str) else list(X_cols)
    if not cols:
        raise ValueError("fit_lambdamart: X_cols must be non-empty")
    for c in cols + [y_col, query_col]:
        if c not in df._columns:
            raise KeyError(
                f"fit_lambdamart: column {c!r} not in {df._columns}")
    mg = memory_guard or df._memory_guard

    n_total = df.count()
    if n_total == 0:
        raise ValueError("fit_lambdamart: empty input")

    mg.check_state(n_total * 4, name="lambdamart.batch_bound")

    _sort_dir = tempfile.mkdtemp(prefix="lm_sort_")
    try:
        sorted_path = external_sort(
            df._iter_filtered_batches(),
            [query_col],
            [query_col, y_col] + cols,
            mg, _sort_dir,
            ascending=True, log=False,
        )
        sorted_df = _SortedStream(
            sorted_path, n_total, [query_col, y_col] + cols)

        mn, mx, range_, codes_mm, nan_mask, binning_spill = (
            _binning_pass(
                sorted_df, cols, bins=int(bins),
                memory_guard=mg, guard=mg)
        )
        nbins = int(bins)

        try:
            _y_path = binning_spill.path("y.bin")
            y_mm = np.memmap(
                str(_y_path), dtype=np.float64, mode="w+",
                shape=(n_total,))

            group_offsets_list = [0]
            off = 0
            last_q = None
            for b in sorted_df._iter_filtered_batches():
                mg.check_batch(b, name="lambdamart.y_mm", extra_factor=2.0)
                nb = b.num_rows
                if nb == 0:
                    continue
                if b.column(query_col).null_count > 0:
                    raise ValueError(
                        "fit_lambdamart: null values in query_col")
                q_arr = b.column(query_col).to_numpy(
                    zero_copy_only=False)
                y_arr = b.column(y_col).cast(
                    pa.float64(), safe=False).to_numpy(
                    zero_copy_only=False)
                y_mm[off:off + nb] = y_arr
                if last_q is not None and q_arr[0] != last_q:
                    group_offsets_list.append(off)
                if nb > 1:
                    diffs = q_arr[1:] != q_arr[:-1]
                    for idx in np.flatnonzero(diffs):
                        group_offsets_list.append(off + int(idx) + 1)
                last_q = q_arr[-1]
                off += nb
            y_mm.flush()
            if off != n_total:
                raise RuntimeError(
                    f"fit_lambdamart: row count changed between "
                    f"count() ({n_total}) and iterate ({off})")
            group_offsets_list.append(off)
            group_offsets = np.asarray(
                group_offsets_list, dtype=np.int64)
            n_q = len(group_offsets) - 1

            if n_q < 2:
                raise ValueError(
                    "fit_lambdamart: need >= 2 queries to rank against")
            if np.isnan(y_mm).any():
                raise ValueError("fit_lambdamart: nulls in labels")
            if y_mm.min() < 0:
                raise ValueError(
                    "fit_lambdamart: relevance labels must be >= 0")

            _scores_path = binning_spill.path("scores.bin")
            scores_mm = np.memmap(
                str(_scores_path), dtype=np.float64, mode="w+",
                shape=(n_total,))
            _nid_path = binning_spill.path("node_id.bin")
            node_id_mm = np.memmap(
                str(_nid_path), dtype=np.int32, mode="w+",
                shape=(n_total,))

            trees = []
            base = 0.0
            for it in range(int(n_estimators)):
                _g_path = binning_spill.path(f"g_r{it:04d}.bin")
                _h_path = binning_spill.path(f"h_r{it:04d}.bin")
                grad_mm = np.memmap(
                    str(_g_path), dtype=np.float64, mode="w+",
                    shape=(n_total,))
                hess_mm = np.memmap(
                    str(_h_path), dtype=np.float64, mode="w+",
                    shape=(n_total,))

                for k in range(n_q):
                    start_k = int(group_offsets[k])
                    end_k = int(group_offsets[k + 1])
                    if start_k >= end_k:
                        continue
                    scores_q = np.asarray(scores_mm[start_k:end_k])
                    y_q = np.asarray(y_mm[start_k:end_k])
                    lam, h = _lambda_gradients(
                        scores_q, y_q, ndcg_k, float(sigma))
                    grad_mm[start_k:end_k] = -lam
                    hess_mm[start_k:end_k] = np.maximum(h, 1e-6)
                grad_mm.flush()
                hess_mm.flush()

                tree_struct, leaf_values = _build_tree_bfs(
                    sorted_df, cols, codes_mm, grad_mm, hess_mm,
                    nan_mask, node_id_mm, mg,
                    max_depth=int(max_depth),
                    min_child_weight=float(min_child_weight),
                    reg_lambda=float(reg_lambda), nbins=nbins)

                root = _dict_to_node(tree_struct, leaf_values, 0)
                _accumulate_tree_into_memmap(
                    root, codes_mm, scores_mm, float(learning_rate))
                scores_mm.flush()
                trees.append(root)

                nd_vals = []
                for k in range(n_q):
                    start_k = int(group_offsets[k])
                    end_k = int(group_offsets[k + 1])
                    if start_k >= end_k:
                        continue
                    y_q = np.asarray(y_mm[start_k:end_k])
                    s_q = np.asarray(scores_mm[start_k:end_k])
                    nd_vals.append(ndcg_at_k(y_q, s_q, ndcg_k))
                nd = float(np.mean(nd_vals)) if nd_vals else 0.0
                log_fit("lambdamart", iter_i=it + 1,
                        iter_n=int(n_estimators),
                        loss=-nd, state_bytes=nbins * max_depth * 96)

                grad_mm.flush()
                hess_mm.flush()
                del grad_mm, hess_mm
                binning_spill.cleanup_file(_g_path)
                binning_spill.cleanup_file(_h_path)

            model = LambdaMARTModel(
                trees, mn, mx, int(bins), base, len(cols),
                {"n_estimators": int(n_estimators),
                 "max_depth": int(max_depth),
                 "learning_rate": float(learning_rate),
                 "bins": int(bins), "sigma": float(sigma),
                 "ndcg_k": int(ndcg_k)})
            model.feature_names_ = cols
            mg.check_state(model.state_nbytes(),
                           name="lambdamart.model")
            return model
        finally:
            binning_spill.__exit__(None, None, None)
    finally:
        shutil.rmtree(_sort_dir, ignore_errors=True)

class LambdaMART(Model):
    """Gradient-boosted LambdaMART ranking step (Burges 2010).

    Pattern C — публичное numpy-ядро.
    Wraps `fit_lambdamart` and `LambdaMARTModel` for Pipeline and standalone
    Step usage.
    """
    is_barrier = True
    cadw_function = "fit_lambdamart"

    def __init__(
        self,
        X_cols: Optional[Sequence[str] | str] = None,
        y_col: Optional[str] = None,
        query_col: str = "query_id",
        *,
        n_estimators: int = 100,
        max_depth: int = 3,
        learning_rate: float = 0.1,
        bins: int = 32,
        sigma: float = 1.0,
        min_child_weight: float = 1.0,
        reg_lambda: float = 1.0,
        ndcg_k: int = 10,
        batch_size: Optional[int] = None,
        output_col: str = "score",
    ) -> None:
        if isinstance(X_cols, str):
            self._X_cols: Optional[list[str]] = [X_cols]
        elif X_cols is not None:
            self._X_cols = list(X_cols)
        else:
            self._X_cols = None

        self._y_col: Optional[str] = str(y_col) if y_col is not None else None
        self._query_col = str(query_col)
        self._n_estimators = int(n_estimators)
        self._max_depth = int(max_depth)
        self._learning_rate = float(learning_rate)
        self._bins = int(bins)
        self._sigma = float(sigma)
        self._min_child_weight = float(min_child_weight)
        self._reg_lambda = float(reg_lambda)
        self._ndcg_k = int(ndcg_k)
        self._batch_size = batch_size
        self._output_col = str(output_col)
        self._model: Optional[LambdaMARTModel] = None

    @property
    def model_(self) -> Optional[LambdaMARTModel]:
        return self._model

    def _resolve_cols(self, df, target=None) -> tuple[list[str], str]:
        y_c = self._y_col if self._y_col is not None else target
        if y_c is None:
            raise ValueError("LambdaMART: y_col (or target) is required")
        if self._X_cols is not None:
            cols = list(self._X_cols)
        else:
            orig_schema = df._dataset.schema
            assert orig_schema is not None
            exclude = {str(y_c), self._query_col}
            cols = []
            for c in df._columns:
                if c in exclude:
                    continue
                t = orig_schema.field(c).type
                if pa.types.is_integer(t) or pa.types.is_floating(t):
                    cols.append(c)
        if not cols:
            raise ValueError("LambdaMART: X_cols must be non-empty")
        return cols, str(y_c)

    def fit(self, df, target=None, *, memory_guard: Optional[MemoryGuard] = None):
        cols, y_c = self._resolve_cols(df, target=target)
        self._X_cols = cols
        self._y_col = y_c
        mg = memory_guard if memory_guard is not None else getattr(df, "_memory_guard", None)
        self._model = fit_lambdamart(
            df,
            cols,
            y_c,
            self._query_col,
            n_estimators=self._n_estimators,
            max_depth=self._max_depth,
            learning_rate=self._learning_rate,
            bins=self._bins,
            sigma=self._sigma,
            min_child_weight=self._min_child_weight,
            reg_lambda=self._reg_lambda,
            ndcg_k=self._ndcg_k,
            memory_guard=mg,
        )
        self._fitted_ = True
        return self

    def predict(self, df):
        self._ensure_ready_for("predict")
        assert self._model is not None and self._X_cols is not None
        self._ensure_input_columns(self._X_cols, df._columns, operation="predict")

        orig_schema = df._dataset.schema
        assert orig_schema is not None
        out_fields = [orig_schema.field(c) for c in df._columns]
        out_fields.append(pa.field(self._output_col, pa.float64(), nullable=True))
        out_schema = pa.schema(out_fields)

        cols = self._X_cols
        model = self._model
        mg = getattr(df, "_memory_guard", None)

        def _iter_pred():
            for b in df._iter_filtered_batches(batch_size=self._batch_size):
                if mg is not None and hasattr(mg, "check_batch"):
                    mg.check_batch(b, name="lambdamart.predict", extra_factor=2.0)
                sc_b = model.predict_numpy(_stack_numeric(b, cols))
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

    def predict_numpy(self, X: np.ndarray) -> np.ndarray:
        """Alias to LambdaMARTModel.predict_numpy(X)."""
        self._ensure_ready_for("predict_numpy")
        assert self._model is not None
        return np.asarray(self._model.predict_numpy(X), dtype=np.float64)

    def estimate_state_bytes(self, dc) -> int:
        from cadw.core.yaml_formula_model import estimate_card_state_bytes

        d = len(self._X_cols) if self._X_cols is not None else max(1, len(dc.schema) - 2)
        return int(
            estimate_card_state_bytes(
                "fit_lambdamart",
                dc,
                d_override=d,
                n_estimators=self._n_estimators,
                max_depth=self._max_depth,
                bins=self._bins,
            )
        )

    def state_bytes(self) -> int:
        if self._model is None:
            return 0
        return int(self._model.state_nbytes())

    def to_dict(self) -> dict:
        out = {
            "X_cols": self._X_cols,
            "y_col": self._y_col,
            "query_col": self._query_col,
            "n_estimators": self._n_estimators,
            "max_depth": self._max_depth,
            "learning_rate": self._learning_rate,
            "bins": self._bins,
            "sigma": self._sigma,
            "min_child_weight": self._min_child_weight,
            "reg_lambda": self._reg_lambda,
            "ndcg_k": self._ndcg_k,
            "batch_size": self._batch_size,
            "output_col": self._output_col,
        }
        if self._model is not None:
            out["state"] = self._model.to_dict()
        return out

    @classmethod
    def from_dict(cls, d: dict) -> "LambdaMART":
        step = cls(
            X_cols=d.get("X_cols"),
            y_col=d.get("y_col"),
            query_col=d.get("query_col", "query_id"),
            n_estimators=d.get("n_estimators", 100),
            max_depth=d.get("max_depth", 3),
            learning_rate=d.get("learning_rate", 0.1),
            bins=d.get("bins", 32),
            sigma=d.get("sigma", 1.0),
            min_child_weight=d.get("min_child_weight", 1.0),
            reg_lambda=d.get("reg_lambda", 1.0),
            ndcg_k=d.get("ndcg_k", 10),
            batch_size=d.get("batch_size"),
            output_col=d.get("output_col", "score"),
        )
        st = d.get("state")
        if st is not None:
            step._model = LambdaMARTModel.from_dict(st)
            step._fitted_ = True
        return step


def _register_lambdamart():
    """Register LambdaMART with Pipeline step registry."""
    try:
        from cadw.pipeline import register_step_type
    except Exception:
        return
    try:
        register_step_type(LambdaMART.__name__, LambdaMART)
    except Exception:
        pass


_register_lambdamart()
