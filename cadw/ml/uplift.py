"""Uplift trees with Qini evaluation (D.3.3, v0.9.42).

Reference: Rzepakowski & Jaroszewicz, *Decision trees for uplift modeling
with single and multiple treatments*, Knowledge and Information Systems
32(2), 2012 (divergence-based split criterion); Wager & Athey, *Estimation
and inference of heterogeneous treatment effects using random forests*,
JASA 113(523), 2018 (honest splits); Radcliffe, *Using control groups to
estimate the benefits of a promotion*, 2007 (Qini curve and coefficient).
See DECISION_LOG for algorithm reference.

Implementation: causal tree ensemble. Splits chosen on Euclidean
divergence between treated/control outcome distributions in the children;
leaves estimate CATE on the honest half-sample. The two-model T-learner
(v0.9.37) is preserved as `_fit_uplift_two_model` for reference tests.
"""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
import pyarrow as pa

from cadw.core.memory_guard import MemoryGuard
from cadw.dataframe import CadwDataFrame
from cadw.dataset import Dataset
from cadw.ml._common import _stack_numeric as _stack_numeric_safe
from cadw.ml._common import _to_df_causal as _to_df
from cadw.ml._logging import log_fit
from cadw.steps.base import Model


_MAX_SAMPLE_ROWS = 20_000


def qini_curve(y, t, score, n_bins=50):
    """Qini curve and coefficient from a continuous uplift score.

    Returns (fractions, qini_values, qini_coefficient). Unchanged from v0.9.37.
    """
    y = np.asarray(y, dtype=np.float64)
    t = np.asarray(t, dtype=np.float64)
    score = np.asarray(score, dtype=np.float64)
    if y.size == 0 or y.size != t.size or y.size != score.size:
        raise ValueError("qini_curve: y, t, score must be equal non-zero length")
    order = np.argsort(-score, kind="stable")
    y, t = y[order], t[order]
    n = y.size
    n1 = (t == 1).sum()
    n0 = (t == 0).sum()
    if n1 == 0 or n0 == 0:
        raise ValueError("qini_curve: both treated and control arms required")
    cum1 = np.cumsum(y * (t == 1))
    cum0 = np.cumsum(y * (t == 0))
    frac = np.arange(1, n + 1, dtype=np.float64) / n
    qini = cum1 - cum0 * (n1 / n0)
    qini = qini / n1
    baseline = frac * qini[-1]
    coef = float(np.trapezoid(qini - baseline, frac))
    idx = np.linspace(0, n - 1, min(n_bins, n)).astype(np.int64)
    return frac[idx], qini[idx], coef


def _collect_cls(df, cols, t_col, y_col, mg, max_rows=None):
    """Stream batches into X/t/y arrays, capped at max_rows."""
    cap = max_rows if max_rows is not None else _MAX_SAMPLE_ROWS
    Xs, ts, ys = [], [], []
    n = 0
    for b in df._iter_filtered_batches():
        if n >= cap:
            break
        if mg is not None:
            mg.check_batch(b, name="uplift.pass1", extra_factor=2.0)
        take = min(b.num_rows, cap - n)
        if take < b.num_rows:
            b = b.slice(0, take)
        Xs.append(_stack_numeric_safe(b, cols))
        ts.append(b.column(t_col).cast(pa.float64(), safe=False)
                  .to_numpy(zero_copy_only=False))
        ys.append(b.column(y_col).cast(pa.float64(), safe=False)
                  .to_numpy(zero_copy_only=False))
        n += b.num_rows
        if mg is not None:
            mg.check_state(n * (len(cols) * 8 + 16), name="uplift.state")
    if n == 0:
        raise ValueError("uplift: empty input")
    return np.vstack(Xs), np.concatenate(ts), np.concatenate(ys)


# ============================================================
# Causal tree: ED divergence splits + honest leaf CATE
# ============================================================

def _ed_divergence(y, t):
    """(P(y=1|t=1) - P(y=1|t=0))^2, or 0 if either arm empty."""
    t1 = y[t == 1]
    t0 = y[t == 0]
    if t1.size == 0 or t0.size == 0:
        return 0.0
    return float((t1.mean() - t0.mean()) ** 2)


def _ed_gain(y_L, t_L, y_R, t_R, y_S, t_S):
    n = len(y_S)
    if n == 0:
        return 0.0
    dL = _ed_divergence(y_L, t_L)
    dR = _ed_divergence(y_R, t_R)
    dS = _ed_divergence(y_S, t_S)
    return (len(y_L) / n) * dL + (len(y_R) / n) * dR - dS


class _CausalTree:
    """Single causal tree: ED-divergence splits + honest leaf CATE.

    Honest split (Wager & Athey 2018): random half of sample for structure,
    other half for leaf estimation. Ensemble averaging handles variance.
    """
    def __init__(self, max_depth=3, min_samples_leaf=20, n_quantiles=10, rng=None):
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.n_quantiles = n_quantiles
        self.rng = rng if rng is not None else np.random.RandomState(0)
        self.root_ = None
        self.n_nodes_ = 0

    def fit(self, X, t, y, mg=None):
        n = len(y)
        idx = self.rng.permutation(n)
        mid = n // 2
        s_idx, l_idx = idx[:mid], idx[mid:]
        self.root_ = self._build(X[s_idx], t[s_idx], y[s_idx], depth=0, mg=mg)
        self._assign_leaves(self.root_, X[l_idx], t[l_idx], y[l_idx])
        self.n_nodes_ = self._count_nodes(self.root_)
        return self

    def _build(self, X, t, y, depth, mg=None):
        if mg is not None:
            mg.check_state(int(X.size * 8 + 1024), name="causal_tree.build")
        node = {"feature": None, "threshold": None, "left": None,
                "right": None, "cate": 0.0}
        if depth >= self.max_depth or len(y) < 2 * self.min_samples_leaf:
            return node
        if (t == 1).sum() == 0 or (t == 0).sum() == 0:
            return node

        best_gain, best_j, best_thr = -np.inf, None, None
        for j in range(X.shape[1]):
            col = X[:, j]
            qs = np.unique(np.quantile(col, np.linspace(0.1, 0.9, self.n_quantiles)))
            for thr in qs:
                mask_L = col <= thr
                mask_R = ~mask_L
                if (mask_L.sum() < self.min_samples_leaf
                        or mask_R.sum() < self.min_samples_leaf):
                    continue
                g = _ed_gain(y[mask_L], t[mask_L], y[mask_R], t[mask_R], y, t)
                if g > best_gain:
                    best_gain, best_j, best_thr = g, j, float(thr)
        if best_j is None:
            return node

        node["feature"] = best_j
        node["threshold"] = best_thr
        mask_L = X[:, best_j] <= best_thr
        node["left"] = self._build(X[mask_L], t[mask_L], y[mask_L], depth + 1, mg)
        node["right"] = self._build(X[~mask_L], t[~mask_L], y[~mask_L], depth + 1, mg)
        return node

    def _assign_leaves(self, node, X, t, y):
        if node["feature"] is None:
            m1 = t == 1
            m0 = t == 0
            if m1.sum() == 0 or m0.sum() == 0:
                node["cate"] = 0.0
            else:
                node["cate"] = float(y[m1].mean() - y[m0].mean())
            return
        mask_L = X[:, node["feature"]] <= node["threshold"]
        self._assign_leaves(node["left"], X[mask_L], t[mask_L], y[mask_L])
        self._assign_leaves(node["right"], X[~mask_L], t[~mask_L], y[~mask_L])

    def _count_nodes(self, node):
        if node["feature"] is None:
            return 1
        return 1 + self._count_nodes(node["left"]) + self._count_nodes(node["right"])

    def predict(self, X):
        n = X.shape[0]
        out = np.zeros(n, dtype=np.float64)
        for i in range(n):
            node = self.root_
            x = X[i]
            while node is not None and node["feature"] is not None:
                if x[node["feature"]] <= node["threshold"]:
                    node = node["left"]
                else:
                    node = node["right"]
            if node is not None:
                out[i] = node["cate"]
        return out

    def state_nbytes(self):
        return int(self.n_nodes_ * 128 + 256)


# ============================================================
# UpliftModel: ensemble of causal trees
# ============================================================

class UpliftModel:
    def __init__(self, trees, feature_cols, treatment_col, params):
        self.trees_ = list(trees)
        self.feature_cols_ = list(feature_cols)
        self.treatment_col_ = treatment_col
        self.params_ = dict(params)
        self.fitted_ = True

    def state_nbytes(self):
        return int(sum(tr.state_nbytes() for tr in self.trees_) + 1024)

    def to_dict(self):
        return {"params": self.params_, "feature_cols": self.feature_cols_,
                "treatment_col": self.treatment_col_, "n_trees": len(self.trees_)}

    def uplift(self, df, memory_guard=None) -> np.ndarray:
        mg = memory_guard or df._memory_guard
        out = []
        n_trees = float(len(self.trees_))
        for b in df._iter_filtered_batches():
            if mg is not None:
                mg.check_batch(b, name="uplift.predict", extra_factor=2.0)
            X = _stack_numeric_safe(b, self.feature_cols_)
            preds = np.zeros(X.shape[0], dtype=np.float64)
            for tr in self.trees_:
                preds += tr.predict(X)
            out.append(preds / n_trees)
        return np.concatenate(out) if out else np.zeros(0)

    def qini(self, df, y_col, memory_guard=None):
        mg = memory_guard or df._memory_guard
        ys, ts = [], []
        for b in df._iter_filtered_batches():
            if mg is not None:
                mg.check_batch(b, name="uplift.qini", extra_factor=2.0)
            ys.append(b.column(y_col).cast(pa.float64(), safe=False)
                      .to_numpy(zero_copy_only=False))
            ts.append(b.column(self.treatment_col_).cast(pa.float64(), safe=False)
                      .to_numpy(zero_copy_only=False))
        y = np.concatenate(ys)
        t = np.concatenate(ts)
        return qini_curve(y, t, self.uplift(df, mg))

def fit_uplift(df, X_cols, treatment_col, y_col, *, n_estimators=50,
               max_depth=3, learning_rate=0.1, seed=0, max_samples=None,
               memory_guard: Optional[MemoryGuard] = None):
    """Fit causal-tree ensemble for uplift estimation (D.3.3, v0.9.42).

    Splits: Euclidean divergence between treated/control outcome distributions
    (Rzepakowski & Jaroszewicz 2012). Leaves: honest half-sample CATE
    (Wager & Athey 2018). `learning_rate` accepted for API compatibility
    and ignored (ensemble averaging replaces boosting).

    RAM: bounded sample of at most `max_samples` rows (default 20 000).
    """
    cols = [X_cols] if isinstance(X_cols, str) else list(X_cols)
    if not cols:
        raise ValueError("fit_uplift: X_cols must be non-empty")
    for c in cols + [treatment_col, y_col]:
        if c not in df._columns:
            raise KeyError(f"fit_uplift: column {c!r} not in {df._columns}")
    mg = memory_guard or df._memory_guard

    cap = int(max_samples) if max_samples is not None else _MAX_SAMPLE_ROWS
    n_total = df.count()
    if max_samples is None and n_total > cap:
        import warnings
        warnings.warn(
            f"fit_uplift: subsampling to {cap} rows (n={n_total}). "
            f"Pass max_samples=N to override.",
            stacklevel=2,
        )
    X, t, y = _collect_cls(df, cols, treatment_col, y_col, mg, max_rows=cap)

    if np.isnan(X).any() or np.isnan(y).any() or np.isnan(t).any():
        raise ValueError("fit_uplift: nulls in features, outcome or treatment")
    uniq = np.unique(t)
    if not np.array_equal(uniq, np.array([0.0, 1.0])):
        raise ValueError(f"fit_uplift: treatment must be binary 0/1; got {uniq.tolist()}")
    if not np.array_equal(np.unique(y), np.array([0.0, 1.0])):
        raise ValueError(f"fit_uplift: outcome must be binary 0/1; got {np.unique(y).tolist()}")
    n1 = int((t == 1).sum())
    n0 = int((t == 0).sum())
    if n1 < 2 or n0 < 2:
        raise ValueError(f"fit_uplift: need >=2 rows per arm; got {n1}/{n0}")

    n_est = int(n_estimators)
    if n_est < 1:
        raise ValueError("fit_uplift: n_estimators must be >= 1")

    rng = np.random.RandomState(int(seed))
    min_leaf = max(20, len(y) // 200)
    trees = []
    for i in range(n_est):
        boot_idx = rng.randint(0, len(y), size=len(y))
        tr = _CausalTree(
            max_depth=max_depth,
            min_samples_leaf=min_leaf,
            n_quantiles=10,
            rng=np.random.RandomState(int(seed) * 1000 + i + 1),
        )
        tr.fit(X[boot_idx], t[boot_idx], y[boot_idx], mg=mg)
        trees.append(tr)

    model = UpliftModel(trees, cols, treatment_col,
                        {"n_estimators": n_est, "max_depth": max_depth,
                         "learning_rate": learning_rate, "seed": int(seed),
                         "max_samples": cap})
    log_fit("uplift_trees", state_bytes=model.state_nbytes())
    if mg is not None:
        mg.check_state(model.state_nbytes(), name="uplift.model")
    return model


def _fit_uplift_two_model(df, X_cols, treatment_col, y_col, *, n_estimators=50,
                          max_depth=3, learning_rate=0.1, seed=0,
                          max_samples: Optional[int] = None,
                          memory_guard: Optional[MemoryGuard] = None):
    """Reference T-learner baseline (v0.9.37). Tests only."""
    cols = [X_cols] if isinstance(X_cols, str) else list(X_cols)
    if not cols:
        raise ValueError("fit_uplift: X_cols must be non-empty")
    for c in cols + [treatment_col, y_col]:
        if c not in df._columns:
            raise KeyError(f"fit_uplift: column {c!r} not in {df._columns}")
    mg = memory_guard or df._memory_guard
    n_total = df.count()
    cap = int(max_samples) if max_samples is not None else _MAX_SAMPLE_ROWS
    if max_samples is None and n_total > cap:
        import warnings
        warnings.warn(
            f"_fit_uplift_two_model: subsampling to {cap} rows "
            f"(n={n_total}). Pass max_samples=N to override.",
            stacklevel=2,
        )
    X, t, y = _collect_cls(df, cols, treatment_col, y_col, mg, max_rows=cap)

    from cadw.ml.gbdt import fit_gbdt_classifier
    m1 = m0 = None
    for arm, slot in ((1.0, "1"), (0.0, "0")):
        mask = t == arm
        sub = _to_df(X[mask], t[mask], y[mask], cols)
        m = fit_gbdt_classifier(sub, cols, "__y", n_estimators=n_estimators,
                                max_depth=max_depth, learning_rate=learning_rate,
                                memory_guard=mg)
        if arm == 1.0:
            m1 = m
        else:
            m0 = m
        log_fit(f"uplift_{slot}_twomodel",
                state_bytes=m.state_nbytes() if hasattr(m, "state_nbytes") else None)
    assert m1 is not None and m0 is not None

    class _TLearnerShim:
        def __init__(self, m1, m0, cols, tcol, params):
            self.m1_, self.m0_ = m1, m0
            self.feature_cols_ = cols
            self.treatment_col_ = tcol
            self.params_ = params

        def uplift(self, df, memory_guard=None):
            mg = memory_guard or df._memory_guard
            out = []
            for b in df._iter_filtered_batches():
                if mg is not None:
                    mg.check_batch(b, name="uplift_t.predict", extra_factor=2.0)
                Xb = _stack_numeric_safe(b, self.feature_cols_)
                p1 = self.m1_.predict_proba(Xb)
                p0 = self.m0_.predict_proba(Xb)
                out.append(p1 - p0)
            return np.concatenate(out) if out else np.zeros(0)

        def qini(self, df, y_col, memory_guard=None):
            mg = memory_guard or df._memory_guard
            ys, ts = [], []
            for b in df._iter_filtered_batches():
                if mg is not None:
                    mg.check_batch(b, name="uplift_t.qini", extra_factor=2.0)
                ys.append(b.column(y_col).cast(pa.float64(), safe=False)
                          .to_numpy(zero_copy_only=False))
                ts.append(b.column(self.treatment_col_).cast(pa.float64(), safe=False)
                          .to_numpy(zero_copy_only=False))
            y = np.concatenate(ys)
            t = np.concatenate(ts)
            return qini_curve(y, t, self.uplift(df, mg))

        def state_nbytes(self):
            s1 = self.m1_.state_nbytes() if hasattr(self.m1_, "state_nbytes") else 0
            s0 = self.m0_.state_nbytes() if hasattr(self.m0_, "state_nbytes") else 0
            return int(s1 + s0 + 1024)

    return _TLearnerShim(m1, m0, cols, treatment_col,
                         {"n_estimators": n_estimators, "max_depth": max_depth,
                          "learning_rate": learning_rate})

class UpliftForest(Model):
    """Honest causal-tree ensemble step for uplift / CATE estimation (Pattern A — inline).

    - fit(df, target=None) -> self: fits `n_estimators` bootstrap causal trees
      `_CausalTree` with Euclidean divergence splits and honest leaf CATE
      (`trees_`).
    - predict(df) -> CadwDataFrame: streams batches out-of-core and appends
      predicted individual uplift `{output_col}` (`float64`, default `"uplift"`).
    - to_dict() / from_dict(d) — JSON-compatible state serialization.
    """
    is_barrier = True
    cadw_function = "fit_uplift"

    __slots__ = (
        "_X_cols",
        "_treatment_col",
        "_y_col",
        "_n_estimators",
        "_max_depth",
        "_learning_rate",
        "_seed",
        "_max_samples",
        "_batch_size",
        "_output_col",
        "_trees",
    )

    def __init__(
        self,
        X_cols: Optional[Sequence[str] | str] = None,
        treatment_col: Optional[str] = None,
        y_col: Optional[str] = None,
        *,
        n_estimators: int = 50,
        max_depth: int = 3,
        learning_rate: float = 0.1,
        seed: int = 0,
        max_samples: Optional[int] = None,
        batch_size: Optional[int] = None,
        output_col: str = "uplift",
    ) -> None:
        if int(n_estimators) < 1:
            raise ValueError("UpliftForest: n_estimators must be >= 1")
        if int(max_depth) < 1:
            raise ValueError("UpliftForest: max_depth must be >= 1")
        if isinstance(X_cols, str):
            self._X_cols: Optional[list[str]] = [X_cols]
        elif X_cols is not None:
            self._X_cols = list(X_cols)
        else:
            self._X_cols = None

        self._treatment_col: Optional[str] = (
            str(treatment_col) if treatment_col is not None else None
        )
        self._y_col: Optional[str] = str(y_col) if y_col is not None else None
        self._n_estimators = int(n_estimators)
        self._max_depth = int(max_depth)
        self._learning_rate = float(learning_rate)
        self._seed = int(seed)
        self._max_samples = max_samples
        self._batch_size = batch_size
        self._output_col = str(output_col)

        self._trees: list[_CausalTree] = []

    @property
    def trees_(self) -> list[_CausalTree]:
        return list(self._trees)

    def _resolve_cols(self, df, target=None) -> tuple[list[str], str, str]:
        if self._treatment_col is None:
            raise ValueError("UpliftForest: treatment_col is required")
        y_c = self._y_col if self._y_col is not None else target
        if y_c is None:
            raise ValueError("UpliftForest: y_col (or target) is required")
        if self._X_cols is not None:
            cols = list(self._X_cols)
        else:
            orig_schema = df._dataset.schema
            assert orig_schema is not None
            exclude = {self._treatment_col, str(y_c)}
            cols = []
            for c in df._columns:
                if c in exclude:
                    continue
                t = orig_schema.field(c).type
                if pa.types.is_integer(t) or pa.types.is_floating(t):
                    cols.append(c)
        if not cols:
            raise ValueError("UpliftForest: X_cols must be non-empty")
        return cols, self._treatment_col, str(y_c)

    def fit(self, df, target=None, *, memory_guard: Optional[MemoryGuard] = None):
        cols, t_col, y_c = self._resolve_cols(df, target=target)
        self._X_cols = cols
        self._treatment_col = t_col
        self._y_col = y_c
        mg = memory_guard if memory_guard is not None else getattr(df, "_memory_guard", None)

        model = fit_uplift(
            df,
            cols,
            t_col,
            y_c,
            n_estimators=self._n_estimators,
            max_depth=self._max_depth,
            learning_rate=self._learning_rate,
            seed=self._seed,
            max_samples=self._max_samples,
            memory_guard=mg,
        )
        self._trees = list(model.trees_)
        self._fitted_ = True
        return self

    def _predict_matrix_np(self, X: np.ndarray) -> np.ndarray:
        n = len(X)
        if n == 0 or not self._trees:
            return np.zeros(n, dtype=np.float64)
        preds = np.zeros(n, dtype=np.float64)
        for tr in self._trees:
            preds += tr.predict(X)
        return preds / float(len(self._trees))

    def predict_numpy(self, X: np.ndarray) -> np.ndarray:
        self._ensure_ready_for("predict_numpy")
        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        return self._predict_matrix_np(arr)

    def predict(self, df):
        self._ensure_ready_for("predict")
        assert self._X_cols is not None
        self._ensure_input_columns(self._X_cols, df._columns, operation="predict")

        orig_schema = df._dataset.schema
        assert orig_schema is not None
        out_fields = [orig_schema.field(c) for c in df._columns]
        out_fields.append(pa.field(self._output_col, pa.float64(), nullable=True))
        out_schema = pa.schema(out_fields)

        cols = self._X_cols
        mg = getattr(df, "_memory_guard", None)

        def _iter_pred():
            for b in df._iter_filtered_batches(batch_size=self._batch_size):
                if mg is not None and hasattr(mg, "check_batch"):
                    mg.check_batch(b, name="uplift.predict", extra_factor=2.0)
                pred_b = self._predict_matrix_np(_stack_numeric_safe(b, cols))
                arrays = [b.column(c) for c in df._columns]
                arrays.append(pa.array(pred_b, type=pa.float64()))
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
                    "fit_uplift",
                    dc,
                    d_override=d,
                    n_estimators=self._n_estimators,
                    max_depth=self._max_depth,
                )
            )
        except KeyError:
            max_nodes = (2 ** (self._max_depth + 1)) - 1
            return int(self._n_estimators * (max_nodes * 128 + 256) + 1024)

    def state_bytes(self) -> int:
        if not self._fitted_ or not self._trees:
            return 0
        return int(sum(tr.state_nbytes() for tr in self._trees) + 1024)

    def to_dict(self) -> dict:
        return {
            "X_cols": self._X_cols,
            "treatment_col": self._treatment_col,
            "y_col": self._y_col,
            "n_estimators": self._n_estimators,
            "max_depth": self._max_depth,
            "learning_rate": self._learning_rate,
            "seed": self._seed,
            "max_samples": self._max_samples,
            "batch_size": self._batch_size,
            "output_col": self._output_col,
            "trees": [
                {
                    "max_depth": tr.max_depth,
                    "min_samples_leaf": tr.min_samples_leaf,
                    "n_quantiles": tr.n_quantiles,
                    "n_nodes": tr.n_nodes_,
                    "root": tr.root_,
                }
                for tr in self._trees
            ],
            "fitted": bool(self._fitted_),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "UpliftForest":
        obj = cls(
            X_cols=d.get("X_cols"),
            treatment_col=d.get("treatment_col"),
            y_col=d.get("y_col"),
            n_estimators=d.get("n_estimators", 50),
            max_depth=d.get("max_depth", 3),
            learning_rate=d.get("learning_rate", 0.1),
            seed=d.get("seed", 0),
            max_samples=d.get("max_samples"),
            batch_size=d.get("batch_size"),
            output_col=d.get("output_col", "uplift"),
        )
        if d.get("fitted") and d.get("trees"):
            trees: list[_CausalTree] = []
            for td in d["trees"]:
                tr = _CausalTree(
                    max_depth=int(td.get("max_depth", obj._max_depth)),
                    min_samples_leaf=int(td.get("min_samples_leaf", 20)),
                    n_quantiles=int(td.get("n_quantiles", 10)),
                )
                tr.root_ = td.get("root")
                tr.n_nodes_ = int(td.get("n_nodes", 0))
                trees.append(tr)
            obj._trees = trees
            obj._fitted_ = True
        return obj


def _register_uplift():
    """Register UpliftForest with Pipeline step registry."""
    try:
        from cadw.pipeline import register_step_type
    except Exception:
        return
    try:
        register_step_type(UpliftForest.__name__, UpliftForest)
    except Exception:
        pass


_register_uplift()
