"""T-learner / S-learner meta-learners for the ATE (D.3.2, v0.9.37).

Reference: Kunzel, Sekhon, Bickel, Yu, *Metalearners for estimating
heterogeneous treatment effects using machine learning*, PNAS 116(10),
2019 (T-learner / S-learner definitions); Rosenbaum, Rubin, *The central
role of the propensity score*, Biometrika 70(1), 1983 (propensity and
positivity). See DECISION_LOG for algorithm reference.

Two meta-learners, both built on the in-tree GBDT regressor so no extra
dependency is needed:

  T-learner: fit mu1(x) on treated and mu0(x) on controls; CATE = mu1 - mu0.
  S-learner: fit one mu(x, t) with t as a feature; CATE = mu(x,1) - mu(x,0).

Propensity e(x) comes from `fit_logistic` (Newton IRLS), and the report
always carries the overlap diagnostics the critic asked for: min/max e(x)
and the share of rows outside [0.05, 0.95].
"""
from __future__ import annotations

from cadw.ml._common import _stack_numeric

from typing import Optional, Sequence

import numpy as np
import pyarrow as pa

from cadw.core.memory_guard import MemoryGuard
from cadw.dataset import Dataset
from cadw.dataframe import CadwDataFrame
from cadw.ml._logging import log_fit
from cadw.ops.reduce import ReduceOp, reduce
from cadw.steps.base import Model

# v0.9.133 (DEC-054): _to_df -> cadw.ml._common._to_df_causal.


def _predict_np(model, df, cols, mg, name):
    """Per-batch numpy prediction through a fitted GBDT regressor."""
    out = []
    for b in df._iter_filtered_batches():
        if mg is not None and hasattr(mg, "check_batch"):
            mg.check_batch(b, name=name, extra_factor=2.0)
        out.append(model._predict_np(_stack_numeric(b, cols)))
    return np.concatenate(out) if out else np.zeros(0)


def _predict_np_with_t(model, df, cols, tval, mg):
    """Same, but with a constant treatment column appended (S-learner)."""
    out = []
    for b in df._iter_filtered_batches():
        if mg is not None and hasattr(mg, "check_batch"):
            mg.check_batch(b, name="meta_learner.s_predict", extra_factor=2.0)
        X = _stack_numeric(b, cols)
        Xa = np.column_stack([X, np.full(X.shape[0], float(tval))])
        out.append(model._predict_np(Xa))
    return np.concatenate(out) if out else np.zeros(0)



def overlap_diagnostics(e):
    """Positivity diagnostics: never silent about a violated assumption."""
    e = np.asarray(e, dtype=np.float64)
    if e.size == 0:
        return {"n": 0, "min": float("nan"), "max": float("nan"),
                "share_outside_005_095": float("nan")}
    outside = np.mean((e < 0.05) | (e > 0.95))
    return {"n": int(e.size), "min": float(e.min()), "max": float(e.max()),
            "share_outside_005_095": float(outside)}


def _stream_meta_df(df, cols, t_col, y_col, mg, *, arm_filter=None, batch_size=None):
    f_names = list(cols) + ["__t", "__y"]
    schema = pa.schema([pa.field(c, pa.float64()) for c in f_names])

    def _iter():
        for b in df._iter_filtered_batches(batch_size=batch_size):
            if mg is not None and hasattr(mg, "check_batch"):
                mg.check_batch(b, name="meta_learner.stream", extra_factor=2.0)
            X = _stack_numeric(b, cols)
            tb = b.column(t_col).cast(pa.float64(), safe=False).to_numpy(zero_copy_only=False)
            yb = b.column(y_col).cast(pa.float64(), safe=False).to_numpy(zero_copy_only=False)
            if arm_filter is not None:
                m = (tb == float(arm_filter))
                if not np.any(m):
                    continue
                X = X[m]; tb = tb[m]; yb = yb[m]
            if X.shape[0] == 0:
                continue
            arrays = [pa.array(X[:, j], type=pa.float64()) for j in range(len(cols))]
            arrays.append(pa.array(tb, type=pa.float64()))
            arrays.append(pa.array(yb, type=pa.float64()))
            yield pa.RecordBatch.from_arrays(arrays, schema=schema)

    ds = Dataset.from_batches(schema, _iter(), df._new_dataset_dir())
    return CadwDataFrame(ds, memory_guard=mg, spill_dir=getattr(df, "_spill_dir", None))


def _stream_propensity(df, cols, pm, mg, batch_size=None):
    if mg is not None and hasattr(mg, "check_state"):
        mg.check_state(int(df.count()) * 8 + 1024, name="meta_learner.propensity")
    beta = np.concatenate([[pm.intercept_], pm.coef_])
    parts = []
    for b in df._iter_filtered_batches(batch_size=batch_size):
        if mg is not None and hasattr(mg, "check_batch"):
            mg.check_batch(b, name="meta_learner.propensity", extra_factor=2.0)
        X = _stack_numeric(b, cols)
        eta = np.column_stack([np.ones(X.shape[0]), X]) @ beta
        parts.append(1.0 / (1.0 + np.exp(-np.clip(eta, -50, 50))))
    e_all = np.concatenate(parts) if parts else np.zeros(0, dtype=np.float64)
    return e_all, overlap_diagnostics(e_all)

class MetaLearnerModel:
    """Fitted T-learner or S-learner with propensity + overlap report."""

    def __init__(self, kind, mu1, mu0, s_model, propensity, feature_cols,
                 treatment_col, params, *, overlap_report=None):
        self.kind_ = kind
        self.mu1_ = mu1
        self.mu0_ = mu0
        self.s_model_ = s_model
        self.propensity_ = propensity
        self.overlap_ = dict(overlap_report) if overlap_report is not None else overlap_diagnostics(propensity)
        self.feature_cols_ = list(feature_cols)
        self.treatment_col_ = treatment_col
        self.params_ = dict(params)
        self.fitted_ = True

    def state_nbytes(self):
        trees = 0
        for m in (self.mu1_, self.mu0_):
            if m is not None and hasattr(m, "trees_"):
                trees += len(m.trees_)
        if self.s_model_ is not None and hasattr(self.s_model_, "trees_"):
            trees += len(self.s_model_.trees_)
        pm_b = (self.propensity_.coef_.nbytes + 256) if hasattr(self.propensity_, 'coef_') else (len(self.propensity_) * 8)
        return int(trees * 4096 + pm_b + 1024)

    def to_dict(self):
        return {"kind": self.kind_, "params": self.params_,
                "feature_cols": self.feature_cols_,
                "treatment_col": self.treatment_col_,
                "overlap": dict(self.overlap_)}

    def cate(self, df, memory_guard=None) -> np.ndarray:
        """Estimated CATE mu1(x) - mu0(x) for every row."""
        mg = memory_guard or df._memory_guard
        cols = self.feature_cols_
        if self.kind_ == "t":
            return (_predict_np(self.mu1_, df, cols, mg, "meta_learner.t_predict")
                    - _predict_np(self.mu0_, df, cols, mg, "meta_learner.t_predict"))
        m1 = _predict_np_with_t(self.s_model_, df, cols, 1.0, mg)
        m0 = _predict_np_with_t(self.s_model_, df, cols, 0.0, mg)
        return m1 - m0

    def ate(self, df, memory_guard=None) -> float:
        return float(np.mean(self.cate(df, memory_guard)))

    def cate_table(self, df, memory_guard=None) -> pa.Table:
        return pa.table({"cate": pa.array(self.cate(df, memory_guard),
                                         type=pa.float64())})

    def ipw_ate(self, df, y_col, memory_guard=None) -> float:
        """Horvitz-Thompson IPW ATE using the fitted propensity."""
        mg = memory_guard or df._memory_guard
        ys, ts = [], []
        for b in df._iter_filtered_batches():
            if mg is not None and hasattr(mg, "check_batch"):
                mg.check_batch(b, name="meta_learner.ipw", extra_factor=2.0)
            ys.append(b.column(y_col).cast(pa.float64(), safe=False)
                      .to_numpy(zero_copy_only=False))
            ts.append(b.column(self.treatment_col_)
                      .cast(pa.float64(), safe=False)
                      .to_numpy(zero_copy_only=False))
        y = np.concatenate(ys); t = np.concatenate(ts)
        if hasattr(self.propensity_, 'coef_'):
            X_all = np.vstack([_stack_numeric(b, self.feature_cols_) for b in df._iter_filtered_batches()])
            eta = np.column_stack([np.ones(X_all.shape[0]), X_all]) @ np.concatenate([[self.propensity_.intercept_], self.propensity_.coef_])
            e = np.clip(1.0 / (1.0 + np.exp(-np.clip(eta, -50, 50))), 1e-6, 1 - 1e-6)
        else:
            e = np.clip(self.propensity_, 1e-6, 1 - 1e-6)
        return float(np.mean(t * y / e - (1 - t) * y / (1 - e)))


def fit_meta_learner(df, X_cols, treatment_col, y_col, *, kind="t",
                     n_estimators=50, max_depth=3, learning_rate=0.1,
                     propensity_alpha=1.0,
                     max_samples: int | None = None,
                     memory_guard: Optional[MemoryGuard] = None,
                     batch_size=None):
    if kind not in ("t", "s"):
        raise ValueError(f"fit_meta_learner: kind must be 't' or 's', got {kind!r}")
    cols = [X_cols] if isinstance(X_cols, str) else list(X_cols)
    if not cols:
        raise ValueError("fit_meta_learner: X_cols must be non-empty")
    for c in cols + [treatment_col, y_col]:
        if c not in df._columns:
            raise KeyError(f"fit_meta_learner: column {c!r} not in {df._columns}")
    mg = memory_guard or df._memory_guard
    if batch_size is None and mg is not None and hasattr(mg, "get_batch_rows"):
        row_size = mg.estimate_row_size_from_schema(df._dataset.schema)
        batch_size = mg.get_batch_rows(row_size_bytes=row_size, expansion_factor=3.0, state_bytes=4096)

    n0 = n1 = 0
    uniq = set()
    for b in df._iter_filtered_batches(batch_size=batch_size):
        if mg is not None and hasattr(mg, "check_batch"):
            mg.check_batch(b, name="meta_learner.scan", extra_factor=2.0)
        X_b = _stack_numeric(b, cols)
        y_b = b.column(y_col).cast(pa.float64(), safe=False).to_numpy(zero_copy_only=False)
        t_b = b.column(treatment_col).cast(pa.float64(), safe=False).to_numpy(zero_copy_only=False)
        if np.isnan(X_b).any() or np.isnan(y_b).any() or np.isnan(t_b).any():
            raise ValueError("fit_meta_learner: nulls in features, outcome or treatment")
        for v in np.unique(t_b):
            uniq.add(float(v))
        n1 += int(np.sum(t_b == 1.0))
        n0 += int(np.sum(t_b == 0.0))
    if n0 + n1 == 0:
        raise ValueError("meta_learner: empty input")
    u_arr = np.array(sorted(uniq), dtype=np.float64)
    if not np.array_equal(u_arr, np.array([0.0, 1.0])):
        raise ValueError(f"fit_meta_learner: treatment must be binary 0/1; got {u_arr.tolist()}")
    if n1 < 2 or n0 < 2:
        raise ValueError(f"fit_meta_learner: need >=2 rows per arm; got {n1} treated / {n0} control")

    from cadw.ml.logistic import fit_logistic
    tdf = _stream_meta_df(df, cols, treatment_col, y_col, mg, batch_size=batch_size)
    pm = fit_logistic(tdf, cols, "__t", alpha=propensity_alpha, memory_guard=mg)
    propensity, overlap_rep = _stream_propensity(df, cols, pm, mg, batch_size=batch_size)

    from cadw.ml.gbdt import fit_gbdt_regressor
    mu1 = mu0 = s_model = None
    if kind == "t":
        for arm in (1.0, 0.0):
            sub = _stream_meta_df(df, cols, treatment_col, y_col, mg, arm_filter=arm, batch_size=batch_size)
            m = fit_gbdt_regressor(sub, cols, "__y", n_estimators=n_estimators,
                                   max_depth=max_depth, learning_rate=learning_rate,
                                   memory_guard=mg)
            if arm == 1.0:
                mu1 = m
            else:
                mu0 = m
            log_fit(f"meta_learner_{kind}", loss=None, state_bytes=m.state_nbytes() if hasattr(m, "state_nbytes") else None)
    else:
        tdf2 = _stream_meta_df(df, cols, treatment_col, y_col, mg, batch_size=batch_size)
        s_model = fit_gbdt_regressor(tdf2, cols + ["__t"], "__y",
                                     n_estimators=n_estimators, max_depth=max_depth,
                                     learning_rate=learning_rate, memory_guard=mg)
        log_fit(f"meta_learner_{kind}", state_bytes=s_model.state_nbytes() if hasattr(s_model, "state_nbytes") else None)

    model = MetaLearnerModel(kind, mu1, mu0, s_model, propensity, cols,
                             treatment_col,
                             {"n_estimators": n_estimators, "max_depth": max_depth,
                              "learning_rate": learning_rate,
                              "propensity_alpha": propensity_alpha},
                             overlap_report=overlap_rep)
    if mg is not None and hasattr(mg, "check_state"):
        mg.check_state(model.state_nbytes(), name="meta_learner.model")
    return model

def _ser_gbdt_reg(m) -> dict:
    ser_trees = []
    for tree in m.trees_:
        struct_ser = {
            str(nid): (list(val) if val is not None else None)
            for nid, val in tree["structure"].items()
        }
        leaves_ser = {
            str(nid): float(val)
            for nid, val in tree["leaf_values"].items()
        }
        ser_trees.append({"structure": struct_ser, "leaf_values": leaves_ser})
    return {
        "base_prediction": float(m.base_prediction_),
        "feature_names": list(m.feature_names_),
        "target_col": str(m.target_col_),
        "mn": m.mn_.tolist(),
        "mx": m.mx_.tolist(),
        "bins": int(m.bins_),
        "learning_rate": float(m.learning_rate_),
        "n_estimators": int(m.n_estimators_),
        "max_depth": int(m.max_depth_),
        "n_features_in": int(m.n_features_in_),
        "trees": ser_trees,
    }


def _deser_gbdt_reg(d: dict):
    from cadw.ml.gbdt import GBDTRegressor

    trees = []
    for td in d.get("trees", []):
        struct_deser = {
            int(nid): (tuple(val) if val is not None else None)
            for nid, val in td["structure"].items()
        }
        leaves_deser = {
            int(nid): float(val)
            for nid, val in td["leaf_values"].items()
        }
        trees.append({"structure": struct_deser, "leaf_values": leaves_deser})
    return GBDTRegressor(
        trees_=trees,
        base_prediction_=float(d.get("base_prediction", 0.0)),
        feature_names_=list(d.get("feature_names", [])),
        target_col_=str(d.get("target_col", "__y")),
        mn_=np.asarray(d["mn"], dtype=np.float64),
        mx_=np.asarray(d["mx"], dtype=np.float64),
        bins_=int(d.get("bins", 32)),
        learning_rate_=float(d.get("learning_rate", 0.1)),
        n_estimators_=int(d.get("n_estimators", len(trees))),
        max_depth_=int(d.get("max_depth", 3)),
        n_features_in_=int(d.get("n_features_in", len(d.get("feature_names", [])))),
        fitted_=True,
    )


def _clone_step_estimator(est: Model) -> Model:
    cls = type(est)
    if hasattr(cls, "from_dict") and hasattr(est, "to_dict"):
        cloned = cls.from_dict(dict(est.to_dict()))
        assert isinstance(cloned, Model)
        return cloned
    import copy
    return copy.deepcopy(est)


def _predict_submodel_np(m, X: np.ndarray) -> np.ndarray:
    if hasattr(m, "predict_numpy"):
        return np.asarray(m.predict_numpy(X), dtype=np.float64)
    if hasattr(m, "_predict_np"):
        return np.asarray(m._predict_np(X), dtype=np.float64)
    inner = getattr(m, "model_", getattr(m, "_model", None))
    if inner is not None:
        if hasattr(inner, "predict_numpy"):
            return np.asarray(inner.predict_numpy(X), dtype=np.float64)
        if hasattr(inner, "_predict_np"):
            return np.asarray(inner._predict_np(X), dtype=np.float64)
        if hasattr(inner, "predict"):
            return np.asarray(inner.predict(X), dtype=np.float64)
    return np.asarray(m.predict(X), dtype=np.float64)


def _submodel_nbytes(m) -> int:
    if m is None:
        return 0
    if hasattr(m, "state_bytes"):
        return int(m.state_bytes())
    if hasattr(m, "state_nbytes"):
        return int(m.state_nbytes())
    if hasattr(m, "trees_"):
        return int(len(m.trees_) * 4096)
    return 1024


def _ser_submodel(m) -> Optional[dict]:
    if m is None:
        return None
    from cadw.ml.gbdt import GBDTRegressor

    if isinstance(m, GBDTRegressor):
        return {"step_type": "GBDTRegressor", "data": _ser_gbdt_reg(m)}
    return {"step_type": type(m).__name__, "data": dict(m.to_dict())}


def _deser_submodel(d: Optional[dict]):
    if d is None:
        return None
    stype = d.get("step_type")
    data = d.get("data")
    if stype == "GBDTRegressor" and isinstance(data, dict):
        return _deser_gbdt_reg(data)
    if isinstance(stype, str) and isinstance(data, dict):
        from cadw.pipeline import _STEP_REGISTRY

        cls = _STEP_REGISTRY.get(stype)
        if cls is not None and hasattr(cls, "from_dict"):
            return cls.from_dict(data)
        raise KeyError(
            f"MetaLearner.from_dict: step_type {stype!r} is not registered in Pipeline"
        )
    return _deser_gbdt_reg(d)



class _TreatmentScanOp(ReduceOp):
    """Streaming pass: null check (X, y, t) + treatment counts + uniq set."""

    def __init__(self, X_cols, treatment_col, y_col) -> None:
        self.X_cols = list(X_cols)
        self.treatment_col = treatment_col
        self.y_col = y_col

    def batch_memory_factor(self) -> float:
        return 3.0  # X stack + y + t transient

    def init(self):
        return (0, 0, set())

    def update(self, state, batch):
        n0, n1, uniq = state
        X_b = _stack_numeric(batch, self.X_cols)
        y_b = batch.column(self.y_col).cast(pa.float64(), safe=False).to_numpy(zero_copy_only=False)
        t_b = (batch.column(self.treatment_col)
               .cast(pa.float64(), safe=False)
               .to_numpy(zero_copy_only=False))
        if np.isnan(X_b).any() or np.isnan(y_b).any() or np.isnan(t_b).any():
            raise ValueError("MetaLearner: nulls in features, outcome or treatment")
        for v in np.unique(t_b):
            uniq.add(float(v))
        n1 += int(np.sum(t_b == 1.0))
        n0 += int(np.sum(t_b == 0.0))
        return (n0, n1, uniq)

    def merge(self, a, b):
        return (a[0] + b[0], a[1] + b[1], a[2] | b[2])

    def state_nbytes(self, state):
        return 16 + 200 * len(state[2])

    def estimate_state_nbytes(self):
        return 16 + 200 * 2  # binary treatment upper bound

    def finalize(self, state):
        n0, n1, uniq = state
        return {"n0": int(n0), "n1": int(n1), "uniq": uniq}


class MetaLearner(Model):
    """T-learner / S-learner causal CATE & ATE meta-learner step (Kunzel et al., PNAS 2019; Pattern A — inline).

    - fit(df, target=None) -> self: fits logistic propensity e(x) + overlap
      diagnostics and GBDT outcome models (`mu1_`, `mu0_` for T-learner or
      `s_model_` for S-learner) out-of-core.
    - predict(df) -> CadwDataFrame: streams batches out-of-core and appends
      CATE estimates `{output_col}` (`float64`) and propensity scores
      `{propensity_col}` (`float64`).
    - to_dict() / from_dict(d) — JSON-compatible state serialization.
    """
    is_barrier = True
    cadw_function = "fit_meta_learner"

    __slots__ = (
        "_X_cols",
        "_treatment_col",
        "_y_col",
        "_kind",
        "_base_regressor",
        "_n_estimators",
        "_max_depth",
        "_learning_rate",
        "_propensity_alpha",
        "_batch_size",
        "_output_col",
        "_propensity_col",
        "_mu1",
        "_mu0",
        "_s_model",
        "_propensity_model",
        "_overlap",
    )

    def __init__(
        self,
        X_cols: Optional[Sequence[str] | str] = None,
        treatment_col: str = "t",
        y_col: Optional[str] = "y",
        *,
        kind: str = "t",
        base_regressor: Optional[Model] = None,
        n_estimators: int = 50,
        max_depth: int = 3,
        learning_rate: float = 0.1,
        propensity_alpha: float = 1.0,
        batch_size: Optional[int] = None,
        output_col: str = "cate",
        propensity_col: str = "propensity",
    ) -> None:
        if kind not in ("t", "s"):
            raise ValueError(f"MetaLearner: kind must be 't' or 's', got {kind!r}")
        if base_regressor is not None and not isinstance(base_regressor, Model):
            raise TypeError(
                f"MetaLearner: base_regressor must be a Model Step or None; "
                f"got {type(base_regressor).__name__}"
            )
        if isinstance(X_cols, str):
            self._X_cols: Optional[list[str]] = [X_cols]
        elif X_cols is not None:
            self._X_cols = list(X_cols)
        else:
            self._X_cols = None

        self._treatment_col = str(treatment_col)
        self._y_col: Optional[str] = str(y_col) if y_col is not None else None
        self._kind = str(kind)
        self._base_regressor: Optional[Model] = base_regressor
        self._n_estimators = int(n_estimators)
        self._max_depth = int(max_depth)
        self._learning_rate = float(learning_rate)
        self._propensity_alpha = float(propensity_alpha)
        self._batch_size = batch_size
        self._output_col = str(output_col)
        self._propensity_col = str(propensity_col)

        self._mu1 = None
        self._mu0 = None
        self._s_model = None
        self._propensity_model = None
        self._overlap: dict = {}

    @property
    def base_regressor(self) -> Optional[Model]:
        return self._base_regressor


    @property
    def overlap_(self) -> dict:
        return dict(self._overlap)

    @property
    def kind_(self) -> str:
        return self._kind

    def _resolve_cols(self, df, target=None) -> tuple[list[str], str]:
        y_c = self._y_col if self._y_col is not None else target
        if y_c is None:
            raise ValueError("MetaLearner: y_col (or target) is required")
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
            raise ValueError("MetaLearner: X_cols must be non-empty")
        return cols, str(y_c)

    def fit(self, df, target=None, *, memory_guard: Optional[MemoryGuard] = None):
        cols, y_c = self._resolve_cols(df, target=target)
        self._X_cols = cols
        self._y_col = y_c
        mg = memory_guard if memory_guard is not None else getattr(df, "_memory_guard", None)

        bsz = self._batch_size
        if bsz is None and mg is not None and hasattr(mg, "get_batch_rows"):
            row_size = mg.estimate_row_size_from_schema(df._dataset.schema)
            bsz = mg.get_batch_rows(
                row_size_bytes=row_size, expansion_factor=3.0, state_bytes=4096
            )

        op = _TreatmentScanOp(cols, self._treatment_col, y_c)
        if mg is None:
            mg = MemoryGuard(max_memory_mb=512)
        res = reduce(df._iter_filtered_batches(batch_size=bsz), op, mg, log=False)
        n0 = int(res["n0"])
        n1 = int(res["n1"])
        uniq = res["uniq"]
        if n0 + n1 == 0:
            raise ValueError("MetaLearner: empty input")
        u_arr = np.array(sorted(uniq), dtype=np.float64)
        if not np.array_equal(u_arr, np.array([0.0, 1.0])):
            raise ValueError(
                f"MetaLearner: treatment must be binary 0/1; got {u_arr.tolist()}"
            )
        if n1 < 2 or n0 < 2:
            raise ValueError(
                f"MetaLearner: need >=2 rows per arm; got {n1} treated / {n0} control"
            )

        from cadw.ml.logistic import fit_logistic
        from cadw.ml.gbdt import fit_gbdt_regressor

        tdf = _stream_meta_df(df, cols, self._treatment_col, y_c, mg, batch_size=bsz)
        pm = fit_logistic(
            tdf, cols, "__t", alpha=self._propensity_alpha, memory_guard=mg
        )
        _, overlap_rep = _stream_propensity(df, cols, pm, mg, batch_size=bsz)

        def _fit_outcome(train_df, feat_cols: list[str]):
            if self._base_regressor is not None:
                est = _clone_step_estimator(self._base_regressor)
                if hasattr(est, "_X_cols"):
                    setattr(est, "_X_cols", list(feat_cols))
                if hasattr(est, "_y_col"):
                    setattr(est, "_y_col", "__y")
                if mg is not None:
                    train_df._memory_guard = mg
                est.fit(train_df, target="__y")
                return est

            return fit_gbdt_regressor(
                train_df,
                feat_cols,
                "__y",
                n_estimators=self._n_estimators,
                max_depth=self._max_depth,
                learning_rate=self._learning_rate,
                memory_guard=mg,
            )

        mu1 = mu0 = s_model = None
        if self._kind == "t":
            for arm in (1.0, 0.0):
                sub = _stream_meta_df(
                    df,
                    cols,
                    self._treatment_col,
                    y_c,
                    mg,
                    arm_filter=arm,
                    batch_size=bsz,
                )
                m = _fit_outcome(sub, cols)
                if arm == 1.0:
                    mu1 = m
                else:
                    mu0 = m
        else:
            tdf2 = _stream_meta_df(df, cols, self._treatment_col, y_c, mg, batch_size=bsz)
            s_model = _fit_outcome(tdf2, cols + ["__t"])


        self._mu1 = mu1
        self._mu0 = mu0
        self._s_model = s_model
        self._propensity_model = pm
        self._overlap = dict(overlap_rep)
        self._fitted_ = True

        sb = self.state_bytes()
        if mg is not None and hasattr(mg, "check_state"):
            mg.check_state(sb, name="meta_learner.model")
        try:
            log_fit(f"meta_learner_{self._kind}", state_bytes=sb)
        except Exception:
            pass
        return self

    def predict_numpy(self, X: np.ndarray) -> np.ndarray:
        self._ensure_ready_for("predict_numpy")
        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        if self._kind == "t":
            assert self._mu1 is not None and self._mu0 is not None
            return np.asarray(
                _predict_submodel_np(self._mu1, arr)
                - _predict_submodel_np(self._mu0, arr),
                dtype=np.float64,
            )
        assert self._s_model is not None
        x1 = np.column_stack([arr, np.ones(len(arr), dtype=np.float64)])
        x0 = np.column_stack([arr, np.zeros(len(arr), dtype=np.float64)])
        return np.asarray(
            _predict_submodel_np(self._s_model, x1)
            - _predict_submodel_np(self._s_model, x0),
            dtype=np.float64,
        )

    def predict(self, df):
        self._ensure_ready_for("predict")
        assert self._X_cols is not None and self._propensity_model is not None
        self._ensure_input_columns(self._X_cols, df._columns, operation="predict")

        orig_schema = df._dataset.schema
        assert orig_schema is not None
        out_fields = [orig_schema.field(c) for c in df._columns]
        out_fields.append(pa.field(self._output_col, pa.float64(), nullable=True))
        out_fields.append(pa.field(self._propensity_col, pa.float64(), nullable=True))
        out_schema = pa.schema(out_fields)

        cols = self._X_cols
        pm = self._propensity_model
        beta = np.concatenate([[pm.intercept_], pm.coef_])
        mg = getattr(df, "_memory_guard", None)

        def _iter_pred():
            for b in df._iter_filtered_batches(batch_size=self._batch_size):
                if mg is not None and hasattr(mg, "check_batch"):
                    mg.check_batch(b, name="meta_learner.predict", extra_factor=2.0)
                X_b = _stack_numeric(b, cols)
                cate_b = self.predict_numpy(X_b)
                eta_b = np.column_stack([np.ones(len(X_b)), X_b]) @ beta
                prop_b = 1.0 / (1.0 + np.exp(-np.clip(eta_b, -50.0, 50.0)))
                arrays = [b.column(c) for c in df._columns]
                arrays.append(pa.array(cate_b, type=pa.float64()))
                arrays.append(pa.array(prop_b, type=pa.float64()))
                yield pa.RecordBatch.from_arrays(arrays, schema=out_schema)

        new_ds = Dataset.from_batches(
            out_schema, _iter_pred(), df._new_dataset_dir()
        )
        return df.__class__(
            new_ds,
            memory_guard=df._memory_guard,
            spill_dir=df._spill_dir,
        )

    def ate(self, df) -> float:
        self._ensure_ready_for("ate")
        assert self._X_cols is not None
        total = 0.0
        cnt = 0
        for b in df._iter_filtered_batches(batch_size=self._batch_size):
            c_b = self.predict_numpy(_stack_numeric(b, self._X_cols))
            total += float(np.sum(c_b))
            cnt += len(c_b)
        return float(total / cnt) if cnt > 0 else float("nan")

    def estimate_state_bytes(self, dc) -> int:
        from cadw.core.yaml_formula_model import estimate_card_state_bytes

        d = len(self._X_cols) if self._X_cols is not None else max(1, len(dc.schema) - 2)
        try:
            return int(
                estimate_card_state_bytes(
                    "fit_meta_learner",
                    dc,
                    d_override=d,
                    n_estimators=self._n_estimators,
                    max_depth=self._max_depth,
                )
            )
        except KeyError:
            n_trees = self._n_estimators * (2 if self._kind == "t" else 1)
            return int(n_trees * 4096 + d * 8 + 1280)

    def state_bytes(self) -> int:
        if not self._fitted_ or self._propensity_model is None:
            return 0
        sub_b = (
            _submodel_nbytes(self._mu1)
            + _submodel_nbytes(self._mu0)
            + _submodel_nbytes(self._s_model)
        )
        pm_b = int(self._propensity_model.coef_.nbytes + 256)
        return int(sub_b + pm_b + 1024)

    def to_dict(self) -> dict:
        return {
            "X_cols": self._X_cols,
            "treatment_col": self._treatment_col,
            "y_col": self._y_col,
            "kind": self._kind,
            "base_regressor": _ser_submodel(self._base_regressor),
            "n_estimators": self._n_estimators,
            "max_depth": self._max_depth,
            "learning_rate": self._learning_rate,
            "propensity_alpha": self._propensity_alpha,
            "batch_size": self._batch_size,
            "output_col": self._output_col,
            "propensity_col": self._propensity_col,
            "overlap": dict(self._overlap),
            "mu1": _ser_submodel(self._mu1),
            "mu0": _ser_submodel(self._mu0),
            "s_model": _ser_submodel(self._s_model),
            "propensity_model": (
                self._propensity_model.to_dict()
                if self._propensity_model is not None
                else None
            ),
            "fitted": bool(self._fitted_),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "MetaLearner":
        base_reg = _deser_submodel(d.get("base_regressor"))
        assert base_reg is None or isinstance(base_reg, Model)
        obj = cls(
            X_cols=d.get("X_cols"),
            treatment_col=d.get("treatment_col", "t"),
            y_col=d.get("y_col", "y"),
            kind=d.get("kind", "t"),
            base_regressor=base_reg,
            n_estimators=d.get("n_estimators", 50),
            max_depth=d.get("max_depth", 3),
            learning_rate=d.get("learning_rate", 0.1),
            propensity_alpha=d.get("propensity_alpha", 1.0),
            batch_size=d.get("batch_size"),
            output_col=d.get("output_col", "cate"),
            propensity_col=d.get("propensity_col", "propensity"),
        )
        if d.get("fitted") and d.get("propensity_model") is not None:
            from cadw.ml.logistic import LogisticModel

            obj._mu1 = _deser_submodel(d.get("mu1"))
            obj._mu0 = _deser_submodel(d.get("mu0"))
            obj._s_model = _deser_submodel(d.get("s_model"))
            obj._propensity_model = LogisticModel.from_dict(d["propensity_model"])
            obj._overlap = dict(d.get("overlap", {}))
            obj._fitted_ = True
        return obj


def _register_meta_learner():
    """Register MetaLearner with Pipeline step registry."""
    try:
        from cadw.pipeline import register_step_type
    except Exception:
        return
    try:
        register_step_type(MetaLearner.__name__, MetaLearner)
    except Exception:
        pass


_register_meta_learner()

