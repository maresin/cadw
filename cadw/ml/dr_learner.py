"""DR_learner (AIPW doubly-robust meta-learner).

Reference: Robins, Rotnitzky & Zhao (1994). Estimation of regression
coefficients in missing data models. JASA.
Chernozhukov, Chetverikov, Demirer, Duflo, Hansen, Newey, Robins
(2018). Double/debiased machine learning. Econometrics Journal.

AIPW (augmented inverse-probability weighting) ATE estimate:
  psi_i = mu1(X_i) - mu0(X_i)
        + (T_i / e(X_i))       * (Y_i - mu1(X_i))
        - ((1-T_i)/(1-e(X_i))) * (Y_i - mu0(X_i))
  ATE   = mean(psi)

Double robustness: consistent if EITHER e(X) correct OR (mu0, mu1)
correct. Cadw implementation via 3x fit_logistic (propensity + two
outcome models) — binary outcome required (T, Y in {0,1}).

Architecture:
  1. Propensity: fit_logistic(df, X_cols, treatment_col) — full df.
  2. mu1: fit_logistic(df[treat==1], X_cols, outcome_col).
  3. mu0: fit_logistic(df[treat==0], X_cols, outcome_col).
  4. Aggregate: iterate df batches, per-batch:
       e  = propensity.predict_proba(X_ndarray)
       m1 = mu1.predict_proba(X_ndarray)
       m0 = mu0.predict_proba(X_ndarray)
       psi = dr_score(y, t, m0, m1, e)
     Sum psi, divide by n.

OOC: state O(d) after fit; fit peak O(d^2 + batch*row_size)
     (XTX for each logistic — sequential, so max not sum).
No bounded_by_domain — achieved via bounded_state + max_query
style peak bound. Honest (matches T_learner_uplift precedent).
"""
from __future__ import annotations

import sys as _sys
from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np
import pyarrow as pa

from cadw.core.memory_guard import MemoryGuard
from cadw.dataset import Dataset
from cadw.ml._causal_common import dr_score
from cadw.ml._logging import log_fit
from cadw.ml.logistic import LogisticModel, fit_logistic
from cadw.ops.batch import batch_to_float64_matrix as _stack_X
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


def _one_model_state_nbytes(m: LogisticModel) -> int:
    """Inline LogisticModel state: coef_(d)*f64 + intercept_(8) + 256 header."""
    return int(m.coef_.nbytes + 8 + 256)

def _logistic_to_dict(m: LogisticModel) -> dict:
    return {
        "coef": m.coef_.tolist(),
        "intercept": float(m.intercept_),
        "feature_names": list(m.feature_names_),
        "target_col": str(getattr(m, "target_col_", "")),
        "n_rows": int(getattr(m, "n_rows_", 0)),
        "n_iter": int(getattr(m, "n_iter_", 0)),
        "converged": bool(getattr(m, "converged_", True)),
        "log_likelihood": float(getattr(m, "log_likelihood_", 0.0)),
        "alpha": float(getattr(m, "alpha_", 1.0)),
    }


def _logistic_from_dict(d: dict) -> LogisticModel:
    return LogisticModel(
        coef_=np.asarray(d["coef"], dtype=np.float64),
        intercept_=float(d["intercept"]),
        feature_names_=list(d["feature_names"]),
        target_col_=str(d.get("target_col", "")),
        n_rows_=int(d.get("n_rows", 0)),
        n_iter_=int(d.get("n_iter", 0)),
        converged_=bool(d.get("converged", True)),
        log_likelihood_=float(d.get("log_likelihood", 0.0)),
        alpha_=float(d.get("alpha", 1.0)),
    )

@dataclass
class DRLearnerModel:
    """DR-learner (AIPW ATE). State = 3 logistic models + aggregate."""
    propensity_: LogisticModel
    mu0_: LogisticModel
    mu1_: LogisticModel
    ate_: float
    ate_se_: float             # std(psi) / sqrt(n)
    n_rows_: int
    feature_names_: list
    treatment_col_: str
    outcome_col_: str
    propensity_alpha_: float
    outcome_alpha_: float

    def state_nbytes(self) -> int:
        """O(d): 3 * (coef_(d)*f64 + intercept_ + 256) + 256 header."""
        return int(
            _one_model_state_nbytes(self.propensity_)
            + _one_model_state_nbytes(self.mu0_)
            + _one_model_state_nbytes(self.mu1_)
            + 256
        )

    def predict_psi(
        self, df, *, memory_guard: Optional[MemoryGuard] = None,
        batch_size: Optional[int] = None,
    ):
        """Per-row AIPW pseudo-outcome psi. Returns CadwDataFrame."""
        from cadw import CadwDataFrame
        mg = memory_guard or df._memory_guard
        for c in self.feature_names_ + [self.treatment_col_, self.outcome_col_]:
            if c not in df._columns:
                raise KeyError(f"predict_psi: column {c!r} not in df")
        n_total = int(df.count())
        mg.check_state(n_total * 8 + 256,
                       name="dr_learner.predict_psi_output")
        out = np.empty(n_total, dtype=np.float64)
        off = 0
        _bs = batch_size if batch_size is not None else 1000
        for b in df._iter_filtered_batches(batch_size=_bs):
            mg.check_batch(b, name="dr_learner.predict_psi", extra_factor=3.0)
            X = _stack_X(b, self.feature_names_)
            y = b.column(self.outcome_col_).to_numpy(
                zero_copy_only=False).astype(np.float64, copy=False)
            t = b.column(self.treatment_col_).to_numpy(
                zero_copy_only=False).astype(np.float64, copy=False)
            e = self.propensity_.predict_proba(X)
            m1 = self.mu1_.predict_proba(X)
            m0 = self.mu0_.predict_proba(X)
            out[off:off + b.num_rows] = dr_score(y, t, np.asarray(m0), np.asarray(m1), np.asarray(e))
            off += b.num_rows
        if off != n_total:
            out = out[:off]
        return CadwDataFrame.from_table(
            pa.table({"psi": pa.array(out, type=pa.float64())}),
            memory_guard=mg)

class DRLearner(Model):
    """AIPW Doubly-Robust (DR-Learner) causal uplift step (Pattern A — inline).

    - fit(df, target=None) -> self: fits propensity model e(X)=P(T=1|X) and
      two outcome models mu1(X)=E[Y|X,T=1], mu0(X)=E[Y|X,T=0] via sequential
      OOC fit_logistic, then aggregates AIPW pseudo-outcomes psi_i to compute
      ate_ and ate_se_.
    - predict(df) -> CadwDataFrame: streams per-row CATE predictions
      `mu1(X) - mu0(X)` and appends `{output_col}` (float64) out-of-core.
    - to_dict() / from_dict(d) — JSON-compatible state serialization.
    """
    _layer = "intrinsic"
    is_barrier = True
    cadw_function = "fit_dr_learner"

    __slots__ = (
        "_X_cols",
        "_treatment_col",
        "_outcome_col",
        "_propensity_alpha",
        "_outcome_alpha",
        "_batch_size",
        "_output_col",
        "_propensity",
        "_mu0",
        "_mu1",
        "_ate",
        "_ate_se",
        "_n_rows",
    )

    def __init__(
        self,
        X_cols: Optional[Sequence[str]] = None,
        treatment_col: str = "treatment",
        outcome_col: Optional[str] = None,
        *,
        propensity_alpha: float = 1.0,
        outcome_alpha: float = 1.0,
        batch_size: Optional[int] = None,
        output_col: str = "cate_pred",
    ) -> None:
        if isinstance(X_cols, str):
            X_cols = [X_cols]
        self._X_cols: Optional[list[str]] = (
            list(X_cols) if X_cols is not None else None
        )
        self._treatment_col = str(treatment_col)
        self._outcome_col: Optional[str] = outcome_col
        self._propensity_alpha = float(propensity_alpha)
        self._outcome_alpha = float(outcome_alpha)
        self._batch_size = batch_size
        self._output_col = str(output_col)

        self._propensity: Optional[LogisticModel] = None
        self._mu0: Optional[LogisticModel] = None
        self._mu1: Optional[LogisticModel] = None
        self._ate: float = 0.0
        self._ate_se: float = 0.0
        self._n_rows: int = 0

    @property
    def propensity_(self) -> Optional[LogisticModel]:
        return self._propensity

    @property
    def mu0_(self) -> Optional[LogisticModel]:
        return self._mu0

    @property
    def mu1_(self) -> Optional[LogisticModel]:
        return self._mu1

    @property
    def ate_(self) -> float:
        return self._ate

    @property
    def ate_se_(self) -> float:
        return self._ate_se

    @property
    def n_rows_(self) -> int:
        return self._n_rows

    def _resolve_cols(self, df, target=None) -> tuple[list[str], str, str]:
        y_col = self._outcome_col if self._outcome_col is not None else target
        if y_col is None:
            raise ValueError("DRLearner: outcome_col (or target) is required")
        t_col = self._treatment_col
        if t_col == y_col:
            raise ValueError("DRLearner: treatment_col == outcome_col")
        if self._X_cols is not None:
            cols = list(self._X_cols)
        else:
            exclude = {t_col, y_col}
            cols = []
            for c in df.columns:
                if c in exclude:
                    continue
                t = df._dataset.schema.field(c).type
                if pa.types.is_integer(t) or pa.types.is_floating(t):
                    cols.append(c)
        if not cols:
            raise ValueError("DRLearner: X_cols is empty")
        for c in (t_col, y_col):
            if c in cols:
                raise ValueError(f"DRLearner: {c!r} must not be in X_cols")
        for c in cols + [t_col, y_col]:
            if c not in df.columns:
                raise KeyError(f"DRLearner: column {c!r} not in df")
        schema = df._dataset.schema
        for c in (t_col, y_col):
            t = schema.field(c).type
            if not (pa.types.is_integer(t) or pa.types.is_floating(t)):
                raise TypeError(
                    f"DRLearner: {c!r} has type {t}; numeric required"
                )
        return cols, t_col, y_col

    def fit(self, df, target=None, *, memory_guard: Optional[MemoryGuard] = None):
        cols, t_col, y_col = self._resolve_cols(df, target=target)
        self._X_cols = cols
        self._outcome_col = y_col

        mg = memory_guard or getattr(df, "_memory_guard", None)
        n_total = int(df.count())
        if n_total == 0:
            raise ValueError("DRLearner: empty input")

        try:
            treated_df = df[df[t_col] == 1]
            control_df = df[df[t_col] == 0]
        except Exception as e:
            raise RuntimeError(
                f"DRLearner: boolean split failed (df[df[treat]==v]): "
                f"{type(e).__name__}: {e}. RowFilter backend required."
            ) from e

        n_treated = int(treated_df.count())
        n_control = int(control_df.count())
        if n_treated < 2:
            raise ValueError(
                f"DRLearner: need >= 2 treated rows; got {n_treated}"
            )
        if n_control < 2:
            raise ValueError(
                f"DRLearner: need >= 2 control rows; got {n_control}"
            )

        bs = self._batch_size
        propensity = fit_logistic(
            df, cols, t_col, alpha=self._propensity_alpha,
            memory_guard=mg, batch_size=bs,
        )
        log_fit("dr_learner.propensity", state_bytes=_one_model_state_nbytes(propensity))

        mu1 = fit_logistic(
            treated_df, cols, y_col, alpha=self._outcome_alpha,
            memory_guard=mg, batch_size=bs,
        )
        log_fit("dr_learner.mu1", state_bytes=_one_model_state_nbytes(mu1))

        mu0 = fit_logistic(
            control_df, cols, y_col, alpha=self._outcome_alpha,
            memory_guard=mg, batch_size=bs,
        )
        log_fit("dr_learner.mu0", state_bytes=_one_model_state_nbytes(mu0))

        agg_bs = max(1, int(bs)) if bs is not None else 1000
        psi_sum = 0.0
        psi_sum_sq = 0.0
        n_seen = 0

        for b in df._iter_filtered_batches(batch_size=agg_bs):
            if mg is not None and hasattr(mg, "check_batch"):
                mg.check_batch(b, name="dr_learner.aggregate", extra_factor=3.0)
            X = _stack_X(b, cols)
            y = b.column(y_col).to_numpy(
                zero_copy_only=False
            ).astype(np.float64, copy=False)
            t = b.column(t_col).to_numpy(
                zero_copy_only=False
            ).astype(np.float64, copy=False)
            e = propensity.predict_proba(X)
            m1 = mu1.predict_proba(X)
            m0 = mu0.predict_proba(X)
            psi = dr_score(y, t, np.asarray(m0), np.asarray(m1), np.asarray(e))
            psi_sum += float(psi.sum())
            psi_sum_sq += float((psi * psi).sum())
            n_seen += b.num_rows

        if n_seen != n_total:
            raise RuntimeError(
                f"DRLearner: row count mismatch ({n_seen} != {n_total})"
            )

        ate = psi_sum / n_seen
        psi_var = max(0.0, psi_sum_sq / n_seen - ate * ate)
        ate_se = float(np.sqrt(psi_var / n_seen))

        self._propensity = propensity
        self._mu0 = mu0
        self._mu1 = mu1
        self._ate = float(ate)
        self._ate_se = float(ate_se)
        self._n_rows = int(n_seen)
        self._fitted_ = True

        log_fit("dr_learner", state_bytes=self.state_bytes())
        return self

    def predict(self, df):
        assert self._X_cols is not None and self._mu0 is not None and self._mu1 is not None
        self._ensure_ready_for("predict")
        assert self._X_cols is not None and self._mu0 is not None and self._mu1 is not None
        self._ensure_input_columns(
            self._X_cols, df._columns, operation="predict"
        )
        orig_schema = df._dataset.schema
        assert orig_schema is not None
        out_fields = [orig_schema.field(c) for c in df._columns]
        out_fields.append(pa.field(self._output_col, pa.float64(), nullable=True))
        out_schema = pa.schema(out_fields)

        cols = self._X_cols
        mu1 = self._mu1
        mu0 = self._mu0
        mg = getattr(df, "_memory_guard", None)

        def _iter_pred():
            for b in df._iter_filtered_batches(batch_size=self._batch_size):
                if mg is not None and hasattr(mg, "check_batch"):
                    mg.check_batch(b, name="dr_learner.predict", extra_factor=3.0)
                X = _stack_X(b, cols)
                cate_b = np.asarray(mu1.predict_proba(X)) - np.asarray(mu0.predict_proba(X))
                arrays = [b.column(c) for c in df._columns]
                arrays.append(pa.array(cate_b, type=pa.float64()))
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
        return int(estimate_card_state_bytes("fit_dr_learner", dc, d_override=d))

    def state_bytes(self) -> int:
        if not self._fitted_ or self._propensity is None:
            return 0
        return int(
            _one_model_state_nbytes(self._propensity)
            + _one_model_state_nbytes(self._mu0)  # type: ignore[arg-type]
            + _one_model_state_nbytes(self._mu1)  # type: ignore[arg-type]
            + 256
        )

    def to_dict(self) -> dict:
        return {
            "X_cols": self._X_cols,
            "treatment_col": self._treatment_col,
            "outcome_col": self._outcome_col,
            "propensity_alpha": self._propensity_alpha,
            "outcome_alpha": self._outcome_alpha,
            "batch_size": self._batch_size,
            "output_col": self._output_col,
            "ate": self._ate,
            "ate_se": self._ate_se,
            "n_rows": self._n_rows,
            "propensity": (
                _logistic_to_dict(self._propensity)
                if self._propensity is not None
                else None
            ),
            "mu0": (
                _logistic_to_dict(self._mu0)
                if self._mu0 is not None
                else None
            ),
            "mu1": (
                _logistic_to_dict(self._mu1)
                if self._mu1 is not None
                else None
            ),
            "fitted": bool(self._fitted_),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "DRLearner":
        obj = cls(
            X_cols=d.get("X_cols"),
            treatment_col=d.get("treatment_col", "treatment"),
            outcome_col=d.get("outcome_col"),
            propensity_alpha=d.get("propensity_alpha", 1.0),
            outcome_alpha=d.get("outcome_alpha", 1.0),
            batch_size=d.get("batch_size"),
            output_col=d.get("output_col", "cate_pred"),
        )
        if d.get("fitted") and d.get("propensity") is not None:
            obj._propensity = _logistic_from_dict(d["propensity"])
            obj._mu0 = _logistic_from_dict(d["mu0"])
            obj._mu1 = _logistic_from_dict(d["mu1"])
            obj._ate = float(d.get("ate", 0.0))
            obj._ate_se = float(d.get("ate_se", 0.0))
            obj._n_rows = int(d.get("n_rows", 0))
            obj._fitted_ = True
        return obj


def fit_dr_learner(
    df,
    X_cols: "str | Sequence[str]",
    treatment_col: str,
    outcome_col: str,
    *,
    propensity_alpha: float = 1.0,
    outcome_alpha: float = 1.0,
    memory_guard: Optional[MemoryGuard] = None,
    batch_size: "int | None" = None,
) -> DRLearnerModel:
    """Fit AIPW doubly-robust ATE. Compatibility wrapper around DRLearner step."""
    step = DRLearner(
        X_cols=X_cols,
        treatment_col=treatment_col,
        outcome_col=outcome_col,
        propensity_alpha=propensity_alpha,
        outcome_alpha=outcome_alpha,
        batch_size=batch_size,
    )
    step.fit(df, memory_guard=memory_guard)
    assert step.propensity_ is not None and step.mu0_ is not None and step.mu1_ is not None and step._X_cols is not None
    return DRLearnerModel(
        propensity_=step.propensity_,
        mu0_=step.mu0_,
        mu1_=step.mu1_,
        ate_=step.ate_,
        ate_se_=step.ate_se_,
        n_rows_=step.n_rows_,
        feature_names_=list(step._X_cols),
        treatment_col_=treatment_col,
        outcome_col_=outcome_col,
        propensity_alpha_=float(propensity_alpha),
        outcome_alpha_=float(outcome_alpha),
    )


def _register_dr_learner():
    """Register DRLearner with Pipeline step registry."""
    try:
        from cadw.pipeline import register_step_type
    except Exception:
        return
    try:
        register_step_type(DRLearner.__name__, DRLearner)
    except Exception:
        pass


_register_dr_learner()
