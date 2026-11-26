"""Linear quantile regression via SGD on pinball loss.

Reference: Koenker & Bassett 1978 (Regression Quantiles, Econometrica).

For q ∈ (0, 1), the q-quantile of y given X is linear:
    Q_y(q | x) = x·coef + intercept
Minimizes E[L_q(y - pred)] where L_q(r) = max(q*r, (q-1)*r) is pinball.

Fit: mini-batch SGD on pinball loss. State O(d), fit peak O(batch*d).
  - Batch gradient: coef -= lr * (X.T @ subgrad) / batch_n
  - subgrad = -pinball_grad(y, pred, q)  (negative of GBDT residual target)

OOC: state = coef_(d) + intercept_(1) + 256B header = O(d).
Fit peak = O(batch * d); never materializes full X or y (streams via
_iter_filtered_batches). n-scalable.

Not the same as sklearn.linear_model.QuantileRegressor (LP-based exact
solver); our version is SGD approximate — same asymptotic target, faster
fit, converges with tolerance. Documented in YAML measurement.note.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np
import pyarrow as pa

from cadw.core.memory_guard import MemoryGuard
from cadw.dataset import Dataset
from cadw.ml._gbdt_common import pinball_loss, pinball_grad
from cadw.ml._logging import log_fit
from cadw.ops.batch import batch_to_float64_matrix as _stack_X
from cadw.steps.base import Model


@dataclass
class QuantileLinearModel:
    """Linear quantile regression model (SGD-fit).

    State: coef_(d) + intercept_(1) + 256B header. O(d).
    """
    coef_: np.ndarray
    intercept_: float
    feature_names_: list[str]
    target_col_: str
    quantile_: float
    n_rows_: int
    n_epochs_: int
    lr_: float
    seed_: int
    final_loss_: float
    converged_: bool = True

    def state_nbytes(self) -> int:
        """State = coef_(d)*f64 + intercept_*f64 + 256B header."""
        return int(self.coef_.nbytes + 8 + 256)

    def predict(self, df, *, memory_guard: Optional[MemoryGuard] = None):
        """Predict q-quantile of target. Returns CadwDataFrame with
        column `target_col_q{q}` (e.g., 'y_q0.5')."""
        from cadw import CadwDataFrame
        mg = memory_guard or df._memory_guard
        for c in self.feature_names_:
            if c not in df._columns:
                raise KeyError(f"predict: column {c!r} not in df")
        cols = {}
        n_total = int(df.count())
        if mg is not None and hasattr(mg, "check_state"):
            mg.check_state(n_total * 8 + 256,
                           name="quantile_linear.predict_output")
        out = np.empty(n_total, dtype=np.float64)
        off = 0
        for b in df._iter_filtered_batches():
            if mg is not None and hasattr(mg, "check_batch"):
                mg.check_batch(b, name="quantile_linear.predict",
                               extra_factor=2.0)
            X = _stack_X(b, self.feature_names_)
            pred = X @ self.coef_ + self.intercept_
            out[off:off + b.num_rows] = pred
            off += b.num_rows
        if off != n_total:
            out = out[:off]
        colname = f"{self.target_col_}_q{self.quantile_:g}"
        cols[colname] = pa.array(out, type=pa.float64())
        return CadwDataFrame.from_table(
            pa.table(cols), memory_guard=mg)

    def to_dict(self) -> dict:
        return {
            "coef_": self.coef_.tolist(),
            "intercept_": float(self.intercept_),
            "feature_names_": list(self.feature_names_),
            "target_col_": self.target_col_,
            "quantile_": float(self.quantile_),
            "n_rows_": int(self.n_rows_),
            "n_epochs_": int(self.n_epochs_),
            "lr_": float(self.lr_),
            "seed_": int(self.seed_),
            "final_loss_": float(self.final_loss_),
            "converged_": bool(self.converged_),
        }

def fit_linear_quantile(
    df,
    X_cols: "str | Sequence[str]",
    y_col: str,
    *,
    quantile: float = 0.5,
    n_epochs: int = 30,
    lr: float = 0.01,
    seed: int = 0,
    memory_guard: Optional[MemoryGuard] = None,
    batch_size: "int | None" = None,
) -> QuantileLinearModel:
    """Fit linear quantile regression via mini-batch SGD on pinball loss.

    State: O(d). Fit peak: O(batch * d).
    """
    if isinstance(X_cols, str):
        X_cols = [X_cols]
    else:
        X_cols = list(X_cols)
    if not X_cols:
        raise ValueError("fit_linear_quantile: X_cols must be non-empty")
    if y_col in X_cols:
        raise ValueError(
            f"fit_linear_quantile: target {y_col!r} must not be in X_cols")
    if not (0.0 < quantile < 1.0):
        raise ValueError(
            f"fit_linear_quantile: quantile must be in (0, 1); got {quantile}")
    if n_epochs < 1:
        raise ValueError(
            f"fit_linear_quantile: n_epochs must be >= 1; got {n_epochs}")
    if lr <= 0:
        raise ValueError(
            f"fit_linear_quantile: lr must be > 0; got {lr}")

    for c in X_cols:
        if c not in df.columns:
            raise KeyError(f"fit_linear_quantile: column {c!r} not in df")
    if y_col not in df.columns:
        raise KeyError(f"fit_linear_quantile: target {y_col!r} not in df")

    schema = df._dataset.schema
    assert schema is not None
    for c in X_cols + [y_col]:
        t = schema.field(c).type
        if not (pa.types.is_integer(t) or pa.types.is_floating(t)):
            raise TypeError(
                f"fit_linear_quantile: column {c!r} has type {t}; "
                f"numeric required")

    mg = memory_guard or df._memory_guard
    d = len(X_cols)

    if batch_size is None:
        if mg is not None:
            _row_size = mg.estimate_row_size_from_schema(schema)
            batch_size = mg.get_batch_rows(
                row_size_bytes=_row_size,
                expansion_factor=3.0,
                state_bytes=d * 8 + 8,
            )
        else:
            batch_size = 1000

    # State: O(d). Guard before alloc.
    from cadw.core.yaml_formula_model import estimate_card_state_bytes
    if mg is not None and hasattr(mg, "check_state"):
        mg.check_state(
            estimate_card_state_bytes("fit_linear_quantile", df, d_override=d),
            name="linear_quantile.state",
        )
    coef = np.zeros(d, dtype=np.float64)
    intercept = 0.0
    n_seen = 0
    final_loss = float("nan")

    for epoch in range(int(n_epochs)):
        epoch_loss = 0.0
        epoch_n = 0
        for b in df._iter_filtered_batches(batch_size=batch_size):
            if mg is not None and hasattr(mg, "check_batch"):
                mg.check_batch(b, name="linear_quantile.batch", extra_factor=3.0)
            X = _stack_X(b, X_cols)
            y = b.column(y_col).to_numpy(zero_copy_only=False).astype(
                np.float64, copy=False)
            b_n = len(X)
            if b_n == 0:
                continue
            pred = X @ coef + intercept
            subgrad = -pinball_grad(y, pred, quantile)
            coef -= lr * (X.T @ subgrad) / b_n
            intercept -= lr * float(subgrad.mean())
            epoch_loss += float(pinball_loss(y, pred, quantile).sum())
            epoch_n += b_n
        n_seen = epoch_n
        final_loss = epoch_loss / max(epoch_n, 1)
        log_fit("linear_quantile", iter_i=epoch + 1,
                iter_n=int(n_epochs), loss=final_loss,
                state_bytes=int(d * 8 + 8 + 256))

    model = QuantileLinearModel(
        coef_=coef,
        intercept_=float(intercept),
        feature_names_=list(X_cols),
        target_col_=y_col,
        quantile_=float(quantile),
        n_rows_=int(n_seen),
        n_epochs_=int(n_epochs),
        lr_=float(lr),
        seed_=int(seed),
        final_loss_=float(final_loss),
        converged_=True,
    )
    log_fit("linear_quantile", state_bytes=model.state_nbytes())
    return model

class QuantileRegressor(Model):
    """Linear quantile regression step via mini-batch SGD on pinball loss (Koenker & Bassett 1978; Pattern A — inline).

    - fit(df, target=None) -> self: minimizes pinball loss E[L_q(y - x·coef - intercept)]
      over mini-batches (`O(d)` state: `coef_`, `intercept_`).
    - predict(df) -> CadwDataFrame: streams batches out-of-core and appends
      predicted q-quantile `{output_col}` (`float64`, default `"{y_col}_q{quantile:g}"`).
    - to_dict() / from_dict(d) — JSON-compatible state serialization.
    """
    is_barrier = True
    cadw_function = "fit_linear_quantile"

    __slots__ = (
        "_X_cols",
        "_y_col",
        "_quantile",
        "_n_epochs",
        "_lr",
        "_seed",
        "_batch_size",
        "_output_col",
        "_coef",
        "_intercept",
        "_n_rows",
        "_final_loss",
    )

    def __init__(
        self,
        X_cols: Optional[Sequence[str] | str] = None,
        y_col: Optional[str] = None,
        *,
        quantile: float = 0.5,
        n_epochs: int = 30,
        lr: float = 0.01,
        seed: int = 0,
        batch_size: Optional[int] = None,
        output_col: Optional[str] = None,
    ) -> None:
        if not (0.0 < float(quantile) < 1.0):
            raise ValueError(
                f"QuantileRegressor: quantile must be in (0, 1); got {quantile}"
            )
        if int(n_epochs) < 1:
            raise ValueError(
                f"QuantileRegressor: n_epochs must be >= 1; got {n_epochs}"
            )
        if float(lr) <= 0.0:
            raise ValueError(f"QuantileRegressor: lr must be > 0; got {lr}")

        if isinstance(X_cols, str):
            self._X_cols: Optional[list[str]] = [X_cols]
        elif X_cols is not None:
            self._X_cols = list(X_cols)
        else:
            self._X_cols = None

        self._y_col: Optional[str] = str(y_col) if y_col is not None else None
        self._quantile = float(quantile)
        self._n_epochs = int(n_epochs)
        self._lr = float(lr)
        self._seed = int(seed)
        self._batch_size = batch_size
        self._output_col: Optional[str] = (
            str(output_col) if output_col is not None else None
        )

        self._coef: Optional[np.ndarray] = None
        self._intercept: float = 0.0
        self._n_rows: int = 0
        self._final_loss: float = float("nan")

    @property
    def coef_(self) -> Optional[np.ndarray]:
        return self._coef

    @property
    def intercept_(self) -> float:
        return self._intercept

    def _resolve_cols(self, df, target=None) -> tuple[list[str], str]:
        y_c = self._y_col if self._y_col is not None else target
        if y_c is None:
            raise ValueError("QuantileRegressor: y_col (or target) is required")
        if self._X_cols is not None:
            cols = list(self._X_cols)
        else:
            orig_schema = df._dataset.schema
            assert orig_schema is not None
            cols = []
            for c in df._columns:
                if c == y_c:
                    continue
                t = orig_schema.field(c).type
                if pa.types.is_integer(t) or pa.types.is_floating(t):
                    cols.append(c)
        if not cols:
            raise ValueError("QuantileRegressor: X_cols must be non-empty")
        return cols, str(y_c)

    def fit(self, df, target=None, *, memory_guard: Optional[MemoryGuard] = None):
        cols, y_c = self._resolve_cols(df, target=target)
        self._X_cols = cols
        self._y_col = y_c
        if self._output_col is None:
            self._output_col = f"{y_c}_q{self._quantile:g}"
        mg = memory_guard if memory_guard is not None else getattr(df, "_memory_guard", None)

        model = fit_linear_quantile(
            df,
            cols,
            y_c,
            quantile=self._quantile,
            n_epochs=self._n_epochs,
            lr=self._lr,
            seed=self._seed,
            memory_guard=mg,
            batch_size=self._batch_size,
        )
        self._coef = np.asarray(model.coef_, dtype=np.float64).copy()
        self._intercept = float(model.intercept_)
        self._n_rows = int(model.n_rows_)
        self._final_loss = float(model.final_loss_)
        self._fitted_ = True
        return self

    def predict_numpy(self, X: np.ndarray) -> np.ndarray:
        self._ensure_ready_for("predict_numpy")
        assert self._coef is not None
        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        return np.asarray(arr @ self._coef + self._intercept, dtype=np.float64)

    def predict(self, df):
        self._ensure_ready_for("predict")
        assert self._X_cols is not None and self._coef is not None
        self._ensure_input_columns(self._X_cols, df._columns, operation="predict")

        out_col = self._output_col or f"{self._y_col or 'y'}_q{self._quantile:g}"
        orig_schema = df._dataset.schema
        assert orig_schema is not None
        out_fields = [orig_schema.field(c) for c in df._columns]
        out_fields.append(pa.field(out_col, pa.float64(), nullable=True))
        out_schema = pa.schema(out_fields)

        cols = self._X_cols
        coef = self._coef
        intercept = self._intercept
        mg = getattr(df, "_memory_guard", None)

        def _iter_pred():
            for b in df._iter_filtered_batches(batch_size=self._batch_size):
                if mg is not None and hasattr(mg, "check_batch"):
                    mg.check_batch(b, name="quantile_linear.predict", extra_factor=2.0)
                pred_b = np.asarray(
                    _stack_X(b, cols) @ coef + intercept, dtype=np.float64
                )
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

        d = len(self._X_cols) if self._X_cols is not None else max(1, len(dc.schema) - 1)
        try:
            return int(
                estimate_card_state_bytes(
                    "fit_linear_quantile", dc, d_override=d
                )
            )
        except KeyError:
            return int(d * 8 + 8 + 256)

    def state_bytes(self) -> int:
        if not self._fitted_ or self._coef is None:
            return 0
        return int(self._coef.nbytes + 8 + 256)

    def to_dict(self) -> dict:
        return {
            "X_cols": self._X_cols,
            "y_col": self._y_col,
            "quantile": self._quantile,
            "n_epochs": self._n_epochs,
            "lr": self._lr,
            "seed": self._seed,
            "batch_size": self._batch_size,
            "output_col": self._output_col,
            "n_rows": self._n_rows,
            "final_loss": (
                None if np.isnan(self._final_loss) else float(self._final_loss)
            ),
            "coef": self._coef.tolist() if self._coef is not None else None,
            "intercept": float(self._intercept),
            "fitted": bool(self._fitted_),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "QuantileRegressor":
        obj = cls(
            X_cols=d.get("X_cols"),
            y_col=d.get("y_col"),
            quantile=d.get("quantile", 0.5),
            n_epochs=d.get("n_epochs", 30),
            lr=d.get("lr", 0.01),
            seed=d.get("seed", 0),
            batch_size=d.get("batch_size"),
            output_col=d.get("output_col"),
        )
        if d.get("fitted") and d.get("coef") is not None:
            obj._coef = np.asarray(d["coef"], dtype=np.float64)
            obj._intercept = float(d.get("intercept", 0.0))
            obj._n_rows = int(d.get("n_rows", 0))
            fl = d.get("final_loss")
            obj._final_loss = float(fl) if fl is not None else float("nan")
            obj._fitted_ = True
        return obj


def _register_quantile_linear():
    """Register QuantileRegressor with Pipeline step registry."""
    try:
        from cadw.pipeline import register_step_type
    except Exception:
        return
    try:
        register_step_type(QuantileRegressor.__name__, QuantileRegressor)
    except Exception:
        pass


_register_quantile_linear()
