"""MiniRocket-style random convolution features (D.4.1, v0.9.37).

Reference: Dempster, Schmidt, Webb, *MINIROCKET: A Very Fast (Almost
Deterministic) Transform for Time Series Classification*, KDD 2021.
See DECISION_LOG for algorithm reference.

Design notes (deliberate, documented):
- Kernels are length 9 with weights in {-1, +1}; exactly three +1 weights
  are placed, one in each third of the kernel, drawn from a seeded RNG so
  the transform is deterministic across runs (paper: fixed kernel set).
- Dilation grows geometrically per dilation group; num_kernels kernels are
  spread over the dilation groups.
- Features are PPV (proportion of positive values) per kernel per series.
- Memory is O(max series length + num_kernels); series are processed one
  at a time and only the accumulated PPV sums are retained.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import pyarrow as pa

from cadw.core.memory_guard import MemoryGuard
from cadw.dataset import Dataset
from cadw.ml._logging import log_fit
from cadw.ts._series import iter_series as _iter_series
from cadw.steps.base import StatefulTransformer

KERNEL_LEN = 9


def make_kernels(num_kernels=84, seed=0, max_dilation=32):
    """Deterministic MiniRocket kernel set: (weights, dilation) pairs."""
    if num_kernels < 1:
        raise ValueError("make_kernels: num_kernels must be >= 1")
    if max_dilation < 1:
        raise ValueError("make_kernels: max_dilation must be >= 1")
    rng = np.random.RandomState(seed)
    dilations = []
    d = 1
    while len(dilations) < num_kernels:
        dilations.append(int(d))
        if d >= max_dilation:
            d = 1
        else:
            d = min(d * 2, max_dilation)
    kernels = []
    for d in dilations:
        w = -np.ones(KERNEL_LEN, dtype=np.float64)
        for third in range(3):
            pos = third * 3 + int(rng.randint(0, 3))
            w[pos] = 1.0
        kernels.append((w, int(d)))
    return kernels


def _ppv_series(x, weights, dilation):
    """PPV of the dilated convolution of one series with one kernel."""
    x = np.asarray(x, dtype=np.float64)
    n_out = x.size - (KERNEL_LEN - 1) * dilation
    if n_out <= 0:
        return 0.0
    acc = np.zeros(n_out, dtype=np.float64)
    for j in range(KERNEL_LEN):
        w = weights[j]
        if w == 0.0:
            continue
        acc += w * x[j * dilation: j * dilation + n_out]
    return float(np.mean(acc > 0.0))


class MiniRocketModel:
    """Fitted MiniRocket feature transform."""

    def __init__(self, kernels, value_col, id_col, params):
        self.kernels_ = list(kernels)
        self.value_col_ = value_col
        self.id_col_ = id_col
        self.params_ = dict(params)
        self.fitted_ = True

    def state_nbytes(self):
        return int(len(self.kernels_) * (KERNEL_LEN * 8 + 8) + 1024)

    def to_dict(self):
        return {
            "params": self.params_,
            "value_col": self.value_col_,
            "id_col": self.id_col_,
            "num_kernels": len(self.kernels_),
        }

    def transform(self, df, memory_guard=None) -> np.ndarray:
        """Return an (n_series, num_kernels) PPV feature matrix."""
        mg = memory_guard or df._memory_guard
        rows = []
        for _sid, series in _iter_series(
            df, self.value_col_, self.id_col_, mg, "minirocket.transform"
        ):
            feats = np.array(
                [_ppv_series(series, w, d) for (w, d) in self.kernels_],
                dtype=np.float64,
            )
            if mg is not None and hasattr(mg, "check_state"):
                mg.check_state(
                    (len(rows) + 1) * len(self.kernels_) * 8,
                    name="minirocket.features",
                )
            rows.append(feats)
        if not rows:
            return np.zeros((0, len(self.kernels_)), dtype=np.float64)
        return np.vstack(rows)


def fit_minirocket(
    df,
    value_col,
    *,
    id_col=None,
    num_kernels=84,
    seed=0,
    max_dilation=32,
    memory_guard: Optional[MemoryGuard] = None,
):
    """Fit (construct) the deterministic MiniRocket kernel set.

    The transform itself is deterministic given the kernel set, so fitting
    amounts to validating the input and building the kernels. Feature
    extraction streams one series at a time.
    """
    if value_col not in df._columns:
        raise KeyError(f"fit_minirocket: column {value_col!r} not in {df._columns}")
    if id_col is not None and id_col not in df._columns:
        raise KeyError(f"fit_minirocket: column {id_col!r} not in {df._columns}")
    mg = memory_guard or df._memory_guard
    est_bytes = int(num_kernels * (KERNEL_LEN * 8 + 8) + 1024)
    if mg is not None and hasattr(mg, "check_state"):
        mg.check_state(est_bytes, name="minirocket.model")
    kernels = make_kernels(
        num_kernels=num_kernels, seed=seed, max_dilation=max_dilation
    )
    model = MiniRocketModel(
        kernels,
        value_col,
        id_col,
        {
            "num_kernels": num_kernels,
            "seed": seed,
            "max_dilation": max_dilation,
        },
    )
    log_fit("minirocket", state_bytes=model.state_nbytes())
    return model

class MiniRocket(StatefulTransformer):
    """MiniRocket random convolutional time-series feature transformer step (Pattern A — inline).

    Dempster, Schmidt, Webb, KDD 2021.
    - fit(df, target=None) -> self: validates columns and generates deterministic
      length-9 dilated convolution kernels (`O(num_kernels)` state).
    - transform(df) -> CadwDataFrame: streams one series at a time out-of-core
      and emits PPV features `{output_prefix}_{0..K-1}` (`float64`), preserving
      `id_col` when specified.
    - to_dict() / from_dict(d) — JSON-compatible state serialization.
    """
    _layer = "intrinsic"
    cadw_function = "fit_minirocket"

    __slots__ = (
        "_value_col",
        "_id_col",
        "_num_kernels",
        "_seed",
        "_max_dilation",
        "_output_prefix",
        "_kernels",
    )

    def __init__(
        self,
        value_col: Optional[str] = None,
        *,
        id_col: Optional[str] = None,
        num_kernels: int = 84,
        seed: int = 0,
        max_dilation: int = 32,
        output_prefix: str = "minirocket",
    ) -> None:
        if int(num_kernels) < 1:
            raise ValueError("MiniRocket: num_kernels must be >= 1")
        if int(max_dilation) < 1:
            raise ValueError("MiniRocket: max_dilation must be >= 1")
        self._value_col: Optional[str] = str(value_col) if value_col is not None else None
        self._id_col: Optional[str] = str(id_col) if id_col is not None else None
        self._num_kernels = int(num_kernels)
        self._seed = int(seed)
        self._max_dilation = int(max_dilation)
        self._output_prefix = str(output_prefix)
        self._kernels: list[tuple[np.ndarray, int]] = []

    @property
    def kernels_(self) -> list[tuple[np.ndarray, int]]:
        return list(self._kernels)

    @property
    def num_kernels_(self) -> int:
        return len(self._kernels)

    def _resolve_value_col(self, df) -> str:
        if self._value_col is not None:
            col = self._value_col
        else:
            orig_schema = df._dataset.schema
            assert orig_schema is not None
            col = None
            for c in df._columns:
                if self._id_col is not None and c == self._id_col:
                    continue
                t = orig_schema.field(c).type
                if pa.types.is_integer(t) or pa.types.is_floating(t):
                    col = c
                    break
            if col is None:
                raise ValueError("MiniRocket: value_col is required")
        if col not in df._columns:
            raise KeyError(f"MiniRocket: column {col!r} not in {df._columns}")
        if self._id_col is not None and self._id_col not in df._columns:
            raise KeyError(f"MiniRocket: column {self._id_col!r} not in {df._columns}")
        return str(col)

    def fit(self, df, target=None, *, memory_guard: Optional[MemoryGuard] = None):
        col = self._resolve_value_col(df)
        self._value_col = col
        mg = memory_guard if memory_guard is not None else getattr(df, "_memory_guard", None)

        model = fit_minirocket(
            df,
            col,
            id_col=self._id_col,
            num_kernels=self._num_kernels,
            seed=self._seed,
            max_dilation=self._max_dilation,
            memory_guard=mg,
        )
        self._kernels = [(np.asarray(w, dtype=np.float64).copy(), int(d)) for w, d in model.kernels_]
        self._fitted_ = True
        return self

    def transform_numpy(self, series: np.ndarray) -> np.ndarray:
        self._ensure_ready_for("transform_numpy")
        arr = np.asarray(series, dtype=np.float64).ravel()
        return np.array(
            [_ppv_series(arr, w, d) for (w, d) in self._kernels],
            dtype=np.float64,
        )

    def transform(self, df):
        self._ensure_ready_for("transform")
        assert self._value_col is not None
        req_cols = [self._value_col] + ([self._id_col] if self._id_col is not None else [])
        self._ensure_input_columns(req_cols, df._columns, operation="transform")

        orig_schema = df._dataset.schema
        assert orig_schema is not None
        K = len(self._kernels)
        out_fields: list[pa.Field] = []
        if self._id_col is not None:
            out_fields.append(orig_schema.field(self._id_col))
        for j in range(K):
            out_fields.append(
                pa.field(f"{self._output_prefix}_{j}", pa.float64(), nullable=True)
            )
        out_schema = pa.schema(out_fields)

        val_col = self._value_col
        id_col = self._id_col
        kernels = self._kernels
        mg = getattr(df, "_memory_guard", None)
        if mg is None:
            mg = MemoryGuard(max_memory_mb=64)

        def _iter_pred():
            for sid, series in _iter_series(
                df, val_col, id_col, mg, "minirocket.transform"
            ):
                feats = np.array(
                    [_ppv_series(series, w, d) for (w, d) in kernels],
                    dtype=np.float64,
                )
                arrays: list[pa.Array] = []
                if id_col is not None:
                    arrays.append(
                        pa.array([sid], type=orig_schema.field(id_col).type)
                    )
                for j in range(K):
                    arrays.append(pa.array([float(feats[j])], type=pa.float64()))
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

        try:
            return int(
                estimate_card_state_bytes(
                    "fit_minirocket", dc, num_kernels=self._num_kernels
                )
            )
        except KeyError:
            return int(self._num_kernels * (KERNEL_LEN * 8 + 8) + 1024)

    def state_bytes(self) -> int:
        if not self._fitted_ or not self._kernels:
            return 0
        return int(len(self._kernels) * (KERNEL_LEN * 8 + 8) + 1024)

    def to_dict(self) -> dict:
        return {
            "value_col": self._value_col,
            "id_col": self._id_col,
            "num_kernels": self._num_kernels,
            "seed": self._seed,
            "max_dilation": self._max_dilation,
            "output_prefix": self._output_prefix,
            "kernels": [[w.tolist(), int(d)] for w, d in self._kernels],
            "fitted": bool(self._fitted_),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "MiniRocket":
        obj = cls(
            value_col=d.get("value_col"),
            id_col=d.get("id_col"),
            num_kernels=d.get("num_kernels", 84),
            seed=d.get("seed", 0),
            max_dilation=d.get("max_dilation", 32),
            output_prefix=d.get("output_prefix", "minirocket"),
        )
        if d.get("fitted") and d.get("kernels") is not None:
            obj._kernels = [
                (np.asarray(w, dtype=np.float64), int(dil))
                for w, dil in d["kernels"]
            ]
            obj._fitted_ = True
        return obj


def _register_minirocket():
    """Register MiniRocket with Pipeline step registry."""
    try:
        from cadw.pipeline import register_step_type
    except Exception:
        return
    try:
        register_step_type(MiniRocket.__name__, MiniRocket)
    except Exception:
        pass


_register_minirocket()
