"""Pipeline step ABCs (v0.9.256, DEC-ARCH-03: flat hierarchy).

Single contract: Step(Fittable, ABC). No mixins, no double inheritance.
Serialization + planning hooks live in Step itself.
"""
from __future__ import annotations
import inspect
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Optional

from cadw.core.fittable import Fittable

if TYPE_CHECKING:
    from cadw.dataframe import CadwDataFrame
    from cadw.core.models import DataChars


class Step(Fittable, ABC):
    is_barrier: bool = True
    cadw_function: Optional[str] = None


    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        import functools, time
        from cadw.core.run_log import RunLog, StepLogEntry

        for phase in ("fit", "transform", "predict"):
            orig = cls.__dict__.get(phase)
            if orig is None or not callable(orig) or getattr(orig, "_cadw_logged", False):
                continue

            @functools.wraps(orig)
            def _wrapped(self, *args, _orig=orig, _phase=phase, **kw):
                t0 = time.perf_counter()
                res = _orig(self, *args, **kw)
                dt_ms = (time.perf_counter() - t0) * 1000.0
                rl = getattr(self, "run_log_", None)
                if rl is None:
                    rl = RunLog(estimator_name=type(self).__name__)
                    self.run_log_ = rl
                df_in = args[0] if args else None
                rows_in = getattr(df_in, "_cached_count", None)
                rows_out = getattr(res, "_cached_count", None) if _phase in ("transform", "predict") else None
                try:
                    sb = int(self.state_bytes())
                except Exception:
                    sb = 0
                rl.record_step(StepLogEntry(
                    step_name=type(self).__name__,
                    step_type=type(self).__name__,
                    phase=_phase,
                    elapsed_ms=round(dt_ms, 3),
                    state_bytes=sb,
                    rows_in=rows_in,
                    rows_out=rows_out,
                ))
                if _phase == "fit" and df_in is not None:
                    try:
                        df_in._last_run_log = rl
                        df_in._last_model = self
                    except Exception:
                        pass
                if _phase in ("transform", "predict") and res is not None:
                    try:
                        res._last_run_log = rl
                        res._last_model = self
                    except Exception:
                        pass
                return res

            _wrapped._cadw_logged = True  # type: ignore[attr-defined]
            setattr(cls, phase, _wrapped)

    # ---- serialization (was StepMixin) ----
    def _get_params(self) -> dict:
        sig = inspect.signature(type(self).__init__)
        out: dict = {}
        for name, p in sig.parameters.items():
            if name == "self":
                continue
            if p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD):
                continue
            if hasattr(self, name):
                out[name] = getattr(self, name)
            elif hasattr(self, f"_{name}"):
                out[name] = getattr(self, f"_{name}")
        return out

    def _get_state(self) -> dict:
        return {}

    def _set_state(self, state: dict) -> None:
        pass

    def to_dict(self) -> dict:
        return {
            "type": type(self).__name__,
            "params": self._get_params(),
            "state": self._get_state(),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Step":
        obj = cls(**d.get("params", {}))
        st = d.get("state") or {}
        if st:
            obj._set_state(st)
        return obj

    def estimate_state_bytes(self, dc: "DataChars") -> int:
        return self.state_bytes()


class Transformer(Step):
    is_barrier = False

    @abstractmethod
    def transform(self, df: "CadwDataFrame") -> "CadwDataFrame": ...

    def fit_transform(self, df, target=None):
        self.fit(df, target=target)
        return self.transform(df)

    def output_schema(self, input_schema):
        return input_schema


class Model(Step):
    is_barrier = True

    @abstractmethod
    def predict(self, df: "CadwDataFrame") -> "CadwDataFrame": ...


class StatefulTransformer(Transformer):
    """Marker: fit stores state; transform reads it."""


class StatelessTransformer(Transformer):
    """Marker: fit is no-op."""
    def fit(self, df, target=None):
        return self
