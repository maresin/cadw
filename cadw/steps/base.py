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
