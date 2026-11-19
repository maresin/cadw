"""Step contract: serialization + planning hints. Pipeline-agnostic."""
from __future__ import annotations
import inspect
from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from cadw.core.models import DataChars


class StepMixin:
    __slots__ = ()

    is_barrier: bool = True
    cadw_function: Optional[str] = None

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
    def from_dict(cls, d: dict) -> "StepMixin":
        obj = cls(**d.get("params", {}))
        st = d.get("state") or {}
        if st:
            obj._set_state(st)
        return obj

    def estimate_state_bytes(self, dc: "DataChars") -> int:
        return self.state_bytes()


class StreamableMixin(StepMixin):
    __slots__ = ()
    is_barrier: bool = False
