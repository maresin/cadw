"""CompositeStep (moved from cadw/pipeline.py v1.0.0)."""
from __future__ import annotations
from typing import Optional

from cadw.core.models import DataChars


class CompositeStep:
    """v0.9.236: composite of child steps (sequential fit, chained transform).

    Behaves like flat pipeline equivalent: fit all children on input df,
    transform chains through children. Scan/write counts equal flat.

    is_barrier = True if any child barrier; else False (fold candidate,
    v0.9.237 streaming will use transform_batch for actual fold).
    """
    cadw_function = None

    def __init__(self, steps: list) -> None:
        if not steps:
            raise ValueError("CompositeStep: empty steps")
        self._steps = list(steps)
        # any child barrier -> barrier
        def _barrier(s) -> bool:
            v = getattr(s, "is_barrier", True)
            return bool(v()) if callable(v) else bool(v)
        self.is_barrier = any(_barrier(s) for s in self._steps)
        # v0.9.237b: streamable if all children streamable
        self._streamable = all(
            hasattr(s, "fit_iter")
            and hasattr(s, "transform_batch")
            and hasattr(s, "output_schema")
            for s in self._steps)

    def fit(self, df, target=None):
        for s in self._steps:
            is_pred = (hasattr(s, "predict")
                       and not hasattr(s, "transform"))
            s.fit(df, target=target if is_pred else None)
        return self

    def transform(self, df):
        current = df
        for s in self._steps:
            if not hasattr(s, "transform"):
                raise RuntimeError(
                    f"CompositeStep.transform: "
                    f"{type(s).__name__} has no transform")
            current = s.transform(current)
        return current

    # v0.9.237b: streaming API (delegates to children; only if all streamable)
    def fit_iter(self, batch_factory, template_df):
        if not self._streamable:
            raise NotImplementedError(
                "CompositeStep.fit_iter: not all children streamable")
        cur = batch_factory
        for s in self._steps:
            s.fit_iter(cur, template_df)
            prev = cur
            fn = s.transform_batch
            cur = (lambda pf=prev, f=fn: (f(b) for b in pf()))
        return self

    def transform_batch(self, batch):
        if not self._streamable:
            raise NotImplementedError(
                "CompositeStep.transform_batch: not all children streamable")
        for s in self._steps:
            batch = s.transform_batch(batch)
        return batch

    def output_schema(self, input_schema):
        if not self._streamable:
            raise NotImplementedError(
                "CompositeStep.output_schema: not all children streamable")
        schema = input_schema
        for s in self._steps:
            schema = s.output_schema(schema)
        return schema

    def estimate_state_bytes(self, dc):
        return sum(s.estimate_state_bytes(dc) for s in self._steps)

    def state_bytes(self):
        return sum(
            s.state_bytes() if hasattr(s, "state_bytes") else 0
            for s in self._steps)

    def to_dict(self):
        """Serialize to Pipeline-compatible format.

        Returns dict with "params" (not "type" — Pipeline.to_json adds
        type from __serialization_name__). Children serialized via their
        own to_dict() (Step format). "state" omitted → no state file.
        """
        children = []
        for s in self._steps:
            if not hasattr(s, "to_dict") or not callable(s.to_dict):
                raise NotImplementedError(
                    f"CompositeStep.to_dict: child "
                    f"{type(s).__name__} does not implement to_dict()")
            children.append(s.to_dict())
        return {"params": {"steps": children}}

    @classmethod
    def from_dict(cls, d):
        """Reconstruct CompositeStep from Pipeline-loaded dict.

        Accepts both {"params": {"steps": [...]}} (from Pipeline.from_json)
        and {"steps": [...]} (direct call). Children deserialized via
        _STEP_REGISTRY (register_step_type).
        """
        from cadw.pipeline import _STEP_REGISTRY
        inner = d.get("params", d) if isinstance(d, dict) else {}
        entries = inner.get("steps", [])
        steps = []
        for entry in entries:
            if not isinstance(entry, dict):
                raise TypeError(
                    f"CompositeStep.from_dict: child entry must be dict; "
                    f"got {type(entry).__name__}")
            type_name = entry.get("type")
            if type_name not in _STEP_REGISTRY:
                raise NotImplementedError(
                    f"CompositeStep.from_dict: unknown child type "
                    f"{type_name!r}. Register via register_step_type or "
                    f"use a built-in: {sorted(_STEP_REGISTRY)}")
            step_cls = _STEP_REGISTRY[type_name]
            steps.append(step_cls.from_dict(entry))
        return cls(steps)
