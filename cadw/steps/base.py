"""Pipeline step ABCs (v1.1: Core + StepMixin composition).

Names Step / Transformer / Model preserved for backward compat.
Standalone use: inherit directly from cadw.core.fittable classes.
"""
from __future__ import annotations
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Optional

from cadw.core.fittable import (
    Fittable,
    Transformer as _CoreTransformer,
    Predictor as _CorePredictor,
    StatefulTransformer as _CoreStatefulTransformer,
    StatelessTransformer as _CoreStatelessTransformer,
)
from cadw.core.mixins import StepMixin

if TYPE_CHECKING:
    from cadw.dataframe import CadwDataFrame


class Step(StepMixin, Fittable, ABC):
    is_barrier: bool = True
    cadw_function: Optional[str] = None


class Transformer(Step, _CoreTransformer):
    is_barrier: bool = False


class Model(Step, _CorePredictor):
    is_barrier: bool = True


class StatefulTransformer(Transformer, _CoreStatefulTransformer):
    """Step-compatible stateful transformer (fit stores state)."""
    __slots__ = ()


class StatelessTransformer(Transformer, _CoreStatelessTransformer):
    """Step-compatible stateless transformer (fit is no-op)."""
    __slots__ = ()
