"""Flat public module for CADWBoost models (engine in cadw.ml._cadwboost)."""
from __future__ import annotations

from typing import TYPE_CHECKING

from cadw.ml._cadwboost.model import (
    CADWBoost,
    CADWBoostClassifier,
    CADWBoostRegressor,
)
from cadw.ml._cadwboost.multiclass import (
    CADWBoostMulticlass,
    fit_gbdt_multiclass,
)
from cadw.ml._cadwboost.ngboost import CADWBoostNGBoost

if TYPE_CHECKING:
    from cadw.ts.cadwboost_forecaster import CADWBoostForecaster, fit_forecaster

__all__ = [
    "CADWBoost",
    "CADWBoostClassifier",
    "CADWBoostRegressor",
    "CADWBoostMulticlass",
    "fit_gbdt_multiclass",
    "CADWBoostForecaster",
    "fit_forecaster",
    "CADWBoostNGBoost",
]


def __getattr__(name: str):
    if name in ("CADWBoostForecaster", "fit_forecaster"):
        from cadw.ts.cadwboost_forecaster import CADWBoostForecaster, fit_forecaster
        return CADWBoostForecaster if name == "CADWBoostForecaster" else fit_forecaster
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
