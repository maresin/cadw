"""CADWBoost — full gradient booster prototype."""
from typing import TYPE_CHECKING
from .model import CADWBoost, CADWBoostClassifier, CADWBoostRegressor

if TYPE_CHECKING:
    from cadw.ts.cadwboost_forecaster import CADWBoostForecaster, fit_forecaster
from .multiclass import CADWBoostMulticlass, fit_gbdt_multiclass
from .ngboost import CADWBoostNGBoost

__all__ = [
    "CADWBoost", "CADWBoostClassifier", "CADWBoostRegressor", "CADWBoostMulticlass", "fit_gbdt_multiclass",
    "CADWBoostForecaster", "fit_forecaster", "CADWBoostNGBoost",
]
__version__ = "0.1.0-dev"

def __getattr__(name: str):
    if name in ('CADWBoostForecaster', 'fit_forecaster'):
        from cadw.ts.cadwboost_forecaster import CADWBoostForecaster, fit_forecaster
        return CADWBoostForecaster if name == 'CADWBoostForecaster' else fit_forecaster
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')
