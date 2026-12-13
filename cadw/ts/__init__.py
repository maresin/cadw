"""CADW time-series toolkit.

See README.md Time series section and DECISIONS.md for design notes.
"""
from cadw.prep.ts_features import (
    calendar_features,
    cyclical_features,
    diff_features,
    fourier_features,
    holiday_features,
    lag_features,
    lead_features,
    make_features,
)
from .auto_ets import AutoETSForecaster
from .auto_theta import AutoThetaForecaster
from .backtest import backtest_forecaster
from .bvar import BVARModel
from .cadwboost_forecaster import CADWBoostForecaster
from .chronos import Chronos2Small, ChronosBoltMini, ChronosBoltTiny, ChronosForecaster
from .croston import CrostonForecaster
from .gp_forecaster import GaussianProcessForecaster
from .hive_cote import HIVECOTEClassifier
from .ts_classifier import CADWBoostTSClassifier, GBDTTSClassifier
from .ensemble import EnsembleForecaster
from .ets import ETSForecaster
from .forecaster_base import ForecasterBase, get_forecaster
from .gbdt_forecaster import GBDTForecaster
from .meta_forecasters import AutoForecastPipeline, TransformedTargetForecaster
from .naive import NaiveForecaster
from .otm import OTMThetaForecaster
from .rolling_stats import rolling_crosscorr, rolling_stats
from .sarima import SARIMAForecaster
from .target_transforms import (
    AutoStationarizer,
    BaseTransformer,
    Differencer,
    MSTLTransformer,
    STLTransformer,
)
from .theta import ThetaForecaster
from .thf import TemporalHierarchy
from .var import VARModel
from .vecm import VECMModel

__all__ = [
    # features (re-exported from cadw.prep.ts_features)
    "calendar_features",
    "cyclical_features",
    "diff_features",
    "fourier_features",
    "holiday_features",
    "lag_features",
    "lead_features",
    "make_features",
    # window stats
    "rolling_crosscorr",
    "rolling_stats",
    # base & registry
    "ForecasterBase",
    "get_forecaster",
    # forecasters
    "AutoETSForecaster",
    "AutoForecastPipeline",
    "AutoThetaForecaster",
    "BVARModel",
    "CADWBoostForecaster",
    "ChronosForecaster",
    "ChronosBoltTiny",
    "ChronosBoltMini",
    "Chronos2Small",
    "CrostonForecaster",
    "GaussianProcessForecaster",
    "HIVECOTEClassifier",
    "CADWBoostTSClassifier",
    "GBDTTSClassifier",
    "ETSForecaster",
    "EnsembleForecaster",
    "GBDTForecaster",
    "NaiveForecaster",
    "OTMThetaForecaster",
    "SARIMAForecaster",
    "TemporalHierarchy",
    "ThetaForecaster",
    "TransformedTargetForecaster",
    "VARModel",
    "VECMModel",
    # target transforms
    "AutoStationarizer",
    "BaseTransformer",
    "Differencer",
    "MSTLTransformer",
    "STLTransformer",
    # backtesting
    "backtest_forecaster",
]
