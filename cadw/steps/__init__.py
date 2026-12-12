"""Pipeline steps: base classes + concrete infra + FrameMethod."""
from .base import Step, Transformer, Model
from .frame_method import FrameMethod
from .composite import CompositeStep
from .column import ColumnTransformer

from cadw.pipeline import _STEP_REGISTRY

_STEP_REGISTRY["CompositeStep"] = CompositeStep
setattr(CompositeStep, "__serialization_name__", "CompositeStep")
_STEP_REGISTRY["ColumnTransformer"] = ColumnTransformer
setattr(ColumnTransformer, "__serialization_name__", "ColumnTransformer")
_STEP_REGISTRY["FrameMethod"] = FrameMethod
setattr(FrameMethod, "__serialization_name__", "FrameMethod")

# v1.1: predictors/transformers defined in cadw.ml — single registration
# point for from_json. Import here (not in cadw.ml) to avoid cycle:
# cadw.pipeline -> cadw.steps -> cadw.ml -> cadw.steps.base (submodule).
from cadw.ml.linear import LinearRegressor  # noqa: E402
from cadw.ml.pca import PCAProjector  # noqa: E402
from cadw.prep.one_hot_encoder import OneHotEncoder  # noqa: E402
from cadw.prep.simple_imputer import SimpleImputer  # noqa: E402

_STEP_REGISTRY["LinearRegressor"] = LinearRegressor
setattr(LinearRegressor, "__serialization_name__", "LinearRegressor")
_STEP_REGISTRY["PCAProjector"] = PCAProjector
setattr(PCAProjector, "__serialization_name__", "PCAProjector")
_STEP_REGISTRY["OneHotEncoder"] = OneHotEncoder
setattr(OneHotEncoder, "__serialization_name__", "OneHotEncoder")
_STEP_REGISTRY["SimpleImputer"] = SimpleImputer
setattr(SimpleImputer, "__serialization_name__", "SimpleImputer")

__all__ = [
    "Step", "Transformer", "Model",
    "FrameMethod", "CompositeStep", "ColumnTransformer",
]
from cadw.ml.anomaly_ensemble import AnomalyEnsemble  # noqa: F401
from cadw.ml.consensus_clustering import ConsensusClustering  # noqa: F401
from cadw.ml.rank_ensemble import RankBlendEnsemble  # noqa: F401
from cadw.ml.survival_ensemble import SurvivalEnsemble  # noqa: F401
from cadw.ml.uplift_ensemble import UpliftEnsemble  # noqa: F401
from cadw.ml.offline_rl import ConservativeQIteration, FittedQIteration, QEnsemblePolicy  # noqa: F401
from cadw.ml.conformal import SplitConformal  # noqa: F401
