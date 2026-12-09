"""CADW ML layer (v0.7.6)."""
from .linear import (
    XTXOp, LinearModel, fit_linear,
    fit_lasso, fit_elasticnet, LinearRegressor,
)
from .pca import PCAProjector
from cadw.prep.one_hot_encoder import OneHotEncoder
from .quantile_linear import (
    QuantileLinearModel, fit_linear_quantile,
)
from .knn_multilabel import (
    MLkNNModel, fit_knn_multilabel,
)
from .pairwise_logistic import (
    PairwiseLogisticModel, fit_pairwise_logistic,
)
from .listnet import (
    ListNetModel, fit_listnet,
)
from .dr_learner import (
    DRLearnerModel, fit_dr_learner,
)
from .ordered_probit import (
    OrderedProbitModel, fit_ordered_probit,
)
from .logistic import LogisticGradOp, LogisticModel, fit_logistic
from .kmeans import KMeansStepOp, KMeansModel, fit_kmeans
from .pca import PCA, fit_pca
from .gbdt import (
    GBDTRegressor, fit_gbdt_regressor,
    GBDTClassifier, fit_gbdt_classifier,
    GBDTMulticlassClassifier, fit_gbdt_multiclass,
)
from .gmm import GMMModel, fit_gmm
from cadw.prep.importance import permutation_importance
from .iforest import IsolationForestModel, fit_isolation_forest
from .lof import LOFResult, fit_lof
from .kernel_pca import (KernelPCAResult, fit_kernel_pca)
from .nystroem import (NystroemResult, fit_nystroem_kernel_map)
from .spectral_clustering import (SpectralClusteringResult, fit_spectral_clustering)
from .truncated_svd import (TruncatedSVDResult, fit_truncated_svd)
from .spectral_coclustering import (SpectralCoclusteringResult, fit_spectral_coclustering)
from .spectral_biclustering import (SpectralBiclusteringResult, fit_spectral_biclustering)
from .lsa import LsaModel, fit_lsa
from .bimax import BimaxResult, fit_bimax
from .plaid_model import PlaidResult, PlaidLayer, fit_plaid_model
from .dbscan import DBSCANResult, fit_dbscan
from .kmeans_only import KMeansOnlyResult, fit_kmeans_only
from cadw.ts.euclidean_kmeans_z import (EuclideanKMeansZResult, fit_euclidean_kmeans_z)
from .agglomerative import (AgglomerativeResult, fit_agglomerative)
from cadw.prep.knn_imputer import (KNNImputerResult, fit_knn_imputer)
from .naive_bayes import (
    GaussianNB, fit_gaussian_nb,
    MultinomialNB, fit_multinomial_nb,
    BernoulliNB, fit_bernoulli_nb,
)

from cadw.prep.stratified_split import (  # noqa: E402
    StratifiedSplitModel, fit_stratified_split,
)
from cadw.prep.one_hot_encoder import (  # noqa: E402
    OneHotEncoderModel, fit_one_hot_encoder,
)
from cadw.prep.reservoir_sample import (  # noqa: E402
    ReservoirSampleModel, fit_reservoir_sample,
)
from cadw.ml.kernel_density import (  # noqa: E402
    KernelDensityModel, fit_kernel_density,
)
from cadw.ml.complement_nb import (  # noqa: E402
    ComplementNBModel, fit_complement_nb,
)
from cadw.ml.weibull_aft import WeibullAFTModel, fit_weibull_aft  # noqa: E402
from cadw.ml.kaplan_meier import KaplanMeierModel, fit_kaplan_meier  # noqa: E402
from cadw.ml.nmf import NMFModel, fit_nmf  # noqa: E402
from cadw.ml.bandits import (
    EpsilonGreedyPolicy, UCB1Policy, ThompsonSamplingPolicy,
    fit_epsilon_greedy, fit_ucb1, fit_thompson_sampling,
)

__all__ = [
    "XTXOp", "LinearModel", "fit_linear", "LinearRegressor",
    "OneHotEncoder",
    "fit_lasso", "fit_elasticnet",
    "QuantileLinearModel", "fit_linear_quantile",
    "MLkNNModel", "fit_knn_multilabel",
    "PairwiseLogisticModel", "fit_pairwise_logistic",
    "ListNetModel", "fit_listnet",
    "DRLearnerModel", "fit_dr_learner",
    "OrderedProbitModel", "fit_ordered_probit",
    "LogisticGradOp", "LogisticModel", "fit_logistic",
    "KMeansStepOp", "KMeansModel", "fit_kmeans",
    "PCA", "fit_pca",
    "GBDTRegressor", "fit_gbdt_regressor",
    "GBDTClassifier", "fit_gbdt_classifier",
    "GBDTMulticlassClassifier", "fit_gbdt_multiclass",
    "GaussianNB", "fit_gaussian_nb",
    "MultinomialNB", "fit_multinomial_nb",
    "BernoulliNB", "fit_bernoulli_nb",
    "IsolationForestModel", "fit_isolation_forest",
    "permutation_importance",
    "GMMModel", "fit_gmm",
    "fit_epsilon_greedy",
    "fit_ucb1",
    "fit_thompson_sampling",
    "EpsilonGreedyPolicy",
    "UCB1Policy",
    "ThompsonSamplingPolicy",
    "LOFResult", "fit_lof",
    "KNNImputerResult", "fit_knn_imputer",
    "KernelPCAResult", "fit_kernel_pca",
    "NystroemResult", "fit_nystroem_kernel_map",
    "SpectralClusteringResult", "fit_spectral_clustering",
    "TruncatedSVDResult", "fit_truncated_svd",
    "SpectralCoclusteringResult", "fit_spectral_coclustering",
    "SpectralBiclusteringResult", "fit_spectral_biclustering",
    "LsaModel", "fit_lsa",
    "BimaxResult", "fit_bimax",
    "PlaidResult", "PlaidLayer", "fit_plaid_model",
    "DBSCANResult", "fit_dbscan",
    "KMeansOnlyResult",
    "fit_kmeans_only",
    "EuclideanKMeansZResult",
    "fit_euclidean_kmeans_z",
    "fit_agglomerative",
    "AgglomerativeResult",
]
# v0.9.52: DWT-MLEAD (Thill, Konen, Baeck 2017)
from cadw.ts.dwt_mlead import DwtMleadResult, fit_dwt_mlead  # noqa: E402,F401
# v0.9.53: KShapeAD (Paparrizos & Gravano 2015)
from cadw.ts.kshape import KShapeResult, fit_kshape  # noqa: E402,F401
# v0.9.54: Sub-PCA (windowed PCA reconstruction error)
from cadw.ts.sub_pca import SubPCAResult, fit_sub_pca  # noqa: E402,F401
# v0.9.55: Extended Isolation Forest (Hariri et al. 2019)
from .eif import EIFResult, fit_eif  # noqa: E402,F401
# v0.9.56: T-squared + Q (Hotelling SPC on PCA)
from cadw.ts.tspq import T2QResult, fit_t2q  # noqa: E402,F401
# v0.9.57: Hampel filter + ZMS (rolling baselines)
from cadw.ts.hampel import HampelResult, fit_hampel  # noqa: E402,F401
from cadw.ts.zms import ZMSResult, fit_zms  # noqa: E402,F401
# v0.9.58: CUSUM (cumulative sum control chart)
from cadw.ts.cusum import CUSUMResult, fit_cusum  # noqa: E402,F401
# v0.9.59: STRAY (Talagala et al. 2021)
from .stray import STRAYResult, fit_stray  # noqa: E402,F401
# v0.9.60: S2G (Series2Graph, Boniol & Palpanas 2020)
from cadw.ts.s2g import S2GResult, fit_s2g  # noqa: E402,F401
# v0.9.61: Autoencoder MLP (reconstruction-based DL)
from .autoencoder import AutoencoderResult, fit_autoencoder  # noqa: E402,F401
# v0.9.62: KMeansAD (k-means clustering on windows)
from .kmeans_ad import KMeansADResult, fit_kmeans_ad  # noqa: E402,F401
# v0.9.63: PatchMemoryAD (PaAno-inspired patch+memory+triplet)
from cadw.ts.patch_memory_ad import (  # noqa: E402,F401
    PatchMemoryADResult, fit_patch_memory_ad,
)
# v0.9.70: BinarySegmentation (greedy top-down L2 splitting)
from cadw.ts.binseg import BinSegResult, fit_binseg  # noqa: E402,F401
# v0.9.72: BOCPD (Bayesian online change-point, Student-t)
from cadw.ts.bocpd import BOCPDResult, fit_bocpd  # noqa: E402,F401
# v0.9.84: AnomalyPipeline (contextual/structural)
from .anomaly_pipeline import (  # noqa: E402,F401
    AnomalyPipeline,
    AnomalyPipelineResult,
)

from cadw.ts.rocket import fit_rocket, RocketModel  # noqa: E402

# v0.9.166 (DEC-061): stacking infrastructure
from cadw.ml.stacking import fit_stacking, StackingModel
