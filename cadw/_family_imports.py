"""cadw/_family_imports.py — единственная схема семейных импортов.
Строка SCHEME = (реальный модуль, реальное имя класса, публичное имя-алиас).
Файлы моделей и реестр НЕ трогаются; алиас — только граница привязки (LogisticModel as LogisticRegression).
Заполнение остальных семейств — только имена, проверенные `grep '^class ' cadw/ml/<файл>`; пустые списки — не ошибка.
"""
FAMILIES = ("classification", "clustering", "anomaly", "dim_reduction", "regression", "survival",
            "causal", "recsys", "ltr", "rl", "bandits", "density", "optimization", "uncertainty",
            "probabilistic", "generative", "eda", "association", "nlp")
SCHEME = {f: [] for f in FAMILIES}

SCHEME["classification"] = [
    ("cadw.ml.logistic", "LogisticModel", "LogisticRegression"),
    ("cadw.ml.linear", "LinearModel", "LinearModel"),
    ("cadw.ml.gbdt", "GBDTClassifier", "GBDTClassifier"),
    ("cadw.ml.gbdt", "GBDTMulticlassClassifier", "GBDTMulticlassClassifier"),
    ("cadw.ml.naive_bayes", "GaussianNB", "GaussianNB"),
    ("cadw.ml.naive_bayes", "MultinomialNB", "MultinomialNB"),
    ("cadw.ml.naive_bayes", "BernoulliNB", "BernoulliNB"),
    ("cadw.ml.complement_nb", "ComplementNBModel", "ComplementNB"),
    ("cadw.ml.chains", "ChainsModel", "ClassifierChains"),
    ("cadw.ml.knn_multilabel", "MLkNNModel", "MLkNN"),
    ("cadw.ml.ordinal", "OrdinalLogitModel", "OrdinalLogit"),
    ("cadw.ml.ordered_probit", "OrderedProbitModel", "OrderedProbit"),
    ("cadw.ml.stacking", "StackingModel", "Stacking"),
]

SCHEME["clustering"] = [
    ("cadw.ml.kmeans", "KMeansModel", "KMeans"),
    ("cadw.ml.kmeans_only", "KMeansOnly", "KMeansOnly"),
    ("cadw.ts.euclidean_kmeans_z", "EuclideanKMeansZ", "EuclideanKMeansZ"),
    ("cadw.ml.minibatch", "MiniBatchKMeansModel", "MiniBatchKMeans"),
    ("cadw.ml.dbscan", "DBSCAN", "DBSCAN"),
    ("cadw.ml.agglomerative", "AgglomerativeClustering", "AgglomerativeClustering"),
    ("cadw.ml.birch", "BIRCHModel", "BIRCH"),
    ("cadw.ml.spectral_clustering", "SpectralClustering", "SpectralClustering"),
    ("cadw.ml.spectral_biclustering", "SpectralBiclustering", "SpectralBiclustering"),
    ("cadw.ml.spectral_coclustering", "SpectralCoclustering", "SpectralCoclustering"),
    ("cadw.ml.bimax", "Bimax", "Bimax"),
    ("cadw.ml.plaid_model", "Plaid", "Plaid"),
]

SCHEME["anomaly"] = [
    ("cadw.ml.anomaly_pipeline", "AnomalyPipeline", "AnomalyPipeline"),
    ("cadw.ml.iforest", "IsolationForestModel", "IsolationForest"),
    ("cadw.ml.eif", "ExtendedIsolationForest", "ExtendedIsolationForest"),
    ("cadw.ml.lof", "LOF", "LOF"),
    ("cadw.ml.kmeans_ad", "KMeansAD", "KMeansAD"),
    ("cadw.ts.kshape", "KShapeAD", "KShapeAD"),
    ("cadw.ts.patch_memory_ad", "PatchMemoryAD", "PatchMemoryAD"),
    ("cadw.ts.hampel", "HampelDetector", "HampelDetector"),
    ("cadw.ml.stray", "STRAY", "STRAY"),
    ("cadw.ts.dwt_mlead", "DwtMlead", "DwtMlead"),
    ("cadw.ts.s2g", "S2G", "S2G"),
    ("cadw.ts.tspq", "TSPQ", "TSPQ"),
    ("cadw.ts.zms", "ZMS", "ZMS"),
    ("cadw.ts.matrix_profile", "MatrixProfileModel", "MatrixProfile"),
    ("cadw.ts.bocpd", "BOCPD", "BOCPD"),
    ("cadw.ts.pelt", "PELTModel", "PELT"),
    ("cadw.ts.binseg", "BinarySegmentation", "BinarySegmentation"),
    ("cadw.ts.cusum", "CUSUM", "CUSUM"),
]

SCHEME["dim_reduction"] = [
    ("cadw.ml.pca", "PCAProjector", "PCA"),
    ("cadw.ml.kernel_pca", "KernelPCA", "KernelPCA"),
    ("cadw.ts.sub_pca", "SubPCA", "SubPCA"),
    ("cadw.ml.truncated_svd", "TruncatedSVD", "TruncatedSVD"),
    ("cadw.ml.randsvd", "RandomizedSVDModel", "RandomizedSVD"),
    ("cadw.ml.nmf", "NMFModel", "NMF"),
    ("cadw.ml.nystroem", "Nystroem", "Nystroem"),
    ("cadw.ml.autoencoder", "Autoencoder", "Autoencoder"),
    ("cadw.ts.rocket", "RocketModel", "ROCKET"),
    ("cadw.ts.minirocket", "MiniRocketModel", "MiniRocket"),
]

SCHEME["regression"] = [
    ("cadw.ml.linear", "LinearModel", "LinearRegression"),
    ("cadw.ml.quantile_linear", "QuantileLinearModel", "QuantileRegression"),
    ("cadw.ml.gbdt", "GBDTRegressor", "GBDTRegressor"),
]

SCHEME["survival"] = [
    ("cadw.ml.coxph", "CoxPHModel", "CoxPH"),
    ("cadw.ml.kaplan_meier", "KaplanMeierModel", "KaplanMeier"),
    ("cadw.ml.weibull_aft", "WeibullAFTModel", "WeibullAFT"),
]

SCHEME["causal"] = [
    ("cadw.ml.dr_learner", "DRLearnerModel", "DRLearner"),
    ("cadw.ml.meta_learners", "MetaLearnerModel", "MetaLearner"),
    ("cadw.ml.uplift", "UpliftModel", "UpliftForest"),
]

SCHEME["recsys"] = [
    ("cadw.ml.als", "ALSModel", "ALS"),
    ("cadw.ml.hybrid_mf", "HybridMFModel", "HybridMF"),
]

SCHEME["ltr"] = [
    ("cadw.ml.lambdamart", "LambdaMARTModel", "LambdaMART"),
    ("cadw.ml.listnet", "ListNetModel", "ListNet"),
    ("cadw.ml.pairwise_logistic", "PairwiseLogisticModel", "PairwiseLogistic"),
]

SCHEME["rl"] = [
    ("cadw.ml.bandits", "EpsilonGreedy", "EpsilonGreedy"),
    ("cadw.ml.bandits", "UCB1", "UCB1"),
    ("cadw.ml.bandits", "ThompsonSampling", "ThompsonSampling"),
    ("cadw.ml.linucb", "LinUCBModel", "LinUCB"),
    ("cadw.ml.offline_rl", "FittedQIteration", "FittedQIteration"),
    ("cadw.ml.offline_rl", "ConservativeQIteration", "ConservativeQIteration"),
    ("cadw.ml.offline_rl", "QEnsemblePolicy", "QEnsemblePolicy"),
    ("cadw.ml.offline_rl", "OffPolicyEvaluator", "OffPolicyEvaluator"),
]

SCHEME["bandits"] = list(SCHEME["rl"])

SCHEME["density"] = [
    ("cadw.ml.kernel_density", "KernelDensityModel", "KernelDensity"),
]

SCHEME["uncertainty"] = [
    ("cadw.prep.calibration", "CalibratedModel", "ProbabilityCalibrator"),
    ("cadw.ml.conformal", "SplitConformal", "SplitConformal"),
]

SCHEME["optimization"] = [
    ("cadw.ml.optimization", "LinearOptimizer", "LinearOptimizer"),
    ("cadw.ml.optimization", "QuadraticOptimizer", "QuadraticOptimizer"),
    ("cadw.ml.optimization", "MILPOptimizer", "MILPOptimizer"),
    ("cadw.ops.optim", "BayesianOptimizer", "BayesianOptimizer"),
]

SCHEME["probabilistic"] = [
    ("cadw.ml.gmm", "GMMModel", "GMM"),
    ("cadw.ml.minibatch", "MiniBatchGMMModel", "MiniBatchGMM"),
]

SCHEME["nlp"] = [
    ("cadw.ml.tfidf", "TfidfModel", "TfidfVectorizer"),
    ("cadw.ml.lda", "LdaModel", "LDA"),
    ("cadw.ml.lsa", "LsaModel", "LSA"),
]

SCHEME["eda"] = [
    ("cadw.prep.imputers", "SimpleImputer", "SimpleImputer"),
    ("cadw.prep.imputers", "KNNImputer", "KNNImputer"),
    ("cadw.prep.imputers", "GroupImputer", "GroupImputer"),
    ("cadw.prep.imputers", "IterativeImputer", "IterativeImputer"),
    ("cadw.prep.imputers", "TimeSeriesImputer", "TimeSeriesImputer"),
    ("cadw.prep.scalers", "StandardScaler", "StandardScaler"),
    ("cadw.prep.scalers", "MinMaxScaler", "MinMaxScaler"),
    ("cadw.prep.scalers", "RobustScaler", "RobustScaler"),
    ("cadw.prep.scalers", "MaxAbsScaler", "MaxAbsScaler"),
    ("cadw.prep.scalers", "QuantileTransformer", "QuantileTransformer"),
    ("cadw.prep.scalers", "PowerTransformer", "PowerTransformer"),
    ("cadw.prep.scalers", "Normalizer", "Normalizer"),
    ("cadw.prep.encoders", "OneHotEncoder", "OneHotEncoder"),
    ("cadw.prep.encoders", "TargetEncoder", "TargetEncoder"),
    ("cadw.prep.encoders", "FrequencyEncoder", "FrequencyEncoder"),
    ("cadw.prep.encoders", "OrdinalEncoder", "OrdinalEncoder"),
    ("cadw.prep.encoders", "WOEEncoder", "WOEEncoder"),
    ("cadw.prep.encoders", "HashingEncoder", "HashingEncoder"),
    ("cadw.prep.encoders", "CatBoostEncoder", "CatBoostEncoder"),
    ("cadw.prep.encoders", "QuantileEncoder", "QuantileEncoder"),
    ("cadw.prep.encoders", "BinaryEncoder", "BinaryEncoder"),
    ("cadw.prep.discretizer", "KBinsDiscretizer", "KBinsDiscretizer"),
    ("cadw.prep.discretizer", "PolynomialFeatures", "PolynomialFeatures"),
    ("cadw.prep.resampling", "SMOTE", "SMOTE"),
    ("cadw.prep.resampling", "WeightedSample", "WeightedSample"),
    ("cadw.prep.feature_select", "SelectKBest", "SelectKBest"),
    ("cadw.prep.feature_select", "CorrelationFilter", "CorrelationFilter"),
    ("cadw.prep.feature_select", "SelectFromModel", "SelectFromModel"),
    ("cadw.prep.feature_select", "RFE", "RFE"),
    ("cadw.prep.feature_select", "MRMRSelector", "MRMRSelector"),
    ("cadw.prep.resampling", "RandomUnderSampler", "RandomUnderSampler"),
    ("cadw.prep.resampling", "SMOTENC", "SMOTENC"),
    ("cadw.prep.outliers", "Winsorizer", "Winsorizer"),
    ("cadw.prep.outliers", "IQRClipper", "IQRClipper"),
    ("cadw.prep.feature_gen", "GroupAggFeatures", "GroupAggFeatures"),
    ("cadw.prep.feature_gen", "AutoInteractionSelector", "AutoInteractionSelector"),
    ("cadw.prep.ts_features", "LagFeatures", "LagFeatures"),
    ("cadw.prep.ts_features", "RollingDiffFeatures", "RollingDiffFeatures"),
    ("cadw.prep.ts_features", "CalendarFeatures", "CalendarFeatures"),
    ("cadw.prep.ts_features", "CyclicalFeatures", "CyclicalFeatures"),
    ("cadw.prep.ts_features", "FourierFeatures", "FourierFeatures"),
    ("cadw.prep.ts_features", "HolidayFeatures", "HolidayFeatures"),
    ("cadw.prep.ts_features", "Catch22Features", "Catch22Features"),
    ("cadw.prep.ts_features", "TimeDeltaFeatures", "TimeDeltaFeatures"),
    ("cadw.ml.tuning", "GridSearchCV", "GridSearchCV"),
    ("cadw.ml.tuning", "RandomizedSearchCV", "RandomizedSearchCV"),
    ("cadw.ml.tuning", "TPESearchCV", "TPESearchCV"),
    ("cadw.ml.tuning", "BOHBSearchCV", "BOHBSearchCV"),
]

MIRROR = "cadw.ml"

def install():
    import importlib, sys, types
    root = sys.modules["cadw"]
    for family, entries in SCHEME.items():
        if not entries:
            continue
        mod = types.ModuleType(f"cadw.{family}")
        all_names = []
        real_mod = None
        for src, real, pub in entries:
            real_mod = importlib.import_module(src)
            obj = getattr(real_mod, real)
            target = pub or real
            setattr(mod, target, obj)
            if target not in all_names:
                all_names.append(target)
            if real != target:
                setattr(mod, real, obj)
                if real not in all_names:
                    all_names.append(real)
        setattr(mod, "__all__", all_names)
        mod.__file__ = getattr(real_mod, "__file__", None)      # go-to-definition → cadw/ml/logistic.py
        mod.__path__ = []                 # seeded-пакет: import cadw.classification больше не «not a package»
        sys.modules[f"cadw.{family}"] = mod
        setattr(root, family, mod)                               # dir(cadw) / from cadw import classification
        if MIRROR:
            ml_pkg = sys.modules.get("cadw.ml")
            if ml_pkg is not None and f"cadw.ml.{family}" not in sys.modules and not hasattr(ml_pkg, family):
                sys.modules[f"cadw.ml.{family}"] = mod
                setattr(ml_pkg, family, mod)

from cadw.ml.optimization import (
    LinearOptimizer,
    MILPOptimizer,
    QuadraticOptimizer,
    TabularOptimizer,
)
from cadw.ops.optim import (
    BayesianOptimizer,
    CMAESOptimizer,
    NelderMeadOptimizer,
    SMACOptimizer,
    TPEOptimizer,
)
