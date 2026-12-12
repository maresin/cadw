"""Out-of-core Hyperparameter Tuning: GridSearchCV, RandomizedSearchCV, TPESearchCV, and BOHBSearchCV."""
from __future__ import annotations

import copy
import itertools
from typing import Any, Callable, Optional, Sequence

import numpy as np

from cadw.core.memory_guard import MemoryGuard
from cadw.steps.base import Model

_HEADER_BYTES = 256
_MINIMIZE_METRICS = frozenset({"rmse", "mse", "mae", "mape", "pinball", "log_loss", "brier"})

def uniform(low: float, high: float) -> dict[str, Any]:
    return {"dist": "uniform", "low": float(low), "high": float(high)}

def log_uniform(low: float, high: float) -> dict[str, Any]:
    return {"dist": "log_uniform", "low": float(low), "high": float(high)}

def randint(low: int, high: int) -> dict[str, Any]:
    return {"dist": "randint", "low": int(low), "high": int(high)}

def _sample_spec(spec: Any, rng: np.random.Generator) -> Any:
    if isinstance(spec, dict) and "dist" in spec:
        kind = spec["dist"]
        if kind == "uniform":
            return float(rng.uniform(spec["low"], spec["high"]))
        if kind == "log_uniform":
            return float(np.exp(rng.uniform(np.log(spec["low"]), np.log(spec["high"]))))
        if kind == "randint":
            return int(rng.integers(spec["low"], spec["high"]))
    if isinstance(spec, (list, tuple)):
        return spec[int(rng.integers(0, len(spec)))]
    return spec

def _apply_params(estimator: Any, params: dict[str, Any]) -> Any:
    est = copy.deepcopy(estimator)
    steps_map = dict(getattr(est, "steps", [])) if hasattr(est, "steps") else {}
    for key, val in params.items():
        if "__" in key and steps_map:
            step_name, attr = key.split("__", 1)
            target_obj = steps_map.get(step_name)
            if target_obj is not None:
                if hasattr(target_obj, attr):
                    setattr(target_obj, attr, val)
                elif hasattr(target_obj, f"_{attr}"):
                    setattr(target_obj, f"_{attr}", val)
                elif hasattr(target_obj, "_kwargs") and isinstance(target_obj._kwargs, dict):
                    target_obj._kwargs[attr] = val
        else:
            if hasattr(est, key):
                setattr(est, key, val)
            elif hasattr(est, f"_{key}"):
                setattr(est, f"_{key}", val)
            elif hasattr(est, "_kwargs") and isinstance(est._kwargs, dict):
                est._kwargs[key] = val
    return est

def _eval_candidate(
    estimator: Any,
    params: dict[str, Any],
    df: Any,
    cv: Any,
    y_col: str,
    scoring: str,
    greater_is_better: bool,
    max_memory_mb: Optional[float],
) -> tuple[float, float, str]:
    cand = _apply_params(estimator, params)
    if max_memory_mb is not None and hasattr(cand, "explain_memory"):
        rep = cand.explain_memory(df)
        if rep.peak_total_bytes > float(max_memory_mb) * 1024.0 * 1024.0:
            bad = -np.inf if greater_is_better else np.inf
            return bad, float(rep.peak_total_bytes), "skipped_memory_limit"
    res = cand.cross_validate(df, cv, y_col=y_col, metrics=[scoring])
    mean_dict = res.get("mean", {})
    raw_score = float(mean_dict.get(scoring, np.nan))
    signed = raw_score if greater_is_better else -raw_score
    return signed, raw_score, "ok"

class _BaseSearchCV(Model):
    """Base orchestrator for OOC hyperparameter search over Pipeline / Model."""

    is_barrier = True

    def __init__(
        self,
        estimator: Any,
        *,
        cv: Any = 3,
        y_col: str = "target",
        scoring: str = "rmse",
        greater_is_better: Optional[bool] = None,
        refit: bool = True,
        max_memory_mb: Optional[float] = None,
    ) -> None:
        self.estimator = estimator
        self.cv = cv
        self.y_col = str(y_col)
        self.scoring = str(scoring)
        self.greater_is_better = (self.scoring.lower() not in _MINIMIZE_METRICS) if greater_is_better is None else bool(greater_is_better)
        self.refit = bool(refit)
        self.max_memory_mb = float(max_memory_mb) if max_memory_mb is not None else None
        self.cv_results_: list[dict[str, Any]] = []
        self.best_params_: dict[str, Any] = {}
        self.best_score_: float = float("nan")
        self.best_estimator_: Any = None

    def _finalize(self, df: Any, target: Optional[str]) -> None:
        valid = [r for r in self.cv_results_ if r["status"] == "ok" and not np.isnan(r["signed_score"])]
        if not valid:
            raise RuntimeError(f"{self.__class__.__name__}: no valid hyperparameter configuration succeeded")
        best_row = max(valid, key=lambda r: r["signed_score"])
        self.best_params_ = dict(best_row["params"])
        self.best_score_ = float(best_row["raw_score"])
        if self.refit:
            best_est = _apply_params(self.estimator, self.best_params_)
            best_est.fit(df, target=target or self.y_col)
            self.best_estimator_ = best_est
        self._fitted_ = True

    def predict(self, df: Any) -> Any:
        if self.best_estimator_ is None:
            raise RuntimeError(f"{self.__class__.__name__}: call fit(..., refit=True) before predict()")
        return self.best_estimator_.predict(df)

    def state_bytes(self) -> int:
        est_b = self.best_estimator_.state_bytes() if (self.best_estimator_ is not None and hasattr(self.best_estimator_, "state_bytes")) else 0
        return _HEADER_BYTES + len(self.cv_results_) * 256 + est_b

    def estimate_state_bytes(self, dc: Any = None) -> int:
        return _HEADER_BYTES + 32 * 256

class GridSearchCV(_BaseSearchCV):
    """Exhaustive grid search over discrete parameter combinations using OOC cross-validation."""

    cadw_function = "GridSearch"

    def __init__(
        self,
        estimator: Any,
        param_grid: dict[str, Sequence[Any]],
        *,
        cv: Any = 3,
        y_col: str = "target",
        scoring: str = "rmse",
        greater_is_better: Optional[bool] = None,
        refit: bool = True,
        max_memory_mb: Optional[float] = None,
    ) -> None:
        super().__init__(
            estimator, cv=cv, y_col=y_col, scoring=scoring,
            greater_is_better=greater_is_better, refit=refit, max_memory_mb=max_memory_mb,
        )
        self.param_grid = {k: list(v) for k, v in param_grid.items()}

    def fit(self, df: Any, target: Optional[str] = None, *, memory_guard: Optional[MemoryGuard] = None):
        t_col = target if isinstance(target, str) and target else self.y_col
        self.y_col = t_col
        keys = list(self.param_grid.keys())
        combos = list(itertools.product(*(self.param_grid[k] for k in keys))) if keys else [()]
        self.cv_results_ = []
        for vals in combos:
            params = dict(zip(keys, vals))
            signed, raw, status = _eval_candidate(
                self.estimator, params, df, self.cv, t_col, self.scoring, self.greater_is_better, self.max_memory_mb
            )
            self.cv_results_.append({"params": params, "raw_score": raw, "signed_score": signed, "status": status})
        self._finalize(df, t_col)
        return self

    def to_dict(self) -> dict[str, Any]:
        return {
            "param_grid": self.param_grid, "y_col": self.y_col, "scoring": self.scoring,
            "greater_is_better": self.greater_is_better, "best_params": self.best_params_,
            "best_score": self.best_score_, "cv_results": self.cv_results_,
            "fitted": bool(getattr(self, "_fitted_", False)),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "GridSearchCV":
        if "state" in d and isinstance(d["state"], dict):
            d = {**d, **d["state"]}
        obj = cls(
            estimator=None, param_grid=d.get("param_grid", {}), y_col=d.get("y_col", "target"),
            scoring=d.get("scoring", "rmse"), greater_is_better=d.get("greater_is_better"), refit=False,
        )
        obj.best_params_ = dict(d.get("best_params", {}))
        obj.best_score_ = float(d.get("best_score", float("nan")))
        obj.cv_results_ = list(d.get("cv_results", []))
        obj._fitted_ = bool(d.get("fitted", False))
        return obj

class RandomizedSearchCV(_BaseSearchCV):
    """Randomized hyperparameter search over discrete lists and continuous/log distributions (Bergstra & Bengio 2012)."""

    cadw_function = "RandomizedSearch"

    def __init__(
        self,
        estimator: Any,
        param_distributions: dict[str, Any],
        *,
        n_iter: int = 10,
        cv: Any = 3,
        y_col: str = "target",
        scoring: str = "rmse",
        greater_is_better: Optional[bool] = None,
        refit: bool = True,
        max_memory_mb: Optional[float] = None,
        random_state: int = 42,
    ) -> None:
        super().__init__(
            estimator, cv=cv, y_col=y_col, scoring=scoring,
            greater_is_better=greater_is_better, refit=refit, max_memory_mb=max_memory_mb,
        )
        self.param_distributions = dict(param_distributions)
        self.n_iter = int(n_iter)
        self.random_state = int(random_state)

    def fit(self, df: Any, target: Optional[str] = None, *, memory_guard: Optional[MemoryGuard] = None):
        t_col = target if isinstance(target, str) and target else self.y_col
        self.y_col = t_col
        rng = np.random.default_rng(self.random_state)
        self.cv_results_ = []
        for _ in range(self.n_iter):
            params = {k: _sample_spec(spec, rng) for k, spec in self.param_distributions.items()}
            signed, raw, status = _eval_candidate(
                self.estimator, params, df, self.cv, t_col, self.scoring, self.greater_is_better, self.max_memory_mb
            )
            self.cv_results_.append({"params": params, "raw_score": raw, "signed_score": signed, "status": status})
        self._finalize(df, t_col)
        return self

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_iter": self.n_iter, "y_col": self.y_col, "scoring": self.scoring,
            "greater_is_better": self.greater_is_better, "random_state": self.random_state,
            "best_params": self.best_params_, "best_score": self.best_score_,
            "cv_results": self.cv_results_, "fitted": bool(getattr(self, "_fitted_", False)),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "RandomizedSearchCV":
        if "state" in d and isinstance(d["state"], dict):
            d = {**d, **d["state"]}
        obj = cls(
            estimator=None, param_distributions={}, n_iter=int(d.get("n_iter", 10)),
            y_col=d.get("y_col", "target"), scoring=d.get("scoring", "rmse"),
            greater_is_better=d.get("greater_is_better"), refit=False, random_state=int(d.get("random_state", 42)),
        )
        obj.best_params_ = dict(d.get("best_params", {}))
        obj.best_score_ = float(d.get("best_score", float("nan")))
        obj.cv_results_ = list(d.get("cv_results", []))
        obj._fitted_ = bool(d.get("fitted", False))
        return obj

def _tpe_suggest(
    space: dict[str, Any],
    history: list[dict[str, Any]],
    rng: np.random.Generator,
    *,
    gamma: float = 0.25,
    n_candidates: int = 24,
) -> dict[str, Any]:
    """Tree-structured Parzen Estimator (Bergstra et al. 2011) candidate proposal maximizing l(x)/g(x)."""
    valid = [h for h in history if h["status"] == "ok" and not np.isnan(h["signed_score"])]
    if len(valid) < 4:
        return {k: _sample_spec(spec, rng) for k, spec in space.items()}

    ranked = sorted(valid, key=lambda r: r["signed_score"], reverse=True)
    n_good = max(1, int(np.ceil(len(ranked) * gamma)))
    good = ranked[:n_good]
    bad = ranked[n_good:] if len(ranked) > n_good else ranked

    best_cand: dict[str, Any] = {}
    best_ei = -np.inf

    for _ in range(n_candidates):
        cand = {k: _sample_spec(spec, rng) for k, spec in space.items()}
        log_ratio = 0.0
        for k, spec in space.items():
            val = cand[k]
            g_vals = [r["params"][k] for r in good if k in r["params"]]
            b_vals = [r["params"][k] for r in bad if k in r["params"]]
            if isinstance(spec, dict) and spec.get("dist") in ("uniform", "log_uniform", "randint"):
                is_log = spec.get("dist") == "log_uniform"
                x = float(np.log(max(val, 1e-12))) if is_log else float(val)
                xg = np.array([np.log(max(v, 1e-12)) if is_log else float(v) for v in g_vals], dtype=np.float64)
                xb = np.array([np.log(max(v, 1e-12)) if is_log else float(v) for v in b_vals], dtype=np.float64)
                span = max(float(np.log(max(spec["high"], 1e-12)) - np.log(max(spec["low"], 1e-12))) if is_log else float(spec["high"] - spec["low"]), 1e-6)
                bw_g = max(float(np.std(xg)) * 1.06 * (len(xg) ** -0.2), span * 0.08)
                bw_b = max(float(np.std(xb)) * 1.06 * (len(xb) ** -0.2), span * 0.12)
                p_l = float(np.mean(np.exp(-0.5 * ((x - xg) / bw_g) ** 2) / bw_g)) + 1e-12
                p_g = float(np.mean(np.exp(-0.5 * ((x - xb) / bw_b) ** 2) / bw_b)) + 1e-12
                log_ratio += float(np.log(p_l / p_g))
            elif isinstance(spec, (list, tuple)) and len(spec) > 0:
                p_l = (sum(1.0 for v in g_vals if v == val) + 1.0) / (len(g_vals) + len(spec))
                p_g = (sum(1.0 for v in b_vals if v == val) + 1.0) / (len(b_vals) + len(spec))
                log_ratio += float(np.log(p_l / p_g))
        if log_ratio > best_ei:
            best_ei = log_ratio
            best_cand = cand
    return best_cand

class TPESearchCV(_BaseSearchCV):
    """Sequential Tree-structured Parzen Estimator (OptunaTPE) search for mixed continuous/categorical spaces."""

    cadw_function = "OptunaTPE"

    def __init__(
        self,
        estimator: Any,
        param_space: dict[str, Any],
        *,
        n_trials: int = 12,
        n_startup_trials: int = 4,
        gamma: float = 0.25,
        cv: Any = 3,
        y_col: str = "target",
        scoring: str = "rmse",
        greater_is_better: Optional[bool] = None,
        refit: bool = True,
        max_memory_mb: Optional[float] = None,
        random_state: int = 42,
    ) -> None:
        super().__init__(
            estimator, cv=cv, y_col=y_col, scoring=scoring,
            greater_is_better=greater_is_better, refit=refit, max_memory_mb=max_memory_mb,
        )
        self.param_space = dict(param_space)
        self.n_trials = int(n_trials)
        self.n_startup_trials = int(n_startup_trials)
        self.gamma = float(gamma)
        self.random_state = int(random_state)

    def fit(self, df: Any, target: Optional[str] = None, *, memory_guard: Optional[MemoryGuard] = None):
        t_col = target if isinstance(target, str) and target else self.y_col
        self.y_col = t_col
        rng = np.random.default_rng(self.random_state)
        self.cv_results_ = []
        for t_idx in range(self.n_trials):
            if t_idx < self.n_startup_trials:
                params = {k: _sample_spec(spec, rng) for k, spec in self.param_space.items()}
            else:
                params = _tpe_suggest(self.param_space, self.cv_results_, rng, gamma=self.gamma)
            signed, raw, status = _eval_candidate(
                self.estimator, params, df, self.cv, t_col, self.scoring, self.greater_is_better, self.max_memory_mb
            )
            self.cv_results_.append({"trial": t_idx, "params": params, "raw_score": raw, "signed_score": signed, "status": status})
        self._finalize(df, t_col)
        return self

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_trials": self.n_trials, "n_startup_trials": self.n_startup_trials,
            "gamma": self.gamma, "y_col": self.y_col, "scoring": self.scoring,
            "greater_is_better": self.greater_is_better, "random_state": self.random_state,
            "best_params": self.best_params_, "best_score": self.best_score_,
            "cv_results": self.cv_results_, "fitted": bool(getattr(self, "_fitted_", False)),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "TPESearchCV":
        if "state" in d and isinstance(d["state"], dict):
            d = {**d, **d["state"]}
        obj = cls(
            estimator=None, param_space={}, n_trials=int(d.get("n_trials", 12)),
            n_startup_trials=int(d.get("n_startup_trials", 4)), gamma=float(d.get("gamma", 0.25)),
            y_col=d.get("y_col", "target"), scoring=d.get("scoring", "rmse"),
            greater_is_better=d.get("greater_is_better"), refit=False, random_state=int(d.get("random_state", 42)),
        )
        obj.best_params_ = dict(d.get("best_params", {}))
        obj.best_score_ = float(d.get("best_score", float("nan")))
        obj.cv_results_ = list(d.get("cv_results", []))
        obj._fitted_ = bool(d.get("fitted", False))
        return obj

class BOHBSearchCV(_BaseSearchCV):
    """Multi-Fidelity Bayesian Optimization & Hyperband (Falkner et al., ICML 2018) over OOC data rungs."""

    cadw_function = "BOHBSearch"

    def __init__(
        self,
        estimator: Any,
        param_space: dict[str, Any],
        *,
        n_candidates: int = 9,
        min_resource_frac: float = 0.2,
        eta: int = 3,
        cv: Any = 3,
        y_col: str = "target",
        scoring: str = "rmse",
        greater_is_better: Optional[bool] = None,
        refit: bool = True,
        max_memory_mb: Optional[float] = None,
        random_state: int = 42,
    ) -> None:
        super().__init__(
            estimator, cv=cv, y_col=y_col, scoring=scoring,
            greater_is_better=greater_is_better, refit=refit, max_memory_mb=max_memory_mb,
        )
        self.param_space = dict(param_space)
        self.n_candidates = int(n_candidates)
        self.min_resource_frac = float(min_resource_frac)
        self.eta = max(2, int(eta))
        self.random_state = int(random_state)

    def fit(self, df: Any, target: Optional[str] = None, *, memory_guard: Optional[MemoryGuard] = None):
        t_col = target if isinstance(target, str) and target else self.y_col
        self.y_col = t_col
        rng = np.random.default_rng(self.random_state)
        n_total = int(df.count())
        self.cv_results_ = []

        fracs: list[float] = []
        f_cur = min(max(self.min_resource_frac, 0.05), 1.0)
        while f_cur < 0.999:
            fracs.append(f_cur)
            f_cur = min(1.0, f_cur * self.eta)
        fracs.append(1.0)

        active_params = [_tpe_suggest(self.param_space, self.cv_results_, rng) for _ in range(self.n_candidates)]
        for rung_idx, frac in enumerate(fracs):
            n_rows_rung = max(20, int(np.ceil(n_total * frac)))
            if frac >= 0.999:
                sub_df = df
            else:
                from cadw import CadwDataFrame
                sub_df = CadwDataFrame.from_table(df.head(n_rows_rung), memory_guard=getattr(df, "_memory_guard", None))
            rung_rows: list[dict[str, Any]] = []
            for params in active_params:
                signed, raw, status = _eval_candidate(
                    self.estimator, params, sub_df, self.cv, t_col, self.scoring, self.greater_is_better, self.max_memory_mb
                )
                rec = {"rung": rung_idx, "resource_frac": frac, "params": params, "raw_score": raw, "signed_score": signed, "status": status}
                rung_rows.append(rec)
                if frac >= 0.999:
                    self.cv_results_.append(rec)
            if frac < 0.999:
                ok_rung = sorted([r for r in rung_rows if r["status"] == "ok"], key=lambda r: r["signed_score"], reverse=True)
                n_keep = max(1, len(ok_rung) // self.eta)
                active_params = [r["params"] for r in ok_rung[:n_keep]]
                if not active_params:
                    active_params = [_sample_spec(self.param_space, rng)]

        self._finalize(df, t_col)
        return self

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_candidates": self.n_candidates, "min_resource_frac": self.min_resource_frac,
            "eta": self.eta, "y_col": self.y_col, "scoring": self.scoring,
            "greater_is_better": self.greater_is_better, "random_state": self.random_state,
            "best_params": self.best_params_, "best_score": self.best_score_,
            "cv_results": self.cv_results_, "fitted": bool(getattr(self, "_fitted_", False)),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "BOHBSearchCV":
        if "state" in d and isinstance(d["state"], dict):
            d = {**d, **d["state"]}
        obj = cls(
            estimator=None, param_space={}, n_candidates=int(d.get("n_candidates", 9)),
            min_resource_frac=float(d.get("min_resource_frac", 0.2)), eta=int(d.get("eta", 3)),
            y_col=d.get("y_col", "target"), scoring=d.get("scoring", "rmse"),
            greater_is_better=d.get("greater_is_better"), refit=False, random_state=int(d.get("random_state", 42)),
        )
        obj.best_params_ = dict(d.get("best_params", {}))
        obj.best_score_ = float(d.get("best_score", float("nan")))
        obj.cv_results_ = list(d.get("cv_results", []))
        obj._fitted_ = bool(d.get("fitted", False))
        return obj

from cadw.pipeline import register_step_type as _register_step_type
_register_step_type("GridSearch", GridSearchCV)
_register_step_type("GridSearchCV", GridSearchCV)
_register_step_type("RandomizedSearch", RandomizedSearchCV)
_register_step_type("RandomizedSearchCV", RandomizedSearchCV)
_register_step_type("OptunaTPE", TPESearchCV)
_register_step_type("TPESearchCV", TPESearchCV)
_register_step_type("BOHBSearch", BOHBSearchCV)
_register_step_type("BOHBSearchCV", BOHBSearchCV)

GridSearch = GridSearchCV
RandomizedSearch = RandomizedSearchCV
OptunaTPE = TPESearchCV
BOHBSearch = BOHBSearchCV
