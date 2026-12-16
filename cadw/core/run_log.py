"""Unified execution & training telemetry log for CADW Steps, Models, and Pipelines."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

@dataclass
class StepLogEntry:
    step_name: str
    step_type: str
    phase: str  # "fit" | "transform" | "predict"
    elapsed_ms: float
    state_bytes: int = 0
    rows_in: Optional[int] = None
    rows_out: Optional[int] = None
    metrics: dict[str, float] = field(default_factory=dict)

@dataclass
class RunLog:
    """Structured telemetry & training history captured during model/pipeline execution."""

    estimator_name: str = ""
    feature_names: list[str] = field(default_factory=list)
    target_name: Optional[str] = None
    steps: list[StepLogEntry] = field(default_factory=list)
    # Iteration / epoch history (for GBDT, SGD, KMeans, Optimizers)
    iterations: list[dict[str, float]] = field(default_factory=list)
    # Learning curve points: [{"train_size": n, "train_score": s_tr, "val_score": s_va, ...}]
    learning_curve: list[dict[str, float]] = field(default_factory=list)
    # Feature importances / absolute coefficients: {"col": importance}
    feature_importances: dict[str, float] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    def record_step(self, entry: StepLogEntry) -> None:
        self.steps.append(entry)

    def record_iteration(
        self,
        step: int,
        *,
        loss: Optional[float] = None,
        train_score: Optional[float] = None,
        val_score: Optional[float] = None,
        **extra: float,
    ) -> None:
        rec: dict[str, float] = {"iter": float(step)}
        if loss is not None:
            rec["loss"] = float(loss)
        if train_score is not None:
            rec["train_score"] = float(train_score)
        if val_score is not None:
            rec["val_score"] = float(val_score)
        for k, v in extra.items():
            rec[str(k)] = float(v)
        self.iterations.append(rec)

    @classmethod
    def from_object(cls, obj: Any) -> Optional["RunLog"]:
        """Extract or synthesize a RunLog from a Model, Pipeline, Optimizer, RunLog, or CadwDataFrame."""
        if obj is None:
            return None
        if isinstance(obj, cls):
            return obj
        # CadwDataFrame with attached _last_run_log or _last_model
        last_log = getattr(obj, "_last_run_log", None)
        if isinstance(last_log, cls):
            return last_log
        last_model = getattr(obj, "_last_model", None)
        if last_model is not None and last_model is not obj:
            found = cls.from_object(last_model)
            if found is not None:
                return found

        # Pipeline with _step_names and _steps: merge step telemetry into cached obj.run_log_
        step_names = getattr(obj, "_step_names", None)
        steps_list = getattr(obj, "_steps", None)
        if isinstance(step_names, list) and isinstance(steps_list, list) and steps_list:
            existing = getattr(obj, "run_log_", None)
            merged = existing if isinstance(existing, cls) else cls(estimator_name=type(obj).__name__)
            merged.steps.clear()
            for s_name, st in zip(step_names, steps_list):
                st_rl = getattr(st, "run_log_", None)
                if isinstance(st_rl, cls):
                    for entry in st_rl.steps:
                        merged.record_step(StepLogEntry(
                            step_name=str(s_name),
                            step_type=entry.step_type,
                            phase=entry.phase,
                            elapsed_ms=entry.elapsed_ms,
                            state_bytes=entry.state_bytes,
                            rows_in=entry.rows_in,
                            rows_out=entry.rows_out,
                            metrics=dict(entry.metrics),
                        ))
                    if st_rl.feature_importances and not merged.feature_importances:
                        merged.feature_importances = dict(st_rl.feature_importances)
                    if st_rl.iterations and not merged.iterations:
                        merged.iterations = list(st_rl.iterations)
            if merged.steps or merged.iterations:
                try:
                    setattr(obj, "run_log_", merged)
                except Exception:
                    pass
                return merged

        direct = getattr(obj, "run_log_", None)
        if isinstance(direct, cls):
            # Enrich feature importances if populated after fit
            if not direct.feature_importances:
                direct.feature_importances = _extract_importances_from_estimator(obj, direct.feature_names)
            return direct

        # Synthesize from standard estimator / optimizer attributes (history_, train_losses_, feature_importances_, coef_)
        rl = cls(estimator_name=type(obj).__name__)
        f_names = list(getattr(obj, "feature_names_", None) or getattr(obj, "_feature_cols", None) or getattr(obj, "X_cols", None) or [])
        rl.feature_names = [str(c) for c in f_names]
        rl.feature_importances = _extract_importances_from_estimator(obj, rl.feature_names)

        hist = getattr(obj, "history_", None)
        if isinstance(hist, list):
            for idx, item in enumerate(hist):
                if isinstance(item, dict):
                    rl.record_iteration(
                        int(item.get("iter", idx)),
                        loss=(float(item["loss"]) if "loss" in item else None),
                        train_score=(float(item["score"]) if "score" in item else (float(item["train_score"]) if "train_score" in item else None)),
                        val_score=(float(item["val_score"]) if "val_score" in item else None),
                    )
        losses = getattr(obj, "train_losses_", None) or getattr(obj, "loss_history_", None) or getattr(obj, "losses_", None)
        if isinstance(losses, (list, tuple)) and not rl.iterations:
            for idx, lv in enumerate(losses):
                rl.record_iteration(idx, loss=float(lv))

        lc = getattr(obj, "learning_curve_", None)
        if isinstance(lc, list):
            rl.learning_curve = [dict(r) for r in lc if isinstance(r, dict)]

        if rl.iterations or rl.learning_curve or rl.feature_importances or rl.steps:
            return rl
        return None

def _extract_importances_from_estimator(est: Any, feature_names: list[str]) -> dict[str, float]:
    imp = getattr(est, "feature_importances_", None)
    if imp is None:
        coef = getattr(est, "coef_", None)
        if coef is not None:
            import numpy as np
            arr = np.abs(np.asarray(coef, dtype=float)).ravel()
            imp = arr
    if imp is None:
        return {}
    vals = [float(v) for v in imp]
    names = feature_names if len(feature_names) == len(vals) else [f"f_{i}" for i in range(len(vals))]
    return dict(zip(names, vals))
