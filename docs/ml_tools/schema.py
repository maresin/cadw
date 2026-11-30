"""Dataclasses + validator for the ML-tools matrix (M1, v0.9.44).

Plain dataclasses, no pydantic: the matrix is data reviewed by humans,
and the validator's errors are domain-specific (see validate_matrix).
pyyaml is imported lazily (only when loading YAML files).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .enums import (COMBINATION, DIRECTIONS, IMPL_FLAGS, ROLES, TIER_LEVELS,
                    TIERS)


class MatrixError(Exception):
    """Raised by validate_matrix(raise_on_error=True) after collecting issues."""

    def __init__(self, issues: list[tuple[str, str]]):
        self.issues = issues
        super().__init__("\n".join(f"[{sev}] {msg}" for sev, msg in issues))


# === Loaded YAML entities (no defaults except where marked optional) ===

@dataclass
class BenchmarkRef:
    name: str
    url: str
    metrics: list[str] = field(default_factory=list)
    note: str = ""


@dataclass
class BenchmarkResult:
    """v3 schema (v0.9.47b): separates number source from algorithm source.

    - benchmark / benchmark_url: WHERE the NUMBER comes from
    - algorithm / algorithm_source_url / algorithm_source_kind: WHERE the
      algorithm is documented (paper / code / docs / pseudocode / description)
    - attribution: literature | cadw_reproduced | cadw_measured
    - reproduces: iff cadw_reproduced, names the literature algorithm
      (must match an `algorithm` in a sibling literature entry)
    """
    benchmark: str
    benchmark_url: str
    algorithm: str = ""
    algorithm_source_url: str = ""
    algorithm_source_kind: str = "description"
    attribution: str = "literature"
    reproduces: str | None = None
    task_type: str = ""
    n_datasets: int | None = None
    metric: str = ""
    value: float | None = None
    std: float | None = None
    note: str = ""


@dataclass
class ImplStatus:
    verified_in_cadw: bool = False
    verified_by_agent: bool = False
    described_only: bool = False
    not_implemented_in_cadw: bool = False
    # v0.9.89: working reference impl in .pingis/impl/ (smoke-tested,
    # primitives-compliant), NOT yet in cadw/. Mutually exclusive with
    # verified_in_cadw (validator enforces). Flip to verified_in_cadw
    # when integrated.
    reference_impl_ready: bool = False
    # v0.9.89: model implemented in cadw_torch/ (optional dep), not
    # cadw/. Pretrained inference is O(model) + bounded_state=true.
    # NOT described_only — model exists, just in another package.
    requires_torch: bool = False
    # v0.9.103: status system (AI_CONSTITUTION §5 AP21, STABILITY_PROTOCOL §6)
    # status ∈ {draft, verified, tier1_core_exception, None}
    status: str | None = None
    draft_reason: str | None = None


# v0.9.51.1: leakage info (optional, backward compatible).
@dataclass
class LeakageInfo:
    pretraining_corpus: str | None = None
    pretraining_overlap_risk: str = "unknown"
    temporal_split: bool | None = None
    target_leakage_checked: bool | None = None
    notes: str | None = None


@dataclass
class ModelCard:
    name: str
    tier: str
    tier_level: str
    implementation_status: ImplStatus
    roles: list[str]
    purpose: str
    real_life_examples: list[str]
    config: dict[str, Any]
    benchmark_results: list[BenchmarkResult]
    cadw_module: str = ""
    cadw_function: str = ""
    # DEC-ARCH-03: architecture pattern classification (A | C | B-stateless
    # | B-stateful). See docs/decisions/03_3_architecture.md.
    #   A  = inline transformer (state in self._*)
    #   C  = adapter over numeric core (predict_numpy / transform_numpy)
    #   B-* = builtin wrapper (FrameMethod / ElementwiseOp / stateful builtin)
    architecture_pattern: str = ""
    step_class: str = ""
    step_module: str = ""
    # v0.9.51.1: v0.3 optional fields (all None by default)
    task_family: str | None = None
    task_type: str | None = None
    model_class: str | None = None
    learning_mode: str | None = None
    anomaly_type: str | None = None
    domain: list[str] | None = None
    data_modality: str | None = None
    source_library: str | None = None
    library_benchmark: str | None = None
    reference_implementation: bool | None = None
    evaluation_scope: str | None = None
    dgp_source: str | None = None
    dgp_overlap_risk: str | None = None
    leakage: LeakageInfo | None = None
    coverage: str | None = None
    pareto_axes: list[str] | None = None
    # v0.9.87 P6: state taxonomy (METHODOLOGY §7, PRIMITIVES §1-6)
    state_class: str | None = None
    state_type: str | None = None
    bounded_state: bool | None = None
    n_scalability: str | None = None
    streaming_strategy: str | dict | None = None
    primitive_reuse: list[str] | None = None
    # v0.9.135 (DEC-055): imported helper functions / algorithms.
    # Dotted path "cadw.ops.numeric.ols_fit". Optional; None = legacy.
    # Tracked by test_R11_depends_on_importable (schemas resolvable).
    depends_on: list[str] | None = None
    # v0.9.137 (DEC-057): fit/predict batching.
    # True = streams _iter_filtered_batches / chunked helpers / delegates
    # to batched fit. False = reads full series (single-series TS,
    # refuse_at_guard). None = legacy (pre-migration; audit prior).
    # Schema test R13: bounded_state=true + fit_batched=false requires
    # 'batched|streaming|chunk|O(' keyword in streaming_strategy.fit
    # (allows BVAR/VECM pattern where state is O(k²) but fit streams).
    fit_batched: bool | None = None
    predict_batched: bool | None = None
    # v0.9.162 (DEC-060): df.method() / analysis function, not fit_* model.
    # Skips R5 alias consistency (these are not in the model-impl set).
    # Expected: tier="reference", implementation_status.status=None.
    not_a_model: bool = False
    # v0.9.167 (DEC-062): canonical home for dual-classified cards.
    # Format: "<section>.<card>" e.g. "N_density.HDBSCAN".
    # The card that has cross_ref set is the duplicate; the target
    # (canonical home) has cross_ref=None. R15 enforces: format,
    # section exists, card exists in section, no self-reference.
    # See DEC-049 (policy) + DEC-062 (formalization).
    cross_ref: str | None = None
    # v0.9.142 (DEC-055 amend): forward-declared deps for described_only
    # cards. depends_on_status = "planned" means depends_on paths are
    # NOT expected to resolve yet (R11 skips check).
    depends_on_backlog: str | None = None
    depends_on_status: str | None = None
    # v0.9.97: RAM formula components. {axis: power}; missing axis = 0.
    # est_bytes = sum(val**pow for axis,pow in dims.items()) * 8 * transient_factor
    bounded_state_dims: dict[str, int] | None = None

    # v0.9.177 (DEC-067): RAM formula + analytical bottom-bound.
    # Previously YAML-only (read via raw dict in cadw/ml/_memory_estimate.py);
    # now formalized in ModelCard for G14 validation + tooling.
    ram_formula: str | None = None
    min_ram_formula: str | None = None
    min_ram_evidence: dict[str, str] | None = None
    min_ram_pending: str | None = None
    formula_evidence: dict[str, str] | None = None
    # v0.9.103 (DEC-011): structured replacement for tier1_core_exception
    # text field. {axis: str, bound: int, reason: str}. When present,
    # tier1_core + bounded_state:false is accepted.
    bounded_by_domain: dict | None = None
    # v0.9.176 (DEC-067/068): window-bounded algorithms (pelt, ETS, Theta,
    # SARIMA, VAR, ARIMA, GBDTForecaster). Orthogonal to bounded_state.
    # Shape: {axis: "n", window_param: "max_window"|"window",
    #         auto_from_guard: bool, truncation_loss: str}.
    # Semantics: fit-transient is O(W), W = MemoryGuard.get_window_size().
    # After TS refactor (v0.9.182-186): bounded_state:true + bounded_by_window.
    # Before refactor: bounded_by_domain (deprecated per DEC-067).
    bounded_by_window: dict | None = None
    transient_factor: float = 1.0
    # tier1_core + bounded_state=false exception (METHODOLOGY §7, §10)
    tier1_core_exception: str | None = None

    # v0.9.208: OOC-by-card narrative.
    # ooc_status enum: "achieved" | "achievable" | "debt" | "escape_hatch" | None
    #   achieved     — OOC works (verified, no bounded_by_domain)
    #   achievable   — plan exists (described_only / draft+bs)
    #   debt         — bounded_by_domain (guard refuses; alternative planned)
    #   escape_hatch — documented bypass (apply, to_pandas)
    #   null         — not applicable (not_a_model, sota reference)
    ooc_status: str | None = None
    ooc_strategy: str | None = None          # narrative how achieved/planned
    ooc_target_version: str | None = None    # for achievable/debt
    ooc_alternative: str | None = None       # for debt: what instead


@dataclass
class MetricCard:
    name: str
    combination: str
    direction: str
    responsibility: str
    special: str = ""
    # v0.9.87-anomaly-metrics-honest: honest flag; if true, CADW does
    # not implement this metric (e.g. VUS, range_f1, point_adjusted_f1,
    # NAB — TSAD-specific algorithms). Users evaluate externally
    # (TSB-AD toolkit, sktime.performance_metrics.anomaly).
    # Anchor metrics with this flag => subtype has no computable anchor;
    # validator emits WARN.
    not_implemented_in_cadw: bool = False


@dataclass
class EnsembleRule:
    roles: list[str]
    models: list[str]
    max_per_role: int
    note: str = ""


@dataclass
class Subtype:
    id: str
    name: str
    description: str
    real_life: list[str]
    benchmarks: list[BenchmarkRef]
    models: list[ModelCard]
    metrics: list[MetricCard]
    ensemble_recommendation: list[EnsembleRule]
    # v0.9.89: deprecated subtypes kept for taxonomy docs but excluded
    # from completeness metrics and distinct-model counts.
    deprecated: bool = False


@dataclass
class Section:
    section: str
    name: str
    subtypes: list[Subtype]


# === Global benchmark registry ===

@dataclass
class BenchmarkSpec:
    url: str
    modality: str
    metrics: list[str]
    warning: str = ""


@dataclass
class Benchmarks:
    benchmarks: dict[str, BenchmarkSpec]


# === Loaders ===

def _load_yaml(path: str | Path) -> Any:
    try:
        import yaml
    except ImportError:
        raise ImportError(
            "pyyaml is required to load ml_tools YAML. "
            "pyyaml is a transitive dep of pytest; if missing, "
            "install with `pip install pyyaml`."
        )
    return yaml.safe_load(Path(path).read_text())


def load_benchmarks(path: Path) -> Benchmarks:
    data = _load_yaml(path) or {}
    raw = data.get("benchmarks") or {}
    specs: dict[str, BenchmarkSpec] = {}
    for name, spec in raw.items():
        specs[name] = BenchmarkSpec(
            url=spec["url"],
            modality=spec["modality"],
            metrics=list(spec.get("metrics") or []),
            warning=spec.get("warning", ""),
        )
    return Benchmarks(benchmarks=specs)


def _parse_benchmark_result(raw: dict, model_name: str) -> BenchmarkResult:
    """Parse one v3 benchmark_result entry."""
    new_val = raw.get("value")
    new_std = raw.get("std")
    return BenchmarkResult(
        benchmark=raw["benchmark"],
        benchmark_url=raw["benchmark_url"],
        algorithm=raw.get("algorithm", ""),
        algorithm_source_url=raw.get("algorithm_source_url", ""),
        algorithm_source_kind=raw.get("algorithm_source_kind", "description"),
        attribution=raw.get("attribution", "literature"),
        reproduces=raw.get("reproduces"),
        task_type=raw.get("task_type", ""),
        n_datasets=raw.get("n_datasets"),
        metric=raw.get("metric", ""),
        value=float(new_val) if new_val is not None else None,
        std=float(new_std) if new_std is not None else None,
        note=raw.get("note", ""),
    )


def _parse_benchmark_results(m: dict) -> list[BenchmarkResult]:
    """Parse v3 `benchmark_results` list. Empty/missing -> [] ."""
    raw = m.get("benchmark_results") or []
    return [_parse_benchmark_result(r, m["name"]) for r in raw]


def _parse_leakage(raw) -> LeakageInfo | None:
    """v0.9.51.1: parse optional leakage block (backward compatible)."""
    if not raw:
        return None
    return LeakageInfo(
        pretraining_corpus=raw.get("pretraining_corpus"),
        pretraining_overlap_risk=raw.get("pretraining_overlap_risk", "unknown"),
        temporal_split=raw.get("temporal_split"),
        target_leakage_checked=raw.get("target_leakage_checked"),
        notes=raw.get("notes"),
    )


def _parse_model(m: dict) -> ModelCard:
    status = m.get("implementation_status") or {}
    return ModelCard(
        name=m["name"],
        tier=m["tier"],
        tier_level=m["tier_level"],
        implementation_status=ImplStatus(
            verified_in_cadw=bool(status.get("verified_in_cadw", False)),
            verified_by_agent=bool(status.get("verified_by_agent", False)),
            described_only=bool(status.get("described_only", False)),
            not_implemented_in_cadw=bool(status.get("not_implemented_in_cadw", False)),
            reference_impl_ready=bool(status.get("reference_impl_ready", False)),
            requires_torch=bool(status.get("requires_torch", False)),
            status=status.get("status"),
            draft_reason=status.get("draft_reason"),
        ),
        roles=list(m.get("roles") or []),
        purpose=m["purpose"],
        real_life_examples=list(m.get("real_life_examples") or []),
        config=dict(m.get("config") or {}),
        benchmark_results=_parse_benchmark_results(m),
        cadw_module=m.get("cadw_module", ""),
        cadw_function=m.get("cadw_function", ""),
        architecture_pattern=m.get("architecture_pattern") or "",
        step_class=m.get("step_class") or "",
        step_module=m.get("step_module") or "",
        task_family=m.get("task_family"),
        task_type=m.get("task_type"),
        model_class=m.get("model_class"),
        learning_mode=m.get("learning_mode"),
        anomaly_type=m.get("anomaly_type"),
        domain=m.get("domain"),
        data_modality=m.get("data_modality"),
        source_library=m.get("source_library"),
        library_benchmark=m.get("library_benchmark"),
        reference_implementation=m.get("reference_implementation"),
        evaluation_scope=m.get("evaluation_scope"),
        dgp_source=m.get("dgp_source"),
        dgp_overlap_risk=m.get("dgp_overlap_risk"),
        leakage=_parse_leakage(m.get("leakage")),
        coverage=m.get("coverage"),
        pareto_axes=m.get("pareto_axes"),
        state_class=m.get("state_class"),
        state_type=m.get("state_type"),
        bounded_state=m.get("bounded_state"),
        n_scalability=m.get("n_scalability"),
        streaming_strategy=m.get("streaming_strategy"),
        primitive_reuse=m.get("primitive_reuse"),
        depends_on=m.get("depends_on"),
        fit_batched=m.get("fit_batched"),
        not_a_model=bool(m.get("not_a_model", False)),
        cross_ref=m.get("cross_ref"),
        predict_batched=m.get("predict_batched"),
        depends_on_backlog=m.get("depends_on_backlog"),
        depends_on_status=m.get("depends_on_status"),
        bounded_state_dims=m.get("bounded_state_dims"),
        ram_formula=m.get("ram_formula"),
        min_ram_formula=m.get("min_ram_formula"),
        min_ram_evidence=m.get("min_ram_evidence"),
        min_ram_pending=m.get("min_ram_pending"),
        formula_evidence=m.get("formula_evidence"),
        bounded_by_domain=m.get("bounded_by_domain"),
        bounded_by_window=m.get("bounded_by_window"),
        transient_factor=(
            float(m["transient_factor"])
            if m.get("transient_factor") is not None else 1.0
        ),
        tier1_core_exception=m.get("tier1_core_exception"),
    )


def _parse_metric(m: dict) -> MetricCard:
    return MetricCard(
        name=m["name"],
        combination=m["combination"],
        direction=m["direction"],
        responsibility=m["responsibility"],
        special=m.get("special", ""),
        not_implemented_in_cadw=bool(m.get("not_implemented_in_cadw", False)),
    )


def _parse_ens(r: dict) -> EnsembleRule:
    return EnsembleRule(
        roles=list(r["roles"]),
        models=list(r["models"]),
        max_per_role=int(r["max_per_role"]),
        note=r.get("note", ""),
    )


def _parse_subtype(s: dict) -> Subtype:
    return Subtype(
        id=s["id"],
        name=s["name"],
        description=s["description"],
        real_life=list(s.get("real_life") or []),
        benchmarks=[BenchmarkRef(**b) for b in (s.get("benchmarks") or [])],
        models=[_parse_model(m) for m in s.get("models") or []],
        metrics=[_parse_metric(m) for m in s.get("metrics") or []],
        ensemble_recommendation=[_parse_ens(r) for r in s.get("ensemble_recommendation") or []],
        deprecated=bool(s.get("deprecated", False)),
    )


def load_section(path: Path) -> Section:
    data = _load_yaml(path) or {}
    return Section(
        section=data["section"],
        name=data["name"],
        subtypes=[_parse_subtype(s) for s in data.get("subtypes") or []],
    )


# === Validator ===

def _validate_benchmark_result(br: BenchmarkResult, card: ModelCard,
                              m_label: str, err) -> None:
    """v0.9.47b: attribution-specific validation rules for one entry."""
    from .enums import ATTRIBUTIONS, SOURCE_KINDS

    lbl = f"{m_label}.{br.benchmark}.{br.metric}"

    if br.attribution not in ATTRIBUTIONS:
        err(f"{lbl}: attribution={br.attribution!r} not in {ATTRIBUTIONS}")
        return

    if br.algorithm_source_kind and br.algorithm_source_kind not in SOURCE_KINDS:
        err(f"{lbl}: algorithm_source_kind={br.algorithm_source_kind!r} "
            f"not in {SOURCE_KINDS}")

    # Note required (explains fetch quote, failure, or measurement evidence)
    if not (br.note or "").strip():
        if br.value is not None:
            err(f"{lbl}: value={br.value} but note empty")
        else:
            err(f"{lbl}: value=null but note empty (must explain)")

    if br.std is not None and (br.n_datasets is None or br.n_datasets < 2):
        err(f"{lbl}: std={br.std} requires n_datasets >= 2")

    if br.attribution == "literature":
        if br.algorithm.startswith("cadw."):
            err(f"{lbl}: literature attribution cannot use cadw.* algorithm")
        if br.reproduces is not None:
            err(f"{lbl}: literature attribution must not set 'reproduces'")

    elif br.attribution == "cadw_reproduced":
        if not br.algorithm.startswith("cadw."):
            err(f"{lbl}: cadw_reproduced algorithm must be cadw.*, "
                f"got {br.algorithm!r}")
        if br.reproduces is None:
            err(f"{lbl}: cadw_reproduced requires 'reproduces'")
        else:
            # v0.9.50.1: 'reproduces' must name an algorithm that appears
            # in a literature entry within the same card. Match by algorithm
            # only — benchmark/metric may differ (e.g. cadw_internal RMSE
            # on synthetic DGP vs M5 sMAPE on real data for VAR).
            lit_algs = {r.algorithm for r in card.benchmark_results
                        if r.attribution == "literature"}
            if br.reproduces not in lit_algs:
                err(f"{lbl}: reproduces={br.reproduces!r} not among "
                    f"literature algorithms in this card "
                    f"(available: {sorted(lit_algs)})")

    elif br.attribution == "cadw_measured":
        if not br.algorithm.startswith("cadw."):
            err(f"{lbl}: cadw_measured algorithm must be cadw.*")
        if br.benchmark != "cadw_internal":
            err(f"{lbl}: cadw_measured must use benchmark=cadw_internal")


ARCH_PATTERNS = frozenset({"A", "C", "B-stateless", "B-stateful", ""})


def _validate_architecture_pattern(m: ModelCard, m_label: str, err, warn) -> None:
    """DEC-ARCH-03 consistency: pattern, step_class, step_module."""
    pat = m.architecture_pattern or ""
    sc = m.step_class or ""
    sm = m.step_module or ""

    if pat not in ARCH_PATTERNS:
        err(f"{m_label}: architecture_pattern={pat!r} not in "
            f"{sorted(ARCH_PATTERNS - {''})}")
        return

    if not m.implementation_status.verified_in_cadw:
        return  # draft/described_only: soft

    if not pat:
        warn(f"{m_label}: verified card without architecture_pattern "
             f"(DEC-ARCH-03)")
        return

    if pat == "C":
        if not sc:
            err(f"{m_label}: pattern=C requires step_class "
                f"(adapter class name)")
        if not sm:
            err(f"{m_label}: pattern=C requires step_module "
                f"(dotted module path)")
    elif pat == "A":
        if sc:
            warn(f"{m_label}: pattern=A with step_class={sc!r} "
                 f"(A=inline; step_class only for C/B-*)")

    if sc and not sm:
        err(f"{m_label}: step_class={sc!r} without step_module")
    if sm and not sc:
        err(f"{m_label}: step_module={sm!r} without step_class")

    # Import check (only if both set; warn on ImportError)
    if sc and sm:
        try:
            import importlib
            mod = importlib.import_module(sm)
            if not hasattr(mod, sc):
                err(f"{m_label}: step_module={sm!r} has no attribute "
                    f"{sc!r}")
        except ImportError as e:
            warn(f"{m_label}: cannot import step_module={sm!r}: {e}")


def _validate_model_v03(m: ModelCard, m_label: str, err, warn) -> None:
    """v0.9.51.1: v0.3 optional-field validation.

    All rules fire only if the relevant field is set — existing cards
    with no v0.3 fields pass unchanged (backward compat).
    """
    _validate_architecture_pattern(m, m_label, err, warn)
    from .enums import (ANOMALY_TYPES, COVERAGE, DATA_MODALITIES,
                        EVALUATION_SCOPES, LEAKAGE_RISKS, LEARNING_MODES,
                        MODEL_CLASSES, SOURCE_LIBRARIES, TASK_FAMILIES,
                        TASK_TYPES)

    def _check(name, value, allowed):
        if value is not None and value not in allowed:
            err(f"{m_label}: {name}={value!r} not in {allowed}")

    _check("task_family", m.task_family, TASK_FAMILIES)
    _check("task_type", m.task_type, TASK_TYPES)
    _check("model_class", m.model_class, MODEL_CLASSES)
    _check("learning_mode", m.learning_mode, LEARNING_MODES)
    _check("anomaly_type", m.anomaly_type, ANOMALY_TYPES)
    _check("data_modality", m.data_modality, DATA_MODALITIES)
    _check("source_library", m.source_library, SOURCE_LIBRARIES)
    _check("evaluation_scope", m.evaluation_scope, EVALUATION_SCOPES)
    _check("coverage", m.coverage, COVERAGE)
    _check("dgp_overlap_risk", m.dgp_overlap_risk, LEAKAGE_RISKS)

    if m.leakage is not None:
        if m.leakage.pretraining_overlap_risk not in LEAKAGE_RISKS:
            err(f"{m_label}: leakage.pretraining_overlap_risk="
                f"{m.leakage.pretraining_overlap_risk!r} not in "
                f"{LEAKAGE_RISKS}")

    # Rule A: pretrained/llm require leakage block
    if m.model_class in ("pretrained_ts", "llm_based"):
        if m.leakage is None:
            err(f"{m_label}: model_class={m.model_class!r} requires "
                f"'leakage' block (pretraining_corpus + overlap_risk)")
        elif m.leakage.pretraining_overlap_risk == "high":
            warn(f"{m_label}: leakage.pretraining_overlap_risk='high' "
                 f"— should be excluded or explicitly documented")

    # Rule B: cadw_reproduced requires evaluation_scope='synthetic'
    has_repro = any(br.attribution == "cadw_reproduced"
                    for br in m.benchmark_results)
    if has_repro and m.evaluation_scope is not None:
        # v0.9.51.2: 'both' is valid — card mixes real-benchmark literature
        # entries with synthetic cadw_reproduced entries.
        if m.evaluation_scope not in ("synthetic", "both"):
            err(f"{m_label}: cadw_reproduced requires "
                f"evaluation_scope in ('synthetic', 'both'), "
                f"got {m.evaluation_scope!r}")

    # Rule C: supervised TS requires temporal_split=True
    if (m.task_type in ("forecast", "anomaly")
            and m.learning_mode == "supervised"
            and m.leakage is not None
            and m.leakage.temporal_split is False):
        err(f"{m_label}: task_type={m.task_type!r} + "
            f"learning_mode='supervised' requires temporal_split=True")


    # v0.9.208: ooc_status enum + debt => ooc_alternative (hard);
    # achievable/debt => ooc_target_version (soft-warn).
    VALID_OOC_STATUS = {"achieved", "achievable", "debt", "escape_hatch", None}
    if m.ooc_status is not None and m.ooc_status not in VALID_OOC_STATUS:
        err(f"{m_label}: ooc_status={m.ooc_status!r} not in "
            f"{sorted(s for s in VALID_OOC_STATUS if s is not None)}")
    if m.ooc_status == "debt" and not m.ooc_alternative:
        err(f"{m_label}: ooc_status=debt requires ooc_alternative")
    if m.ooc_status in ("achievable", "debt") and not m.ooc_target_version:
        warn(f"{m_label}: ooc_status={m.ooc_status} without "
             f"ooc_target_version (soft-warn; hard in v0.9.210)")
    if m.ooc_status is None and m.implementation_status.status == "verified":
        warn(f"{m_label}: verified without ooc_status "
             f"(soft-warn in v0.9.208; hard in v0.9.210)")

def _validate_model_state(m: ModelCard, m_label: str, err) -> None:
    """v0.9.87 P6: state fields validation (METHODOLOGY §7).

    Fires only if field present (backward compatible with pre-P6 cards).
    tier1_core + bounded_state=False requires tier1_core_exception.
    """
    VALID_STATE_CLASS = {
        "O(1)", "O(d)", "O(d²)", "O(d^2)", "O(batch)", "O(model)",
        "O(n)", "O(n·w)", "O(n*w)", "O(n·K)", "O(n*K)",
        "O(N·d)", "O(N*d)",
        # v0.9.99: K-axis only (cardinality). encode_categorical
        # reverse_maps and metrics tp/fp/fn are O(K), not O(n·K).
        "O(K)",
    }
    VALID_STATE_TYPE = {
        "aggregation", "iterative", "partitioned", "cross_row",
        "windowed", "elementwise", "mixed",
    }
    VALID_N_SCAL = {"constant", "linear", "quadratic", "refuse_at_guard", "bounded_by_window", "full"}

    if m.state_class is not None and m.state_class not in VALID_STATE_CLASS:
        err(f"{m_label}: state_class={m.state_class!r} not in "
            f"{sorted(VALID_STATE_CLASS)}")
    if m.state_type is not None and m.state_type not in VALID_STATE_TYPE:
        err(f"{m_label}: state_type={m.state_type!r} not in "
            f"{sorted(VALID_STATE_TYPE)}")
    if m.bounded_state_dims is not None:
        if not isinstance(m.bounded_state_dims, dict):
            err(f"{m_label}: bounded_state_dims must be dict[axis, power], "
                f"got {type(m.bounded_state_dims).__name__}")
        else:
            for axis, power in m.bounded_state_dims.items():
                if not isinstance(axis, str):
                    err(f"{m_label}: bounded_state_dims axis must be str, "
                        f"got {axis!r}")
                if not isinstance(power, int) or power < 0 or power > 4:
                    err(f"{m_label}: bounded_state_dims[{axis!r}] power "
                        f"must be int in [0, 4], got {power!r}")
    if (not isinstance(m.transient_factor, (int, float))
            or m.transient_factor < 1.0):
        err(f"{m_label}: transient_factor must be >= 1.0, "
            f"got {m.transient_factor!r}")
    if m.bounded_by_domain is not None:
        if not isinstance(m.bounded_by_domain, dict):
            err(f"{m_label}: bounded_by_domain must be dict, got "
                f"{type(m.bounded_by_domain).__name__}")
        else:
            bdd = m.bounded_by_domain
            if not isinstance(bdd.get("axis"), str) or not bdd.get("axis"):
                err(f"{m_label}: bounded_by_domain.axis must be non-empty str")
            if not isinstance(bdd.get("bound"), int) or bdd.get("bound", 0) <= 0:
                err(f"{m_label}: bounded_by_domain.bound must be positive int")
            if not isinstance(bdd.get("reason"), str) or not bdd.get("reason"):
                err(f"{m_label}: bounded_by_domain.reason must be non-empty str")
    if m.bounded_by_window is not None:
        if not isinstance(m.bounded_by_window, dict):
            err(f"{m_label}: bounded_by_window must be dict, got "
                f"{type(m.bounded_by_window).__name__}")
        else:
            bbw = m.bounded_by_window
            required_keys = ("axis", "window_param", "auto_from_guard",
                             "truncation_loss")
            for k in required_keys:
                if k not in bbw:
                    err(f"{m_label}: bounded_by_window missing key {k!r}")
            # v0.9.192 (DEC-074): applies_to — optional scope. "all" (default)
            # or "params=<value>" (partial — only that params mode is bounded).
            applies_to = bbw.get("applies_to")
            if applies_to is not None and not isinstance(applies_to, str):
                err(f"{m_label}: bounded_by_window.applies_to must be str "
                    f"(e.g. 'all' or 'params=manual'), got "
                    f"{type(applies_to).__name__}")
            if "axis" in bbw and not isinstance(bbw["axis"], str):
                err(f"{m_label}: bounded_by_window.axis must be str")
            if "window_param" in bbw and not isinstance(bbw["window_param"], str):
                err(f"{m_label}: bounded_by_window.window_param must be str")
            if "auto_from_guard" in bbw and not isinstance(bbw["auto_from_guard"], bool):
                err(f"{m_label}: bounded_by_window.auto_from_guard must be bool")
            if "truncation_loss" in bbw and not isinstance(bbw["truncation_loss"], str):
                err(f"{m_label}: bounded_by_window.truncation_loss must be str")

    if m.bounded_state is not None and not isinstance(m.bounded_state, bool):
        err(f"{m_label}: bounded_state must be bool, "
            f"got {type(m.bounded_state).__name__}")
    if m.n_scalability is not None and m.n_scalability not in VALID_N_SCAL:
        err(f"{m_label}: n_scalability={m.n_scalability!r} not in "
            f"{sorted(VALID_N_SCAL)}")
    if m.streaming_strategy is not None and not isinstance(
            m.streaming_strategy, (str, dict)):
        err(f"{m_label}: streaming_strategy must be str or dict, "
            f"got {type(m.streaming_strategy).__name__}")
    if m.primitive_reuse is not None and not isinstance(
            m.primitive_reuse, list):
        err(f"{m_label}: primitive_reuse must be list, "
            f"got {type(m.primitive_reuse).__name__}")
    if m.tier1_core_exception is not None and not isinstance(
            m.tier1_core_exception, str):
        err(f"{m_label}: tier1_core_exception must be str, "
            f"got {type(m.tier1_core_exception).__name__}")
    # v0.9.89: requires_torch is exclusive with verified/ref_ready
    if m.implementation_status.requires_torch and \
       m.implementation_status.verified_in_cadw:
        err(f"{m_label}: requires_torch and verified_in_cadw mutually "
            f"exclusive (cadw_torch/ is optional dep)")
    if m.implementation_status.requires_torch and \
       m.implementation_status.reference_impl_ready:
        err(f"{m_label}: requires_torch and reference_impl_ready mutually "
            f"exclusive")
    # v0.9.89: reference_impl_ready means impl lives in .pingis/impl/,
    # not cadw/. cadw_module/cadw_function must be empty.
    if m.implementation_status.reference_impl_ready:
        if m.cadw_module or m.cadw_function:
            err(f"{m_label}: reference_impl_ready=True requires empty "
                f"cadw_module/cadw_function (got {m.cadw_module!r}/"
                f"{m.cadw_function!r}); use verified_in_cadw after integration")
        if m.implementation_status.verified_in_cadw:
            err(f"{m_label}: reference_impl_ready and verified_in_cadw "
                f"are mutually exclusive")
    # v0.9.177 (DEC-067, G14): verified + ram_formula => min_ram_formula.
    # Skips: min_ram_pending marker set (refactor deferred).
    if (m.implementation_status.status == "verified"
            and m.ram_formula
            and not m.min_ram_formula
            and not m.min_ram_pending):
        err(f"{m_label}: verified + ram_formula present requires "
            f"min_ram_formula (v0.9.177 G14). Run migrate_min_ram.py "
            f"--pilot {m.name}, or set # min_ram_pending: <reason>.")

    # METHODOLOGY §10 / DEC-011: tier1_core + bounded_state:false
    # requires EITHER tier1_core_exception (legacy text) OR
    # bounded_by_domain (structured, preferred).
    has_exception = bool((m.tier1_core_exception or "").strip())
    has_bdd = isinstance(m.bounded_by_domain, dict) and bool(
        m.bounded_by_domain.get("reason"))
    if (m.tier_level == "tier1_core"
            and m.bounded_state is False
            and not has_exception
            and not has_bdd):
        err(f"{m_label}: tier_level='tier1_core' + bounded_state=False "
            f"requires tier1_core_exception (legacy) or "
            f"bounded_by_domain (DEC-011, METHODOLOGY §10)")


def validate_matrix(
    sections: list[Section],
    benchmarks: Benchmarks,
    *,
    raise_on_error: bool = True,
) -> list[tuple[str, str]]:
    """Return list of (severity, message) issues. severity ∈ {ERROR, WARN}.

    If raise_on_error=True and any ERROR present, raise MatrixError.
    """
    issues: list[tuple[str, str]] = []

    def err(msg: str) -> None:
        issues.append(("ERROR", msg))

    def warn(msg: str) -> None:
        issues.append(("WARN", msg))

    for sec in sections:
        label = sec.section
        is_transformer_sec = (sec.name == "Scalers")
        seen_subtype_ids: set[str] = set()
        for st in sec.subtypes:
            st_label = f"{label}.{st.id}"
            if st.id in seen_subtype_ids:
                err(f"{st_label}: duplicate subtype id in section")
            seen_subtype_ids.add(st.id)

            # --- benchmarks exist in registry + url matches ---
            for b in st.benchmarks:
                if b.url == "internal":
                    continue
                if b.name not in benchmarks.benchmarks:
                    err(f"{st_label}: benchmark {b.name!r} not in benchmarks.yaml")
                else:
                    reg = benchmarks.benchmarks[b.name]
                    for m in b.metrics:
                        if m not in reg.metrics:
                            warn(f"{st_label}: metric {m!r} not in "
                                 f"benchmarks.yaml[{b.name}].metrics "
                                 f"(allowed: {reg.metrics})")

            # --- models ---
            tiers_present = {m.tier for m in st.models}
            if "baseline" not in tiers_present:
                err(f"{st_label}: no 'baseline' model (need >=1)")
            if not is_transformer_sec and "sota" not in tiers_present:
                err(f"{st_label}: no 'sota' model (need >=1)")

            model_names = {m.name for m in st.models}
            for m in st.models:
                m_label = f"{st_label}.{m.name}"
                if m.tier not in TIERS:
                    err(f"{m_label}: tier={m.tier!r} not in {TIERS}")
                if m.tier_level not in TIER_LEVELS:
                    err(f"{m_label}: tier_level={m.tier_level!r} not in {TIER_LEVELS}")
                for r in m.roles:
                    if r not in ROLES:
                        err(f"{m_label}: role {r!r} not in ROLES {ROLES}")
                if not m.purpose:
                    err(f"{m_label}: empty purpose")
                if not m.real_life_examples:
                    warn(f"{m_label}: no real_life_examples")
                _validate_model_v03(m, m_label, err, warn)
                _validate_model_state(m, m_label, err)
                for br in m.benchmark_results:
                    if br.benchmark not in benchmarks.benchmarks:
                        err(f"{m_label}: benchmark {br.benchmark!r} "
                            f"not in benchmarks.yaml")
                    _validate_benchmark_result(br, m, m_label, err)

            # --- metrics ---
            anchor_count = 0
            metric_names = {m.name for m in st.metrics}
            for mc in st.metrics:
                if mc.combination not in COMBINATION:
                    err(f"{st_label}.{mc.name}: combination={mc.combination!r} "
                        f"not in {COMBINATION}")
                if mc.direction not in DIRECTIONS:
                    err(f"{st_label}.{mc.name}: direction={mc.direction!r} "
                        f"not in {DIRECTIONS}")
                if mc.combination == "anchor":
                    anchor_count += 1
                    if not mc.special:
                        err(f"{st_label}.{mc.name}: anchor metric lacks "
                            f"'special' field (required for anchor)")
                    if getattr(mc, "not_implemented_in_cadw", False):
                        warn(
                            f"{st_label}.{mc.name}: anchor metric is "
                            f"not_implemented_in_cadw — subtype has no "
                            f"computable anchor metric in CADW; benchmark "
                            f"values in model cards were sourced "
                            f"externally (TSB-AD/UCR/etc)")
            if not is_transformer_sec and anchor_count != 1:
                err(f"{st_label}: exactly one anchor metric required, "
                    f"found {anchor_count}")

            # --- ensemble rules ---
            for idx, rule in enumerate(st.ensemble_recommendation):
                r_label = f"{st_label}.ensemble[{idx}]"
                # roles in ensemble must be in enum
                for r in rule.roles:
                    if r not in ROLES:
                        err(f"{r_label}: role {r!r} not in ROLES")
                # models referenced must exist
                for mn in rule.models:
                    if mn not in model_names:
                        err(f"{r_label}: model {mn!r} not in {st_label}.models")
                # non-verified models must not be recommended
                for mn in rule.models:
                    card = next((m for m in st.models if m.name == mn), None)
                    if card is None:
                        continue
                    if (not card.implementation_status.verified_in_cadw
                            and not card.implementation_status.verified_by_agent):
                        err(f"{r_label}: model {mn!r} has no "
                            f"verified_in_cadw/verified_by_agent — "
                            f"must not be in ensemble_recommendation")
                # role overlap within ensemble <= max_per_role
                role_counts: dict[str, int] = {}
                for mn in rule.models:
                    card = next((m for m in st.models if m.name == mn), None)
                    if card is None:
                        continue
                    for r in card.roles:
                        role_counts[r] = role_counts.get(r, 0) + 1
                for r, cnt in role_counts.items():
                    if cnt > rule.max_per_role:
                        err(f"{r_label}: role {r!r} appears on {cnt} "
                            f"models > max_per_role={rule.max_per_role}")

            if not st.ensemble_recommendation:
                warn(f"{st_label}: no ensemble_recommendation")

    if raise_on_error and any(sev == "ERROR" for sev, _ in issues):
        raise MatrixError(issues)
    return issues


def format_issues(issues: list[tuple[str, str]]) -> str:
    if not issues:
        return "(no issues)"
    return "\n".join(f"[{sev}] {msg}" for sev, msg in issues)
