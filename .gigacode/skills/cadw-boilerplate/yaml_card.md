# YAML Card Template

Generate or fill a ML tools YAML card in `docs/ml_tools/<section>_<name>.yaml`.

## Schema Reference

All fields are defined in `docs/ml_tools/schema.py` (ModelCard dataclass).
Validator runs via `tests/test_ml_tools_schema.py`.

## Required Fields

Every card MUST have:
- `name` — algorithm name
- `tier` — tier1_core | tier2_wrapper | tier3_export
- `tier_level` — baseline | best | ensemble
- `implementation_status` — one of: verified_in_cadw, verified_by_agent, described_only, not_implemented_in_cadw
- `roles` — at least one from enums.py
- `purpose` — one-line description
- `real_life_examples` — at least one
- `config` — hyperparameters with defaults
- `benchmark_results` — at least one result

## Template

```yaml
# docs/ml_tools/<section>_<name>.yaml

section: "<Section>"
name: "<Section Name>"

subtypes:
  - id: "<subtype_id>"
    name: "<Subtype Name>"
    description: "<one-line description>"
    real_life:
      - "<example 1>"
      - "<example 2>"

    benchmarks:
      - name: "<benchmark_name>"
        url: "<leaderboard_url>"
        metrics:
          - "<metric1>"
          - "<metric2>"

    models:
      - name: "<ModelName>"
        tier: "<tier>"
        tier_level: "<tier_level>"
        implementation_status:
          verified_in_cadw: <true|false>
          verified_by_agent: <true|false>
          described_only: <true|false>
          not_implemented_in_cadw: <true|false>
          # Optional (v0.9.89+):
          reference_impl_ready: <true|false>
          requires_torch: <true|false>
          # Optional (v0.9.103+):
          status: "<draft|verified|tier1_core_exception|None>"
          draft_reason: "<reason if draft>"
        roles:
          - "<role1>"
          - "<role2>"
        purpose: "<one-line purpose>"
        real_life_examples:
          - "<example 1>"
          - "<example 2>"
          - "<example 3>"
        config:
          <param1>: <default1>
          <param2>: <default2>
        benchmark_results:
          - benchmark: "<benchmark_name>"
            benchmark_url: "<url_or_path>"
            algorithm: "<algorithm_name>"
            algorithm_source_url: "<paper_or_code_url>"
            algorithm_source_kind: "<paper|code|docs|pseudocode|description>"
            attribution: "<literature|cadw_reproduced|cadw_measured>"
            # If cadw_reproduced:
            # reproduces: "<literature_algorithm_name>"
            task_type: "<task_type>"
            n_datasets: <n>
            metric: "<metric>"
            value: <float>
            std: <float>  # if n_datasets >= 2
            note: "<explanation>"
        # Optional (v0.9.50+):
        cadw_module: "cadw.ml.<module>"
        cadw_function: "<ClassName>"
        architecture_pattern: "<A|C|B-stateless|B-stateful>"
        step_class: "<StepClassName>"
        step_module: "cadw.steps.<module>"
        # Optional (v0.9.51.1):
        task_family: "<family>"
        task_type: "<type>"
        model_class: "<class>"
        learning_mode: "<mode>"
        anomaly_type: "<type>"
        domain:
          - "<domain1>"
        data_modality: "<modality>"
        source_library: "<library>"
        library_benchmark: "<benchmark>"
        reference_implementation: <true|false>
        evaluation_scope: "<synthetic|real|both>"
        leakage:
          pretraining_corpus: "<corpus>"
          pretraining_overlap_risk: "<low|medium|high|unknown>"
          temporal_split: <true|false|None>
          target_leakage_checked: <true|false|None>
          notes: "<notes>"
        coverage: "<coverage>"
        pareto_axes:
          - "<axis1>"
        # Optional (v0.9.87): OOC state taxonomy
        state_class: "<state_class>"
        state_type: "<state_type>"
        bounded_state: <true|false>
        n_scalability: "<constant|bounded_by_window|refuse_at_guard>"
        streaming_strategy:
          fit: "<fit_strategy>"
          predict: "<predict_strategy>"
        primitive_reuse:
          - "<primitive1>"
          - "<primitive2>"
        # Optional (v0.9.135):
        depends_on:
          - "cadw.ops.<module>.<function>"
        depends_on_status: "<planned|resolved>"
        # Optional (v0.9.137):
        fit_batched: <true|false|None>
        predict_batched: <true|false|None>
        # Optional (v0.9.162):
        not_a_model: <true|false>
        # Optional (v0.9.167):
        cross_ref: "<section.card>"  # if duplicate
        # Optional (v0.9.208): OOC status
        ooc_status: "<achieved|achievable|debt|escape_hatch|None>"
        ooc_strategy: "<narrative>"
        ooc_target_version: "<version>"
        ooc_alternative: "<alternative>"
        # Optional (v0.9.175): RAM formula
        ram_formula: "<formula>"
        min_ram_formula: "<formula>"
        min_ram_evidence:
          "<axis>": "<evidence>"
        min_ram_pending: "<pending>"
        formula_evidence:
          "<term>": "<file:line>"
        # Optional (v0.9.175): bounded_by_domain
        bounded_by_domain:
          "<axis>":
            bound: <int>
            reason: "<reason>"
        # Optional (v0.9.176): bounded_by_window
        bounded_by_window:
          axis: "<n>"
          window_param: "<param>"
          auto_from_guard: <true|false>
          truncation_loss: "<loss>"
        transient_factor: <float>
        tier1_core_exception: "<reason if tier1_core + bounded_state:false>"

    metrics:
      - name: "<metric_name>"
        combination: "<min|max>"
        direction: "<higher_is_better|lower_is_better>"
        responsibility: "<responsibility>"
        special: "<special>"
        not_implemented_in_cadw: <true|false>

    ensemble_recommendation:
      - roles:
          - "<role1>"
        models:
          - "<model1>"
          - "<model2>"
        max_per_role: <n>
        note: "<note>"
```

## Attribution Rules

| Attribution | Algorithm prefix | Benchmark | reproduces |
|-------------|-----------------|-----------|------------|
| `literature` | NOT `cadw.*` | Any | Must NOT be set |
| `cadw_reproduced` | Must be `cadw.*` | Any | Required (names literature algo) |
| `cadw_measured` | Must be `cadw.*` | Must be `cadw_internal` | Not allowed |

## Anchor Rules

Every section MUST have:
- **1 baseline** model (simple, well-understood)
- **1 SOTA** model (best performance)
- At least one **anchor** metric that both models are compared on

## Quick Fill Checklist

Before saving a YAML card:
- [ ] `name` is unique within section
- [ ] `tier` ∈ {tier1_core, tier2_wrapper, tier3_export}
- [ ] `tier_level` ∈ {baseline, best, ensemble}
- [ ] Exactly ONE of: verified_in_cadw, verified_by_agent, described_only, not_implemented_in_cadw
- [ ] `roles` has at least one valid role from enums.py
- [ ] `benchmark_results` has at least one entry
- [ ] Each benchmark_result has BOTH `benchmark_url` and `algorithm_source_url`
- [ ] `cadw_reproduced` entries have `reproduces` field
- [ ] `std` requires `n_datasets >= 2`
- [ ] If `verified_in_cadw: true` → `architecture_pattern` is set
- [ ] If `ooc_status: debt` → `ooc_alternative` is set
- [ ] Run validator: `pytest -q tests/test_ml_tools_schema.py`
