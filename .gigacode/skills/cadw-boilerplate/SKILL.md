---
name: cadw-boilerplate
description: Generate skeleton code for CADW components. Use when the user wants to create a new ML model (cadw/ml/), DataFrame method (cadw/dataframe/), pipeline step (cadw/steps/), or fill a YAML card (docs/ml_tools/).
---

# cadw-boilerplate — Generate skeleton code for CADW components

**Type:** bundled skill
**Trigger:** When the user wants to create a new ML model, DataFrame method, pipeline step, or YAML card.

## Purpose

Generate correct, constitution-compliant skeleton code for CADW components. Templates enforce:
- R1-R7 hard requirements
- Five patterns (§3 of constitution)
- Gate compliance (G1–G18)
- Schema validation (schema.py)
- Test structure

## Usage

```
skill: "cadw-boilerplate"
args: "<type> <name> [options]"
```

### Supported types

| Type | Description | Output |
|------|-------------|--------|
| `ml_model` | New ML algorithm | `cadw/ml/<name>.py` + test skeleton + gate checklist |
| `df_method` | New CadwDataFrame method | Mixin file + test skeleton |
| `step` | New pipeline step | Step class + serialization tests |
| `yaml_card` | ML tools YAML card | `docs/ml_tools/<section>_<name>.yaml` |

## Templates

Each type has a detailed template in its own file:
- `ml_model.md` — ML model template
- `df_method.md` — DataFrame method template
- `step_primitive.md` — Step primitive template
- `yaml_card.md` — YAML card template

## Rules

1. **Read first:** always read the target file if it exists (don't overwrite).
2. **Pattern selection:** before writing, determine which of the 5 patterns (§3 of briefing) applies.
3. **Guard before alloc:** every allocation must have `check_state` or `check_batch` BEFORE it.
4. **Return types:** `CadwDataFrame` (if facade) or `AutoResult`/`AutoArrayResult` (if direct). Never `pa.Table` or `np.ndarray` for O(n) results.
5. **Tests:** every component needs ≥8 tests including gate compliance.
6. **YAML card:** every ML model needs a card in `docs/ml_tools/` with roles, purpose, benchmarks.

## When to use

- User says "create a new model for X"
- User says "add df.method() for X"
- User says "implement a step for X"
- User says "fill a YAML card for X"
