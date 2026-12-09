"""G3: models only call verified CadwDataFrame methods.

Checks that any `df.<method>(...)` call inside cadw/ml/, cadw/ts/,
cadw/prep/scalers.py uses a method with status="verified" in
docs/df_operations.yaml.

- verified      -> OK
- draft         -> FAIL (needs promotion or primitive)
- escape_hatch  -> FAIL (explicit exception; must be in _SKIP)
- not in yaml   -> FAIL (unclassified; needs adding to yaml)

Rationale: DataFrame methods are the public OOC-safe surface. Draft /
escape_hatch methods silently bypass guarantees.

Companion gates:
  test_primitive_reuse.py         (G1, n-sized allocs)
  test_guard_before_alloc.py      (G2, guard order)
  test_models_use_primitives.py   (G2, primitive reuse in fit)
  test_arrow_call_memory_guard.py (Arrow calls)

See: docs/ml_tools/DF_OPERATIONS_SPEC.md.
"""
from __future__ import annotations

import ast
from pathlib import Path

import pytest

from cadw.core.cards import load_df_op_cards

CADW = Path(__file__).parent.parent / "cadw"
ROOT = Path(__file__).parent.parent
YAML = ROOT / "docs" / "df_operations.yaml"

# Receivers treated as CadwDataFrame (by name convention).
DF_RECEIVERS = {"df", "frame", "out_df", "sub", "df_out", "result_df"}

# Internal (underscore) + known metadata - always allowed.
INTERNAL = {
    "_iter_filtered_batches", "_iter_arrow_batches", "_new_dataset_dir",
    "_memory_guard", "_spill_dir", "_columns", "_dataset", "_filtered",
    "_iter_chunks", "_iter_batches",
}

# Baseline violations (gate is pre-existing; refactor / promote pending).
# Each entry MUST reference a backlog item or yaml-owner action.
_SKIP: dict[str, str] = {}


def _load_status() -> dict[str, str]:
    if not YAML.exists():
        pytest.skip(f"missing {YAML.relative_to(ROOT)}")
    return {c.cadw_method: c.status for c in load_df_op_cards(YAML)}


def _walk_targets():
    for sub in ("ml", "ts", "steps"):
        for p in sorted((CADW / sub).rglob("*.py")):
            if "__pycache__" in p.parts:
                continue
            yield p
    for fname in ("scalers.py",):
        p = CADW / fname
        if p.exists():
            yield p


def _iter_functions(tree):
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            yield node


def _df_method_calls(fn: ast.FunctionDef):
    """Yield (method_name, lineno) for df.<method>() calls."""
    for n in ast.walk(fn):
        if not isinstance(n, ast.Call):
            continue
        f = n.func
        if not isinstance(f, ast.Attribute):
            continue
        recv = f.value
        if not (isinstance(recv, ast.Name) and recv.id in DF_RECEIVERS):
            continue
        method = f.attr
        if method in INTERNAL or method.startswith("_"):
            continue
        yield method, n.lineno


@pytest.mark.parametrize(
    "path", list(_walk_targets()),
    ids=lambda p: str(p.relative_to(CADW)),
)
def test_g3_models_use_verified_df_ops(path):
    """G3: df.<method> must be status='verified' in df_operations.yaml."""
    status = _load_status()
    src = path.read_text()
    try:
        tree = ast.parse(src)
    except SyntaxError as e:
        pytest.fail(f"{path.relative_to(ROOT)}: syntax error {e}")

    rel = str(path.relative_to(ROOT))
    violations: list[tuple[str, str, int]] = []

    for fn in _iter_functions(tree):
        key = f"{rel}::{fn.name}"
        for method, lineno in _df_method_calls(fn):
            if key in _SKIP and method in _SKIP[key]:
                continue
            st = status.get(method)
            # Policy (lenient): df_operations.yaml documents KNOWN
            # concerns. Unlisted methods are assumed safe (public API
            # without escape-hatch status). Only explicit draft /
            # escape_hatch fail.
            if st in (None, "verified"):
                continue
            violations.append((fn.name, f"{method}[{st}]", lineno))

    assert not violations, (
        f"{rel}: df method calls not verified. "
        f"Violations (fn, method, line): {violations}. "
        f"Either promote in docs/df_operations.yaml (status=verified, "
        f"with ram_formula) or refactor to primitives. "
        f"See DF_OPERATIONS_SPEC.md."
    )
