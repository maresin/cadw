"""G2: models that iterate batches must call a primitive.

Flags fit()/fit_transform() bodies that contain a for-loop over
_iter_filtered_batches (or _iter_arrow_batches) but do not call any of:
    reduce, sort, external_sort, hash_shuffle, groupby_aggregate, ReduceOp.reduce

Whitelist:
  - StatelessTransformer subclasses (no data pass)
  - functions with <=3 statements (thin wrappers over helpers)
  - explicit per-function skip in _SKIP
  - _test_steps/* excluded for now (test-only composite)

Rationale: naive reimplementation (np.mean over batches, manual Welford
in Python loops) bypasses OOC guarantees; primitives are the ONLY correct
way to do full-pass aggregation. See docs/ml_tools/PRIMITIVES_AND_PRINCIPLES.md §1.4, §6.

Companion gates: test_primitive_reuse.py (G1, n-sized allocs),
test_guard_before_alloc.py (G2 guard order),
test_arrow_call_memory_guard.py (Arrow calls).
"""
from __future__ import annotations

import ast
from pathlib import Path

import pytest

CADW = Path(__file__).parent.parent / "cadw"
ROOT = Path(__file__).parent.parent

PRIMITIVE_CALLS = {
    # Reduce / Sort / HashShuffle composition
    "reduce", "sort", "external_sort", "hash_shuffle",
    "groupby_aggregate", "dedup",
    # Streaming sampling / disk-spill primitives (Pattern #3 per
    # PRIMITIVES_AND_PRINCIPLES §5; SpillDir + memmap = random-access
    # disk-backed OOC, no RAM-vs-n growth)
    "reservoir_sample", "SpillDir", "knn_query_stream", "memmap",
    # Arrow-native groupby (equivalent to HashShuffle + Reduce at
    # pyarrow level; used by fairness etc. for per-group aggregates)
    "group_by",
}
ITER_METHODS = {"_iter_filtered_batches", "_iter_arrow_batches"}

# Functions that are legitimately primitive-free (populated as audit proceeds).
# Format: "relative/path.py::function_name" -> reason string.
_SKIP: dict[str, str] = {
    # --- BASELINE violations (gate is pre-existing; refactor pending) ---
    # Each entry MUST reference a backlog item. Remove entry when fixed;
    # test will then fail until primitive is used.

    # Manual XTX-like accumulation. Should be ReduceOp-composed
    # (like XTXOp). Batch order preserved, so primitive-compatible.
    "cadw/ts/bvar.py::fit":  "BACKLOG-BVAR-1: manual XTX loop -> ReduceOp",
    "cadw/ts/vecm.py::fit":  "BACKLOG-VECM-1: manual M00..M22 -> ReduceOp",

    # Manual unique-group collection via to_pylist() loop.
    "cadw/ts/thf.py::fit":   "BACKLOG-THF-1: to_pylist unique -> ReduceOp(SET)",

    # n-sized output (n x n_components ndarray) — leaf-layer per
    # PRIMITIVE_CARD_SPEC §3. Caller materializes; documented API.
    "cadw/ml/nystroem.py::fit_transform":
        "leaf-layer: returns (n x k) ndarray; caller responsibility",
    "cadw/ml/geo.py::fit": "BACKLOG-REDUCE-GEO-1",
    "cadw/ml/importance.py::fit": "BACKLOG-REDUCE-IMPORTANCE-1",
    "cadw/ml/bimax.py::fit": "BACKLOG-REDUCE-BIMAX-1",
    "cadw/ml/meta_learners.py::fit": "BACKLOG-REDUCE-META-1: group counts via ReduceOp",
    # fit() is a thin wrapper; module-level _fit_drift uses external_sort
    # (KS) / ReduceOp (t/cuped). G2 AST is single-function; inter-procedural
    # check deferred. No actual primitive debt.
    "cadw/ml/drift.py::fit": "verified: _fit_drift uses external_sort/Reduce (inter-proc)",
    # fit() is thin wrapper; fit_stratified_split delegates to
    # cadw.cv.KFold (streaming splitmix64, O(batch) RAM, no
    # persistent n-sized state). G2 AST is single-function.
    "cadw/ml/stratified_split.py::fit": "verified: KFold streaming (inter-proc)",
}


def _walk_targets():
    for sub in ("ml", "ts"):
        for p in sorted((CADW / sub).rglob("*.py")):
            if "__pycache__" in p.parts:
                continue
            yield p
    for p in (CADW / "scalers.py",):
        if p.exists():
            yield p


def _iter_functions(tree):
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            yield node


def _iterates_batches(fn: ast.FunctionDef) -> bool:
    for n in ast.walk(fn):
        if (isinstance(n, ast.Call)
                and isinstance(n.func, ast.Attribute)
                and n.func.attr in ITER_METHODS):
            return True
        if (isinstance(n, ast.Attribute) and n.attr in ITER_METHODS):
            return True
    return False


def _calls_primitive(fn: ast.FunctionDef) -> bool:
    for n in ast.walk(fn):
        if not isinstance(n, ast.Call):
            continue
        f = n.func
        name = None
        if isinstance(f, ast.Name):
            name = f.id
        elif isinstance(f, ast.Attribute):
            name = f.attr
        if name in PRIMITIVE_CALLS:
            return True
    return False


def _is_thin(fn: ast.FunctionDef) -> bool:
    return len(fn.body) <= 3


def _is_fit(fn_name: str) -> bool:
    return fn_name in ("fit", "fit_transform", "fit_iter")


@pytest.mark.parametrize(
    "path", list(_walk_targets()),
    ids=lambda p: str(p.relative_to(CADW)),
)
def test_g2_models_use_primitives(path):
    """G2: fit() that iterates batches must call a primitive."""
    src = path.read_text()
    try:
        tree = ast.parse(src)
    except SyntaxError as e:
        pytest.fail(f"{path.relative_to(ROOT)}: syntax error {e}")

    rel = str(path.relative_to(ROOT))
    violations: list[tuple[str, int]] = []

    # Per-class _layer: skip non-batch (window/intrinsic) — see
    # PRIMITIVE_CARD_SPEC §3 (batch = OOC; leaf/intrinsic = caller owns).
    class_layers = _class_layer_map(tree)

    for fn in _iter_functions(tree):
        if not _is_fit(fn.name):
            continue
        key = f"{rel}::{fn.name}"
        if key in _SKIP:
            continue
        if _is_thin(fn):
            continue
        if not _iterates_batches(fn):
            continue
        if _calls_primitive(fn):
            continue
        if _uses_sort_backed_method(fn):
            continue
        # _layer != "batch" -> intrinsic/window, G2 not applicable
        owner_layer = _enclosing_class_layer(tree, fn)
        if owner_layer and owner_layer != "batch":
            continue
        violations.append((fn.name, fn.lineno))

    assert not violations, (
        f"{rel}: fit() iterates batches without a primitive. "
        f"Violations: {violations}. Use reduce / sort / hash_shuffle / "
        f"groupby_aggregate. See PRIMITIVES_AND_PRINCIPLES §1.4. "
        f"If this is a thin helper, name it differently or add to _SKIP."
    )


def _class_layer_map(tree) -> dict:
    """Map class name -> _layer value (AST literal or missing -> None)."""
    out = {}
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            layer = None
            for item in node.body:
                if (isinstance(item, ast.Assign)
                    and len(item.targets) == 1
                    and isinstance(item.targets[0], ast.Name)
                    and item.targets[0].id == "_layer"
                    and isinstance(item.value, ast.Constant)
                    and isinstance(item.value.value, str)):
                    layer = item.value.value
                    break
            if layer:
                out[node.name] = layer
    return out


def _enclosing_class_layer(tree, fn) -> str | None:
    """Return _layer of nearest enclosing class, or None if not in class."""
    layers = _class_layer_map(tree)
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            for item in node.body:
                if item is fn and node.name in layers:
                    return layers[node.name]
    return None


def _uses_sort_backed_method(fn: ast.FunctionDef) -> bool:
    """Allow df.quantile / df.sort_values (Sort-backed public API)."""
    SORT_BACKED = {"quantile", "sort_values", "median"}
    for n in ast.walk(fn):
        if (isinstance(n, ast.Call)
                and isinstance(n.func, ast.Attribute)
                and n.func.attr in SORT_BACKED):
            return True
    return False
