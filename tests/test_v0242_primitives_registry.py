"""v0.9.242: primitives used by scalers/linear are registered in PRIMITIVES.yaml."""
import sys
from pathlib import Path
import yaml


def _load_primitive_names():
    p = Path(__file__).parent.parent / "docs/ml_tools/PRIMITIVES.yaml"
    assert p.exists(), f"PRIMITIVES.yaml missing at {p}"
    data = yaml.safe_load(p.read_text())
    return {item["name"] for item in data.get("primitives", [])}


def test_numeric_stats_registered():
    names = _load_primitive_names()
    assert "_numeric_stats" in names, (
        f"_NumericStatsOp (used by 4 scalers) not registered; have: {sorted(names)}"
    )


def test_xtx_registered():
    names = _load_primitive_names()
    assert "xtx" in names, "XTXOp (fit_linear default) not registered"


def test_center_reduce_registered():
    names = _load_primitive_names()
    assert "_center_reduce" in names, "_CenterReduceOp (fit_linear sgd) not registered"


def test_linear_regressor_card():
    """v0.9.253: fit_linear card moved to L_regression.yaml (was A_classification.Ridge)."""
    p = Path(__file__).parent.parent / "docs/ml_tools/L_regression.yaml"
    assert p.exists(), f"L_regression.yaml missing at {p}"
    data = yaml.safe_load(p.read_text())
    for subtype in data.get("subtypes", []):
        for m in subtype.get("models", []):
            if m.get("name") == "fit_linear":
                assert m.get("cadw_function") == "fit_linear"
                pr = set(m.get("primitive_reuse", []))
                assert "reduce" in pr
                assert "xtx" in pr
                assert m.get("state_formula"), "state_formula missing"
                return
    assert False, "fit_linear card not found in L_regression.yaml"


def test_linear_regressor_not_duplicated():
    """v0.9.253: fit_linear cadw_function defined exactly once across yaml files."""
    root = Path(__file__).parent.parent / "docs/ml_tools"
    hits = [f.name for f in root.glob("*.yaml")
            if "cadw_function: fit_linear\n" in f.read_text()]
    assert len(hits) == 1, f"fit_linear defined in multiple yamls: {hits}"


def test_resolve_solver_no_d1000_shortcut():
    """v0.9.242: d<=1000 shortcut removed; budget check applies universally."""
    import inspect
    from cadw.ml.linear import _resolve_solver
    src = inspect.getsource(_resolve_solver)
    assert "d <= 1000" not in src, (
        "_resolve_solver still has d<=1000 shortcut; budget check skipped for small d"
    )
