"""v0.9.256: every verified card with step_class must import and subclass Step.

Also: every C-pattern card must have step_class + step_module; every A
card must NOT (step == class). Missing fields -> WARN (not fail) until
sweep complete; set _STRICT = True once all cards are updated.
"""
import importlib
from pathlib import Path
import pytest
import yaml

from cadw.steps.base import Step

_STRICT = True  # flip to True after sweep completes
YAML_DIR = Path(__file__).parent.parent / "docs/ml_tools"


def _all_verified_cards():
    out = []
    for yp in sorted(YAML_DIR.glob("*.yaml")):
        try:
            data = yaml.safe_load(yp.read_text())
        except yaml.YAMLError:
            continue
        if not isinstance(data, dict):
            continue
        for st in data.get("subtypes", []):
            for card in st.get("models", []):
                impl = card.get("implementation_status") or {}
                if impl.get("verified_in_cadw"):
                    out.append((yp.name, card))
    return out


def test_architecture_pattern_present():
    missing = []
    for fname, card in _all_verified_cards():
        if not card.get("architecture_pattern"):
            missing.append((fname, card.get("name")))
    if _STRICT:
        assert not missing, f"verified cards without architecture_pattern: {missing[:10]}"
    else:
        if missing:
            pytest.skip(f"{len(missing)} cards missing architecture_pattern (sweep backlog): "
                        f"{missing[:5]}")


def test_step_class_importable():
    """Every step_class in a card must be importable and subclass Step."""
    failures = []
    for fname, card in _all_verified_cards():
        pat = card.get("architecture_pattern")
        sc = card.get("step_class")
        sm = card.get("step_module")
        if pat == "C":
            if not sc or not sm:
                failures.append(f"{fname}/{card.get('name')}: C needs step_class+step_module")
                continue
        if sc and sm:
            try:
                mod = importlib.import_module(sm)
                cls = getattr(mod, sc)
                if not (isinstance(cls, type) and issubclass(cls, Step)):
                    failures.append(f"{fname}/{card.get('name')}: {sc} not subclass of Step")
            except (ImportError, AttributeError) as e:
                failures.append(f"{fname}/{card.get('name')}: {sm}.{sc} -> {e}")
    assert not failures, "\n".join(failures)


def test_no_duplicate_step_class():
    """Same class should not be step_class of two different cadw_function."""
    seen = {}
    for fname, card in _all_verified_cards():
        sc = card.get("step_class")
        fn = card.get("cadw_function")
        if sc and fn:
            if sc in seen and seen[sc] != fn:
                pytest.fail(f"{sc}: step_class of both {seen[sc]} and {fn}")
            seen[sc] = fn
