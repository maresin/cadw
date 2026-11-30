"""Audit architecture_pattern coverage across verified YAML cards.

Usage:
    PYTHONPATH=. uv run python scripts/audit_architecture.py
    PYTHONPATH=. uv run python scripts/audit_architecture.py --missing
    PYTHONPATH=. uv run python scripts/audit_architecture.py --consistency
    PYTHONPATH=. uv run python scripts/audit_architecture.py --all
"""
import argparse
import importlib
from pathlib import Path
import yaml

YAML_DIR = Path(__file__).parent.parent / "docs/ml_tools"
ARCH_PATTERNS = {"A", "C", "B-stateless", "B-stateful"}


def _cards(include_unverified=False):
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
                if not include_unverified and not impl.get("verified_in_cadw"):
                    continue
                yield yp.name, card


def _check_consistency(fname, card, errors, warnings):
    name = card.get("name")
    pat = card.get("architecture_pattern") or ""
    sc = card.get("step_class") or ""
    sm = card.get("step_module") or ""
    label = f"{fname}::{name}"

    if pat and pat not in ARCH_PATTERNS:
        errors.append(f"{label}: pattern={pat!r} invalid")
        return
    if pat == "C":
        if not sc:
            errors.append(f"{label}: C without step_class")
        if not sm:
            errors.append(f"{label}: C without step_module")
    if pat == "A" and sc:
        warnings.append(f"{label}: A with step_class={sc!r}")
    if sc and not sm:
        errors.append(f"{label}: step_class without step_module")
    if sm and not sc:
        errors.append(f"{label}: step_module without step_class")
    if sc and sm:
        try:
            mod = importlib.import_module(sm)
            if not hasattr(mod, sc):
                errors.append(f"{label}: {sm}.{sc} not found")
        except ImportError as e:
            warnings.append(f"{label}: import {sm}: {e}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--missing", action="store_true")
    ap.add_argument("--consistency", action="store_true")
    ap.add_argument("--all", action="store_true")
    args = ap.parse_args()

    total = have_pattern = have_step = have_mod = 0
    missing = []
    errors, warnings = [], []

    for fname, card in _cards(include_unverified=args.all):
        total += 1
        pat = card.get("architecture_pattern")
        sc = card.get("step_class")
        sm = card.get("step_module")
        if pat: have_pattern += 1
        if sc: have_step += 1
        if sm: have_mod += 1

        if args.consistency:
            _check_consistency(fname, card, errors, warnings)
            continue
        if args.missing and pat:
            continue
        if not args.missing:
            print(f"{fname:35s}  {card.get('name'):30s}  "
                  f"pattern={pat or '-':14s}  step={sc or '-'}  "
                  f"mod={sm or '-'}")
        else:
            missing.append((fname, card.get("name")))

    print(f"\nTotal cards: {total}")
    print(f"  with architecture_pattern: {have_pattern}")
    print(f"  with step_class: {have_step}")
    print(f"  with step_module: {have_mod}")
    print(f"  missing architecture_pattern: {total - have_pattern}")

    if args.consistency:
        print(f"\nErrors: {len(errors)}")
        for e in errors[:30]:
            print(f"  ERR {e}")
        if len(errors) > 30:
            print(f"  ... and {len(errors)-30} more")
        print(f"Warnings: {len(warnings)}")
        for w in warnings[:20]:
            print(f"  WARN {w}")
        if len(warnings) > 20:
            print(f"  ... and {len(warnings)-20} more")
        return 1 if errors else 0

    if missing:
        print("\nMissing:")
        for fname, name in missing:
            print(f"  {fname} :: {name}")
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
