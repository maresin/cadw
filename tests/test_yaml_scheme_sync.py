"""Regression test: docs/ml_tools/[A-W]_*.yaml <-> cadw._family_imports.SCHEME."""
import glob
import importlib
import yaml
from cadw._family_imports import SCHEME

# DataFrame/PlotAccessor instance methods referenced in O_eda.yaml
INSTANCE_METHOD_REFS = {
    ("cadw.dataframe", "describe"),
    ("cadw.dataframe", "value_counts"),
    ("cadw.dataframe", "fillna"),
    ("cadw.dataframe", "encode_categorical"),
    ("cadw.plot_accessor", "hist"),
}

# Modules already bound in SCHEME whose YAML cards are pending addition
PENDING_YAML_MODULES = {
    "cadw.ml.anomaly_pipeline",
    "cadw.ml.nystroem",
    "cadw.ml.randsvd",
    "cadw.ml.stacking",
    "cadw.prep.calibration",
    "cadw.ts.rocket",
}


def test_yaml_and_scheme_consistency():
    scheme_modules = {src for entries in SCHEME.values() for src, _, _ in entries}
    yaml_modules = set()
    broken_refs = []

    for path in sorted(glob.glob("docs/ml_tools/[A-Z]_*.yaml")):
        with open(path, encoding="utf-8") as f:
            doc = yaml.safe_load(f) or {}
        for st in doc.get("subtypes", []):
            for m in st.get("models", []):
                mod_name = m.get("cadw_module")
                fn_name = m.get("cadw_function")
                if not mod_name:
                    continue
                yaml_modules.add(mod_name)
                attr = fn_name.split(".")[-1] if fn_name else None
                if (mod_name, attr) in INSTANCE_METHOD_REFS:
                    continue
                mod = importlib.import_module(mod_name)
                if attr and not hasattr(mod, attr):
                    broken_refs.append(f"{path} [{st.get('id')}] {m.get('name')}: {mod_name}:{attr}")

    assert not broken_refs, f"Broken code references in YAML cards: {broken_refs}"

    undocumented = sorted(scheme_modules - yaml_modules - PENDING_YAML_MODULES)
    assert not undocumented, f"Modules in SCHEME missing from YAML cards: {undocumented}"
