import importlib
import sys
import cadw
from cadw._family_imports import FAMILIES, SCHEME


def test_family_packages_integrity():
    base_count = 112
    active_families = [f for f in FAMILIES if SCHEME.get(f)]

    # 1. Все активные семейства зарегистрированы как пакеты с __path__
    for family in active_families:
        full_name = f"cadw.{family}"
        assert full_name in sys.modules, f"{full_name} не зарегистрирован в sys.modules"
        pkg = getattr(cadw, family)
        assert hasattr(pkg, "__path__"), f"{full_name} не является пакетом"
        assert len(pkg.__all__) == len(set(pkg.__all__)), f"Дубликаты в {full_name}.__all__"

        # 2. Каждое имя из __all__ и SCHEME доступно и совпадает с оригиналом
        for src, real, pub in SCHEME[family]:
            mod = importlib.import_module(src)
            expected = getattr(mod, real)
            alias = pub or real
            assert getattr(pkg, alias) is expected
            assert getattr(pkg, real) is expected
            assert alias in pkg.__all__

    # 3. Корневой неймспейс cadw не засорен
    surface = [n for n in dir(cadw) if not n.startswith("_")]
    extra_pkgs = len(active_families) + (1 if hasattr(cadw, "ts") else 0)
    assert len(surface) == base_count + extra_pkgs
