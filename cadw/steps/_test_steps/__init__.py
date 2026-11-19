"""Test-only composite steps (MultiPhaseModel synthetic, etc.).

Not part of public API. Registration of LinearRegressor/PCAProjector
lives in cadw/steps/__init__.py (single source of truth).
"""
from .multi_phase import MultiPhaseModel

__all__ = ["MultiPhaseModel"]
