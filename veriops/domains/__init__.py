"""Operational domain generators for VeriOps-Bench (in-distribution and held-out OOD)."""

from __future__ import annotations

import importlib
from types import ModuleType

from veriops.domains import base

_LAZY_SUBMODULES = frozenset({"cloud", "ecommerce", "hospital", "logistics"})


def __getattr__(name: str) -> ModuleType:
    if name in _LAZY_SUBMODULES:
        return importlib.import_module(f"{__name__}.{name}")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "base",
    "cloud",
    "ecommerce",
    "hospital",
    "logistics",
]
