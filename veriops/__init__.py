"""VeriOps package public exports with safe lazy resolution for sibling modules."""

from __future__ import annotations

from importlib import import_module
from typing import Any

from veriops.prompts import (
    SYSTEM_PROMPT,
    build_repair_messages,
    build_task_messages,
    format_gold_completion,
)
from veriops.schemas import (
    DBSnapshot,
    FailureMode,
    InvariantCheck,
    TaskSpec,
    VerificationResult,
    WorkflowPlan,
)

__version__ = "0.1.0"

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "parse_completion": ("veriops.verifier", "parse_completion"),
    "check_forbidden_sql": ("veriops.verifier", "check_forbidden_sql"),
    "verify_completion": ("veriops.verifier", "verify_completion"),
    "VeriOpsEnv": ("veriops.env", "VeriOpsEnv"),
    "make_trl_reward_func": ("veriops.env", "make_trl_reward_func"),
    "load_split": ("veriops.generator", "load_split"),
}


def __getattr__(name: str) -> Any:
    if name in _LAZY_EXPORTS:
        module_name, attr_name = _LAZY_EXPORTS[name]
        module = import_module(module_name)
        return getattr(module, attr_name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "__version__",
    "DBSnapshot",
    "FailureMode",
    "InvariantCheck",
    "TaskSpec",
    "VerificationResult",
    "WorkflowPlan",
    "SYSTEM_PROMPT",
    "build_repair_messages",
    "build_task_messages",
    "format_gold_completion",
]
