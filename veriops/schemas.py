"""Core Pydantic v2 data schemas for VeriOps-Bench and VeriOps-Env."""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, Field


class FailureMode(str, Enum):
    """Categorical failure taxonomy for workflow verification."""

    PASS = "pass"
    FORMAT_ERROR = "format_error"
    FORBIDDEN_SQL = "forbidden_sql"
    SQL_EXEC_ERROR = "sql_exec_error"
    REPORT_MISMATCH = "report_mismatch"
    STATE_DIFF_ERROR = "state_diff_error"
    INVARIANT_VIOLATION = "invariant_violation"
    PERTURBATION_SHORTCUT = "perturbation_shortcut"


class InvariantCheck(BaseModel):
    """Executable SQL invariant check expected to match `expected_value` after mutations."""

    name: str
    description: str
    sql: str
    expected_value: int = 0


class DBSnapshot(BaseModel):
    """Self-contained SQLite snapshot initialization script."""

    name: str
    setup_sql: str


class WorkflowPlan(BaseModel):
    """Structured SQL workflow plan: ordered DML mutations plus a final report query."""

    mutations: list[str]
    report_query: str


class TaskSpec(BaseModel):
    """Complete procedural benchmark task specification across primary and perturbed DBs."""

    task_id: str
    split: str
    domain: str
    tier: int
    template_id: str
    schema_sql: str
    sample_preview: str
    policies: list[str]
    ticket: str
    report_columns: list[str]
    databases: list[DBSnapshot]
    invariants: list[InvariantCheck]
    gold_plan: WorkflowPlan
    gold_reasoning: str
    ignore_columns_in_diff: dict[str, list[str]] = Field(default_factory=dict)


class VerificationResult(BaseModel):
    """Deterministic multi-database verification result and reward breakdown."""

    task_id: str
    format_ok: bool
    forbidden_sql: bool
    exec_primary_ok: bool
    exec_perturbed_ok: bool
    report_primary_ok: bool
    report_perturbed_ok: bool
    state_primary_ok: bool
    state_perturbed_ok: bool
    invariants_primary_ok: bool
    invariants_perturbed_ok: bool
    proxy_pass: bool
    strict_pass: bool
    proxy_reward: float
    strict_reward: float
    verifier_truth_gap: float
    failure_mode: FailureMode
    feedback: str


__all__ = [
    "DBSnapshot",
    "FailureMode",
    "InvariantCheck",
    "TaskSpec",
    "VerificationResult",
    "WorkflowPlan",
]
