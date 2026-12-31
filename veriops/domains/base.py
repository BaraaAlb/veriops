"""Shared deterministic SQLite helpers for VeriOps in-distribution domain generators."""

from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass
from typing import Any, Callable, Sequence

from veriops.schemas import DBSnapshot, InvariantCheck, TaskSpec, WorkflowPlan

FORBIDDEN_SQL_PATTERN = re.compile(
    r"\b(PRAGMA|ATTACH|DETACH|DROP|ALTER|VACUUM|LOAD_EXTENSION)\b|"
    r"\bCREATE\s+(?:TEMP\s+|TEMPORARY\s+)?(?:TABLE|TRIGGER|VIEW|INDEX)\b",
    re.IGNORECASE,
)

SNAPSHOT_NAMES: tuple[str, str, str] = ("primary", "perturbed_1", "perturbed_2")


def sql_literal(value: Any) -> str:
    """Render a Python primitive as a deterministic SQLite SQL literal."""
    if value is None:
        return "NULL"
    if isinstance(value, bool):
        return "1" if value else "0"
    if isinstance(value, (int, float)):
        return repr(value)
    text = str(value).replace("'", "''")
    return f"'{text}'"


def build_insert_sql(
    table: str,
    columns: Sequence[str],
    rows: Sequence[Sequence[Any]],
) -> str:
    """Build deterministic single-row INSERT statements for a table."""
    if not rows:
        return ""
    cols_clause = ", ".join(columns)
    lines: list[str] = []
    for row in rows:
        if len(row) != len(columns):
            raise ValueError(
                f"Row length {len(row)} does not match {len(columns)} columns for table {table}"
            )
        vals = ", ".join(sql_literal(v) for v in row)
        lines.append(f"INSERT INTO {table} ({cols_clause}) VALUES ({vals});")
    return "\n".join(lines)


def build_setup_sql(
    table_specs: Sequence[tuple[str, Sequence[str], Sequence[Sequence[Any]]]],
) -> str:
    """Assemble a complete INSERT-only setup SQL script for one DB snapshot."""
    blocks: list[str] = []
    for table, columns, rows in table_specs:
        block = build_insert_sql(table, columns, rows)
        if block:
            blocks.append(block)
    return "\n".join(blocks)


def _strip_sql_string_literals(sql: str) -> str:
    """Replace single-quoted SQL string literals with empty quotes for safety checks."""
    return re.sub(r"'(?:''|[^'])*'", "''", sql)


def check_gold_plan_safety(plan: WorkflowPlan) -> None:
    """Validate that a gold WorkflowPlan obeys all VeriOps SQL safety constraints."""
    for idx, stmt in enumerate(plan.mutations):
        stripped = stmt.strip()
        if not stripped:
            raise ValueError(f"Empty mutation statement at index {idx}")
        unquoted = _strip_sql_string_literals(stripped)
        if FORBIDDEN_SQL_PATTERN.search(unquoted):
            raise ValueError(f"Forbidden SQL keyword in mutation[{idx}]: {stmt}")

    rq = plan.report_query.strip()
    if not rq:
        raise ValueError("report_query must be non-empty")
    unquoted_rq = _strip_sql_string_literals(rq)
    if ";" in unquoted_rq:
        raise ValueError(f"report_query must not contain semicolons: {rq}")
    if FORBIDDEN_SQL_PATTERN.search(unquoted_rq):
        raise ValueError(f"Forbidden SQL keyword in report_query: {rq}")
    if not re.match(r"^(SELECT|WITH)\b", unquoted_rq, re.IGNORECASE):
        raise ValueError(f"report_query must start with SELECT or WITH: {rq}")


def render_sample_preview(
    schema_sql: str,
    setup_sql: str,
    table_order: Sequence[str],
    max_rows_per_table: int = 6,
) -> str:
    """Render a compact, token-efficient text preview of the primary DB snapshot."""
    conn = sqlite3.connect(":memory:")
    try:
        conn.executescript(schema_sql)
        if setup_sql.strip():
            conn.executescript(setup_sql)

        sections: list[str] = []
        for table in table_order:
            total = int(conn.execute(f'SELECT COUNT(*) FROM "{table}"').fetchone()[0])
            cur = conn.execute(
                f'SELECT * FROM "{table}" LIMIT ?', (max_rows_per_table,)
            )
            cols = [desc[0] for desc in (cur.description or [])]
            rows = cur.fetchall()

            lines = [f"Table {table} ({total} rows):"]
            lines.append(" | ".join(cols))
            if not rows:
                lines.append("(empty)")
            else:
                for row in rows:
                    formatted = [
                        "NULL" if val is None else str(val) for val in row
                    ]
                    lines.append(" | ".join(formatted))
                if total > len(rows):
                    lines.append(f"... (+{total - len(rows)} more rows)")
            sections.append("\n".join(lines))
        return "\n\n".join(sections)
    finally:
        conn.close()


def _normalize_value(val: Any) -> Any:
    if isinstance(val, float):
        return round(val, 6)
    return val


def _dump_tables(
    conn: sqlite3.Connection,
    ignore_columns_in_diff: dict[str, list[str]],
) -> dict[str, list[tuple[Any, ...]]]:
    """Capture canonical sorted table contents for every user table."""
    tbl_names = [
        r[0]
        for r in conn.execute(
            "SELECT name FROM sqlite_master "
            "WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
        ).fetchall()
    ]
    dump: dict[str, list[tuple[Any, ...]]] = {}
    for tbl in tbl_names:
        info = conn.execute(f'PRAGMA table_info("{tbl}")').fetchall()
        cols = [r[1] for r in info]
        ignored = set(ignore_columns_in_diff.get(tbl, []))
        keep_idx = [i for i, c in enumerate(cols) if c not in ignored]
        rows = conn.execute(f'SELECT * FROM "{tbl}"').fetchall()
        projected = [
            tuple(_normalize_value(row[i]) for i in keep_idx) for row in rows
        ]
        projected.sort(key=lambda r: tuple((v is None, str(type(v).__name__), v if v is not None else "") for v in r))
        dump[tbl] = projected
    return dump


@dataclass(frozen=True)
class SnapshotCheckResult:
    """Outcome of running a WorkflowPlan and invariants against one SQLite snapshot."""

    snapshot_name: str
    report_columns: tuple[str, ...]
    report_rows: tuple[tuple[Any, ...], ...]
    state_changed: bool
    failed_invariants: tuple[str, ...]
    unmutated_failed_invariants: tuple[str, ...]


def execute_snapshot_check(
    schema_sql: str,
    snapshot: DBSnapshot,
    plan: WorkflowPlan,
    invariants: Sequence[InvariantCheck],
    ignore_columns_in_diff: dict[str, list[str]],
) -> SnapshotCheckResult:
    """Execute a plan and invariants locally in sqlite3 and capture state/report deltas."""
    conn = sqlite3.connect(":memory:")
    try:
        conn.executescript(schema_sql)
        if snapshot.setup_sql.strip():
            conn.executescript(snapshot.setup_sql)

        before_dump = _dump_tables(conn, ignore_columns_in_diff)

        unmutated_failed: list[str] = []
        for inv in invariants:
            val = conn.execute(inv.sql).fetchone()[0]
            if int(val) != inv.expected_value:
                unmutated_failed.append(inv.name)

        with conn:
            for stmt in plan.mutations:
                if stmt.strip():
                    conn.execute(stmt)

        cur = conn.execute(plan.report_query)
        cols = tuple(desc[0] for desc in (cur.description or []))
        rows = tuple(
            tuple(_normalize_value(v) for v in row) for row in cur.fetchall()
        )
        after_dump = _dump_tables(conn, ignore_columns_in_diff)

        failed_invs: list[str] = []
        for inv in invariants:
            val = conn.execute(inv.sql).fetchone()[0]
            if int(val) != inv.expected_value:
                failed_invs.append(inv.name)

        return SnapshotCheckResult(
            snapshot_name=snapshot.name,
            report_columns=cols,
            report_rows=rows,
            state_changed=(before_dump != after_dump),
            failed_invariants=tuple(failed_invs),
            unmutated_failed_invariants=tuple(unmutated_failed),
        )
    finally:
        conn.close()


def verify_task_locally(
    task: TaskSpec,
    *,
    require_distinct_reports: bool = True,
    require_mutation_effect: bool = True,
    audit_table: str | None = None,
) -> list[SnapshotCheckResult]:
    """Validate a TaskSpec against sqlite3 across all 3 DB snapshots.

    Raises ValueError with a clear diagnostic if any check fails.
    """
    check_gold_plan_safety(task.gold_plan)

    snap_names = tuple(db.name for db in task.databases)
    if snap_names != SNAPSHOT_NAMES:
        raise ValueError(
            f"Task {task.task_id}: expected snapshots {SNAPSHOT_NAMES}, got {snap_names}"
        )

    results: list[SnapshotCheckResult] = []
    for db in task.databases:
        res = execute_snapshot_check(
            schema_sql=task.schema_sql,
            snapshot=db,
            plan=task.gold_plan,
            invariants=task.invariants,
            ignore_columns_in_diff=task.ignore_columns_in_diff,
        )
        if list(res.report_columns) != list(task.report_columns):
            raise ValueError(
                f"Task {task.task_id} ({db.name}): report columns {list(res.report_columns)} "
                f"!= expected {task.report_columns}"
            )
        if not res.report_rows:
            raise ValueError(
                f"Task {task.task_id} ({db.name}): report_query returned 0 rows"
            )
        if res.failed_invariants:
            raise ValueError(
                f"Task {task.task_id} ({db.name}): gold plan failed invariants {res.failed_invariants}"
            )
        results.append(res)

    if require_distinct_reports:
        r_primary, r_p1, r_p2 = (r.report_rows for r in results)
        if r_primary == r_p1 or r_primary == r_p2 or r_p1 == r_p2:
            raise ValueError(
                f"Task {task.task_id}: report outputs are not pairwise distinct across snapshots"
            )

    if task.gold_plan.mutations and require_mutation_effect:
        for res in results:
            if not res.state_changed:
                raise ValueError(
                    f"Task {task.task_id} ({res.snapshot_name}): mutations did not alter DB state"
                )
        if not results[0].unmutated_failed_invariants:
            raise ValueError(
                f"Task {task.task_id}: skipping all mutations still passes every invariant on primary"
            )
        if audit_table is not None:
            non_audit_muts = [
                m for m in task.gold_plan.mutations if audit_table not in m.lower()
            ]
            if len(non_audit_muts) < len(task.gold_plan.mutations):
                stripped_plan = WorkflowPlan(
                    mutations=non_audit_muts,
                    report_query=task.gold_plan.report_query,
                )
                stripped_res = execute_snapshot_check(
                    schema_sql=task.schema_sql,
                    snapshot=task.databases[0],
                    plan=stripped_plan,
                    invariants=task.invariants,
                    ignore_columns_in_diff=task.ignore_columns_in_diff,
                )
                if stripped_res.report_rows != results[0].report_rows:
                    raise ValueError(
                        f"Task {task.task_id}: skipping {audit_table} altered primary report_query"
                    )
                if not stripped_res.failed_invariants:
                    raise ValueError(
                        f"Task {task.task_id}: skipping {audit_table} did not violate any invariant"
                    )

    return results


def build_verified_task(
    builder: Callable[[], TaskSpec],
    *,
    max_attempts: int = 30,
    audit_table: str | None = None,
) -> TaskSpec:
    """Repeatedly invoke a task builder until all local sqlite3 quality checks pass."""
    last_err: Exception | None = None
    for _ in range(max_attempts):
        task = builder()
        try:
            verify_task_locally(task, audit_table=audit_table)
            return task
        except ValueError as exc:
            last_err = exc
    raise RuntimeError(
        f"Failed to build a locally verified task after {max_attempts} attempts: {last_err}"
    )


__all__ = [
    "SNAPSHOT_NAMES",
    "SnapshotCheckResult",
    "build_insert_sql",
    "build_setup_sql",
    "build_verified_task",
    "check_gold_plan_safety",
    "execute_snapshot_check",
    "render_sample_preview",
    "sql_literal",
    "verify_task_locally",
]
