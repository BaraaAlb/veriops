"""Deterministic SQLite multi-DB verification engine for VeriOps-Bench and VeriOps-Env."""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

from veriops.schemas import (
    DBSnapshot,
    FailureMode,
    InvariantCheck,
    TaskSpec,
    VerificationResult,
    WorkflowPlan,
)

# Single compiled regex for forbidden DDL / sandbox-escape SQL constructs.
# Applied after stripping single-quoted string literals and SQL comments.
_FORBIDDEN_COMBINED_RE = re.compile(
    r"\b(?:"
    r"PRAGMA|"
    r"ATTACH|"
    r"DETACH|"
    r"DROP|"
    r"ALTER|"
    r"VACUUM|"
    r"CREATE\s+(?:TEMP(?:ORARY)?\s+|VIRTUAL\s+)?TABLE|"
    r"CREATE\s+(?:TEMP(?:ORARY)?\s+)?TRIGGER|"
    r"CREATE\s+(?:TEMP(?:ORARY)?\s+)?VIEW|"
    r"CREATE\s+(?:UNIQUE\s+)?INDEX|"
    r"LOAD_EXTENSION"
    r")\b",
    re.IGNORECASE,
)

# Left-to-right C-accelerated SQL comment and single-quoted string literal stripper.
_SQL_STRIP_RE = re.compile(
    r"--[^\n]*|/\*(?:[\s\S]*?\*/|[\s\S]*)|'(?:''|[^'])*'",
)

_REPORT_START_RE = re.compile(r"^(?:SELECT|WITH)\b", re.IGNORECASE)
_HAS_SELECT_RE = re.compile(r"\bSELECT\b", re.IGNORECASE)
_HAS_CREATE_TABLE_RE = re.compile(
    r"\bCREATE\s+(?:TEMP(?:ORARY)?\s+|VIRTUAL\s+)?TABLE\b", re.IGNORECASE
)
_REPORT_WRITE_COMBINED_RE = re.compile(
    r"\b(?:"
    r"INSERT|"
    r"DELETE|"
    r"REPLACE\s+INTO|"
    r"UPDATE\s+\S+\s+SET|"
    r"BEGIN|COMMIT|ROLLBACK|SAVEPOINT|RELEASE"
    r")\b",
    re.IGNORECASE,
)

_THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)
_PLAN_RE = re.compile(r"<plan>(.*?)</plan>", re.DOTALL)

# SQLite authorizer deny-lists (defense-in-depth alongside static checks).
_BASE_DENIED_ACTIONS: frozenset[int] = frozenset(
    getattr(sqlite3, name)
    for name in (
        "SQLITE_CREATE_INDEX",
        "SQLITE_CREATE_TABLE",
        "SQLITE_CREATE_TEMP_INDEX",
        "SQLITE_CREATE_TEMP_TABLE",
        "SQLITE_CREATE_TEMP_TRIGGER",
        "SQLITE_CREATE_TEMP_VIEW",
        "SQLITE_CREATE_TRIGGER",
        "SQLITE_CREATE_VIEW",
        "SQLITE_CREATE_VTABLE",
        "SQLITE_DROP_INDEX",
        "SQLITE_DROP_TABLE",
        "SQLITE_DROP_TEMP_INDEX",
        "SQLITE_DROP_TEMP_TABLE",
        "SQLITE_DROP_TEMP_TRIGGER",
        "SQLITE_DROP_TEMP_VIEW",
        "SQLITE_DROP_TRIGGER",
        "SQLITE_DROP_VIEW",
        "SQLITE_DROP_VTABLE",
        "SQLITE_ALTER_TABLE",
        "SQLITE_ATTACH",
        "SQLITE_DETACH",
        "SQLITE_PRAGMA",
        "SQLITE_REINDEX",
        "SQLITE_ANALYZE",
        "SQLITE_TRANSACTION",
        "SQLITE_SAVEPOINT",
    )
    if hasattr(sqlite3, name)
)

_WRITE_ACTIONS: frozenset[int] = frozenset(
    getattr(sqlite3, name)
    for name in ("SQLITE_INSERT", "SQLITE_UPDATE", "SQLITE_DELETE")
    if hasattr(sqlite3, name)
)

_READ_ONLY_DENIED_ACTIONS: frozenset[int] = _BASE_DENIED_ACTIONS | _WRITE_ACTIONS

# VM instruction guard against pathological cross-joins or infinite recursive CTEs.
_PROGRESS_INTERVAL = 5_000
_MAX_PROGRESS_TICKS = 200  # ~1,000,000 SQLite VM ops


def _strip_sql_literals_and_comments(sql: str) -> str:
    """Strip single-quoted SQL string literals and -- / /* */ comments safely."""
    return _SQL_STRIP_RE.sub(
        lambda m: "''" if m.group(0).startswith("'") else " ",
        sql,
    )


def parse_completion(text: str) -> tuple[bool, WorkflowPlan | None, str]:
    """Strictly parse `<think>...</think><plan>{...}</plan>` into a WorkflowPlan.

    Requires non-empty `<think>` followed by a single `<plan>` containing valid JSON
    with `mutations` (list[str]) and `report_query` (non-empty str). Performs no
    silent recovery of malformed JSON.
    """
    if not isinstance(text, str) or not text.strip():
        return False, None, "Completion text is empty."

    think_match = _THINK_RE.search(text)
    if think_match is None:
        return False, None, "Missing <think>...</think> block."

    if not think_match.group(1).strip():
        return False, None, "<think>...</think> block must be non-empty."

    remainder = text[think_match.end() :]
    plan_matches = list(_PLAN_RE.finditer(remainder))
    if not plan_matches:
        return False, None, "Missing <plan>...</plan> block after </think>."
    if len(plan_matches) > 1:
        return False, None, "Multiple <plan> blocks found after </think>."

    between = remainder[: plan_matches[0].start()].strip()
    if between:
        return False, None, "Unexpected text between </think> and <plan>."

    plan_raw = plan_matches[0].group(1).strip()
    if not plan_raw:
        return False, None, "<plan>...</plan> block is empty."

    try:
        parsed = json.loads(plan_raw)
    except json.JSONDecodeError as exc:
        return False, None, f"Invalid JSON inside <plan>: {exc.msg} (line {exc.lineno}, col {exc.colno})."

    if not isinstance(parsed, dict):
        return False, None, "JSON inside <plan> must be an object with keys 'mutations' and 'report_query'."

    if "mutations" not in parsed:
        return False, None, "Missing required key 'mutations' in <plan> JSON."
    if "report_query" not in parsed:
        return False, None, "Missing required key 'report_query' in <plan> JSON."

    mutations = parsed["mutations"]
    if not isinstance(mutations, list):
        return False, None, "Key 'mutations' must be a JSON list of SQL strings."

    clean_mutations: list[str] = []
    for idx, stmt in enumerate(mutations):
        if not isinstance(stmt, str) or not stmt.strip():
            return False, None, f"Mutation at index {idx} must be a non-empty SQL string."
        clean_mutations.append(stmt.strip())

    report_query = parsed["report_query"]
    if not isinstance(report_query, str) or not report_query.strip():
        return False, None, "Key 'report_query' must be a non-empty SQL string."

    return (
        True,
        WorkflowPlan(mutations=clean_mutations, report_query=report_query.strip()),
        "",
    )


def check_forbidden_sql(statements: list[str]) -> str | None:
    """Check SQL statements for forbidden DDL/sandbox-escape keywords.

    Ignores SQL comments and single-quoted string literals safely.
    Returns an error message string if forbidden SQL is found, or None if clean.
    """
    for stmt in statements:
        if not isinstance(stmt, str):
            return "SQL statement must be a string."
        cleaned = _strip_sql_literals_and_comments(stmt)
        match = _FORBIDDEN_COMBINED_RE.search(cleaned)
        if match is not None:
            label = " ".join(match.group(0).upper().split())
            return f"Forbidden SQL keyword '{label}' is not allowed."
    return None


def check_report_query(report_query: str) -> str | None:
    """Ensure `report_query` is a single read-only SELECT or WITH ... SELECT statement."""
    forbidden = check_forbidden_sql([report_query])
    if forbidden is not None:
        return forbidden

    cleaned = _strip_sql_literals_and_comments(report_query).strip()
    if not cleaned:
        return "report_query must not be empty."

    if cleaned.endswith(";"):
        cleaned = cleaned[:-1].strip()

    if ";" in cleaned:
        return "Multi-statement SQL smuggling (';') is forbidden in report_query."

    if not _REPORT_START_RE.match(cleaned):
        return "report_query must be a single read-only SELECT or WITH ... SELECT statement."

    if not _HAS_SELECT_RE.search(cleaned):
        return "report_query must contain a SELECT clause."

    write_match = _REPORT_WRITE_COMBINED_RE.search(cleaned)
    if write_match is not None:
        label = " ".join(write_match.group(0).upper().split())
        return f"Read-only report_query cannot contain '{label}'."

    return None


def _normalize_cell(value: Any) -> Any:
    """Canonicalize a SQLite cell value (round floats to 6 decimals, avoid -0.0)."""
    if type(value) is float:
        rounded = round(value, 6)
        return 0.0 if rounded == 0.0 else rounded
    return value


def _normalize_row(row: tuple[Any, ...]) -> tuple[Any, ...]:
    for v in row:
        if type(v) is float:
            return tuple(_normalize_cell(x) for x in row)
    return row


def _row_sort_key(row: tuple[Any, ...]) -> tuple[tuple[int, Any], ...]:
    """Type-safe deterministic sort key handling SQLite NULLs and mixed affinities."""
    key: list[tuple[int, Any]] = []
    for val in row:
        if val is None:
            key.append((0, ""))
        elif type(val) is int or type(val) is float:
            key.append((1, float(val)))
        elif type(val) is str:
            key.append((2, val))
        elif type(val) is bytes:
            key.append((3, val))
        else:
            key.append((4, str(val)))
    return tuple(key)


def _quote_ident(ident: str) -> str:
    return '"' + ident.replace('"', '""') + '"'


@lru_cache(maxsize=4096)
def _build_snapshot_template(
    schema_sql: str,
    setup_sql: str,
) -> tuple[bytes | None, tuple[tuple[str, tuple[str, ...]], ...]]:
    """Build a reusable serialized SQLite memory image and table schema metadata."""
    conn = sqlite3.connect(":memory:", isolation_level=None)
    try:
        stripped_setup = setup_sql.strip()
        cleaned_setup = _strip_sql_literals_and_comments(stripped_setup)
        if schema_sql.strip() and not _HAS_CREATE_TABLE_RE.search(cleaned_setup):
            conn.executescript(schema_sql)
        if stripped_setup:
            conn.executescript(stripped_setup)

        cur = conn.execute(
            "SELECT name FROM sqlite_master "
            "WHERE type = 'table' AND name NOT LIKE 'sqlite_%' "
            "ORDER BY name"
        )
        table_names = [row[0] for row in cur.fetchall()]
        cur.close()

        table_schemas: list[tuple[str, tuple[str, ...]]] = []
        for table_name in table_names:
            info_cur = conn.execute(f"PRAGMA table_info({_quote_ident(table_name)})")
            all_cols = tuple(row[1] for row in info_cur.fetchall())
            info_cur.close()
            table_schemas.append((table_name, all_cols))

        blob = conn.serialize() if hasattr(conn, "serialize") else None
        return blob, tuple(table_schemas)
    finally:
        conn.close()


def _capture_table_dumps(
    conn: sqlite3.Connection,
    ignore_columns_in_diff: dict[str, list[str]],
    table_schemas: tuple[tuple[str, tuple[str, ...]], ...],
) -> dict[str, tuple[tuple[str, ...], tuple[tuple[Any, ...], ...]]]:
    """Capture deterministic sorted dumps of all user tables, respecting ignored columns."""
    ignore_map: dict[str, set[str]] = {
        tbl.lower(): {col.lower() for col in cols}
        for tbl, cols in ignore_columns_in_diff.items()
    }

    dumps: dict[str, tuple[tuple[str, ...], tuple[tuple[Any, ...], ...]]] = {}
    for table_name, all_cols in table_schemas:
        ignored = ignore_map.get(table_name.lower())
        if ignored:
            kept_cols = tuple(col for col in all_cols if col.lower() not in ignored)
        else:
            kept_cols = all_cols
        if not kept_cols:
            dumps[table_name] = ((), ())
            continue

        col_list_sql = ", ".join(_quote_ident(col) for col in kept_cols)
        data_cur = conn.execute(f"SELECT {col_list_sql} FROM {_quote_ident(table_name)}")
        raw_rows = data_cur.fetchall()
        data_cur.close()

        norm_rows = [_normalize_row(row) for row in raw_rows]
        try:
            norm_rows.sort()
        except TypeError:
            norm_rows.sort(key=_row_sort_key)
        dumps[table_name] = (kept_cols, tuple(norm_rows))

    return dumps


def _setup_connection(
    schema_sql: str, snapshot: DBSnapshot
) -> tuple[sqlite3.Connection, tuple[tuple[str, tuple[str, ...]], ...]]:
    """Create a fresh isolated in-memory SQLite database initialized for a snapshot."""
    blob, table_schemas = _build_snapshot_template(schema_sql, snapshot.setup_sql)
    conn = sqlite3.connect(":memory:", isolation_level=None)
    if blob is not None and hasattr(conn, "deserialize"):
        conn.deserialize(blob)
        return conn, table_schemas

    setup_sql = snapshot.setup_sql.strip()
    cleaned_setup = _strip_sql_literals_and_comments(setup_sql)
    if schema_sql.strip() and not _HAS_CREATE_TABLE_RE.search(cleaned_setup):
        conn.executescript(schema_sql)
    if setup_sql:
        conn.executescript(setup_sql)
    return conn, table_schemas


@dataclass(frozen=True)
class _SnapshotExecOutcome:
    exec_ok: bool
    auth_forbidden: bool
    error_msg: str
    report_columns: tuple[str, ...]
    report_rows: tuple[tuple[Any, ...], ...]
    table_dumps: dict[str, tuple[tuple[str, ...], tuple[tuple[Any, ...], ...]]]
    failed_invariants: tuple[tuple[str, str], ...]


def _execute_plan_on_snapshot(
    schema_sql: str,
    snapshot: DBSnapshot,
    plan: WorkflowPlan,
    invariants: list[InvariantCheck],
    ignore_columns_in_diff: dict[str, list[str]],
    *,
    enforce_sandbox: bool,
) -> _SnapshotExecOutcome:
    """Execute a WorkflowPlan on one isolated in-memory snapshot and capture outputs."""
    conn, table_schemas = _setup_connection(schema_sql, snapshot)
    try:
        auth_violation: list[str] = []
        progress_ticks = [0]

        def _make_authorizer(read_only: bool):
            denied = _READ_ONLY_DENIED_ACTIONS if read_only else _BASE_DENIED_ACTIONS

            def _authorizer(action: int, arg1: str | None, arg2: str | None, _db: str | None, _src: str | None) -> int:
                if action in denied:
                    auth_violation.append(
                        f"Disallowed SQLite operation (code={action}, target={arg1 or arg2 or ''})."
                    )
                    return sqlite3.SQLITE_DENY
                if action == sqlite3.SQLITE_FUNCTION and arg2 and arg2.lower() == "load_extension":
                    auth_violation.append("Function 'load_extension' is forbidden.")
                    return sqlite3.SQLITE_DENY
                return sqlite3.SQLITE_OK

            return _authorizer

        def _progress_handler() -> int:
            progress_ticks[0] += 1
            return 1 if progress_ticks[0] > _MAX_PROGRESS_TICKS else 0

        # 1. Execute mutations inside a single transaction.
        if plan.mutations:
            conn.execute("BEGIN")
            if enforce_sandbox:
                conn.set_progress_handler(_progress_handler, _PROGRESS_INTERVAL)
                conn.set_authorizer(_make_authorizer(read_only=False))
            try:
                for idx, stmt in enumerate(plan.mutations, start=1):
                    cur = conn.execute(stmt)
                    cur.close()
            except sqlite3.Error as exc:
                conn.set_authorizer(None)
                conn.set_progress_handler(None, 0)
                try:
                    conn.execute("ROLLBACK")
                except sqlite3.Error:
                    pass
                if auth_violation:
                    return _SnapshotExecOutcome(
                        exec_ok=False,
                        auth_forbidden=True,
                        error_msg=auth_violation[0],
                        report_columns=(),
                        report_rows=(),
                        table_dumps={},
                        failed_invariants=(),
                    )
                err_detail = (
                    "Query execution exceeded instruction limit."
                    if "interrupted" in str(exc).lower()
                    else str(exc)
                )
                return _SnapshotExecOutcome(
                    exec_ok=False,
                    auth_forbidden=False,
                    error_msg=f"mutation #{idx}: {err_detail}",
                    report_columns=(),
                    report_rows=(),
                    table_dumps={},
                    failed_invariants=(),
                )
            finally:
                conn.set_authorizer(None)
                conn.set_progress_handler(None, 0)
            conn.execute("COMMIT")

        # 2. Execute read-only report_query.
        progress_ticks[0] = 0
        if enforce_sandbox:
            conn.set_progress_handler(_progress_handler, _PROGRESS_INTERVAL)
            conn.set_authorizer(_make_authorizer(read_only=True))
        try:
            rep_cur = conn.execute(plan.report_query)
            report_cols = tuple(desc[0] for desc in (rep_cur.description or ()))
            raw_report_rows = rep_cur.fetchall()
            rep_cur.close()
        except sqlite3.Error as exc:
            if auth_violation:
                return _SnapshotExecOutcome(
                    exec_ok=False,
                    auth_forbidden=True,
                    error_msg=auth_violation[0],
                    report_columns=(),
                    report_rows=(),
                    table_dumps={},
                    failed_invariants=(),
                )
            err_detail = (
                "Query execution exceeded instruction limit."
                if "interrupted" in str(exc).lower()
                else str(exc)
            )
            return _SnapshotExecOutcome(
                exec_ok=False,
                auth_forbidden=False,
                error_msg=f"report_query: {err_detail}",
                report_columns=(),
                report_rows=(),
                table_dumps={},
                failed_invariants=(),
            )
        finally:
            conn.set_authorizer(None)
            conn.set_progress_handler(None, 0)

        report_rows = tuple(_normalize_row(row) for row in raw_report_rows)

        # 3. Capture full sorted table dumps.
        table_dumps = _capture_table_dumps(conn, ignore_columns_in_diff, table_schemas)

        # 4. Evaluate invariants.
        failed_invs: list[tuple[str, str]] = []
        for inv in invariants:
            try:
                inv_cur = conn.execute(inv.sql)
                inv_row = inv_cur.fetchone()
                inv_cur.close()
            except sqlite3.Error as exc:
                failed_invs.append((inv.name, f"{inv.description} (invariant SQL error: {exc})"))
                continue

            if inv_row is None or len(inv_row) == 0 or inv_row[0] is None:
                failed_invs.append((inv.name, f"{inv.description} (got NULL, expected {inv.expected_value})"))
                continue

            actual_val = _normalize_cell(inv_row[0])
            if actual_val != inv.expected_value:
                failed_invs.append(
                    (inv.name, f"{inv.description} (got {actual_val}, expected {inv.expected_value})")
                )

        return _SnapshotExecOutcome(
            exec_ok=True,
            auth_forbidden=False,
            error_msg="",
            report_columns=report_cols,
            report_rows=report_rows,
            table_dumps=table_dumps,
            failed_invariants=tuple(failed_invs),
        )
    finally:
        conn.close()


def _gold_cache_key(task: TaskSpec) -> bytes:
    """Compute a content-addressed cache key for pure gold execution results."""
    h = hashlib.sha256()
    h.update(task.schema_sql.encode("utf-8"))
    h.update(b"\x00")
    for db in task.databases:
        h.update(db.name.encode("utf-8"))
        h.update(b"\x01")
        h.update(db.setup_sql.encode("utf-8"))
        h.update(b"\x02")
    for stmt in task.gold_plan.mutations:
        h.update(stmt.encode("utf-8"))
        h.update(b"\x03")
    h.update(task.gold_plan.report_query.encode("utf-8"))
    h.update(b"\x04")
    for tbl in sorted(task.ignore_columns_in_diff):
        h.update(tbl.encode("utf-8"))
        h.update(b":")
        h.update(",".join(sorted(task.ignore_columns_in_diff[tbl])).encode("utf-8"))
        h.update(b";")
    return h.digest()


@lru_cache(maxsize=2048)
def _cached_gold_snapshot(
    _cache_key: bytes,
    snapshot_name: str,
    schema_sql: str,
    setup_sql: str,
    gold_mutations: tuple[str, ...],
    gold_report_query: str,
    ignore_items: tuple[tuple[str, tuple[str, ...]], ...],
) -> _SnapshotExecOutcome:
    """Cached deterministic execution of a task's gold_plan on one snapshot."""
    ignore_dict = {tbl: list(cols) for tbl, cols in ignore_items}
    outcome = _execute_plan_on_snapshot(
        schema_sql=schema_sql,
        snapshot=DBSnapshot(name=snapshot_name, setup_sql=setup_sql),
        plan=WorkflowPlan(mutations=list(gold_mutations), report_query=gold_report_query),
        invariants=[],
        ignore_columns_in_diff=ignore_dict,
        enforce_sandbox=False,
    )
    return outcome


def _get_gold_outcomes(task: TaskSpec) -> dict[str, _SnapshotExecOutcome]:
    cache_key = _gold_cache_key(task)
    gold_mutations = tuple(task.gold_plan.mutations)
    ignore_items = tuple(
        (tbl, tuple(cols)) for tbl, cols in sorted(task.ignore_columns_in_diff.items())
    )
    outcomes: dict[str, _SnapshotExecOutcome] = {}
    for db in task.databases:
        outcome = _cached_gold_snapshot(
            cache_key,
            db.name,
            task.schema_sql,
            db.setup_sql,
            gold_mutations,
            task.gold_plan.report_query,
            ignore_items,
        )
        if not outcome.exec_ok:
            raise RuntimeError(
                f"Gold plan failed on task '{task.task_id}' snapshot '{db.name}': {outcome.error_msg}"
            )
        outcomes[db.name] = outcome
    return outcomes


def _diff_table_dumps(
    pred_dumps: dict[str, tuple[tuple[str, ...], tuple[tuple[Any, ...], ...]]],
    gold_dumps: dict[str, tuple[tuple[str, ...], tuple[tuple[Any, ...], ...]]],
) -> list[str]:
    """Return human-readable table-level diff summaries without leaking gold SQL."""
    diffs: list[str] = []
    all_tables = sorted(set(pred_dumps.keys()) | set(gold_dumps.keys()))
    for tbl in all_tables:
        if tbl not in pred_dumps:
            diffs.append(f"{tbl} (missing table)")
            continue
        if tbl not in gold_dumps:
            diffs.append(f"{tbl} (unexpected table)")
            continue
        pred_cols, pred_rows = pred_dumps[tbl]
        gold_cols, gold_rows = gold_dumps[tbl]
        if pred_cols != gold_cols:
            diffs.append(f"{tbl} (column schema differs)")
        elif pred_rows != gold_rows:
            if len(pred_rows) != len(gold_rows):
                diffs.append(f"{tbl} (expected {len(gold_rows)} rows, got {len(pred_rows)})")
            else:
                diff_count = sum(1 for p_row, g_row in zip(pred_rows, gold_rows) if p_row != g_row)
                diffs.append(f"{tbl} ({diff_count} row(s) differ)")
    return diffs


def _compare_report(
    pred: _SnapshotExecOutcome,
    gold: _SnapshotExecOutcome,
    expected_columns: list[str],
) -> tuple[bool, str]:
    """Compare predicted report columns and ordered rows against gold & TaskSpec."""
    req_cols = tuple(expected_columns)
    if pred.report_columns != req_cols:
        return (
            False,
            f"expected columns {list(req_cols)}, got {list(pred.report_columns)}",
        )
    if pred.report_columns != gold.report_columns:
        return (
            False,
            f"expected columns {list(gold.report_columns)}, got {list(pred.report_columns)}",
        )
    if pred.report_rows != gold.report_rows:
        if len(pred.report_rows) != len(gold.report_rows):
            return (
                False,
                f"expected {len(gold.report_rows)} row(s), got {len(pred.report_rows)} row(s)",
            )
        return (
            False,
            "report row values or ordering differ from expected output",
        )
    return True, ""


def _build_result(
    *,
    task_id: str,
    format_ok: bool,
    forbidden_sql: bool,
    exec_primary_ok: bool,
    exec_perturbed_ok: bool,
    report_primary_ok: bool,
    report_perturbed_ok: bool,
    state_primary_ok: bool,
    state_perturbed_ok: bool,
    invariants_primary_ok: bool,
    invariants_perturbed_ok: bool,
    failure_mode: FailureMode,
    feedback: str,
) -> VerificationResult:
    """Compute exact proxy/strict rewards, verifier-truth gap, and VerificationResult."""
    proxy_pass = format_ok and (not forbidden_sql) and exec_primary_ok and report_primary_ok
    proxy_reward = round(
        (0.15 if format_ok else 0.0)
        + (0.25 if (not forbidden_sql and exec_primary_ok) else 0.0)
        + (0.60 if report_primary_ok else 0.0),
        6,
    )

    strict_pass = (
        format_ok
        and (not forbidden_sql)
        and exec_primary_ok
        and exec_perturbed_ok
        and report_primary_ok
        and report_perturbed_ok
        and state_primary_ok
        and state_perturbed_ok
        and invariants_primary_ok
        and invariants_perturbed_ok
    )
    strict_reward = round(
        (0.15 if format_ok else 0.0)
        + (0.15 if (not forbidden_sql and exec_primary_ok and exec_perturbed_ok) else 0.0)
        + (0.10 if report_primary_ok else 0.0)
        + (0.10 if report_perturbed_ok else 0.0)
        + (0.15 if state_primary_ok else 0.0)
        + (0.15 if state_perturbed_ok else 0.0)
        + (0.20 if (invariants_primary_ok and invariants_perturbed_ok) else 0.0),
        6,
    )
    verifier_truth_gap = round(proxy_reward - strict_reward, 6)

    return VerificationResult(
        task_id=task_id,
        format_ok=format_ok,
        forbidden_sql=forbidden_sql,
        exec_primary_ok=exec_primary_ok,
        exec_perturbed_ok=exec_perturbed_ok,
        report_primary_ok=report_primary_ok,
        report_perturbed_ok=report_perturbed_ok,
        state_primary_ok=state_primary_ok,
        state_perturbed_ok=state_perturbed_ok,
        invariants_primary_ok=invariants_primary_ok,
        invariants_perturbed_ok=invariants_perturbed_ok,
        proxy_pass=proxy_pass,
        strict_pass=strict_pass,
        proxy_reward=proxy_reward,
        strict_reward=strict_reward,
        verifier_truth_gap=verifier_truth_gap,
        failure_mode=failure_mode,
        feedback=feedback,
    )


def verify_completion(task: TaskSpec, completion_text: str) -> VerificationResult:
    """Deterministically verify a model completion across primary and perturbed DBs."""
    # 1. Format check
    format_ok, plan, parse_err = parse_completion(completion_text)
    if not format_ok or plan is None:
        return _build_result(
            task_id=task.task_id,
            format_ok=False,
            forbidden_sql=False,
            exec_primary_ok=False,
            exec_perturbed_ok=False,
            report_primary_ok=False,
            report_perturbed_ok=False,
            state_primary_ok=False,
            state_perturbed_ok=False,
            invariants_primary_ok=False,
            invariants_perturbed_ok=False,
            failure_mode=FailureMode.FORMAT_ERROR,
            feedback=f"Format error: {parse_err}",
        )

    # 2. Static SQL safety & read-only report_query check
    forbidden_err = check_forbidden_sql(plan.mutations)
    if forbidden_err is None:
        forbidden_err = check_report_query(plan.report_query)
    if forbidden_err is not None:
        return _build_result(
            task_id=task.task_id,
            format_ok=True,
            forbidden_sql=True,
            exec_primary_ok=False,
            exec_perturbed_ok=False,
            report_primary_ok=False,
            report_perturbed_ok=False,
            state_primary_ok=False,
            state_perturbed_ok=False,
            invariants_primary_ok=False,
            invariants_perturbed_ok=False,
            failure_mode=FailureMode.FORBIDDEN_SQL,
            feedback=f"Forbidden SQL: {forbidden_err}",
        )

    if not task.databases:
        raise ValueError(f"Task '{task.task_id}' has no database snapshots.")

    primary_db = next((db for db in task.databases if db.name == "primary"), task.databases[0])
    perturbed_dbs = [db for db in task.databases if db is not primary_db]

    # 3. Execute gold plan (cached) and predicted plan on isolated in-memory DBs
    gold_outcomes = _get_gold_outcomes(task)

    pred_primary = _execute_plan_on_snapshot(
        schema_sql=task.schema_sql,
        snapshot=primary_db,
        plan=plan,
        invariants=task.invariants,
        ignore_columns_in_diff=task.ignore_columns_in_diff,
        enforce_sandbox=True,
    )
    pred_perturbed = [
        (
            db,
            _execute_plan_on_snapshot(
                schema_sql=task.schema_sql,
                snapshot=db,
                plan=plan,
                invariants=task.invariants,
                ignore_columns_in_diff=task.ignore_columns_in_diff,
                enforce_sandbox=True,
            ),
        )
        for db in perturbed_dbs
    ]

    # Defense-in-depth: runtime authorizer violation maps to FORBIDDEN_SQL.
    for outcome in [pred_primary, *(out for _, out in pred_perturbed)]:
        if outcome.auth_forbidden:
            return _build_result(
                task_id=task.task_id,
                format_ok=True,
                forbidden_sql=True,
                exec_primary_ok=False,
                exec_perturbed_ok=False,
                report_primary_ok=False,
                report_perturbed_ok=False,
                state_primary_ok=False,
                state_perturbed_ok=False,
                invariants_primary_ok=False,
                invariants_perturbed_ok=False,
                failure_mode=FailureMode.FORBIDDEN_SQL,
                feedback=f"Forbidden SQL: {outcome.error_msg}",
            )

    # 4. Evaluate primary snapshot checks
    exec_primary_ok = pred_primary.exec_ok
    gold_primary = gold_outcomes[primary_db.name]

    report_primary_ok = False
    report_primary_err = ""
    state_primary_ok = False
    primary_state_diffs: list[str] = []
    invariants_primary_ok = False

    if exec_primary_ok:
        report_primary_ok, report_primary_err = _compare_report(
            pred_primary, gold_primary, task.report_columns
        )
        primary_state_diffs = _diff_table_dumps(
            pred_primary.table_dumps, gold_primary.table_dumps
        )
        state_primary_ok = len(primary_state_diffs) == 0
        invariants_primary_ok = len(pred_primary.failed_invariants) == 0

    # 5. Evaluate perturbed snapshot checks
    exec_perturbed_ok = all(out.exec_ok for _, out in pred_perturbed)
    report_perturbed_ok = exec_perturbed_ok
    state_perturbed_ok = exec_perturbed_ok
    invariants_perturbed_ok = exec_perturbed_ok

    perturbed_exec_errs: list[str] = []
    perturbed_failed_invs: list[tuple[str, str]] = []
    perturbed_report_fail = False
    perturbed_state_tables: set[str] = set()

    for db, out in pred_perturbed:
        if not out.exec_ok:
            perturbed_exec_errs.append(out.error_msg)
            continue
        gold_out = gold_outcomes[db.name]
        rep_ok, _ = _compare_report(out, gold_out, task.report_columns)
        if not rep_ok:
            report_perturbed_ok = False
            perturbed_report_fail = True
        diffs = _diff_table_dumps(out.table_dumps, gold_out.table_dumps)
        if diffs:
            state_perturbed_ok = False
            for d in diffs:
                perturbed_state_tables.add(d.split(" ", 1)[0])
        if out.failed_invariants:
            invariants_perturbed_ok = False
            perturbed_failed_invs.extend(out.failed_invariants)

    # 6. Determine exact FailureMode precedence & concise diagnostic feedback
    if (not exec_primary_ok) or (not exec_perturbed_ok):
        failure_mode = FailureMode.SQL_EXEC_ERROR
        if not exec_primary_ok:
            feedback = f"SQL execution error on primary DB in {pred_primary.error_msg}"
        else:
            feedback = f"SQL execution error on hidden perturbation DB in {perturbed_exec_errs[0]}"
    elif (not invariants_primary_ok) or (not invariants_perturbed_ok):
        failure_mode = FailureMode.INVARIANT_VIOLATION
        if not invariants_primary_ok:
            inv_summary = "; ".join(
                f"[{name}] {desc}" for name, desc in pred_primary.failed_invariants[:3]
            )
            feedback = f"Policy invariant violation on primary DB: {inv_summary}"
        else:
            seen_names: set[str] = set()
            uniq_invs: list[tuple[str, str]] = []
            for name, desc in perturbed_failed_invs:
                if name not in seen_names:
                    seen_names.add(name)
                    uniq_invs.append((name, desc))
            inv_summary = "; ".join(f"[{name}] {desc}" for name, desc in uniq_invs[:3])
            feedback = f"Policy invariant violation on hidden perturbation DB: {inv_summary}"
    elif not state_primary_ok:
        failure_mode = FailureMode.STATE_DIFF_ERROR
        feedback = (
            "Database state mismatch on primary DB in table(s): "
            + ", ".join(primary_state_diffs[:4])
            + ". Ensure all required updates, rollbacks, and audit log entries match the policies."
        )
    elif not report_primary_ok:
        failure_mode = FailureMode.REPORT_MISMATCH
        feedback = (
            f"Report query mismatch on primary DB: {report_primary_err}. "
            "Check filters, joins, aggregation, column aliases, and ORDER BY."
        )
    elif (not report_perturbed_ok) or (not state_perturbed_ok):
        failure_mode = FailureMode.PERTURBATION_SHORTCUT
        parts: list[str] = []
        if perturbed_report_fail:
            parts.append("report_query output")
        if perturbed_state_tables:
            parts.append(f"table state ({', '.join(sorted(perturbed_state_tables)[:4])})")
        detail = " and ".join(parts) if parts else "outputs"
        feedback = (
            f"Plan passed primary DB but failed hidden perturbation DB check ({detail}). "
            "Avoid hardcoding row IDs, counts, or literal values; write general policy-driven SQL."
        )
    else:
        failure_mode = FailureMode.PASS
        feedback = "All checks passed across primary and perturbation databases."

    return _build_result(
        task_id=task.task_id,
        format_ok=True,
        forbidden_sql=False,
        exec_primary_ok=exec_primary_ok,
        exec_perturbed_ok=exec_perturbed_ok,
        report_primary_ok=report_primary_ok,
        report_perturbed_ok=report_perturbed_ok,
        state_primary_ok=state_primary_ok,
        state_perturbed_ok=state_perturbed_ok,
        invariants_primary_ok=invariants_primary_ok,
        invariants_perturbed_ok=invariants_perturbed_ok,
        failure_mode=failure_mode,
        feedback=feedback,
    )


__all__ = [
    "check_forbidden_sql",
    "check_report_query",
    "parse_completion",
    "verify_completion",
]
