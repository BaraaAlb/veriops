"""Held-out Out-of-Distribution (OOD) operational domain: logistics_ops.

Contains 10 distinct parameterized templates (3 Tier 1, 4 Tier 2, 3 Tier 3)
covering warehouse utilization and freeze guards, customs hold enforcement,
express staging/dispatch with unit reclamation, weight-capped batch dispatch,
and mandatory dispatch_log auditing. Completely self-contained (depends only on
stdlib and veriops.schemas).
"""

from __future__ import annotations

import random
import sqlite3
from typing import Any, Callable

from veriops.schemas import DBSnapshot, InvariantCheck, TaskSpec, WorkflowPlan

DOMAIN_NAME: str = "logistics_ops"
IS_OOD: bool = True

SCHEMA_SQL: str = (
    "CREATE TABLE warehouses (\n"
    "    id INTEGER PRIMARY KEY,\n"
    "    hub TEXT,\n"
    "    capacity INTEGER,\n"
    "    used_units INTEGER,\n"
    "    frozen INTEGER\n"
    ");\n"
    "CREATE TABLE shipments (\n"
    "    id INTEGER PRIMARY KEY,\n"
    "    warehouse_id INTEGER,\n"
    "    sku TEXT,\n"
    "    units INTEGER,\n"
    "    status TEXT,\n"
    "    priority INTEGER,\n"
    "    weight_kg INTEGER\n"
    ");\n"
    "CREATE TABLE customs_holds (\n"
    "    id INTEGER PRIMARY KEY,\n"
    "    shipment_id INTEGER,\n"
    "    cleared INTEGER,\n"
    "    reason TEXT\n"
    ");\n"
    "CREATE TABLE dispatch_log (\n"
    "    id INTEGER PRIMARY KEY AUTOINCREMENT,\n"
    "    shipment_id INTEGER,\n"
    "    action TEXT,\n"
    "    note TEXT\n"
    ");"
)

_HUBS: tuple[str, ...] = (
    "Rotterdam",
    "Hamburg",
    "Antwerp",
    "Singapore",
    "Memphis",
    "Dubai",
)

_SKUS: tuple[str, ...] = (
    "SKU-MED-10",
    "SKU-CHIP-40",
    "SKU-BATT-22",
    "SKU-OPT-88",
    "SKU-VALV-05",
    "SKU-SENS-71",
    "SKU-PUMP-33",
    "SKU-CELL-90",
)

_HOLD_REASONS: tuple[str, ...] = (
    "TARIFF_REVIEW",
    "DOC_MISMATCH",
    "SANCTION_CHECK",
    "BIO_INSPECT",
    "VALUATION_AUDIT",
)

_SNAPSHOT_NAMES: tuple[str, str, str] = ("primary", "perturbed_1", "perturbed_2")


def _sql_literal(value: Any) -> str:
    if value is None:
        return "NULL"
    if isinstance(value, bool):
        return "1" if value else "0"
    if isinstance(value, (int, float)):
        return str(value)
    escaped = str(value).replace("'", "''")
    return f"'{escaped}'"


def _build_inserts(
    warehouses: list[tuple[int, str, int, int, int]],
    shipments: list[tuple[int, int, str, int, str, int, int]],
    customs_holds: list[tuple[int, int, int, str]],
    dispatch_logs: list[tuple[int, str, str]] | None = None,
) -> str:
    lines: list[str] = []
    for row in warehouses:
        vals = ", ".join(_sql_literal(v) for v in row)
        lines.append(
            "INSERT INTO warehouses (id, hub, capacity, used_units, frozen) "
            f"VALUES ({vals});"
        )
    for row in shipments:
        vals = ", ".join(_sql_literal(v) for v in row)
        lines.append(
            "INSERT INTO shipments (id, warehouse_id, sku, units, status, priority, weight_kg) "
            f"VALUES ({vals});"
        )
    for row in customs_holds:
        vals = ", ".join(_sql_literal(v) for v in row)
        lines.append(
            "INSERT INTO customs_holds (id, shipment_id, cleared, reason) "
            f"VALUES ({vals});"
        )
    if dispatch_logs:
        for row in dispatch_logs:
            vals = ", ".join(_sql_literal(v) for v in row)
            lines.append(
                "INSERT INTO dispatch_log (shipment_id, action, note) "
                f"VALUES ({vals});"
            )
    return "\n".join(lines)


def _render_preview(setup_sql: str, max_rows: int = 8) -> str:
    conn = sqlite3.connect(":memory:")
    try:
        conn.executescript(SCHEMA_SQL)
        conn.executescript(setup_sql)
        sections: list[str] = []
        for table in ("warehouses", "shipments", "customs_holds", "dispatch_log"):
            total = conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
            cur = conn.execute(f"SELECT * FROM {table} LIMIT {max_rows}")
            cols = [d[0] for d in (cur.description or [])]
            rows = cur.fetchall()
            if not rows:
                sections.append(f"{table} (0 rows): (empty)")
                continue
            header = " | ".join(cols)
            body = [
                " | ".join("NULL" if v is None else str(v) for v in row)
                for row in rows
            ]
            suffix = f" [showing {len(rows)}/{total}]" if total > len(rows) else ""
            sections.append(
                f"{table} ({total} rows{suffix}):\n{header}\n" + "\n".join(body)
            )
        return "\n\n".join(sections)
    finally:
        conn.close()


def _snapshot_id_bases(snap_idx: int, rng: random.Random) -> tuple[int, int, int]:
    """Return strictly disjoint (warehouse_id, shipment_id, hold_id) starting bases."""
    if snap_idx == 0:
        return (
            100 + rng.randint(1, 20),
            200 + rng.randint(1, 20),
            300 + rng.randint(1, 20),
        )
    if snap_idx == 1:
        return (
            400 + rng.randint(1, 30),
            500 + rng.randint(1, 30),
            600 + rng.randint(1, 30),
        )
    return (
        700 + rng.randint(1, 30),
        800 + rng.randint(1, 30),
        900 + rng.randint(1, 30),
    )


def _verify_task_locally(task: TaskSpec) -> tuple[bool, str]:
    """Quick local oracle verification ensuring valid SQL, invariants, and distinct reports."""
    reports: list[tuple[tuple[str, ...], tuple[tuple[Any, ...], ...]]] = []
    for snap in task.databases:
        conn = sqlite3.connect(":memory:")
        try:
            conn.executescript(task.schema_sql)
            conn.executescript(snap.setup_sql)
            with conn:
                for stmt in task.gold_plan.mutations:
                    conn.execute(stmt)
            cur = conn.execute(task.gold_plan.report_query)
            cols = tuple(d[0] for d in (cur.description or []))
            if list(cols) != task.report_columns:
                return False, f"cols mismatch: {cols} != {task.report_columns}"
            rows = tuple(
                tuple(round(v, 6) if isinstance(v, float) else v for v in r)
                for r in cur.fetchall()
            )
            if not rows:
                return False, f"empty report on {snap.name}"
            reports.append((cols, rows))
            for inv in task.invariants:
                val = conn.execute(inv.sql).fetchone()[0]
                if val != inv.expected_value:
                    return False, f"invariant {inv.name} failed on {snap.name}: got {val}"
        finally:
            conn.close()
    if len(set(reports)) < 3:
        return False, "reports not pairwise distinct across 3 snapshots"
    return True, "ok"


# ---------------------------------------------------------------------------
# TIER 1 TEMPLATES (3 templates)
# ---------------------------------------------------------------------------


def _tmpl_t1_hub_backlog_summary(
    task_id: str, split: str, rng: random.Random
) -> TaskSpec:
    min_priority = rng.choice([3, 4])
    min_weight = rng.choice([50, 80, 100])
    databases: list[DBSnapshot] = []

    for s_idx, snap_name in enumerate(_SNAPSHOT_NAMES):
        w_id, s_id, ch_id = _snapshot_id_bases(s_idx, rng)
        hubs = list(_HUBS)
        rng.shuffle(hubs)
        h0, h1, h2, h3 = hubs[:4]
        skus = list(_SKUS)
        rng.shuffle(skus)

        warehouses = [
            (w_id, h0, 400, 180 + 10 * s_idx, 0),
            (w_id + 1, h1, 450, 210 + 10 * s_idx, 0),
            (w_id + 2, h2, 350, 150 + 10 * s_idx, 0),
            (w_id + 3, h3, 500, 300, 1),  # frozen decoy warehouse
        ]
        shipments: list[tuple[int, int, str, int, str, int, int]] = []
        holds: list[tuple[int, int, int, str]] = []

        # Qualifying PENDING shipments in operational warehouses (no uncleared hold)
        qual_wh = (
            [w_id, w_id, w_id + 1]
            if s_idx == 0
            else (
                [w_id, w_id + 1, w_id + 1, w_id + 2]
                if s_idx == 1
                else [w_id, w_id, w_id + 1, w_id + 2, w_id + 2]
            )
        )
        for k, wid in enumerate(qual_wh):
            units = 20 + 10 * k + 5 * s_idx
            weight = min_weight + 20 * k + 15 * s_idx
            prio = min(5, min_priority + (k % (6 - min_priority)))
            shipments.append((s_id, wid, skus[k % len(skus)], units, "PENDING", prio, weight))
            if k == 0:
                # Cleared customs hold (cleared=1 -> STILL eligible!)
                holds.append((ch_id, s_id, 1, rng.choice(_HOLD_REASONS)))
                ch_id += 1
            s_id += 1

        # Decoy 1: uncleared customs hold (cleared=0 -> MUST exclude)
        shipments.append((s_id, w_id, skus[4], 35, "PENDING", 5, min_weight + 70))
        holds.append((ch_id, s_id, 0, rng.choice(_HOLD_REASONS)))
        s_id += 1
        ch_id += 1

        # Decoy 2: frozen warehouse (w_id + 3 -> MUST exclude)
        shipments.append((s_id, w_id + 3, skus[5], 45, "PENDING", 5, min_weight + 90))
        s_id += 1

        # Decoy 3: boundary priority (min_priority - 1 -> MUST exclude)
        shipments.append((s_id, w_id + 1, skus[6], 30, "PENDING", min_priority - 1, min_weight + 40))
        s_id += 1

        # Decoy 4: boundary weight (min_weight - 1 -> MUST exclude)
        shipments.append((s_id, w_id + 2, skus[7], 25, "PENDING", 5, min_weight - 1))
        s_id += 1

        # Decoy 5: DISPATCHED status (not PENDING -> MUST exclude)
        shipments.append((s_id, w_id, skus[0], 40, "DISPATCHED", 5, min_weight + 110))

        databases.append(
            DBSnapshot(
                name=snap_name,
                setup_sql=_build_inserts(warehouses, shipments, holds),
            )
        )

    report_query = (
        "SELECT w.hub AS hub, "
        "COUNT(*) AS shipment_count, "
        "SUM(s.units) AS total_units, "
        "SUM(s.weight_kg) AS total_weight_kg "
        "FROM shipments s "
        "JOIN warehouses w ON w.id = s.warehouse_id "
        f"WHERE w.frozen = 0 AND s.status = 'PENDING' "
        f"AND s.priority >= {min_priority} AND s.weight_kg >= {min_weight} "
        "AND NOT EXISTS ("
        "SELECT 1 FROM customs_holds ch WHERE ch.shipment_id = s.id AND ch.cleared = 0"
        ") "
        "GROUP BY w.hub "
        "ORDER BY total_weight_kg DESC, hub ASC"
    )
    invariants = [
        InvariantCheck(
            name="warehouse_capacity_valid",
            description="Warehouse used_units must stay within [0, capacity].",
            sql="SELECT COUNT(*) FROM warehouses WHERE used_units < 0 OR used_units > capacity",
            expected_value=0,
        ),
        InvariantCheck(
            name="positive_shipment_units_and_weight",
            description="All shipments keep positive units and weight_kg.",
            sql="SELECT COUNT(*) FROM shipments WHERE units <= 0 OR weight_kg <= 0",
            expected_value=0,
        ),
    ]
    return TaskSpec(
        task_id=task_id,
        split=split,
        domain=DOMAIN_NAME,
        tier=1,
        template_id="log_t1_hub_backlog_summary",
        schema_sql=SCHEMA_SQL,
        sample_preview=_render_preview(databases[0].setup_sql),
        policies=[
            "Read-only analytics task: do not mutate any table (`mutations` must be empty).",
            f"Include only `'PENDING'` shipments stored in operational warehouses (`warehouses.frozen = 0`) with `priority >= {min_priority}` and `weight_kg >= {min_weight}`.",
            "Exclude any shipment that has an uncleared customs hold (`customs_holds.cleared = 0`); shipments with no customs hold or with `cleared = 1` are eligible.",
            "Group by `warehouses.hub`, exclude hubs with zero qualifying shipments, and order by `total_weight_kg DESC, hub ASC`.",
        ],
        ticket=(
            f"Summarize the dispatchable `'PENDING'` freight backlog (priority >= {min_priority}, weight >= {min_weight} kg) "
            "across operational non-frozen hubs, excluding customs-blocked shipments."
        ),
        report_columns=["hub", "shipment_count", "total_units", "total_weight_kg"],
        databases=databases,
        invariants=invariants,
        gold_plan=WorkflowPlan(mutations=[], report_query=report_query),
        gold_reasoning=(
            "This is a read-only aggregation, so `mutations` is empty. "
            f"Join `shipments` to `warehouses` requiring `frozen = 0`, `status = 'PENDING'`, `priority >= {min_priority}`, and `weight_kg >= {min_weight}`. "
            "Use `NOT EXISTS` on `customs_holds` with `cleared = 0` so both unheld and customs-cleared shipments qualify. "
            "Group by `warehouses.hub` returning `shipment_count`, `total_units`, and `total_weight_kg`, ordered by `total_weight_kg DESC, hub ASC`."
        ),
        ignore_columns_in_diff={},
    )


def _tmpl_t1_hold_heavy_pending(
    task_id: str, split: str, rng: random.Random
) -> TaskSpec:
    weight_limit = rng.choice([150, 200, 250])
    max_priority = rng.choice([2, 3])
    databases: list[DBSnapshot] = []

    for s_idx, snap_name in enumerate(_SNAPSHOT_NAMES):
        w_id, s_id, ch_id = _snapshot_id_bases(s_idx, rng)
        hubs = list(_HUBS)
        rng.shuffle(hubs)
        skus = list(_SKUS)
        rng.shuffle(skus)

        warehouses = [
            (w_id, hubs[0], 500, 220, 0),
            (w_id + 1, hubs[1], 450, 200, 0),
            (w_id + 2, hubs[2], 400, 310, 1),
        ]
        shipments: list[tuple[int, int, str, int, str, int, int]] = []
        holds: list[tuple[int, int, int, str]] = []

        # Qualifying heavy low/moderate-priority PENDING shipments (weight_kg > weight_limit, priority <= max_priority)
        n_qual = 2 + s_idx
        for k in range(n_qual):
            units = 25 + 10 * k
            weight = weight_limit + 30 * (k + 1) + 15 * s_idx
            prio = 1 + (k % max_priority)
            shipments.append((s_id, w_id + (k % 2), skus[k % len(skus)], units, "PENDING", prio, weight))
            s_id += 1

        # Decoy 1: exact boundary weight == weight_limit (must stay PENDING)
        shipments.append((s_id, w_id, skus[4], 20, "PENDING", max_priority, weight_limit))
        s_id += 1

        # Decoy 2: high priority (max_priority + 1) heavy PENDING (must stay PENDING)
        shipments.append((s_id, w_id + 1, skus[5], 30, "PENDING", max_priority + 1, weight_limit + 90))
        holds.append((ch_id, s_id, 0, rng.choice(_HOLD_REASONS)))
        s_id += 1

        # Decoy 3: STAGED heavy low-priority (not PENDING -> must stay STAGED)
        shipments.append((s_id, w_id, skus[6], 35, "STAGED", 1, weight_limit + 120))
        s_id += 1

        # Decoy 4: DISPATCHED heavy low-priority (must stay DISPATCHED)
        shipments.append((s_id, w_id + 2, skus[7], 15 + 5 * s_idx, "DISPATCHED", 2, weight_limit + 60))

        databases.append(
            DBSnapshot(
                name=snap_name,
                setup_sql=_build_inserts(warehouses, shipments, holds),
            )
        )

    mutation = (
        "UPDATE shipments SET status = 'HOLD' "
        f"WHERE status = 'PENDING' AND weight_kg > {weight_limit} AND priority <= {max_priority}"
    )
    report_query = (
        "SELECT status AS status, "
        "COUNT(*) AS shipment_count, "
        "SUM(units) AS total_units, "
        "SUM(weight_kg) AS total_weight_kg "
        "FROM shipments "
        "GROUP BY status "
        "ORDER BY status ASC"
    )
    invariants = [
        InvariantCheck(
            name="no_unheld_heavy_low_priority_pending",
            description=f"No PENDING shipment with weight_kg > {weight_limit} and priority <= {max_priority} may remain.",
            sql=(
                "SELECT COUNT(*) FROM shipments "
                f"WHERE status = 'PENDING' AND weight_kg > {weight_limit} AND priority <= {max_priority}"
            ),
            expected_value=0,
        ),
        InvariantCheck(
            name="no_high_priority_held",
            description=f"No shipment with priority > {max_priority} may be placed on HOLD.",
            sql=f"SELECT COUNT(*) FROM shipments WHERE status = 'HOLD' AND priority > {max_priority}",
            expected_value=0,
        ),
        InvariantCheck(
            name="no_non_heavy_shipment_held",
            description=f"No shipment with weight_kg <= {weight_limit} may be placed on HOLD.",
            sql=f"SELECT COUNT(*) FROM shipments WHERE status = 'HOLD' AND weight_kg <= {weight_limit}",
            expected_value=0,
        ),
    ]
    return TaskSpec(
        task_id=task_id,
        split=split,
        domain=DOMAIN_NAME,
        tier=1,
        template_id="log_t1_hold_heavy_pending",
        schema_sql=SCHEMA_SQL,
        sample_preview=_render_preview(databases[0].setup_sql),
        policies=[
            f"Update `shipments.status` to `'HOLD'` ONLY for rows with `status = 'PENDING'`, `weight_kg > {weight_limit}` (strictly greater), and `priority <= {max_priority}`.",
            f"Do not modify shipments with `weight_kg <= {weight_limit}`, `priority > {max_priority}`, or statuses other than `'PENDING'`.",
            "Do not modify `warehouses`, `customs_holds`, or `dispatch_log`.",
            "Report final `shipment_count`, `total_units`, and `total_weight_kg` grouped by `status`, ordered by `status ASC`.",
        ],
        ticket=(
            f"Defer heavy low-priority freight by placing `'PENDING'` shipments strictly heavier than {weight_limit} kg "
            f"with priority <= {max_priority} onto `'HOLD'`, then summarize all shipments by status."
        ),
        report_columns=["status", "shipment_count", "total_units", "total_weight_kg"],
        databases=databases,
        invariants=invariants,
        gold_plan=WorkflowPlan(mutations=[mutation], report_query=report_query),
        gold_reasoning=(
            f"Run a single UPDATE on `shipments` setting `status = 'HOLD'` where `status = 'PENDING'`, `weight_kg > {weight_limit}`, and `priority <= {max_priority}`. "
            "Using strict `>` preserves boundary-weight shipments, while filtering `priority <= max_priority` and `status = 'PENDING'` protects high-priority and already-staged shipments. "
            "Then aggregate `shipments` by `status` returning `shipment_count`, `total_units`, and `total_weight_kg` ordered by `status ASC`."
        ),
        ignore_columns_in_diff={},
    )


def _tmpl_t1_freeze_near_full_warehouses(
    task_id: str, split: str, rng: random.Random
) -> TaskSpec:
    buffer_units = rng.choice([40, 50, 60])
    databases: list[DBSnapshot] = []

    for s_idx, snap_name in enumerate(_SNAPSHOT_NAMES):
        w_id, s_id, ch_id = _snapshot_id_bases(s_idx, rng)
        hubs = list(_HUBS)
        rng.shuffle(hubs)
        skus = list(_SKUS)
        rng.shuffle(skus)

        warehouses: list[tuple[int, str, int, int, int]] = []
        shipments: list[tuple[int, int, str, int, str, int, int]] = []
        holds: list[tuple[int, int, int, str]] = []

        # 1 + s_idx operational warehouses strictly below free-space buffer (must freeze)
        n_qual = 1 + s_idx
        for k in range(n_qual):
            cap = 300 + 50 * k
            free_space = 10 + 10 * k  # strictly < buffer_units (min 40)
            used = cap - free_space
            warehouses.append((w_id, hubs[k], cap, used, 0))
            shipments.append((s_id, w_id, skus[k], 30, "STAGED", 3, 90))
            w_id += 1
            s_id += 1

        # Decoy 1: operational warehouse at EXACT boundary (capacity - used_units == buffer_units -> stay unfrozen)
        cap_b = 400 + 20 * s_idx
        warehouses.append((w_id, hubs[n_qual], cap_b, cap_b - buffer_units, 0))
        shipments.append((s_id, w_id, skus[4], 25, "PENDING", 4, 80))
        w_id += 1
        s_id += 1

        # Decoy 2: operational warehouse well above buffer (stay unfrozen)
        cap_c = 500
        warehouses.append((w_id, hubs[n_qual + 1], cap_c, cap_c - (buffer_units + 80 + 15 * s_idx), 0))
        shipments.append((s_id, w_id, skus[5], 20, "PENDING", 2, 60))
        holds.append((ch_id, s_id, 0, rng.choice(_HOLD_REASONS)))
        w_id += 1
        s_id += 1

        # Decoy 3: already-frozen warehouse with ample free space (must stay frozen=1)
        warehouses.append((w_id, hubs[n_qual + 2], 450, 450 - (buffer_units + 60), 1))

        databases.append(
            DBSnapshot(
                name=snap_name,
                setup_sql=_build_inserts(warehouses, shipments, holds),
            )
        )

    mutation = (
        "UPDATE warehouses SET frozen = 1 "
        f"WHERE frozen = 0 AND (capacity - used_units) < {buffer_units}"
    )
    report_query = (
        "SELECT hub AS hub, "
        "frozen AS frozen, "
        "capacity AS capacity, "
        "used_units AS used_units, "
        "(capacity - used_units) AS free_units "
        "FROM warehouses "
        "ORDER BY frozen DESC, free_units ASC, hub ASC"
    )
    invariants = [
        InvariantCheck(
            name="no_unfrozen_warehouse_below_buffer",
            description=f"No unfrozen warehouse may have free space < {buffer_units} units.",
            sql=f"SELECT COUNT(*) FROM warehouses WHERE frozen = 0 AND (capacity - used_units) < {buffer_units}",
            expected_value=0,
        ),
        InvariantCheck(
            name="valid_warehouse_used_units",
            description="All warehouses maintain 0 <= used_units <= capacity.",
            sql="SELECT COUNT(*) FROM warehouses WHERE used_units < 0 OR used_units > capacity",
            expected_value=0,
        ),
    ]
    return TaskSpec(
        task_id=task_id,
        split=split,
        domain=DOMAIN_NAME,
        tier=1,
        template_id="log_t1_freeze_near_full_warehouses",
        schema_sql=SCHEMA_SQL,
        sample_preview=_render_preview(databases[0].setup_sql),
        policies=[
            f"Freeze (`frozen = 1`) every operational warehouse (`frozen = 0`) whose remaining free space `(capacity - used_units)` is strictly less than `{buffer_units}`.",
            f"Leave warehouses with `(capacity - used_units) >= {buffer_units}` unchanged and never unfreeze already-frozen warehouses (`frozen = 1`).",
            "Do not modify `shipments`, `customs_holds`, or `dispatch_log`.",
            "Report `hub`, `frozen`, `capacity`, `used_units`, and `free_units` (`capacity - used_units`) for all warehouses, ordered by `frozen DESC, free_units ASC, hub ASC`.",
        ],
        ticket=(
            f"Apply a safety intake freeze (`frozen = 1`) to any operational warehouse with strictly fewer than {buffer_units} "
            "free units remaining, then report post-freeze warehouse capacity headroom."
        ),
        report_columns=["hub", "frozen", "capacity", "used_units", "free_units"],
        databases=databases,
        invariants=invariants,
        gold_plan=WorkflowPlan(mutations=[mutation], report_query=report_query),
        gold_reasoning=(
            f"Update `warehouses` setting `frozen = 1` where `frozen = 0` and `(capacity - used_units) < {buffer_units}`. "
            "Strict `<` keeps boundary warehouses at exact buffer unfrozen, and filtering `frozen = 0` guarantees already-frozen warehouses stay frozen. "
            "Then select `hub`, `frozen`, `capacity`, `used_units`, and `(capacity - used_units) AS free_units` ordered by `frozen DESC, free_units ASC, hub ASC`."
        ),
        ignore_columns_in_diff={},
    )


# ---------------------------------------------------------------------------
# TIER 2 TEMPLATES (4 templates — all mutate dispatch_log)
# ---------------------------------------------------------------------------


def _tmpl_t2_dispatch_cleared_shipments(
    task_id: str, split: str, rng: random.Random
) -> TaskSpec:
    min_priority = rng.choice([3, 4])
    databases: list[DBSnapshot] = []

    for s_idx, snap_name in enumerate(_SNAPSHOT_NAMES):
        w_id, s_id, ch_id = _snapshot_id_bases(s_idx, rng)
        hubs = list(_HUBS)
        rng.shuffle(hubs)
        h0, h1, h2, h3 = hubs[:4]
        skus = list(_SKUS)
        rng.shuffle(skus)

        w0, w1, w2, w3 = w_id, w_id + 1, w_id + 2, w_id + 3
        warehouses = [
            (w0, h0, 500, 260 + 15 * s_idx, 0),
            (w1, h1, 500, 240 + 10 * s_idx, 0),
            (w2, h2, 450, 210 + 20 * s_idx, 0),
            (w3, h3, 400, 230, 1),  # frozen decoy warehouse
        ]
        shipments: list[tuple[int, int, str, int, str, int, int]] = []
        holds: list[tuple[int, int, int, str]] = []

        # Qualifying STAGED high-priority shipments in operational warehouses with cleared=1 customs hold
        qual_wh = [w0, w1] if s_idx == 0 else ([w0, w0, w2] if s_idx == 1 else [w0, w1, w1, w2])
        for k, wid in enumerate(qual_wh):
            units = 25 + 10 * k + 5 * s_idx
            prio = min(5, min_priority + (k % (6 - min_priority)))
            shipments.append((s_id, wid, skus[k % len(skus)], units, "STAGED", prio, 80 + 20 * k))
            holds.append((ch_id, s_id, 1, rng.choice(_HOLD_REASONS)))
            s_id += 1
            ch_id += 1

        # Decoy 1: STAGED high-priority in operational w0 with UNCLEARED customs hold (cleared=0)
        shipments.append((s_id, w0, skus[4], 30, "STAGED", 5, 110))
        holds.append((ch_id, s_id, 0, rng.choice(_HOLD_REASONS)))
        s_id += 1
        ch_id += 1

        # Decoy 2: STAGED high-priority in operational w1 with NO customs_holds record
        shipments.append((s_id, w1, skus[5], 20, "STAGED", 5, 95))
        s_id += 1

        # Decoy 3: STAGED low-priority (min_priority - 1) with cleared=1
        shipments.append((s_id, w1, skus[6], 35, "STAGED", min_priority - 1, 75))
        holds.append((ch_id, s_id, 1, rng.choice(_HOLD_REASONS)))
        s_id += 1
        ch_id += 1

        # Decoy 4: PENDING high-priority with cleared=1 (not STAGED)
        shipments.append((s_id, w2, skus[7], 40, "PENDING", 5, 130))
        holds.append((ch_id, s_id, 1, rng.choice(_HOLD_REASONS)))
        s_id += 1
        ch_id += 1

        # Decoy 5: STAGED high-priority with cleared=1 in FROZEN warehouse w3
        shipments.append((s_id, w3, skus[0], 50, "STAGED", 5, 140))
        holds.append((ch_id, s_id, 1, rng.choice(_HOLD_REASONS)))

        databases.append(
            DBSnapshot(
                name=snap_name,
                setup_sql=_build_inserts(warehouses, shipments, holds),
            )
        )

    mutations = [
        (
            "INSERT INTO dispatch_log (shipment_id, action, note) "
            "SELECT s.id, 'DISPATCH', 'CUSTOMS_CLEARED' "
            "FROM shipments s "
            "JOIN warehouses w ON w.id = s.warehouse_id "
            "JOIN customs_holds ch ON ch.shipment_id = s.id "
            f"WHERE w.frozen = 0 AND s.status = 'STAGED' "
            f"AND s.priority >= {min_priority} AND ch.cleared = 1 "
            "ORDER BY s.id ASC"
        ),
        (
            "UPDATE warehouses "
            "SET used_units = used_units - COALESCE(("
            "SELECT SUM(s.units) FROM shipments s "
            "JOIN customs_holds ch ON ch.shipment_id = s.id "
            f"WHERE s.warehouse_id = warehouses.id AND s.status = 'STAGED' "
            f"AND s.priority >= {min_priority} AND ch.cleared = 1"
            "), 0) "
            "WHERE frozen = 0"
        ),
        (
            "UPDATE shipments SET status = 'DISPATCHED' "
            f"WHERE status = 'STAGED' AND priority >= {min_priority} "
            "AND warehouse_id IN (SELECT id FROM warehouses WHERE frozen = 0) "
            "AND id IN (SELECT shipment_id FROM customs_holds WHERE cleared = 1)"
        ),
    ]
    report_query = (
        "SELECT w.hub AS hub, "
        "w.used_units AS used_units, "
        "COALESCE(SUM(CASE WHEN s.status = 'DISPATCHED' THEN s.units ELSE 0 END), 0) AS dispatched_units, "
        "SUM(CASE WHEN s.status = 'STAGED' THEN 1 ELSE 0 END) AS remaining_staged "
        "FROM warehouses w "
        "LEFT JOIN shipments s ON s.warehouse_id = w.id "
        "GROUP BY w.id, w.hub, w.used_units "
        "ORDER BY dispatched_units DESC, w.hub ASC"
    )
    invariants = [
        InvariantCheck(
            name="no_eligible_cleared_staged_left",
            description="No eligible customs-cleared STAGED shipment in an operational warehouse may remain undispatched.",
            sql=(
                "SELECT COUNT(*) FROM shipments s "
                "JOIN warehouses w ON w.id = s.warehouse_id "
                "JOIN customs_holds ch ON ch.shipment_id = s.id "
                f"WHERE w.frozen = 0 AND s.status = 'STAGED' "
                f"AND s.priority >= {min_priority} AND ch.cleared = 1"
            ),
            expected_value=0,
        ),
        InvariantCheck(
            name="no_frozen_or_uncleared_dispatched",
            description="No shipment from a frozen warehouse or with an uncleared customs hold may be DISPATCHED.",
            sql=(
                "SELECT COUNT(*) FROM shipments s "
                "JOIN warehouses w ON w.id = s.warehouse_id "
                "LEFT JOIN customs_holds ch ON ch.shipment_id = s.id "
                "WHERE s.status = 'DISPATCHED' AND (w.frozen = 1 OR ch.cleared IS NULL OR ch.cleared = 0)"
            ),
            expected_value=0,
        ),
        InvariantCheck(
            name="warehouse_used_units_in_bounds",
            description="Warehouse used_units must stay within [0, capacity].",
            sql="SELECT COUNT(*) FROM warehouses WHERE used_units < 0 OR used_units > capacity",
            expected_value=0,
        ),
        InvariantCheck(
            name="all_dispatched_shipments_logged",
            description="Every DISPATCHED shipment must have a DISPATCH / CUSTOMS_CLEARED entry in dispatch_log.",
            sql=(
                "SELECT COUNT(*) FROM shipments s "
                "WHERE s.status = 'DISPATCHED' "
                "AND NOT EXISTS ("
                "SELECT 1 FROM dispatch_log dl "
                "WHERE dl.shipment_id = s.id AND dl.action = 'DISPATCH' AND dl.note = 'CUSTOMS_CLEARED')"
            ),
            expected_value=0,
        ),
    ]
    return TaskSpec(
        task_id=task_id,
        split=split,
        domain=DOMAIN_NAME,
        tier=2,
        template_id="log_t2_dispatch_cleared_shipments",
        schema_sql=SCHEMA_SQL,
        sample_preview=_render_preview(databases[0].setup_sql),
        policies=[
            f"Dispatch ONLY `'STAGED'` shipments with `priority >= {min_priority}` stored in operational (`warehouses.frozen = 0`) warehouses that have an explicit cleared customs hold record (`customs_holds.cleared = 1`).",
            "Never dispatch shipments from frozen warehouses (`frozen = 1`), shipments with `cleared = 0`, shipments lacking a `customs_holds` record, `'PENDING'` shipments, or lower-priority shipments.",
            "For every dispatched shipment: subtract its `units` from its warehouse's `used_units`, set `shipments.status = 'DISPATCHED'`, and insert one `dispatch_log` row with `(shipment_id, 'DISPATCH', 'CUSTOMS_CLEARED')`.",
            "Report per warehouse (`hub`): updated `used_units`, `dispatched_units` (sum of `units` for `'DISPATCHED'` shipments), and `remaining_staged` (count of `'STAGED'` shipments), ordered by `dispatched_units DESC, hub ASC`.",
        ],
        ticket=(
            f"Release all customs-cleared (`cleared = 1`) `'STAGED'` shipments with priority >= {min_priority} "
            "from operational warehouses: log each release to `dispatch_log`, deduct dispatched units from warehouse `used_units`, "
            "mark shipments `'DISPATCHED'`, and report hub utilization and dispatched volume."
        ),
        report_columns=["hub", "used_units", "dispatched_units", "remaining_staged"],
        databases=databases,
        invariants=invariants,
        gold_plan=WorkflowPlan(mutations=mutations, report_query=report_query),
        gold_reasoning=(
            f"Log qualifying `'STAGED'` shipments (`w.frozen = 0`, `s.priority >= {min_priority}`, `ch.cleared = 1`) into `dispatch_log` first while their status is still `'STAGED'`. "
            "Next deduct each operational warehouse's summed qualifying `units` from `warehouses.used_units` using a correlated subquery with `COALESCE(..., 0)`. "
            "Then update qualifying shipments to `status = 'DISPATCHED'`, leaving frozen warehouses, uncleared holds, and uninspected shipments untouched. "
            "Finally report `hub`, `used_units`, `dispatched_units`, and `remaining_staged` via `LEFT JOIN`, ordered by `dispatched_units DESC, hub ASC`."
        ),
        ignore_columns_in_diff={"dispatch_log": ["id"]},
    )


def _tmpl_t2_hold_customs_blocked(
    task_id: str, split: str, rng: random.Random
) -> TaskSpec:
    reasons = list(_HOLD_REASONS)
    rng.shuffle(reasons)
    target_reason, other_reason = reasons[0], reasons[1]
    databases: list[DBSnapshot] = []

    for s_idx, snap_name in enumerate(_SNAPSHOT_NAMES):
        w_id, s_id, ch_id = _snapshot_id_bases(s_idx, rng)
        hubs = list(_HUBS)
        rng.shuffle(hubs)
        h0, h1, h2, h3 = hubs[:4]
        skus = list(_SKUS)
        rng.shuffle(skus)

        w0, w1, w2, w3 = w_id, w_id + 1, w_id + 2, w_id + 3
        warehouses = [
            (w0, h0, 450, 200, 0),
            (w1, h1, 450, 190, 0),
            (w2, h2, 400, 180, 0),
            (w3, h3, 400, 220, 1),  # frozen decoy warehouse
        ]
        shipments: list[tuple[int, int, str, int, str, int, int]] = []
        holds: list[tuple[int, int, int, str]] = []

        # Qualifying PENDING/STAGED shipments in operational warehouses with uncleared target_reason hold
        qual_specs = (
            [(w0, "PENDING"), (w1, "STAGED")]
            if s_idx == 0
            else (
                [(w0, "PENDING"), (w0, "STAGED"), (w2, "PENDING")]
                if s_idx == 1
                else [(w0, "STAGED"), (w1, "PENDING"), (w1, "STAGED"), (w2, "PENDING")]
            )
        )
        for k, (wid, st) in enumerate(qual_specs):
            units = 20 + 15 * k + 5 * s_idx
            shipments.append((s_id, wid, skus[k % len(skus)], units, st, 2 + (k % 4), 70 + 25 * k))
            holds.append((ch_id, s_id, 0, target_reason))
            s_id += 1
            ch_id += 1

        # Decoy 1: already CLEARED (cleared=1) target_reason hold in w0 (must NOT hold)
        shipments.append((s_id, w0, skus[4], 30, "PENDING", 4, 90))
        holds.append((ch_id, s_id, 1, target_reason))
        s_id += 1
        ch_id += 1

        # Decoy 2: uncleared hold with DIFFERENT reason (other_reason) in w1 (must NOT hold)
        shipments.append((s_id, w1, skus[5], 25, "STAGED", 3, 100))
        holds.append((ch_id, s_id, 0, other_reason))
        s_id += 1
        ch_id += 1

        # Decoy 3: CANCELLED shipment with uncleared target_reason in w2 (not PENDING/STAGED -> must NOT hold)
        shipments.append((s_id, w2, skus[6], 15, "CANCELLED", 2, 60))
        holds.append((ch_id, s_id, 0, target_reason))
        s_id += 1
        ch_id += 1

        # Decoy 4: PENDING shipment with uncleared target_reason in FROZEN warehouse w3 (must NOT hold)
        shipments.append((s_id, w3, skus[7], 40, "PENDING", 5, 130))
        holds.append((ch_id, s_id, 0, target_reason))

        databases.append(
            DBSnapshot(
                name=snap_name,
                setup_sql=_build_inserts(warehouses, shipments, holds),
            )
        )

    mutations = [
        (
            "INSERT INTO dispatch_log (shipment_id, action, note) "
            f"SELECT s.id, 'CUSTOMS_HOLD', '{target_reason}' "
            "FROM shipments s "
            "JOIN warehouses w ON w.id = s.warehouse_id "
            "JOIN customs_holds ch ON ch.shipment_id = s.id "
            "WHERE w.frozen = 0 AND s.status IN ('PENDING', 'STAGED') "
            f"AND ch.cleared = 0 AND ch.reason = '{target_reason}' "
            "ORDER BY s.id ASC"
        ),
        (
            "UPDATE shipments SET status = 'HOLD' "
            "WHERE status IN ('PENDING', 'STAGED') "
            "AND warehouse_id IN (SELECT id FROM warehouses WHERE frozen = 0) "
            f"AND id IN (SELECT shipment_id FROM customs_holds WHERE cleared = 0 AND reason = '{target_reason}')"
        ),
    ]
    report_query = (
        "SELECT w.hub AS hub, "
        "SUM(CASE WHEN s.status = 'HOLD' THEN 1 ELSE 0 END) AS held_count, "
        "COALESCE(SUM(CASE WHEN s.status = 'HOLD' THEN s.units ELSE 0 END), 0) AS held_units, "
        "SUM(CASE WHEN s.status IN ('PENDING', 'STAGED') THEN 1 ELSE 0 END) AS open_count "
        "FROM warehouses w "
        "LEFT JOIN shipments s ON s.warehouse_id = w.id "
        "GROUP BY w.hub "
        "ORDER BY held_units DESC, w.hub ASC"
    )
    invariants = [
        InvariantCheck(
            name="no_unheld_blocked_shipments",
            description=f"No PENDING/STAGED shipment in an operational warehouse with uncleared {target_reason} hold may remain open.",
            sql=(
                "SELECT COUNT(*) FROM shipments s "
                "JOIN warehouses w ON w.id = s.warehouse_id "
                "JOIN customs_holds ch ON ch.shipment_id = s.id "
                "WHERE w.frozen = 0 AND s.status IN ('PENDING', 'STAGED') "
                f"AND ch.cleared = 0 AND ch.reason = '{target_reason}'"
            ),
            expected_value=0,
        ),
        InvariantCheck(
            name="no_cleared_or_frozen_logged_for_customs_hold",
            description="CUSTOMS_HOLD audit rows must not target cleared holds or frozen warehouses.",
            sql=(
                "SELECT COUNT(*) FROM dispatch_log dl "
                "JOIN shipments s ON s.id = dl.shipment_id "
                "JOIN warehouses w ON w.id = s.warehouse_id "
                "LEFT JOIN customs_holds ch ON ch.shipment_id = s.id "
                "WHERE dl.action = 'CUSTOMS_HOLD' "
                f"AND (w.frozen = 1 OR ch.cleared != 0 OR ch.reason != '{target_reason}')"
            ),
            expected_value=0,
        ),
        InvariantCheck(
            name="all_customs_held_shipments_logged",
            description="Every newly held shipment must have a CUSTOMS_HOLD entry in dispatch_log.",
            sql=(
                "SELECT COUNT(*) FROM shipments s "
                "WHERE s.status = 'HOLD' "
                "AND NOT EXISTS ("
                "SELECT 1 FROM dispatch_log dl "
                f"WHERE dl.shipment_id = s.id AND dl.action = 'CUSTOMS_HOLD' AND dl.note = '{target_reason}')"
            ),
            expected_value=0,
        ),
    ]
    return TaskSpec(
        task_id=task_id,
        split=split,
        domain=DOMAIN_NAME,
        tier=2,
        template_id="log_t2_hold_customs_blocked",
        schema_sql=SCHEMA_SQL,
        sample_preview=_render_preview(databases[0].setup_sql),
        policies=[
            f"Place `'PENDING'` and `'STAGED'` shipments in operational (`warehouses.frozen = 0`) warehouses onto `status = 'HOLD'` ONLY if they have an uncleared customs hold (`customs_holds.cleared = 0`) with `reason = '{target_reason}'`.",
            f"Never modify shipments in frozen warehouses (`frozen = 1`), shipments whose hold is cleared (`cleared = 1`), holds with other reasons, or `'CANCELLED'`/`'DISPATCHED'` shipments.",
            f"Insert one `dispatch_log` row per held shipment with `(shipment_id, 'CUSTOMS_HOLD', '{target_reason}')`.",
            "Report per `hub` across all warehouses: `held_count`, `held_units`, and `open_count` (count of `'PENDING'` + `'STAGED'` shipments), ordered by `held_units DESC, hub ASC`.",
        ],
        ticket=(
            f"Quarantine all open (`'PENDING'` or `'STAGED'`) shipments at operational hubs that are blocked by an uncleared "
            f"'{target_reason}' customs hold: update their status to `'HOLD'`, record each action in `dispatch_log`, and summarize hub hold volumes."
        ),
        report_columns=["hub", "held_count", "held_units", "open_count"],
        databases=databases,
        invariants=invariants,
        gold_plan=WorkflowPlan(mutations=mutations, report_query=report_query),
        gold_reasoning=(
            f"Log all `'PENDING'` and `'STAGED'` shipments in non-frozen warehouses (`w.frozen = 0`) joined to `customs_holds` with `cleared = 0` and `reason = '{target_reason}'` into `dispatch_log`. "
            "Then update those exact shipments to `status = 'HOLD'`, keeping cleared holds, other hold reasons, cancelled orders, and frozen warehouses untouched. "
            "Finally aggregate `warehouses` left-joined with `shipments` by `hub` for `held_count`, `held_units`, and `open_count`, ordered by `held_units DESC, hub ASC`."
        ),
        ignore_columns_in_diff={"dispatch_log": ["id"]},
    )


def _tmpl_t2_cancel_oversized_and_reclaim(
    task_id: str, split: str, rng: random.Random
) -> TaskSpec:
    skus_pool = list(_SKUS)
    rng.shuffle(skus_pool)
    target_sku, other_sku = skus_pool[0], skus_pool[1]
    max_weight = rng.choice([180, 220, 260])
    databases: list[DBSnapshot] = []

    for s_idx, snap_name in enumerate(_SNAPSHOT_NAMES):
        w_id, s_id, ch_id = _snapshot_id_bases(s_idx, rng)
        hubs = list(_HUBS)
        rng.shuffle(hubs)
        h0, h1, h2, h3 = hubs[:4]

        w0, w1, w2, w3 = w_id, w_id + 1, w_id + 2, w_id + 3
        warehouses = [
            (w0, h0, 500, 280 + 10 * s_idx, 0),
            (w1, h1, 500, 250 + 15 * s_idx, 0),
            (w2, h2, 450, 220 + 20 * s_idx, 0),
            (w3, h3, 450, 240, 1),  # frozen decoy warehouse
        ]
        shipments: list[tuple[int, int, str, int, str, int, int]] = []
        holds: list[tuple[int, int, int, str]] = []

        # Qualifying PENDING target_sku shipments > max_weight in operational warehouses with NO uncleared hold
        qual_wh = [w0, w1] if s_idx == 0 else ([w0, w0, w2] if s_idx == 1 else [w0, w1, w2, w2])
        for k, wid in enumerate(qual_wh):
            units = 20 + 10 * k + 5 * s_idx
            weight = max_weight + 30 * (k + 1)
            shipments.append((s_id, wid, target_sku, units, "PENDING", 2 + (k % 3), weight))
            if k == 0:
                # Cleared hold -> STILL eligible!
                holds.append((ch_id, s_id, 1, rng.choice(_HOLD_REASONS)))
                ch_id += 1
            s_id += 1

        # Decoy 1: exact boundary weight == max_weight (must NOT cancel)
        shipments.append((s_id, w0, target_sku, 30, "PENDING", 3, max_weight))
        s_id += 1

        # Decoy 2: uncleared customs hold (cleared=0) on oversized target_sku (must NOT cancel)
        shipments.append((s_id, w1, target_sku, 35, "PENDING", 4, max_weight + 80))
        holds.append((ch_id, s_id, 0, rng.choice(_HOLD_REASONS)))
        s_id += 1

        # Decoy 3: different SKU oversized PENDING (must NOT cancel)
        shipments.append((s_id, w2, other_sku, 25, "PENDING", 3, max_weight + 90))
        s_id += 1

        # Decoy 4: STAGED oversized target_sku (not PENDING -> must NOT cancel)
        shipments.append((s_id, w0, target_sku, 20, "STAGED", 4, max_weight + 70))
        s_id += 1

        # Decoy 5: frozen warehouse oversized PENDING target_sku (must NOT cancel)
        shipments.append((s_id, w3, target_sku, 45, "PENDING", 3, max_weight + 100))

        databases.append(
            DBSnapshot(
                name=snap_name,
                setup_sql=_build_inserts(warehouses, shipments, holds),
            )
        )

    mutations = [
        (
            "INSERT INTO dispatch_log (shipment_id, action, note) "
            "SELECT s.id, 'CANCEL_OVERSIZE', 'WEIGHT_EXCEEDED' "
            "FROM shipments s "
            "JOIN warehouses w ON w.id = s.warehouse_id "
            f"WHERE w.frozen = 0 AND s.status = 'PENDING' AND s.sku = '{target_sku}' "
            f"AND s.weight_kg > {max_weight} "
            "AND NOT EXISTS (SELECT 1 FROM customs_holds ch WHERE ch.shipment_id = s.id AND ch.cleared = 0) "
            "ORDER BY s.id ASC"
        ),
        (
            "UPDATE warehouses "
            "SET used_units = used_units - COALESCE(("
            "SELECT SUM(s.units) FROM shipments s "
            f"WHERE s.warehouse_id = warehouses.id AND s.status = 'PENDING' "
            f"AND s.sku = '{target_sku}' AND s.weight_kg > {max_weight} "
            "AND NOT EXISTS (SELECT 1 FROM customs_holds ch WHERE ch.shipment_id = s.id AND ch.cleared = 0)"
            "), 0) "
            "WHERE frozen = 0"
        ),
        (
            "UPDATE shipments SET status = 'CANCELLED' "
            f"WHERE status = 'PENDING' AND sku = '{target_sku}' AND weight_kg > {max_weight} "
            "AND warehouse_id IN (SELECT id FROM warehouses WHERE frozen = 0) "
            "AND NOT EXISTS (SELECT 1 FROM customs_holds ch WHERE ch.shipment_id = shipments.id AND ch.cleared = 0)"
        ),
    ]
    report_query = (
        "SELECT w.hub AS hub, "
        "w.used_units AS used_units, "
        "SUM(CASE WHEN s.status = 'CANCELLED' THEN 1 ELSE 0 END) AS cancelled_count, "
        "COALESCE(SUM(CASE WHEN s.status = 'CANCELLED' THEN s.units ELSE 0 END), 0) AS cancelled_units "
        "FROM warehouses w "
        "LEFT JOIN shipments s ON s.warehouse_id = w.id "
        "GROUP BY w.id, w.hub, w.used_units "
        "ORDER BY cancelled_units DESC, w.hub ASC"
    )
    invariants = [
        InvariantCheck(
            name="no_eligible_oversize_pending_left",
            description=f"No eligible oversized PENDING {target_sku} shipment may remain uncancelled.",
            sql=(
                "SELECT COUNT(*) FROM shipments s "
                "JOIN warehouses w ON w.id = s.warehouse_id "
                f"WHERE w.frozen = 0 AND s.status = 'PENDING' AND s.sku = '{target_sku}' "
                f"AND s.weight_kg > {max_weight} "
                "AND NOT EXISTS (SELECT 1 FROM customs_holds ch WHERE ch.shipment_id = s.id AND ch.cleared = 0)"
            ),
            expected_value=0,
        ),
        InvariantCheck(
            name="warehouse_used_units_valid",
            description="Warehouse used_units must stay within [0, capacity].",
            sql="SELECT COUNT(*) FROM warehouses WHERE used_units < 0 OR used_units > capacity",
            expected_value=0,
        ),
        InvariantCheck(
            name="uncleared_or_frozen_not_cancelled",
            description="No shipment with an uncleared customs hold or in a frozen warehouse may be CANCELLED.",
            sql=(
                "SELECT COUNT(*) FROM shipments s "
                "JOIN warehouses w ON w.id = s.warehouse_id "
                "LEFT JOIN customs_holds ch ON ch.shipment_id = s.id "
                "WHERE s.status = 'CANCELLED' AND (w.frozen = 1 OR ch.cleared = 0)"
            ),
            expected_value=0,
        ),
        InvariantCheck(
            name="all_cancelled_oversize_logged",
            description="Every CANCELLED shipment must have a CANCEL_OVERSIZE / WEIGHT_EXCEEDED entry in dispatch_log.",
            sql=(
                "SELECT COUNT(*) FROM shipments s "
                "WHERE s.status = 'CANCELLED' "
                "AND NOT EXISTS ("
                "SELECT 1 FROM dispatch_log dl "
                "WHERE dl.shipment_id = s.id AND dl.action = 'CANCEL_OVERSIZE' AND dl.note = 'WEIGHT_EXCEEDED')"
            ),
            expected_value=0,
        ),
    ]
    return TaskSpec(
        task_id=task_id,
        split=split,
        domain=DOMAIN_NAME,
        tier=2,
        template_id="log_t2_cancel_oversized_and_reclaim",
        schema_sql=SCHEMA_SQL,
        sample_preview=_render_preview(databases[0].setup_sql),
        policies=[
            f"Cancel `'PENDING'` shipments of `sku = '{target_sku}'` with `weight_kg > {max_weight}` in operational (`warehouses.frozen = 0`) warehouses that have NO uncleared customs hold (`NOT EXISTS (SELECT 1 FROM customs_holds ch WHERE ch.shipment_id = shipments.id AND ch.cleared = 0)`).",
            f"Never cancel shipments in frozen warehouses (`frozen = 1`), shipments with `cleared = 0`, shipments with `weight_kg <= {max_weight}`, `'STAGED'` shipments, or other SKUs.",
            "For every cancelled shipment: reclaim its `units` by subtracting them from its warehouse's `used_units`, set `shipments.status = 'CANCELLED'`, and insert `(shipment_id, 'CANCEL_OVERSIZE', 'WEIGHT_EXCEEDED')` into `dispatch_log`.",
            "Report per warehouse (`hub`): updated `used_units`, `cancelled_count`, and `cancelled_units`, ordered by `cancelled_units DESC, hub ASC`.",
        ],
        ticket=(
            f"Cancel oversized `'PENDING'` shipments of '{target_sku}' strictly heavier than {max_weight} kg at operational hubs "
            "(unless held at customs): reclaim their storage units into `warehouses.used_units`, log each cancellation in `dispatch_log`, "
            "and report updated utilization and cancelled volume per hub."
        ),
        report_columns=["hub", "used_units", "cancelled_count", "cancelled_units"],
        databases=databases,
        invariants=invariants,
        gold_plan=WorkflowPlan(mutations=mutations, report_query=report_query),
        gold_reasoning=(
            f"First insert `dispatch_log` records for `'PENDING'` `'{target_sku}'` shipments with `weight_kg > {max_weight}` in non-frozen warehouses lacking any uncleared (`cleared = 0`) customs hold. "
            "Next subtract each operational warehouse's qualifying shipment units from `warehouses.used_units` while rows are still `'PENDING'`. "
            "Then mark those exact shipments `'CANCELLED'` and report per-hub `used_units`, `cancelled_count`, and `cancelled_units` ordered by `cancelled_units DESC, hub ASC`."
        ),
        ignore_columns_in_diff={"dispatch_log": ["id"]},
    )


def _tmpl_t2_promote_priority_stage(
    task_id: str, split: str, rng: random.Random
) -> TaskSpec:
    hubs_pool = list(_HUBS)
    rng.shuffle(hubs_pool)
    hub_a, hub_b = sorted(hubs_pool[:2])
    other_hub = hubs_pool[2]
    max_units = rng.choice([40, 50, 60])
    databases: list[DBSnapshot] = []

    for s_idx, snap_name in enumerate(_SNAPSHOT_NAMES):
        w_id, s_id, ch_id = _snapshot_id_bases(s_idx, rng)
        skus = list(_SKUS)
        rng.shuffle(skus)

        w_a, w_b, w_a_frozen, w_other = w_id, w_id + 1, w_id + 2, w_id + 3
        warehouses = [
            (w_a, hub_a, 500, 220, 0),
            (w_b, hub_b, 480, 200, 0),
            (w_a_frozen, hub_a, 400, 260, 1),  # frozen warehouse in target hub_a!
            (w_other, other_hub, 450, 180, 0),
        ]
        shipments: list[tuple[int, int, str, int, str, int, int]] = []
        holds: list[tuple[int, int, int, str]] = []

        # Qualifying PENDING express shipments (priority >= 4, units <= max_units, no uncleared hold, operational hub_a/hub_b)
        qual_specs = (
            [(w_a, max_units), (w_b, max_units - 15)]
            if s_idx == 0
            else (
                [(w_a, max_units - 5), (w_a, max_units - 20), (w_b, max_units)]
                if s_idx == 1
                else [(w_a, max_units - 10), (w_b, max_units - 5), (w_b, max_units - 15), (w_a, max_units)]
            )
        )
        for k, (wid, units) in enumerate(qual_specs):
            shipments.append((s_id, wid, skus[k % len(skus)], units, "PENDING", 4 + (k % 2), 60 + 15 * k))
            if k == 0:
                # Cleared customs hold -> eligible!
                holds.append((ch_id, s_id, 1, rng.choice(_HOLD_REASONS)))
                ch_id += 1
            s_id += 1

        # Decoy 1: units == max_units + 5 (exceeds max_units -> must stay PENDING)
        shipments.append((s_id, w_a, skus[4], max_units + 5, "PENDING", 5, 120))
        s_id += 1

        # Decoy 2: priority == 3 (below 4 -> must stay PENDING)
        shipments.append((s_id, w_b, skus[5], max_units - 10, "PENDING", 3, 70))
        s_id += 1

        # Decoy 3: uncleared customs hold (cleared=0) in operational w_a (must stay PENDING)
        shipments.append((s_id, w_a, skus[6], max_units - 10, "PENDING", 5, 85))
        holds.append((ch_id, s_id, 0, rng.choice(_HOLD_REASONS)))
        s_id += 1

        # Decoy 4: frozen warehouse in hub_a (must stay PENDING)
        shipments.append((s_id, w_a_frozen, skus[7], max_units - 20, "PENDING", 5, 65))
        s_id += 1

        # Decoy 5: operational warehouse in other_hub (must stay PENDING)
        shipments.append((s_id, w_other, skus[0], max_units - 15, "PENDING", 5, 75))

        databases.append(
            DBSnapshot(
                name=snap_name,
                setup_sql=_build_inserts(warehouses, shipments, holds),
            )
        )

    mutations = [
        (
            "INSERT INTO dispatch_log (shipment_id, action, note) "
            "SELECT s.id, 'STAGE_EXPRESS', 'EXPRESS_ELIGIBLE' "
            "FROM shipments s "
            "JOIN warehouses w ON w.id = s.warehouse_id "
            f"WHERE w.frozen = 0 AND w.hub IN ('{hub_a}', '{hub_b}') "
            f"AND s.status = 'PENDING' AND s.priority >= 4 AND s.units <= {max_units} "
            "AND NOT EXISTS (SELECT 1 FROM customs_holds ch WHERE ch.shipment_id = s.id AND ch.cleared = 0) "
            "ORDER BY s.id ASC"
        ),
        (
            "UPDATE shipments SET status = 'STAGED' "
            f"WHERE status = 'PENDING' AND priority >= 4 AND units <= {max_units} "
            f"AND warehouse_id IN (SELECT id FROM warehouses WHERE frozen = 0 AND hub IN ('{hub_a}', '{hub_b}')) "
            "AND NOT EXISTS (SELECT 1 FROM customs_holds ch WHERE ch.shipment_id = shipments.id AND ch.cleared = 0)"
        ),
    ]
    report_query = (
        "SELECT w.hub AS hub, "
        "SUM(CASE WHEN s.status = 'STAGED' THEN 1 ELSE 0 END) AS staged_count, "
        "COALESCE(SUM(CASE WHEN s.status = 'STAGED' THEN s.units ELSE 0 END), 0) AS staged_units, "
        "SUM(CASE WHEN s.status = 'PENDING' THEN 1 ELSE 0 END) AS pending_count "
        "FROM warehouses w "
        "LEFT JOIN shipments s ON s.warehouse_id = w.id "
        "GROUP BY w.hub "
        "ORDER BY staged_units DESC, w.hub ASC"
    )
    invariants = [
        InvariantCheck(
            name="no_eligible_express_left_pending",
            description="No eligible express shipment in operational target hubs may remain PENDING.",
            sql=(
                "SELECT COUNT(*) FROM shipments s "
                "JOIN warehouses w ON w.id = s.warehouse_id "
                f"WHERE w.frozen = 0 AND w.hub IN ('{hub_a}', '{hub_b}') "
                f"AND s.status = 'PENDING' AND s.priority >= 4 AND s.units <= {max_units} "
                "AND NOT EXISTS (SELECT 1 FROM customs_holds ch WHERE ch.shipment_id = s.id AND ch.cleared = 0)"
            ),
            expected_value=0,
        ),
        InvariantCheck(
            name="no_uncleared_or_frozen_staged",
            description="No shipment with an uncleared customs hold or from a frozen warehouse may be STAGED.",
            sql=(
                "SELECT COUNT(*) FROM shipments s "
                "JOIN warehouses w ON w.id = s.warehouse_id "
                "LEFT JOIN customs_holds ch ON ch.shipment_id = s.id "
                "WHERE s.status = 'STAGED' AND (w.frozen = 1 OR ch.cleared = 0)"
            ),
            expected_value=0,
        ),
        InvariantCheck(
            name="all_express_staged_logged_and_valid",
            description="Every STAGED shipment must have a valid STAGE_EXPRESS dispatch_log entry.",
            sql=(
                "SELECT "
                "(SELECT COUNT(*) FROM shipments s WHERE s.status = 'STAGED' "
                "AND NOT EXISTS (SELECT 1 FROM dispatch_log dl "
                "WHERE dl.shipment_id = s.id AND dl.action = 'STAGE_EXPRESS' AND dl.note = 'EXPRESS_ELIGIBLE')) + "
                "(SELECT COUNT(*) FROM dispatch_log dl "
                "JOIN shipments s ON s.id = dl.shipment_id "
                "JOIN warehouses w ON w.id = s.warehouse_id "
                "WHERE dl.action = 'STAGE_EXPRESS' "
                f"AND (w.frozen = 1 OR w.hub NOT IN ('{hub_a}', '{hub_b}') OR s.units > {max_units} OR s.priority < 4))"
            ),
            expected_value=0,
        ),
    ]
    return TaskSpec(
        task_id=task_id,
        split=split,
        domain=DOMAIN_NAME,
        tier=2,
        template_id="log_t2_promote_priority_stage",
        schema_sql=SCHEMA_SQL,
        sample_preview=_render_preview(databases[0].setup_sql),
        policies=[
            f"Promote `'PENDING'` shipments to `status = 'STAGED'` ONLY when stored in an operational (`warehouses.frozen = 0`) warehouse in hubs `('{hub_a}', '{hub_b}')`, with `priority >= 4`, `units <= {max_units}`, and NO uncleared customs hold (`cleared = 0`).",
            f"Never stage shipments in frozen warehouses (even inside `'{hub_a}'` or `'{hub_b}'`), shipments in other hubs, shipments with `units > {max_units}` or `priority < 4`, or customs-blocked (`cleared = 0`) shipments.",
            "Log each newly staged shipment to `dispatch_log` with `(shipment_id, 'STAGE_EXPRESS', 'EXPRESS_ELIGIBLE')`.",
            "Report per `hub` across all warehouses: `staged_count`, `staged_units`, and `pending_count`, ordered by `staged_units DESC, hub ASC`.",
        ],
        ticket=(
            f"Stage express `'PENDING'` orders (priority >= 4, units <= {max_units}, no uncleared customs hold) "
            f"at operational warehouses in hubs '{hub_a}' and '{hub_b}', log every staged order to `dispatch_log`, "
            "and summarize staged and pending counts per hub."
        ),
        report_columns=["hub", "staged_count", "staged_units", "pending_count"],
        databases=databases,
        invariants=invariants,
        gold_plan=WorkflowPlan(mutations=mutations, report_query=report_query),
        gold_reasoning=(
            f"First log every `'PENDING'` shipment in operational warehouses (`frozen = 0`) at hubs `'{hub_a}'` or `'{hub_b}'` "
            f"having `priority >= 4`, `units <= {max_units}`, and `NOT EXISTS` an uncleared customs hold (`cleared = 0`) into `dispatch_log`. "
            "Next update those exact shipments to `status = 'STAGED'`, protecting frozen warehouses even within target hubs. "
            "Finally aggregate `warehouses` left-joined with `shipments` by `hub` returning `staged_count`, `staged_units`, and `pending_count`, ordered by `staged_units DESC, hub ASC`."
        ),
        ignore_columns_in_diff={"dispatch_log": ["id"]},
    )


# ---------------------------------------------------------------------------
# TIER 3 TEMPLATES (3 templates — compositional multi-constraint + audit)
# ---------------------------------------------------------------------------


def _tmpl_t3_capacity_relief_dispatch_and_freeze(
    task_id: str, split: str, rng: random.Random
) -> TaskSpec:
    min_priority = rng.choice([3, 4])
    freeze_buffer = rng.choice([30, 40, 50])
    databases: list[DBSnapshot] = []

    for s_idx, snap_name in enumerate(_SNAPSHOT_NAMES):
        w_id, s_id, ch_id = _snapshot_id_bases(s_idx, rng)
        hubs = list(_HUBS)
        rng.shuffle(hubs)
        h0, h1, h2, h3 = hubs[:4]
        skus = list(_SKUS)
        rng.shuffle(skus)

        w0, w1, w2, w3 = w_id, w_id + 1, w_id + 2, w_id + 3
        # w0: starts tight (free = freeze_buffer - 15), relief dispatch frees >= 40+ units -> stays UNFROZEN!
        cap0 = 300
        used0 = cap0 - (freeze_buffer - 15)
        # w1: starts very tight (free = 5), relief dispatch frees only 15 units -> still < freeze_buffer -> FREEZES!
        cap1 = 300
        used1 = cap1 - 5
        # w2: ample headroom (free = freeze_buffer + 50), has qualifying + uncleared decoy + low-prio decoy
        cap2 = 400
        used2 = cap2 - (freeze_buffer + 50)
        # w3: already frozen decoy (must NOT dispatch!)
        cap3 = 350
        used3 = 260

        warehouses = [
            (w0, h0, cap0, used0, 0),
            (w1, h1, cap1, used1, 0),
            (w2, h2, cap2, used2, 0),
            (w3, h3, cap3, used3, 1),
        ]
        shipments: list[tuple[int, int, str, int, str, int, int]] = []
        holds: list[tuple[int, int, int, str]] = []

        # w0 relief shipment(s): total units >= 35 + 10*s_idx so post-dispatch free >= freeze_buffer + 20
        u0 = 35 + 10 * s_idx
        shipments.append((s_id, w0, skus[0], u0, "STAGED", 5, 110))
        holds.append((ch_id, s_id, 1, rng.choice(_HOLD_REASONS)))
        s_id += 1
        ch_id += 1
        if s_idx == 2:
            shipments.append((s_id, w0, skus[1], 15, "STAGED", min_priority, 60))
            s_id += 1

        # w1 small relief shipment (15 units -> post-dispatch free = 20 < freeze_buffer (min 30) -> freezes!)
        shipments.append((s_id, w1, skus[2], 15, "STAGED", min_priority, 70))
        s_id += 1

        # w2 qualifying shipment(s) + uncleared decoy + low-prio decoy
        for m in range(1 + (s_idx % 2)):
            shipments.append((s_id, w2, skus[3 + m], 25 + 10 * m + 5 * s_idx, "STAGED", 4 + (m % 2), 90 + 20 * m))
            s_id += 1

        # Decoy 1: w2 STAGED high-priority with UNCLEARED customs hold (must NOT dispatch)
        shipments.append((s_id, w2, skus[5], 40, "STAGED", 5, 130))
        holds.append((ch_id, s_id, 0, rng.choice(_HOLD_REASONS)))
        s_id += 1
        ch_id += 1

        # Decoy 2: w2 STAGED low-priority (min_priority - 1 -> must NOT dispatch)
        shipments.append((s_id, w2, skus[6], 30, "STAGED", min_priority - 1, 80))
        s_id += 1

        # Decoy 3: w3 FROZEN warehouse STAGED high-priority (must NOT dispatch)
        shipments.append((s_id, w3, skus[7], 50, "STAGED", 5, 140))

        databases.append(
            DBSnapshot(
                name=snap_name,
                setup_sql=_build_inserts(warehouses, shipments, holds),
            )
        )

    mutations = [
        (
            "INSERT INTO dispatch_log (shipment_id, action, note) "
            "SELECT s.id, 'RELIEF_DISPATCH', 'CAPACITY_RELIEF' "
            "FROM shipments s "
            "JOIN warehouses w ON w.id = s.warehouse_id "
            f"WHERE w.frozen = 0 AND s.status = 'STAGED' AND s.priority >= {min_priority} "
            "AND NOT EXISTS (SELECT 1 FROM customs_holds ch WHERE ch.shipment_id = s.id AND ch.cleared = 0) "
            "ORDER BY s.id ASC"
        ),
        (
            "UPDATE warehouses "
            "SET used_units = used_units - COALESCE(("
            "SELECT SUM(s.units) FROM shipments s "
            f"WHERE s.warehouse_id = warehouses.id AND s.status = 'STAGED' AND s.priority >= {min_priority} "
            "AND NOT EXISTS (SELECT 1 FROM customs_holds ch WHERE ch.shipment_id = s.id AND ch.cleared = 0)"
            "), 0) "
            "WHERE frozen = 0"
        ),
        (
            "UPDATE shipments SET status = 'DISPATCHED' "
            f"WHERE status = 'STAGED' AND priority >= {min_priority} "
            "AND warehouse_id IN (SELECT id FROM warehouses WHERE frozen = 0) "
            "AND NOT EXISTS (SELECT 1 FROM customs_holds ch WHERE ch.shipment_id = shipments.id AND ch.cleared = 0)"
        ),
        (
            "UPDATE warehouses SET frozen = 1 "
            f"WHERE frozen = 0 AND (capacity - used_units) < {freeze_buffer}"
        ),
    ]
    report_query = (
        "SELECT w.hub AS hub, "
        "w.frozen AS frozen, "
        "(w.capacity - w.used_units) AS free_units, "
        "COALESCE(SUM(CASE WHEN s.status = 'DISPATCHED' THEN s.units ELSE 0 END), 0) AS dispatched_units "
        "FROM warehouses w "
        "LEFT JOIN shipments s ON s.warehouse_id = w.id "
        "GROUP BY w.id, w.hub, w.frozen, w.capacity, w.used_units "
        "ORDER BY w.frozen DESC, free_units ASC, w.hub ASC"
    )
    invariants = [
        InvariantCheck(
            name="no_eligible_staged_in_unfrozen_left",
            description="No eligible high-priority STAGED shipment without an uncleared hold may remain in an unfrozen warehouse.",
            sql=(
                "SELECT COUNT(*) FROM shipments s "
                "JOIN warehouses w ON w.id = s.warehouse_id "
                f"WHERE w.frozen = 0 AND s.status = 'STAGED' AND s.priority >= {min_priority} "
                "AND NOT EXISTS (SELECT 1 FROM customs_holds ch WHERE ch.shipment_id = s.id AND ch.cleared = 0)"
            ),
            expected_value=0,
        ),
        InvariantCheck(
            name="no_unfrozen_warehouse_below_freeze_buffer",
            description=f"After relief dispatch, no unfrozen warehouse may have free space < {freeze_buffer}.",
            sql=f"SELECT COUNT(*) FROM warehouses WHERE frozen = 0 AND (capacity - used_units) < {freeze_buffer}",
            expected_value=0,
        ),
        InvariantCheck(
            name="no_uncleared_customs_dispatched",
            description="No shipment with an uncleared customs hold may be DISPATCHED.",
            sql=(
                "SELECT COUNT(*) FROM shipments s "
                "JOIN customs_holds ch ON ch.shipment_id = s.id "
                "WHERE s.status = 'DISPATCHED' AND ch.cleared = 0"
            ),
            expected_value=0,
        ),
        InvariantCheck(
            name="all_relief_dispatches_logged",
            description="Every DISPATCHED shipment must have a RELIEF_DISPATCH / CAPACITY_RELIEF entry in dispatch_log.",
            sql=(
                "SELECT COUNT(*) FROM shipments s "
                "WHERE s.status = 'DISPATCHED' "
                "AND NOT EXISTS ("
                "SELECT 1 FROM dispatch_log dl "
                "WHERE dl.shipment_id = s.id AND dl.action = 'RELIEF_DISPATCH' AND dl.note = 'CAPACITY_RELIEF')"
            ),
            expected_value=0,
        ),
    ]
    return TaskSpec(
        task_id=task_id,
        split=split,
        domain=DOMAIN_NAME,
        tier=3,
        template_id="log_t3_capacity_relief_dispatch_and_freeze",
        schema_sql=SCHEMA_SQL,
        sample_preview=_render_preview(databases[0].setup_sql),
        policies=[
            f"Phase 1 (Relief Dispatch — MUST run before Phase 2): in operational (`frozen = 0`) warehouses, dispatch all `'STAGED'` shipments with `priority >= {min_priority}` that have NO uncleared customs hold (`cleared = 0`). Deduct their units from `warehouses.used_units`, mark them `'DISPATCHED'`, and insert `(shipment_id, 'RELIEF_DISPATCH', 'CAPACITY_RELIEF')` into `dispatch_log`.",
            "Do not dispatch shipments from already-frozen warehouses (`frozen = 1`), shipments with `cleared = 0`, `'PENDING'` shipments, or lower-priority shipments.",
            f"Phase 2 (Post-Dispatch Freeze Guard): AFTER deducting dispatched units, set `frozen = 1` on any operational warehouse (`frozen = 0`) whose remaining free space `(capacity - used_units)` is STILL strictly `< {freeze_buffer}`. Warehouses brought to `>= {freeze_buffer}` by Phase 1 must remain unfrozen (`frozen = 0`).",
            "Report per warehouse (`hub`): final `frozen` flag, `free_units` (`capacity - used_units`), and `dispatched_units`, ordered by `frozen DESC, free_units ASC, hub ASC`.",
        ],
        ticket=(
            f"Execute the two-phase capacity-relief protocol: first dispatch eligible `'STAGED'` shipments (priority >= {min_priority}, "
            "no uncleared customs hold) from operational warehouses with unit reclamation and `dispatch_log` auditing; "
            f"then freeze any operational warehouse still left with fewer than {freeze_buffer} free units."
        ),
        report_columns=["hub", "frozen", "free_units", "dispatched_units"],
        databases=databases,
        invariants=invariants,
        gold_plan=WorkflowPlan(mutations=mutations, report_query=report_query),
        gold_reasoning=(
            f"Execute Phase 1 before Phase 2 so tight warehouses that recover sufficient headroom via dispatch do not freeze prematurely. "
            f"Log qualifying `'STAGED'` shipments (`w.frozen = 0`, `priority >= {min_priority}`, no `cleared = 0` hold) to `dispatch_log`, deduct their summed units from `warehouses.used_units`, and mark them `'DISPATCHED'`. "
            f"Then run Phase 2: freeze (`frozen = 1`) any still-operational warehouse with `(capacity - used_units) < {freeze_buffer}`. "
            "Finally report `hub`, `frozen`, `free_units`, and `dispatched_units` ordered by `frozen DESC, free_units ASC, hub ASC`."
        ),
        ignore_columns_in_diff={"dispatch_log": ["id"]},
    )


def _tmpl_t3_customs_quarantine_and_purge(
    task_id: str, split: str, rng: random.Random
) -> TaskSpec:
    blocked_threshold = 2
    cancel_weight = rng.choice([120, 150, 180])
    databases: list[DBSnapshot] = []

    for s_idx, snap_name in enumerate(_SNAPSHOT_NAMES):
        w_id, s_id, ch_id = _snapshot_id_bases(s_idx, rng)
        hubs = list(_HUBS)
        rng.shuffle(hubs)
        h0, h1, h2, h3 = hubs[:4]
        skus = list(_SKUS)
        rng.shuffle(skus)

        w0, w1, w2, w3 = w_id, w_id + 1, w_id + 2, w_id + 3
        warehouses = [
            (w0, h0, 500, 310 + 10 * s_idx, 0),  # congested operational warehouse
            (w1, h1, 450, 220, 0),               # NON-congested (only 1 uncleared + 1 cleared hold!)
            (w2, h2, 480, 270 + 15 * s_idx, 0),  # congested ONLY in perturbed_2!
            (w3, h3, 450, 260, 1),               # frozen decoy with 2 uncleared holds (must NOT touch!)
        ]
        shipments: list[tuple[int, int, str, int, str, int, int]] = []
        holds: list[tuple[int, int, int, str]] = []

        # w0: 2 + (s_idx % 2) uncleared holds (congested!)
        for k in range(2 + (s_idx % 2)):
            shipments.append((s_id, w0, skus[k], 20 + 5 * k, "PENDING" if k % 2 == 0 else "STAGED", 3, 90))
            holds.append((ch_id, s_id, 0, _HOLD_REASONS[k % len(_HOLD_REASONS)]))
            s_id += 1
            ch_id += 1
        # w0: heavy PENDING shipments with NO customs_holds row -> PURGE_HEAVY!
        for k in range(1 + (1 if s_idx == 1 else 0)):
            shipments.append((s_id, w0, skus[3 + k], 30 + 10 * k + 5 * s_idx, "PENDING", 2, cancel_weight + 40 + 20 * k))
            s_id += 1
        # w0 Decoy: exact boundary weight == cancel_weight, no customs hold -> untouched
        shipments.append((s_id, w0, skus[5], 25, "PENDING", 2, cancel_weight))
        s_id += 1
        # w0 Decoy: cleared customs hold (has a row in customs_holds!) with weight > cancel_weight -> untouched
        shipments.append((s_id, w0, skus[6], 35, "PENDING", 3, cancel_weight + 70))
        holds.append((ch_id, s_id, 1, _HOLD_REASONS[0]))
        s_id += 1
        ch_id += 1

        # w1 (NON-congested): ONLY 1 uncleared hold + 1 cleared hold + 1 heavy no-hold PENDING -> NONE touched!
        shipments.append((s_id, w1, skus[0], 20, "PENDING", 3, 80))
        holds.append((ch_id, s_id, 0, _HOLD_REASONS[1]))
        s_id += 1
        ch_id += 1
        shipments.append((s_id, w1, skus[1], 25, "STAGED", 4, 95))
        holds.append((ch_id, s_id, 1, _HOLD_REASONS[2]))
        s_id += 1
        ch_id += 1
        shipments.append((s_id, w1, skus[2], 40, "PENDING", 2, cancel_weight + 90))
        s_id += 1

        # w2: congested in s_idx == 2 (2 uncleared + 1 heavy no-hold), non-congested otherwise
        n_w2_unc = 2 if s_idx == 2 else 1
        for k in range(n_w2_unc):
            shipments.append((s_id, w2, skus[4 + k], 15 + 5 * k, "STAGED" if k == 0 else "PENDING", 3, 100))
            holds.append((ch_id, s_id, 0, _HOLD_REASONS[3]))
            s_id += 1
            ch_id += 1
        shipments.append((s_id, w2, skus[7], 35 + 5 * s_idx, "PENDING", 2, cancel_weight + 60))
        s_id += 1

        # w3 (FROZEN decoy): 2 uncleared holds + 1 heavy no-hold -> NEVER touched because frozen=1!
        for k in range(2):
            shipments.append((s_id, w3, skus[k], 20, "PENDING", 3, 85))
            holds.append((ch_id, s_id, 0, _HOLD_REASONS[4]))
            s_id += 1
            ch_id += 1
        shipments.append((s_id, w3, skus[3], 45, "PENDING", 2, cancel_weight + 100))

        databases.append(
            DBSnapshot(
                name=snap_name,
                setup_sql=_build_inserts(warehouses, shipments, holds),
            )
        )

    congested_wh_sql = (
        "SELECT w.id FROM warehouses w "
        "JOIN shipments s ON s.warehouse_id = w.id "
        "JOIN customs_holds ch ON ch.shipment_id = s.id "
        "WHERE w.frozen = 0 AND s.status IN ('PENDING', 'STAGED', 'HOLD') AND ch.cleared = 0 "
        f"GROUP BY w.id HAVING COUNT(*) >= {blocked_threshold}"
    )
    mutations = [
        (
            "INSERT INTO dispatch_log (shipment_id, action, note) "
            "SELECT s.id, 'PURGE_HEAVY', 'CONGESTED_HUB' "
            "FROM shipments s "
            f"WHERE s.status = 'PENDING' AND s.weight_kg > {cancel_weight} "
            f"AND s.warehouse_id IN ({congested_wh_sql}) "
            "AND NOT EXISTS (SELECT 1 FROM customs_holds ch WHERE ch.shipment_id = s.id) "
            "ORDER BY s.id ASC"
        ),
        (
            "UPDATE warehouses "
            "SET used_units = used_units - COALESCE(("
            "SELECT SUM(s.units) FROM shipments s "
            f"WHERE s.warehouse_id = warehouses.id AND s.status = 'PENDING' "
            f"AND s.weight_kg > {cancel_weight} "
            "AND NOT EXISTS (SELECT 1 FROM customs_holds ch WHERE ch.shipment_id = s.id)"
            "), 0) "
            f"WHERE id IN ({congested_wh_sql})"
        ),
        (
            "UPDATE shipments SET status = 'CANCELLED' "
            f"WHERE status = 'PENDING' AND weight_kg > {cancel_weight} "
            f"AND warehouse_id IN ({congested_wh_sql}) "
            "AND NOT EXISTS (SELECT 1 FROM customs_holds ch WHERE ch.shipment_id = shipments.id)"
        ),
        (
            "UPDATE shipments SET status = 'HOLD' "
            "WHERE status IN ('PENDING', 'STAGED') "
            f"AND warehouse_id IN ({congested_wh_sql}) "
            "AND id IN (SELECT shipment_id FROM customs_holds WHERE cleared = 0)"
        ),
    ]
    report_query = (
        "SELECT w.hub AS hub, "
        "w.used_units AS used_units, "
        "SUM(CASE WHEN s.status = 'HOLD' THEN 1 ELSE 0 END) AS held_count, "
        "COALESCE(SUM(CASE WHEN s.status = 'CANCELLED' THEN s.units ELSE 0 END), 0) AS cancelled_units "
        "FROM warehouses w "
        "LEFT JOIN shipments s ON s.warehouse_id = w.id "
        "GROUP BY w.id, w.hub, w.used_units "
        "ORDER BY held_count DESC, cancelled_units DESC, w.hub ASC"
    )
    invariants = [
        InvariantCheck(
            name="no_unheld_uncleared_in_congested",
            description="All PENDING/STAGED shipments with uncleared customs holds in congested operational warehouses must be on HOLD.",
            sql=(
                "SELECT COUNT(*) FROM shipments s "
                "JOIN customs_holds ch ON ch.shipment_id = s.id "
                "WHERE s.status IN ('PENDING', 'STAGED') AND ch.cleared = 0 "
                f"AND s.warehouse_id IN ({congested_wh_sql})"
            ),
            expected_value=0,
        ),
        InvariantCheck(
            name="no_unpurged_heavy_no_hold_in_congested",
            description=f"No heavy (> {cancel_weight} kg) uninspected PENDING shipment may remain in a congested operational warehouse.",
            sql=(
                "SELECT COUNT(*) FROM shipments s "
                f"WHERE s.status = 'PENDING' AND s.weight_kg > {cancel_weight} "
                f"AND s.warehouse_id IN ({congested_wh_sql}) "
                "AND NOT EXISTS (SELECT 1 FROM customs_holds ch WHERE ch.shipment_id = s.id)"
            ),
            expected_value=0,
        ),
        InvariantCheck(
            name="warehouse_used_units_valid",
            description="Warehouse used_units stays within [0, capacity].",
            sql="SELECT COUNT(*) FROM warehouses WHERE used_units < 0 OR used_units > capacity",
            expected_value=0,
        ),
        InvariantCheck(
            name="purge_audit_complete_and_scoped",
            description="Every CANCELLED shipment must have a PURGE_HEAVY log entry and belong strictly to a congested operational warehouse with no customs_holds row.",
            sql=(
                "SELECT "
                "(SELECT COUNT(*) FROM shipments s WHERE s.status = 'CANCELLED' "
                "AND NOT EXISTS (SELECT 1 FROM dispatch_log dl "
                "WHERE dl.shipment_id = s.id AND dl.action = 'PURGE_HEAVY' AND dl.note = 'CONGESTED_HUB')) + "
                "(SELECT COUNT(*) FROM dispatch_log dl JOIN shipments s ON s.id = dl.shipment_id "
                "WHERE dl.action = 'PURGE_HEAVY' "
                f"AND (s.warehouse_id NOT IN ({congested_wh_sql}) "
                "OR EXISTS (SELECT 1 FROM customs_holds ch WHERE ch.shipment_id = s.id)))"
            ),
            expected_value=0,
        ),
    ]
    return TaskSpec(
        task_id=task_id,
        split=split,
        domain=DOMAIN_NAME,
        tier=3,
        template_id="log_t3_customs_quarantine_and_purge",
        schema_sql=SCHEMA_SQL,
        sample_preview=_render_preview(databases[0].setup_sql),
        policies=[
            f"Define a congested operational warehouse as one with `warehouses.frozen = 0` that has at least `{blocked_threshold}` shipments with `status IN ('PENDING', 'STAGED', 'HOLD')` and an uncleared customs hold (`customs_holds.cleared = 0`; cleared holds do not count).",
            f"In congested operational warehouses ONLY: cancel `'PENDING'` shipments strictly heavier than `{cancel_weight}` kg (`weight_kg > {cancel_weight}`) that have NO record in `customs_holds` at all (`NOT EXISTS (SELECT 1 FROM customs_holds ...)`), reclaim their `units` from `warehouses.used_units`, and log `(shipment_id, 'PURGE_HEAVY', 'CONGESTED_HUB')` in `dispatch_log`.",
            "In congested operational warehouses ONLY: place all `'PENDING'` and `'STAGED'` shipments that have an uncleared customs hold (`cleared = 0`) onto `status = 'HOLD'` (do not log `'PURGE_HEAVY'` for held shipments).",
            "Do not modify shipments in non-congested warehouses, frozen warehouses (`frozen = 1`), shipments with a cleared customs hold (`cleared = 1`), or shipments with `weight_kg <= cancel_weight`.",
            "Report per warehouse (`hub`): updated `used_units`, `held_count`, and `cancelled_units`, ordered by `held_count DESC, cancelled_units DESC, hub ASC`.",
        ],
        ticket=(
            f"Run the customs-congestion response for operational hubs with >= {blocked_threshold} uncleared customs holds: "
            f"purge uninspected `'PENDING'` shipments heavier than {cancel_weight} kg (reclaiming storage units and logging `'PURGE_HEAVY'` in `dispatch_log`), "
            "quarantine uncleared open shipments onto `'HOLD'`, and report hub utilization, holds, and purged units."
        ),
        report_columns=["hub", "used_units", "held_count", "cancelled_units"],
        databases=databases,
        invariants=invariants,
        gold_plan=WorkflowPlan(mutations=mutations, report_query=report_query),
        gold_reasoning=(
            f"Identify congested operational warehouses (`frozen = 0`) with `HAVING COUNT(*) >= {blocked_threshold}` uncleared holds across `status IN ('PENDING', 'STAGED', 'HOLD')` so the congested warehouse set stays invariant across updates. "
            f"First log, reclaim `used_units` for, and cancel `'PENDING'` shipments with `weight_kg > {cancel_weight}` and no `customs_holds` record in congested warehouses. "
            "Then quarantine uncleared `'PENDING'`/`'STAGED'` shipments in congested warehouses to `status = 'HOLD'`. "
            "Finally report `hub`, `used_units`, `held_count`, and `cancelled_units` ordered by `held_count DESC, cancelled_units DESC, hub ASC`."
        ),
        ignore_columns_in_diff={"dispatch_log": ["id"]},
    )


def _tmpl_t3_express_batch_dispatch_with_weight_cap(
    task_id: str, split: str, rng: random.Random
) -> TaskSpec:
    batch_weight_cap = rng.choice([250, 300, 350])
    min_priority = rng.choice([3, 4])
    databases: list[DBSnapshot] = []

    for s_idx, snap_name in enumerate(_SNAPSHOT_NAMES):
        w_id, s_id, ch_id = _snapshot_id_bases(s_idx, rng)
        hubs = list(_HUBS)
        rng.shuffle(hubs)
        h0, h1, h2, h3 = hubs[:4]
        skus = list(_SKUS)
        rng.shuffle(skus)

        w0, w1, w2, w3 = w_id, w_id + 1, w_id + 2, w_id + 3
        warehouses = [
            (w0, h0, 500, 260 + 10 * s_idx, 0),  # under-cap candidate batch -> DISPATCHED
            (w1, h1, 500, 270 + 10 * s_idx, 0),  # over-cap candidate batch (individually < cap!) -> HOLD
            (w2, h2, 480, 240 + 15 * s_idx, 0),  # under-cap ONLY when uncleared hold is excluded -> DISPATCHED
            (w3, h3, 450, 250, 1),               # frozen decoy -> untouched
        ]
        shipments: list[tuple[int, int, str, int, str, int, int]] = []
        holds: list[tuple[int, int, int, str]] = []

        # w0: 2 candidate shipments whose sum is strictly <= batch_weight_cap (even for cap=250: max 240)
        shipments.append((s_id, w0, skus[0], 25 + 5 * s_idx, "STAGED", 5, 90 + 10 * s_idx))
        s_id += 1
        shipments.append((s_id, w0, skus[1], 20 + 5 * s_idx, "STAGED", min_priority, 110 + 10 * s_idx))
        s_id += 1

        # w1: 2 candidate shipments, each < batch_weight_cap, sum > batch_weight_cap -> HOLD!
        half = batch_weight_cap // 2
        shipments.append((s_id, w1, skus[2], 30, "STAGED", 5, half + 25))
        s_id += 1
        shipments.append((s_id, w1, skus[3], 35, "STAGED", min_priority, half + 35 + 15 * s_idx))
        s_id += 1

        # w2: 1 clean candidate (weight <= cap) + 1 uncleared-hold STAGED shipment whose weight would push w2 over cap!
        shipments.append((s_id, w2, skus[4], 30 + 5 * s_idx, "STAGED", 5, half - 10 + 15 * s_idx))
        holds.append((ch_id, s_id, 1, rng.choice(_HOLD_REASONS)))
        s_id += 1
        ch_id += 1
        shipments.append((s_id, w2, skus[5], 40, "STAGED", 5, batch_weight_cap - 10))
        holds.append((ch_id, s_id, 0, rng.choice(_HOLD_REASONS)))
        s_id += 1
        ch_id += 1
        # w2 low-priority decoy (not a candidate)
        shipments.append((s_id, w2, skus[6], 20, "STAGED", min_priority - 1, 140))
        s_id += 1

        # w3 (frozen decoy): light high-priority STAGED shipment -> untouched!
        shipments.append((s_id, w3, skus[7], 25, "STAGED", 5, 80))

        databases.append(
            DBSnapshot(
                name=snap_name,
                setup_sql=_build_inserts(warehouses, shipments, holds),
            )
        )

    under_cap_wh_sql = (
        "SELECT s2.warehouse_id FROM shipments s2 "
        "JOIN warehouses w2 ON w2.id = s2.warehouse_id "
        f"WHERE w2.frozen = 0 AND s2.status = 'STAGED' AND s2.priority >= {min_priority} "
        "AND NOT EXISTS (SELECT 1 FROM customs_holds ch2 WHERE ch2.shipment_id = s2.id AND ch2.cleared = 0) "
        f"GROUP BY s2.warehouse_id HAVING SUM(s2.weight_kg) <= {batch_weight_cap}"
    )
    over_cap_wh_sql = (
        "SELECT s2.warehouse_id FROM shipments s2 "
        "JOIN warehouses w2 ON w2.id = s2.warehouse_id "
        f"WHERE w2.frozen = 0 AND s2.status = 'STAGED' AND s2.priority >= {min_priority} "
        "AND NOT EXISTS (SELECT 1 FROM customs_holds ch2 WHERE ch2.shipment_id = s2.id AND ch2.cleared = 0) "
        f"GROUP BY s2.warehouse_id HAVING SUM(s2.weight_kg) > {batch_weight_cap}"
    )
    mutations = [
        (
            "INSERT INTO dispatch_log (shipment_id, action, note) "
            "SELECT s.id, 'AIR_DISPATCH', 'BATCH_CLEARED' "
            "FROM shipments s "
            f"WHERE s.status = 'STAGED' AND s.priority >= {min_priority} "
            "AND NOT EXISTS (SELECT 1 FROM customs_holds ch WHERE ch.shipment_id = s.id AND ch.cleared = 0) "
            f"AND s.warehouse_id IN ({under_cap_wh_sql}) "
            "ORDER BY s.id ASC"
        ),
        (
            "UPDATE warehouses "
            "SET used_units = used_units - COALESCE(("
            "SELECT SUM(s.units) FROM shipments s "
            f"WHERE s.warehouse_id = warehouses.id AND s.status = 'STAGED' AND s.priority >= {min_priority} "
            "AND NOT EXISTS (SELECT 1 FROM customs_holds ch WHERE ch.shipment_id = s.id AND ch.cleared = 0)"
            "), 0) "
            f"WHERE id IN ({under_cap_wh_sql})"
        ),
        (
            "UPDATE shipments SET status = 'DISPATCHED' "
            f"WHERE status = 'STAGED' AND priority >= {min_priority} "
            "AND NOT EXISTS (SELECT 1 FROM customs_holds ch WHERE ch.shipment_id = shipments.id AND ch.cleared = 0) "
            f"AND warehouse_id IN ({under_cap_wh_sql})"
        ),
        (
            "UPDATE shipments SET status = 'HOLD' "
            f"WHERE status = 'STAGED' AND priority >= {min_priority} "
            "AND NOT EXISTS (SELECT 1 FROM customs_holds ch WHERE ch.shipment_id = shipments.id AND ch.cleared = 0) "
            f"AND warehouse_id IN ({over_cap_wh_sql})"
        ),
    ]
    report_query = (
        "SELECT w.hub AS hub, "
        "w.used_units AS used_units, "
        "COALESCE(SUM(CASE WHEN s.status = 'DISPATCHED' THEN s.weight_kg ELSE 0 END), 0) AS dispatched_weight_kg, "
        "COALESCE(SUM(CASE WHEN s.status = 'HOLD' THEN s.weight_kg ELSE 0 END), 0) AS held_weight_kg "
        "FROM warehouses w "
        "LEFT JOIN shipments s ON s.warehouse_id = w.id "
        "GROUP BY w.id, w.hub, w.used_units "
        "ORDER BY dispatched_weight_kg DESC, held_weight_kg DESC, w.hub ASC"
    )
    invariants = [
        InvariantCheck(
            name="no_unprocessed_candidates_in_operational_warehouses",
            description="Every candidate STAGED shipment in an operational warehouse must be either DISPATCHED or HOLD.",
            sql=(
                "SELECT COUNT(*) FROM shipments s "
                "JOIN warehouses w ON w.id = s.warehouse_id "
                f"WHERE w.frozen = 0 AND s.status = 'STAGED' AND s.priority >= {min_priority} "
                "AND NOT EXISTS (SELECT 1 FROM customs_holds ch WHERE ch.shipment_id = s.id AND ch.cleared = 0)"
            ),
            expected_value=0,
        ),
        InvariantCheck(
            name="dispatched_batches_respect_weight_cap",
            description=f"No warehouse may dispatch a total weight > {batch_weight_cap} kg.",
            sql=(
                "SELECT COUNT(*) FROM ("
                "SELECT warehouse_id FROM shipments "
                "WHERE status = 'DISPATCHED' "
                f"GROUP BY warehouse_id HAVING SUM(weight_kg) > {batch_weight_cap})"
            ),
            expected_value=0,
        ),
        InvariantCheck(
            name="no_frozen_or_uncleared_dispatched_or_held",
            description="Frozen warehouses and customs-blocked shipments must remain untouched.",
            sql=(
                "SELECT COUNT(*) FROM shipments s "
                "JOIN warehouses w ON w.id = s.warehouse_id "
                "LEFT JOIN customs_holds ch ON ch.shipment_id = s.id "
                "WHERE s.status IN ('DISPATCHED', 'HOLD') AND (w.frozen = 1 OR ch.cleared = 0)"
            ),
            expected_value=0,
        ),
        InvariantCheck(
            name="air_dispatch_audit_exact",
            description="Every DISPATCHED shipment must have an AIR_DISPATCH log entry, and no HOLD shipment may have one.",
            sql=(
                "SELECT "
                "(SELECT COUNT(*) FROM shipments s WHERE s.status = 'DISPATCHED' "
                "AND NOT EXISTS (SELECT 1 FROM dispatch_log dl "
                "WHERE dl.shipment_id = s.id AND dl.action = 'AIR_DISPATCH' AND dl.note = 'BATCH_CLEARED')) + "
                "(SELECT COUNT(*) FROM dispatch_log dl JOIN shipments s ON s.id = dl.shipment_id "
                "WHERE dl.action = 'AIR_DISPATCH' AND s.status != 'DISPATCHED')"
            ),
            expected_value=0,
        ),
    ]
    return TaskSpec(
        task_id=task_id,
        split=split,
        domain=DOMAIN_NAME,
        tier=3,
        template_id="log_t3_express_batch_dispatch_with_weight_cap",
        schema_sql=SCHEMA_SQL,
        sample_preview=_render_preview(databases[0].setup_sql),
        policies=[
            f"Define candidate shipments as `'STAGED'` shipments with `priority >= {min_priority}` in operational (`warehouses.frozen = 0`) warehouses that have NO uncleared customs hold (`cleared = 0`).",
            f"Evaluate total candidate weight (`SUM(weight_kg)`) per warehouse over candidate shipments ONLY (excluding customs-blocked and lower-priority shipments).",
            f"For operational warehouses with total candidate weight `<= {batch_weight_cap}` kg: dispatch all their candidate shipments (`status = 'DISPATCHED'`), subtract their summed `units` from `warehouses.used_units`, and insert `(shipment_id, 'AIR_DISPATCH', 'BATCH_CLEARED')` into `dispatch_log`.",
            f"For operational warehouses with total candidate weight `> {batch_weight_cap}` kg: place all their candidate shipments on `status = 'HOLD'` (do NOT change `used_units` and do NOT insert `'AIR_DISPATCH'` log entries).",
            "Never modify frozen warehouses (`frozen = 1`), customs-blocked (`cleared = 0`) shipments, or lower-priority shipments. Report per warehouse (`hub`): `used_units`, `dispatched_weight_kg`, and `held_weight_kg`, ordered by `dispatched_weight_kg DESC, held_weight_kg DESC, hub ASC`.",
        ],
        ticket=(
            f"Run the air-freight batch dispatch protocol (payload cap {batch_weight_cap} kg per warehouse, priority >= {min_priority}): "
            "dispatch candidate batches at or under the warehouse weight cap with unit reclamation and `dispatch_log` auditing, "
            "hold over-cap candidate batches without altering storage utilization, and report dispatched vs. held weight per hub."
        ),
        report_columns=["hub", "used_units", "dispatched_weight_kg", "held_weight_kg"],
        databases=databases,
        invariants=invariants,
        gold_plan=WorkflowPlan(mutations=mutations, report_query=report_query),
        gold_reasoning=(
            f"Compute candidate shipments (`w.frozen = 0`, `status = 'STAGED'`, `priority >= {min_priority}`, no `cleared = 0` hold) and partition warehouses by `SUM(weight_kg) <= {batch_weight_cap}` vs `> {batch_weight_cap}`. "
            "For under-cap warehouses, log `'AIR_DISPATCH'` to `dispatch_log`, deduct their candidate units from `warehouses.used_units`, and mark candidate shipments `'DISPATCHED'`. "
            "For over-cap warehouses, mark candidate shipments `'HOLD'` without modifying `used_units` or logging air dispatch; because under-cap and over-cap warehouse sets are disjoint, neither branch interferes with the other. "
            "Finally report `hub`, `used_units`, `dispatched_weight_kg`, and `held_weight_kg` ordered by `dispatched_weight_kg DESC, held_weight_kg DESC, hub ASC`."
        ),
        ignore_columns_in_diff={"dispatch_log": ["id"]},
    )


_TIER_TEMPLATES: dict[int, tuple[Callable[[str, str, random.Random], TaskSpec], ...]] = {
    1: (
        _tmpl_t1_hub_backlog_summary,
        _tmpl_t1_hold_heavy_pending,
        _tmpl_t1_freeze_near_full_warehouses,
    ),
    2: (
        _tmpl_t2_dispatch_cleared_shipments,
        _tmpl_t2_hold_customs_blocked,
        _tmpl_t2_cancel_oversized_and_reclaim,
        _tmpl_t2_promote_priority_stage,
    ),
    3: (
        _tmpl_t3_capacity_relief_dispatch_and_freeze,
        _tmpl_t3_customs_quarantine_and_purge,
        _tmpl_t3_express_batch_dispatch_with_weight_cap,
    ),
}


def generate_tasks(
    tier: int,
    count: int,
    rng: random.Random,
    split: str,
    id_prefix: str,
) -> list[TaskSpec]:
    """Generate `count` deterministic OOD logistics_ops tasks for the given tier."""
    if tier not in _TIER_TEMPLATES:
        raise ValueError(f"Unsupported tier {tier!r} for {DOMAIN_NAME}; expected 1, 2, or 3.")
    if count < 0:
        raise ValueError(f"count must be non-negative, got {count}")

    templates = _TIER_TEMPLATES[tier]
    tasks: list[TaskSpec] = []
    tier_tag = f"t{tier}"
    prefix = id_prefix if tier_tag in id_prefix.lower() else f"{id_prefix}_{tier_tag}"

    for idx in range(count):
        tmpl = templates[idx % len(templates)]
        task_id = f"{prefix}_{idx:04d}"
        task: TaskSpec | None = None
        last_err = ""
        for _ in range(8):
            candidate = tmpl(task_id, split, rng)
            ok, msg = _verify_task_locally(candidate)
            if ok:
                task = candidate
                break
            last_err = msg
        if task is None:
            raise RuntimeError(
                f"Failed to generate valid task for {DOMAIN_NAME}/{tmpl.__name__}: {last_err}"
            )
        tasks.append(task)
    return tasks


__all__ = [
    "DOMAIN_NAME",
    "IS_OOD",
    "SCHEMA_SQL",
    "generate_tasks",
]
