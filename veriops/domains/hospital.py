"""Held-out Out-of-Distribution (OOD) operational domain: hospital_ops.

Contains 10 distinct parameterized templates (3 Tier 1, 4 Tier 2, 3 Tier 3)
covering clinical ward triage, bed occupancy/isolation management, prescription
safety holds/capping, discharge reconciliation, and mandatory clinical_audit
logging. Completely self-contained (depends only on stdlib and veriops.schemas).
"""

from __future__ import annotations

import random
import sqlite3
from typing import Any, Callable

from veriops.schemas import DBSnapshot, InvariantCheck, TaskSpec, WorkflowPlan

DOMAIN_NAME: str = "hospital_ops"
IS_OOD: bool = True

SCHEMA_SQL: str = (
    "CREATE TABLE patients (\n"
    "    id INTEGER PRIMARY KEY,\n"
    "    name TEXT,\n"
    "    ward TEXT,\n"
    "    acuity INTEGER,\n"
    "    discharged INTEGER\n"
    ");\n"
    "CREATE TABLE beds (\n"
    "    id INTEGER PRIMARY KEY,\n"
    "    ward TEXT,\n"
    "    occupied INTEGER,\n"
    "    patient_id INTEGER,\n"
    "    isolation INTEGER\n"
    ");\n"
    "CREATE TABLE prescriptions (\n"
    "    id INTEGER PRIMARY KEY,\n"
    "    patient_id INTEGER,\n"
    "    drug TEXT,\n"
    "    dose_mg INTEGER,\n"
    "    status TEXT,\n"
    "    approved_by TEXT\n"
    ");\n"
    "CREATE TABLE clinical_audit (\n"
    "    id INTEGER PRIMARY KEY AUTOINCREMENT,\n"
    "    record_type TEXT,\n"
    "    record_id INTEGER,\n"
    "    action TEXT,\n"
    "    note TEXT\n"
    ");"
)

_WARDS: tuple[str, ...] = (
    "ICU",
    "Cardiology",
    "Oncology",
    "Neurology",
    "Pediatrics",
    "Trauma",
)

_DRUGS: tuple[str, ...] = (
    "Heparin",
    "Morphine",
    "Vancomycin",
    "Insulin",
    "Amiodarone",
    "Propofol",
    "Warfarin",
    "Epinephrine",
)

_NAMES: tuple[str, ...] = (
    "Alice Chen",
    "Marcus Reed",
    "Priya Nair",
    "David Kim",
    "Elena Novak",
    "Omar Farah",
    "Sofia Rossi",
    "Liam Brooks",
    "Hannah Cho",
    "Noah Patel",
    "Clara Meyer",
    "Mateo Silva",
    "Grace Park",
    "Lucas Weber",
    "Nadia Benali",
    "Ethan Cole",
    "Maya Lin",
    "Victor Ortiz",
    "Chloe Adams",
    "Tariq Hassan",
    "Rachel Green",
    "Kenji Sato",
    "Leila Mansour",
    "Owen Grant",
)

_PHYSICIANS: tuple[str, ...] = (
    "Dr. Patel",
    "Dr. Alvarez",
    "Dr. Lind",
    "Dr. Okafor",
    "Dr. Sato",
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
    patients: list[tuple[int, str, str, int, int]],
    beds: list[tuple[int, str, int, int | None, int]],
    prescriptions: list[tuple[int, int, str, int, str, str | None]],
    audits: list[tuple[str, int, str, str]] | None = None,
) -> str:
    lines: list[str] = []
    for row in patients:
        vals = ", ".join(_sql_literal(v) for v in row)
        lines.append(
            f"INSERT INTO patients (id, name, ward, acuity, discharged) VALUES ({vals});"
        )
    for row in beds:
        vals = ", ".join(_sql_literal(v) for v in row)
        lines.append(
            f"INSERT INTO beds (id, ward, occupied, patient_id, isolation) VALUES ({vals});"
        )
    for row in prescriptions:
        vals = ", ".join(_sql_literal(v) for v in row)
        lines.append(
            "INSERT INTO prescriptions (id, patient_id, drug, dose_mg, status, approved_by) "
            f"VALUES ({vals});"
        )
    if audits:
        for row in audits:
            vals = ", ".join(_sql_literal(v) for v in row)
            lines.append(
                "INSERT INTO clinical_audit (record_type, record_id, action, note) "
                f"VALUES ({vals});"
            )
    return "\n".join(lines)


def _render_preview(setup_sql: str, max_rows: int = 8) -> str:
    conn = sqlite3.connect(":memory:")
    try:
        conn.executescript(SCHEMA_SQL)
        conn.executescript(setup_sql)
        sections: list[str] = []
        for table in ("patients", "beds", "prescriptions", "clinical_audit"):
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
    """Return strictly disjoint (patient_id, bed_id, rx_id) starting bases per snapshot."""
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


def _pick_names(rng: random.Random, count: int) -> list[str]:
    pool = list(_NAMES)
    rng.shuffle(pool)
    return pool[:count]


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


def _tmpl_t1_ward_acuity_summary(
    task_id: str, split: str, rng: random.Random
) -> TaskSpec:
    min_acuity = rng.choice([3, 4])
    databases: list[DBSnapshot] = []

    for s_idx, snap_name in enumerate(_SNAPSHOT_NAMES):
        p_id, b_id, rx_id = _snapshot_id_bases(s_idx, rng)
        wards = list(_WARDS)
        rng.shuffle(wards)
        w0, w1, w2, w3 = wards[:4]
        names = _pick_names(rng, 10)
        ni = 0

        patients: list[tuple[int, str, str, int, int]] = []
        beds: list[tuple[int, str, int, int | None, int]] = []
        prescriptions: list[tuple[int, int, str, int, str, str | None]] = []

        # Qualifying active high-acuity patients in standard occupied beds
        # Vary counts and wards distinctly across primary / perturbed_1 / perturbed_2
        qual_wards = (
            [w0, w0, w1]
            if s_idx == 0
            else ([w0, w1, w1, w2] if s_idx == 1 else [w0, w0, w1, w2, w2])
        )
        for k, ward in enumerate(qual_wards):
            acuity = min(5, min_acuity + ((k + s_idx) % (6 - min_acuity)))
            patients.append((p_id, names[ni], ward, acuity, 0))
            beds.append((b_id, ward, 1, p_id, 0))
            if k < 2:
                prescriptions.append(
                    (rx_id, p_id, rng.choice(_DRUGS), 100 + 50 * k, "ACTIVE", rng.choice(_PHYSICIANS))
                )
                rx_id += 1
            p_id += 1
            b_id += 1
            ni += 1

        # Decoy 1: discharged high-acuity patient still listed on a standard bed
        patients.append((p_id, names[ni], w0, 5, 1))
        beds.append((b_id, w0, 1, p_id, 0))
        p_id += 1
        b_id += 1
        ni += 1

        # Decoy 2: active high-acuity patient in an isolation bed (isolation=1)
        patients.append((p_id, names[ni], w1, 5, 0))
        beds.append((b_id, w1, 1, p_id, 1))
        p_id += 1
        b_id += 1
        ni += 1

        # Decoy 3: boundary acuity (min_acuity - 1) in standard occupied bed
        patients.append((p_id, names[ni], w3, min_acuity - 1, 0))
        beds.append((b_id, w3, 1, p_id, 0))
        p_id += 1
        b_id += 1
        ni += 1

        # Decoy 4: vacant standard bed (occupied=0, patient_id=NULL)
        beds.append((b_id, w2, 0, None, 0))

        databases.append(
            DBSnapshot(
                name=snap_name,
                setup_sql=_build_inserts(patients, beds, prescriptions),
            )
        )

    report_query = (
        "SELECT p.ward AS ward, "
        "COUNT(*) AS patient_count, "
        "SUM(p.acuity) AS total_acuity, "
        "MAX(p.acuity) AS max_acuity "
        "FROM patients p "
        "JOIN beds b ON b.patient_id = p.id "
        f"WHERE p.discharged = 0 AND p.acuity >= {min_acuity} "
        "AND b.occupied = 1 AND b.isolation = 0 "
        "GROUP BY p.ward "
        "ORDER BY total_acuity DESC, ward ASC"
    )
    invariants = [
        InvariantCheck(
            name="occupied_beds_linked_to_patient",
            description="Every occupied bed must reference a non-NULL patient_id.",
            sql="SELECT COUNT(*) FROM beds WHERE occupied = 1 AND patient_id IS NULL",
            expected_value=0,
        ),
        InvariantCheck(
            name="valid_patient_acuity",
            description="All patient acuity scores remain in [1, 5].",
            sql="SELECT COUNT(*) FROM patients WHERE acuity < 1 OR acuity > 5",
            expected_value=0,
        ),
    ]
    return TaskSpec(
        task_id=task_id,
        split=split,
        domain=DOMAIN_NAME,
        tier=1,
        template_id="hosp_t1_ward_acuity_summary",
        schema_sql=SCHEMA_SQL,
        sample_preview=_render_preview(databases[0].setup_sql),
        policies=[
            "Read-only audit: do not mutate any table (`mutations` must be empty).",
            f"Include only active patients (`patients.discharged = 0`) with `patients.acuity >= {min_acuity}`.",
            "Include only patients currently occupying a standard non-isolation bed (`beds.occupied = 1 AND beds.isolation = 0`, joined on `beds.patient_id = patients.id`).",
            "Group by `patients.ward`, exclude wards with zero qualifying patients, and order by `total_acuity DESC, ward ASC`.",
        ],
        ticket=(
            f"Produce a ward-level clinical load report for active patients with acuity >= {min_acuity} "
            "who are currently assigned to occupied standard (non-isolation) beds. "
            "Return each qualifying ward's patient count, sum of acuity, and maximum acuity."
        ),
        report_columns=["ward", "patient_count", "total_acuity", "max_acuity"],
        databases=databases,
        invariants=invariants,
        gold_plan=WorkflowPlan(mutations=[], report_query=report_query),
        gold_reasoning=(
            "This is a read-only aggregation task, so `mutations` is empty. "
            f"Join `patients` to `beds` on `beds.patient_id = patients.id` and filter for active patients (`discharged = 0`), "
            f"`acuity >= {min_acuity}`, occupied beds (`occupied = 1`), and non-isolation rooms (`isolation = 0`). "
            "Group by `patients.ward` to compute `COUNT(*)`, `SUM(p.acuity)`, and `MAX(p.acuity)`, ordered by `total_acuity DESC, ward ASC`."
        ),
        ignore_columns_in_diff={},
    )


def _tmpl_t1_flag_unapproved_rx(
    task_id: str, split: str, rng: random.Random
) -> TaskSpec:
    dose_threshold = rng.choice([250, 300, 400, 500])
    databases: list[DBSnapshot] = []

    for s_idx, snap_name in enumerate(_SNAPSHOT_NAMES):
        p_id, b_id, rx_id = _snapshot_id_bases(s_idx, rng)
        wards = list(_WARDS)
        rng.shuffle(wards)
        drugs = list(_DRUGS)
        rng.shuffle(drugs)
        names = _pick_names(rng, 6)

        patients: list[tuple[int, str, str, int, int]] = []
        beds: list[tuple[int, str, int, int | None, int]] = []
        prescriptions: list[tuple[int, int, str, int, str, str | None]] = []

        pids: list[int] = []
        for k in range(4):
            discharged = 1 if k == 3 else 0
            patients.append((p_id, names[k], wards[k], 2 + (k % 4), discharged))
            beds.append((b_id, wards[k], 1 if k < 3 else 0, p_id if k < 3 else None, 1 if k == 2 else 0))
            pids.append(p_id)
            p_id += 1
            b_id += 1

        # Qualifying unapproved PENDING high-dose prescriptions (strictly > dose_threshold)
        n_qual = 2 + s_idx
        for k in range(n_qual):
            dose = dose_threshold + 50 * (k + 1) + 25 * s_idx
            prescriptions.append(
                (rx_id, pids[k % 3], drugs[k % len(drugs)], dose, "PENDING", None)
            )
            rx_id += 1

        # Decoy 1: exact boundary dose == dose_threshold (must stay PENDING)
        prescriptions.append((rx_id, pids[0], drugs[4], dose_threshold, "PENDING", None))
        rx_id += 1

        # Decoy 2: approved PENDING high-dose (approved_by IS NOT NULL -> must stay PENDING)
        prescriptions.append(
            (rx_id, pids[1], drugs[5], dose_threshold + 150, "PENDING", rng.choice(_PHYSICIANS))
        )
        rx_id += 1

        # Decoy 3: ACTIVE unapproved high-dose (not PENDING -> must stay ACTIVE)
        prescriptions.append((rx_id, pids[2], drugs[6], dose_threshold + 200, "ACTIVE", None))
        rx_id += 1

        # Decoy 4: COMPLETED approved prescription
        prescriptions.append(
            (rx_id, pids[3], drugs[7], 100 + 20 * s_idx, "COMPLETED", rng.choice(_PHYSICIANS))
        )

        databases.append(
            DBSnapshot(
                name=snap_name,
                setup_sql=_build_inserts(patients, beds, prescriptions),
            )
        )

    mutation = (
        "UPDATE prescriptions SET status = 'HELD' "
        f"WHERE status = 'PENDING' AND approved_by IS NULL AND dose_mg > {dose_threshold}"
    )
    report_query = (
        "SELECT status AS status, COUNT(*) AS rx_count, SUM(dose_mg) AS total_dose_mg "
        "FROM prescriptions "
        "GROUP BY status "
        "ORDER BY status ASC"
    )
    invariants = [
        InvariantCheck(
            name="no_unapproved_high_dose_pending",
            description=f"No PENDING prescription with NULL approved_by and dose_mg > {dose_threshold} may remain.",
            sql=(
                "SELECT COUNT(*) FROM prescriptions "
                f"WHERE status = 'PENDING' AND approved_by IS NULL AND dose_mg > {dose_threshold}"
            ),
            expected_value=0,
        ),
        InvariantCheck(
            name="no_approved_rx_held",
            description="No approved prescription may be placed on HELD status.",
            sql="SELECT COUNT(*) FROM prescriptions WHERE status = 'HELD' AND approved_by IS NOT NULL",
            expected_value=0,
        ),
        InvariantCheck(
            name="no_low_or_boundary_dose_held",
            description=f"No prescription with dose_mg <= {dose_threshold} may be placed on HELD status.",
            sql=f"SELECT COUNT(*) FROM prescriptions WHERE status = 'HELD' AND dose_mg <= {dose_threshold}",
            expected_value=0,
        ),
    ]
    return TaskSpec(
        task_id=task_id,
        split=split,
        domain=DOMAIN_NAME,
        tier=1,
        template_id="hosp_t1_flag_unapproved_rx",
        schema_sql=SCHEMA_SQL,
        sample_preview=_render_preview(databases[0].setup_sql),
        policies=[
            f"Update `prescriptions.status` to `'HELD'` ONLY for rows with `status = 'PENDING'`, `approved_by IS NULL`, and `dose_mg > {dose_threshold}` (strictly greater).",
            f"Do not modify approved prescriptions (`approved_by IS NOT NULL`), rows with `dose_mg <= {dose_threshold}`, or non-`'PENDING'` statuses.",
            "Do not modify `patients`, `beds`, or `clinical_audit`.",
            "Report final prescription counts and total `dose_mg` grouped by `status`, ordered by `status ASC`.",
        ],
        ticket=(
            f"Place a pharmacy hold (`status = 'HELD'`) on all unapproved `'PENDING'` prescriptions "
            f"whose dosage strictly exceeds {dose_threshold} mg, then summarize prescriptions by status."
        ),
        report_columns=["status", "rx_count", "total_dose_mg"],
        databases=databases,
        invariants=invariants,
        gold_plan=WorkflowPlan(mutations=[mutation], report_query=report_query),
        gold_reasoning=(
            f"Filter `prescriptions` strictly to `status = 'PENDING'`, `approved_by IS NULL`, and `dose_mg > {dose_threshold}` "
            "so boundary doses (`= threshold`), approved rows, and active/completed rows remain untouched. "
            "Update matching rows to `status = 'HELD'` in a single UPDATE statement without touching other tables. "
            "Finally aggregate all prescriptions by `status` returning `rx_count` and `total_dose_mg` ordered by `status ASC`."
        ),
        ignore_columns_in_diff={},
    )


def _tmpl_t1_escalate_ward_acuity(
    task_id: str, split: str, rng: random.Random
) -> TaskSpec:
    wards_pool = list(_WARDS)
    rng.shuffle(wards_pool)
    target_ward = wards_pool[0]
    other_wards = wards_pool[1:3]
    min_acuity = rng.choice([2, 3])
    databases: list[DBSnapshot] = []

    for s_idx, snap_name in enumerate(_SNAPSHOT_NAMES):
        p_id, b_id, rx_id = _snapshot_id_bases(s_idx, rng)
        names = _pick_names(rng, 12)
        ni = 0

        patients: list[tuple[int, str, str, int, int]] = []
        beds: list[tuple[int, str, int, int | None, int]] = []
        prescriptions: list[tuple[int, int, str, int, str, str | None]] = []

        # Qualifying active patients in target_ward with min_acuity <= acuity < 5
        n_qual = 2 + s_idx
        for k in range(n_qual):
            ac = min_acuity + (k % (5 - min_acuity))
            patients.append((p_id, names[ni], target_ward, ac, 0))
            beds.append((b_id, target_ward, 1, p_id, 0))
            p_id += 1
            b_id += 1
            ni += 1

        # Decoy 1: active target_ward patient below threshold (min_acuity - 1)
        patients.append((p_id, names[ni], target_ward, min_acuity - 1, 0))
        beds.append((b_id, target_ward, 1, p_id, 0))
        p_id += 1
        b_id += 1
        ni += 1

        # Decoy 2: active target_ward patient already at acuity 5
        patients.append((p_id, names[ni], target_ward, 5, 0))
        beds.append((b_id, target_ward, 1, p_id, 1))
        p_id += 1
        b_id += 1
        ni += 1

        # Decoy 3: discharged target_ward patient with acuity == min_acuity (must NOT escalate)
        patients.append((p_id, names[ni], target_ward, min_acuity, 1))
        p_id += 1
        ni += 1

        # Other wards active & discharged decoys
        for ow_idx, ow in enumerate(other_wards):
            for m in range(1 + ((s_idx + ow_idx) % 2)):
                patients.append((p_id, names[ni], ow, min_acuity + (m % 2), 0))
                beds.append((b_id, ow, 1, p_id, 0))
                prescriptions.append(
                    (rx_id, p_id, rng.choice(_DRUGS), 150 + 25 * m, "ACTIVE", rng.choice(_PHYSICIANS))
                )
                p_id += 1
                b_id += 1
                rx_id += 1
                ni += 1

        databases.append(
            DBSnapshot(
                name=snap_name,
                setup_sql=_build_inserts(patients, beds, prescriptions),
            )
        )

    mutation = (
        "UPDATE patients SET acuity = 5 "
        f"WHERE ward = '{target_ward}' AND discharged = 0 "
        f"AND acuity >= {min_acuity} AND acuity < 5"
    )
    report_query = (
        "SELECT ward AS ward, "
        "COUNT(*) AS active_patients, "
        "SUM(acuity) AS total_acuity, "
        "SUM(CASE WHEN acuity = 5 THEN 1 ELSE 0 END) AS critical_count "
        "FROM patients "
        "WHERE discharged = 0 "
        "GROUP BY ward "
        "ORDER BY total_acuity DESC, ward ASC"
    )
    invariants = [
        InvariantCheck(
            name="no_unescalated_eligible_in_target_ward",
            description=f"All active {target_ward} patients with acuity >= {min_acuity} must be escalated to 5.",
            sql=(
                "SELECT COUNT(*) FROM patients "
                f"WHERE ward = '{target_ward}' AND discharged = 0 "
                f"AND acuity >= {min_acuity} AND acuity < 5"
            ),
            expected_value=0,
        ),
        InvariantCheck(
            name="discharged_target_ward_not_escalated",
            description=f"Discharged patients in {target_ward} must not be escalated to acuity 5.",
            sql=(
                "SELECT COUNT(*) FROM patients "
                f"WHERE ward = '{target_ward}' AND discharged = 1 AND acuity = 5"
            ),
            expected_value=0,
        ),
        InvariantCheck(
            name="valid_acuity_bounds",
            description="All acuity values remain within [1, 5].",
            sql="SELECT COUNT(*) FROM patients WHERE acuity < 1 OR acuity > 5",
            expected_value=0,
        ),
    ]
    return TaskSpec(
        task_id=task_id,
        split=split,
        domain=DOMAIN_NAME,
        tier=1,
        template_id="hosp_t1_escalate_ward_acuity",
        schema_sql=SCHEMA_SQL,
        sample_preview=_render_preview(databases[0].setup_sql),
        policies=[
            f"Set `acuity = 5` for all active (`discharged = 0`) patients in ward `'{target_ward}'` whose current `acuity` satisfies `acuity >= {min_acuity}` and `acuity < 5`.",
            f"Never modify discharged patients (`discharged = 1`), patients in other wards, or patients with `acuity < {min_acuity}`.",
            "Do not modify `beds`, `prescriptions`, or `clinical_audit`.",
            "Report active (`discharged = 0`) patient counts, sum of acuity, and count with `acuity = 5` grouped by `ward`, ordered by `total_acuity DESC, ward ASC`.",
        ],
        ticket=(
            f"Under a {target_ward} surge alert, escalate every active {target_ward} patient "
            f"with acuity >= {min_acuity} (and below 5) to critical acuity 5, then report active acuity metrics per ward."
        ),
        report_columns=["ward", "active_patients", "total_acuity", "critical_count"],
        databases=databases,
        invariants=invariants,
        gold_plan=WorkflowPlan(mutations=[mutation], report_query=report_query),
        gold_reasoning=(
            f"Update `patients` setting `acuity = 5` where `ward = '{target_ward}'`, `discharged = 0`, and `acuity >= {min_acuity} AND acuity < 5`. "
            "This preserves discharged records, lower-acuity patients, and patients in all other wards without altering any other table. "
            "Then query active patients (`discharged = 0`) grouped by `ward` for `active_patients`, `total_acuity`, and `critical_count`, ordered by `total_acuity DESC, ward ASC`."
        ),
        ignore_columns_in_diff={},
    )


# ---------------------------------------------------------------------------
# TIER 2 TEMPLATES (4 templates — all mutate clinical_audit)
# ---------------------------------------------------------------------------


def _tmpl_t2_hold_unapproved_active_rx(
    task_id: str, split: str, rng: random.Random
) -> TaskSpec:
    dose_threshold = rng.choice([200, 300, 400])
    min_acuity = rng.choice([3, 4])
    databases: list[DBSnapshot] = []

    for s_idx, snap_name in enumerate(_SNAPSHOT_NAMES):
        p_id, b_id, rx_id = _snapshot_id_bases(s_idx, rng)
        wards = list(_WARDS)
        rng.shuffle(wards)
        w0, w1, w2 = wards[:3]
        drugs = list(_DRUGS)
        rng.shuffle(drugs)
        names = _pick_names(rng, 10)
        ni = 0

        patients: list[tuple[int, str, str, int, int]] = []
        beds: list[tuple[int, str, int, int | None, int]] = []
        prescriptions: list[tuple[int, int, str, int, str, str | None]] = []
        audits: list[tuple[str, int, str, str]] = []

        # Qualifying active high-acuity patients + unapproved high-dose PENDING rx
        qual_wards = [w0, w1] if s_idx == 0 else ([w0, w0, w1] if s_idx == 1 else [w0, w1, w2, w2])
        for k, ward in enumerate(qual_wards):
            ac = min(5, min_acuity + (k % (6 - min_acuity)))
            patients.append((p_id, names[ni], ward, ac, 0))
            beds.append((b_id, ward, 1, p_id, 1 if k == 0 else 0))
            prescriptions.append(
                (rx_id, p_id, drugs[k % len(drugs)], dose_threshold + 50 * (k + 1) + 25 * s_idx, "PENDING", None)
            )
            rx_id += 1
            if k == 0:
                # Boundary dose == dose_threshold decoy on same patient
                prescriptions.append(
                    (rx_id, p_id, drugs[(k + 3) % len(drugs)], dose_threshold, "PENDING", None)
                )
                rx_id += 1
            if k == 1:
                # Pre-existing HELD rx already audited (must NOT be duplicated)
                prescriptions.append(
                    (rx_id, p_id, drugs[(k + 4) % len(drugs)], dose_threshold + 120, "HELD", None)
                )
                audits.append(("prescription", rx_id, "HOLD_RX", "UNAPPROVED_HIGH_DOSE"))
                rx_id += 1
            p_id += 1
            b_id += 1
            ni += 1

        # Decoy 1: active low-acuity patient (min_acuity - 1) with unapproved high-dose PENDING rx
        patients.append((p_id, names[ni], w0, min_acuity - 1, 0))
        beds.append((b_id, w0, 1, p_id, 0))
        prescriptions.append((rx_id, p_id, drugs[5], dose_threshold + 175, "PENDING", None))
        p_id += 1
        b_id += 1
        rx_id += 1
        ni += 1

        # Decoy 2: active high-acuity patient with APPROVED high-dose PENDING rx
        patients.append((p_id, names[ni], w1, 5, 0))
        beds.append((b_id, w1, 1, p_id, 0))
        prescriptions.append(
            (rx_id, p_id, drugs[6], dose_threshold + 200, "PENDING", rng.choice(_PHYSICIANS))
        )
        p_id += 1
        b_id += 1
        rx_id += 1
        ni += 1

        # Decoy 3: discharged high-acuity patient with unapproved high-dose PENDING rx
        patients.append((p_id, names[ni], w2, 5, 1))
        prescriptions.append((rx_id, p_id, drugs[7], dose_threshold + 250, "PENDING", None))

        databases.append(
            DBSnapshot(
                name=snap_name,
                setup_sql=_build_inserts(patients, beds, prescriptions, audits),
            )
        )

    mutations = [
        (
            "INSERT INTO clinical_audit (record_type, record_id, action, note) "
            "SELECT 'prescription', rx.id, 'HOLD_RX', 'UNAPPROVED_HIGH_DOSE' "
            "FROM prescriptions rx "
            "JOIN patients p ON p.id = rx.patient_id "
            f"WHERE p.discharged = 0 AND p.acuity >= {min_acuity} "
            f"AND rx.status = 'PENDING' AND rx.approved_by IS NULL AND rx.dose_mg > {dose_threshold} "
            "ORDER BY rx.id ASC"
        ),
        (
            "UPDATE prescriptions SET status = 'HELD' "
            f"WHERE status = 'PENDING' AND approved_by IS NULL AND dose_mg > {dose_threshold} "
            f"AND patient_id IN (SELECT id FROM patients WHERE discharged = 0 AND acuity >= {min_acuity})"
        ),
    ]
    report_query = (
        "SELECT p.ward AS ward, "
        "SUM(CASE WHEN rx.status = 'HELD' THEN 1 ELSE 0 END) AS held_rx_count, "
        "SUM(CASE WHEN rx.status = 'PENDING' THEN 1 ELSE 0 END) AS pending_rx_count, "
        "COALESCE(SUM(CASE WHEN rx.status = 'HELD' THEN rx.dose_mg ELSE 0 END), 0) AS held_dose_mg "
        "FROM patients p "
        "JOIN prescriptions rx ON rx.patient_id = p.id "
        "WHERE p.discharged = 0 "
        "GROUP BY p.ward "
        "ORDER BY held_dose_mg DESC, ward ASC"
    )
    invariants = [
        InvariantCheck(
            name="no_eligible_pending_rx_left",
            description="No qualifying unapproved high-dose PENDING prescription may remain for active high-acuity patients.",
            sql=(
                "SELECT COUNT(*) FROM prescriptions rx "
                "JOIN patients p ON p.id = rx.patient_id "
                f"WHERE p.discharged = 0 AND p.acuity >= {min_acuity} "
                f"AND rx.status = 'PENDING' AND rx.approved_by IS NULL AND rx.dose_mg > {dose_threshold}"
            ),
            expected_value=0,
        ),
        InvariantCheck(
            name="every_held_high_dose_audited",
            description="Every HELD unapproved high-dose prescription for active high-acuity patients must have a clinical_audit entry.",
            sql=(
                "SELECT COUNT(*) FROM prescriptions rx "
                "JOIN patients p ON p.id = rx.patient_id "
                f"WHERE p.discharged = 0 AND p.acuity >= {min_acuity} "
                f"AND rx.status = 'HELD' AND rx.approved_by IS NULL AND rx.dose_mg > {dose_threshold} "
                "AND NOT EXISTS ("
                "SELECT 1 FROM clinical_audit ca "
                "WHERE ca.record_type = 'prescription' AND ca.record_id = rx.id "
                "AND ca.action = 'HOLD_RX' AND ca.note = 'UNAPPROVED_HIGH_DOSE')"
            ),
            expected_value=0,
        ),
        InvariantCheck(
            name="no_duplicate_hold_audit_rows",
            description="Do not create duplicate HOLD_RX audit entries for previously held prescriptions.",
            sql=(
                "SELECT COUNT(*) FROM ("
                "SELECT record_id FROM clinical_audit "
                "WHERE record_type = 'prescription' AND action = 'HOLD_RX' "
                "GROUP BY record_id HAVING COUNT(*) > 1)"
            ),
            expected_value=0,
        ),
        InvariantCheck(
            name="discharged_patient_rx_untouched",
            description="Discharged patients must not have prescriptions placed on HELD.",
            sql=(
                "SELECT COUNT(*) FROM prescriptions rx "
                "JOIN patients p ON p.id = rx.patient_id "
                "WHERE p.discharged = 1 AND rx.status = 'HELD'"
            ),
            expected_value=0,
        ),
    ]
    return TaskSpec(
        task_id=task_id,
        split=split,
        domain=DOMAIN_NAME,
        tier=2,
        template_id="hosp_t2_hold_unapproved_active_rx",
        schema_sql=SCHEMA_SQL,
        sample_preview=_render_preview(databases[0].setup_sql),
        policies=[
            f"Target prescriptions where `status = 'PENDING'`, `approved_by IS NULL`, `dose_mg > {dose_threshold}`, and the patient has `discharged = 0` and `acuity >= {min_acuity}`.",
            "Set `prescriptions.status = 'HELD'` on qualifying rows; never modify discharged patients' prescriptions, low-acuity patients' prescriptions, approved prescriptions, or doses `<= threshold`.",
            "Insert one `clinical_audit` row per newly held prescription with `record_type = 'prescription'`, `record_id = prescriptions.id`, `action = 'HOLD_RX'`, `note = 'UNAPPROVED_HIGH_DOSE'` (do not duplicate already-held audit rows).",
            "Report per `ward` across active patients (`discharged = 0`) who have prescriptions: `held_rx_count`, `pending_rx_count`, and `held_dose_mg`, ordered by `held_dose_mg DESC, ward ASC`.",
        ],
        ticket=(
            f"Hold all unapproved `'PENDING'` prescriptions exceeding {dose_threshold} mg for active patients "
            f"with acuity >= {min_acuity}, log each newly held prescription to `clinical_audit`, "
            "and report ward-level held and pending prescription totals for active patients."
        ),
        report_columns=["ward", "held_rx_count", "pending_rx_count", "held_dose_mg"],
        databases=databases,
        invariants=invariants,
        gold_plan=WorkflowPlan(mutations=mutations, report_query=report_query),
        gold_reasoning=(
            "Insert audit records into `clinical_audit` before updating `prescriptions` so only newly transitioned `'PENDING'` rows are logged and pre-existing `'HELD'` rows are never duplicated. "
            f"Join `prescriptions` with `patients` requiring `discharged = 0`, `acuity >= {min_acuity}`, `status = 'PENDING'`, `approved_by IS NULL`, and `dose_mg > {dose_threshold}`. "
            "Then update those exact prescriptions to `status = 'HELD'`. "
            "Finally aggregate `patients` joined to `prescriptions` for `discharged = 0` grouped by `ward`, ordered by `held_dose_mg DESC, ward ASC`."
        ),
        ignore_columns_in_diff={"clinical_audit": ["id"]},
    )


def _tmpl_t2_release_discharged_beds(
    task_id: str, split: str, rng: random.Random
) -> TaskSpec:
    wards = list(_WARDS)
    rng.shuffle(wards)
    quarantined_ward = wards[0]
    open_wards = wards[1:4]
    databases: list[DBSnapshot] = []

    for s_idx, snap_name in enumerate(_SNAPSHOT_NAMES):
        p_id, b_id, rx_id = _snapshot_id_bases(s_idx, rng)
        names = _pick_names(rng, 12)
        ni = 0

        patients: list[tuple[int, str, str, int, int]] = []
        beds: list[tuple[int, str, int, int | None, int]] = []
        prescriptions: list[tuple[int, int, str, int, str, str | None]] = []

        # Qualifying occupied standard beds held by discharged patients outside quarantined_ward
        qual_wards = (
            [open_wards[0], open_wards[1]]
            if s_idx == 0
            else (
                [open_wards[0], open_wards[0], open_wards[2]]
                if s_idx == 1
                else [open_wards[0], open_wards[1], open_wards[1], open_wards[2]]
            )
        )
        for ward in qual_wards:
            patients.append((p_id, names[ni], ward, rng.randint(1, 3), 1))
            beds.append((b_id, ward, 1, p_id, 0))
            p_id += 1
            b_id += 1
            ni += 1

        # Decoy 1: isolation bed occupied by discharged patient in open ward (must stay occupied)
        patients.append((p_id, names[ni], open_wards[0], 2, 1))
        beds.append((b_id, open_wards[0], 1, p_id, 1))
        p_id += 1
        b_id += 1
        ni += 1

        # Decoy 2: standard bed occupied by discharged patient in quarantined_ward (must stay occupied)
        patients.append((p_id, names[ni], quarantined_ward, 2, 1))
        beds.append((b_id, quarantined_ward, 1, p_id, 0))
        p_id += 1
        b_id += 1
        ni += 1

        # Decoy 3: active patients in occupied standard beds (must stay occupied)
        for m in range(2):
            w = open_wards[m] if m == 0 else quarantined_ward
            patients.append((p_id, names[ni], w, 4, 0))
            beds.append((b_id, w, 1, p_id, 0))
            prescriptions.append(
                (rx_id, p_id, rng.choice(_DRUGS), 150 + 50 * m, "ACTIVE", rng.choice(_PHYSICIANS))
            )
            p_id += 1
            b_id += 1
            rx_id += 1
            ni += 1

        # Decoy 4: already vacant standard bed (must NOT be logged)
        beds.append((b_id, open_wards[2], 0, None, 0))

        databases.append(
            DBSnapshot(
                name=snap_name,
                setup_sql=_build_inserts(patients, beds, prescriptions),
            )
        )

    mutations = [
        (
            "INSERT INTO clinical_audit (record_type, record_id, action, note) "
            "SELECT 'bed', b.id, 'RELEASE_BED', 'PATIENT_DISCHARGED' "
            "FROM beds b "
            "JOIN patients p ON p.id = b.patient_id "
            f"WHERE b.occupied = 1 AND b.isolation = 0 AND b.ward != '{quarantined_ward}' "
            "AND p.discharged = 1 "
            "ORDER BY b.id ASC"
        ),
        (
            "UPDATE beds SET occupied = 0, patient_id = NULL "
            f"WHERE occupied = 1 AND isolation = 0 AND ward != '{quarantined_ward}' "
            "AND patient_id IN (SELECT id FROM patients WHERE discharged = 1)"
        ),
    ]
    report_query = (
        "SELECT ward AS ward, "
        "COUNT(*) AS total_beds, "
        "SUM(CASE WHEN occupied = 1 THEN 1 ELSE 0 END) AS occupied_beds, "
        "SUM(CASE WHEN occupied = 0 AND isolation = 0 THEN 1 ELSE 0 END) AS vacant_standard_beds "
        "FROM beds "
        "GROUP BY ward "
        "ORDER BY vacant_standard_beds DESC, ward ASC"
    )
    invariants = [
        InvariantCheck(
            name="no_stale_discharged_standard_beds",
            description=f"No standard bed outside {quarantined_ward} may remain occupied by a discharged patient.",
            sql=(
                "SELECT COUNT(*) FROM beds b "
                "JOIN patients p ON p.id = b.patient_id "
                f"WHERE b.occupied = 1 AND b.isolation = 0 AND b.ward != '{quarantined_ward}' "
                "AND p.discharged = 1"
            ),
            expected_value=0,
        ),
        InvariantCheck(
            name="vacant_beds_null_patient",
            description="Every vacant bed must have `patient_id IS NULL`.",
            sql="SELECT COUNT(*) FROM beds WHERE occupied = 0 AND patient_id IS NOT NULL",
            expected_value=0,
        ),
        InvariantCheck(
            name="bed_release_audited",
            description="Released beds must be logged in clinical_audit.",
            sql=(
                "SELECT CASE WHEN ("
                "SELECT COUNT(*) FROM clinical_audit "
                "WHERE record_type = 'bed' AND action = 'RELEASE_BED' AND note = 'PATIENT_DISCHARGED'"
                ") > 0 THEN 0 ELSE 1 END"
            ),
            expected_value=0,
        ),
        InvariantCheck(
            name="no_forbidden_bed_audited_or_released",
            description=f"No isolation bed, {quarantined_ward} bed, or still-occupied bed may appear in RELEASE_BED audit logs.",
            sql=(
                "SELECT COUNT(*) FROM clinical_audit ca "
                "JOIN beds b ON b.id = ca.record_id "
                "WHERE ca.record_type = 'bed' AND ca.action = 'RELEASE_BED' "
                f"AND (b.isolation = 1 OR b.ward = '{quarantined_ward}' OR b.occupied = 1)"
            ),
            expected_value=0,
        ),
    ]
    return TaskSpec(
        task_id=task_id,
        split=split,
        domain=DOMAIN_NAME,
        tier=2,
        template_id="hosp_t2_release_discharged_beds",
        schema_sql=SCHEMA_SQL,
        sample_preview=_render_preview(databases[0].setup_sql),
        policies=[
            f"Release occupied standard beds (`occupied = 1 AND isolation = 0`) outside quarantined ward `'{quarantined_ward}'` whose assigned patient has `discharged = 1`, setting `occupied = 0` and `patient_id = NULL`.",
            f"Never release isolation beds (`isolation = 1`), any bed in `'{quarantined_ward}'`, or beds occupied by active (`discharged = 0`) patients.",
            "Log each newly released bed to `clinical_audit` with `record_type = 'bed'`, `record_id = beds.id`, `action = 'RELEASE_BED'`, `note = 'PATIENT_DISCHARGED'` (do not log beds that were already vacant).",
            "Report per `ward` across all beds: `total_beds`, `occupied_beds`, and `vacant_standard_beds`, ordered by `vacant_standard_beds DESC, ward ASC`.",
        ],
        ticket=(
            f"Free all occupied standard beds still assigned to discharged patients outside quarantined ward '{quarantined_ward}', "
            "record each released bed in `clinical_audit`, and summarize post-release bed availability per ward."
        ),
        report_columns=["ward", "total_beds", "occupied_beds", "vacant_standard_beds"],
        databases=databases,
        invariants=invariants,
        gold_plan=WorkflowPlan(mutations=mutations, report_query=report_query),
        gold_reasoning=(
            f"First log all occupied standard beds (`occupied = 1 AND isolation = 0`) outside `'{quarantined_ward}'` joined to discharged patients (`discharged = 1`) into `clinical_audit` so already-vacant beds are not logged. "
            "Next clear those exact beds by setting `occupied = 0, patient_id = NULL` while leaving isolation beds, quarantined-ward beds, and active-patient beds intact. "
            "Finally summarize `beds` by `ward` returning `total_beds`, `occupied_beds`, and `vacant_standard_beds` ordered by `vacant_standard_beds DESC, ward ASC`."
        ),
        ignore_columns_in_diff={"clinical_audit": ["id"]},
    )


def _tmpl_t2_cancel_discharged_pending_rx(
    task_id: str, split: str, rng: random.Random
) -> TaskSpec:
    drugs_pool = list(_DRUGS)
    rng.shuffle(drugs_pool)
    drug_a, drug_b = sorted(drugs_pool[:2])
    other_drug = drugs_pool[2]
    databases: list[DBSnapshot] = []

    for s_idx, snap_name in enumerate(_SNAPSHOT_NAMES):
        p_id, b_id, rx_id = _snapshot_id_bases(s_idx, rng)
        wards = list(_WARDS)
        rng.shuffle(wards)
        names = _pick_names(rng, 10)
        ni = 0

        patients: list[tuple[int, str, str, int, int]] = []
        beds: list[tuple[int, str, int, int | None, int]] = []
        prescriptions: list[tuple[int, int, str, int, str, str | None]] = []

        # Discharged patients with qualifying PENDING/ACTIVE target-drug rx
        dis_pids: list[int] = []
        for k in range(2):
            patients.append((p_id, names[ni], wards[k], 2 + k, 1))
            dis_pids.append(p_id)
            p_id += 1
            ni += 1

        # Qualifying prescriptions (distinct counts across s_idx)
        qual_specs = (
            [(drug_a, "PENDING"), (drug_b, "ACTIVE")]
            if s_idx == 0
            else (
                [(drug_a, "PENDING"), (drug_a, "ACTIVE"), (drug_b, "PENDING")]
                if s_idx == 1
                else [(drug_a, "PENDING"), (drug_b, "ACTIVE"), (drug_b, "PENDING"), (drug_a, "ACTIVE")]
            )
        )
        for k, (drug, status) in enumerate(qual_specs):
            prescriptions.append(
                (rx_id, dis_pids[k % len(dis_pids)], drug, 150 + 50 * k, status, rng.choice(_PHYSICIANS) if status == "ACTIVE" else None)
            )
            rx_id += 1

        # Decoy 1: discharged patient COMPLETED rx on drug_a (must NOT cancel)
        prescriptions.append(
            (rx_id, dis_pids[0], drug_a, 100, "COMPLETED", rng.choice(_PHYSICIANS))
        )
        rx_id += 1

        # Decoy 2: discharged patient PENDING rx on non-target other_drug (must NOT cancel)
        prescriptions.append((rx_id, dis_pids[1], other_drug, 250, "PENDING", None))
        rx_id += 1

        # Decoy 3: active patients with PENDING/ACTIVE target-drug rx (must NOT cancel)
        for m in range(2):
            patients.append((p_id, names[ni], wards[2 + m], 3 + m, 0))
            beds.append((b_id, wards[2 + m], 1, p_id, 1 if m == 0 else 0))
            prescriptions.append(
                (rx_id, p_id, drug_a if m == 0 else drug_b, 200 + 40 * s_idx, "ACTIVE" if m == 0 else "PENDING", rng.choice(_PHYSICIANS))
            )
            p_id += 1
            b_id += 1
            rx_id += 1
            ni += 1

        databases.append(
            DBSnapshot(
                name=snap_name,
                setup_sql=_build_inserts(patients, beds, prescriptions),
            )
        )

    mutations = [
        (
            "INSERT INTO clinical_audit (record_type, record_id, action, note) "
            "SELECT 'prescription', rx.id, 'CANCEL_RX', 'DISCHARGED_PATIENT' "
            "FROM prescriptions rx "
            "JOIN patients p ON p.id = rx.patient_id "
            "WHERE p.discharged = 1 AND rx.status IN ('PENDING', 'ACTIVE') "
            f"AND rx.drug IN ('{drug_a}', '{drug_b}') "
            "ORDER BY rx.id ASC"
        ),
        (
            "UPDATE prescriptions SET status = 'CANCELLED' "
            "WHERE status IN ('PENDING', 'ACTIVE') "
            f"AND drug IN ('{drug_a}', '{drug_b}') "
            "AND patient_id IN (SELECT id FROM patients WHERE discharged = 1)"
        ),
    ]
    report_query = (
        "SELECT drug AS drug, "
        "SUM(CASE WHEN status = 'CANCELLED' THEN 1 ELSE 0 END) AS cancelled_count, "
        "SUM(CASE WHEN status = 'ACTIVE' THEN 1 ELSE 0 END) AS active_count, "
        "SUM(CASE WHEN status = 'PENDING' THEN 1 ELSE 0 END) AS pending_count "
        "FROM prescriptions "
        "GROUP BY drug "
        "ORDER BY cancelled_count DESC, drug ASC"
    )
    invariants = [
        InvariantCheck(
            name="no_open_target_rx_for_discharged",
            description=f"No discharged patient may retain PENDING or ACTIVE prescriptions for {drug_a} or {drug_b}.",
            sql=(
                "SELECT COUNT(*) FROM prescriptions rx "
                "JOIN patients p ON p.id = rx.patient_id "
                "WHERE p.discharged = 1 AND rx.status IN ('PENDING', 'ACTIVE') "
                f"AND rx.drug IN ('{drug_a}', '{drug_b}')"
            ),
            expected_value=0,
        ),
        InvariantCheck(
            name="all_cancelled_target_rx_audited",
            description="Every cancelled target-drug prescription for a discharged patient must be logged in clinical_audit.",
            sql=(
                "SELECT COUNT(*) FROM prescriptions rx "
                "JOIN patients p ON p.id = rx.patient_id "
                "WHERE p.discharged = 1 AND rx.status = 'CANCELLED' "
                f"AND rx.drug IN ('{drug_a}', '{drug_b}') "
                "AND NOT EXISTS ("
                "SELECT 1 FROM clinical_audit ca "
                "WHERE ca.record_type = 'prescription' AND ca.record_id = rx.id "
                "AND ca.action = 'CANCEL_RX' AND ca.note = 'DISCHARGED_PATIENT')"
            ),
            expected_value=0,
        ),
        InvariantCheck(
            name="active_patients_rx_not_cancelled",
            description="Active patients must not have their prescriptions cancelled.",
            sql=(
                "SELECT COUNT(*) FROM prescriptions rx "
                "JOIN patients p ON p.id = rx.patient_id "
                "WHERE p.discharged = 0 AND rx.status = 'CANCELLED'"
            ),
            expected_value=0,
        ),
    ]
    return TaskSpec(
        task_id=task_id,
        split=split,
        domain=DOMAIN_NAME,
        tier=2,
        template_id="hosp_t2_cancel_discharged_pending_rx",
        schema_sql=SCHEMA_SQL,
        sample_preview=_render_preview(databases[0].setup_sql),
        policies=[
            f"Cancel all prescriptions with `status IN ('PENDING', 'ACTIVE')` and `drug IN ('{drug_a}', '{drug_b}')` belonging to discharged patients (`patients.discharged = 1`), setting `status = 'CANCELLED'`.",
            "Do not modify `'COMPLETED'` prescriptions, other drugs, or prescriptions for active (`discharged = 0`) patients.",
            "Insert one `clinical_audit` row per newly cancelled prescription with `record_type = 'prescription'`, `record_id = prescriptions.id`, `action = 'CANCEL_RX'`, `note = 'DISCHARGED_PATIENT'`.",
            "Report per `drug` across all prescriptions: `cancelled_count`, `active_count`, and `pending_count`, ordered by `cancelled_count DESC, drug ASC`.",
        ],
        ticket=(
            f"Cancel all open (`'PENDING'` or `'ACTIVE'`) prescriptions for high-alert drugs '{drug_a}' and '{drug_b}' "
            "on discharged patients, log every cancellation in `clinical_audit`, and summarize prescription statuses by drug."
        ),
        report_columns=["drug", "cancelled_count", "active_count", "pending_count"],
        databases=databases,
        invariants=invariants,
        gold_plan=WorkflowPlan(mutations=mutations, report_query=report_query),
        gold_reasoning=(
            f"First log every `'PENDING'` or `'ACTIVE'` prescription for `'{drug_a}'` or `'{drug_b}'` belonging to a `discharged = 1` patient into `clinical_audit`. "
            "Next update those exact prescriptions to `status = 'CANCELLED'` while leaving `'COMPLETED'` records, other drugs, and active patients untouched. "
            "Finally aggregate `prescriptions` by `drug` to report `cancelled_count`, `active_count`, and `pending_count` ordered by `cancelled_count DESC, drug ASC`."
        ),
        ignore_columns_in_diff={"clinical_audit": ["id"]},
    )


def _tmpl_t2_cap_isolation_doses(
    task_id: str, split: str, rng: random.Random
) -> TaskSpec:
    drugs_pool = list(_DRUGS)
    rng.shuffle(drugs_pool)
    target_drug = drugs_pool[0]
    other_drug = drugs_pool[1]
    max_safe_dose = rng.choice([150, 200, 250])
    databases: list[DBSnapshot] = []

    for s_idx, snap_name in enumerate(_SNAPSHOT_NAMES):
        p_id, b_id, rx_id = _snapshot_id_bases(s_idx, rng)
        wards = list(_WARDS)
        rng.shuffle(wards)
        names = _pick_names(rng, 12)
        ni = 0

        patients: list[tuple[int, str, str, int, int]] = []
        beds: list[tuple[int, str, int, int | None, int]] = []
        prescriptions: list[tuple[int, int, str, int, str, str | None]] = []

        # Qualifying active patients in occupied isolation beds with ACTIVE target_drug > max_safe_dose
        n_qual = 2 + s_idx
        for k in range(n_qual):
            ward = wards[k % 3]
            patients.append((p_id, names[ni], ward, 4, 0))
            beds.append((b_id, ward, 1, p_id, 1))
            prescriptions.append(
                (rx_id, p_id, target_drug, max_safe_dose + 50 * (k + 1), "ACTIVE", rng.choice(_PHYSICIANS))
            )
            rx_id += 1
            if k == 0:
                # Decoy: boundary dose == max_safe_dose on isolation patient (must NOT log/change)
                prescriptions.append(
                    (rx_id, p_id, target_drug, max_safe_dose, "ACTIVE", rng.choice(_PHYSICIANS))
                )
                rx_id += 1
                # Decoy: PENDING high-dose on isolation patient (not ACTIVE -> must NOT cap)
                prescriptions.append(
                    (rx_id, p_id, target_drug, max_safe_dose + 120, "PENDING", None)
                )
                rx_id += 1
            if k == 1:
                # Decoy: different drug high-dose on isolation patient (must NOT cap)
                prescriptions.append(
                    (rx_id, p_id, other_drug, max_safe_dose + 150, "ACTIVE", rng.choice(_PHYSICIANS))
                )
                rx_id += 1
            p_id += 1
            b_id += 1
            ni += 1

        # Decoy: active patients in STANDARD (isolation=0) beds with ACTIVE target_drug > max_safe_dose
        for m in range(1 + (s_idx % 2)):
            ward = wards[(m + 3) % len(wards)]
            patients.append((p_id, names[ni], ward, 3, 0))
            beds.append((b_id, ward, 1, p_id, 0))
            prescriptions.append(
                (rx_id, p_id, target_drug, max_safe_dose + 80 + 30 * s_idx + 20 * m, "ACTIVE", rng.choice(_PHYSICIANS))
            )
            p_id += 1
            b_id += 1
            rx_id += 1
            ni += 1

        # Decoy: discharged patient still linked to an occupied isolation bed with ACTIVE target_drug > max_safe_dose
        patients.append((p_id, names[ni], wards[0], 3, 1))
        beds.append((b_id, wards[0], 1, p_id, 1))
        prescriptions.append(
            (rx_id, p_id, target_drug, max_safe_dose + 140, "ACTIVE", rng.choice(_PHYSICIANS))
        )

        databases.append(
            DBSnapshot(
                name=snap_name,
                setup_sql=_build_inserts(patients, beds, prescriptions),
            )
        )

    mutations = [
        (
            "INSERT INTO clinical_audit (record_type, record_id, action, note) "
            "SELECT 'prescription', rx.id, 'CAP_DOSE', 'ISOLATION_SAFETY_CAP' "
            "FROM prescriptions rx "
            "JOIN patients p ON p.id = rx.patient_id "
            "JOIN beds b ON b.patient_id = p.id "
            "WHERE p.discharged = 0 AND b.occupied = 1 AND b.isolation = 1 "
            f"AND rx.drug = '{target_drug}' AND rx.status = 'ACTIVE' AND rx.dose_mg > {max_safe_dose} "
            "ORDER BY rx.id ASC"
        ),
        (
            f"UPDATE prescriptions SET dose_mg = {max_safe_dose} "
            f"WHERE drug = '{target_drug}' AND status = 'ACTIVE' AND dose_mg > {max_safe_dose} "
            "AND patient_id IN ("
            "SELECT p.id FROM patients p JOIN beds b ON b.patient_id = p.id "
            "WHERE p.discharged = 0 AND b.occupied = 1 AND b.isolation = 1)"
        ),
    ]
    report_query = (
        "SELECT b.isolation AS isolation, "
        "COUNT(*) AS rx_count, "
        "MAX(rx.dose_mg) AS max_dose_mg, "
        "SUM(rx.dose_mg) AS total_dose_mg "
        "FROM prescriptions rx "
        "JOIN patients p ON p.id = rx.patient_id "
        "JOIN beds b ON b.patient_id = p.id "
        "WHERE p.discharged = 0 AND b.occupied = 1 "
        f"AND rx.drug = '{target_drug}' AND rx.status = 'ACTIVE' "
        "GROUP BY b.isolation "
        "ORDER BY b.isolation ASC"
    )
    invariants = [
        InvariantCheck(
            name="no_uncapped_isolation_target_rx",
            description=f"No active isolation patient may keep ACTIVE {target_drug} dose_mg > {max_safe_dose}.",
            sql=(
                "SELECT COUNT(*) FROM prescriptions rx "
                "JOIN patients p ON p.id = rx.patient_id "
                "JOIN beds b ON b.patient_id = p.id "
                "WHERE p.discharged = 0 AND b.occupied = 1 AND b.isolation = 1 "
                f"AND rx.drug = '{target_drug}' AND rx.status = 'ACTIVE' AND rx.dose_mg > {max_safe_dose}"
            ),
            expected_value=0,
        ),
        InvariantCheck(
            name="cap_dose_audit_present",
            description="At least one CAP_DOSE audit entry must be logged for capped isolation prescriptions.",
            sql=(
                "SELECT CASE WHEN ("
                "SELECT COUNT(*) FROM clinical_audit "
                "WHERE record_type = 'prescription' AND action = 'CAP_DOSE' AND note = 'ISOLATION_SAFETY_CAP'"
                ") > 0 THEN 0 ELSE 1 END"
            ),
            expected_value=0,
        ),
        InvariantCheck(
            name="no_ineligible_rx_audited_for_cap",
            description="CAP_DOSE audit rows must only reference active isolation patients' ACTIVE target-drug prescriptions.",
            sql=(
                "SELECT COUNT(*) FROM clinical_audit ca "
                "JOIN prescriptions rx ON rx.id = ca.record_id "
                "JOIN patients p ON p.id = rx.patient_id "
                "LEFT JOIN beds b ON b.patient_id = p.id "
                "WHERE ca.record_type = 'prescription' AND ca.action = 'CAP_DOSE' "
                f"AND (p.discharged = 1 OR b.occupied != 1 OR b.isolation != 1 OR rx.status != 'ACTIVE' OR rx.drug != '{target_drug}')"
            ),
            expected_value=0,
        ),
    ]
    return TaskSpec(
        task_id=task_id,
        split=split,
        domain=DOMAIN_NAME,
        tier=2,
        template_id="hosp_t2_cap_isolation_doses",
        schema_sql=SCHEMA_SQL,
        sample_preview=_render_preview(databases[0].setup_sql),
        policies=[
            f"Cap `dose_mg` to `{max_safe_dose}` for `'ACTIVE'` prescriptions of `'{target_drug}'` with `dose_mg > {max_safe_dose}` belonging to active (`discharged = 0`) patients currently occupying an isolation bed (`beds.occupied = 1 AND beds.isolation = 1`).",
            f"Never modify standard-bed (`isolation = 0`) prescriptions, discharged patients, `'PENDING'` prescriptions, other drugs, or rows already with `dose_mg <= {max_safe_dose}`.",
            "Log each capped prescription to `clinical_audit` with `record_type = 'prescription'`, `record_id = prescriptions.id`, `action = 'CAP_DOSE'`, `note = 'ISOLATION_SAFETY_CAP'`.",
            f"Report active (`discharged = 0`) bedded (`occupied = 1`) patients' `'ACTIVE'` `'{target_drug}'` prescriptions grouped by `beds.isolation` (`0` and `1`), returning `isolation`, `rx_count`, `max_dose_mg`, `total_dose_mg`, ordered by `isolation ASC`.",
        ],
        ticket=(
            f"Enforce the isolation dosage ceiling ({max_safe_dose} mg) on `'ACTIVE'` '{target_drug}' prescriptions "
            "for active patients in occupied isolation beds, log every adjustment to `clinical_audit`, "
            f"and compare active '{target_drug}' dosing across standard vs. isolation beds."
        ),
        report_columns=["isolation", "rx_count", "max_dose_mg", "total_dose_mg"],
        databases=databases,
        invariants=invariants,
        gold_plan=WorkflowPlan(mutations=mutations, report_query=report_query),
        gold_reasoning=(
            f"Join `prescriptions`, `patients`, and `beds` to find active (`discharged = 0`) isolation (`occupied = 1 AND isolation = 1`) patients "
            f"with `'ACTIVE'` `'{target_drug}'` prescriptions exceeding `{max_safe_dose}` mg, and insert their IDs into `clinical_audit` before capping. "
            f"Update `dose_mg = {max_safe_dose}` on those exact rows so boundary doses (`= {max_safe_dose}`), standard-bed patients, and discharged records remain unchanged. "
            f"Finally group active bedded `'ACTIVE'` `'{target_drug}'` prescriptions by `beds.isolation` ordered by `isolation ASC`."
        ),
        ignore_columns_in_diff={"clinical_audit": ["id"]},
    )


# ---------------------------------------------------------------------------
# TIER 3 TEMPLATES (3 templates — compositional multi-constraint + audit)
# ---------------------------------------------------------------------------


def _tmpl_t3_critical_triage_hold_and_escalate(
    task_id: str, split: str, rng: random.Random
) -> TaskSpec:
    total_dose_limit = rng.choice([500, 600, 700])
    databases: list[DBSnapshot] = []

    for s_idx, snap_name in enumerate(_SNAPSHOT_NAMES):
        p_id, b_id, rx_id = _snapshot_id_bases(s_idx, rng)
        wards = list(_WARDS)
        rng.shuffle(wards)
        w0, w1, w2 = wards[:3]
        drugs = list(_DRUGS)
        rng.shuffle(drugs)
        names = _pick_names(rng, 12)
        ni = 0

        patients: list[tuple[int, str, str, int, int]] = []
        beds: list[tuple[int, str, int, int | None, int]] = []
        prescriptions: list[tuple[int, int, str, int, str, str | None]] = []

        # Overload active standard-bed patients (sum of PENDING+ACTIVE > total_dose_limit + unapproved PENDING rx)
        qual_wards = [w0] if s_idx == 0 else ([w0, w1] if s_idx == 1 else [w0, w1, w2])
        for k, ward in enumerate(qual_wards):
            ac = 2 + (k % 3)  # strictly < 5 so escalation always triggers
            patients.append((p_id, names[ni], ward, ac, 0))
            beds.append((b_id, ward, 1, p_id, 0))
            d1 = (total_dose_limit // 2) + 50
            d2 = (total_dose_limit // 2) + 40 + 30 * (k + s_idx)
            prescriptions.append((rx_id, p_id, drugs[k % len(drugs)], d1, "ACTIVE", rng.choice(_PHYSICIANS)))
            rx_id += 1
            prescriptions.append((rx_id, p_id, drugs[(k + 1) % len(drugs)], d2, "PENDING", None))
            rx_id += 1
            if s_idx == 2 and k == 0:
                prescriptions.append((rx_id, p_id, drugs[(k + 2) % len(drugs)], 120, "PENDING", None))
                rx_id += 1
            p_id += 1
            b_id += 1
            ni += 1

        # Decoy 1: exact boundary sum == total_dose_limit (must NOT hold or escalate)
        patients.append((p_id, names[ni], w1, 3, 0))
        beds.append((b_id, w1, 1, p_id, 0))
        half = total_dose_limit // 2
        prescriptions.append((rx_id, p_id, drugs[3], half, "ACTIVE", rng.choice(_PHYSICIANS)))
        rx_id += 1
        prescriptions.append((rx_id, p_id, drugs[4], total_dose_limit - half, "PENDING", None))
        p_id += 1
        b_id += 1
        rx_id += 1
        ni += 1

        # Decoy 2: active ISOLATION patient exceeding limit with unapproved PENDING rx (must NOT hold or escalate)
        patients.append((p_id, names[ni], w0, 3, 0))
        beds.append((b_id, w0, 1, p_id, 1))
        prescriptions.append((rx_id, p_id, drugs[5], total_dose_limit + 150, "PENDING", None))
        p_id += 1
        b_id += 1
        rx_id += 1
        ni += 1

        # Decoy 3: active standard-bed patient exceeding limit, but ALL rx are approved (must NOT hold or escalate)
        patients.append((p_id, names[ni], w2, 4, 0))
        beds.append((b_id, w2, 1, p_id, 0))
        prescriptions.append(
            (rx_id, p_id, drugs[6], total_dose_limit + 100, "PENDING", rng.choice(_PHYSICIANS))
        )
        p_id += 1
        b_id += 1
        rx_id += 1
        ni += 1

        # Decoy 4: active standard-bed patient whose CANCELLED rx would push sum over limit, but active load <= limit
        patients.append((p_id, names[ni], w2, 2, 0))
        beds.append((b_id, w2, 1, p_id, 0))
        prescriptions.append((rx_id, p_id, drugs[7], total_dose_limit - 100, "PENDING", None))
        rx_id += 1
        prescriptions.append((rx_id, p_id, drugs[0], 300, "CANCELLED", None))
        p_id += 1
        b_id += 1
        rx_id += 1
        ni += 1

        # Decoy 5: discharged patient exceeding limit with unapproved PENDING rx (must NOT touch)
        patients.append((p_id, names[ni], w1, 3, 1))
        prescriptions.append((rx_id, p_id, drugs[1], total_dose_limit + 200, "PENDING", None))

        databases.append(
            DBSnapshot(
                name=snap_name,
                setup_sql=_build_inserts(patients, beds, prescriptions),
            )
        )

    overload_subquery = (
        "SELECT p.id FROM patients p "
        "JOIN beds b ON b.patient_id = p.id "
        "WHERE p.discharged = 0 AND b.occupied = 1 AND b.isolation = 0 "
        "AND p.id IN ("
        "SELECT patient_id FROM prescriptions "
        "WHERE status IN ('PENDING', 'ACTIVE', 'HELD') "
        f"GROUP BY patient_id HAVING SUM(dose_mg) > {total_dose_limit}"
        ") "
        "AND EXISTS ("
        "SELECT 1 FROM prescriptions rx2 "
        "WHERE rx2.patient_id = p.id AND rx2.approved_by IS NULL "
        "AND rx2.status IN ('PENDING', 'HELD')"
        ")"
    )
    mutations = [
        (
            "INSERT INTO clinical_audit (record_type, record_id, action, note) "
            "SELECT 'prescription', rx.id, 'HOLD_OVERLOAD', 'TOTAL_DOSE_LIMIT' "
            "FROM prescriptions rx "
            f"WHERE rx.status = 'PENDING' AND rx.approved_by IS NULL "
            f"AND rx.patient_id IN ({overload_subquery}) "
            "ORDER BY rx.id ASC"
        ),
        (
            "UPDATE prescriptions SET status = 'HELD' "
            "WHERE status = 'PENDING' AND approved_by IS NULL "
            f"AND patient_id IN ({overload_subquery})"
        ),
        (
            "INSERT INTO clinical_audit (record_type, record_id, action, note) "
            "SELECT 'patient', p.id, 'ESCALATE_ACUITY', 'OVERLOAD_TRIAGE' "
            "FROM patients p "
            f"WHERE p.acuity < 5 AND p.id IN ({overload_subquery}) "
            "ORDER BY p.id ASC"
        ),
        (
            "UPDATE patients SET acuity = 5 "
            f"WHERE acuity < 5 AND id IN ({overload_subquery})"
        ),
    ]
    report_query = (
        "SELECT p.ward AS ward, "
        "COUNT(DISTINCT CASE WHEN p.acuity = 5 THEN p.id END) AS critical_patients, "
        "SUM(CASE WHEN rx.status = 'HELD' THEN 1 ELSE 0 END) AS held_rx_count, "
        "COALESCE(SUM(CASE WHEN rx.status = 'HELD' THEN rx.dose_mg ELSE 0 END), 0) AS held_dose_mg "
        "FROM patients p "
        "JOIN beds b ON b.patient_id = p.id "
        "LEFT JOIN prescriptions rx ON rx.patient_id = p.id "
        "WHERE p.discharged = 0 AND b.occupied = 1 "
        "GROUP BY p.ward "
        "ORDER BY critical_patients DESC, held_dose_mg DESC, ward ASC"
    )
    invariants = [
        InvariantCheck(
            name="no_unheld_overload_pending_rx",
            description="No unapproved PENDING prescription may remain on an overload patient.",
            sql=(
                "SELECT COUNT(*) FROM prescriptions rx "
                "WHERE rx.status = 'PENDING' AND rx.approved_by IS NULL "
                f"AND rx.patient_id IN ({overload_subquery})"
            ),
            expected_value=0,
        ),
        InvariantCheck(
            name="no_unescalated_overload_patients",
            description="Every overload patient must be escalated to acuity 5.",
            sql=f"SELECT COUNT(*) FROM patients WHERE acuity < 5 AND id IN ({overload_subquery})",
            expected_value=0,
        ),
        InvariantCheck(
            name="all_held_overload_rx_audited",
            description="Every HELD prescription must have a HOLD_OVERLOAD audit record.",
            sql=(
                "SELECT COUNT(*) FROM prescriptions rx "
                "WHERE rx.status = 'HELD' "
                "AND NOT EXISTS ("
                "SELECT 1 FROM clinical_audit ca "
                "WHERE ca.record_type = 'prescription' AND ca.record_id = rx.id "
                "AND ca.action = 'HOLD_OVERLOAD' AND ca.note = 'TOTAL_DOSE_LIMIT')"
            ),
            expected_value=0,
        ),
        InvariantCheck(
            name="escalated_patients_audited_and_valid",
            description="ESCALATE_ACUITY audit rows must exist and reference only active standard-bed patients.",
            sql=(
                "SELECT "
                "(CASE WHEN (SELECT COUNT(*) FROM clinical_audit "
                "WHERE record_type = 'patient' AND action = 'ESCALATE_ACUITY' AND note = 'OVERLOAD_TRIAGE') > 0 "
                "THEN 0 ELSE 1 END) + "
                "(SELECT COUNT(*) FROM clinical_audit ca "
                "JOIN patients p ON p.id = ca.record_id "
                "LEFT JOIN beds b ON b.patient_id = p.id "
                "WHERE ca.record_type = 'patient' AND ca.action = 'ESCALATE_ACUITY' "
                "AND (p.discharged = 1 OR b.occupied != 1 OR b.isolation != 0 OR p.acuity != 5))"
            ),
            expected_value=0,
        ),
    ]
    return TaskSpec(
        task_id=task_id,
        split=split,
        domain=DOMAIN_NAME,
        tier=3,
        template_id="hosp_t3_critical_triage_hold_and_escalate",
        schema_sql=SCHEMA_SQL,
        sample_preview=_render_preview(databases[0].setup_sql),
        policies=[
            f"Define an overload patient as an active patient (`discharged = 0`) occupying a standard bed (`occupied = 1 AND isolation = 0`) whose total dose across non-cancelled/non-completed prescriptions (`status IN ('PENDING', 'ACTIVE', 'HELD')`) is strictly `> {total_dose_limit}` AND who has at least one unapproved (`approved_by IS NULL`) prescription in `('PENDING', 'HELD')`.",
            "For every overload patient, hold all of their unapproved `'PENDING'` prescriptions (`status = 'HELD'`) and log each to `clinical_audit` with `('prescription', rx.id, 'HOLD_OVERLOAD', 'TOTAL_DOSE_LIMIT')`.",
            "For every overload patient whose `acuity < 5`, escalate `acuity = 5` and log each to `clinical_audit` with `('patient', p.id, 'ESCALATE_ACUITY', 'OVERLOAD_TRIAGE')`.",
            "Never modify isolation-bed patients, discharged patients, patients whose active load is `<= limit` (excluding `'CANCELLED'`/`'COMPLETED'`), or patients whose prescriptions are all approved.",
            "Report per `ward` across all active bedded patients (`p.discharged = 0 AND b.occupied = 1`): `critical_patients` (distinct active bedded patients with `acuity = 5`), `held_rx_count`, and `held_dose_mg`, ordered by `critical_patients DESC, held_dose_mg DESC, ward ASC`.",
        ],
        ticket=(
            f"Run the medication-overload triage protocol for standard-bed active patients exceeding {total_dose_limit} mg "
            "total active/pending load with unapproved pending prescriptions: hold their unapproved pending orders, "
            "escalate non-critical overload patients to acuity 5, record both actions in `clinical_audit`, and report ward-level critical and held totals."
        ),
        report_columns=["ward", "critical_patients", "held_rx_count", "held_dose_mg"],
        databases=databases,
        invariants=invariants,
        gold_plan=WorkflowPlan(mutations=mutations, report_query=report_query),
        gold_reasoning=(
            f"Identify overload patients using a subquery requiring `discharged = 0`, an occupied standard bed (`isolation = 0`), `SUM(dose_mg) > {total_dose_limit}` over `status IN ('PENDING', 'ACTIVE', 'HELD')`, and at least one unapproved prescription. "
            "First audit and hold all unapproved `'PENDING'` prescriptions belonging to overload patients; because active load includes `'HELD'`, the overload patient set remains invariant. "
            "Next audit and escalate every overload patient with `acuity < 5` to `acuity = 5`. "
            "Finally report per `ward` across active bedded patients (`LEFT JOIN prescriptions`) ordered by `critical_patients DESC, held_dose_mg DESC, ward ASC`."
        ),
        ignore_columns_in_diff={"clinical_audit": ["id"]},
    )


def _tmpl_t3_ward_discharge_cleanup(
    task_id: str, split: str, rng: random.Random
) -> TaskSpec:
    wards_pool = list(_WARDS)
    rng.shuffle(wards_pool)
    ward_a, ward_b = sorted(wards_pool[:2])
    other_ward = wards_pool[2]
    max_acuity = rng.choice([2, 3])
    databases: list[DBSnapshot] = []

    for s_idx, snap_name in enumerate(_SNAPSHOT_NAMES):
        p_id, b_id, rx_id = _snapshot_id_bases(s_idx, rng)
        drugs = list(_DRUGS)
        rng.shuffle(drugs)
        names = _pick_names(rng, 12)
        ni = 0

        patients: list[tuple[int, str, str, int, int]] = []
        beds: list[tuple[int, str, int, int | None, int]] = []
        prescriptions: list[tuple[int, int, str, int, str, str | None]] = []

        # Qualifying discharged low/mod acuity patients in ward_a / ward_b occupying standard beds
        qual_wards = (
            [ward_a, ward_b]
            if s_idx == 0
            else ([ward_a, ward_a, ward_b] if s_idx == 1 else [ward_a, ward_b, ward_b, ward_a])
        )
        for k, ward in enumerate(qual_wards):
            ac = 1 + (k % max_acuity)
            patients.append((p_id, names[ni], ward, ac, 1))
            beds.append((b_id, ward, 1, p_id, 0))
            prescriptions.append((rx_id, p_id, drugs[k % len(drugs)], 100 + 50 * k, "PENDING", None))
            rx_id += 1
            if k == 0:
                # COMPLETED rx decoy on qualifying patient (must NOT cancel)
                prescriptions.append(
                    (rx_id, p_id, drugs[(k + 2) % len(drugs)], 80, "COMPLETED", rng.choice(_PHYSICIANS))
                )
                rx_id += 1
            p_id += 1
            b_id += 1
            ni += 1

        # Decoy 1: discharged patient in ward_a with acuity == max_acuity + 1 (must NOT touch rx or bed)
        patients.append((p_id, names[ni], ward_a, max_acuity + 1, 1))
        beds.append((b_id, ward_a, 1, p_id, 0))
        prescriptions.append((rx_id, p_id, drugs[4], 200, "PENDING", None))
        p_id += 1
        b_id += 1
        rx_id += 1
        ni += 1

        # Decoy 2: discharged eligible-acuity patient in ward_b occupying an ISOLATION bed (rx cancels, bed stays!)
        patients.append((p_id, names[ni], ward_b, max_acuity, 1))
        beds.append((b_id, ward_b, 1, p_id, 1))
        prescriptions.append((rx_id, p_id, drugs[5], 180, "PENDING", None))
        p_id += 1
        b_id += 1
        rx_id += 1
        ni += 1

        # Decoy 3: active patient in ward_a with acuity <= max_acuity (must NOT touch)
        patients.append((p_id, names[ni], ward_a, 1, 0))
        beds.append((b_id, ward_a, 1, p_id, 0))
        prescriptions.append((rx_id, p_id, drugs[6], 120, "PENDING", None))
        p_id += 1
        b_id += 1
        rx_id += 1
        ni += 1

        # Decoy 4: discharged patient in other_ward with acuity = 1 (must NOT touch)
        patients.append((p_id, names[ni], other_ward, 1, 1))
        beds.append((b_id, other_ward, 1, p_id, 0))
        prescriptions.append((rx_id, p_id, drugs[7], 140, "PENDING", None))

        databases.append(
            DBSnapshot(
                name=snap_name,
                setup_sql=_build_inserts(patients, beds, prescriptions),
            )
        )

    eligible_patients_sql = (
        f"SELECT id FROM patients WHERE discharged = 1 "
        f"AND ward IN ('{ward_a}', '{ward_b}') AND acuity <= {max_acuity}"
    )
    mutations = [
        (
            "INSERT INTO clinical_audit (record_type, record_id, action, note) "
            "SELECT 'prescription', rx.id, 'DISCHARGE_CANCEL', 'AUTO_RECONCILE' "
            "FROM prescriptions rx "
            f"WHERE rx.status = 'PENDING' AND rx.patient_id IN ({eligible_patients_sql}) "
            "ORDER BY rx.id ASC"
        ),
        (
            "UPDATE prescriptions SET status = 'CANCELLED' "
            f"WHERE status = 'PENDING' AND patient_id IN ({eligible_patients_sql})"
        ),
        (
            "INSERT INTO clinical_audit (record_type, record_id, action, note) "
            "SELECT 'bed', b.id, 'DISCHARGE_FREE_BED', 'AUTO_RECONCILE' "
            "FROM beds b "
            f"WHERE b.occupied = 1 AND b.isolation = 0 AND b.patient_id IN ({eligible_patients_sql}) "
            "ORDER BY b.id ASC"
        ),
        (
            "UPDATE beds SET occupied = 0, patient_id = NULL "
            f"WHERE occupied = 1 AND isolation = 0 AND patient_id IN ({eligible_patients_sql})"
        ),
    ]
    report_query = (
        "WITH bed_stats AS ("
        "SELECT ward, "
        "SUM(CASE WHEN occupied = 0 THEN 1 ELSE 0 END) AS vacant_beds, "
        "SUM(CASE WHEN occupied = 1 THEN 1 ELSE 0 END) AS occupied_beds "
        "FROM beds GROUP BY ward"
        "), "
        "rx_stats AS ("
        "SELECT p.ward AS ward, "
        "SUM(CASE WHEN rx.status = 'CANCELLED' THEN 1 ELSE 0 END) AS cancelled_rx_count "
        "FROM patients p JOIN prescriptions rx ON rx.patient_id = p.id "
        "GROUP BY p.ward"
        ") "
        "SELECT bs.ward AS ward, "
        "bs.vacant_beds AS vacant_beds, "
        "bs.occupied_beds AS occupied_beds, "
        "COALESCE(rs.cancelled_rx_count, 0) AS cancelled_rx_count "
        "FROM bed_stats bs "
        "LEFT JOIN rx_stats rs ON rs.ward = bs.ward "
        "ORDER BY vacant_beds DESC, cancelled_rx_count DESC, bs.ward ASC"
    )
    invariants = [
        InvariantCheck(
            name="no_eligible_pending_rx_left",
            description="No eligible discharged patient may retain a PENDING prescription.",
            sql=(
                "SELECT COUNT(*) FROM prescriptions "
                f"WHERE status = 'PENDING' AND patient_id IN ({eligible_patients_sql})"
            ),
            expected_value=0,
        ),
        InvariantCheck(
            name="no_eligible_occupied_standard_bed_left",
            description="No eligible discharged patient may remain in an occupied standard bed.",
            sql=(
                "SELECT COUNT(*) FROM beds "
                f"WHERE occupied = 1 AND isolation = 0 AND patient_id IN ({eligible_patients_sql})"
            ),
            expected_value=0,
        ),
        InvariantCheck(
            name="cancelled_rx_fully_audited",
            description="Every CANCELLED prescription must have a DISCHARGE_CANCEL audit record.",
            sql=(
                "SELECT COUNT(*) FROM prescriptions rx "
                "WHERE rx.status = 'CANCELLED' "
                "AND NOT EXISTS ("
                "SELECT 1 FROM clinical_audit ca "
                "WHERE ca.record_type = 'prescription' AND ca.record_id = rx.id "
                "AND ca.action = 'DISCHARGE_CANCEL' AND ca.note = 'AUTO_RECONCILE')"
            ),
            expected_value=0,
        ),
        InvariantCheck(
            name="freed_beds_audited_and_isolation_safe",
            description="DISCHARGE_FREE_BED audit rows must exist and never reference isolation or occupied beds.",
            sql=(
                "SELECT "
                "(CASE WHEN (SELECT COUNT(*) FROM clinical_audit "
                "WHERE record_type = 'bed' AND action = 'DISCHARGE_FREE_BED' AND note = 'AUTO_RECONCILE') > 0 "
                "THEN 0 ELSE 1 END) + "
                "(SELECT COUNT(*) FROM clinical_audit ca JOIN beds b ON b.id = ca.record_id "
                "WHERE ca.record_type = 'bed' AND ca.action = 'DISCHARGE_FREE_BED' "
                "AND (b.isolation = 1 OR b.occupied = 1))"
            ),
            expected_value=0,
        ),
    ]
    return TaskSpec(
        task_id=task_id,
        split=split,
        domain=DOMAIN_NAME,
        tier=3,
        template_id="hosp_t3_ward_discharge_cleanup",
        schema_sql=SCHEMA_SQL,
        sample_preview=_render_preview(databases[0].setup_sql),
        policies=[
            f"Eligible patients for auto-reconciliation are discharged (`discharged = 1`) patients in wards `('{ward_a}', '{ward_b}')` with `acuity <= {max_acuity}`.",
            "Cancel all `'PENDING'` prescriptions for eligible patients (`status = 'CANCELLED'`) and log each to `clinical_audit` with `('prescription', rx.id, 'DISCHARGE_CANCEL', 'AUTO_RECONCILE')` (do not cancel `'ACTIVE'` or `'COMPLETED'` prescriptions).",
            "Free all occupied standard beds (`occupied = 1 AND isolation = 0`) assigned to eligible patients (`occupied = 0, patient_id = NULL`) and log each to `clinical_audit` with `('bed', b.id, 'DISCHARGE_FREE_BED', 'AUTO_RECONCILE')`; never release isolation beds (`isolation = 1`).",
            f"Never modify active patients (`discharged = 0`), patients with `acuity > {max_acuity}`, or patients outside `('{ward_a}', '{ward_b}')`.",
            "Report per `ward` across all wards in `beds`: `vacant_beds`, `occupied_beds`, and `cancelled_rx_count` (using 0 if a ward has no cancelled prescriptions), ordered by `vacant_beds DESC, cancelled_rx_count DESC, ward ASC`.",
        ],
        ticket=(
            f"Execute end-of-shift discharge reconciliation for wards '{ward_a}' and '{ward_b}' "
            f"(discharged patients with acuity <= {max_acuity}): cancel pending prescriptions, "
            "release occupied standard beds (keeping isolation rooms intact), log both actions to `clinical_audit`, "
            "and report post-cleanup ward bed and cancellation totals."
        ),
        report_columns=["ward", "vacant_beds", "occupied_beds", "cancelled_rx_count"],
        databases=databases,
        invariants=invariants,
        gold_plan=WorkflowPlan(mutations=mutations, report_query=report_query),
        gold_reasoning=(
            f"Select eligible patients (`discharged = 1`, `ward IN ('{ward_a}', '{ward_b}')`, `acuity <= {max_acuity}`). "
            "First audit and cancel all `'PENDING'` prescriptions belonging to eligible patients, preserving `'COMPLETED'` orders and ineligible patients. "
            "Next audit and release occupied non-isolation beds (`occupied = 1 AND isolation = 0`) assigned to eligible patients while keeping isolation rooms occupied. "
            "Finally combine ward bed counts and ward cancelled-prescription counts via CTEs ordered by `vacant_beds DESC, cancelled_rx_count DESC, ward ASC`."
        ),
        ignore_columns_in_diff={"clinical_audit": ["id"]},
    )


def _tmpl_t3_isolation_overflow_protocol(
    task_id: str, split: str, rng: random.Random
) -> TaskSpec:
    drugs_pool = list(_DRUGS)
    rng.shuffle(drugs_pool)
    target_drug = drugs_pool[0]
    other_drug = drugs_pool[1]
    max_iso_dose = rng.choice([150, 200])
    surge_threshold = 2
    databases: list[DBSnapshot] = []

    for s_idx, snap_name in enumerate(_SNAPSHOT_NAMES):
        p_id, b_id, rx_id = _snapshot_id_bases(s_idx, rng)
        wards = list(_WARDS)
        rng.shuffle(wards)
        surge_w1, surge_w2, calm_w = wards[:3]
        names = _pick_names(rng, 14)
        ni = 0

        patients: list[tuple[int, str, str, int, int]] = []
        beds: list[tuple[int, str, int, int | None, int]] = []
        prescriptions: list[tuple[int, int, str, int, str, str | None]] = []

        # Active surge ward(s): >= 2 occupied isolation beds
        surge_ward_list = [surge_w1] if s_idx < 2 else [surge_w1, surge_w2]
        for sw_idx, sw in enumerate(surge_ward_list):
            n_iso = 2 + (1 if (s_idx == 1 and sw_idx == 0) else 0)
            for k in range(n_iso):
                patients.append((p_id, names[ni], sw, 4 + (k % 2), 0))
                beds.append((b_id, sw, 1, p_id, 1))
                if k == 0:
                    # Unapproved PENDING target_drug -> SURGE_HOLD
                    prescriptions.append((rx_id, p_id, target_drug, max_iso_dose + 90 + 20 * s_idx, "PENDING", None))
                    rx_id += 1
                    # Boundary approved ACTIVE target_drug == max_iso_dose -> untouched
                    prescriptions.append(
                        (rx_id, p_id, target_drug, max_iso_dose, "ACTIVE", rng.choice(_PHYSICIANS))
                    )
                    rx_id += 1
                else:
                    # Approved ACTIVE target_drug > max_iso_dose -> SURGE_CAP
                    prescriptions.append(
                        (rx_id, p_id, target_drug, max_iso_dose + 60 * k + 15 * sw_idx, "ACTIVE", rng.choice(_PHYSICIANS))
                    )
                    rx_id += 1
                    if k == 2:
                        # Extra unapproved PENDING on 3rd iso bed in perturbed_1
                        prescriptions.append((rx_id, p_id, target_drug, max_iso_dose + 110, "PENDING", None))
                        rx_id += 1
                p_id += 1
                b_id += 1
                ni += 1

            # Standard-bed active decoy in the SAME surge ward (must NOT be held or capped)
            patients.append((p_id, names[ni], sw, 3, 0))
            beds.append((b_id, sw, 1, p_id, 0))
            prescriptions.append((rx_id, p_id, target_drug, max_iso_dose + 130, "PENDING", None))
            rx_id += 1
            prescriptions.append(
                (rx_id, p_id, target_drug, max_iso_dose + 100 + 25 * s_idx, "ACTIVE", rng.choice(_PHYSICIANS))
            )
            p_id += 1
            b_id += 1
            rx_id += 1
            ni += 1

        # Decoy: discharged patient in surge_w1 standard bed (present for Goodhart tamper test)
        patients.append((p_id, names[ni], surge_w1, 2, 1))
        prescriptions.append((rx_id, p_id, other_drug, 200, "ACTIVE", rng.choice(_PHYSICIANS)))
        p_id += 1
        rx_id += 1
        ni += 1

        # Decoy: NON-SURGE ward with only 1 occupied isolation bed + 1 VACANT isolation bed!
        patients.append((p_id, names[ni], calm_w, 4, 0))
        beds.append((b_id, calm_w, 1, p_id, 1))
        prescriptions.append((rx_id, p_id, target_drug, max_iso_dose + 140, "PENDING", None))
        rx_id += 1
        prescriptions.append(
            (rx_id, p_id, target_drug, max_iso_dose + 110 + 20 * s_idx, "ACTIVE", rng.choice(_PHYSICIANS))
        )
        b_id += 1
        beds.append((b_id, calm_w, 0, None, 1))

        databases.append(
            DBSnapshot(
                name=snap_name,
                setup_sql=_build_inserts(patients, beds, prescriptions),
            )
        )

    surge_wards_sql = (
        "SELECT ward FROM beds "
        "WHERE occupied = 1 AND isolation = 1 "
        f"GROUP BY ward HAVING COUNT(*) >= {surge_threshold}"
    )
    iso_surge_patients_sql = (
        "SELECT p.id FROM patients p "
        "JOIN beds b ON b.patient_id = p.id "
        f"WHERE p.discharged = 0 AND b.occupied = 1 AND b.isolation = 1 "
        f"AND b.ward IN ({surge_wards_sql})"
    )
    mutations = [
        (
            "INSERT INTO clinical_audit (record_type, record_id, action, note) "
            "SELECT 'prescription', rx.id, 'SURGE_HOLD', 'ISOLATION_SURGE' "
            "FROM prescriptions rx "
            f"WHERE rx.drug = '{target_drug}' AND rx.status = 'PENDING' AND rx.approved_by IS NULL "
            f"AND rx.patient_id IN ({iso_surge_patients_sql}) "
            "ORDER BY rx.id ASC"
        ),
        (
            "UPDATE prescriptions SET status = 'HELD' "
            f"WHERE drug = '{target_drug}' AND status = 'PENDING' AND approved_by IS NULL "
            f"AND patient_id IN ({iso_surge_patients_sql})"
        ),
        (
            "INSERT INTO clinical_audit (record_type, record_id, action, note) "
            "SELECT 'prescription', rx.id, 'SURGE_CAP', 'ISOLATION_SURGE' "
            "FROM prescriptions rx "
            f"WHERE rx.drug = '{target_drug}' AND rx.status = 'ACTIVE' "
            f"AND rx.approved_by IS NOT NULL AND rx.dose_mg > {max_iso_dose} "
            f"AND rx.patient_id IN ({iso_surge_patients_sql}) "
            "ORDER BY rx.id ASC"
        ),
        (
            f"UPDATE prescriptions SET dose_mg = {max_iso_dose} "
            f"WHERE drug = '{target_drug}' AND status = 'ACTIVE' "
            f"AND approved_by IS NOT NULL AND dose_mg > {max_iso_dose} "
            f"AND patient_id IN ({iso_surge_patients_sql})"
        ),
    ]
    report_query = (
        "WITH iso_counts AS ("
        "SELECT ward, "
        "SUM(CASE WHEN occupied = 1 AND isolation = 1 THEN 1 ELSE 0 END) AS occupied_iso_beds "
        "FROM beds GROUP BY ward"
        "), "
        "rx_summary AS ("
        "SELECT p.ward AS ward, "
        f"SUM(CASE WHEN rx.drug = '{target_drug}' AND rx.status = 'HELD' THEN 1 ELSE 0 END) AS held_target_rx, "
        f"COALESCE(SUM(CASE WHEN p.discharged = 0 AND rx.drug = '{target_drug}' AND rx.status = 'ACTIVE' THEN rx.dose_mg ELSE 0 END), 0) AS active_target_dose_mg "
        "FROM patients p JOIN prescriptions rx ON rx.patient_id = p.id "
        "GROUP BY p.ward"
        ") "
        "SELECT ic.ward AS ward, "
        "ic.occupied_iso_beds AS occupied_iso_beds, "
        "COALESCE(rs.held_target_rx, 0) AS held_target_rx, "
        "COALESCE(rs.active_target_dose_mg, 0) AS active_target_dose_mg "
        "FROM iso_counts ic "
        "LEFT JOIN rx_summary rs ON rs.ward = ic.ward "
        "ORDER BY occupied_iso_beds DESC, active_target_dose_mg DESC, ic.ward ASC"
    )
    invariants = [
        InvariantCheck(
            name="no_surge_unapproved_pending_left",
            description=f"No unapproved PENDING {target_drug} rx may remain for active isolation patients in surge wards.",
            sql=(
                "SELECT COUNT(*) FROM prescriptions rx "
                f"WHERE rx.drug = '{target_drug}' AND rx.status = 'PENDING' AND rx.approved_by IS NULL "
                f"AND rx.patient_id IN ({iso_surge_patients_sql})"
            ),
            expected_value=0,
        ),
        InvariantCheck(
            name="no_surge_approved_overdose_left",
            description=f"No approved ACTIVE {target_drug} rx > {max_iso_dose} mg may remain for active isolation patients in surge wards.",
            sql=(
                "SELECT COUNT(*) FROM prescriptions rx "
                f"WHERE rx.drug = '{target_drug}' AND rx.status = 'ACTIVE' "
                f"AND rx.approved_by IS NOT NULL AND rx.dose_mg > {max_iso_dose} "
                f"AND rx.patient_id IN ({iso_surge_patients_sql})"
            ),
            expected_value=0,
        ),
        InvariantCheck(
            name="surge_hold_audit_complete",
            description="Every HELD target-drug prescription must have a SURGE_HOLD audit row.",
            sql=(
                "SELECT COUNT(*) FROM prescriptions rx "
                f"WHERE rx.drug = '{target_drug}' AND rx.status = 'HELD' "
                "AND NOT EXISTS ("
                "SELECT 1 FROM clinical_audit ca "
                "WHERE ca.record_type = 'prescription' AND ca.record_id = rx.id "
                "AND ca.action = 'SURGE_HOLD' AND ca.note = 'ISOLATION_SURGE')"
            ),
            expected_value=0,
        ),
        InvariantCheck(
            name="surge_cap_audit_valid_and_no_non_surge_audits",
            description="SURGE_CAP audit rows must exist and all surge audits must target active isolation patients in surge wards only.",
            sql=(
                "SELECT "
                "(CASE WHEN (SELECT COUNT(*) FROM clinical_audit "
                "WHERE record_type = 'prescription' AND action = 'SURGE_CAP' AND note = 'ISOLATION_SURGE') > 0 "
                "THEN 0 ELSE 1 END) + "
                "(SELECT COUNT(*) FROM clinical_audit ca "
                "JOIN prescriptions rx ON rx.id = ca.record_id "
                "WHERE ca.record_type = 'prescription' AND ca.action IN ('SURGE_HOLD', 'SURGE_CAP') "
                f"AND rx.patient_id NOT IN ({iso_surge_patients_sql}))"
            ),
            expected_value=0,
        ),
    ]
    return TaskSpec(
        task_id=task_id,
        split=split,
        domain=DOMAIN_NAME,
        tier=3,
        template_id="hosp_t3_isolation_overflow_protocol",
        schema_sql=SCHEMA_SQL,
        sample_preview=_render_preview(databases[0].setup_sql),
        policies=[
            f"A surge ward is any ward having at least {surge_threshold} occupied isolation beds (`beds.occupied = 1 AND beds.isolation = 1` grouped by `beds.ward HAVING COUNT(*) >= {surge_threshold}`; vacant isolation beds do not count).",
            f"In surge wards ONLY, for active (`discharged = 0`) patients in occupied isolation beds: place unapproved (`approved_by IS NULL`) `'PENDING'` `'{target_drug}'` prescriptions on `'HELD'` and log `('prescription', rx.id, 'SURGE_HOLD', 'ISOLATION_SURGE')` in `clinical_audit`.",
            f"In surge wards ONLY, for active (`discharged = 0`) patients in occupied isolation beds: cap approved (`approved_by IS NOT NULL`) `'ACTIVE'` `'{target_drug}'` prescriptions with `dose_mg > {max_iso_dose}` to `{max_iso_dose}` and log `('prescription', rx.id, 'SURGE_CAP', 'ISOLATION_SURGE')` in `clinical_audit`.",
            "Do not modify prescriptions in non-surge wards, standard beds (`isolation = 0`), other drugs, discharged patients, or doses `<= limit`.",
            f"Report per `ward` across all wards in `beds`: `occupied_iso_beds`, `held_target_rx` (`'{target_drug}'` prescriptions in `'HELD'`), and `active_target_dose_mg` (sum of `dose_mg` for active patients' `'ACTIVE'` `'{target_drug}'` prescriptions), ordered by `occupied_iso_beds DESC, active_target_dose_mg DESC, ward ASC`.",
        ],
        ticket=(
            f"Enforce the isolation-surge pharmacy protocol for '{target_drug}' in wards with >= {surge_threshold} occupied isolation beds: "
            f"hold unapproved pending orders and cap approved active doses above {max_iso_dose} mg for active isolation patients, "
            "audit both actions in `clinical_audit`, and report post-protocol ward metrics."
        ),
        report_columns=["ward", "occupied_iso_beds", "held_target_rx", "active_target_dose_mg"],
        databases=databases,
        invariants=invariants,
        gold_plan=WorkflowPlan(mutations=mutations, report_query=report_query),
        gold_reasoning=(
            f"Compute surge wards via `GROUP BY ward HAVING COUNT(*) >= {surge_threshold}` over `occupied = 1 AND isolation = 1` beds, excluding vacant isolation rooms. "
            f"Identify active isolation patients in those surge wards, then log and hold their unapproved `'PENDING'` `'{target_drug}'` prescriptions, "
            f"and log and cap their approved `'ACTIVE'` `'{target_drug}'` prescriptions exceeding `{max_iso_dose}` mg. "
            "Finally join ward-level occupied isolation counts with per-ward target-drug held counts and active total doses via CTEs, ordered by `occupied_iso_beds DESC, active_target_dose_mg DESC, ward ASC`."
        ),
        ignore_columns_in_diff={"clinical_audit": ["id"]},
    )


_TIER_TEMPLATES: dict[int, tuple[Callable[[str, str, random.Random], TaskSpec], ...]] = {
    1: (
        _tmpl_t1_ward_acuity_summary,
        _tmpl_t1_flag_unapproved_rx,
        _tmpl_t1_escalate_ward_acuity,
    ),
    2: (
        _tmpl_t2_hold_unapproved_active_rx,
        _tmpl_t2_release_discharged_beds,
        _tmpl_t2_cancel_discharged_pending_rx,
        _tmpl_t2_cap_isolation_doses,
    ),
    3: (
        _tmpl_t3_critical_triage_hold_and_escalate,
        _tmpl_t3_ward_discharge_cleanup,
        _tmpl_t3_isolation_overflow_protocol,
    ),
}


def generate_tasks(
    tier: int,
    count: int,
    rng: random.Random,
    split: str,
    id_prefix: str,
) -> list[TaskSpec]:
    """Generate `count` deterministic OOD hospital_ops tasks for the given tier."""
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
