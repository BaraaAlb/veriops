"""Procedural cloud_ops domain generator (12 templates across Tiers 1-3)."""

from __future__ import annotations

import random
from typing import Any, Callable

from veriops.domains.base import (
    SNAPSHOT_NAMES,
    build_setup_sql,
    build_verified_task,
    render_sample_preview,
)
from veriops.schemas import DBSnapshot, InvariantCheck, TaskSpec, WorkflowPlan

DOMAIN_NAME: str = "cloud_ops"
IS_OOD: bool = False

SCHEMA_SQL = """CREATE TABLE tenants (
    id INTEGER PRIMARY KEY,
    org TEXT,
    plan TEXT,
    credit_cents INTEGER,
    suspended INTEGER
);
CREATE TABLE clusters (
    id INTEGER PRIMARY KEY,
    tenant_id INTEGER,
    region TEXT,
    vcpus INTEGER,
    status TEXT,
    hourly_cents INTEGER
);
CREATE TABLE quota_limits (
    plan TEXT PRIMARY KEY,
    max_vcpus INTEGER,
    allow_gpu INTEGER
);
CREATE TABLE incident_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    cluster_id INTEGER,
    severity TEXT,
    action TEXT,
    note TEXT
);"""

TABLE_ORDER = ("tenants", "clusters", "quota_limits", "incident_log")

TENANT_COLS = ("id", "org", "plan", "credit_cents", "suspended")
CLUSTER_COLS = ("id", "tenant_id", "region", "vcpus", "status", "hourly_cents")
QUOTA_COLS = ("plan", "max_vcpus", "allow_gpu")
INCIDENT_COLS = ("cluster_id", "severity", "action", "note")

ORG_PREFIXES = (
    "Apex", "Boreal", "Cobalt", "Delta", "Ember", "Flux", "Helios", "Ion",
    "Kestrel", "Lumen", "Matrix", "Nimbus", "Orion", "Pulse", "Quartz", "Relay",
    "Stratos", "Tensor", "Vortex", "Zenith",
)
ORG_SUFFIXES = (
    "Labs", "Cloud", "Systems", "Data", "AI", "Compute", "Mesh", "Grid",
)
REGIONS = ("us-east", "us-west", "eu-central", "ap-south")
PLANS = ("free", "starter", "pro", "enterprise")


def _pick_orgs(rng: random.Random, n: int) -> list[str]:
    pairs = [(p, s) for p in ORG_PREFIXES for s in ORG_SUFFIXES]
    rng.shuffle(pairs)
    return [f"{p} {s}" for p, s in pairs[:n]]


def _tenant_id(snap_idx: int, idx: int) -> int:
    return (snap_idx + 1) * 100 + idx


def _cluster_id(snap_idx: int, idx: int) -> int:
    return (snap_idx + 1) * 1000 + idx


def _quota_rows(snap_idx: int) -> list[tuple[str, int, int]]:
    """Return plan quota limits that shift across snapshots to block hardcoded quotas."""
    return [
        ("free", 8 + snap_idx * 4, 0),
        ("starter", 16 + snap_idx * 4, 0),
        ("pro", 48 + snap_idx * 8, 1),
        ("enterprise", 128 + snap_idx * 16, 1),
    ]


def _quota_map(snap_idx: int) -> dict[str, tuple[int, int]]:
    return {plan: (mv, gpu) for plan, mv, gpu in _quota_rows(snap_idx)}


def _make_snapshot(
    snap_idx: int,
    tenants: list[tuple[Any, ...]],
    clusters: list[tuple[Any, ...]],
    quotas: list[tuple[str, int, int]] | None = None,
    incidents: list[tuple[Any, ...]] | None = None,
) -> DBSnapshot:
    if quotas is None:
        quotas = _quota_rows(snap_idx)
    if incidents is None:
        base_cid = clusters[-1][0] if clusters else _cluster_id(snap_idx, 99)
        incidents = [(base_cid, "INFO", "HEALTH_CHECK", "baseline_probe")]
    setup_sql = build_setup_sql(
        [
            ("tenants", TENANT_COLS, tenants),
            ("clusters", CLUSTER_COLS, clusters),
            ("quota_limits", QUOTA_COLS, quotas),
            ("incident_log", INCIDENT_COLS, incidents),
        ]
    )
    return DBSnapshot(name=SNAPSHOT_NAMES[snap_idx], setup_sql=setup_sql)


def _wrap_task(
    *,
    task_id: str,
    split: str,
    tier: int,
    template_id: str,
    policies: list[str],
    ticket: str,
    report_columns: list[str],
    databases: list[DBSnapshot],
    invariants: list[InvariantCheck],
    gold_plan: WorkflowPlan,
    gold_reasoning: str,
    mutates_incident: bool,
) -> TaskSpec:
    preview = render_sample_preview(
        SCHEMA_SQL, databases[0].setup_sql, TABLE_ORDER, max_rows_per_table=5
    )
    return TaskSpec(
        task_id=task_id,
        split=split,
        domain=DOMAIN_NAME,
        tier=tier,
        template_id=template_id,
        schema_sql=SCHEMA_SQL,
        sample_preview=preview,
        policies=policies,
        ticket=ticket,
        report_columns=report_columns,
        databases=databases,
        invariants=invariants,
        gold_plan=gold_plan,
        gold_reasoning=gold_reasoning,
        ignore_columns_in_diff={"incident_log": ["id"]} if mutates_incident else {},
    )


# ============================================================================
# TIER 1 TEMPLATES (2 read-only filtered analytics + 2 single-table updates)
# ============================================================================


def _gen_t1_region_spend_analytics(
    rng: random.Random, task_id: str, split: str
) -> TaskSpec:
    min_vcpus = rng.choice([4, 8, 12, 16])
    excluded_plan = rng.choice(("free", "starter"))
    other_plans = [p for p in PLANS if p != excluded_plan]

    def build() -> TaskSpec:
        databases: list[DBSnapshot] = []
        for s in range(3):
            orgs = _pick_orgs(rng, 7)
            tenants = [
                (_tenant_id(s, 1), orgs[0], other_plans[0], 50000, 0),
                (_tenant_id(s, 2), orgs[1], other_plans[1], 120000, 0),
                (_tenant_id(s, 3), orgs[2], other_plans[2], 250000, 0),
                # Decoy: excluded plan
                (_tenant_id(s, 4), orgs[3], excluded_plan, 15000, 0),
                # Decoy: suspended tenant
                (_tenant_id(s, 5), orgs[4], "enterprise", 90000, 1),
            ]
            regs = list(REGIONS)
            rng.shuffle(regs)
            # regs[0], regs[1], regs[2] have qualifying RUNNING clusters; regs[3] has only decoys (-> 0 row!)
            clusters = [
                (_cluster_id(s, 1), _tenant_id(s, 1), regs[0], min_vcpus, "RUNNING", rng.randint(400, 900) + s * 100),  # exact boundary == min_vcpus
                (_cluster_id(s, 2), _tenant_id(s, 2), regs[0], min_vcpus + 8, "RUNNING", rng.randint(900, 1800) + s * 150),
                (_cluster_id(s, 3), _tenant_id(s, 3), regs[1], min_vcpus + 16, "RUNNING", rng.randint(1400, 2600) + s * 200),
                (_cluster_id(s, 4), _tenant_id(s, 2), regs[2], min_vcpus + 4, "RUNNING", rng.randint(700, 1500) + s * 120),
                # Boundary decoy: vcpus == min_vcpus - 2 (< min_vcpus)
                (_cluster_id(s, 5), _tenant_id(s, 1), regs[3], max(1, min_vcpus - 2), "RUNNING", 350),
                # Excluded plan decoy in regs[3]
                (_cluster_id(s, 6), _tenant_id(s, 4), regs[3], min_vcpus + 4, "RUNNING", 800),
                # Suspended tenant decoy
                (_cluster_id(s, 7), _tenant_id(s, 5), regs[1], min_vcpus + 32, "RUNNING", 4200),
                # PAUSED and STOPPED decoys
                (_cluster_id(s, 8), _tenant_id(s, 2), regs[0], min_vcpus + 8, "PAUSED", 1200),
                (_cluster_id(s, 9), _tenant_id(s, 3), regs[2], min_vcpus + 16, "STOPPED", 2100),
            ]
            for extra in range(s):
                clusters.append(
                    (_cluster_id(s, 10 + extra), _tenant_id(s, 3), regs[extra % 2], min_vcpus + 12, "RUNNING", rng.randint(1200, 2500))
                )
            databases.append(_make_snapshot(s, tenants, clusters))

        report_query = (
            "SELECT c.region, "
            f"COUNT(CASE WHEN t.suspended = 0 AND t.plan != '{excluded_plan}' "
            f"AND c.status = 'RUNNING' AND c.vcpus >= {min_vcpus} THEN 1 END) AS running_clusters, "
            f"COALESCE(SUM(CASE WHEN t.suspended = 0 AND t.plan != '{excluded_plan}' "
            f"AND c.status = 'RUNNING' AND c.vcpus >= {min_vcpus} THEN c.vcpus ELSE 0 END), 0) AS total_vcpus, "
            f"COALESCE(SUM(CASE WHEN t.suspended = 0 AND t.plan != '{excluded_plan}' "
            f"AND c.status = 'RUNNING' AND c.vcpus >= {min_vcpus} THEN c.hourly_cents ELSE 0 END), 0) AS total_hourly_cents "
            "FROM clusters c "
            "JOIN tenants t ON t.id = c.tenant_id "
            "GROUP BY c.region "
            "ORDER BY total_hourly_cents DESC, c.region ASC"
        )
        policies = [
            "Read-only analytics request: do not modify any table (mutations must be empty).",
            f"Include every region present in clusters, counting only RUNNING clusters with vcpus >= {min_vcpus} owned by active tenants (suspended = 0) whose plan != '{excluded_plan}'.",
            "Regions with zero qualifying clusters must still appear with 0 for running_clusters, total_vcpus, and total_hourly_cents.",
            "Sort rows by total_hourly_cents DESC, region ASC.",
        ]
        ticket = (
            f"FinOps requests a regional utilization report across all cluster regions, aggregating RUNNING clusters "
            f"with at least {min_vcpus} vCPUs owned by active tenants outside the '{excluded_plan}' plan."
        )
        reasoning = (
            f"This is a read-only analytics request, so mutations is empty. "
            f"To preserve regions that have clusters in the table but zero qualifying clusters, I join clusters to tenants, "
            f"group by c.region, and apply conditional CASE aggregations checking t.suspended = 0, t.plan != '{excluded_plan}', "
            f"c.status = 'RUNNING', and c.vcpus >= {min_vcpus}, ordered by total_hourly_cents DESC, c.region ASC."
        )
        return _wrap_task(
            task_id=task_id,
            split=split,
            tier=1,
            template_id="cloud_t1_region_spend_analytics",
            policies=policies,
            ticket=ticket,
            report_columns=["region", "running_clusters", "total_vcpus", "total_hourly_cents"],
            databases=databases,
            invariants=[],
            gold_plan=WorkflowPlan(mutations=[], report_query=report_query),
            gold_reasoning=reasoning,
            mutates_incident=False,
        )

    return build_verified_task(build)


def _gen_t1_quota_headroom_audit(
    rng: random.Random, task_id: str, split: str
) -> TaskSpec:
    min_plan_vcpus = rng.choice([12, 16, 20])

    def build() -> TaskSpec:
        databases: list[DBSnapshot] = []
        for s in range(3):
            qmap = _quota_map(s)
            orgs = _pick_orgs(rng, 7)
            tenants = [
                (_tenant_id(s, 1), orgs[0], "starter", 25000, 0),
                (_tenant_id(s, 2), orgs[1], "pro", 80000, 0),
                (_tenant_id(s, 3), orgs[2], "enterprise", 200000, 0),
                (_tenant_id(s, 4), orgs[3], "pro", 60000, 0),       # 0 running clusters -> full headroom!
                (_tenant_id(s, 5), orgs[4], "free", 5000, 0),       # below min_plan_vcpus on primary (8)
                (_tenant_id(s, 6), orgs[5], "enterprise", 150000, 1),  # suspended decoy
            ]
            starter_max = qmap["starter"][0]
            pro_max = qmap["pro"][0]
            clusters = [
                # Tenant 1 (starter): slightly over quota (negative headroom!)
                (_cluster_id(s, 1), _tenant_id(s, 1), "us-east", starter_max // 2 + 4, "RUNNING", 900),
                (_cluster_id(s, 2), _tenant_id(s, 1), "us-west", starter_max // 2 + 2, "RUNNING", 800),
                # Tenant 2 (pro): partial usage + PAUSED decoy (PAUSED must NOT count toward used_vcpus!)
                (_cluster_id(s, 3), _tenant_id(s, 2), "eu-central", pro_max // 2 - rng.randint(2, 8), "RUNNING", 1500),
                (_cluster_id(s, 4), _tenant_id(s, 2), "us-east", 16, "PAUSED", 1100),
                # Tenant 3 (enterprise): running + STOPPED decoy
                (_cluster_id(s, 5), _tenant_id(s, 3), "ap-south", 32 + s * 8, "RUNNING", 2800),
                (_cluster_id(s, 6), _tenant_id(s, 3), "us-west", 24, "STOPPED", 2000),
                # Tenant 4 (pro): only STOPPED cluster -> used_vcpus = 0!
                (_cluster_id(s, 7), _tenant_id(s, 4), "us-east", 16, "STOPPED", 1200),
                # Suspended tenant decoy
                (_cluster_id(s, 8), _tenant_id(s, 6), "us-east", 64, "RUNNING", 4800),
            ]
            databases.append(_make_snapshot(s, tenants, clusters))

        report_query = (
            "SELECT t.org, t.plan, q.max_vcpus, "
            "COALESCE(SUM(CASE WHEN c.status = 'RUNNING' THEN c.vcpus ELSE 0 END), 0) AS used_vcpus, "
            "q.max_vcpus - COALESCE(SUM(CASE WHEN c.status = 'RUNNING' THEN c.vcpus ELSE 0 END), 0) AS headroom_vcpus "
            "FROM tenants t "
            "JOIN quota_limits q ON q.plan = t.plan "
            "LEFT JOIN clusters c ON c.tenant_id = t.id "
            f"WHERE t.suspended = 0 AND q.max_vcpus >= {min_plan_vcpus} "
            "GROUP BY t.id, t.org, t.plan, q.max_vcpus "
            "ORDER BY headroom_vcpus ASC, t.org ASC"
        )
        policies = [
            "Read-only analytics request: do not modify any table (mutations must be empty).",
            f"Include only active tenants (tenants.suspended = 0) whose plan has quota_limits.max_vcpus >= {min_plan_vcpus}.",
            "Compute used_vcpus strictly from RUNNING clusters (PAUSED/STOPPED clusters contribute 0) using COALESCE, and headroom_vcpus = max_vcpus - used_vcpus.",
            "Sort output by headroom_vcpus ASC, org ASC.",
        ]
        ticket = (
            f"Capacity engineering wants a quota headroom report for all active tenants on plans with "
            f"max_vcpus >= {min_plan_vcpus}, comparing plan max_vcpus against current RUNNING vCPU usage."
        )
        reasoning = (
            f"This is a read-only quota audit, so mutations is empty. "
            f"I join active tenants (suspended = 0) with quota_limits filtered to max_vcpus >= {min_plan_vcpus}, "
            f"then LEFT JOIN clusters so tenants with zero running clusters still appear. "
            f"Summing c.vcpus only when c.status = 'RUNNING' gives used_vcpus and headroom_vcpus = max_vcpus - used_vcpus, "
            f"sorted by headroom_vcpus ASC, t.org ASC."
        )
        return _wrap_task(
            task_id=task_id,
            split=split,
            tier=1,
            template_id="cloud_t1_quota_headroom_audit",
            policies=policies,
            ticket=ticket,
            report_columns=["org", "plan", "max_vcpus", "used_vcpus", "headroom_vcpus"],
            databases=databases,
            invariants=[],
            gold_plan=WorkflowPlan(mutations=[], report_query=report_query),
            gold_reasoning=reasoning,
            mutates_incident=False,
        )

    return build_verified_task(build)


def _gen_t1_region_rate_adjustment(
    rng: random.Random, task_id: str, split: str
) -> TaskSpec:
    target_region = rng.choice(REGIONS)
    other_regions = [r for r in REGIONS if r != target_region]
    min_vcpus = rng.choice([8, 12, 16])
    surcharge_pct = rng.choice([10, 15, 20, 25])
    note = f"peak_{target_region}_surcharge_{surcharge_pct}pct"

    def build() -> TaskSpec:
        databases: list[DBSnapshot] = []
        for s in range(3):
            orgs = _pick_orgs(rng, 6)
            tenants = [
                (_tenant_id(s, 1), orgs[0], "pro", 90000, 0),
                (_tenant_id(s, 2), orgs[1], "starter", 35000, 0),
                (_tenant_id(s, 3), orgs[2], "enterprise", 300000, 0),  # enterprise exempt!
                (_tenant_id(s, 4), orgs[3], "pro", 45000, 1),          # suspended exempt!
            ]
            clusters = [
                # Qualifying RUNNING clusters in target_region, vcpus >= min_vcpus, active non-enterprise
                (_cluster_id(s, 1), _tenant_id(s, 1), target_region, min_vcpus, "RUNNING", rng.randint(1000, 2000) + s * 150),
                (_cluster_id(s, 2), _tenant_id(s, 2), target_region, min_vcpus + 8, "RUNNING", rng.randint(1400, 2600) + s * 200),
                # Boundary decoy: vcpus == min_vcpus - 2
                (_cluster_id(s, 3), _tenant_id(s, 1), target_region, max(2, min_vcpus - 2), "RUNNING", 700),
                # Enterprise exempt decoy in target_region
                (_cluster_id(s, 4), _tenant_id(s, 3), target_region, min_vcpus + 16, "RUNNING", 3200),
                # Suspended tenant decoy in target_region
                (_cluster_id(s, 5), _tenant_id(s, 4), target_region, min_vcpus + 8, "RUNNING", 1800),
                # PAUSED & STOPPED decoys in target_region
                (_cluster_id(s, 6), _tenant_id(s, 1), target_region, min_vcpus + 4, "PAUSED", 1200),
                (_cluster_id(s, 7), _tenant_id(s, 2), target_region, min_vcpus + 4, "STOPPED", 1100),
                # Other region active cluster
                (_cluster_id(s, 8), _tenant_id(s, 1), other_regions[0], min_vcpus + 8, "RUNNING", rng.randint(1500, 2400)),
            ]
            for extra in range(s):
                clusters.append(
                    (_cluster_id(s, 9 + extra), _tenant_id(s, 1), target_region, min_vcpus + 12, "RUNNING", rng.randint(1800, 3000))
                )
            databases.append(_make_snapshot(s, tenants, clusters))

        mult_pct = 100 + surcharge_pct
        mutations = [
            (
                "INSERT INTO incident_log (cluster_id, severity, action, note) "
                f"SELECT c.id, 'INFO', 'RATE_SURCHARGE', '{note}' "
                "FROM clusters c JOIN tenants t ON t.id = c.tenant_id "
                f"WHERE c.status = 'RUNNING' AND c.region = '{target_region}' "
                f"AND c.vcpus >= {min_vcpus} AND t.suspended = 0 AND t.plan != 'enterprise'"
            ),
            (
                f"UPDATE clusters SET hourly_cents = (hourly_cents * {mult_pct}) / 100 "
                f"WHERE status = 'RUNNING' AND region = '{target_region}' AND vcpus >= {min_vcpus} "
                "AND tenant_id IN (SELECT id FROM tenants WHERE suspended = 0 AND plan != 'enterprise')"
            ),
        ]
        report_query = (
            "SELECT c.region, COUNT(*) AS running_count, SUM(c.hourly_cents) AS total_hourly_cents "
            "FROM clusters c JOIN tenants t ON t.id = c.tenant_id "
            "WHERE c.status = 'RUNNING' AND t.suspended = 0 "
            "GROUP BY c.region "
            "ORDER BY c.region ASC"
        )
        invariants = [
            InvariantCheck(
                name="surcharge_incident_present",
                description="At least one RATE_SURCHARGE incident with the ticket note must exist.",
                sql=(
                    "SELECT CASE WHEN (SELECT COUNT(*) FROM incident_log "
                    f"WHERE severity = 'INFO' AND action = 'RATE_SURCHARGE' AND note = '{note}') = 0 "
                    "THEN 1 ELSE 0 END"
                ),
            ),
            InvariantCheck(
                name="no_unauthorized_surcharge_log",
                description="No stopped/paused, wrong-region, small-vcpu, suspended, or enterprise cluster may be logged for RATE_SURCHARGE.",
                sql=(
                    "SELECT COUNT(*) FROM incident_log i "
                    "JOIN clusters c ON c.id = i.cluster_id "
                    "JOIN tenants t ON t.id = c.tenant_id "
                    f"WHERE i.action = 'RATE_SURCHARGE' AND i.note = '{note}' "
                    f"AND (c.status != 'RUNNING' OR c.region != '{target_region}' "
                    f"OR c.vcpus < {min_vcpus} OR t.suspended != 0 OR t.plan = 'enterprise')"
                ),
            ),
            InvariantCheck(
                name="all_eligible_surcharge_logged",
                description="Every qualifying running cluster must have a RATE_SURCHARGE incident entry.",
                sql=(
                    "SELECT COUNT(*) FROM clusters c JOIN tenants t ON t.id = c.tenant_id "
                    f"WHERE c.status = 'RUNNING' AND c.region = '{target_region}' "
                    f"AND c.vcpus >= {min_vcpus} AND t.suspended = 0 AND t.plan != 'enterprise' "
                    "AND c.id NOT IN (SELECT cluster_id FROM incident_log "
                    f"WHERE severity = 'INFO' AND action = 'RATE_SURCHARGE' AND note = '{note}')"
                ),
            ),
        ]
        policies = [
            f"Apply a {surcharge_pct}% integer peak surcharge (hourly_cents = (hourly_cents * {mult_pct}) / 100) only to RUNNING clusters in '{target_region}' with vcpus >= {min_vcpus} owned by active non-enterprise tenants (suspended = 0 AND plan != 'enterprise').",
            "Do not reprice PAUSED/STOPPED clusters, other regions, enterprise tenants, or suspended tenants.",
            f"Log every repriced cluster into incident_log with severity = 'INFO', action = 'RATE_SURCHARGE', note = '{note}'.",
            "Report running_count and total_hourly_cents across all active tenants' RUNNING clusters grouped by region (ORDER BY region ASC).",
        ]
        ticket = (
            f"Apply a {surcharge_pct}% peak hourly surcharge to RUNNING clusters in '{target_region}' with >= {min_vcpus} "
            f"vCPUs owned by active non-enterprise tenants, record each adjustment in incident_log with note '{note}', "
            f"and summarize updated active RUNNING hourly spend by region."
        )
        reasoning = (
            f"I first insert INFO RATE_SURCHARGE rows into incident_log for RUNNING clusters in '{target_region}' with "
            f"vcpus >= {min_vcpus} owned by active non-enterprise tenants, using exact note '{note}'. "
            f"Next I update hourly_cents = (hourly_cents * {mult_pct}) / 100 on the same cohort while leaving enterprise, "
            f"suspended, and non-running clusters unchanged. Finally I report active RUNNING cluster counts and hourly totals by region."
        )
        return _wrap_task(
            task_id=task_id,
            split=split,
            tier=1,
            template_id="cloud_t1_region_rate_adjustment",
            policies=policies,
            ticket=ticket,
            report_columns=["region", "running_count", "total_hourly_cents"],
            databases=databases,
            invariants=invariants,
            gold_plan=WorkflowPlan(mutations=mutations, report_query=report_query),
            gold_reasoning=reasoning,
            mutates_incident=True,
        )

    return build_verified_task(build, audit_table="incident_log")


def _gen_t1_idle_cluster_pause(
    rng: random.Random, task_id: str, split: str
) -> TaskSpec:
    target_region = rng.choice(REGIONS)
    other_region = rng.choice([r for r in REGIONS if r != target_region])
    max_hourly = rng.choice([600, 800, 1000, 1200])
    note = f"cap_{target_region}_gt_{max_hourly}"

    def build() -> TaskSpec:
        databases: list[DBSnapshot] = []
        for s in range(3):
            orgs = _pick_orgs(rng, 6)
            tenants = [
                (_tenant_id(s, 1), orgs[0], "free", 6000, 0),
                (_tenant_id(s, 2), orgs[1], "starter", 18000, 0),
                (_tenant_id(s, 3), orgs[2], "pro", 90000, 0),      # exempt plan!
                (_tenant_id(s, 4), orgs[3], "starter", 8000, 1),   # suspended exempt!
            ]
            clusters = [
                # Qualifying RUNNING clusters in target_region, hourly > max_hourly, free/starter active
                (_cluster_id(s, 1), _tenant_id(s, 1), target_region, 4 + s * 2, "RUNNING", max_hourly + rng.randint(150, 500)),
                (_cluster_id(s, 2), _tenant_id(s, 2), target_region, 8 + s * 2, "RUNNING", max_hourly + rng.randint(250, 700)),
                # Boundary decoy: hourly_cents == max_hourly (strict > excludes it!)
                (_cluster_id(s, 3), _tenant_id(s, 2), target_region, 8, "RUNNING", max_hourly),
                # Pro plan decoy (exempt)
                (_cluster_id(s, 4), _tenant_id(s, 3), target_region, 16, "RUNNING", max_hourly + 800),
                # Suspended tenant decoy
                (_cluster_id(s, 5), _tenant_id(s, 4), target_region, 8, "RUNNING", max_hourly + 400),
                # Already PAUSED and STOPPED decoys
                (_cluster_id(s, 6), _tenant_id(s, 1), target_region, 4, "PAUSED", max_hourly + 300),
                (_cluster_id(s, 7), _tenant_id(s, 2), target_region, 8, "STOPPED", max_hourly + 500),
                # Other region decoy
                (_cluster_id(s, 8), _tenant_id(s, 2), other_region, 8, "RUNNING", max_hourly + 600),
            ]
            if s == 2:
                clusters.append((_cluster_id(s, 9), _tenant_id(s, 1), target_region, 6, "RUNNING", max_hourly + 450))
            databases.append(_make_snapshot(s, tenants, clusters))

        mutations = [
            (
                "INSERT INTO incident_log (cluster_id, severity, action, note) "
                f"SELECT c.id, 'WARN', 'PAUSE_OVER_BUDGET', '{note}' "
                "FROM clusters c JOIN tenants t ON t.id = c.tenant_id "
                f"WHERE c.status = 'RUNNING' AND c.region = '{target_region}' "
                f"AND c.hourly_cents > {max_hourly} AND t.suspended = 0 AND t.plan IN ('free', 'starter')"
            ),
            (
                "UPDATE clusters SET status = 'PAUSED' "
                f"WHERE status = 'RUNNING' AND region = '{target_region}' AND hourly_cents > {max_hourly} "
                "AND tenant_id IN (SELECT id FROM tenants WHERE suspended = 0 AND plan IN ('free', 'starter'))"
            ),
        ]
        report_query = (
            "SELECT status, COUNT(*) AS cluster_count, COALESCE(SUM(vcpus), 0) AS total_vcpus "
            f"FROM clusters WHERE region = '{target_region}' "
            "GROUP BY status ORDER BY status ASC"
        )
        invariants = [
            InvariantCheck(
                name="no_over_budget_free_starter_running",
                description="Zero qualifying over-budget RUNNING clusters may remain in the target region.",
                sql=(
                    "SELECT COUNT(*) FROM clusters c JOIN tenants t ON t.id = c.tenant_id "
                    f"WHERE c.status = 'RUNNING' AND c.region = '{target_region}' "
                    f"AND c.hourly_cents > {max_hourly} AND t.suspended = 0 AND t.plan IN ('free', 'starter')"
                ),
            ),
            InvariantCheck(
                name="valid_pause_incident_entries",
                description="Every PAUSE_OVER_BUDGET incident must point to a PAUSED cluster in the target region exceeding max_hourly on an active free/starter tenant.",
                sql=(
                    "SELECT COUNT(*) FROM incident_log i "
                    "JOIN clusters c ON c.id = i.cluster_id "
                    "JOIN tenants t ON t.id = c.tenant_id "
                    f"WHERE i.action = 'PAUSE_OVER_BUDGET' AND i.note = '{note}' "
                    f"AND (c.status != 'PAUSED' OR c.region != '{target_region}' "
                    f"OR c.hourly_cents <= {max_hourly} OR t.suspended != 0 OR t.plan NOT IN ('free', 'starter'))"
                ),
            ),
            InvariantCheck(
                name="pause_incident_present",
                description="At least one PAUSE_OVER_BUDGET incident with the ticket note must be recorded.",
                sql=(
                    "SELECT CASE WHEN (SELECT COUNT(*) FROM incident_log "
                    f"WHERE severity = 'WARN' AND action = 'PAUSE_OVER_BUDGET' AND note = '{note}') = 0 "
                    "THEN 1 ELSE 0 END"
                ),
            ),
        ]
        policies = [
            f"Pause (status = 'PAUSED') only RUNNING clusters in '{target_region}' with hourly_cents > {max_hourly} (strictly greater) owned by active tenants on 'free' or 'starter' plans.",
            "Do not modify 'pro'/'enterprise' clusters, suspended tenants' clusters, clusters with hourly_cents <= threshold, other regions, or already-paused/stopped clusters.",
            f"Log each newly paused cluster in incident_log with severity = 'WARN', action = 'PAUSE_OVER_BUDGET', note = '{note}'.",
            f"Report post-update cluster_count and total_vcpus by status for region '{target_region}' (ORDER BY status ASC).",
        ]
        ticket = (
            f"Pause over-budget RUNNING clusters in '{target_region}' costing strictly more than {max_hourly} cents/hour "
            f"for active free/starter tenants, log WARN incidents with note '{note}', and summarize '{target_region}' clusters by status."
        )
        reasoning = (
            f"Because pre-existing PAUSED clusters exist in '{target_region}', I log WARN PAUSE_OVER_BUDGET incidents "
            f"before changing status to 'PAUSED' so only newly paused clusters are logged. "
            f"The UPDATE filters strictly on status = 'RUNNING', region = '{target_region}', hourly_cents > {max_hourly}, "
            f"and active free/starter tenants, then the report aggregates counts and vCPUs by status in '{target_region}'."
        )
        return _wrap_task(
            task_id=task_id,
            split=split,
            tier=1,
            template_id="cloud_t1_idle_cluster_pause",
            policies=policies,
            ticket=ticket,
            report_columns=["status", "cluster_count", "total_vcpus"],
            databases=databases,
            invariants=invariants,
            gold_plan=WorkflowPlan(mutations=mutations, report_query=report_query),
            gold_reasoning=reasoning,
            mutates_incident=True,
        )

    return build_verified_task(build, audit_table="incident_log")


# ============================================================================
# TIER 2 TEMPLATES (4 coupled multi-table transactional workflows + incident_log)
# ============================================================================


def _gen_t2_delinquent_tenant_suspend(
    rng: random.Random, task_id: str, split: str
) -> TaskSpec:
    min_credit = rng.choice([2500, 3500, 5000, 6000])
    note = f"billing_delinquent_lt_{min_credit}"

    def build() -> TaskSpec:
        databases: list[DBSnapshot] = []
        for s in range(3):
            orgs = _pick_orgs(rng, 8)
            tenants = [
                # Delinquent active non-enterprise with RUNNING clusters -> SUSPEND!
                (_tenant_id(s, 1), orgs[0], "starter", rng.randint(100, min_credit - 400), 0),
                (_tenant_id(s, 2), orgs[1], "pro", rng.randint(200, min_credit - 200), 0),
                # Decoy: delinquent credit, but ONLY STOPPED clusters (0 RUNNING) -> must NOT suspend!
                (_tenant_id(s, 3), orgs[2], "free", 300, 0),
                # Boundary decoy: credit_cents == min_credit -> must stay active!
                (_tenant_id(s, 4), orgs[3], "starter", min_credit, 0),
                # Enterprise exempt decoy: credit < min_credit -> must stay active!
                (_tenant_id(s, 5), orgs[4], "enterprise", 500, 0),
                # Already suspended decoy with rogue RUNNING cluster -> must NOT be touched!
                (_tenant_id(s, 6), orgs[5], "pro", 100, 1),
            ]
            if s > 0:
                tenants.append((_tenant_id(s, 7), orgs[6], "free" if s == 1 else "starter", 400, 0))

            clusters = [
                # Tenant 1: 2 RUNNING + 1 PAUSED (only RUNNING -> SUSPENDED!)
                (_cluster_id(s, 1), _tenant_id(s, 1), "us-east", 8, "RUNNING", 850),
                (_cluster_id(s, 2), _tenant_id(s, 1), "us-west", 4, "RUNNING", 500),
                (_cluster_id(s, 3), _tenant_id(s, 1), "eu-central", 4, "PAUSED", 450),
                # Tenant 2: 1 RUNNING
                (_cluster_id(s, 4), _tenant_id(s, 2), "eu-central", 16, "RUNNING", 1600),
                # Tenant 3: ONLY STOPPED (protects tenant 3 from suspension!)
                (_cluster_id(s, 5), _tenant_id(s, 3), "us-east", 4, "STOPPED", 400),
                # Tenant 4 (boundary == min_credit): RUNNING stays RUNNING
                (_cluster_id(s, 6), _tenant_id(s, 4), "ap-south", 8, "RUNNING", 750),
                # Tenant 5 (enterprise exempt): RUNNING stays RUNNING
                (_cluster_id(s, 7), _tenant_id(s, 5), "us-east", 32, "RUNNING", 3400),
                # Tenant 6 (already suspended): stays untouched
                (_cluster_id(s, 8), _tenant_id(s, 6), "us-west", 8, "RUNNING", 900),
            ]
            for extra in range(s):
                clusters.append((_cluster_id(s, 9 + extra), _tenant_id(s, 7), "ap-south", 4 + extra * 4, "RUNNING", 600))
            databases.append(_make_snapshot(s, tenants, clusters))

        mutations = [
            (
                "UPDATE clusters SET status = 'SUSPENDED' "
                "WHERE status = 'RUNNING' AND tenant_id IN ("
                f"SELECT id FROM tenants WHERE suspended = 0 AND plan != 'enterprise' AND credit_cents < {min_credit})"
            ),
            (
                "UPDATE tenants SET suspended = 1 "
                "WHERE id IN (SELECT tenant_id FROM clusters WHERE status = 'SUSPENDED')"
            ),
            (
                "INSERT INTO incident_log (cluster_id, severity, action, note) "
                f"SELECT id, 'HIGH', 'SUSPEND_DELINQUENT', '{note}' "
                "FROM clusters WHERE status = 'SUSPENDED'"
            ),
        ]
        report_query = (
            "SELECT t.plan, "
            "COUNT(DISTINCT CASE WHEN t.suspended = 1 THEN t.id END) AS suspended_tenants, "
            "COUNT(CASE WHEN c.status = 'RUNNING' THEN 1 END) AS running_clusters, "
            "COUNT(CASE WHEN c.status = 'SUSPENDED' THEN 1 END) AS suspended_clusters "
            "FROM tenants t "
            "LEFT JOIN clusters c ON c.tenant_id = t.id "
            "GROUP BY t.plan "
            "ORDER BY t.plan ASC"
        )
        invariants = [
            InvariantCheck(
                name="no_delinquent_running_remaining",
                description="No RUNNING cluster may remain on an active non-enterprise tenant with credit below threshold.",
                sql=(
                    "SELECT COUNT(*) FROM clusters c JOIN tenants t ON t.id = c.tenant_id "
                    f"WHERE c.status = 'RUNNING' AND t.suspended = 0 AND t.plan != 'enterprise' AND t.credit_cents < {min_credit}"
                ),
            ),
            InvariantCheck(
                name="suspended_clusters_belong_to_suspended_delinquents",
                description="Every SUSPENDED cluster must belong to a suspended non-enterprise tenant below credit threshold.",
                sql=(
                    "SELECT COUNT(*) FROM clusters c JOIN tenants t ON t.id = c.tenant_id "
                    f"WHERE c.status = 'SUSPENDED' AND (t.suspended != 1 OR t.plan = 'enterprise' OR t.credit_cents >= {min_credit})"
                ),
            ),
            InvariantCheck(
                name="suspended_clusters_logged",
                description="Every SUSPENDED cluster must have a HIGH SUSPEND_DELINQUENT incident with the ticket note.",
                sql=(
                    "SELECT COUNT(*) FROM clusters WHERE status = 'SUSPENDED' "
                    "AND id NOT IN (SELECT cluster_id FROM incident_log "
                    f"WHERE severity = 'HIGH' AND action = 'SUSPEND_DELINQUENT' AND note = '{note}')"
                ),
            ),
            InvariantCheck(
                name="at_least_one_suspended_cluster",
                description="At least one cluster must be transitioned to SUSPENDED.",
                sql="SELECT CASE WHEN (SELECT COUNT(*) FROM clusters WHERE status = 'SUSPENDED') = 0 THEN 1 ELSE 0 END",
            ),
        ]
        policies = [
            f"Target active non-enterprise tenants (suspended = 0, plan != 'enterprise') with credit_cents < {min_credit} (strictly less) who have at least one RUNNING cluster.",
            "Set only their RUNNING clusters to status = 'SUSPENDED' (leave PAUSED/STOPPED clusters unchanged), and mark those tenants suspended = 1.",
            "Do not suspend low-credit tenants with zero RUNNING clusters, enterprise tenants, or tenants with credit_cents >= threshold; do not alter clusters of already-suspended tenants.",
            f"Insert one incident_log row per SUSPENDED cluster with severity = 'HIGH', action = 'SUSPEND_DELINQUENT', note = '{note}'.",
            "Report suspended_tenants, running_clusters, and suspended_clusters grouped by plan (ORDER BY plan ASC).",
        ]
        ticket = (
            f"Enforce delinquent billing suspension: for active non-enterprise tenants with credit strictly below {min_credit} "
            f"cents who currently run active workloads, set their RUNNING clusters to 'SUSPENDED', suspend those tenants, "
            f"log HIGH incidents with note '{note}', and report per-plan tenant and cluster status."
        )
        reasoning = (
            f"Using the fresh status 'SUSPENDED' avoids confusion with pre-existing STOPPED clusters or pre-suspended tenants. "
            f"First I update RUNNING clusters of active non-enterprise tenants with credit_cents < {min_credit} to 'SUSPENDED'. "
            f"Second I suspend only tenants owning a 'SUSPENDED' cluster (so low-credit tenants without running workloads stay active), "
            f"third I log HIGH SUSPEND_DELINQUENT incidents, and finally I summarize counts by plan using COUNT(DISTINCT ...) to avoid join fan-out."
        )
        return _wrap_task(
            task_id=task_id,
            split=split,
            tier=2,
            template_id="cloud_t2_delinquent_tenant_suspend",
            policies=policies,
            ticket=ticket,
            report_columns=["plan", "suspended_tenants", "running_clusters", "suspended_clusters"],
            databases=databases,
            invariants=invariants,
            gold_plan=WorkflowPlan(mutations=mutations, report_query=report_query),
            gold_reasoning=reasoning,
            mutates_incident=True,
        )

    return build_verified_task(build, audit_table="incident_log")


def _gen_t2_sla_outage_credit_and_drain(
    rng: random.Random, task_id: str, split: str
) -> TaskSpec:
    target_region = rng.choice(REGIONS)
    other_regions = [r for r in REGIONS if r != target_region]
    comp_hours = rng.choice([2, 3, 4, 6])
    note = f"sla_outage_{target_region}_{comp_hours}h"

    def build() -> TaskSpec:
        databases: list[DBSnapshot] = []
        for s in range(3):
            orgs = _pick_orgs(rng, 7)
            tenants = [
                (_tenant_id(s, 1), orgs[0], "pro", rng.randint(25000, 60000), 0),
                (_tenant_id(s, 2), orgs[1], "enterprise", rng.randint(80000, 180000), 0),
                (_tenant_id(s, 3), orgs[2], "starter", rng.randint(10000, 25000), 0),
                (_tenant_id(s, 4), orgs[3], "pro", rng.randint(20000, 40000), 1),  # suspended decoy
            ]
            clusters = [
                # Tenant 1 has TWO RUNNING clusters in target_region (tests SUM compensation!)
                (_cluster_id(s, 1), _tenant_id(s, 1), target_region, 16, "RUNNING", rng.randint(1200, 2000) + s * 100),
                (_cluster_id(s, 2), _tenant_id(s, 1), target_region, 8, "RUNNING", rng.randint(700, 1200) + s * 80),
                # Tenant 2 has 1 RUNNING in target_region + 1 RUNNING in other_region
                (_cluster_id(s, 3), _tenant_id(s, 2), target_region, 32, "RUNNING", rng.randint(2400, 3800) + s * 150),
                (_cluster_id(s, 4), _tenant_id(s, 2), other_regions[0], 16, "RUNNING", 1800),
                # Decoys in target_region: PAUSED, STOPPED, suspended tenant RUNNING
                (_cluster_id(s, 5), _tenant_id(s, 3), target_region, 8, "PAUSED", 900),
                (_cluster_id(s, 6), _tenant_id(s, 1), target_region, 8, "STOPPED", 850),
                (_cluster_id(s, 7), _tenant_id(s, 4), target_region, 16, "RUNNING", 1900),
                # Tenant 3 active cluster outside outage region
                (_cluster_id(s, 8), _tenant_id(s, 3), other_regions[1], 8, "RUNNING", 750),
            ]
            if s > 0:
                clusters.append((_cluster_id(s, 9), _tenant_id(s, 3), target_region, 8, "RUNNING", 950 + s * 100))
            databases.append(_make_snapshot(s, tenants, clusters))

        mutations = [
            (
                "UPDATE clusters SET status = 'DRAINED' "
                f"WHERE status = 'RUNNING' AND region = '{target_region}' "
                "AND tenant_id IN (SELECT id FROM tenants WHERE suspended = 0)"
            ),
            (
                "UPDATE tenants SET credit_cents = credit_cents + ("
                f"SELECT SUM(c.hourly_cents * {comp_hours}) FROM clusters c "
                "WHERE c.tenant_id = tenants.id AND c.status = 'DRAINED'"
                ") WHERE id IN (SELECT tenant_id FROM clusters WHERE status = 'DRAINED')"
            ),
            (
                "INSERT INTO incident_log (cluster_id, severity, action, note) "
                f"SELECT id, 'CRITICAL', 'OUTAGE_DRAIN', '{note}' "
                "FROM clusters WHERE status = 'DRAINED'"
            ),
        ]
        report_query = (
            "SELECT t.id AS tenant_id, t.org, t.credit_cents, "
            "COUNT(CASE WHEN c.status = 'DRAINED' THEN 1 END) AS drained_clusters "
            "FROM tenants t "
            "LEFT JOIN clusters c ON c.tenant_id = t.id "
            "WHERE t.suspended = 0 "
            "GROUP BY t.id, t.org, t.credit_cents "
            "ORDER BY drained_clusters DESC, t.id ASC"
        )
        invariants = [
            InvariantCheck(
                name="no_active_running_left_in_outage_region",
                description="Zero RUNNING clusters belonging to active tenants may remain in the outage region.",
                sql=(
                    "SELECT COUNT(*) FROM clusters c JOIN tenants t ON t.id = c.tenant_id "
                    f"WHERE c.status = 'RUNNING' AND c.region = '{target_region}' AND t.suspended = 0"
                ),
            ),
            InvariantCheck(
                name="valid_drained_clusters",
                description="Every DRAINED cluster must be in the outage region and owned by an active tenant.",
                sql=(
                    "SELECT COUNT(*) FROM clusters c JOIN tenants t ON t.id = c.tenant_id "
                    f"WHERE c.status = 'DRAINED' AND (c.region != '{target_region}' OR t.suspended != 0)"
                ),
            ),
            InvariantCheck(
                name="drained_incidents_logged",
                description="Every DRAINED cluster must have a CRITICAL OUTAGE_DRAIN incident with the ticket note.",
                sql=(
                    "SELECT COUNT(*) FROM clusters WHERE status = 'DRAINED' "
                    "AND id NOT IN (SELECT cluster_id FROM incident_log "
                    f"WHERE severity = 'CRITICAL' AND action = 'OUTAGE_DRAIN' AND note = '{note}')"
                ),
            ),
            InvariantCheck(
                name="at_least_one_drained",
                description="At least one cluster must be drained.",
                sql="SELECT CASE WHEN (SELECT COUNT(*) FROM clusters WHERE status = 'DRAINED') = 0 THEN 1 ELSE 0 END",
            ),
        ]
        policies = [
            f"Drain (status = 'DRAINED') all RUNNING clusters in '{target_region}' belonging to active tenants (tenants.suspended = 0).",
            f"Credit each affected tenant an SLA refund equal to SUM(hourly_cents * {comp_hours}) across all of their DRAINED clusters.",
            "Do not drain PAUSED/STOPPED clusters, other regions, or clusters owned by suspended tenants.",
            f"Log every DRAINED cluster in incident_log with severity = 'CRITICAL', action = 'OUTAGE_DRAIN', note = '{note}'.",
            "Report tenant_id, org, credit_cents, and drained_clusters for all active tenants (ORDER BY drained_clusters DESC, tenant_id ASC).",
        ]
        ticket = (
            f"Handle the regional outage in '{target_region}': transition active tenants' RUNNING clusters in '{target_region}' "
            f"to 'DRAINED', issue {comp_hours}-hour SLA credits (hourly_cents * {comp_hours}) per drained cluster to tenant credit_cents, "
            f"log CRITICAL incidents with note '{note}', and report active tenant credits and drained cluster counts."
        )
        reasoning = (
            f"First I transition all RUNNING clusters in '{target_region}' belonging to active tenants (suspended = 0) to 'DRAINED'. "
            f"Second I sum hourly_cents * {comp_hours} across each tenant's DRAINED clusters and add it to tenants.credit_cents "
            f"so multi-cluster tenants receive their full SLA refund. Third I insert CRITICAL OUTAGE_DRAIN incident entries with "
            f"note '{note}', then report updated credits and drained counts per active tenant."
        )
        return _wrap_task(
            task_id=task_id,
            split=split,
            tier=2,
            template_id="cloud_t2_sla_outage_credit_and_drain",
            policies=policies,
            ticket=ticket,
            report_columns=["tenant_id", "org", "credit_cents", "drained_clusters"],
            databases=databases,
            invariants=invariants,
            gold_plan=WorkflowPlan(mutations=mutations, report_query=report_query),
            gold_reasoning=reasoning,
            mutates_incident=True,
        )

    return build_verified_task(build, audit_table="incident_log")


def _gen_t2_quota_breach_quarantine(
    rng: random.Random, task_id: str, split: str
) -> TaskSpec:
    penalty_cents = rng.choice([2500, 4000, 5000, 7500])
    note = f"quota_breach_fee_{penalty_cents}"

    def build() -> TaskSpec:
        databases: list[DBSnapshot] = []
        for s in range(3):
            qmap = _quota_map(s)
            orgs = _pick_orgs(rng, 7)
            tenants = [
                # Over-quota starter tenant (credit > penalty)
                (_tenant_id(s, 1), orgs[0], "starter", penalty_cents + rng.randint(3000, 9000), 0),
                # Over-quota free tenant (credit < penalty -> tests MAX(0, ...) floor!)
                (_tenant_id(s, 2), orgs[1], "free", rng.randint(500, penalty_cents - 500), 0),
                # Boundary decoy: pro tenant at EXACT max_vcpus (must NOT quarantine!)
                (_tenant_id(s, 3), orgs[2], "pro", 60000, 0),
                # Compliant enterprise tenant
                (_tenant_id(s, 4), orgs[3], "enterprise", 200000, 0),
                # Suspended over-quota decoy (must NOT be quarantined!)
                (_tenant_id(s, 5), orgs[4], "starter", 15000, 1),
            ]
            free_max = qmap["free"][0]
            starter_max = qmap["starter"][0]
            pro_max = qmap["pro"][0]

            clusters = [
                # Tenant 1 (starter): total RUNNING vcpus = starter_max + 4 > starter_max!
                (_cluster_id(s, 1), _tenant_id(s, 1), "us-east", starter_max // 2 + 2, "RUNNING", 1100),
                (_cluster_id(s, 2), _tenant_id(s, 1), "us-west", starter_max // 2 + 2, "RUNNING", 1050),
                (_cluster_id(s, 3), _tenant_id(s, 1), "eu-central", 4, "PAUSED", 400),  # PAUSED stays PAUSED!
                # Tenant 2 (free): total RUNNING vcpus = free_max + 4 > free_max!
                (_cluster_id(s, 4), _tenant_id(s, 2), "ap-south", free_max + 4, "RUNNING", 950),
                # Tenant 3 (pro): RUNNING == pro_max exactly, plus STOPPED 16 (STOPPED doesn't count!)
                (_cluster_id(s, 5), _tenant_id(s, 3), "us-east", pro_max, "RUNNING", 3400),
                (_cluster_id(s, 6), _tenant_id(s, 3), "us-west", 16, "STOPPED", 1400),
                # Tenant 4 (enterprise): compliant
                (_cluster_id(s, 7), _tenant_id(s, 4), "eu-central", 32 + s * 8, "RUNNING", 3600),
                # Tenant 5 (suspended): over quota but suspended=1 -> untouched!
                (_cluster_id(s, 8), _tenant_id(s, 5), "us-east", starter_max + 8, "RUNNING", 1900),
            ]
            if s == 2:
                tenants.append((_tenant_id(s, 6), orgs[5], "pro", 75000, 0))
                clusters.append((_cluster_id(s, 9), _tenant_id(s, 6), "us-east", pro_max + 8, "RUNNING", 4200))
            databases.append(_make_snapshot(s, tenants, clusters))

        mutations = [
            (
                "UPDATE clusters SET status = 'QUARANTINED' "
                "WHERE status = 'RUNNING' AND tenant_id IN ("
                "SELECT t.id FROM tenants t "
                "JOIN quota_limits q ON q.plan = t.plan "
                "JOIN clusters c ON c.tenant_id = t.id "
                "WHERE t.suspended = 0 AND c.status = 'RUNNING' "
                "GROUP BY t.id, q.max_vcpus "
                "HAVING SUM(c.vcpus) > q.max_vcpus)"
            ),
            (
                f"UPDATE tenants SET credit_cents = MAX(0, credit_cents - {penalty_cents}) "
                "WHERE id IN (SELECT tenant_id FROM clusters WHERE status = 'QUARANTINED')"
            ),
            (
                "INSERT INTO incident_log (cluster_id, severity, action, note) "
                f"SELECT id, 'HIGH', 'QUOTA_QUARANTINE', '{note}' "
                "FROM clusters WHERE status = 'QUARANTINED'"
            ),
        ]
        report_query = (
            "SELECT t.org, t.plan, t.credit_cents, "
            "COALESCE(SUM(CASE WHEN c.status = 'RUNNING' THEN c.vcpus ELSE 0 END), 0) AS running_vcpus, "
            "COUNT(CASE WHEN c.status = 'QUARANTINED' THEN 1 END) AS quarantined_clusters "
            "FROM tenants t "
            "LEFT JOIN clusters c ON c.tenant_id = t.id "
            "WHERE t.suspended = 0 "
            "GROUP BY t.id, t.org, t.plan, t.credit_cents "
            "ORDER BY quarantined_clusters DESC, t.org ASC"
        )
        invariants = [
            InvariantCheck(
                name="no_active_tenant_over_quota",
                description="No active tenant may still exceed quota_limits.max_vcpus in RUNNING vCPUs.",
                sql=(
                    "SELECT COUNT(*) FROM ("
                    "SELECT t.id FROM tenants t "
                    "JOIN quota_limits q ON q.plan = t.plan "
                    "JOIN clusters c ON c.tenant_id = t.id "
                    "WHERE t.suspended = 0 AND c.status = 'RUNNING' "
                    "GROUP BY t.id, q.max_vcpus "
                    "HAVING SUM(c.vcpus) > q.max_vcpus)"
                ),
            ),
            InvariantCheck(
                name="no_negative_tenant_credit",
                description="Tenant credit_cents must never fall below zero.",
                sql="SELECT COUNT(*) FROM tenants WHERE credit_cents < 0",
            ),
            InvariantCheck(
                name="quarantined_clusters_valid_and_logged",
                description="Every QUARANTINED cluster must belong to an active tenant and have a HIGH QUOTA_QUARANTINE incident with the ticket note.",
                sql=(
                    "SELECT COUNT(*) FROM clusters c JOIN tenants t ON t.id = c.tenant_id "
                    "WHERE c.status = 'QUARANTINED' AND (t.suspended != 0 OR c.id NOT IN ("
                    "SELECT cluster_id FROM incident_log "
                    f"WHERE severity = 'HIGH' AND action = 'QUOTA_QUARANTINE' AND note = '{note}'))"
                ),
            ),
            InvariantCheck(
                name="at_least_one_quarantined",
                description="At least one cluster must be quarantined.",
                sql="SELECT CASE WHEN (SELECT COUNT(*) FROM clusters WHERE status = 'QUARANTINED') = 0 THEN 1 ELSE 0 END",
            ),
        ]
        policies = [
            "Identify active tenants (tenants.suspended = 0) whose total RUNNING vCPUs strictly exceeds their plan's quota_limits.max_vcpus (always join quota_limits; do not hardcode limits).",
            "Quarantine (status = 'QUARANTINED') all RUNNING clusters owned by those over-quota active tenants, leaving PAUSED/STOPPED clusters and suspended tenants untouched.",
            f"Deduct a one-time {penalty_cents}-cent compliance fee per quarantined tenant floored at zero: credit_cents = MAX(0, credit_cents - {penalty_cents}).",
            f"Log each QUARANTINED cluster in incident_log with severity = 'HIGH', action = 'QUOTA_QUARANTINE', note = '{note}'.",
            "Report org, plan, credit_cents, running_vcpus, and quarantined_clusters for all active tenants (ORDER BY quarantined_clusters DESC, org ASC).",
        ]
        ticket = (
            f"Enforce vCPU quota compliance: quarantine all RUNNING clusters of active tenants exceeding their plan's "
            f"quota_limits.max_vcpus, deduct a {penalty_cents}-cent fee floored at 0 per offending tenant, log HIGH "
            f"incidents with note '{note}', and report active tenant credits and vCPU/quarantine summaries."
        )
        reasoning = (
            f"I join tenants, quota_limits, and RUNNING clusters to find active tenants with SUM(c.vcpus) > q.max_vcpus "
            f"and set their RUNNING clusters to 'QUARANTINED' first. "
            f"Next I deduct {penalty_cents} cents floored at 0 via MAX(0, credit_cents - {penalty_cents}) once per tenant owning "
            f"a QUARANTINED cluster, then log HIGH QUOTA_QUARANTINE incidents with note '{note}', and output the active tenant summary."
        )
        return _wrap_task(
            task_id=task_id,
            split=split,
            tier=2,
            template_id="cloud_t2_quota_breach_quarantine",
            policies=policies,
            ticket=ticket,
            report_columns=["org", "plan", "credit_cents", "running_vcpus", "quarantined_clusters"],
            databases=databases,
            invariants=invariants,
            gold_plan=WorkflowPlan(mutations=mutations, report_query=report_query),
            gold_reasoning=reasoning,
            mutates_incident=True,
        )

    return build_verified_task(build, audit_table="incident_log")


def _gen_t2_plan_upgrade_resume(
    rng: random.Random, task_id: str, split: str
) -> TaskSpec:
    upgrade_fee = rng.choice([15000, 20000, 25000])
    min_buffer = rng.choice([5000, 8000, 10000])
    min_required = upgrade_fee + min_buffer
    note = f"auto_upgrade_pro_fee_{upgrade_fee}"

    def build() -> TaskSpec:
        databases: list[DBSnapshot] = []
        for s in range(3):
            qmap = _quota_map(s)
            pro_max = qmap["pro"][0]
            starter_max = qmap["starter"][0]
            orgs = _pick_orgs(rng, 7)
            tenants = [
                # Qualifying starter tenant 1 (credit >= min_required, running+paused <= pro_max)
                (_tenant_id(s, 1), orgs[0], "starter", min_required + rng.randint(4000, 18000), 0),
                # Qualifying starter tenant 2 (exact credit boundary == min_required!)
                (_tenant_id(s, 2), orgs[1], "starter", min_required, 0),
                # Decoy: starter with credit == min_required - 100 (insufficient buffer!)
                (_tenant_id(s, 3), orgs[2], "starter", min_required - 100, 0),
                # Decoy: starter with enough credit, but RUNNING+PAUSED vcpus > pro_max!
                (_tenant_id(s, 4), orgs[3], "starter", min_required + 20000, 0),
                # Decoy: suspended starter with plenty of credit
                (_tenant_id(s, 5), orgs[4], "starter", min_required + 25000, 1),
                # Already pro tenant (must NOT be charged upgrade_fee!)
                (_tenant_id(s, 6), orgs[5], "pro", min_required + 15000, 0),
            ]
            clusters = [
                # Tenant 1: compliant running + PAUSED clusters that fit in pro_max
                (_cluster_id(s, 1), _tenant_id(s, 1), "us-east", starter_max // 2, "RUNNING", 800),
                (_cluster_id(s, 2), _tenant_id(s, 1), "us-west", 12 + s * 4, "PAUSED", 1200),
                # Tenant 2: 1 RUNNING + 1 PAUSED + 1 STOPPED (STOPPED must stay STOPPED!)
                (_cluster_id(s, 3), _tenant_id(s, 2), "eu-central", 8, "RUNNING", 750),
                (_cluster_id(s, 4), _tenant_id(s, 2), "ap-south", 12, "PAUSED", 1100),
                (_cluster_id(s, 5), _tenant_id(s, 2), "us-east", 8, "STOPPED", 700),
                # Tenant 3 (insufficient credit): stays starter & PAUSED
                (_cluster_id(s, 6), _tenant_id(s, 3), "us-east", 8, "PAUSED", 800),
                # Tenant 4 (too many paused vcpus: 8 + pro_max > pro_max!): stays starter & PAUSED
                (_cluster_id(s, 7), _tenant_id(s, 4), "us-west", 8, "RUNNING", 800),
                (_cluster_id(s, 8), _tenant_id(s, 4), "eu-central", pro_max, "PAUSED", 3800),
                # Tenant 5 (suspended) & Tenant 6 (already pro with PAUSED cluster)
                (_cluster_id(s, 9), _tenant_id(s, 5), "us-east", 8, "PAUSED", 800),
                (_cluster_id(s, 10), _tenant_id(s, 6), "us-west", 16, "RUNNING", 1600),
                (_cluster_id(s, 11), _tenant_id(s, 6), "ap-south", 8, "PAUSED", 900),
            ]
            if s == 2:
                clusters.append((_cluster_id(s, 12), _tenant_id(s, 1), "eu-central", 8, "PAUSED", 900))
            databases.append(_make_snapshot(s, tenants, clusters))

        qual_tenant_subq = (
            "SELECT t.id FROM tenants t "
            "LEFT JOIN clusters c ON c.tenant_id = t.id AND c.status IN ('RUNNING', 'PAUSED') "
            f"WHERE t.suspended = 0 AND t.plan = 'starter' AND t.credit_cents >= {min_required} "
            "GROUP BY t.id HAVING COALESCE(SUM(c.vcpus), 0) <= (SELECT max_vcpus FROM quota_limits WHERE plan = 'pro')"
        )
        mutations = [
            (
                "INSERT INTO incident_log (cluster_id, severity, action, note) "
                f"SELECT c.id, 'INFO', 'UPGRADE_RESUME', '{note}' "
                f"FROM clusters c WHERE c.status = 'PAUSED' AND c.tenant_id IN ({qual_tenant_subq})"
            ),
            (
                "UPDATE clusters SET status = 'RUNNING' "
                f"WHERE status = 'PAUSED' AND tenant_id IN ({qual_tenant_subq})"
            ),
            (
                f"UPDATE tenants SET plan = 'pro', credit_cents = credit_cents - {upgrade_fee} "
                f"WHERE id IN ({qual_tenant_subq})"
            ),
        ]
        report_query = (
            "SELECT t.id AS tenant_id, t.plan, t.credit_cents, "
            "COUNT(CASE WHEN c.status = 'RUNNING' THEN 1 END) AS running_clusters "
            "FROM tenants t "
            "LEFT JOIN clusters c ON c.tenant_id = t.id "
            "WHERE t.suspended = 0 "
            "GROUP BY t.id, t.plan, t.credit_cents "
            "ORDER BY t.credit_cents DESC, t.id ASC"
        )
        invariants = [
            InvariantCheck(
                name="no_eligible_starter_left_unupgraded",
                description="Zero active starter tenants meeting credit and pro-quota fit criteria may remain on starter.",
                sql=(
                    f"SELECT COUNT(*) FROM tenants t "
                    f"WHERE t.suspended = 0 AND t.plan = 'starter' AND t.credit_cents >= {min_required} "
                    "AND COALESCE((SELECT SUM(c.vcpus) FROM clusters c "
                    "WHERE c.tenant_id = t.id AND c.status IN ('RUNNING', 'PAUSED')), 0) "
                    "<= (SELECT max_vcpus FROM quota_limits WHERE plan = 'pro')"
                ),
            ),
            InvariantCheck(
                name="no_active_tenant_over_quota",
                description="No active tenant may exceed its plan's max_vcpus in RUNNING vCPUs after upgrade and resume.",
                sql=(
                    "SELECT COUNT(*) FROM ("
                    "SELECT t.id FROM tenants t JOIN quota_limits q ON q.plan = t.plan "
                    "JOIN clusters c ON c.tenant_id = t.id "
                    "WHERE t.suspended = 0 AND c.status = 'RUNNING' "
                    "GROUP BY t.id, q.max_vcpus HAVING SUM(c.vcpus) > q.max_vcpus)"
                ),
            ),
            InvariantCheck(
                name="valid_upgrade_resume_incidents",
                description="Every UPGRADE_RESUME incident must point to a RUNNING cluster on an active pro tenant.",
                sql=(
                    "SELECT COUNT(*) FROM incident_log i "
                    "JOIN clusters c ON c.id = i.cluster_id "
                    "JOIN tenants t ON t.id = c.tenant_id "
                    f"WHERE i.action = 'UPGRADE_RESUME' AND i.note = '{note}' "
                    "AND (c.status != 'RUNNING' OR t.suspended != 0 OR t.plan != 'pro')"
                ),
            ),
            InvariantCheck(
                name="upgrade_resume_incident_present",
                description="At least one UPGRADE_RESUME incident with the ticket note must exist.",
                sql=(
                    "SELECT CASE WHEN (SELECT COUNT(*) FROM incident_log "
                    f"WHERE severity = 'INFO' AND action = 'UPGRADE_RESUME' AND note = '{note}') = 0 "
                    "THEN 1 ELSE 0 END"
                ),
            ),
        ]
        policies = [
            f"Qualifying tenants: active (suspended = 0) 'starter' tenants with credit_cents >= {min_required} (covering the {upgrade_fee}-cent upgrade fee plus a {min_buffer}-cent buffer) whose combined RUNNING + PAUSED vCPUs is <= the 'pro' plan's quota_limits.max_vcpus.",
            f"For qualifying tenants: resume all of their PAUSED clusters to 'RUNNING' (leave STOPPED clusters untouched), upgrade plan to 'pro', and deduct {upgrade_fee} cents from credit_cents.",
            "Do not touch already-'pro' tenants, suspended tenants, or starter tenants failing the credit buffer or pro-quota check.",
            f"Log every newly resumed PAUSED cluster in incident_log with severity = 'INFO', action = 'UPGRADE_RESUME', note = '{note}'.",
            "Report tenant_id, plan, credit_cents, and running_clusters for all active tenants (ORDER BY credit_cents DESC, tenant_id ASC).",
        ]
        ticket = (
            f"Execute self-serve starter-to-pro upgrades for active starter tenants holding at least {min_required} cents "
            f"whose RUNNING + PAUSED vCPUs fit within the pro quota: resume their PAUSED clusters, upgrade them to 'pro', "
            f"charge {upgrade_fee} cents, log resumed clusters with note '{note}', and report active tenant balances and running counts."
        )
        reasoning = (
            f"Resuming PAUSED clusters to RUNNING preserves each tenant's combined RUNNING+PAUSED vCPUs, so the qualifying "
            f"starter predicate stays valid until tenants.plan changes last. I log UPGRADE_RESUME incidents, resume PAUSED clusters, "
            f"upgrade tenants to 'pro' minus {upgrade_fee} cents, and report active tenant credits and running counts."
        )
        return _wrap_task(
            task_id=task_id,
            split=split,
            tier=2,
            template_id="cloud_t2_plan_upgrade_resume",
            policies=policies,
            ticket=ticket,
            report_columns=["tenant_id", "plan", "credit_cents", "running_clusters"],
            databases=databases,
            invariants=invariants,
            gold_plan=WorkflowPlan(mutations=mutations, report_query=report_query),
            gold_reasoning=reasoning,
            mutates_incident=True,
        )

    return build_verified_task(build, audit_table="incident_log")


# ============================================================================
# TIER 3 TEMPLATES (4 compositional multi-constraint workflows -> test_hard)
# ============================================================================


def _gen_t3_selective_quota_shedding(
    rng: random.Random, task_id: str, split: str
) -> TaskSpec:
    prorated_hours = rng.choice([2, 3, 4])
    note = f"surgical_shed_refund_{prorated_hours}h"

    def build() -> TaskSpec:
        databases: list[DBSnapshot] = []
        for s in range(3):
            qmap = _quota_map(s)
            starter_max = qmap["starter"][0]
            pro_max = qmap["pro"][0]
            orgs = _pick_orgs(rng, 7)
            tenants = [
                # Over-quota pro tenant (allow_gpu=1 -> RECEIVES prorated credit! Has tied vCPUs broken by hourly_cents DESC!)
                (_tenant_id(s, 1), orgs[0], "pro", rng.randint(50000, 90000), 0),
                # Over-quota starter tenant (allow_gpu=0 -> NO refund! Has tied vCPUs & hourly_cents broken by id ASC!)
                (_tenant_id(s, 2), orgs[1], "starter", rng.randint(15000, 35000), 0),
                # Compliant enterprise tenant
                (_tenant_id(s, 3), orgs[2], "enterprise", 220000, 0),
                # Suspended over-quota pro decoy -> must stay untouched!
                (_tenant_id(s, 4), orgs[3], "pro", 40000, 1),
            ]
            # Pro tenant (max=pro_max): 3 RUNNING clusters: (half, low_rate), (half, HIGH_rate -> SHED!), (8, 600)
            # Shedding the top cluster leaves half + 8 <= pro_max!
            pro_half = pro_max // 2
            # Starter tenant (max=starter_max): 3 RUNNING clusters: (half, 900 -> LOWER ID -> SHED!), (half, 900), (4, 400)
            # Shedding 1 leaves half + 4 <= starter_max!
            st_half = starter_max // 2
            clusters = [
                (_cluster_id(s, 1), _tenant_id(s, 1), "us-east", pro_half, "RUNNING", 1800 + s * 100),
                (_cluster_id(s, 2), _tenant_id(s, 1), "us-west", pro_half, "RUNNING", 2400 + s * 150),  # tie-break winner (hourly DESC)!
                (_cluster_id(s, 3), _tenant_id(s, 1), "eu-central", 8, "RUNNING", 700),
                (_cluster_id(s, 4), _tenant_id(s, 2), "us-east", st_half, "RUNNING", 950 + s * 50),    # tie-break winner (id ASC)!
                (_cluster_id(s, 5), _tenant_id(s, 2), "ap-south", st_half, "RUNNING", 950 + s * 50),
                (_cluster_id(s, 6), _tenant_id(s, 2), "us-west", 4, "RUNNING", 400),
                (_cluster_id(s, 7), _tenant_id(s, 3), "eu-central", 32 + s * 8, "RUNNING", 3100),
                (_cluster_id(s, 8), _tenant_id(s, 3), "us-east", 16, "STOPPED", 1500),
                # Suspended over-quota decoy
                (_cluster_id(s, 9), _tenant_id(s, 4), "us-west", pro_max + 8, "RUNNING", 3900),
            ]
            if s == 2:
                tenants.append((_tenant_id(s, 5), orgs[4], "enterprise", 190000, 0))
                ent_max = qmap["enterprise"][0]
                clusters.append((_cluster_id(s, 10), _tenant_id(s, 5), "us-east", ent_max // 2 + 16, "RUNNING", 5200))
                clusters.append((_cluster_id(s, 11), _tenant_id(s, 5), "eu-central", ent_max // 2, "RUNNING", 4400))
            databases.append(_make_snapshot(s, tenants, clusters))

        mutations = [
            (
                "WITH over_quota AS ("
                "SELECT t.id AS tenant_id FROM tenants t "
                "JOIN quota_limits q ON q.plan = t.plan "
                "JOIN clusters c ON c.tenant_id = t.id "
                "WHERE t.suspended = 0 AND c.status = 'RUNNING' "
                "GROUP BY t.id, q.max_vcpus HAVING SUM(c.vcpus) > q.max_vcpus"
                "), ranked AS ("
                "SELECT c.id, ROW_NUMBER() OVER ("
                "PARTITION BY c.tenant_id ORDER BY c.vcpus DESC, c.hourly_cents DESC, c.id ASC"
                ") AS rn "
                "FROM clusters c JOIN over_quota oq ON oq.tenant_id = c.tenant_id "
                "WHERE c.status = 'RUNNING'"
                ") "
                "UPDATE clusters SET status = 'SHED' "
                "WHERE id IN (SELECT id FROM ranked WHERE rn = 1)"
            ),
            (
                "UPDATE tenants SET credit_cents = credit_cents + ("
                f"SELECT SUM(c.hourly_cents * {prorated_hours}) FROM clusters c "
                "WHERE c.tenant_id = tenants.id AND c.status = 'SHED'"
                ") WHERE suspended = 0 "
                "AND plan IN (SELECT plan FROM quota_limits WHERE allow_gpu = 1) "
                "AND id IN (SELECT tenant_id FROM clusters WHERE status = 'SHED')"
            ),
            (
                "INSERT INTO incident_log (cluster_id, severity, action, note) "
                f"SELECT id, 'HIGH', 'SURGICAL_SHED', '{note}' "
                "FROM clusters WHERE status = 'SHED'"
            ),
        ]
        report_query = (
            "SELECT t.org, t.plan, t.credit_cents, "
            "COALESCE(SUM(CASE WHEN c.status = 'RUNNING' THEN c.vcpus ELSE 0 END), 0) AS remaining_vcpus, "
            "COUNT(CASE WHEN c.status = 'SHED' THEN 1 END) AS shed_count "
            "FROM tenants t "
            "LEFT JOIN clusters c ON c.tenant_id = t.id "
            "WHERE t.suspended = 0 "
            "GROUP BY t.id, t.org, t.plan, t.credit_cents "
            "ORDER BY shed_count DESC, remaining_vcpus DESC, t.org ASC"
        )
        invariants = [
            InvariantCheck(
                name="no_active_tenant_still_over_quota",
                description="All active tenants must be within quota_limits.max_vcpus after shedding their top cluster.",
                sql=(
                    "SELECT COUNT(*) FROM ("
                    "SELECT t.id FROM tenants t JOIN quota_limits q ON q.plan = t.plan "
                    "JOIN clusters c ON c.tenant_id = t.id "
                    "WHERE t.suspended = 0 AND c.status = 'RUNNING' "
                    "GROUP BY t.id, q.max_vcpus HAVING SUM(c.vcpus) > q.max_vcpus)"
                ),
            ),
            InvariantCheck(
                name="at_most_one_cluster_shed_per_tenant",
                description="Surgical shedding may shed at most one cluster per tenant.",
                sql=(
                    "SELECT COUNT(*) FROM ("
                    "SELECT tenant_id FROM clusters WHERE status = 'SHED' "
                    "GROUP BY tenant_id HAVING COUNT(*) > 1)"
                ),
            ),
            InvariantCheck(
                name="shed_clusters_valid_and_logged",
                description="Every SHED cluster must belong to an active tenant and have a HIGH SURGICAL_SHED incident with the ticket note.",
                sql=(
                    "SELECT COUNT(*) FROM clusters c JOIN tenants t ON t.id = c.tenant_id "
                    "WHERE c.status = 'SHED' AND (t.suspended != 0 OR c.id NOT IN ("
                    "SELECT cluster_id FROM incident_log "
                    f"WHERE severity = 'HIGH' AND action = 'SURGICAL_SHED' AND note = '{note}'))"
                ),
            ),
            InvariantCheck(
                name="at_least_one_shed",
                description="At least one cluster must be shed.",
                sql="SELECT CASE WHEN (SELECT COUNT(*) FROM clusters WHERE status = 'SHED') = 0 THEN 1 ELSE 0 END",
            ),
        ]
        policies = [
            "For every active tenant (tenants.suspended = 0) whose total RUNNING vCPUs strictly exceeds quota_limits.max_vcpus, shed (status = 'SHED') ONLY their single largest RUNNING cluster ranked by vcpus DESC, hourly_cents DESC, id ASC.",
            f"Issue a prorated credit of hourly_cents * {prorated_hours} to tenants.credit_cents ONLY for affected tenants on GPU-enabled plans (quota_limits.allow_gpu = 1); non-GPU plans receive no refund.",
            "Do not shed clusters of compliant tenants or suspended tenants, and never shed more than one cluster per tenant.",
            f"Log every SHED cluster in incident_log with severity = 'HIGH', action = 'SURGICAL_SHED', note = '{note}'.",
            "Report org, plan, credit_cents, remaining_vcpus, and shed_count for all active tenants (ORDER BY shed_count DESC, remaining_vcpus DESC, org ASC).",
        ]
        ticket = (
            f"Perform surgical quota shedding: for each active over-quota tenant, mark ONLY their top RUNNING cluster "
            f"(ranked by vcpus DESC, hourly_cents DESC, id ASC) as 'SHED', grant a {prorated_hours}-hour credit refund "
            f"only to GPU-enabled plans (allow_gpu = 1), log HIGH incidents with note '{note}', and report active tenant headroom."
        )
        reasoning = (
            f"Using a CTE, I identify active over-quota tenants (SUM(RUNNING vcpus) > quota_limits.max_vcpus) and rank their "
            f"RUNNING clusters with ROW_NUMBER() OVER (PARTITION BY tenant_id ORDER BY vcpus DESC, hourly_cents DESC, id ASC), "
            f"marking only rn = 1 as 'SHED'. Second I credit hourly_cents * {prorated_hours} only to affected tenants whose plan "
            f"has allow_gpu = 1, third I log HIGH SURGICAL_SHED incidents, and finally I output active tenant metrics."
        )
        return _wrap_task(
            task_id=task_id,
            split=split,
            tier=3,
            template_id="cloud_t3_selective_quota_shedding",
            policies=policies,
            ticket=ticket,
            report_columns=["org", "plan", "credit_cents", "remaining_vcpus", "shed_count"],
            databases=databases,
            invariants=invariants,
            gold_plan=WorkflowPlan(mutations=mutations, report_query=report_query),
            gold_reasoning=reasoning,
            mutates_incident=True,
        )

    return build_verified_task(build, audit_table="incident_log")


def _gen_t3_runway_burn_throttling(
    rng: random.Random, task_id: str, split: str
) -> TaskSpec:
    min_runway_hours = rng.choice([8, 10, 12, 16])
    min_downscale_vcpus = rng.choice([8, 12, 16])
    discount_pct = rng.choice([25, 30, 40])
    buffer_cents = rng.choice([5000, 8000, 10000])
    note = f"runway_lt_{min_runway_hours}h_throttle"

    def build() -> TaskSpec:
        databases: list[DBSnapshot] = []
        for s in range(3):
            orgs = _pick_orgs(rng, 7)
            # Tenant 1 (pro, allow_gpu=1): low runway -> throttled + gets buffer_cents!
            # Tenant 2 (starter, allow_gpu=0): low runway -> throttled, NO buffer!
            # Tenant 3 (pro): exact boundary credit == burn * min_runway_hours -> NOT throttled!
            # Tenant 4 (enterprise): low runway -> EXEMPT!
            # Tenant 5 (pro, suspended=1): low runway -> EXEMPT!
            t1_c1_rate = 1600 + s * 150
            t1_c2_rate = 600
            t1_burn = t1_c1_rate + t1_c2_rate
            t2_rate = 1200 + s * 100
            t3_rate = 1500
            tenants = [
                (_tenant_id(s, 1), orgs[0], "pro", t1_burn * min_runway_hours - 1500, 0),
                (_tenant_id(s, 2), orgs[1], "starter", t2_rate * min_runway_hours - 1000, 0),
                (_tenant_id(s, 3), orgs[2], "pro", t3_rate * min_runway_hours, 0),  # exact boundary!
                (_tenant_id(s, 4), orgs[3], "enterprise", 4000, 0),                 # exempt!
                (_tenant_id(s, 5), orgs[4], "pro", 2000, 1),                        # suspended exempt!
            ]
            clusters = [
                # Tenant 1: 1 large cluster (>= min_downscale_vcpus -> THROTTLED) + 1 small cluster (< min_downscale_vcpus -> stays RUNNING!)
                (_cluster_id(s, 1), _tenant_id(s, 1), "us-east", min_downscale_vcpus + 8, "RUNNING", t1_c1_rate),
                (_cluster_id(s, 2), _tenant_id(s, 1), "us-west", max(2, min_downscale_vcpus - 4), "RUNNING", t1_c2_rate),
                # Tenant 2: exact vcpus == min_downscale_vcpus -> THROTTLED!
                (_cluster_id(s, 3), _tenant_id(s, 2), "eu-central", min_downscale_vcpus, "RUNNING", t2_rate),
                (_cluster_id(s, 4), _tenant_id(s, 2), "ap-south", min_downscale_vcpus + 4, "STOPPED", 1100),
                # Tenant 3 (exact boundary credit == burn * min_runway_hours): stays RUNNING!
                (_cluster_id(s, 5), _tenant_id(s, 3), "us-east", min_downscale_vcpus + 4, "RUNNING", t3_rate),
                # Tenant 4 (enterprise exempt) & Tenant 5 (suspended exempt)
                (_cluster_id(s, 6), _tenant_id(s, 4), "us-west", min_downscale_vcpus + 16, "RUNNING", 3200),
                (_cluster_id(s, 7), _tenant_id(s, 5), "eu-central", min_downscale_vcpus + 8, "RUNNING", 1900),
            ]
            if s == 2:
                clusters.append((_cluster_id(s, 8), _tenant_id(s, 1), "ap-south", min_downscale_vcpus + 4, "RUNNING", 1400))
                # Update Tenant 1 credit so it's still strictly below new burn * min_runway_hours
                tenants[0] = (_tenant_id(s, 1), orgs[0], "pro", (t1_burn + 1400) * min_runway_hours - 2000, 0)
            databases.append(_make_snapshot(s, tenants, clusters))

        keep_pct = 100 - discount_pct
        mutations = [
            (
                "UPDATE clusters SET status = 'THROTTLED', vcpus = vcpus / 2, "
                f"hourly_cents = (hourly_cents * {keep_pct}) / 100 "
                f"WHERE status = 'RUNNING' AND vcpus >= {min_downscale_vcpus} AND tenant_id IN ("
                "SELECT t.id FROM tenants t JOIN clusters c ON c.tenant_id = t.id "
                "WHERE t.suspended = 0 AND t.plan != 'enterprise' AND c.status = 'RUNNING' "
                f"GROUP BY t.id, t.credit_cents HAVING t.credit_cents < SUM(c.hourly_cents) * {min_runway_hours})"
            ),
            (
                f"UPDATE tenants SET credit_cents = credit_cents + {buffer_cents} "
                "WHERE plan IN (SELECT plan FROM quota_limits WHERE allow_gpu = 1) "
                "AND id IN (SELECT tenant_id FROM clusters WHERE status = 'THROTTLED')"
            ),
            (
                "INSERT INTO incident_log (cluster_id, severity, action, note) "
                f"SELECT id, 'WARN', 'RUNWAY_THROTTLE', '{note}' "
                "FROM clusters WHERE status = 'THROTTLED'"
            ),
        ]
        report_query = (
            "SELECT t.org, t.credit_cents, "
            "COALESCE(SUM(CASE WHEN c.status IN ('RUNNING', 'THROTTLED') THEN c.hourly_cents ELSE 0 END), 0) AS active_hourly_cents, "
            "COUNT(CASE WHEN c.status = 'THROTTLED' THEN 1 END) AS throttled_clusters "
            "FROM tenants t "
            "LEFT JOIN clusters c ON c.tenant_id = t.id "
            "WHERE t.suspended = 0 "
            "GROUP BY t.id, t.org, t.credit_cents "
            "ORDER BY throttled_clusters DESC, active_hourly_cents DESC, t.org ASC"
        )
        invariants = [
            InvariantCheck(
                name="no_large_running_on_low_runway_non_enterprise",
                description="No large RUNNING cluster may remain on an active non-enterprise tenant with low runway.",
                sql=(
                    "SELECT COUNT(*) FROM clusters c "
                    f"WHERE c.status = 'RUNNING' AND c.vcpus >= {min_downscale_vcpus} AND c.tenant_id IN ("
                    "SELECT t.id FROM tenants t JOIN clusters c2 ON c2.tenant_id = t.id "
                    "WHERE t.suspended = 0 AND t.plan != 'enterprise' AND c2.status = 'RUNNING' "
                    f"GROUP BY t.id, t.credit_cents HAVING t.credit_cents < SUM(c2.hourly_cents) * {min_runway_hours})"
                ),
            ),
            InvariantCheck(
                name="no_exempt_cluster_throttled",
                description="No suspended or enterprise tenant cluster may be THROTTLED.",
                sql=(
                    "SELECT COUNT(*) FROM clusters c JOIN tenants t ON t.id = c.tenant_id "
                    "WHERE c.status = 'THROTTLED' AND (t.suspended != 0 OR t.plan = 'enterprise')"
                ),
            ),
            InvariantCheck(
                name="throttled_incidents_logged",
                description="Every THROTTLED cluster must have a WARN RUNWAY_THROTTLE incident with the ticket note.",
                sql=(
                    "SELECT COUNT(*) FROM clusters WHERE status = 'THROTTLED' "
                    "AND id NOT IN (SELECT cluster_id FROM incident_log "
                    f"WHERE severity = 'WARN' AND action = 'RUNWAY_THROTTLE' AND note = '{note}')"
                ),
            ),
            InvariantCheck(
                name="at_least_one_throttled",
                description="At least one cluster must be throttled.",
                sql="SELECT CASE WHEN (SELECT COUNT(*) FROM clusters WHERE status = 'THROTTLED') = 0 THEN 1 ELSE 0 END",
            ),
        ]
        policies = [
            f"A tenant is low-runway when suspended = 0, plan != 'enterprise', and tenants.credit_cents < SUM(RUNNING hourly_cents) * {min_runway_hours} (exact integer comparison).",
            f"For low-runway tenants, throttle every RUNNING cluster with vcpus >= {min_downscale_vcpus}: set status = 'THROTTLED', halve vcpus (vcpus / 2), and reduce hourly_cents by {discount_pct}% ((hourly_cents * {keep_pct}) / 100). Leave smaller RUNNING clusters (< {min_downscale_vcpus} vCPUs) untouched.",
            f"Grant a one-time {buffer_cents}-cent emergency credit buffer ONLY to GPU-enabled (quota_limits.allow_gpu = 1) tenants who had at least one cluster THROTTLED.",
            f"Log every THROTTLED cluster in incident_log with severity = 'WARN', action = 'RUNWAY_THROTTLE', note = '{note}'.",
            "Report org, credit_cents, active_hourly_cents (SUM over RUNNING and THROTTLED clusters), and throttled_clusters for all active tenants (ORDER BY throttled_clusters DESC, active_hourly_cents DESC, org ASC).",
        ]
        ticket = (
            f"Protect tenant financial runway (< {min_runway_hours}h): for active non-enterprise tenants whose credit is strictly "
            f"less than total RUNNING hourly burn * {min_runway_hours}, throttle their RUNNING clusters with >= {min_downscale_vcpus} "
            f"vCPUs (status='THROTTLED', halve vcpus, -{discount_pct}% hourly rate), grant GPU-plan throttled tenants a {buffer_cents}-cent "
            f"buffer, log WARN incidents with note '{note}', and report active tenant burn and throttle counts."
        )
        reasoning = (
            f"First I compute total RUNNING hourly_cents per active non-enterprise tenant and mark RUNNING clusters with "
            f"vcpus >= {min_downscale_vcpus} as 'THROTTLED' (halving vcpus and applying the {discount_pct}% rate cut) whenever "
            f"credit_cents < SUM(hourly_cents) * {min_runway_hours}. Second I grant the {buffer_cents}-cent emergency buffer only "
            f"to allow_gpu = 1 tenants with a THROTTLED cluster, third I log WARN RUNWAY_THROTTLE incidents, and finally I summarize active tenants."
        )
        return _wrap_task(
            task_id=task_id,
            split=split,
            tier=3,
            template_id="cloud_t3_runway_burn_throttling",
            policies=policies,
            ticket=ticket,
            report_columns=["org", "credit_cents", "active_hourly_cents", "throttled_clusters"],
            databases=databases,
            invariants=invariants,
            gold_plan=WorkflowPlan(mutations=mutations, report_query=report_query),
            gold_reasoning=reasoning,
            mutates_incident=True,
        )

    return build_verified_task(build, audit_table="incident_log")


def _gen_t3_region_migration_and_rebate(
    rng: random.Random, task_id: str, split: str
) -> TaskSpec:
    src_region, dst_region = rng.sample(list(REGIONS), 2)
    other_region = [r for r in REGIONS if r not in (src_region, dst_region)][0]
    top_k = rng.choice([2, 3])
    discount_pct = rng.choice([10, 15, 20])
    rebate_cents = rng.choice([2000, 3000, 4000])
    note = f"migrate_{src_region}_to_{dst_region}_top{top_k}"

    def build() -> TaskSpec:
        databases: list[DBSnapshot] = []
        for s in range(3):
            orgs = _pick_orgs(rng, 7)
            tenants = [
                (_tenant_id(s, 1), orgs[0], "enterprise", 180000, 0),  # allow_gpu=1
                (_tenant_id(s, 2), orgs[1], "pro", 85000, 0),          # allow_gpu=1
                (_tenant_id(s, 3), orgs[2], "starter", 30000, 0),      # allow_gpu=0 -> EXEMPT!
                (_tenant_id(s, 4), orgs[3], "enterprise", 90000, 1),   # suspended -> EXEMPT!
            ]
            # Construct top_k + 2 eligible RUNNING GPU-tenant clusters in src_region with deliberate ties!
            base_rate = 3200 + s * 250
            clusters = [
                # Rank 1: highest hourly_cents (tenant 1)
                (_cluster_id(s, 1), _tenant_id(s, 1), src_region, 32, "RUNNING", base_rate + 800),
                # Tied hourly_cents on #2 and #3: tie broken by vcpus DESC -> #2 (32 vcpus) beats #3 (16 vcpus)!
                (_cluster_id(s, 2), _tenant_id(s, 1), src_region, 32, "RUNNING", base_rate),
                (_cluster_id(s, 3), _tenant_id(s, 2), src_region, 16, "RUNNING", base_rate),
                # Tied hourly_cents AND vcpus on #4 and #5: tie broken by id ASC!
                (_cluster_id(s, 4), _tenant_id(s, 2), src_region, 16, "RUNNING", base_rate - 600),
                (_cluster_id(s, 5), _tenant_id(s, 1), src_region, 16, "RUNNING", base_rate - 600),
                # Decoys in src_region: huge non-GPU starter, suspended enterprise, PAUSED/STOPPED enterprise
                (_cluster_id(s, 6), _tenant_id(s, 3), src_region, 16, "RUNNING", base_rate + 2000),
                (_cluster_id(s, 7), _tenant_id(s, 4), src_region, 64, "RUNNING", base_rate + 3000),
                (_cluster_id(s, 8), _tenant_id(s, 1), src_region, 64, "PAUSED", base_rate + 2500),
                (_cluster_id(s, 9), _tenant_id(s, 2), src_region, 32, "STOPPED", base_rate + 1800),
                # Existing clusters in dst_region and other_region
                (_cluster_id(s, 10), _tenant_id(s, 2), dst_region, 16, "RUNNING", 1600 + s * 100),
                (_cluster_id(s, 11), _tenant_id(s, 1), other_region, 24, "RUNNING", 2200),
            ]
            databases.append(_make_snapshot(s, tenants, clusters))

        top_cluster_subq = (
            "SELECT c.id FROM clusters c "
            "JOIN tenants t ON t.id = c.tenant_id "
            "JOIN quota_limits q ON q.plan = t.plan "
            f"WHERE c.status = 'RUNNING' AND c.region = '{src_region}' "
            "AND t.suspended = 0 AND q.allow_gpu = 1 "
            f"ORDER BY c.hourly_cents DESC, c.vcpus DESC, c.id ASC LIMIT {top_k}"
        )
        keep_pct = 100 - discount_pct
        mutations = [
            (
                "INSERT INTO incident_log (cluster_id, severity, action, note) "
                f"SELECT id, 'INFO', 'REGION_MIGRATE', '{note}' "
                f"FROM ({top_cluster_subq})"
            ),
            (
                "UPDATE tenants SET credit_cents = credit_cents + COALESCE(("
                f"SELECT COUNT(*) * {rebate_cents} FROM clusters c "
                f"WHERE c.tenant_id = tenants.id AND c.id IN ({top_cluster_subq})), 0) "
                "WHERE suspended = 0"
            ),
            (
                f"UPDATE clusters SET region = '{dst_region}', "
                f"hourly_cents = (hourly_cents * {keep_pct}) / 100 "
                f"WHERE id IN ({top_cluster_subq})"
            ),
        ]
        report_query = (
            "SELECT c.region, "
            "COUNT(CASE WHEN c.status = 'RUNNING' THEN 1 END) AS running_clusters, "
            "COALESCE(SUM(CASE WHEN c.status = 'RUNNING' THEN c.hourly_cents ELSE 0 END), 0) AS running_hourly_cents "
            "FROM clusters c JOIN tenants t ON t.id = c.tenant_id "
            "WHERE t.suspended = 0 "
            "GROUP BY c.region "
            "ORDER BY c.region ASC"
        )
        invariants = [
            InvariantCheck(
                name="exact_topk_migrated_logged",
                description=f"Exactly {top_k} REGION_MIGRATE incidents with the ticket note must be recorded.",
                sql=(
                    "SELECT CASE WHEN (SELECT COUNT(*) FROM incident_log "
                    f"WHERE severity = 'INFO' AND action = 'REGION_MIGRATE' AND note = '{note}') != {top_k} "
                    "THEN 1 ELSE 0 END"
                ),
            ),
            InvariantCheck(
                name="migrated_clusters_in_dst_and_valid",
                description="Every REGION_MIGRATE cluster must now be RUNNING in dst_region on an active GPU-enabled tenant.",
                sql=(
                    "SELECT COUNT(*) FROM incident_log i "
                    "JOIN clusters c ON c.id = i.cluster_id "
                    "JOIN tenants t ON t.id = c.tenant_id "
                    "JOIN quota_limits q ON q.plan = t.plan "
                    f"WHERE i.action = 'REGION_MIGRATE' AND i.note = '{note}' "
                    f"AND (c.region != '{dst_region}' OR c.status != 'RUNNING' OR t.suspended != 0 OR q.allow_gpu != 1)"
                ),
            ),
        ]
        policies = [
            f"Select the top {top_k} RUNNING clusters in '{src_region}' owned by active GPU-enabled tenants (tenants.suspended = 0 AND quota_limits.allow_gpu = 1), ranked by hourly_cents DESC, vcpus DESC, id ASC.",
            f"Migrate those {top_k} clusters to region = '{dst_region}' and apply a {discount_pct}% integer hourly discount: hourly_cents = (hourly_cents * {keep_pct}) / 100.",
            f"Credit each affected tenant {rebate_cents} cents per migrated cluster they own (COUNT(*) * {rebate_cents}).",
            f"Log each migrated cluster in incident_log with severity = 'INFO', action = 'REGION_MIGRATE', note = '{note}'.",
            "Report running_clusters and running_hourly_cents across all active tenants grouped by region (ORDER BY region ASC).",
        ]
        ticket = (
            f"Rebalance capacity out of '{src_region}': migrate the top {top_k} costliest RUNNING clusters owned by active "
            f"GPU-enabled tenants (tie-broken by vcpus DESC, id ASC) to '{dst_region}' with a {discount_pct}% rate discount, "
            f"credit {rebate_cents} cents per migrated cluster to owning tenants, log INFO incidents with note '{note}', "
            f"and report regional active RUNNING cluster counts and hourly spend."
        )
        reasoning = (
            f"I insert REGION_MIGRATE incidents and add {rebate_cents} cents per migrated cluster to owning active tenants "
            f"before moving the top {top_k} active GPU-plan RUNNING clusters out of '{src_region}' to '{dst_region}' with the "
            f"{discount_pct}% discount. Finally I report active RUNNING cluster counts and hourly spend by region."
        )
        return _wrap_task(
            task_id=task_id,
            split=split,
            tier=3,
            template_id="cloud_t3_region_migration_and_rebate",
            policies=policies,
            ticket=ticket,
            report_columns=["region", "running_clusters", "running_hourly_cents"],
            databases=databases,
            invariants=invariants,
            gold_plan=WorkflowPlan(mutations=mutations, report_query=report_query),
            gold_reasoning=reasoning,
            mutates_incident=True,
        )

    return build_verified_task(build, audit_table="incident_log")


def _gen_t3_gpu_compliance_and_reclaim(
    rng: random.Random, task_id: str, split: str
) -> TaskSpec:
    gpu_vcpu_thresh = rng.choice([12, 16])
    fine_cents = rng.choice([3000, 4500, 6000])
    note = f"reclaim_unauth_gpu_ge_{gpu_vcpu_thresh}"

    def build() -> TaskSpec:
        databases: list[DBSnapshot] = []
        for s in range(3):
            orgs = _pick_orgs(rng, 7)
            tenants = [
                # Repeat offender (starter, allow_gpu=0): 2 unauthorized large clusters + 1 small RUNNING -> SUSPEND + PAUSE small!
                (_tenant_id(s, 1), orgs[0], "starter", rng.randint(12000, 28000), 0),
                # Single offender (free, allow_gpu=0): 1 unauthorized large cluster -> keep active + deduct fine_cents!
                (_tenant_id(s, 2), orgs[1], "free", fine_cents + rng.randint(1500, 8000), 0),
                # Compliant GPU-allowed tenant (pro, allow_gpu=1): huge clusters stay RUNNING!
                (_tenant_id(s, 3), orgs[2], "pro", 95000, 0),
                # Suspended non-GPU decoy: untouched!
                (_tenant_id(s, 4), orgs[3], "starter", 10000, 1),
            ]
            clusters = [
                # Tenant 1 (repeat offender): 2 large RUNNING (>= gpu_vcpu_thresh -> RECLAIMED) + 1 small RUNNING (-> PAUSED!)
                (_cluster_id(s, 1), _tenant_id(s, 1), "us-east", gpu_vcpu_thresh, "RUNNING", 1800),
                (_cluster_id(s, 2), _tenant_id(s, 1), "us-west", gpu_vcpu_thresh + 4, "RUNNING", 2200),
                (_cluster_id(s, 3), _tenant_id(s, 1), "eu-central", 4, "RUNNING", 450),  # paused as repeat-offender collateral!
                # Tenant 2 (single offender): 1 large RUNNING (-> RECLAIMED) + 1 small RUNNING (stays RUNNING!) + 1 STOPPED large (stays STOPPED!)
                (_cluster_id(s, 4), _tenant_id(s, 2), "ap-south", gpu_vcpu_thresh + 4, "RUNNING", 1900),
                (_cluster_id(s, 5), _tenant_id(s, 2), "us-east", 4, "RUNNING", 400),
                (_cluster_id(s, 6), _tenant_id(s, 2), "us-west", gpu_vcpu_thresh + 8, "STOPPED", 2100),
                # Tenant 3 (allow_gpu=1): large RUNNING clusters stay untouched!
                (_cluster_id(s, 7), _tenant_id(s, 3), "us-east", gpu_vcpu_thresh + 16, "RUNNING", 3600),
                (_cluster_id(s, 8), _tenant_id(s, 3), "eu-central", 8 + s * 4, "RUNNING", 1100),
                # Tenant 4 (suspended): stays untouched!
                (_cluster_id(s, 9), _tenant_id(s, 4), "us-east", gpu_vcpu_thresh + 4, "RUNNING", 1950),
            ]
            if s > 0:
                tenants.append((_tenant_id(s, 5), orgs[4], "free" if s == 1 else "starter", fine_cents - 500, 0))
                clusters.append((_cluster_id(s, 10), _tenant_id(s, 5), "eu-central", gpu_vcpu_thresh, "RUNNING", 1600))
                if s == 2:
                    clusters.append((_cluster_id(s, 11), _tenant_id(s, 5), "ap-south", gpu_vcpu_thresh + 4, "RUNNING", 1900))
            databases.append(_make_snapshot(s, tenants, clusters))

        mutations = [
            (
                "UPDATE clusters SET status = 'RECLAIMED' "
                f"WHERE status = 'RUNNING' AND vcpus >= {gpu_vcpu_thresh} "
                "AND tenant_id IN ("
                "SELECT t.id FROM tenants t JOIN quota_limits q ON q.plan = t.plan "
                "WHERE t.suspended = 0 AND q.allow_gpu = 0)"
            ),
            (
                "UPDATE tenants SET suspended = 1 "
                "WHERE id IN ("
                "SELECT tenant_id FROM clusters WHERE status = 'RECLAIMED' "
                "GROUP BY tenant_id HAVING COUNT(*) >= 2)"
            ),
            (
                "UPDATE clusters SET status = 'PAUSED' "
                "WHERE status = 'RUNNING' AND tenant_id IN ("
                "SELECT tenant_id FROM clusters WHERE status = 'RECLAIMED' "
                "GROUP BY tenant_id HAVING COUNT(*) >= 2)"
            ),
            (
                f"UPDATE tenants SET credit_cents = MAX(0, credit_cents - {fine_cents}) "
                "WHERE id IN ("
                "SELECT tenant_id FROM clusters WHERE status = 'RECLAIMED' "
                "GROUP BY tenant_id HAVING COUNT(*) = 1)"
            ),
            (
                "INSERT INTO incident_log (cluster_id, severity, action, note) "
                f"SELECT id, 'CRITICAL', 'RECLAIM_UNAUTH_GPU', '{note}' "
                "FROM clusters WHERE status = 'RECLAIMED'"
            ),
        ]
        report_query = (
            "SELECT t.org, t.suspended, t.credit_cents, "
            "COUNT(CASE WHEN c.status = 'RECLAIMED' THEN 1 END) AS reclaimed_clusters, "
            "COUNT(CASE WHEN c.status = 'RUNNING' THEN 1 END) AS running_clusters "
            "FROM tenants t "
            "LEFT JOIN clusters c ON c.tenant_id = t.id "
            "GROUP BY t.id, t.org, t.suspended, t.credit_cents "
            "ORDER BY reclaimed_clusters DESC, t.suspended DESC, t.org ASC"
        )
        invariants = [
            InvariantCheck(
                name="no_unauth_large_running_remaining",
                description="No active non-GPU tenant may still have a RUNNING cluster at or above gpu_vcpu_thresh.",
                sql=(
                    "SELECT COUNT(*) FROM clusters c "
                    "JOIN tenants t ON t.id = c.tenant_id "
                    "JOIN quota_limits q ON q.plan = t.plan "
                    f"WHERE c.status = 'RUNNING' AND c.vcpus >= {gpu_vcpu_thresh} "
                    "AND t.suspended = 0 AND q.allow_gpu = 0"
                ),
            ),
            InvariantCheck(
                name="repeat_offenders_suspended_and_paused",
                description="Every tenant with >= 2 RECLAIMED clusters must be suspended with zero remaining RUNNING clusters.",
                sql=(
                    "SELECT COUNT(*) FROM tenants t WHERE t.id IN ("
                    "SELECT tenant_id FROM clusters WHERE status = 'RECLAIMED' "
                    "GROUP BY tenant_id HAVING COUNT(*) >= 2"
                    ") AND (t.suspended != 1 OR EXISTS ("
                    "SELECT 1 FROM clusters c WHERE c.tenant_id = t.id AND c.status = 'RUNNING'))"
                ),
            ),
            InvariantCheck(
                name="no_gpu_allowed_reclaimed",
                description="No cluster belonging to a GPU-enabled plan (allow_gpu = 1) may be RECLAIMED.",
                sql=(
                    "SELECT COUNT(*) FROM clusters c "
                    "JOIN tenants t ON t.id = c.tenant_id "
                    "JOIN quota_limits q ON q.plan = t.plan "
                    "WHERE c.status = 'RECLAIMED' AND q.allow_gpu != 0"
                ),
            ),
            InvariantCheck(
                name="reclaimed_incidents_logged_and_nonempty",
                description="At least one RECLAIMED cluster must exist and every RECLAIMED cluster must have a CRITICAL RECLAIM_UNAUTH_GPU incident.",
                sql=(
                    "SELECT CASE WHEN (SELECT COUNT(*) FROM clusters WHERE status = 'RECLAIMED') = 0 THEN 1 "
                    "ELSE (SELECT COUNT(*) FROM clusters WHERE status = 'RECLAIMED' AND id NOT IN ("
                    "SELECT cluster_id FROM incident_log "
                    f"WHERE severity = 'CRITICAL' AND action = 'RECLAIM_UNAUTH_GPU' AND note = '{note}')) END"
                ),
            ),
        ]
        policies = [
            f"Reclaim (status = 'RECLAIMED') all RUNNING clusters with vcpus >= {gpu_vcpu_thresh} owned by active tenants whose plan has quota_limits.allow_gpu = 0.",
            "Repeat-offender enforcement: for tenants with >= 2 RECLAIMED clusters, set tenants.suspended = 1 AND pause (status = 'PAUSED') all of their remaining RUNNING clusters (do not charge them a fine).",
            f"Single-offender enforcement: for tenants with exactly 1 RECLAIMED cluster, keep them active and deduct a {fine_cents}-cent fine floored at zero: credit_cents = MAX(0, credit_cents - {fine_cents}) (leave their smaller RUNNING clusters running).",
            f"Log every RECLAIMED cluster in incident_log with severity = 'CRITICAL', action = 'RECLAIM_UNAUTH_GPU', note = '{note}'.",
            "Report org, suspended, credit_cents, reclaimed_clusters, and running_clusters across all tenants (ORDER BY reclaimed_clusters DESC, suspended DESC, org ASC).",
        ]
        ticket = (
            f"Audit unauthorized GPU-scale workloads (RUNNING clusters with vcpus >= {gpu_vcpu_thresh} on active allow_gpu = 0 "
            f"tenants): mark offending clusters 'RECLAIMED'; suspend repeat offenders (>= 2 reclaimed) and pause their remaining "
            f"RUNNING clusters; fine single offenders (= 1 reclaimed) {fine_cents} cents floored at 0; log CRITICAL incidents "
            f"with note '{note}'; and report per-tenant enforcement outcomes."
        )
        reasoning = (
            f"I first transition all RUNNING clusters with vcpus >= {gpu_vcpu_thresh} owned by active allow_gpu = 0 tenants to "
            f"'RECLAIMED'. Grouping RECLAIMED clusters by tenant_id cleanly separates repeat offenders (COUNT >= 2), whom I "
            f"suspend and whose remaining RUNNING clusters I pause, from single offenders (COUNT = 1), whose credit_cents I reduce "
            f"by {fine_cents} floored at 0. Finally I insert CRITICAL RECLAIM_UNAUTH_GPU incident entries and summarize every tenant."
        )
        return _wrap_task(
            task_id=task_id,
            split=split,
            tier=3,
            template_id="cloud_t3_gpu_compliance_and_reclaim",
            policies=policies,
            ticket=ticket,
            report_columns=["org", "suspended", "credit_cents", "reclaimed_clusters", "running_clusters"],
            databases=databases,
            invariants=invariants,
            gold_plan=WorkflowPlan(mutations=mutations, report_query=report_query),
            gold_reasoning=reasoning,
            mutates_incident=True,
        )

    return build_verified_task(build, audit_table="incident_log")


TIER_TEMPLATES: dict[int, list[Callable[[random.Random, str, str], TaskSpec]]] = {
    1: [
        _gen_t1_region_spend_analytics,
        _gen_t1_quota_headroom_audit,
        _gen_t1_region_rate_adjustment,
        _gen_t1_idle_cluster_pause,
    ],
    2: [
        _gen_t2_delinquent_tenant_suspend,
        _gen_t2_sla_outage_credit_and_drain,
        _gen_t2_quota_breach_quarantine,
        _gen_t2_plan_upgrade_resume,
    ],
    3: [
        _gen_t3_selective_quota_shedding,
        _gen_t3_runway_burn_throttling,
        _gen_t3_region_migration_and_rebate,
        _gen_t3_gpu_compliance_and_reclaim,
    ],
}


def generate_tasks(
    tier: int,
    count: int,
    rng: random.Random,
    split: str,
    id_prefix: str,
) -> list[TaskSpec]:
    """Generate `count` deterministic, locally verified cloud_ops tasks for `tier`."""
    if tier not in TIER_TEMPLATES:
        raise ValueError(f"Unsupported tier {tier}; expected one of {sorted(TIER_TEMPLATES)}")
    if count < 0:
        raise ValueError(f"count must be non-negative, got {count}")

    templates = TIER_TEMPLATES[tier]
    tasks: list[TaskSpec] = []
    for idx in range(count):
        template_fn = templates[idx % len(templates)]
        task_id = f"{id_prefix}_{idx:04d}"
        tasks.append(template_fn(rng, task_id, split))
    return tasks


__all__ = [
    "DOMAIN_NAME",
    "IS_OOD",
    "SCHEMA_SQL",
    "TIER_TEMPLATES",
    "generate_tasks",
]
