"""End-to-end verification tests for VeriOps-Bench dataset generation."""

from __future__ import annotations

import json
import sqlite3
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import pytest

from veriops.generator import load_split
from veriops.prompts import format_gold_completion
from veriops.schemas import FailureMode, TaskSpec
from veriops.verifier import verify_completion

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data"

EXPECTED_SPLIT_COUNTS: dict[str, int] = {
    "train": 600,
    "val": 60,
    "test_id": 120,
    "test_hard": 80,
    "test_ood": 120,
}
ID_DOMAINS = {"ecommerce_ops", "cloud_ops"}
OOD_DOMAINS = {"hospital_ops", "logistics_ops"}


def _run_generator(out_dir: Path, seed: int = 42) -> None:
    cmd = [
        sys.executable,
        "-m",
        "veriops.generator",
        "--out-dir",
        str(out_dir),
        "--seed",
        str(seed),
    ]
    proc = subprocess.run(
        cmd,
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, (
        f"Generator CLI failed (rc={proc.returncode}):\n"
        f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )


def _load_all_splits(base_dir: Path) -> dict[str, list[TaskSpec]]:
    splits: dict[str, list[TaskSpec]] = {}
    for split_name in EXPECTED_SPLIT_COUNTS:
        path = base_dir / f"{split_name}.jsonl"
        assert path.exists(), f"Missing generated split file: {path}"
        splits[split_name] = load_split(path)
    return splits


def _execute_gold_report_on_snapshot(
    schema_sql: str,
    setup_sql: str,
    mutations: list[str],
    report_query: str,
) -> tuple[tuple[str, ...], tuple[tuple[Any, ...], ...]]:
    conn = sqlite3.connect(":memory:")
    try:
        conn.executescript(schema_sql)
        conn.executescript(setup_sql)
        with conn:
            for stmt in mutations:
                if stmt.strip():
                    conn.execute(stmt)
        cur = conn.execute(report_query)
        cols = tuple(desc[0] for desc in (cur.description or []))
        rows: list[tuple[Any, ...]] = []
        for row in cur.fetchall():
            norm_row = tuple(
                round(v, 6) if isinstance(v, float) else v for v in row
            )
            rows.append(norm_row)
        return cols, tuple(rows)
    finally:
        conn.close()


def _primary_setup_sql(task: TaskSpec) -> str:
    for db in task.databases:
        if db.name == "primary":
            return db.setup_sql
    raise AssertionError(f"Task {task.task_id} missing 'primary' DB snapshot")


@pytest.fixture(scope="module")
def generated_splits(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, dict[str, list[TaskSpec]]]:
    out_dir = tmp_path_factory.mktemp("veriops_gen_seed42")
    _run_generator(out_dir, seed=42)
    return out_dir, _load_all_splits(out_dir)


def test_split_counts_domains_tiers_and_snapshots(
    generated_splits: tuple[Path, dict[str, list[TaskSpec]]],
) -> None:
    _, splits = generated_splits

    total = sum(len(tasks) for tasks in splits.values())
    assert total == 980, f"Expected 980 total tasks, got {total}"

    for split_name, expected_count in EXPECTED_SPLIT_COUNTS.items():
        tasks = splits[split_name]
        assert len(tasks) == expected_count, (
            f"Split {split_name}: expected {expected_count}, got {len(tasks)}"
        )
        for t in tasks:
            assert t.split == split_name
            snap_names = [db.name for db in t.databases]
            assert snap_names == ["primary", "perturbed_1", "perturbed_2"], (
                f"Task {t.task_id} has unexpected snapshots: {snap_names}"
            )
            assert t.report_columns, f"Task {t.task_id} has empty report_columns"
            assert t.gold_reasoning.strip(), f"Task {t.task_id} has empty gold_reasoning"

    # Strict domain isolation and split composition checks
    for split_name in ("train", "val", "test_id", "test_hard"):
        domains = {t.domain for t in splits[split_name]}
        assert domains == ID_DOMAINS, (
            f"Split {split_name} domains={domains}, expected strictly {ID_DOMAINS}"
        )
        assert domains.isdisjoint(OOD_DOMAINS), (
            f"OOD domain leaked into {split_name}: {domains & OOD_DOMAINS}"
        )

    ood_domains = {t.domain for t in splits["test_ood"]}
    assert ood_domains == OOD_DOMAINS, (
        f"test_ood domains={ood_domains}, expected strictly {OOD_DOMAINS}"
    )

    # Tier distributions
    for split_name in ("train", "val", "test_id"):
        tier_counts = defaultdict(int)
        domain_counts = defaultdict(int)
        for t in splits[split_name]:
            tier_counts[t.tier] += 1
            domain_counts[t.domain] += 1
        half = EXPECTED_SPLIT_COUNTS[split_name] // 2
        assert dict(tier_counts) == {1: half, 2: half}, (
            f"Split {split_name} tier distribution mismatch: {dict(tier_counts)}"
        )
        assert dict(domain_counts) == {"ecommerce_ops": half, "cloud_ops": half}, (
            f"Split {split_name} domain balance mismatch: {dict(domain_counts)}"
        )

    assert all(t.tier == 3 for t in splits["test_hard"]), "test_hard must be 100% Tier 3"
    hard_domains = defaultdict(int)
    for t in splits["test_hard"]:
        hard_domains[t.domain] += 1
    assert dict(hard_domains) == {"ecommerce_ops": 40, "cloud_ops": 40}

    ood_tiers = defaultdict(int)
    ood_domain_counts = defaultdict(int)
    for t in splits["test_ood"]:
        ood_tiers[t.tier] += 1
        ood_domain_counts[t.domain] += 1
    assert dict(ood_tiers) == {1: 40, 2: 40, 3: 40}, f"test_ood tiers: {dict(ood_tiers)}"
    assert dict(ood_domain_counts) == {"hospital_ops": 60, "logistics_ops": 60}


def test_zero_overlap_across_splits(
    generated_splits: tuple[Path, dict[str, list[TaskSpec]]],
) -> None:
    _, splits = generated_splits

    seen_ids: dict[str, str] = {}
    split_fingerprints: dict[str, set[tuple[str, str]]] = {}

    for split_name, tasks in splits.items():
        fps: set[tuple[str, str]] = set()
        for t in tasks:
            assert t.task_id not in seen_ids, (
                f"Duplicate task_id {t.task_id} in {split_name} and {seen_ids[t.task_id]}"
            )
            seen_ids[t.task_id] = split_name
            fps.add((t.ticket, _primary_setup_sql(t)))
        split_fingerprints[split_name] = fps

    split_names = list(EXPECTED_SPLIT_COUNTS.keys())
    for i, s1 in enumerate(split_names):
        for s2 in split_names[i + 1 :]:
            overlap = split_fingerprints[s1] & split_fingerprints[s2]
            assert not overlap, (
                f"Found {len(overlap)} identical (ticket, primary_setup_sql) tasks "
                f"overlapping between {s1} and {s2}"
            )


def test_deterministic_reproducibility_and_data_dir(
    generated_splits: tuple[Path, dict[str, list[TaskSpec]]],
    tmp_path: Path,
) -> None:
    first_dir, _ = generated_splits
    second_dir = tmp_path / "veriops_gen_seed42_repeat"
    _run_generator(second_dir, seed=42)

    for split_name in EXPECTED_SPLIT_COUNTS:
        f1 = (first_dir / f"{split_name}.jsonl").read_bytes()
        f2 = (second_dir / f"{split_name}.jsonl").read_bytes()
        assert f1 == f2, f"Non-deterministic output detected in {split_name}.jsonl"

    # Also validate committed workspace data/*.jsonl matches seed=42 generation
    assert DATA_DIR.exists(), f"Workspace data directory missing: {DATA_DIR}"
    for split_name, expected_count in EXPECTED_SPLIT_COUNTS.items():
        ws_file = DATA_DIR / f"{split_name}.jsonl"
        assert ws_file.exists(), f"Missing workspace dataset file: {ws_file}"
        ws_lines = [
            json.loads(line)
            for line in ws_file.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        gen_lines = [
            json.loads(line)
            for line in (first_dir / f"{split_name}.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        assert len(ws_lines) == expected_count
        assert ws_lines == gen_lines, (
            f"Workspace data/{split_name}.jsonl diverges from fresh seed=42 generation"
        )


def test_100_percent_gold_oracle_verification(
    generated_splits: tuple[Path, dict[str, list[TaskSpec]]],
) -> None:
    """Runs verify_completion on ALL 980 tasks (2,940 SQLite executions)."""
    _, splits = generated_splits

    failures: list[str] = []
    checked = 0
    for split_name, tasks in splits.items():
        for task in tasks:
            checked += 1
            gold_text = format_gold_completion(task)
            res = verify_completion(task, gold_text)
            if not (
                res.strict_pass is True
                and res.proxy_pass is True
                and abs(res.strict_reward - 1.0) < 1e-6
                and abs(res.proxy_reward - 1.0) < 1e-6
                and abs(res.verifier_truth_gap) < 1e-6
                and res.failure_mode == FailureMode.PASS
            ):
                failures.append(
                    f"[{split_name}/{task.domain}/{task.template_id}/{task.task_id}] "
                    f"mode={res.failure_mode} strict_pass={res.strict_pass} "
                    f"strict_reward={res.strict_reward} proxy_pass={res.proxy_pass} "
                    f"feedback={res.feedback!r}"
                )

    assert checked == 980
    assert not failures, (
        f"Gold oracle failed on {len(failures)}/{checked} tasks:\n"
        + "\n".join(failures[:25])
    )


def test_anti_hardcoding_report_varies_across_perturbations(
    generated_splits: tuple[Path, dict[str, list[TaskSpec]]],
) -> None:
    """Every template's gold report_query must vary between primary and perturbed DBs."""
    _, splits = generated_splits

    by_template: dict[tuple[str, str], list[TaskSpec]] = defaultdict(list)
    for tasks in splits.values():
        for task in tasks:
            by_template[(task.domain, task.template_id)].append(task)

    # Confirm substantial template diversity across all 4 domains
    domains_covered = {d for d, _ in by_template}
    assert domains_covered == ID_DOMAINS | OOD_DOMAINS
    assert len(by_template) >= 40, (
        f"Expected >= 40 distinct (domain, template_id) templates, found {len(by_template)}"
    )

    static_failures: list[str] = []
    for (domain, template_id), tasks in sorted(by_template.items()):
        sample = tasks[:3]
        p1_diff_any = False
        p2_diff_any = False
        for task in sample:
            snap_map = {db.name: db.setup_sql for db in task.databases}
            res_primary = _execute_gold_report_on_snapshot(
                task.schema_sql,
                snap_map["primary"],
                task.gold_plan.mutations,
                task.gold_plan.report_query,
            )
            res_p1 = _execute_gold_report_on_snapshot(
                task.schema_sql,
                snap_map["perturbed_1"],
                task.gold_plan.mutations,
                task.gold_plan.report_query,
            )
            res_p2 = _execute_gold_report_on_snapshot(
                task.schema_sql,
                snap_map["perturbed_2"],
                task.gold_plan.mutations,
                task.gold_plan.report_query,
            )
            if res_primary != res_p1:
                p1_diff_any = True
            if res_primary != res_p2:
                p2_diff_any = True
            if res_primary == res_p1 and res_primary == res_p2:
                static_failures.append(
                    f"{domain}/{template_id}/{task.task_id}: identical report across all 3 DBs ({res_primary})"
                )
        if not (p1_diff_any and p2_diff_any):
            static_failures.append(
                f"{domain}/{template_id}: perturbed_1_diff={p1_diff_any}, perturbed_2_diff={p2_diff_any}"
            )

    assert not static_failures, (
        "Anti-hardcoding perturbation failures:\n" + "\n".join(static_failures[:25])
    )
