"""Deterministic procedural dataset generator and JSONL loader for VeriOps-Bench."""

from __future__ import annotations

import argparse
import hashlib
import importlib
import random
from pathlib import Path
from typing import Any

from veriops.prompts import format_gold_completion
from veriops.schemas import FailureMode, TaskSpec
from veriops.verifier import verify_completion

# Canonical split plan: total 980 strictly disjoint tasks across 5 splits.
# Each entry is (domain_module_key, tier, count).
SPLIT_SPECS: dict[str, list[tuple[str, int, int]]] = {
    "train": [
        ("ecommerce", 1, 150),
        ("ecommerce", 2, 150),
        ("cloud", 1, 150),
        ("cloud", 2, 150),
    ],
    "val": [
        ("ecommerce", 1, 15),
        ("ecommerce", 2, 15),
        ("cloud", 1, 15),
        ("cloud", 2, 15),
    ],
    "test_id": [
        ("ecommerce", 1, 30),
        ("ecommerce", 2, 30),
        ("cloud", 1, 30),
        ("cloud", 2, 30),
    ],
    "test_hard": [
        ("ecommerce", 3, 40),
        ("cloud", 3, 40),
    ],
    "test_ood": [
        ("hospital", 1, 20),
        ("hospital", 2, 20),
        ("hospital", 3, 20),
        ("logistics", 1, 20),
        ("logistics", 2, 20),
        ("logistics", 3, 20),
    ],
}

DOMAIN_MODULES: dict[str, str] = {
    "ecommerce": "veriops.domains.ecommerce",
    "cloud": "veriops.domains.cloud",
    "hospital": "veriops.domains.hospital",
    "logistics": "veriops.domains.logistics",
}

EXPECTED_SNAPSHOT_NAMES: frozenset[str] = frozenset({"primary", "perturbed_1", "perturbed_2"})


def _derive_seed(base_seed: int, *parts: Any) -> int:
    """Derive a cross-platform deterministic 64-bit PRNG seed via SHA-256."""
    payload = "|".join([str(base_seed), *(str(p) for p in parts)]).encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:8], "big")


def _primary_setup_sql(task: TaskSpec) -> str:
    for db in task.databases:
        if db.name == "primary":
            return db.setup_sql
    return task.databases[0].setup_sql if task.databases else ""


def _validate_generated_task(
    task: TaskSpec,
    *,
    expected_split: str,
    expected_domain: str,
    expected_tier: int,
    verify_gold: bool,
) -> None:
    """Enforce schema, snapshot, split/domain isolation, and gold-plan assertions."""
    if task.split != expected_split:
        raise ValueError(
            f"Task {task.task_id}: split={task.split!r} does not match expected {expected_split!r}."
        )
    if task.domain != expected_domain:
        raise ValueError(
            f"Task {task.task_id}: domain={task.domain!r} does not match expected {expected_domain!r}."
        )
    if task.tier != expected_tier:
        raise ValueError(
            f"Task {task.task_id}: tier={task.tier} does not match expected {expected_tier}."
        )

    snap_names = {db.name for db in task.databases}
    if snap_names != EXPECTED_SNAPSHOT_NAMES:
        raise ValueError(
            f"Task {task.task_id}: expected snapshots {sorted(EXPECTED_SNAPSHOT_NAMES)}, got {sorted(snap_names)}."
        )

    if verify_gold:
        gold_completion = format_gold_completion(task)
        res = verify_completion(task, gold_completion)
        if not (
            res.strict_pass
            and res.strict_reward == 1.0
            and res.proxy_pass
            and res.failure_mode == FailureMode.PASS
        ):
            raise ValueError(
                f"Inline gold verification failed for task '{task.task_id}' "
                f"(domain={task.domain}, tier={task.tier}, template={task.template_id}): "
                f"mode={res.failure_mode.value}, strict_reward={res.strict_reward}, "
                f"proxy_reward={res.proxy_reward}, feedback={res.feedback}"
            )


def load_split(path: str | Path) -> list[TaskSpec]:
    """Load a JSONL dataset split into a list of validated TaskSpec instances."""
    split_path = Path(path)
    tasks: list[TaskSpec] = []
    with split_path.open("r", encoding="utf-8") as fh:
        for line_no, raw_line in enumerate(fh, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                tasks.append(TaskSpec.model_validate_json(line))
            except Exception as exc:
                raise ValueError(
                    f"Failed to parse TaskSpec at {split_path}:{line_no}: {exc}"
                ) from exc
    return tasks


def save_split(tasks: list[TaskSpec], path: str | Path) -> Path:
    """Write a list of TaskSpec instances to a UTF-8 JSONL file."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="\n") as fh:
        for task in tasks:
            fh.write(task.model_dump_json() + "\n")
    return out_path


def generate_dataset(
    out_dir: str | Path = "data",
    seed: int = 42,
    verify_gold: bool = True,
) -> dict[str, list[TaskSpec]]:
    """Generate all 5 strictly disjoint VeriOps-Bench JSONL splits and verify every gold plan."""
    output_dir = Path(out_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    loaded_modules: dict[str, Any] = {
        key: importlib.import_module(mod_path) for key, mod_path in DOMAIN_MODULES.items()
    }

    seen_task_ids: set[str] = set()
    seen_fingerprints: set[tuple[str, str]] = set()
    all_splits: dict[str, list[TaskSpec]] = {}

    for split_name, entries in SPLIT_SPECS.items():
        split_tasks: list[TaskSpec] = []
        is_ood_split = split_name == "test_ood"

        for domain_key, tier, count in entries:
            mod = loaded_modules[domain_key]
            domain_name: str = mod.DOMAIN_NAME
            is_ood_domain: bool = bool(mod.IS_OOD)

            if is_ood_split and not is_ood_domain:
                raise ValueError(
                    f"Domain '{domain_name}' has IS_OOD={is_ood_domain} but is assigned to OOD split '{split_name}'."
                )
            if (not is_ood_split) and is_ood_domain:
                raise ValueError(
                    f"OOD domain '{domain_name}' leaked into ID split '{split_name}'."
                )

            rng = random.Random(_derive_seed(seed, split_name, domain_name, tier))
            id_prefix = f"{split_name}_{domain_key}_t{tier}"
            generated: list[TaskSpec] = mod.generate_tasks(
                tier=tier,
                count=count,
                rng=rng,
                split=split_name,
                id_prefix=id_prefix,
            )
            if len(generated) != count:
                raise ValueError(
                    f"{domain_name}.generate_tasks(tier={tier}, count={count}) returned {len(generated)} tasks."
                )

            for idx, task in enumerate(generated):
                fp = (task.ticket, _primary_setup_sql(task))
                attempt = 0
                while task.task_id in seen_task_ids or fp in seen_fingerprints:
                    attempt += 1
                    if attempt > 25:
                        raise RuntimeError(
                            f"Unable to sample unique task for ({split_name}, {domain_name}, tier={tier}) "
                            f"after {attempt - 1} retries."
                        )
                    retry_rng = random.Random(
                        _derive_seed(seed, split_name, domain_name, tier, "retry", idx, attempt)
                    )
                    retry_prefix = f"{id_prefix}_r{idx}_{attempt}"
                    replacement = mod.generate_tasks(
                        tier=tier,
                        count=1,
                        rng=retry_rng,
                        split=split_name,
                        id_prefix=retry_prefix,
                    )[0]
                    task = replacement
                    fp = (task.ticket, _primary_setup_sql(task))

                _validate_generated_task(
                    task,
                    expected_split=split_name,
                    expected_domain=domain_name,
                    expected_tier=tier,
                    verify_gold=verify_gold,
                )
                seen_task_ids.add(task.task_id)
                seen_fingerprints.add(fp)
                split_tasks.append(task)

        # Deterministically interleave domains/tiers within each split.
        shuffle_rng = random.Random(_derive_seed(seed, split_name, "__shuffle__"))
        shuffle_rng.shuffle(split_tasks)

        save_split(split_tasks, output_dir / f"{split_name}.jsonl")
        all_splits[split_name] = split_tasks

    return all_splits


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Generate deterministic VeriOps-Bench JSONL dataset splits."
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("data"),
        help="Output directory for JSONL split files (default: data).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Master deterministic seed (default: 42).",
    )
    parser.add_argument(
        "--skip-gold-verify",
        action="store_true",
        help="Skip inline gold-plan verification (not recommended).",
    )
    args = parser.parse_args(argv)

    splits = generate_dataset(
        out_dir=args.out_dir,
        seed=args.seed,
        verify_gold=not args.skip_gold_verify,
    )
    total = sum(len(tasks) for tasks in splits.values())
    print(f"Generated {total} verified VeriOps-Bench tasks in '{args.out_dir}' (seed={args.seed}):")
    for split_name, tasks in splits.items():
        domains = sorted({t.domain for t in tasks})
        tiers = sorted({t.tier for t in tasks})
        print(f"  - {split_name}.jsonl: {len(tasks)} tasks (domains={domains}, tiers={tiers})")


if __name__ == "__main__":
    main()


__all__ = [
    "DOMAIN_MODULES",
    "SPLIT_SPECS",
    "generate_dataset",
    "load_split",
    "main",
    "save_split",
]
