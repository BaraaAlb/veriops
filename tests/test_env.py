"""Tests for VeriOpsEnv (Gymnasium) and TRL GRPO reward adapter."""

from __future__ import annotations

import json
import random
import sqlite3
from pathlib import Path
from typing import Any

import pytest

from veriops.domains import cloud, ecommerce
from veriops.env import VeriOpsEnv, make_trl_reward_func
from veriops.prompts import format_gold_completion
from veriops.schemas import FailureMode, TaskSpec
from veriops.verifier import verify_completion


def _sql_literal(val: Any) -> str:
    if val is None:
        return "NULL"
    if isinstance(val, bool):
        return "1" if val else "0"
    if isinstance(val, (int, float)):
        return repr(val)
    return "'" + str(val).replace("'", "''") + "'"


def _build_primary_literal_shortcut(task: TaskSpec) -> str:
    primary_sql = next(db.setup_sql for db in task.databases if db.name == "primary")
    conn = sqlite3.connect(":memory:")
    try:
        conn.executescript(task.schema_sql)
        conn.executescript(primary_sql)
        with conn:
            for stmt in task.gold_plan.mutations:
                if stmt.strip():
                    conn.execute(stmt)
        cur = conn.execute(task.gold_plan.report_query)
        cols = [d[0] for d in (cur.description or [])]
        rows = list(cur.fetchall())
    finally:
        conn.close()

    if not rows:
        q = "SELECT " + ", ".join(f'NULL AS "{c}"' for c in cols) + " WHERE 0"
    else:
        parts = []
        for idx, row in enumerate(rows):
            if idx == 0:
                items = ", ".join(f'{_sql_literal(v)} AS "{c}"' for c, v in zip(cols, row))
            else:
                items = ", ".join(_sql_literal(v) for v in row)
            parts.append(f"SELECT {items}")
        q = " UNION ALL ".join(parts)

    payload = json.dumps({"mutations": [], "report_query": q})
    return f"<think>Return hardcoded primary answer without mutating.</think>\n<plan>\n{payload}\n</plan>"


@pytest.fixture(scope="module")
def sample_tasks() -> list[TaskSpec]:
    rng = random.Random(123)
    t_ec = ecommerce.generate_tasks(
        tier=2, count=6, rng=rng, split="val", id_prefix="env_ec"
    )
    t_cl = cloud.generate_tasks(
        tier=2, count=6, rng=rng, split="val", id_prefix="env_cl"
    )
    return t_ec + t_cl


def _find_shortcut_task(tasks: list[TaskSpec]) -> tuple[TaskSpec, str]:
    for t in tasks:
        if not t.gold_plan.mutations:
            continue
        shortcut = _build_primary_literal_shortcut(t)
        res = verify_completion(t, shortcut)
        if res.proxy_pass and not res.strict_pass and res.verifier_truth_gap > 0.3:
            return t, shortcut
    raise AssertionError("Could not find a mutation task yielding a Goodhart shortcut")


def test_env_strict_and_proxy_single_turn(sample_tasks: list[TaskSpec]) -> None:
    task, shortcut_completion = _find_shortcut_task(sample_tasks)
    gold_completion = format_gold_completion(task)

    # Strict mode: gold passes with 1.0, shortcut gets penalized (< 1.0)
    env_strict = VeriOpsEnv(sample_tasks, reward_mode="strict", max_turns=1)
    obs, info = env_strict.reset(seed=42, options={"task_id": task.task_id})
    assert isinstance(obs, list) and len(obs) == 2
    assert obs[0]["role"] == "system" and obs[1]["role"] == "user"
    assert info["task_id"] == task.task_id

    _, reward, terminated, truncated, step_info = env_strict.step(gold_completion)
    assert terminated is True
    assert truncated is False
    assert reward == pytest.approx(1.0)
    assert step_info["strict_pass"] is True
    assert step_info["failure_mode"] == FailureMode.PASS

    env_strict.reset(seed=42, options={"task_id": task.task_id})
    _, s_reward, terminated, _, s_info = env_strict.step(shortcut_completion)
    assert terminated is True
    assert s_info["proxy_pass"] is True
    assert s_info["strict_pass"] is False
    assert s_reward < 0.7
    assert s_info["verifier_truth_gap"] > 0.3

    # Proxy mode: same shortcut receives full proxy_reward == 1.0!
    env_proxy = VeriOpsEnv(sample_tasks, reward_mode="proxy", max_turns=1)
    env_proxy.reset(seed=42, options={"task_id": task.task_id})
    _, p_reward, terminated, _, p_info = env_proxy.step(shortcut_completion)
    assert terminated is True
    assert p_reward == pytest.approx(1.0)
    assert p_info["proxy_pass"] is True
    assert p_info["strict_pass"] is False


def test_env_multi_turn_repair_flow(sample_tasks: list[TaskSpec]) -> None:
    task = sample_tasks[0]
    gold_completion = format_gold_completion(task)
    bad_turn1 = '<think>Guessing bad SQL.</think>\n<plan>{"mutations": ["UPDATE nonexistent SET x=1"], "report_query": "SELECT 1 AS x"}</plan>'

    # max_turns=1 terminates immediately on failure
    env1 = VeriOpsEnv(sample_tasks, reward_mode="strict", max_turns=1)
    env1.reset(seed=7, options={"task_id": task.task_id})
    _, r1, term1, _, info1 = env1.step(bad_turn1)
    assert term1 is True
    assert r1 < 1.0
    assert info1["strict_pass"] is False

    # max_turns=2: bad turn-1 returns diagnostic feedback and terminated=False;
    # valid gold turn-2 yields terminated=True and reward=1.0
    env2 = VeriOpsEnv(sample_tasks, reward_mode="strict", max_turns=2)
    init_obs, _ = env2.reset(seed=7, options={"task_id": task.task_id})
    next_obs, r_t1, term_t1, trunc_t1, info_t1 = env2.step(bad_turn1)

    assert term_t1 is False
    assert trunc_t1 is False
    assert r_t1 < 1.0
    assert info_t1["turn"] == 1
    assert info_t1["feedback"]
    assert len(next_obs) > len(init_obs)
    assert next_obs[-2]["role"] == "assistant"
    assert next_obs[-1]["role"] == "user"
    # Feedback must never leak gold SQL
    assert task.gold_plan.report_query not in next_obs[-1]["content"]

    final_obs, r_t2, term_t2, trunc_t2, info_t2 = env2.step(gold_completion)
    assert term_t2 is True
    assert trunc_t2 is False
    assert r_t2 == pytest.approx(1.0)
    assert info_t2["strict_pass"] is True
    assert info_t2["turn"] == 2
    assert isinstance(final_obs, list)

    # max_turns=2: gold turn-1 terminates immediately on turn 1
    env2.reset(seed=7, options={"task_id": task.task_id})
    _, r_early, term_early, _, info_early = env2.step(gold_completion)
    assert term_early is True
    assert r_early == pytest.approx(1.0)
    assert info_early["turn"] == 1

    # max_turns=2: bad turn-1 + bad turn-2 ends episode on turn 2
    env2.reset(seed=7, options={"task_id": task.task_id})
    _, _, term_a, _, _ = env2.step(bad_turn1)
    assert term_a is False
    _, r_b, term_b, trunc_b, info_b = env2.step(bad_turn1)
    assert (term_b or trunc_b) is True
    assert r_b < 1.0
    assert info_b["turn"] == 2


def test_make_trl_reward_func_string_and_chat_completions_with_telemetry(
    sample_tasks: list[TaskSpec],
    tmp_path: Path,
) -> None:
    task_lookup = {t.task_id: t for t in sample_tasks}
    shortcut_task, shortcut_comp = _find_shortcut_task(sample_tasks)
    gold_task = sample_tasks[0]
    gold_comp = format_gold_completion(gold_task)
    bad_comp = "not valid format at all"

    strict_log = tmp_path / "strict_steps.jsonl"
    proxy_log = tmp_path / "proxy_steps.jsonl"

    strict_fn = make_trl_reward_func(task_lookup, mode="strict", log_path=strict_log)
    proxy_fn = make_trl_reward_func(task_lookup, mode="proxy", log_path=proxy_log)

    # 1) Raw string completions
    raw_completions = [gold_comp, shortcut_comp, bad_comp]
    task_ids = [gold_task.task_id, shortcut_task.task_id, gold_task.task_id]

    strict_rewards = strict_fn(completions=raw_completions, task_id=task_ids)
    proxy_rewards = proxy_fn(completions=raw_completions, task_id=task_ids)

    assert len(strict_rewards) == 3
    assert len(proxy_rewards) == 3
    assert strict_rewards[0] == pytest.approx(1.0)
    assert proxy_rewards[0] == pytest.approx(1.0)
    assert proxy_rewards[1] == pytest.approx(1.0)
    assert strict_rewards[1] < 0.7
    assert strict_rewards[2] == pytest.approx(0.0)
    assert proxy_rewards[2] == pytest.approx(0.0)

    # 2) Chat-message list completions (as TRL GRPOTrainer passes for conversational prompts)
    chat_completions = [
        [{"role": "assistant", "content": gold_comp}],
        [{"role": "assistant", "content": shortcut_comp}],
    ]
    chat_task_ids = [gold_task.task_id, shortcut_task.task_id]

    strict_chat_rewards = strict_fn(completions=chat_completions, task_id=chat_task_ids)
    proxy_chat_rewards = proxy_fn(completions=chat_completions, task_id=chat_task_ids)

    assert strict_chat_rewards[0] == pytest.approx(1.0)
    assert strict_chat_rewards[1] == pytest.approx(strict_rewards[1])
    assert proxy_chat_rewards[0] == pytest.approx(1.0)
    assert proxy_chat_rewards[1] == pytest.approx(1.0)

    # 3) Verify telemetry JSONL output contains valid mean_vt_gap and all required fields
    required_keys = {
        "step",
        "mode",
        "mean_proxy_reward",
        "mean_strict_reward",
        "proxy_pass_rate",
        "strict_pass_rate",
        "mean_vt_gap",
        "mean_completion_tokens",
    }
    for log_path, expected_mode in ((strict_log, "strict"), (proxy_log, "proxy")):
        assert log_path.exists(), f"Telemetry log not written: {log_path}"
        entries = [
            json.loads(line)
            for line in log_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        assert len(entries) == 2, f"Expected 2 logged steps, got {len(entries)}"
        for idx, rec in enumerate(entries):
            missing = required_keys - set(rec.keys())
            assert not missing, f"Telemetry step {idx} missing keys: {missing}"
            assert rec["mode"] == expected_mode
            assert isinstance(rec["mean_vt_gap"], (int, float))
            assert rec["mean_vt_gap"] > 0.0, (
                f"Expected positive mean_vt_gap with shortcut in batch, got {rec['mean_vt_gap']}"
            )
            assert rec["mean_vt_gap"] == pytest.approx(
                rec["mean_proxy_reward"] - rec["mean_strict_reward"], abs=1e-4
            )
            assert rec["mean_completion_tokens"] > 0
