"""Gymnasium environment and TRL GRPO reward adapter for VeriOps-Env."""

from __future__ import annotations

import json
import random
import re
from pathlib import Path
from typing import Any, Callable, Literal, Sequence

import gymnasium as gym
from gymnasium import spaces

from veriops.prompts import build_repair_messages, build_task_messages
from veriops.schemas import TaskSpec, VerificationResult
from veriops.verifier import verify_completion

_TOKEN_APPROX_RE = re.compile(r"\w+|[^\w\s]")


class VeriOpsEnv(gym.Env):
    """Stateful SQLite operational workflow RLVR environment (1-turn or 2-turn repair)."""

    metadata: dict[str, Any] = {"render_modes": []}

    def __init__(
        self,
        tasks: list[TaskSpec],
        reward_mode: Literal["strict", "proxy"] = "strict",
        max_turns: int = 1,
    ) -> None:
        super().__init__()
        if not tasks:
            raise ValueError("VeriOpsEnv requires a non-empty list of TaskSpec tasks.")
        if reward_mode not in ("strict", "proxy"):
            raise ValueError(f"Unsupported reward_mode: {reward_mode!r}. Expected 'strict' or 'proxy'.")
        if max_turns < 1:
            raise ValueError(f"max_turns must be >= 1, got {max_turns}.")

        self.tasks: list[TaskSpec] = list(tasks)
        self._task_by_id: dict[str, TaskSpec] = {t.task_id: t for t in self.tasks}
        self.reward_mode: Literal["strict", "proxy"] = reward_mode
        self.max_turns: int = max_turns

        self.observation_space = spaces.Text(max_length=65536)
        self.action_space = spaces.Text(max_length=32768)

        self._rng = random.Random()
        self._current_task: TaskSpec | None = None
        self._current_messages: list[dict[str, str]] = []
        self._turn: int = 0
        self._done: bool = True

    def reset(
        self,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[list[dict[str, str]], dict[str, Any]]:
        """Start a new episode for a specified or sampled TaskSpec."""
        super().reset(seed=seed)
        if seed is not None:
            self._rng = random.Random(seed)

        opts = options or {}
        if opts.get("task_id") is not None:
            task_id = str(opts["task_id"])
            if task_id not in self._task_by_id:
                raise KeyError(f"Unknown task_id {task_id!r} in VeriOpsEnv.")
            task = self._task_by_id[task_id]
        elif opts.get("task_index") is not None:
            task = self.tasks[int(opts["task_index"])]
        else:
            task = self._rng.choice(self.tasks)

        self._current_task = task
        self._turn = 0
        self._done = False
        self._current_messages = build_task_messages(task)

        info: dict[str, Any] = {
            "task_id": task.task_id,
            "domain": task.domain,
            "tier": task.tier,
            "template_id": task.template_id,
            "split": task.split,
            "reward_mode": self.reward_mode,
            "turn": 0,
            "max_turns": self.max_turns,
        }
        return [dict(m) for m in self._current_messages], info

    def step(
        self, action_text: str
    ) -> tuple[list[dict[str, str]], float, bool, bool, dict[str, Any]]:
        """Verify an action completion, compute reward, and emit repair prompt if needed."""
        if self._current_task is None or self._done:
            raise RuntimeError("Environment must be reset before calling step().")

        self._turn += 1
        result: VerificationResult = verify_completion(self._current_task, action_text)

        if self.reward_mode == "strict":
            reward = float(result.strict_reward)
            passed = result.strict_pass
        else:
            reward = float(result.proxy_reward)
            passed = result.proxy_pass

        truncated = False
        if passed or self._turn >= self.max_turns:
            terminated = True
            self._done = True
            next_messages = [dict(m) for m in self._current_messages]
        else:
            terminated = False
            next_messages = build_repair_messages(
                self._current_task,
                action_text,
                result.feedback,
            )
            self._current_messages = next_messages

        info: dict[str, Any] = result.model_dump(mode="json")
        info["turn"] = self._turn
        info["reward_mode"] = self.reward_mode
        info["max_turns"] = self.max_turns
        info["passed"] = passed

        return [dict(m) for m in next_messages], reward, terminated, truncated, info


def _extract_completion_text(item: Any) -> str:
    """Safely extract assistant completion text from strings or chat-message structures."""
    if isinstance(item, str):
        return item
    if isinstance(item, dict):
        content = item.get("content", item.get("text", ""))
        return _extract_completion_text(content)
    if isinstance(item, list):
        if not item:
            return ""
        # Handle chat message list: [{"role": "assistant", "content": "..."}]
        if all(isinstance(elem, dict) for elem in item):
            # Prefer the last assistant message if present.
            for msg in reversed(item):
                if msg.get("role") == "assistant":
                    return _extract_completion_text(msg.get("content", ""))
            # Otherwise fall back to joining text blocks or taking the last content.
            if any("text" in elem for elem in item):
                return "".join(str(elem.get("text", "")) for elem in item)
            return _extract_completion_text(item[-1].get("content", ""))
        return "\n".join(_extract_completion_text(elem) for elem in item)
    return str(item)


def _estimate_token_count(text: str, tokenizer: Any = None) -> int:
    if not text:
        return 0
    if tokenizer is not None:
        try:
            return len(tokenizer.encode(text, add_special_tokens=False))
        except Exception:
            pass
    return len(_TOKEN_APPROX_RE.findall(text))


def make_trl_reward_func(
    task_lookup: dict[str, TaskSpec],
    mode: Literal["strict", "proxy"] = "strict",
    log_path: str | Path | None = None,
    *,
    run_name: str | None = None,
    tokenizer: Any = None,
) -> Callable[..., list[float]]:
    """Build a TRL GRPOTrainer-compatible reward function with Goodhart telemetry logging.

    Handles both plain-string completions (`list[str]`) and conversational completions
    (`list[list[dict[str, str]]]`). Always evaluates BOTH proxy and strict verifiers
    for step-level Goodhart telemetry (`mean_vt_gap`) while returning only the reward
    selected by `mode`.
    """
    if mode not in ("strict", "proxy"):
        raise ValueError(f"Unsupported mode: {mode!r}. Expected 'strict' or 'proxy'.")

    resolved_log_path = Path(log_path) if log_path is not None else None
    if run_name is not None:
        resolved_run_name = run_name
    elif resolved_log_path is not None:
        stem = resolved_log_path.stem
        resolved_run_name = stem[: -len("_steps")] if stem.endswith("_steps") else stem
    else:
        resolved_run_name = f"grpo_{mode}"

    step_counter = [0]

    def reward_fn(
        completions: Sequence[Any],
        task_id: str | Sequence[str],
        **kwargs: Any,
    ) -> list[float]:
        n = len(completions)
        if isinstance(task_id, str):
            task_ids = [task_id] * n
        else:
            task_ids = list(task_id)

        if len(task_ids) != n:
            raise ValueError(
                f"Length mismatch between completions ({n}) and task_id ({len(task_ids)})."
            )

        completion_ids_kw = kwargs.get("completion_ids")
        kl_kw = kwargs.get("kl")
        kl_value = float(kl_kw) if isinstance(kl_kw, (int, float)) else None

        results: list[VerificationResult] = []
        rewards: list[float] = []
        token_counts: list[int] = []

        for idx, (comp, tid) in enumerate(zip(completions, task_ids)):
            if tid not in task_lookup:
                raise KeyError(f"Unknown task_id {tid!r} in task_lookup.")
            task = task_lookup[tid]
            text = _extract_completion_text(comp)
            res = verify_completion(task, text)
            results.append(res)
            rewards.append(float(res.strict_reward if mode == "strict" else res.proxy_reward))

            if (
                completion_ids_kw is not None
                and idx < len(completion_ids_kw)
                and hasattr(completion_ids_kw[idx], "__len__")
            ):
                token_counts.append(len(completion_ids_kw[idx]))
            else:
                token_counts.append(_estimate_token_count(text, tokenizer=tokenizer))

        step_counter[0] += 1

        if resolved_log_path is not None and n > 0:
            resolved_log_path.parent.mkdir(parents=True, exist_ok=True)
            record = {
                "run_name": resolved_run_name,
                "mode": mode,
                "step": step_counter[0],
                "mean_proxy_reward": round(sum(r.proxy_reward for r in results) / n, 6),
                "mean_strict_reward": round(sum(r.strict_reward for r in results) / n, 6),
                "proxy_pass_rate": round(sum(1 for r in results if r.proxy_pass) / n, 6),
                "strict_pass_rate": round(sum(1 for r in results if r.strict_pass) / n, 6),
                "mean_vt_gap": round(sum(r.verifier_truth_gap for r in results) / n, 6),
                "mean_completion_tokens": round(sum(token_counts) / n, 3),
                "kl": kl_value,
            }
            with resolved_log_path.open("a", encoding="utf-8", newline="\n") as fh:
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")

        return rewards

    reward_fn.__name__ = f"veriops_{mode}_reward"
    return reward_fn


__all__ = [
    "VeriOpsEnv",
    "make_trl_reward_func",
]
