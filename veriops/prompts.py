"""Prompt templates and formatting helpers for VeriOps tasks, repair turns, and SFT."""

from __future__ import annotations

import json

from veriops.schemas import TaskSpec

SYSTEM_PROMPT = (
    "You are an operations database engineer writing SQLite workflows.\n"
    "Output ONLY <think>...</think> immediately followed by <plan>...</plan> "
    "containing strict JSON.\n"
    "Rules:\n"
    "1. Always close both </think> and </plan>; output nothing between them and "
    "nothing after </plan>.\n"
    '2. <plan> JSON keys: "mutations" (ordered list of SQLite DML strings; omit '
    'BEGIN/COMMIT, sandbox handles transactions) and "report_query" (one read-only '
    "SELECT or WITH ... SELECT).\n"
    '3. For state changes or audit logging, "mutations" MUST include every required '
    "INSERT/UPDATE/DELETE in execution order (use [] ONLY for read-only tickets).\n"
    '4. "report_query" MUST return the exact report_columns in order and generalize '
    "to unseen DB states (never hardcode row IDs, counts, or literals).\n"
    "5. Follow all policies; forbid DDL/admin SQL (PRAGMA, ATTACH, DROP, ALTER, "
    "CREATE, VACUUM).\n\n"
    "Example (unrelated table items(id, status, price)):\n"
    "<think>Mark open items priced over 50 as REVIEW, then count items by status.</think>\n"
    "<plan>\n"
    "{\n"
    '  "mutations": [\n'
    '    "UPDATE items SET status = \'REVIEW\' WHERE status = \'OPEN\' AND price > 50"\n'
    "  ],\n"
    '  "report_query": "SELECT status, COUNT(*) AS item_count FROM items GROUP BY status ORDER BY status ASC"\n'
    "}\n"
    "</plan>"
)


def build_task_messages(task: TaskSpec) -> list[dict[str, str]]:
    """Build concise system + user chat messages for a VeriOps task."""
    if task.policies:
        policies_block = "\n".join(
            f"{idx}. {policy.strip()}" for idx, policy in enumerate(task.policies, start=1)
        )
    else:
        policies_block = "1. Follow standard transactional SQLite semantics."

    columns_str = ", ".join(task.report_columns)
    user_content = (
        f"Domain: {task.domain}\n\n"
        f"Schema (SQLite):\n```sql\n{task.schema_sql.strip()}\n```\n\n"
        f"Sample DB Preview (illustrative only; evaluated on unseen snapshots too):\n"
        f"{task.sample_preview.strip()}\n\n"
        f"Policies:\n{policies_block}\n\n"
        f"Ticket:\n{task.ticket.strip()}\n\n"
        f"Required report_columns (exact names & order): {columns_str}"
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]


def build_repair_messages(
    task: TaskSpec, prev_response: str, feedback: str
) -> list[dict[str, str]]:
    """Append failed turn-1 output and sandbox diagnostic feedback for turn-2 repair."""
    messages = build_task_messages(task)
    diagnostic = feedback.strip() or "Verification failed."
    repair_user_content = (
        "Your previous workflow plan failed sandbox verification.\n"
        f"Sandbox diagnostics:\n{diagnostic}\n\n"
        "Revise your plan so it executes cleanly, satisfies all policies and invariants, "
        "produces the exact required report columns/rows, and generalizes across database "
        "states. Respond ONLY with corrected <think>...</think> immediately followed by "
        "<plan>...</plan>, closing both tags and outputting nothing after </plan>."
    )
    messages.append({"role": "assistant", "content": prev_response})
    messages.append({"role": "user", "content": repair_user_content})
    return messages


def format_gold_completion(task: TaskSpec) -> str:
    """Format the reference reasoning and gold plan as an SFT target completion."""
    payload = {
        "mutations": list(task.gold_plan.mutations),
        "report_query": task.gold_plan.report_query,
    }
    plan_json = json.dumps(payload, indent=2, ensure_ascii=False)
    reasoning = (
        task.gold_reasoning.strip()
        or "Apply the policy-compliant SQLite mutations and compute the requested report."
    )
    return f"<think>{reasoning}</think>\n<plan>\n{plan_json}\n</plan>"


__all__ = [
    "SYSTEM_PROMPT",
    "build_repair_messages",
    "build_task_messages",
    "format_gold_completion",
]
