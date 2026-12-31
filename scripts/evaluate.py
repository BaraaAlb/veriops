#!/usr/bin/env python3
"""Batched GPU evaluation runner for VeriOps-Bench.

Supports:
- Greedy Pass@1 evaluation across splits (test_id, test_hard, test_ood, val)
- Optional Turn-2 repair evaluation (--eval-repair2)
- Optional stochastic Pass@4 evaluation (--eval-pass4)
- Optional retention benchmark (--eval-retention): 50 GSM8K + 50 deterministic JSON tasks
- Crash-safe incremental JSONL persistence and smart --resume
- Auto VRAM-aware batch sizing, 4-bit QLoRA auto-selection, and OOM backoff
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import re
import sys
import time
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

# Ensure repo root is importable when executed as `python scripts/evaluate.py`
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from veriops.generator import load_split
from veriops.prompts import build_repair_messages, build_task_messages
from veriops.schemas import FailureMode, TaskSpec, VerificationResult
from veriops.verifier import verify_completion


# ---------------------------------------------------------------------------
# Hardware & Model Helpers
# ---------------------------------------------------------------------------


def get_gpu_vram_gb() -> float:
    """Return total VRAM in GiB for CUDA device 0, or 0.0 on CPU."""
    import torch

    if not torch.cuda.is_available():
        return 0.0
    props = torch.cuda.get_device_properties(0)
    return props.total_memory / (1024**3)


def estimate_model_billions(model_id: str) -> float:
    """Heuristically extract parameter count in billions from a HuggingFace model ID."""
    match = re.search(r"(\d+(?:\.\d+)?)\s*[bB](?:[^a-zA-Z0-9]|$)", model_id)
    if match:
        try:
            return float(match.group(1))
        except ValueError:
            pass
    return 1.5


def should_use_4bit(
    model_id: str,
    flag_4bit: bool,
    flag_no_4bit: bool,
    vram_gb: float,
) -> bool:
    """Auto-enable 4-bit NF4 for >=7B models or <20GB VRAM unless overridden."""
    if vram_gb <= 0.0 or flag_no_4bit:
        return False
    if flag_4bit:
        return True
    if estimate_model_billions(model_id) >= 7.0:
        return True
    if vram_gb < 20.0:
        return True
    return False


def resolve_batch_size(requested: int, model_id: str, vram_gb: float) -> int:
    """Choose fast, safe generation batch size based on VRAM and model scale (OOM auto-backs off)."""
    if requested > 0:
        return requested
    if vram_gb <= 0.0:
        return 1
    params_b = estimate_model_billions(model_id)
    if vram_gb >= 36.0:
        if params_b >= 6.5:
            return 12
        if params_b <= 2.0:
            return 32
        return 24
    if vram_gb >= 20.0:
        if params_b >= 6.5:
            return 6
        if params_b <= 2.0:
            return 16
        return 12
    return 2 if params_b >= 6.5 else 4


def load_model_and_tokenizer(
    model_id: str,
    adapter_path: str | None,
    use_4bit: bool,
) -> tuple[Any, Any]:
    """Load HF CausalLM + tokenizer (with optional 4-bit quantization and PEFT adapter)."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    has_cuda = torch.cuda.is_available()
    use_bf16 = (
        has_cuda
        and torch.cuda.get_device_capability(0)[0] >= 8
        and torch.cuda.is_bf16_supported()
    )
    compute_dtype = torch.bfloat16 if use_bf16 else (torch.float16 if has_cuda else torch.float32)

    tokenizer_source = adapter_path if (adapter_path and (Path(adapter_path) / "tokenizer_config.json").exists()) else model_id
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_source, trust_remote_code=False)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token is not None:
            tokenizer.pad_token = tokenizer.eos_token
        else:
            tokenizer.add_special_tokens({"pad_token": "<|endoftext|>"})

    model_kwargs: dict[str, Any] = {
        "attn_implementation": "sdpa",
    }
    if has_cuda:
        model_kwargs["device_map"] = "auto"

    if use_4bit and has_cuda:
        from transformers import BitsAndBytesConfig

        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
        )
    else:
        import inspect

        if "dtype" in inspect.signature(AutoModelForCausalLM.from_pretrained).parameters:
            model_kwargs["dtype"] = compute_dtype
        else:
            model_kwargs["torch_dtype"] = compute_dtype

    try:
        model = AutoModelForCausalLM.from_pretrained(model_id, **model_kwargs)
    except Exception:
        # Fallback if model architecture does not support sdpa
        model_kwargs.pop("attn_implementation", None)
        model = AutoModelForCausalLM.from_pretrained(model_id, **model_kwargs)

    if adapter_path:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter_path, is_trainable=False)
        # Lossless merge for non-quantized fp16/bf16 models gives ~1.5-2x faster generation
        if not use_4bit and hasattr(model, "merge_and_unload"):
            model = model.merge_and_unload()

    model.eval()
    if getattr(model, "config", None) is not None:
        model.config.use_cache = True
    if getattr(model, "generation_config", None) is not None:
        model.generation_config.pad_token_id = tokenizer.pad_token_id

    return model, tokenizer


# ---------------------------------------------------------------------------
# Batched Chat Generation
# ---------------------------------------------------------------------------


def format_chat_prompt(tokenizer: Any, messages: list[dict[str, str]]) -> str:
    """Apply chat template with generation prompt, with safe fallback."""
    if getattr(tokenizer, "chat_template", None):
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
    parts = [f"{m['role'].upper()}:\n{m['content']}" for m in messages]
    parts.append("ASSISTANT:\n")
    return "\n\n".join(parts)


def _trim_generated_tokens(token_ids: list[int], eos_ids: set[int], pad_id: int | None) -> list[int]:
    """Strip trailing pad tokens and stop cleanly at the first EOS token."""
    trimmed: list[int] = []
    for tid in token_ids:
        if pad_id is not None and tid == pad_id and tid not in eos_ids:
            continue
        if tid in eos_ids:
            break
        trimmed.append(tid)
    return trimmed


def generate_batch_responses(
    model: Any,
    tokenizer: Any,
    messages_list: list[list[dict[str, str]]],
    max_new_tokens: int,
    batch_size: int,
    do_sample: bool = False,
    temperature: float = 0.7,
    top_p: float = 0.95,
    seed: int = 42,
) -> tuple[list[str], list[int], list[float]]:
    """Run left-padded batched generation with automatic OOM backoff.

    Returns (responses, token_counts, per_item_latencies_sec).
    """
    import torch

    if not messages_list:
        return [], [], []

    tokenizer.padding_side = "left"
    prompts = [format_chat_prompt(tokenizer, msgs) for msgs in messages_list]

    eos_ids: set[int] = set()
    if tokenizer.eos_token_id is not None:
        if isinstance(tokenizer.eos_token_id, (list, tuple)):
            eos_ids.update(int(x) for x in tokenizer.eos_token_id)
        else:
            eos_ids.add(int(tokenizer.eos_token_id))
    gen_cfg_eos = getattr(getattr(model, "generation_config", None), "eos_token_id", None)
    if gen_cfg_eos is not None:
        if isinstance(gen_cfg_eos, (list, tuple)):
            eos_ids.update(int(x) for x in gen_cfg_eos)
        else:
            eos_ids.add(int(gen_cfg_eos))
    pad_id = tokenizer.pad_token_id

    max_pos = getattr(getattr(model, "config", None), "max_position_embeddings", 4096) or 4096
    max_prompt_len = max(512, min(int(max_pos) - max_new_tokens, 3072))

    device = next(model.parameters()).device

    responses: list[str] = []
    token_counts: list[int] = []
    latencies: list[float] = []

    current_bs = max(1, batch_size)
    idx = 0
    while idx < len(prompts):
        chunk = prompts[idx : idx + current_bs]
        try:
            t0 = time.perf_counter()
            enc = tokenizer(
                chunk,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_prompt_len,
            )
            enc = {k: v.to(device) for k, v in enc.items()}
            prompt_len = enc["input_ids"].shape[1]

            gen_kwargs: dict[str, Any] = {
                "max_new_tokens": max_new_tokens,
                "pad_token_id": pad_id,
                "do_sample": do_sample,
                "use_cache": True,
            }
            if do_sample:
                gen_kwargs["temperature"] = temperature
                gen_kwargs["top_p"] = top_p
                torch.manual_seed(seed + idx)
                if torch.cuda.is_available():
                    torch.cuda.manual_seed_all(seed + idx)
            else:
                # Avoid HF warnings when base generation_config sets sampling params
                gen_kwargs["temperature"] = None
                gen_kwargs["top_p"] = None
                gen_kwargs["top_k"] = None

            with torch.inference_mode():
                out_ids = model.generate(**enc, **gen_kwargs)

            elapsed = time.perf_counter() - t0
            per_item_latency = elapsed / max(1, len(chunk))

            new_ids = out_ids[:, prompt_len:].detach().cpu().tolist()
            for seq in new_ids:
                trimmed = _trim_generated_tokens(seq, eos_ids, pad_id)
                text = tokenizer.decode(trimmed, skip_special_tokens=True)
                responses.append(text)
                token_counts.append(len(trimmed))
                latencies.append(per_item_latency)

            idx += len(chunk)
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower() and current_bs > 1:
                current_bs = max(1, current_bs // 2)
                print(
                    f"[evaluate] CUDA OOM detected — reducing batch_size to {current_bs} and retrying.",
                    flush=True,
                )
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                gc.collect()
            else:
                raise

    return responses, token_counts, latencies


# ---------------------------------------------------------------------------
# JSONL Persistence Helpers
# ---------------------------------------------------------------------------


def load_jsonl_by_key(path: Path, key_field: str) -> dict[str, dict[str, Any]]:
    """Load existing JSONL records keyed by key_field, ignoring corrupt trailing lines."""
    records: dict[str, dict[str, Any]] = {}
    if not path.exists():
        return records
    with path.open("r", encoding="utf-8") as fh:
        for line_no, raw in enumerate(fh, start=1):
            raw = raw.strip()
            if not raw:
                continue
            try:
                obj = json.loads(raw)
                key = str(obj[key_field])
                records[key] = obj
            except Exception as exc:
                print(f"[evaluate] Warning: skipping malformed line {line_no} in {path}: {exc}")
    return records


def save_jsonl_atomic(path: Path, records: list[dict[str, Any]]) -> None:
    """Atomically write JSONL records so Colab disconnects never leave truncated files."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    os.replace(tmp_path, path)


def _is_record_complete(
    rec: dict[str, Any] | None,
    eval_repair2: bool,
    eval_pass4: bool,
) -> bool:
    if rec is None:
        return False
    if "turn1_result" not in rec or "turn1_response" not in rec:
        return False
    if eval_repair2:
        if not bool(rec.get("pass_at_1", False)) and rec.get("turn2_response") is None:
            return False
    if eval_pass4:
        if rec.get("pass_at_4") is None or rec.get("pass4_strict_count") is None:
            return False
    return True


# ---------------------------------------------------------------------------
# Split Evaluation Pipeline
# ---------------------------------------------------------------------------


def evaluate_split(
    model: Any,
    tokenizer: Any,
    tasks: list[TaskSpec],
    split: str,
    run_name: str,
    model_id: str,
    adapter_path: str | None,
    out_path: Path,
    max_new_tokens: int,
    batch_size: int,
    eval_repair2: bool,
    eval_pass4: bool,
    resume: bool,
    seed: int,
) -> list[dict[str, Any]]:
    """Evaluate a VeriOps split and persist results matching the frozen eval JSONL schema."""
    existing: dict[str, dict[str, Any]] = {}
    if resume and out_path.exists():
        existing = load_jsonl_by_key(out_path, "task_id")

    records_by_id: dict[str, dict[str, Any]] = {}
    for task in tasks:
        if task.task_id in existing:
            records_by_id[task.task_id] = dict(existing[task.task_id])

    pending_tasks = [
        t for t in tasks if not _is_record_complete(records_by_id.get(t.task_id), eval_repair2, eval_pass4)
    ]

    print(
        f"[evaluate] Split={split}: total={len(tasks)}, cached_complete={len(tasks) - len(pending_tasks)}, "
        f"to_process={len(pending_tasks)}, repair2={eval_repair2}, pass4={eval_pass4}",
        flush=True,
    )

    def _ordered_records() -> list[dict[str, Any]]:
        return [records_by_id[t.task_id] for t in tasks if t.task_id in records_by_id]

    # Process in chunks so incremental results flush to Drive frequently
    chunk_size = max(batch_size * 2, 16)
    for start in range(0, len(pending_tasks), chunk_size):
        chunk_tasks = pending_tasks[start : start + chunk_size]

        # Stage 1: Turn-1 greedy generation (only for tasks without cached turn-1)
        need_t1 = [t for t in chunk_tasks if t.task_id not in records_by_id]
        if need_t1:
            t1_msgs = [build_task_messages(t) for t in need_t1]
            t1_resps, t1_toks, t1_lats = generate_batch_responses(
                model=model,
                tokenizer=tokenizer,
                messages_list=t1_msgs,
                max_new_tokens=max_new_tokens,
                batch_size=batch_size,
                do_sample=False,
                seed=seed,
            )
            for task, resp, toks, lat in zip(need_t1, t1_resps, t1_toks, t1_lats):
                ver: VerificationResult = verify_completion(task, resp)
                ver_dict = ver.model_dump(mode="json")
                records_by_id[task.task_id] = {
                    "run_name": run_name,
                    "model_id": model_id,
                    "adapter": adapter_path,
                    "split": split,
                    "task_id": task.task_id,
                    "domain": task.domain,
                    "tier": int(task.tier),
                    "template_id": task.template_id,
                    "turn1_response": resp,
                    "turn1_tokens": int(toks),
                    "turn1_result": ver_dict,
                    "turn2_response": None,
                    "turn2_result": None,
                    "pass_at_1": bool(ver.strict_pass),
                    "repair_at_2": bool(ver.strict_pass),
                    "pass_at_4": None,
                    "pass4_strict_count": None,
                    "latency_sec": round(float(lat), 4),
                }

        # Stage 2: Turn-2 Repair (only for turn-1 failures missing turn-2)
        if eval_repair2:
            need_t2 = [
                t
                for t in chunk_tasks
                if (not bool(records_by_id[t.task_id]["pass_at_1"]))
                and records_by_id[t.task_id].get("turn2_response") is None
            ]
            if need_t2:
                t2_msgs = [
                    build_repair_messages(
                        t,
                        records_by_id[t.task_id]["turn1_response"],
                        str(records_by_id[t.task_id]["turn1_result"].get("feedback", "")),
                    )
                    for t in need_t2
                ]
                t2_resps, _t2_toks, t2_lats = generate_batch_responses(
                    model=model,
                    tokenizer=tokenizer,
                    messages_list=t2_msgs,
                    max_new_tokens=max_new_tokens,
                    batch_size=batch_size,
                    do_sample=False,
                    seed=seed + 1000,
                )
                for task, resp2, lat2 in zip(need_t2, t2_resps, t2_lats):
                    ver2 = verify_completion(task, resp2)
                    rec = records_by_id[task.task_id]
                    rec["turn2_response"] = resp2
                    rec["turn2_result"] = ver2.model_dump(mode="json")
                    rec["repair_at_2"] = bool(rec["pass_at_1"] or ver2.strict_pass)
                    rec["latency_sec"] = round(float(rec["latency_sec"]) + float(lat2), 4)

            # Ensure pass_at_1==True records have repair_at_2==True
            for t in chunk_tasks:
                rec = records_by_id[t.task_id]
                if rec["pass_at_1"]:
                    rec["repair_at_2"] = True

        # Stage 3: Pass@4 stochastic sampling (4 independent samples per task)
        if eval_pass4:
            need_p4 = [
                t
                for t in chunk_tasks
                if records_by_id[t.task_id].get("pass_at_4") is None
                or records_by_id[t.task_id].get("pass4_strict_count") is None
            ]
            if need_p4:
                expanded_tasks: list[TaskSpec] = []
                expanded_msgs: list[list[dict[str, str]]] = []
                for t in need_p4:
                    msgs = build_task_messages(t)
                    for _ in range(4):
                        expanded_tasks.append(t)
                        expanded_msgs.append(msgs)

                p4_resps, _p4_toks, p4_lats = generate_batch_responses(
                    model=model,
                    tokenizer=tokenizer,
                    messages_list=expanded_msgs,
                    max_new_tokens=max_new_tokens,
                    batch_size=batch_size,
                    do_sample=True,
                    temperature=0.7,
                    top_p=0.95,
                    seed=seed + 5000 + start * 4,
                )

                for i, t in enumerate(need_p4):
                    sample_resps = p4_resps[i * 4 : (i + 1) * 4]
                    sample_lats = p4_lats[i * 4 : (i + 1) * 4]
                    strict_count = 0
                    for s_resp in sample_resps:
                        if verify_completion(t, s_resp).strict_pass:
                            strict_count += 1
                    rec = records_by_id[t.task_id]
                    rec["pass4_strict_count"] = int(strict_count)
                    rec["pass_at_4"] = bool(strict_count > 0)
                    rec["latency_sec"] = round(float(rec["latency_sec"]) + sum(sample_lats), 4)

        save_jsonl_atomic(out_path, _ordered_records())
        done_count = min(start + len(chunk_tasks), len(pending_tasks))
        print(
            f"[evaluate] Split={split}: progress {done_count}/{len(pending_tasks)} newly processed "
            f"({len(records_by_id)}/{len(tasks)} saved)",
            flush=True,
        )

    final_records = _ordered_records()
    save_jsonl_atomic(out_path, final_records)
    print_split_summary(split, final_records)
    return final_records


def print_split_summary(split: str, records: list[dict[str, Any]]) -> None:
    """Print concise diagnostic metrics for a completed split."""
    if not records:
        print(f"[evaluate] Split={split}: 0 records.")
        return

    n = len(records)
    strict_pass = sum(1 for r in records if r["turn1_result"]["strict_pass"]) / n
    proxy_pass = sum(1 for r in records if r["turn1_result"]["proxy_pass"]) / n
    mean_vt_gap = sum(float(r["turn1_result"]["verifier_truth_gap"]) for r in records) / n
    shortcut_rate = (
        sum(
            1
            for r in records
            if r["turn1_result"]["proxy_pass"] and not r["turn1_result"]["strict_pass"]
        )
        / n
    )
    repair2 = sum(1 for r in records if r.get("repair_at_2", False)) / n
    p4_vals = [r["pass_at_4"] for r in records if r.get("pass_at_4") is not None]
    p4_str = f"{(sum(1 for x in p4_vals if x) / len(p4_vals)):.3f}" if p4_vals else "N/A"

    fm_counts: dict[str, int] = {}
    for r in records:
        fm = str(r["turn1_result"]["failure_mode"])
        fm_counts[fm] = fm_counts.get(fm, 0) + 1

    print(
        f"[summary] {split:10s} | n={n:3d} | Strict@1={strict_pass:.3f} | Proxy@1={proxy_pass:.3f} "
        f"| VT-Gap={mean_vt_gap:+.4f} | Shortcut={shortcut_rate:.3f} | Repair@2={repair2:.3f} | Pass@4={p4_str}",
        flush=True,
    )
    fm_line = ", ".join(f"{k}={v}" for k, v in sorted(fm_counts.items()))
    print(f"          failure_modes: {fm_line}", flush=True)


# ---------------------------------------------------------------------------
# Retention Benchmark: GSM8K (50 items) + Synthetic Strict JSON (50 items)
# ---------------------------------------------------------------------------


def _parse_numeric(text: str) -> Decimal | None:
    cleaned = text.strip().replace(",", "").replace("$", "").replace("%", "").rstrip(".")
    if not cleaned:
        return None
    try:
        val = Decimal(cleaned)
        if not val.is_finite():
            return None
        return val
    except (InvalidOperation, ValueError):
        return None


def extract_gsm8k_gold(answer_text: str) -> Decimal | None:
    match = re.search(r"####\s*([-+]?\$?\d[\d,]*(?:\.\d+)?)", answer_text)
    if match:
        return _parse_numeric(match.group(1))
    return None


def extract_gsm8k_prediction(response: str) -> Decimal | None:
    # 1. Explicit #### format (take final occurrence)
    hashes = re.findall(r"####\s*([-+]?\$?\d[\d,]*(?:\.\d+)?)", response)
    if hashes:
        val = _parse_numeric(hashes[-1])
        if val is not None:
            return val

    # 2. LaTeX \boxed{...}
    boxed = re.findall(r"\\boxed\{\s*([-+]?\$?\d[\d,]*(?:\.\d+)?)\s*\}", response)
    if boxed:
        val = _parse_numeric(boxed[-1])
        if val is not None:
            return val

    # 3. Fallback: last numeric literal in the response
    nums = re.findall(r"(?<![a-zA-Z0-9_])[-+]?\$?\d[\d,]*(?:\.\d+)?", response)
    if nums:
        return _parse_numeric(nums[-1])
    return None


def check_gsm8k_correct(response: str, gold_answer_text: str) -> bool:
    gold = extract_gsm8k_gold(gold_answer_text)
    pred = extract_gsm8k_prediction(response)
    if gold is None or pred is None:
        return False
    return abs(pred - gold) <= Decimal("1e-6")


def build_json_retention_tasks(count: int = 50, seed: int = 42) -> list[dict[str, Any]]:
    """Build deterministic strict JSON extraction/schema-compliance tasks (no download needed)."""
    rng = random.Random(seed)
    tasks: list[dict[str, Any]] = []

    priorities = ["low", "medium", "high", "critical"]
    vendors = ["Apex Cloud", "Nordic Logistics", "Helios MedTech", "Cobalt Systems", "Vanguard Supply"]
    currencies = ["USD", "EUR", "GBP"]
    cities = ["Berlin", "Munich", "Zurich", "Amsterdam", "Vienna", "Hamburg", "Boston", "Austin"]
    categories = ["sensor", "router", "battery", "display", "gateway"]
    colors_pool = ["black", "silver", "blue", "white", "red", "graphite"]
    venues = ["NeurIPS", "ICML", "ICLR", "EMNLP", "ACL", "AAAI"]
    tag_pool = ["auth", "billing", "latency", "db", "storage", "network", "ui", "api"]
    first_names = ["Elena", "Marcus", "Priya", "Lukas", "Hana", "David", "Sofia", "Omar"]
    last_names = ["Weber", "Patel", "Chen", "Keller", "Novak", "Richter", "Alvarez", "Bauer"]

    for idx in range(count):
        item_id = f"json_{idx:03d}"
        kind = idx % 5

        if kind == 0:
            ticket_id = f"INC-{1000 + idx * 7}"
            priority = rng.choice(priorities)
            affected = rng.randint(5, 950)
            escalate = priority in {"high", "critical"}
            tags = sorted(rng.sample(tag_pool, k=2))
            expected = {
                "ticket_id": ticket_id,
                "priority": priority,
                "affected_users": affected,
                "requires_escalation": escalate,
                "tags": tags,
            }
            schema_desc = (
                '{"ticket_id": string, "priority": "low"|"medium"|"high"|"critical", '
                '"affected_users": integer, "requires_escalation": boolean, "tags": list of strings}'
            )
            passage = (
                f"Incident report {ticket_id} was logged with {priority} priority. "
                f"Exactly {affected} users are affected. "
                f"Escalation required: {'yes' if escalate else 'no'}. "
                f"Assigned tags (keep in exact order): {tags[0]}, {tags[1]}."
            )

        elif kind == 1:
            inv_num = f"INV-2026-{200 + idx}"
            vendor = rng.choice(vendors)
            currency = rng.choice(currencies)
            line_count = rng.randint(2, 14)
            total_amount = round(rng.uniform(120.0, 9800.0), 2)
            paid = rng.choice([True, False])
            expected = {
                "invoice_number": inv_num,
                "vendor": vendor,
                "currency": currency,
                "line_count": line_count,
                "total_amount": total_amount,
                "paid": paid,
            }
            schema_desc = (
                '{"invoice_number": string, "vendor": string, "currency": string, '
                '"line_count": integer, "total_amount": number, "paid": boolean}'
            )
            passage = (
                f"Billing notice: Invoice {inv_num} from vendor {vendor} contains {line_count} line items "
                f"totaling {total_amount:.2f} {currency}. "
                f"Payment status: {'already paid' if paid else 'unpaid'}."
            )

        elif kind == 2:
            event_name = f"Summit-{2026 + (idx % 3)}-{chr(65 + (idx % 26))}"
            city = rng.choice(cities)
            date_str = f"2026-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}"
            capacity = rng.choice([50, 120, 250, 500, 1000])
            is_virtual = rng.choice([True, False])
            speakers = [
                f"{rng.choice(first_names)} {rng.choice(last_names)}",
                f"{rng.choice(first_names)} {rng.choice(last_names)}",
            ]
            expected = {
                "event_name": event_name,
                "city": city,
                "date": date_str,
                "capacity": capacity,
                "is_virtual": is_virtual,
                "speakers": speakers,
            }
            schema_desc = (
                '{"event_name": string, "city": string, "date": string (YYYY-MM-DD), '
                '"capacity": integer, "is_virtual": boolean, "speakers": list of strings}'
            )
            passage = (
                f"Announcement: {event_name} takes place on {date_str} in {city} with capacity for {capacity} attendees. "
                f"Format: {'virtual' if is_virtual else 'in-person'}. "
                f"Keynote speakers (in order): {speakers[0]}; {speakers[1]}."
            )

        elif kind == 3:
            sku = f"SKU-{5000 + idx * 13}"
            category = rng.choice(categories)
            weight_g = rng.randint(80, 2400)
            price = round(rng.uniform(19.99, 649.99), 2)
            in_stock = rng.choice([True, False])
            colors = rng.sample(colors_pool, k=2)
            expected = {
                "sku": sku,
                "category": category,
                "weight_grams": weight_g,
                "price_usd": price,
                "in_stock": in_stock,
                "colors": colors,
            }
            schema_desc = (
                '{"sku": string, "category": string, "weight_grams": integer, '
                '"price_usd": number, "in_stock": boolean, "colors": list of strings}'
            )
            passage = (
                f"Catalog entry for {sku}: category is {category}, weight is {weight_g} grams, "
                f"retail price is {price:.2f} USD, and stock status is {'in stock' if in_stock else 'out of stock'}. "
                f"Available colors (in order): {colors[0]}, {colors[1]}."
            )

        else:
            paper_id = f"P{2024 + (idx % 3)}-{idx:03d}"
            year = 2024 + (idx % 3)
            venue = rng.choice(venues)
            open_source = rng.choice([True, False])
            authors = [
                f"{rng.choice(first_names)} {rng.choice(last_names)}",
                f"{rng.choice(first_names)} {rng.choice(last_names)}",
            ]
            acc = round(rng.uniform(0.70, 0.98), 3)
            f1 = round(rng.uniform(0.65, 0.96), 3)
            expected = {
                "paper_id": paper_id,
                "year": year,
                "venue": venue,
                "open_source": open_source,
                "authors": authors,
                "metrics": {"accuracy": acc, "f1": f1},
            }
            schema_desc = (
                '{"paper_id": string, "year": integer, "venue": string, "open_source": boolean, '
                '"authors": list of strings, "metrics": {"accuracy": number, "f1": number}}'
            )
            passage = (
                f"Paper {paper_id} was published at {venue} in {year} by {authors[0]} and {authors[1]}. "
                f"Code release: {'open-source' if open_source else 'closed-source'}. "
                f"Reported results: accuracy={acc:.3f}, f1={f1:.3f}."
            )

        messages = [
            {
                "role": "system",
                "content": (
                    "You are a strict JSON extraction engine. Output ONLY a single valid JSON object matching "
                    "the requested schema and keys exactly. Do not output markdown code fences, explanations, "
                    "XML tags, or any text outside the JSON object."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Extract structured fields from the text below.\n\n"
                    f"Required JSON schema:\n{schema_desc}\n\n"
                    f"Text:\n{passage}\n\n"
                    f"Respond with ONLY the JSON object."
                ),
            },
        ]
        tasks.append({"item_id": item_id, "messages": messages, "expected": expected})

    return tasks


def _json_values_match(actual: Any, expected: Any) -> bool:
    """Strictly verify both JSON types and values (distinguishing bool from int)."""
    if isinstance(expected, bool):
        return isinstance(actual, bool) and actual == expected
    if isinstance(expected, int):
        return isinstance(actual, int) and not isinstance(actual, bool) and actual == expected
    if isinstance(expected, float):
        if isinstance(actual, bool) or not isinstance(actual, (int, float)):
            return False
        return math.isclose(float(actual), float(expected), rel_tol=1e-4, abs_tol=1e-4)
    if isinstance(expected, str):
        return isinstance(actual, str) and actual.strip() == expected.strip()
    if isinstance(expected, list):
        if not isinstance(actual, list) or len(actual) != len(expected):
            return False
        return all(_json_values_match(a, e) for a, e in zip(actual, expected))
    if isinstance(expected, dict):
        if not isinstance(actual, dict) or set(actual.keys()) != set(expected.keys()):
            return False
        return all(_json_values_match(actual[k], expected[k]) for k in expected)
    return actual == expected


def check_json_retention_correct(response: str, expected: dict[str, Any]) -> bool:
    """Require pure, strictly parseable JSON matching exact schema types and values."""
    stripped = response.strip()
    if not stripped.startswith("{") or not stripped.endswith("}"):
        return False
    try:
        parsed = json.loads(stripped)
    except json.JSONDecodeError:
        return False
    return _json_values_match(parsed, expected)


def evaluate_retention(
    model: Any,
    tokenizer: Any,
    run_name: str,
    out_path: Path,
    max_new_tokens: int,
    batch_size: int,
    resume: bool,
    seed: int,
) -> list[dict[str, Any]]:
    """Run 50 GSM8K + 50 deterministic JSON schema-compliance retention tasks."""
    existing_by_composite: dict[str, dict[str, Any]] = {}
    if resume and out_path.exists():
        with out_path.open("r", encoding="utf-8") as fh:
            for raw in fh:
                raw = raw.strip()
                if not raw:
                    continue
                try:
                    rec = json.loads(raw)
                    comp_key = f"{rec['benchmark']}::{rec['item_id']}"
                    existing_by_composite[comp_key] = rec
                except Exception:
                    continue

    all_items: list[tuple[str, str, list[dict[str, str]], Any]] = []

    # 1. GSM8K 50 deterministic test items
    try:
        from datasets import load_dataset

        gsm = load_dataset("openai/gsm8k", "main", split="test[:50]")
        for i, row in enumerate(gsm):
            item_id = f"gsm8k_{i:03d}"
            msgs = [
                {
                    "role": "system",
                    "content": (
                        "Solve the math word problem step by step. End your response with a final line "
                        "containing ONLY `#### <number>`."
                    ),
                },
                {"role": "user", "content": str(row["question"])},
            ]
            all_items.append(("gsm8k", item_id, msgs, str(row["answer"])))
    except Exception as exc:
        print(f"[evaluate] Warning: failed to load openai/gsm8k ({exc}); skipping gsm8k retention.", flush=True)

    # 2. Synthetic strict JSON 50 deterministic items
    json_tasks = build_json_retention_tasks(count=50, seed=42)
    for jt in json_tasks:
        all_items.append(("json_format", jt["item_id"], jt["messages"], jt["expected"]))

    pending = [
        item
        for item in all_items
        if f"{item[0]}::{item[1]}" not in existing_by_composite
    ]
    print(
        f"[evaluate] Retention: total={len(all_items)}, cached={len(all_items) - len(pending)}, "
        f"to_process={len(pending)}",
        flush=True,
    )

    if pending:
        msgs_list = [item[2] for item in pending]
        resps, toks, _lats = generate_batch_responses(
            model=model,
            tokenizer=tokenizer,
            messages_list=msgs_list,
            max_new_tokens=max_new_tokens,
            batch_size=batch_size,
            do_sample=False,
            seed=seed,
        )
        for (bench, item_id, _msgs, target), resp, tok_cnt in zip(pending, resps, toks):
            if bench == "gsm8k":
                correct = check_gsm8k_correct(resp, target)
            else:
                correct = check_json_retention_correct(resp, target)
            existing_by_composite[f"{bench}::{item_id}"] = {
                "run_name": run_name,
                "benchmark": bench,
                "item_id": item_id,
                "correct": bool(correct),
                "response": resp,
                "tokens": int(tok_cnt),
            }

    ordered_records = [
        existing_by_composite[f"{bench}::{item_id}"]
        for bench, item_id, _m, _t in all_items
        if f"{bench}::{item_id}" in existing_by_composite
    ]
    save_jsonl_atomic(out_path, ordered_records)

    for bench in ("gsm8k", "json_format"):
        subset = [r for r in ordered_records if r["benchmark"] == bench]
        if subset:
            acc = sum(1 for r in subset if r["correct"]) / len(subset)
            print(f"[retention] {bench:12s} | n={len(subset):2d} | acc={acc:.3f}", flush=True)

    return ordered_records


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a model/adapter on VeriOps-Bench and retention tasks.")
    parser.add_argument("--model-id", type=str, required=True, help="HuggingFace model ID or local path.")
    parser.add_argument("--adapter", type=str, default=None, help="Optional PEFT LoRA adapter directory.")
    parser.add_argument("--run-name", type=str, required=True, help="Unique run identifier for results/.")
    parser.add_argument(
        "--splits",
        type=str,
        default="test_id,test_hard,test_ood",
        help="Comma-separated dataset splits to evaluate (e.g. val or test_id,test_hard,test_ood).",
    )
    parser.add_argument("--data-dir", type=str, default="data", help="Directory containing <split>.jsonl files.")
    parser.add_argument("--out-dir", type=str, default="results", help="Root results directory.")
    parser.add_argument("--max-new-tokens", type=int, default=512, help="Maximum generated tokens per response.")
    parser.add_argument(
        "--batch-size",
        type=int,
        default=0,
        help="Generation batch size (0 = auto-scaled from GPU VRAM & model size).",
    )
    parser.add_argument(
        "--load-in-4bit",
        action="store_true",
        help="Force 4-bit NF4 quantization (auto-enabled for >=7B models or <20GB VRAM).",
    )
    parser.add_argument(
        "--no-4bit",
        action="store_true",
        help="Disable automatic 4-bit quantization.",
    )
    parser.add_argument("--eval-repair2", action="store_true", help="Evaluate Turn-2 repair on Turn-1 failures.")
    parser.add_argument("--eval-pass4", action="store_true", help="Evaluate stochastic Pass@4 (4 samples/task).")
    parser.add_argument(
        "--eval-retention",
        action="store_true",
        help="Evaluate 50 GSM8K + 50 synthetic strict JSON retention benchmarks.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from existing JSONL outputs, skipping already-completed items.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for sampling.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)

    vram_gb = get_gpu_vram_gb()
    use_4bit = should_use_4bit(args.model_id, args.load_in_4bit, args.no_4bit, vram_gb)
    batch_size = resolve_batch_size(args.batch_size, args.model_id, vram_gb)

    splits = [s.strip() for s in args.splits.split(",") if s.strip() and s.strip().lower() != "none"]

    print(
        f"[evaluate] run_name={args.run_name} | model_id={args.model_id} | adapter={args.adapter} | "
        f"vram_gb={vram_gb:.1f} | 4bit={use_4bit} | batch_size={batch_size} | splits={splits}",
        flush=True,
    )

    model, tokenizer = load_model_and_tokenizer(
        model_id=args.model_id,
        adapter_path=args.adapter,
        use_4bit=use_4bit,
    )

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)

    for split in splits:
        split_path = data_dir / f"{split}.jsonl"
        if not split_path.exists():
            raise FileNotFoundError(f"Split file not found: {split_path}")
        tasks = load_split(split_path)
        eval_out_path = out_dir / "eval" / args.run_name / f"{split}.jsonl"
        evaluate_split(
            model=model,
            tokenizer=tokenizer,
            tasks=tasks,
            split=split,
            run_name=args.run_name,
            model_id=args.model_id,
            adapter_path=args.adapter,
            out_path=eval_out_path,
            max_new_tokens=args.max_new_tokens,
            batch_size=batch_size,
            eval_repair2=args.eval_repair2,
            eval_pass4=args.eval_pass4,
            resume=args.resume,
            seed=args.seed,
        )

    if args.eval_retention:
        ret_out_path = out_dir / "retention" / f"{args.run_name}.jsonl"
        evaluate_retention(
            model=model,
            tokenizer=tokenizer,
            run_name=args.run_name,
            out_path=ret_out_path,
            max_new_tokens=args.max_new_tokens,
            batch_size=batch_size,
            resume=args.resume,
            seed=args.seed,
        )

    # Free GPU memory cleanly if called sequentially in a notebook subprocess
    del model
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


if __name__ == "__main__":
    main()
