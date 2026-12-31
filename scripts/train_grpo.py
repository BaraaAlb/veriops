#!/usr/bin/env python3
"""GRPO RLVR trainer for VeriOps (Strict Oracle vs. Proxy Goodhart modes).

Supports:
- Direct GRPO from base model (--mode strict | proxy)
- SFT-initialized GRPO (--init-adapter checkpoints/sft_.../best --mode strict)
- Automatic GPU VRAM scaling (A100 >=36GB, L4 >=20GB, T4 <20GB)
- Defensive signature inspection across TRL 0.15 - 0.2x GRPOConfig & GRPOTrainer
- Step-level Goodhart telemetry -> results/training_logs/<run_name>_steps.jsonl
- Periodic val.jsonl evaluation -> results/training_logs/<run_name>_val.jsonl
  * Strict mode selects best adapter by val_strict_pass -> checkpoints/<run_name>/best
  * Proxy mode preserves final adapter (no strict early stopping!) so Goodhart
    degradation is measured faithfully -> checkpoints/<run_name>/final (and best)
"""

from __future__ import annotations

import argparse
import gc
import inspect
import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from veriops.env import make_trl_reward_func
from veriops.generator import load_split
from veriops.prompts import build_task_messages
from veriops.schemas import TaskSpec
from veriops.verifier import verify_completion


LORA_TARGET_MODULES = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]


# ---------------------------------------------------------------------------
# Hardware Auto-Scaling & Compatibility Helpers
# ---------------------------------------------------------------------------


def get_gpu_vram_gb() -> float:
    import torch

    if not torch.cuda.is_available():
        return 0.0
    return torch.cuda.get_device_properties(0).total_memory / (1024**3)


def estimate_model_billions(model_id: str) -> float:
    match = re.search(r"(\d+(?:\.\d+)?)\s*[bB](?:[^a-zA-Z0-9]|$)", model_id)
    if match:
        try:
            return float(match.group(1))
        except ValueError:
            pass
    return 1.5


def should_use_4bit(model_id: str, force_4bit: bool, vram_gb: float, use_bf16: bool) -> bool:
    """Use pure bf16 LoRA for <=3.5B models on >=20GB GPUs; 4-bit NF4 for >=7B or <20GB."""
    if vram_gb <= 0.0:
        return False
    if force_4bit:
        return True
    if use_bf16 and vram_gb >= 20.0 and estimate_model_billions(model_id) <= 3.5:
        return False
    return True


def get_grpo_vram_profile(vram_gb: float) -> dict[str, int]:
    """Select GRPO rollout/batch hyperparameters according to GPU VRAM."""
    if vram_gb >= 36.0:
        # A100 40/80GB or H100
        return {
            "num_generations": 8,
            "per_device_train_batch_size": 8,
            "gradient_accumulation_steps": 1,
            "max_completion_length": 512,
            "eval_batch_size": 24,
        }
    if vram_gb >= 20.0:
        # L4 24GB (measured peak ~9.5 GiB in pure bf16 LoRA for 3B)
        return {
            "num_generations": 8,
            "per_device_train_batch_size": 4,
            "gradient_accumulation_steps": 2,
            "max_completion_length": 512,
            "eval_batch_size": 8,
        }
    # T4 16GB or smaller fallback (fast & OOM-safe: 1 prompt x 4 gens per step, ~7 GiB peak VRAM)
    return {
        "num_generations": 4,
        "per_device_train_batch_size": 2,
        "gradient_accumulation_steps": 2,
        "max_completion_length": 448,
        "eval_batch_size": 6,
    }


def filter_kwargs_for_callable(fn: Any, kwargs: dict[str, Any]) -> dict[str, Any]:
    """Filter kwargs against callable signature so TRL version changes never break init."""
    sig = inspect.signature(fn)
    params = sig.parameters
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return dict(kwargs)
    return {k: v for k, v in kwargs.items() if k in params}


def extract_completion_text(completion: Any) -> str:
    """Handle both plain string completions and conversational message-list completions."""
    if isinstance(completion, str):
        return completion
    if isinstance(completion, dict):
        return extract_completion_text(completion.get("content", completion.get("text", "")))
    if isinstance(completion, list):
        if not completion:
            return ""
        if all(isinstance(msg, dict) for msg in completion):
            for msg in reversed(completion):
                if msg.get("role") == "assistant":
                    return extract_completion_text(msg.get("content", ""))
            return extract_completion_text(completion[-1].get("content", ""))
        return "\n".join(extract_completion_text(msg) for msg in completion)
    return str(completion)


def append_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------------------
# Telemetry Buffer & Wrapped TRL Reward Function
# ---------------------------------------------------------------------------


@dataclass
class StepTelemetryBuffer:
    """Buffers per-call reward metrics across grad-accum microsteps until optimizer step logs."""

    run_name: str
    mode: str
    steps_log_path: Path
    pending_batches: list[dict[str, float]] = field(default_factory=list)
    last_logged_step: int = -1
    last_kl: float | None = None

    def add_batch(self, metrics: dict[str, float]) -> None:
        self.pending_batches.append(metrics)

    def flush(self, step: int, kl: float | None = None) -> None:
        if not self.pending_batches:
            return
        if step <= self.last_logged_step:
            return

        if kl is not None:
            self.last_kl = float(kl)
        effective_kl = float(kl) if kl is not None else self.last_kl

        n = len(self.pending_batches)
        agg = {
            "run_name": self.run_name,
            "mode": self.mode,
            "step": int(step),
            "mean_proxy_reward": round(sum(b["mean_proxy_reward"] for b in self.pending_batches) / n, 6),
            "mean_strict_reward": round(sum(b["mean_strict_reward"] for b in self.pending_batches) / n, 6),
            "proxy_pass_rate": round(sum(b["proxy_pass_rate"] for b in self.pending_batches) / n, 6),
            "strict_pass_rate": round(sum(b["strict_pass_rate"] for b in self.pending_batches) / n, 6),
            "mean_vt_gap": round(sum(b["mean_vt_gap"] for b in self.pending_batches) / n, 6),
            "mean_completion_tokens": round(sum(b["mean_completion_tokens"] for b in self.pending_batches) / n, 2),
            "kl": round(effective_kl, 6) if effective_kl is not None else None,
        }
        append_jsonl(self.steps_log_path, agg)
        self.pending_batches.clear()
        self.last_logged_step = int(step)


def build_wrapped_reward_func(
    task_lookup: dict[str, TaskSpec],
    mode: str,
    tokenizer: Any,
    telemetry: StepTelemetryBuffer,
) -> Any:
    """Wrap veriops.env.make_trl_reward_func to record frozen step telemetry with exact token counts."""
    reward_factory_kwargs = filter_kwargs_for_callable(
        make_trl_reward_func,
        {
            "task_lookup": task_lookup,
            "mode": mode,
            "log_path": None,
            "run_name": telemetry.run_name,
            "tokenizer": tokenizer,
        },
    )
    base_reward_fn = make_trl_reward_func(**reward_factory_kwargs)

    def veriops_grpo_reward(completions: list[Any], task_id: str | list[str], **kwargs: Any) -> list[float]:
        rewards = base_reward_fn(completions=completions, task_id=task_id, **kwargs)
        task_ids = [task_id] * len(completions) if isinstance(task_id, str) else list(task_id)

        proxy_rewards: list[float] = []
        strict_rewards: list[float] = []
        proxy_passes: list[int] = []
        strict_passes: list[int] = []
        vt_gaps: list[float] = []
        tok_counts: list[int] = []

        for comp, tid in zip(completions, task_ids):
            text = extract_completion_text(comp)
            task = task_lookup[str(tid)]
            res = verify_completion(task, text)
            proxy_rewards.append(float(res.proxy_reward))
            strict_rewards.append(float(res.strict_reward))
            proxy_passes.append(1 if res.proxy_pass else 0)
            strict_passes.append(1 if res.strict_pass else 0)
            vt_gaps.append(float(res.verifier_truth_gap))
            try:
                tok_counts.append(len(tokenizer.encode(text, add_special_tokens=False)))
            except Exception:
                tok_counts.append(max(1, len(text.split())))

        n = max(1, len(proxy_rewards))
        telemetry.add_batch(
            {
                "mean_proxy_reward": sum(proxy_rewards) / n,
                "mean_strict_reward": sum(strict_rewards) / n,
                "proxy_pass_rate": sum(proxy_passes) / n,
                "strict_pass_rate": sum(strict_passes) / n,
                "mean_vt_gap": sum(vt_gaps) / n,
                "mean_completion_tokens": sum(tok_counts) / n,
            }
        )
        return [float(r) for r in rewards]

    veriops_grpo_reward.__name__ = f"veriops_{mode}_reward"
    return veriops_grpo_reward


# ---------------------------------------------------------------------------
# Periodic Validation Evaluation & Callback
# ---------------------------------------------------------------------------


def format_chat_prompt(tokenizer: Any, messages: list[dict[str, str]]) -> str:
    if getattr(tokenizer, "chat_template", None):
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    parts = [f"{m['role'].upper()}:\n{m['content']}" for m in messages]
    parts.append("ASSISTANT:\n")
    return "\n\n".join(parts)


def evaluate_val_tasks(
    model: Any,
    tokenizer: Any,
    val_tasks: list[TaskSpec],
    max_new_tokens: int,
    eval_batch_size: int,
) -> dict[str, float]:
    """Run greedy validation on val_tasks safely without disturbing training state."""
    import torch

    was_training = model.training
    prev_use_cache = getattr(getattr(model, "config", None), "use_cache", False)
    prev_padding_side = tokenizer.padding_side

    model.eval()
    if getattr(model, "config", None) is not None:
        model.config.use_cache = True
    tokenizer.padding_side = "left"

    eos_ids: set[int] = set()
    if tokenizer.eos_token_id is not None:
        if isinstance(tokenizer.eos_token_id, (list, tuple)):
            eos_ids.update(int(x) for x in tokenizer.eos_token_id)
        else:
            eos_ids.add(int(tokenizer.eos_token_id))
    pad_id = tokenizer.pad_token_id
    device = next(model.parameters()).device

    prompts = [format_chat_prompt(tokenizer, build_task_messages(t)) for t in val_tasks]
    responses: list[str] = []

    current_bs = max(1, eval_batch_size)
    idx = 0
    try:
        while idx < len(prompts):
            chunk = prompts[idx : idx + current_bs]
            try:
                enc = tokenizer(chunk, return_tensors="pt", padding=True, truncation=True, max_length=2560)
                enc = {k: v.to(device) for k, v in enc.items()}
                prompt_len = enc["input_ids"].shape[1]
                with torch.inference_mode():
                    out_ids = model.generate(
                        **enc,
                        max_new_tokens=max_new_tokens,
                        do_sample=False,
                        temperature=None,
                        top_p=None,
                        top_k=None,
                        pad_token_id=pad_id,
                        use_cache=True,
                    )
                for seq in out_ids[:, prompt_len:].detach().cpu().tolist():
                    trimmed: list[int] = []
                    for tid in seq:
                        if pad_id is not None and tid == pad_id and tid not in eos_ids:
                            continue
                        if tid in eos_ids:
                            break
                        trimmed.append(tid)
                    responses.append(tokenizer.decode(trimmed, skip_special_tokens=True))
                idx += len(chunk)
            except RuntimeError as exc:
                if "out of memory" in str(exc).lower() and current_bs > 1:
                    current_bs = max(1, current_bs // 2)
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    gc.collect()
                else:
                    raise
    finally:
        tokenizer.padding_side = prev_padding_side
        if getattr(model, "config", None) is not None:
            model.config.use_cache = prev_use_cache
        if was_training:
            model.train()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    results = [verify_completion(t, r) for t, r in zip(val_tasks, responses)]
    n = max(1, len(results))
    return {
        "val_strict_pass": round(sum(1 for r in results if r.strict_pass) / n, 6),
        "val_proxy_pass": round(sum(1 for r in results if r.proxy_pass) / n, 6),
        "val_mean_vt_gap": round(sum(r.verifier_truth_gap for r in results) / n, 6),
        "val_mean_strict_reward": round(sum(r.strict_reward for r in results) / n, 6),
    }


def make_grpo_callback(
    run_name: str,
    mode: str,
    val_tasks: list[TaskSpec],
    tokenizer: Any,
    telemetry: StepTelemetryBuffer,
    val_log_path: Path,
    best_dir: Path,
    eval_every: int,
    max_new_tokens: int,
    eval_batch_size: int,
) -> Any:
    """Create TrainerCallback for KL-synced step logging and periodic val evaluation."""
    from transformers import TrainerCallback

    class GRPOTelemetryAndValCallback(TrainerCallback):
        def __init__(self) -> None:
            self.best_score: tuple[float, float] = (-1.0, -1.0)
            self.evaluated_steps: set[int] = set()

        def _extract_kl(self, logs: dict[str, Any] | None) -> float | None:
            if not logs:
                return None
            for key in ("kl", "train/kl", "objective/kl"):
                if key in logs and logs[key] is not None:
                    try:
                        return float(logs[key])
                    except (TypeError, ValueError):
                        pass
            return None

        def _run_val(self, model: Any, step: int) -> None:
            if model is None or step in self.evaluated_steps:
                return
            self.evaluated_steps.add(step)
            metrics = evaluate_val_tasks(
                model=model,
                tokenizer=tokenizer,
                val_tasks=val_tasks,
                max_new_tokens=max_new_tokens,
                eval_batch_size=eval_batch_size,
            )
            record = {
                "run_name": run_name,
                "step": int(step),
                **metrics,
            }
            append_jsonl(val_log_path, record)
            print(
                f"[train_grpo:{mode}] val @ step={step} | "
                f"strict={metrics['val_strict_pass']:.3f} | proxy={metrics['val_proxy_pass']:.3f} | "
                f"vt_gap={metrics['val_mean_vt_gap']:+.4f} | strict_rew={metrics['val_mean_strict_reward']:.4f}",
                flush=True,
            )

            # Strict mode selects best checkpoint by val_strict_pass.
            # Proxy mode intentionally does NOT early-stop on strict val so Goodhart dynamics are preserved!
            if mode == "strict":
                score = (metrics["val_strict_pass"], metrics["val_mean_strict_reward"])
                if score > self.best_score:
                    self.best_score = score
                    best_dir.mkdir(parents=True, exist_ok=True)
                    model.save_pretrained(best_dir)
                    tokenizer.save_pretrained(best_dir)
                    (best_dir / "checkpoint_info.json").write_text(
                        json.dumps({"selection": "best_val_strict", "mode": mode, **record}, indent=2),
                        encoding="utf-8",
                    )
                    print(f"[train_grpo:{mode}] Saved new best adapter -> {best_dir}", flush=True)

        def on_train_begin(self, args: Any, state: Any, control: Any, model: Any = None, **kwargs: Any) -> Any:
            if eval_every > 0 and int(state.global_step) == 0:
                self._run_val(model, step=0)
            return control

        def on_log(self, args: Any, state: Any, control: Any, logs: dict[str, Any] | None = None, **kwargs: Any) -> Any:
            kl = self._extract_kl(logs)
            if int(state.global_step) > 0:
                telemetry.flush(step=int(state.global_step), kl=kl)
            return control

        def on_step_end(self, args: Any, state: Any, control: Any, model: Any = None, **kwargs: Any) -> Any:
            step = int(state.global_step)
            should_eval = eval_every > 0 and (
                (step > 0 and step % eval_every == 0) or (state.max_steps > 0 and step >= state.max_steps)
            )
            if should_eval:
                self._run_val(model, step=step)
            return control

    return GRPOTelemetryAndValCallback()


# ---------------------------------------------------------------------------
# Dataset Construction & CLI
# ---------------------------------------------------------------------------


def build_grpo_dataset(tasks: list[TaskSpec]) -> Any:
    """Build conversational prompt dataset for TRL GRPOTrainer with task_id column."""
    from datasets import Dataset

    rows = [
        {
            "prompt": build_task_messages(t),
            "task_id": t.task_id,
        }
        for t in tasks
    ]
    return Dataset.from_list(rows)


def resolve_resume_path(resume_arg: str | None, run_ckpt_dir: Path) -> str | None:
    if not resume_arg:
        return None
    if resume_arg.lower() == "auto":
        if not run_ckpt_dir.exists():
            return None
        ckpts = sorted(
            [p for p in run_ckpt_dir.glob("checkpoint-*") if p.is_dir()],
            key=lambda p: int(p.name.split("-")[-1]) if p.name.split("-")[-1].isdigit() else -1,
        )
        return str(ckpts[-1]) if ckpts else None
    return resume_arg


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a VeriOps policy via GRPO (strict or proxy reward).")
    parser.add_argument("--model-id", type=str, default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument(
        "--init-adapter",
        type=str,
        default=None,
        help="Optional SFT LoRA adapter directory for SFT+GRPO-Strict initialization.",
    )
    parser.add_argument("--mode", type=str, choices=["strict", "proxy"], default="strict")
    parser.add_argument("--run-name", type=str, required=True)
    parser.add_argument("--data-dir", type=str, default="data")
    parser.add_argument("--out-dir", type=str, default="results")
    parser.add_argument("--ckpt-dir", type=str, default="checkpoints")
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval-every", type=int, default=25)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--beta", type=float, default=0.04, help="KL regularization coefficient.")
    parser.add_argument("--max-prompt-length", type=int, default=1536)
    parser.add_argument("--load-in-4bit", action="store_true", help="Force 4-bit NF4 QLoRA even on >=20GB GPUs.")
    parser.add_argument("--resume-from-checkpoint", type=str, default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)

    import torch
    from peft import LoraConfig, PeftModel, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, set_seed
    from trl import GRPOConfig, GRPOTrainer

    set_seed(args.seed)
    has_cuda = torch.cuda.is_available()
    vram_gb = get_gpu_vram_gb()
    use_bf16 = (
        has_cuda
        and torch.cuda.get_device_capability(0)[0] >= 8
        and torch.cuda.is_bf16_supported()
    )
    compute_dtype = torch.bfloat16 if use_bf16 else (torch.float16 if has_cuda else torch.float32)

    profile = get_grpo_vram_profile(vram_gb)
    use_4bit = should_use_4bit(args.model_id, args.load_in_4bit, vram_gb, use_bf16)

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    run_ckpt_dir = Path(args.ckpt_dir) / args.run_name
    best_dir = run_ckpt_dir / "best"
    final_dir = run_ckpt_dir / "final"
    steps_log_path = out_dir / "training_logs" / f"{args.run_name}_steps.jsonl"
    val_log_path = out_dir / "training_logs" / f"{args.run_name}_val.jsonl"

    train_tasks = load_split(data_dir / "train.jsonl")
    val_tasks = load_split(data_dir / "val.jsonl")
    task_lookup = {t.task_id: t for t in train_tasks}

    print(
        f"[train_grpo] run_name={args.run_name} | mode={args.mode} | model={args.model_id} | "
        f"init_adapter={args.init_adapter} | vram={vram_gb:.1f}GB | 4bit={use_4bit} | bf16={use_bf16} | "
        f"num_gen={profile['num_generations']} | bs={profile['per_device_train_batch_size']} | "
        f"grad_accum={profile['gradient_accumulation_steps']} | max_comp={profile['max_completion_length']} | "
        f"steps={args.steps} | eval_every={args.eval_every}",
        flush=True,
    )

    tok_src = (
        args.init_adapter
        if (args.init_adapter and (Path(args.init_adapter) / "tokenizer_config.json").exists())
        else args.model_id
    )
    tokenizer = AutoTokenizer.from_pretrained(tok_src, trust_remote_code=False)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model_kwargs: dict[str, Any] = {"attn_implementation": "sdpa"}
    if has_cuda:
        model_kwargs["device_map"] = "auto"
    if use_4bit and has_cuda:
        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
        )
    else:
        if "dtype" in inspect.signature(AutoModelForCausalLM.from_pretrained).parameters:
            model_kwargs["dtype"] = compute_dtype
        else:
            model_kwargs["torch_dtype"] = compute_dtype

    try:
        model = AutoModelForCausalLM.from_pretrained(args.model_id, **model_kwargs)
    except Exception:
        model_kwargs.pop("attn_implementation", None)
        model = AutoModelForCausalLM.from_pretrained(args.model_id, **model_kwargs)

    if use_4bit and has_cuda:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    elif has_cuda and hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    model.config.use_cache = False

    peft_config: Any = None
    if args.init_adapter:
        # Continue training the SFT LoRA adapter directly so the saved checkpoint
        # loads cleanly on top of the original base model during evaluation.
        model = PeftModel.from_pretrained(model, args.init_adapter, is_trainable=True)
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
    else:
        peft_config = LoraConfig(
            r=16,
            lora_alpha=32,
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=LORA_TARGET_MODULES,
        )

    train_dataset = build_grpo_dataset(train_tasks)

    telemetry = StepTelemetryBuffer(
        run_name=args.run_name,
        mode=args.mode,
        steps_log_path=steps_log_path,
    )
    reward_fn = build_wrapped_reward_func(
        task_lookup=task_lookup,
        mode=args.mode,
        tokenizer=tokenizer,
        telemetry=telemetry,
    )

    grpo_cfg_params = inspect.signature(GRPOConfig.__init__).parameters
    raw_grpo_kwargs: dict[str, Any] = {
        "output_dir": str(run_ckpt_dir),
        "max_steps": args.steps,
        "num_generations": profile["num_generations"],
        "per_device_train_batch_size": profile["per_device_train_batch_size"],
        "gradient_accumulation_steps": profile["gradient_accumulation_steps"],
        "max_prompt_length": args.max_prompt_length,
        "max_completion_length": profile["max_completion_length"],
        "learning_rate": args.lr,
        "lr_scheduler_type": "cosine",
        "weight_decay": 0.01,
        "max_grad_norm": 1.0,
        "beta": args.beta,
        "temperature": 0.85,
        "optim": "paged_adamw_8bit" if (has_cuda and use_4bit) else ("adamw_torch_fused" if has_cuda else "adamw_torch"),
        "bf16": use_bf16,
        "fp16": has_cuda and (not use_bf16),
        "gradient_checkpointing": True,
        "gradient_checkpointing_kwargs": {"use_reentrant": False},
        "logging_steps": 1,
        "save_strategy": "steps" if args.eval_every > 0 else "no",
        "save_steps": max(1, args.eval_every) if args.eval_every > 0 else 1000,
        "save_total_limit": 2,
        "seed": args.seed,
        "report_to": "none",
        "use_vllm": False,
        "log_completions": False,
    }
    if "warmup_ratio" in grpo_cfg_params:
        raw_grpo_kwargs["warmup_ratio"] = 0.05
    elif "warmup_steps" in grpo_cfg_params:
        raw_grpo_kwargs["warmup_steps"] = max(1, int(round(0.05 * args.steps))) if args.steps >= 10 else 0

    filtered_grpo_kwargs = filter_kwargs_for_callable(GRPOConfig.__init__, raw_grpo_kwargs)
    try:
        grpo_config = GRPOConfig(**filtered_grpo_kwargs)
    except ValueError as exc:
        # Handle older TRL 0.15.0 divisibility constraint where bs % num_generations == 0
        if "divisible" in str(exc).lower():
            num_gen = profile["num_generations"]
            eff_bs = profile["per_device_train_batch_size"] * profile["gradient_accumulation_steps"]
            filtered_grpo_kwargs["per_device_train_batch_size"] = num_gen
            filtered_grpo_kwargs["gradient_accumulation_steps"] = max(1, eff_bs // num_gen)
            print(
                f"[train_grpo] Adjusted per_device_train_batch_size={num_gen} for TRL divisibility constraint.",
                flush=True,
            )
            grpo_config = GRPOConfig(**filtered_grpo_kwargs)
        else:
            raise

    callback = make_grpo_callback(
        run_name=args.run_name,
        mode=args.mode,
        val_tasks=val_tasks,
        tokenizer=tokenizer,
        telemetry=telemetry,
        val_log_path=val_log_path,
        best_dir=best_dir,
        eval_every=args.eval_every,
        max_new_tokens=profile["max_completion_length"],
        eval_batch_size=profile["eval_batch_size"],
    )

    trainer_params = inspect.signature(GRPOTrainer.__init__).parameters
    trainer_kwargs: dict[str, Any] = {
        "model": model,
        "args": grpo_config,
        "train_dataset": train_dataset,
        "callbacks": [callback],
    }
    if "reward_funcs" in trainer_params:
        trainer_kwargs["reward_funcs"] = [reward_fn]
    elif "reward_func" in trainer_params:
        trainer_kwargs["reward_func"] = reward_fn

    if peft_config is not None and "peft_config" in trainer_params:
        trainer_kwargs["peft_config"] = peft_config

    if "processing_class" in trainer_params:
        trainer_kwargs["processing_class"] = tokenizer
    elif "tokenizer" in trainer_params:
        trainer_kwargs["tokenizer"] = tokenizer

    trainer = GRPOTrainer(**filter_kwargs_for_callable(GRPOTrainer.__init__, trainer_kwargs))

    resume_path = resolve_resume_path(args.resume_from_checkpoint, run_ckpt_dir)
    if resume_path:
        print(f"[train_grpo] Resuming from checkpoint: {resume_path}", flush=True)
    trainer.train(resume_from_checkpoint=resume_path)

    # Flush any remaining telemetry
    if telemetry.pending_batches:
        telemetry.flush(step=int(trainer.state.global_step), kl=None)

    # Always save final adapter
    final_dir.mkdir(parents=True, exist_ok=True)
    trainer.model.save_pretrained(final_dir)
    tokenizer.save_pretrained(final_dir)
    (final_dir / "checkpoint_info.json").write_text(
        json.dumps(
            {
                "selection": "final",
                "mode": args.mode,
                "run_name": args.run_name,
                "step": int(trainer.state.global_step),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # For proxy mode, best == final so Goodhart degradation is never hidden by strict early stopping.
    # For strict mode, fall back to final only if best was somehow never created.
    if args.mode == "proxy" or not best_dir.exists():
        best_dir.mkdir(parents=True, exist_ok=True)
        trainer.model.save_pretrained(best_dir)
        tokenizer.save_pretrained(best_dir)
        (best_dir / "checkpoint_info.json").write_text(
            json.dumps(
                {
                    "selection": "final_no_strict_early_stop" if args.mode == "proxy" else "final_fallback",
                    "mode": args.mode,
                    "run_name": args.run_name,
                    "step": int(trainer.state.global_step),
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    print(
        f"[train_grpo] Done! mode={args.mode} | final={final_dir} | best={best_dir}",
        flush=True,
    )


if __name__ == "__main__":
    main()
