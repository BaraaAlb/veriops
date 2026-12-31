#!/usr/bin/env python3
"""4-bit NF4 QLoRA Supervised Fine-Tuning (SFT) runner for VeriOps.

Trains on data/train.jsonl formatted with build_task_messages + format_gold_completion
using TRL SFTTrainer (defensively compatible with TRL 0.15 through 0.2x), evaluates
data/val.jsonl after every epoch, logs val metrics to results/training_logs/<run_name>_val.jsonl,
and saves the best LoRA adapter to checkpoints/<run_name>/best.
"""

from __future__ import annotations

import argparse
import gc
import inspect
import json
import re
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from veriops.generator import load_split
from veriops.prompts import build_task_messages, format_gold_completion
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


def resolve_sft_batch_profile(
    req_bs: int,
    req_ga: int,
    vram_gb: float,
) -> tuple[int, int, int]:
    """Return (per_device_train_batch_size, grad_accum, eval_batch_size)."""
    if req_bs > 0 and req_ga > 0:
        return req_bs, req_ga, max(2, req_bs * 2)
    if vram_gb >= 36.0:
        bs, ga, eval_bs = 4, 4, 16
    elif vram_gb >= 20.0:
        bs, ga, eval_bs = 2, 8, 8
    elif vram_gb > 0.0:
        bs, ga, eval_bs = 1, 16, 4
    else:
        bs, ga, eval_bs = 1, 4, 1
    if req_bs > 0:
        bs = req_bs
    if req_ga > 0:
        ga = req_ga
    return bs, ga, eval_bs


def filter_kwargs_for_callable(fn: Any, kwargs: dict[str, Any]) -> dict[str, Any]:
    """Filter kwargs against a callable's signature (keeps all if **kwargs accepted)."""
    sig = inspect.signature(fn)
    params = sig.parameters
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return dict(kwargs)
    return {k: v for k, v in kwargs.items() if k in params}


def format_chat_prompt(tokenizer: Any, messages: list[dict[str, str]], add_generation_prompt: bool) -> str:
    if getattr(tokenizer, "chat_template", None):
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
        )
    parts = [f"{m['role'].upper()}:\n{m['content']}" for m in messages]
    if add_generation_prompt:
        parts.append("ASSISTANT:\n")
    return "\n\n".join(parts)


def build_sft_dataset(tasks: list[TaskSpec], tokenizer: Any, use_prompt_completion: bool) -> Any:
    """Build HuggingFace Dataset with exact chat-template alignment."""
    from datasets import Dataset

    rows: list[dict[str, str]] = []
    eos = tokenizer.eos_token or ""

    for task in tasks:
        prompt_msgs = build_task_messages(task)
        gold_completion = format_gold_completion(task)
        full_msgs = prompt_msgs + [{"role": "assistant", "content": gold_completion}]

        full_text = format_chat_prompt(tokenizer, full_msgs, add_generation_prompt=False)
        if use_prompt_completion:
            prompt_text = format_chat_prompt(tokenizer, prompt_msgs, add_generation_prompt=True)
            if full_text.startswith(prompt_text):
                completion_text = full_text[len(prompt_text) :]
            else:
                completion_text = gold_completion + eos
            rows.append({"prompt": prompt_text, "completion": completion_text})
        else:
            if eos and not full_text.endswith(eos):
                full_text = full_text + eos
            rows.append({"text": full_text})

    return Dataset.from_list(rows)


def evaluate_val_tasks(
    model: Any,
    tokenizer: Any,
    val_tasks: list[TaskSpec],
    max_new_tokens: int,
    eval_batch_size: int,
) -> dict[str, float]:
    """Run greedy batched validation on val_tasks and return frozen val metric dict."""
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

    prompts = [format_chat_prompt(tokenizer, build_task_messages(t), add_generation_prompt=True) for t in val_tasks]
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


def append_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def make_val_epoch_callback(
    run_name: str,
    val_tasks: list[TaskSpec],
    tokenizer: Any,
    val_log_path: Path,
    best_dir: Path,
    max_new_tokens: int,
    eval_batch_size: int,
) -> Any:
    """Create a TrainerCallback that evaluates val.jsonl at each epoch end and saves best adapter."""
    from transformers import TrainerCallback

    class SFTValCallback(TrainerCallback):
        def __init__(self) -> None:
            self.best_score: tuple[float, float] = (-1.0, -1.0)
            self.last_eval_step: int = -1

        def on_epoch_end(self, args: Any, state: Any, control: Any, model: Any = None, **kwargs: Any) -> Any:
            if model is None or state.global_step == self.last_eval_step:
                return control
            self.last_eval_step = int(state.global_step)
            metrics = evaluate_val_tasks(
                model=model,
                tokenizer=tokenizer,
                val_tasks=val_tasks,
                max_new_tokens=max_new_tokens,
                eval_batch_size=eval_batch_size,
            )
            record = {
                "run_name": run_name,
                "step": int(state.global_step),
                **metrics,
            }
            append_jsonl(val_log_path, record)
            print(
                f"[train_sft] epoch={state.epoch:.2f} step={state.global_step} | "
                f"val_strict={metrics['val_strict_pass']:.3f} | val_proxy={metrics['val_proxy_pass']:.3f} | "
                f"vt_gap={metrics['val_mean_vt_gap']:+.4f} | strict_rew={metrics['val_mean_strict_reward']:.4f}",
                flush=True,
            )

            score = (metrics["val_strict_pass"], metrics["val_mean_strict_reward"])
            if score > self.best_score:
                self.best_score = score
                best_dir.mkdir(parents=True, exist_ok=True)
                model.save_pretrained(best_dir)
                tokenizer.save_pretrained(best_dir)
                (best_dir / "checkpoint_info.json").write_text(
                    json.dumps({"selection": "best_val_strict", **record}, indent=2),
                    encoding="utf-8",
                )
                print(f"[train_sft] Saved new best adapter -> {best_dir}", flush=True)

            return control

    return SFTValCallback()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a 4-bit QLoRA SFT baseline on VeriOps.")
    parser.add_argument("--model-id", type=str, default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--run-name", type=str, default="sft_qwen1.5b")
    parser.add_argument("--data-dir", type=str, default="data")
    parser.add_argument("--out-dir", type=str, default="results")
    parser.add_argument("--ckpt-dir", type=str, default="checkpoints")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--max-steps", type=int, default=-1, help="Optional max optimizer steps override (>0 for smoke tests).")
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-seq-length", type=int, default=2048)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=0, help="0 = auto by GPU VRAM.")
    parser.add_argument("--grad-accum", type=int, default=0, help="0 = auto by GPU VRAM.")
    parser.add_argument("--resume-from-checkpoint", type=str, default=None)
    parser.add_argument("--load-in-4bit", action="store_true", help="Force 4-bit NF4 QLoRA even on >=20GB GPUs.")
    parser.add_argument("--skip-val", action="store_true", help="Skip epoch-end val evaluation (for smoke tests).")
    return parser.parse_args(argv)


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


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)

    import torch
    from peft import LoraConfig, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, set_seed
    from trl import SFTConfig, SFTTrainer

    set_seed(args.seed)
    has_cuda = torch.cuda.is_available()
    vram_gb = get_gpu_vram_gb()
    use_bf16 = (
        has_cuda
        and torch.cuda.get_device_capability(0)[0] >= 8
        and torch.cuda.is_bf16_supported()
    )
    compute_dtype = torch.bfloat16 if use_bf16 else (torch.float16 if has_cuda else torch.float32)

    bs, ga, eval_bs = resolve_sft_batch_profile(args.batch_size, args.grad_accum, vram_gb)
    use_4bit = should_use_4bit(args.model_id, args.load_in_4bit, vram_gb, use_bf16)

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    run_ckpt_dir = Path(args.ckpt_dir) / args.run_name
    best_dir = run_ckpt_dir / "best"
    final_dir = run_ckpt_dir / "final"
    val_log_path = out_dir / "training_logs" / f"{args.run_name}_val.jsonl"

    train_tasks = load_split(data_dir / "train.jsonl")
    val_tasks = load_split(data_dir / "val.jsonl")

    print(
        f"[train_sft] run_name={args.run_name} | model={args.model_id} | vram={vram_gb:.1f}GB | "
        f"4bit={use_4bit} | bf16={use_bf16} | bs={bs} | grad_accum={ga} | epochs={args.epochs} | lr={args.lr} | "
        f"train={len(train_tasks)} | val={len(val_tasks)}",
        flush=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(args.model_id, trust_remote_code=False)
    tokenizer.padding_side = "right"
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

    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=LORA_TARGET_MODULES,
    )

    sft_cfg_params = inspect.signature(SFTConfig.__init__).parameters
    use_prompt_completion = "completion_only_loss" in sft_cfg_params
    train_dataset = build_sft_dataset(train_tasks, tokenizer, use_prompt_completion=use_prompt_completion)

    raw_sft_kwargs: dict[str, Any] = {
        "output_dir": str(run_ckpt_dir),
        "num_train_epochs": args.epochs,
        "per_device_train_batch_size": bs,
        "gradient_accumulation_steps": ga,
        "learning_rate": args.lr,
        "lr_scheduler_type": "cosine",
        "weight_decay": 0.01,
        "max_grad_norm": 1.0,
        "optim": "paged_adamw_8bit" if (has_cuda and use_4bit) else ("adamw_torch_fused" if has_cuda else "adamw_torch"),
        "bf16": use_bf16,
        "fp16": has_cuda and (not use_bf16),
        "gradient_checkpointing": True,
        "gradient_checkpointing_kwargs": {"use_reentrant": False},
        "logging_steps": 10 if args.max_steps <= 0 else 1,
        "save_strategy": "epoch" if args.max_steps <= 0 else "no",
        "save_total_limit": 2,
        "seed": args.seed,
        "report_to": "none",
        "packing": False,
    }
    if args.max_steps > 0:
        raw_sft_kwargs["max_steps"] = args.max_steps

    est_total_steps = (
        args.max_steps
        if args.max_steps > 0
        else max(1, (len(train_tasks) * args.epochs) // max(1, bs * ga))
    )
    if "warmup_ratio" in sft_cfg_params:
        raw_sft_kwargs["warmup_ratio"] = 0.05
    elif "warmup_steps" in sft_cfg_params:
        raw_sft_kwargs["warmup_steps"] = max(1, int(round(0.05 * est_total_steps))) if est_total_steps >= 10 else 0
    if use_prompt_completion:
        raw_sft_kwargs["completion_only_loss"] = True
    else:
        raw_sft_kwargs["dataset_text_field"] = "text"

    if "max_length" in sft_cfg_params:
        raw_sft_kwargs["max_length"] = args.max_seq_length
    elif "max_seq_length" in sft_cfg_params:
        raw_sft_kwargs["max_seq_length"] = args.max_seq_length

    sft_config = SFTConfig(**filter_kwargs_for_callable(SFTConfig.__init__, raw_sft_kwargs))

    callbacks = []
    if not args.skip_val:
        callbacks.append(
            make_val_epoch_callback(
                run_name=args.run_name,
                val_tasks=val_tasks,
                tokenizer=tokenizer,
                val_log_path=val_log_path,
                best_dir=best_dir,
                max_new_tokens=args.max_new_tokens,
                eval_batch_size=eval_bs,
            )
        )

    trainer_params = inspect.signature(SFTTrainer.__init__).parameters
    trainer_kwargs: dict[str, Any] = {
        "model": model,
        "args": sft_config,
        "train_dataset": train_dataset,
        "peft_config": lora_config,
        "callbacks": callbacks,
    }
    if "processing_class" in trainer_params:
        trainer_kwargs["processing_class"] = tokenizer
    elif "tokenizer" in trainer_params:
        trainer_kwargs["tokenizer"] = tokenizer

    trainer = SFTTrainer(**filter_kwargs_for_callable(SFTTrainer.__init__, trainer_kwargs))

    resume_path = resolve_resume_path(args.resume_from_checkpoint, run_ckpt_dir)
    if resume_path:
        print(f"[train_sft] Resuming from checkpoint: {resume_path}", flush=True)
    trainer.train(resume_from_checkpoint=resume_path)

    final_dir.mkdir(parents=True, exist_ok=True)
    trainer.model.save_pretrained(final_dir)
    tokenizer.save_pretrained(final_dir)

    if not best_dir.exists():
        best_dir.mkdir(parents=True, exist_ok=True)
        trainer.model.save_pretrained(best_dir)
        tokenizer.save_pretrained(best_dir)

    print(f"[train_sft] Done! Best adapter: {best_dir} | Final adapter: {final_dir}", flush=True)


if __name__ == "__main__":
    main()
