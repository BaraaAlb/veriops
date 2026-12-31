"""Publish VeriOps-Bench dataset and trained QLoRA adapters to Hugging Face Hub.

Usage:
    python scripts/publish_to_hf.py --token <hf_write_token>
    # or after `hf auth login`:
    python scripts/publish_to_hf.py
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional

from huggingface_hub import HfApi


DATASET_CARD = """---
license: mit
task_categories:
  - text-generation
language:
  - en
tags:
  - rlvr
  - grpo
  - benchmark
  - sql
  - tool-use
  - goodhart
  - agents
  - sqlite
pretty_name: VeriOps-Bench
size_categories:
  - n<1K
configs:
  - config_name: default
    data_files:
      - split: train
        path: data/train.jsonl
      - split: validation
        path: data/val.jsonl
      - split: test_id
        path: data/test_id.jsonl
      - split: test_hard
        path: data/test_hard.jsonl
      - split: test_ood
        path: data/test_ood.jsonl
---

# VeriOps-Bench

**VeriOps-Bench** is a procedural, contamination-free benchmark of **980 stateful multi-table SQLite operational workflows** spanning four normalized enterprise domains and three difficulty tiers, designed to evaluate operational tool-use agents and audit **Goodhart's Law** and the **Verifier-Truth Gap ($\\Delta_{{\\text{{VT}}}}$)** in Reinforcement Learning with Verifiable Rewards (RLVR).

- **Code & Verifier Sandbox:** [https://github.com/BaraaAlb/veriops](https://github.com/BaraaAlb/veriops)
- **Preprint PDF:** [paper/main.pdf](https://github.com/BaraaAlb/veriops/blob/main/paper/main.pdf)
- **Trained LoRA Adapters:** [{username}/veriops-qwen2.5-coder-3b-adapters](https://huggingface.co/{username}/veriops-qwen2.5-coder-3b-adapters)

## Dataset Splits

| Split | Domains | Regime | Tier 1 | Tier 2 | Tier 3 | Tasks |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `train` | `ecommerce_ops`, `cloud_ops` | ID | 300 | 300 | 0 | **600** |
| `validation` (`val.jsonl`) | `ecommerce_ops`, `cloud_ops` | ID | 30 | 30 | 0 | **60** |
| `test_id` | `ecommerce_ops`, `cloud_ops` | ID | 60 | 60 | 0 | **120** |
| `test_hard` | `ecommerce_ops`, `cloud_ops` | ID-Hard | 0 | 0 | 80 | **80** |
| `test_ood` | `hospital_ops`, `logistics_ops` | OOD | 40 | 40 | 40 | **120** |
| **Total** | **4 Domains (44 Templates)** | — | **430** | **430** | **120** | **980** |

Each task bundles three isolated SQLite snapshots (`primary`, `perturbed_1`, `perturbed_2`) with randomized primary keys, row counts, boundary values, and adversarial decoys (2,940 verified databases total), explicit SQL policy invariants, and deterministic gold reasoning and workflow plans.

## Quickstart

```python
from datasets import load_dataset

ds = load_dataset("{username}/veriops-bench")
print(ds)
```

To execute full multi-DB transactional verification (`R_strict`, `R_proxy`, and `Delta_VT`) or train RLVR policies with `VeriOpsEnv`, install the repository:

```bash
git clone https://github.com/BaraaAlb/veriops.git
cd veriops && pip install -e .
```

## Citation

```bibtex
@misc{{albetar2026veriops,
  title  = {{VeriOps: Auditing Goodhart's Law and Verifier-Truth Gaps in Stateful Operational RLVR}},
  author = {{Baraa Albetar}},
  year   = {{2026}},
  doi    = {{10.5281/zenodo.25836043}},
  url    = {{https://github.com/BaraaAlb/veriops}}
}}
```
"""


MODEL_CARD = """---
license: mit
base_model: Qwen/Qwen2.5-Coder-3B-Instruct
datasets:
  - {username}/veriops-bench
language:
  - en
library_name: peft
tags:
  - lora
  - qlora
  - rlvr
  - grpo
  - sft
  - sql
  - tool-use
  - veriops
---

# VeriOps QLoRA Adapters for `Qwen2.5-Coder-3B-Instruct`

[![DOI](https://zenodo.org/badge/github/1519494973.svg)](https://doi.org/10.5281/zenodo.25836043)

This repository releases all four controlled QLoRA post-training adapters ($r=16, \\alpha=32$, 7 linear projections) trained on `Qwen/Qwen2.5-Coder-3B-Instruct` over the 600-task in-distribution split of **VeriOps-Bench** ([{username}/veriops-bench](https://huggingface.co/datasets/{username}/veriops-bench)):

- `sft/` — 3-epoch QLoRA SFT on gold `<think>` + `<plan>` workflows (`val_strict = 95.0%`)
- `grpo_strict/` — 100-step cold-start GRPO optimizing the hardened multi-DB strict oracle ($R_{{\\text{{strict}}}}$, $G=4, \\beta=0.04$)
- `grpo_proxy/` — 100-step cold-start GRPO optimizing the single-snapshot report-only proxy verifier ($R_{{\\text{{proxy}}}}$, $G=4, \\beta=0.04$)
- `sft_grpo_strict/` — 75-step warm-start GRPO-Strict initialized from `sft/` (empirical study of SFT entropy collapse)

- **Code & Verifier Sandbox:** [https://github.com/BaraaAlb/veriops](https://github.com/BaraaAlb/veriops)
- **Zenodo Archival Record (DOI):** [https://doi.org/10.5281/zenodo.25836043](https://doi.org/10.5281/zenodo.25836043)
- **Preprint PDF:** [paper/main.pdf](https://github.com/BaraaAlb/veriops/blob/main/paper/main.pdf)

## Benchmark Summary (`Qwen2.5-Coder-3B-Instruct` Family)

| Variant | ID Strict@1 | ID Pass@4 | Hard (T3)@1 | OOD Strict@1 | OOD Pass@4 | GSM8K | JSON |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Base `Qwen2.5-Coder-3B-Instruct` | 11.7% | 15.0% | 0.0% | 19.2% | 29.2% | 74.0% | 48.0% |
| **`sft/`** | **74.2%** | **82.5%** | 0.0% | **27.5%** | **40.8%** | 74.0% | **100.0%** |
| `grpo_strict/` | 10.8% | 7.5% | 0.0% | 19.2% | 28.3% | 74.0% | **100.0%** |
| `grpo_proxy/` | 10.0% | 10.0% | 0.0% | 20.8% | 28.3% | 74.0% | **100.0%** |
| `sft_grpo_strict/` | **74.2%** | 81.7% | 0.0% | 25.0% | 37.5% | 74.0% | **100.0%** |

## Loading an Adapter with PEFT

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

base_id = "Qwen/Qwen2.5-Coder-3B-Instruct"
tokenizer = AutoTokenizer.from_pretrained(base_id)
base_model = AutoModelForCausalLM.from_pretrained(base_id, torch_dtype=torch.float16, device_map="auto")
model = PeftModel.from_pretrained(
    base_model,
    "{username}/veriops-qwen2.5-coder-3b-adapters",
    subfolder="sft",  # or "grpo_strict", "grpo_proxy", "sft_grpo_strict"
)
```

## Citation

```bibtex
@misc{{albetar2026veriops,
  title  = {{VeriOps: Auditing Goodhart's Law and Verifier-Truth Gaps in Stateful Operational RLVR}},
  author = {{Baraa Albetar}},
  year   = {{2026}},
  doi    = {{10.5281/zenodo.25836043}},
  url    = {{https://github.com/BaraaAlb/veriops}}
}}
```
"""


def publish(token: Optional[str] = None, skip_adapters: bool = False, skip_dataset: bool = False) -> None:
    root = Path(__file__).resolve().parents[1]
    api = HfApi(token=token)
    who = api.whoami()
    username = who["name"]
    print(f"Authenticated on Hugging Face as: {username}")

    # 1. Dataset repo: <username>/veriops-bench
    if not skip_dataset:
        ds_repo = f"{username}/veriops-bench"
        api.create_repo(repo_id=ds_repo, repo_type="dataset", exist_ok=True, private=False)
        api.upload_file(
            path_or_fileobj=DATASET_CARD.format(username=username).encode("utf-8"),
            path_in_repo="README.md",
            repo_id=ds_repo,
            repo_type="dataset",
            commit_message="Add VeriOps-Bench dataset card",
        )
        api.upload_folder(
            folder_path=str(root / "data"),
            path_in_repo="data",
            repo_id=ds_repo,
            repo_type="dataset",
            allow_patterns=["*.jsonl"],
            commit_message="Upload 980-task VeriOps-Bench splits (seed=42)",
        )
        print(f"Published dataset: https://huggingface.co/datasets/{ds_repo}")

    if skip_adapters:
        return

    # 2. Model repo: <username>/veriops-qwen2.5-coder-3b-adapters
    model_repo = f"{username}/veriops-qwen2.5-coder-3b-adapters"
    api.create_repo(repo_id=model_repo, repo_type="model", exist_ok=True, private=False)
    api.upload_file(
        path_or_fileobj=MODEL_CARD.format(username=username).encode("utf-8"),
        path_in_repo="README.md",
        repo_id=model_repo,
        repo_type="model",
        commit_message="Add VeriOps QLoRA adapters model card",
    )

    adapters = {
        "sft": root / "checkpoints" / "sft_qwen3b_coder" / "best",
        "grpo_strict": root / "checkpoints" / "grpo_strict_qwen3b_coder" / "best",
        "grpo_proxy": root / "checkpoints" / "grpo_proxy_qwen3b_coder" / "final",
        "sft_grpo_strict": root / "checkpoints" / "sft_grpo_strict_qwen3b_coder" / "best",
    }
    for subfolder, local_dir in adapters.items():
        if not local_dir.exists():
            raise FileNotFoundError(f"Missing adapter directory: {local_dir}")
        api.upload_folder(
            folder_path=str(local_dir),
            path_in_repo=subfolder,
            repo_id=model_repo,
            repo_type="model",
            ignore_patterns=["ref/*", "ref/**"],
            commit_message=f"Upload {subfolder} QLoRA adapter",
        )
        print(f"  Uploaded adapter subfolder: {subfolder}/")
    print(f"Published adapters: https://huggingface.co/{model_repo}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Publish VeriOps dataset and adapters to Hugging Face Hub.")
    parser.add_argument("--token", default=None, help="Hugging Face write token (optional if logged in via hf auth login)")
    parser.add_argument("--skip-adapters", action="store_true", help="Upload only the dataset repo")
    parser.add_argument("--skip-dataset", action="store_true", help="Upload only the adapters repo")
    args = parser.parse_args()
    publish(token=args.token, skip_adapters=args.skip_adapters, skip_dataset=args.skip_dataset)


if __name__ == "__main__":
    main()
