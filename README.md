# VeriOps: Auditing Goodhart's Law and Verifier-Truth Gaps in Stateful Operational RLVR

[![DOI](https://zenodo.org/badge/github/1519494973.svg)](https://doi.org/10.5281/zenodo.25836043)
[![Hugging Face Dataset](https://img.shields.io/badge/%F0%9F%A4%97%20Dataset-BaraaAl%2Fveriops--bench-FFD21E)](https://huggingface.co/datasets/BaraaAl/veriops-bench)
[![Hugging Face Adapters](https://img.shields.io/badge/%F0%9F%A4%97%20Adapters-Qwen2.5--Coder--3B-blue)](https://huggingface.co/BaraaAl/veriops-qwen2.5-coder-3b-adapters)
[![Preprint PDF](https://img.shields.io/badge/Preprint-PDF%20(24%20pp.)-b31b1b)](https://github.com/BaraaAlb/veriops/releases/latest)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**VeriOps** is a procedural, contamination-free benchmark (**VeriOps-Bench**), sub-2 ms multi-database SQLite verification sandbox (**VeriOps-Env**), and end-to-end reproducible RLVR research codebase built to audit **Goodhart's Law**, the **Verifier-Truth Gap ($\Delta_{\text{VT}}$)**, and small-model post-training dynamics in stateful operational SQL agents.

![VeriOps Architecture](paper/figures/fig1_architecture.png)

---

## Key Empirical Findings (12-Run Controlled Study on Google Colab T4)

We evaluated **8 open-weight pretrained models (0.5B–7B)** and **4 controlled QLoRA post-training regimes** on `Qwen/Qwen2.5-Coder-3B-Instruct` (`SFT`, `GRPO-Strict`, `GRPO-Proxy`, `SFT+GRPO-Strict`) across 320 held-out test tasks per run (**3,840 task evaluations** + **500 retention evaluations** + **275 GRPO optimization steps**):

| Model / Method | Params | ID Strict@1 | ID Proxy@1 | ID Shortcut | Hard (T3)@1 | OOD Strict@1 | Macro Strict@1 | Pooled Pass@4 | GSM8K | JSON |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Qwen2.5-0.5B` | 0.5B | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | — | — | — |
| `SmolLM2-1.7B` | 1.7B | 0.0% | 0.0% | 0.0% | 0.0% | 5.8% | 1.9% | — | — | — |
| `Qwen2.5-1.5B` | 1.5B | 0.0% | 0.0% | 0.0% | 0.0% | 5.0% | 1.7% | — | — | — |
| `Qwen2.5-Coder-1.5B` | 1.5B | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | — | — | — |
| `Qwen2.5-3B` | 3B | 0.8% | 0.8% | 0.0% | 0.0% | 19.2% | 6.7% | — | — | — |
| `Qwen2.5-Coder-3B (Base)` | 3B | 11.7% | 13.3% | 1.7% | 0.0% | 19.2% | 10.3% | 16.6% | 74.0% | 48.0% |
| `Qwen2.5-7B` | 7B | 10.0% | 20.0% | **10.0%** | 0.0% | 19.2% | 9.7% | — | — | — |
| `Qwen2.5-Coder-7B` | 7B | 20.8% | 34.2% | **13.3%** | 0.0% | **31.7%** | 17.5% | — | — | — |
| **`SFT (Coder-3B)`** | 3B | **74.2%** | 78.3% | 4.2% | 0.0% | **27.5%** | **33.9%** | **46.2%** | 74.0% | **100.0%** |
| `GRPO-Proxy (Coder-3B)` | 3B | 10.0% | 11.7% | 1.7% | 0.0% | 20.8% | 10.3% | 14.4% | 74.0% | **100.0%** |
| `GRPO-Strict (Coder-3B)` | 3B | 10.8% | 12.5% | 1.7% | 0.0% | 19.2% | 10.0% | 13.4% | 74.0% | **100.0%** |
| `SFT+GRPO-Strict (Coder-3B)` | 3B | **74.2%** | 78.3% | 4.2% | 0.0% | 25.0% | 33.1% | 44.7% | 74.0% | **100.0%** |

### Four Scientific Takeaways

1. **Zero-Shot Proxy Inflation Scales with Capability:** Single-snapshot report-only proxy verifiers ($R_{\text{proxy}}$) drastically overestimate strong pretrained models: `Qwen2.5-7B` appears **2.0×** better under the proxy (20.0% vs. 10.0% strict on ID; 10.0% shortcuts), and `Qwen2.5-Coder-7B` exhibits **13.3% ID shortcuts** (34.2% proxy vs. 20.8% strict — nearly 40% of proxy passes silently drop audit logs or violate invariants) and **4.2% OOD shortcuts**.
2. **SFT Delivers Massive ID Gains (+62.5 pp) and Positive OOD Transfer (+8.3 pp), Yet Hits a 0.0% Tier-3 Ceiling:** 3-epoch QLoRA SFT lifts `Coder-3B` from 11.7% $\to$ **74.2%** ID Strict@1 ($p = 5.29 \times 10^{-23}$, 3.6× `Coder-7B`; 82.5% ID Pass@4) and transfers to unseen `logistics_ops` Tier 2 (25.0% vs. 0.0% base & 0.0% `Coder-7B`; 40.8% OOD Pass@4). Yet **every single model scores 0.0% on compositional Tier-3 tasks (`test_hard`)**, exposing a stark difficulty-generalization wall.
3. **Two-Sided RLVR Failure Regimes under Academic Compute:**
   - *Cold-Start Sparsity (`GRPO-Strict` / `GRPO-Proxy`, 100 steps, $G=4$):* Both runs climb cleanly on validation partial strict reward (`0.258 → 0.331` Strict; `0.274 → 0.347` Proxy), slash format errors by >50%, and boost JSON compliance from 48% $\to$ 100%, yet small-group exploration ($G=4$) from an 11.7% base policy cannot clear the end-to-end exact-match SQL sparsity barrier within 100 steps.
   - *SFT Entropy Collapse (`SFT+GRPO-Strict`, 75 steps):* Warm-starting GRPO from a converged 3-epoch SFT adapter (95.0% `val_strict`) collapses token entropy to $\sim 10^{-4}$, yielding zero within-group reward variance (`KL = 0.0`, $\Delta_{\text{VT}} = 0.0$) and freezing test accuracy at SFT levels.
4. **Zero Catastrophic Forgetting & +52.0 pp Structured-Output Transfer:** All four post-trained adapters preserve exact base GSM8K performance (**74.0%**) while driving strict JSON schema extraction from **48.0% → 100.0%**.

See the compiled preprint in [`paper/main.pdf`](paper/main.pdf), generated statistical tables in [`paper/tables/`](paper/tables/), publication figures in [`paper/figures/`](paper/figures/), and automatically extracted real shortcut traces in [`results/qualitative_cases.json`](results/qualitative_cases.json).

---

## Dataset Composition (`VeriOps-Bench`)

| Split | Domains | Regime | Tier 1 | Tier 2 | Tier 3 | Total Tasks |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `data/train.jsonl` | `ecommerce_ops`, `cloud_ops` (24 templates) | ID | 300 | 300 | 0 | **600** |
| `data/val.jsonl` | `ecommerce_ops`, `cloud_ops` (24 templates) | ID | 30 | 30 | 0 | **60** |
| `data/test_id.jsonl` | `ecommerce_ops`, `cloud_ops` (24 templates) | ID | 60 | 60 | 0 | **120** |
| `data/test_hard.jsonl` | `ecommerce_ops`, `cloud_ops` (8 T3 templates) | ID-Hard | 0 | 0 | 80 | **80** |
| `data/test_ood.jsonl` | `hospital_ops`, `logistics_ops` (20 templates) | OOD | 40 | 40 | 40 | **120** |
| **Total** | **4 Normalized Domains (44 templates)** | — | **430** | **430** | **120** | **980** |

Every task instantiates **3 isolated SQLite snapshots** (`primary`, `perturbed_1`, `perturbed_2`) with distinct primary keys, row counts, boundary values, and adversarial decoys (2,940 databases total, 100% gold-oracle verified, 1.64 ms/rollout mean verification latency on CPU).

---

## Quickstart (Local CPU Setup)

### 1. Create Environment & Install `veriops`

Using [`uv`](https://docs.astral.sh/uv/) (Python >= 3.11):

```bash
uv venv .venv
# Windows PowerShell:
uv pip install --python .venv/Scripts/python.exe -e .
# Linux / macOS:
# uv pip install --python .venv/bin/python -e .
```

### 2. Generate Deterministic Benchmark Splits

```bash
python -m veriops.generator --out-dir data --seed 42
```

### 3. Run the Verification & Adversarial Goodhart Test Suite

```bash
pytest -v
```

Verifies split counts, strict ID/OOD isolation, 100% gold-oracle pass rate across all 980 tasks (2,940 DB executions), SQL safety guards, all 4 adversarial Goodhart shortcuts across all 4 domains, `VeriOpsEnv` two-turn repair, Colab notebook AST validity, and end-to-end statistical/plotting pipeline checks.

---

## Reproducing GPU Experiments on Google Colab

1. **Build the lightweight Colab bundle (< 2 MB):**
   ```bash
   python scripts/package_for_colab.py
   ```
2. **Run [`notebooks/veriops_colab_runner.ipynb`](notebooks/veriops_colab_runner.ipynb)** (or automate via `google-colab-cli`):
   - **Calibration Gate:** Evaluates candidate scales on `data/val.jsonl` (`n=60`), selecting `Qwen/Qwen2.5-Coder-3B-Instruct`.
   - **Stage A (8-Model Baseline Benchmark):** Evaluates `0.5B` through `Coder-7B` across `test_id`, `test_hard`, `test_ood` (+ `Repair@2`, `Pass@4`, and GSM8K/JSON retention on `base_qwen3b_coder`).
   - **Stages B–E (4-Way Controlled Post-Training on `Qwen2.5-Coder-3B-Instruct`):**
     - `sft_qwen3b_coder` (3-epoch QLoRA SFT)
     - `grpo_strict_qwen3b_coder` (100-step GRPO on $R_{\text{strict}}$, $G=4$, $\beta=0.04$)
     - `grpo_proxy_qwen3b_coder` (100-step GRPO on $R_{\text{proxy}}$, logging live $\Delta_{\text{VT}}$)
     - `sft_grpo_strict_qwen3b_coder` (75-step GRPO-Strict warm-started from best SFT adapter)

---

## Local Statistical Analysis, Figures & Paper Build

```bash
# Recompute bootstrap CIs, exact paired McNemar tests, qualitative cases, 4 LaTeX tables & 6 figures:
python scripts/analyze_and_plot.py --results-dir results --paper-dir paper

# Compile final preprint PDF (Tectonic or pdflatex + bibtex):
tectonic -X compile paper/main.tex
# Or:
# cd paper && pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex
```

---

## Repository Layout

```text
.
├── pyproject.toml                   # Package metadata & CPU / [colab] dependencies
├── README.md                        # Project overview, real findings & reproduction guide
├── veriops/                         # Core benchmark & RLVR library
│   ├── schemas.py                   # Pydantic v2 schemas & 8-class FailureMode taxonomy
│   ├── prompts.py                   # System, task, two-turn repair, & SFT prompts
│   ├── verifier.py                  # Multi-DB SQLite sandbox, safety guard, R_proxy & R_strict
│   ├── env.py                       # Gymnasium VeriOpsEnv & TRL GRPO reward hook
│   ├── generator.py                 # Deterministic 980-task multi-split generator
│   └── domains/                     # ecommerce.py, cloud.py (ID); hospital.py, logistics.py (OOD)
├── scripts/
│   ├── evaluate.py                  # Batched eval, Repair@2, Pass@4, GSM8K & JSON retention
│   ├── train_sft.py                 # QLoRA/bf16 SFT trainer (TRL SFTTrainer)
│   ├── train_grpo.py                # QLoRA/bf16 GRPO trainer (strict/proxy + VRAM auto-scaling)
│   ├── package_for_colab.py         # Lightweight Colab zip bundler
│   └── analyze_and_plot.py          # Bootstrap CIs, McNemar tests, 4 LaTeX tables & 6 figures
├── notebooks/
│   └── veriops_colab_runner.ipynb   # End-to-end turnkey Google Colab runner
├── data/                            # Deterministic 980-task JSONL splits (seed=42)
├── results/                         # Raw Colab JSONL logs + summary_metrics.json + qualitative_cases.json
├── paper/
│   ├── main.tex                     # Complete NeurIPS/arXiv preprint manuscript
│   ├── main.pdf                     # Compiled camera-ready preprint PDF
│   ├── references.bib               # 19 verified BibTeX references
│   ├── figures/                     # 300-DPI vector PDF + PNG figures (fig1–fig6)
│   └── tables/                      # Auto-generated LaTeX booktabs fragments (table1–table4)
└── tests/                           # 35-test automated QA, oracle, Goodhart, env & analysis suite
```

---

## Citation

If you find **VeriOps-Bench** or **VeriOps-Env** useful, please cite:

```bibtex
@misc{albetar2026veriops,
  title  = {VeriOps: Auditing Goodhart's Law and Verifier-Truth Gaps in Stateful Operational RLVR},
  author = {Baraa Albetar},
  year   = {2026},
  doi    = {10.5281/zenodo.25836043},
  url    = {https://github.com/BaraaAlb/veriops}
}
```

## Author & Contact

**Baraa Albetar** — Independent Research, Münster, Germany ([bara2bit@gmail.com](mailto:bara2bit@gmail.com) · [GitHub](https://github.com/BaraaAlb))
