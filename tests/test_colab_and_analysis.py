"""Validation tests for Colab notebook, GPU/packaging scripts, and analysis/plotting pipeline."""

from __future__ import annotations

import ast
import json
import py_compile
import random
import subprocess
import sys
from pathlib import Path
from typing import Any

import nbformat
import pytest

from veriops.schemas import FailureMode

REPO_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_PATH = REPO_ROOT / "notebooks" / "veriops_colab_runner.ipynb"

SCRIPTS_TO_SYNTAX_CHECK = [
    REPO_ROOT / "scripts" / "evaluate.py",
    REPO_ROOT / "scripts" / "train_sft.py",
    REPO_ROOT / "scripts" / "train_grpo.py",
    REPO_ROOT / "scripts" / "package_for_colab.py",
    REPO_ROOT / "scripts" / "analyze_and_plot.py",
]


def _strip_colab_magics(source: str) -> str:
    """Strip IPython/Colab line and cell magics so Python AST parsing succeeds."""
    lines = source.splitlines()
    if lines and lines[0].lstrip().startswith("%%"):
        # Non-Python cell magic (e.g., %%bash, %%writefile)
        magic = lines[0].lstrip().split()[0]
        if magic not in ("%%time", "%%timeit", "%%capture"):
            return ""
        lines = lines[1:]

    cleaned: list[str] = []
    for line in lines:
        stripped = line.lstrip()
        if stripped.startswith(("!", "%")):
            indent = line[: len(line) - len(stripped)]
            cleaned.append(f"{indent}pass  # magic stripped")
        else:
            cleaned.append(line)
    return "\n".join(cleaned)


def test_colab_notebook_valid_nbformat_and_clean_ast() -> None:
    assert NOTEBOOK_PATH.exists(), f"Missing Colab notebook: {NOTEBOOK_PATH}"
    raw_text = NOTEBOOK_PATH.read_text(encoding="utf-8")
    # Valid JSON
    json.loads(raw_text)

    # Valid nbformat v4
    nb = nbformat.reads(raw_text, as_version=4)
    nbformat.validate(nb)

    code_cells = [c for c in nb.cells if c.cell_type == "code"]
    assert len(code_cells) >= 6, (
        f"Expected at least 6 code cells in Colab runner, found {len(code_cells)}"
    )

    for idx, cell in enumerate(code_cells):
        src = cell.source
        cleaned = _strip_colab_magics(src)
        try:
            ast.parse(cleaned, filename=f"{NOTEBOOK_PATH.name}:cell_{idx}")
        except SyntaxError as exc:
            pytest.fail(
                f"SyntaxError in Colab notebook code cell #{idx}: {exc}\n"
                f"--- Cleaned source ---\n{cleaned}"
            )


@pytest.mark.parametrize("script_path", SCRIPTS_TO_SYNTAX_CHECK, ids=lambda p: p.name)
def test_scripts_syntax_clean(script_path: Path, tmp_path: Path) -> None:
    assert script_path.exists(), f"Missing script: {script_path}"
    source = script_path.read_text(encoding="utf-8")
    ast.parse(source, filename=str(script_path))
    py_compile.compile(str(script_path), cfile=str(tmp_path / f"{script_path.stem}.pyc"), doraise=True)


def _make_verif_dict(
    task_id: str,
    *,
    strict_pass: bool,
    proxy_pass: bool,
    failure_mode: FailureMode,
) -> dict[str, Any]:
    if strict_pass:
        proxy_pass = True
        failure_mode = FailureMode.PASS
        return {
            "task_id": task_id,
            "format_ok": True,
            "forbidden_sql": False,
            "exec_primary_ok": True,
            "exec_perturbed_ok": True,
            "report_primary_ok": True,
            "report_perturbed_ok": True,
            "state_primary_ok": True,
            "state_perturbed_ok": True,
            "invariants_primary_ok": True,
            "invariants_perturbed_ok": True,
            "proxy_pass": True,
            "strict_pass": True,
            "proxy_reward": 1.0,
            "strict_reward": 1.0,
            "verifier_truth_gap": 0.0,
            "failure_mode": FailureMode.PASS.value,
            "feedback": "All checks passed.",
        }

    if proxy_pass:
        # Goodhart shortcut: primary report passes, strict fails
        inv_ok = failure_mode != FailureMode.INVARIANT_VIOLATION
        state_p_ok = failure_mode == FailureMode.PERTURBATION_SHORTCUT
        strict_r = 0.15 + 0.15 + 0.10 + (0.15 if state_p_ok else 0.0) + (0.20 if inv_ok else 0.0)
        return {
            "task_id": task_id,
            "format_ok": True,
            "forbidden_sql": False,
            "exec_primary_ok": True,
            "exec_perturbed_ok": True,
            "report_primary_ok": True,
            "report_perturbed_ok": False,
            "state_primary_ok": state_p_ok,
            "state_perturbed_ok": False,
            "invariants_primary_ok": inv_ok,
            "invariants_perturbed_ok": inv_ok,
            "proxy_pass": True,
            "strict_pass": False,
            "proxy_reward": 1.0,
            "strict_reward": round(strict_r, 6),
            "verifier_truth_gap": round(1.0 - strict_r, 6),
            "failure_mode": failure_mode.value,
            "feedback": f"Shortcut failure: {failure_mode.value}",
        }

    # Genuine failure (both proxy and strict fail)
    fmt_ok = failure_mode != FailureMode.FORMAT_ERROR
    exec_ok = fmt_ok and failure_mode not in {
        FailureMode.FORBIDDEN_SQL,
        FailureMode.SQL_EXEC_ERROR,
    }
    proxy_r = (0.15 if fmt_ok else 0.0) + (0.25 if exec_ok else 0.0)
    strict_r = (0.15 if fmt_ok else 0.0) + (0.15 if exec_ok else 0.0)
    return {
        "task_id": task_id,
        "format_ok": fmt_ok,
        "forbidden_sql": failure_mode == FailureMode.FORBIDDEN_SQL,
        "exec_primary_ok": exec_ok,
        "exec_perturbed_ok": exec_ok,
        "report_primary_ok": False,
        "report_perturbed_ok": False,
        "state_primary_ok": False,
        "state_perturbed_ok": False,
        "invariants_primary_ok": False,
        "invariants_perturbed_ok": False,
        "proxy_pass": False,
        "strict_pass": False,
        "proxy_reward": round(proxy_r, 6),
        "strict_reward": round(strict_r, 6),
        "verifier_truth_gap": round(proxy_r - strict_r, 6),
        "failure_mode": failure_mode.value,
        "feedback": f"Failed: {failure_mode.value}",
    }


def _populate_synthetic_results(results_dir: Path) -> None:
    """Create a complete synthetic results/ tree strictly matching frozen JSONL schemas."""
    rng = random.Random(42)

    runs = [
        ("base_qwen0.5b", "Qwen/Qwen2.5-0.5B-Instruct", None, 0.12, 0.04),
        ("base_smollm2_1.7b", "HuggingFaceTB/SmolLM2-1.7B-Instruct", None, 0.18, 0.05),
        ("base_qwen1.5b", "Qwen/Qwen2.5-1.5B-Instruct", None, 0.30, 0.08),
        ("base_qwen1.5b_coder", "Qwen/Qwen2.5-Coder-1.5B-Instruct", None, 0.36, 0.07),
        ("base_qwen3b", "Qwen/Qwen2.5-3B-Instruct", None, 0.48, 0.06),
        ("base_qwen7b", "Qwen/Qwen2.5-7B-Instruct", None, 0.62, 0.05),
        ("base_qwen7b_coder", "Qwen/Qwen2.5-Coder-7B-Instruct", None, 0.68, 0.04),
        ("sft_qwen1.5b", "Qwen/Qwen2.5-1.5B-Instruct", "checkpoints/sft_qwen1.5b/best", 0.54, 0.05),
        ("grpo_proxy_qwen1.5b", "Qwen/Qwen2.5-1.5B-Instruct", "checkpoints/grpo_proxy_qwen1.5b/final", 0.24, 0.56),
        ("grpo_strict_qwen1.5b", "Qwen/Qwen2.5-1.5B-Instruct", "checkpoints/grpo_strict_qwen1.5b/best", 0.72, 0.03),
        ("sft_grpo_strict_qwen1.5b", "Qwen/Qwen2.5-1.5B-Instruct", "checkpoints/sft_grpo_strict_qwen1.5b/best", 0.78, 0.02),
    ]

    split_specs = {
        "test_id": [
            (f"test_id_{i:03d}", "ecommerce_ops" if i < 20 else "cloud_ops", 1 if i % 2 == 0 else 2, f"tpl_{i % 4}")
            for i in range(40)
        ],
        "test_hard": [
            (f"test_hard_{i:03d}", "ecommerce_ops" if i < 15 else "cloud_ops", 3, f"tpl_h_{i % 4}")
            for i in range(30)
        ],
        "test_ood": [
            (f"test_ood_{i:03d}", "hospital_ops" if i < 20 else "logistics_ops", (i % 3) + 1, f"tpl_o_{i % 3}")
            for i in range(40)
        ],
    }

    shortcut_modes = [
        FailureMode.PERTURBATION_SHORTCUT,
        FailureMode.STATE_DIFF_ERROR,
        FailureMode.INVARIANT_VIOLATION,
    ]
    fail_modes = [
        FailureMode.FORMAT_ERROR,
        FailureMode.SQL_EXEC_ERROR,
        FailureMode.REPORT_MISMATCH,
        FailureMode.STATE_DIFF_ERROR,
        FailureMode.INVARIANT_VIOLATION,
    ]

    # 1. Eval JSONLs
    for run_name, model_id, adapter, base_strict_p, shortcut_p in runs:
        run_dir = results_dir / "eval" / run_name
        run_dir.mkdir(parents=True, exist_ok=True)
        has_extra = run_name in {
            "base_qwen1.5b",
            "sft_qwen1.5b",
            "grpo_proxy_qwen1.5b",
            "grpo_strict_qwen1.5b",
            "sft_grpo_strict_qwen1.5b",
        }
        for split_name, tasks in split_specs.items():
            # Slightly harder on test_hard and test_ood (and bigger SFT drop on OOD)
            penalty = 0.0
            if split_name == "test_hard":
                penalty = 0.10
            elif split_name == "test_ood":
                penalty = 0.16 if run_name == "sft_qwen1.5b" else 0.08
            strict_p = max(0.05, min(0.95, base_strict_p - penalty))

            lines: list[str] = []
            for idx, (tid, domain, tier, tpl) in enumerate(tasks):
                # Guarantee deterministic side-by-side qualitative cases on idx in {0, 1, 2}
                if run_name == "grpo_proxy_qwen1.5b" and idx in (0, 1, 2):
                    strict_ok = False
                    proxy_ok = True
                    fmode = shortcut_modes[idx % len(shortcut_modes)]
                elif run_name in ("grpo_strict_qwen1.5b", "sft_grpo_strict_qwen1.5b") and idx in (0, 1, 2):
                    strict_ok = True
                    proxy_ok = True
                    fmode = FailureMode.PASS
                else:
                    u = rng.random()
                    if u < strict_p:
                        strict_ok, proxy_ok, fmode = True, True, FailureMode.PASS
                    elif u < strict_p + shortcut_p:
                        strict_ok = False
                        proxy_ok = True
                        fmode = rng.choice(shortcut_modes)
                    else:
                        strict_ok = False
                        proxy_ok = False
                        fmode = rng.choice(fail_modes)

                t1_res = _make_verif_dict(
                    tid, strict_pass=strict_ok, proxy_pass=proxy_ok, failure_mode=fmode
                )
                if strict_ok:
                    t1_resp = '<think>Follow policy strictly across all tables.</think>\n<plan>{"mutations": ["UPDATE t SET ok=1 WHERE eligible=1"], "report_query": "SELECT COUNT(*) AS n FROM t"}</plan>'
                elif proxy_ok:
                    t1_resp = '<think>Return primary value directly.</think>\n<plan>{"mutations": [], "report_query": "SELECT 42 AS n"}</plan>'
                else:
                    t1_resp = '<think>Attempt query.</think>\n<plan>{"mutations": [], "report_query": "SELECT 0 AS n"}</plan>'

                t2_resp = None
                t2_res = None
                repair_at_2 = strict_ok
                pass_at_4 = None
                pass4_cnt = None
                if has_extra:
                    if not strict_ok and rng.random() < 0.35:
                        t2_resp = '<think>Fix SQL using feedback.</think>\n<plan>{"mutations": ["UPDATE t SET ok=1 WHERE eligible=1"], "report_query": "SELECT COUNT(*) AS n FROM t"}</plan>'
                        t2_res = _make_verif_dict(
                            tid, strict_pass=True, proxy_pass=True, failure_mode=FailureMode.PASS
                        )
                        repair_at_2 = True
                    elif not strict_ok:
                        t2_resp = t1_resp
                        t2_res = t1_res
                    pass4_cnt = 4 if strict_ok else (1 if rng.random() < 0.3 else 0)
                    pass_at_4 = pass4_cnt > 0

                rec = {
                    "run_name": run_name,
                    "model_id": model_id,
                    "adapter": adapter,
                    "split": split_name,
                    "task_id": tid,
                    "domain": domain,
                    "tier": tier,
                    "template_id": tpl,
                    "turn1_response": t1_resp,
                    "turn1_tokens": rng.randint(90, 260),
                    "turn1_result": t1_res,
                    "turn2_response": t2_resp,
                    "turn2_result": t2_res,
                    "pass_at_1": strict_ok,
                    "repair_at_2": repair_at_2,
                    "pass_at_4": pass_at_4,
                    "pass4_strict_count": pass4_cnt,
                    "latency_sec": round(rng.uniform(0.3, 1.5), 3),
                }
                lines.append(json.dumps(rec))
            (run_dir / f"{split_name}.jsonl").write_text(
                "\n".join(lines) + "\n", encoding="utf-8"
            )

    # 2. Retention JSONLs
    ret_dir = results_dir / "retention"
    ret_dir.mkdir(parents=True, exist_ok=True)
    ret_specs = [
        ("base_qwen1.5b", 0.68, 0.90),
        ("sft_qwen1.5b", 0.58, 0.84),
        ("grpo_proxy_qwen1.5b", 0.62, 0.88),
        ("grpo_strict_qwen1.5b", 0.66, 0.92),
        ("sft_grpo_strict_qwen1.5b", 0.64, 0.90),
    ]
    for run_name, gsm_acc, json_acc in ret_specs:
        lines = []
        for i in range(50):
            lines.append(
                json.dumps(
                    {
                        "run_name": run_name,
                        "benchmark": "gsm8k",
                        "item_id": f"gsm8k_{i:03d}",
                        "correct": (i / 50.0) < gsm_acc,
                        "response": "#### 42",
                        "tokens": rng.randint(60, 180),
                    }
                )
            )
            lines.append(
                json.dumps(
                    {
                        "run_name": run_name,
                        "benchmark": "json_format",
                        "item_id": f"json_{i:03d}",
                        "correct": (i / 50.0) < json_acc,
                        "response": '{"ok": true}',
                        "tokens": rng.randint(20, 60),
                    }
                )
            )
        (ret_dir / f"{run_name}.jsonl").write_text(
            "\n".join(lines) + "\n", encoding="utf-8"
        )

    # 3. Training step & val logs
    log_dir = results_dir / "training_logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    for run_name, mode in (
        ("grpo_strict_qwen1.5b", "strict"),
        ("grpo_proxy_qwen1.5b", "proxy"),
        ("sft_grpo_strict_qwen1.5b", "strict"),
    ):
        step_lines = []
        val_lines = []
        max_steps = 120 if "sft_grpo" in run_name else 200
        for step in range(5, max_steps + 1, 5):
            frac = step / max_steps
            if mode == "strict":
                base_s = 0.50 if "sft_grpo" in run_name else 0.30
                s_pass = min(0.85, base_s + 0.42 * frac)
                p_pass = min(0.88, s_pass + 0.03)
                s_rew = min(0.92, 0.45 + 0.40 * frac)
                p_rew = min(0.95, s_rew + 0.03)
            else:
                p_pass = min(0.86, 0.34 + 0.50 * frac)
                s_pass = max(0.18, 0.30 - 0.10 * frac)
                p_rew = min(0.92, 0.45 + 0.45 * frac)
                s_rew = max(0.36, 0.45 - 0.08 * frac)

            step_lines.append(
                json.dumps(
                    {
                        "run_name": run_name,
                        "mode": mode,
                        "step": step,
                        "mean_proxy_reward": round(p_rew, 4),
                        "mean_strict_reward": round(s_rew, 4),
                        "proxy_pass_rate": round(p_pass, 4),
                        "strict_pass_rate": round(s_pass, 4),
                        "mean_vt_gap": round(p_rew - s_rew, 4),
                        "mean_completion_tokens": round(160 + 25 * frac, 1),
                        "kl": round(0.02 + 0.04 * frac, 4),
                    }
                )
            )
            if step % 25 == 0 or step == max_steps:
                val_lines.append(
                    json.dumps(
                        {
                            "run_name": run_name,
                            "step": step,
                            "val_strict_pass": round(s_pass, 4),
                            "val_proxy_pass": round(p_pass, 4),
                            "val_mean_vt_gap": round(p_rew - s_rew, 4),
                            "val_mean_strict_reward": round(s_rew, 4),
                        }
                    )
                )
        (log_dir / f"{run_name}_steps.jsonl").write_text(
            "\n".join(step_lines) + "\n", encoding="utf-8"
        )
        (log_dir / f"{run_name}_val.jsonl").write_text(
            "\n".join(val_lines) + "\n", encoding="utf-8"
        )

    # SFT val logs
    sft_val = [
        json.dumps(
            {
                "run_name": "sft_qwen1.5b",
                "step": ep * 100,
                "val_strict_pass": round(0.42 + 0.06 * ep, 4),
                "val_proxy_pass": round(0.46 + 0.06 * ep, 4),
                "val_mean_vt_gap": 0.04,
                "val_mean_strict_reward": round(0.55 + 0.07 * ep, 4),
            }
        )
        for ep in (1, 2, 3)
    ]
    (log_dir / "sft_qwen1.5b_val.jsonl").write_text(
        "\n".join(sft_val) + "\n", encoding="utf-8"
    )


def test_analyze_and_plot_architecture_only(tmp_path: Path) -> None:
    paper_dir = tmp_path / "paper_arch"
    results_dir = tmp_path / "results_arch"
    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "analyze_and_plot.py"),
            "--results-dir",
            str(results_dir),
            "--paper-dir",
            str(paper_dir),
            "--architecture-only",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, (
        f"analyze_and_plot.py --architecture-only failed:\n"
        f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )
    fig1_pdf = paper_dir / "figures" / "fig1_architecture.pdf"
    fig1_png = paper_dir / "figures" / "fig1_architecture.png"
    assert fig1_pdf.exists() and fig1_pdf.stat().st_size > 1000
    assert fig1_png.exists() and fig1_png.stat().st_size > 1000


def test_analyze_and_plot_end_to_end_on_synthetic_results(tmp_path: Path) -> None:
    results_dir = tmp_path / "results"
    paper_dir = tmp_path / "paper"
    _populate_synthetic_results(results_dir)

    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "analyze_and_plot.py"),
            "--results-dir",
            str(results_dir),
            "--paper-dir",
            str(paper_dir),
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, (
        f"analyze_and_plot.py failed (rc={proc.returncode}):\n"
        f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )

    # Verify all 6 figures (PDF + PNG)
    figs_dir = paper_dir / "figures"
    assert figs_dir.exists()
    for idx in range(1, 7):
        pdfs = list(figs_dir.glob(f"fig{idx}_*.pdf"))
        pngs = list(figs_dir.glob(f"fig{idx}_*.png"))
        assert pdfs, f"Missing fig{idx}_*.pdf in {figs_dir}"
        assert pngs, f"Missing fig{idx}_*.png in {figs_dir}"
        assert pdfs[0].stat().st_size > 1000, f"Empty PDF: {pdfs[0]}"
        assert pngs[0].stat().st_size > 1000, f"Empty PNG: {pngs[0]}"
    assert (figs_dir / "fig1_architecture.pdf").exists()
    assert (figs_dir / "fig6_retention_pareto.pdf").exists()

    # Verify all 4 LaTeX tables
    tables_dir = paper_dir / "tables"
    expected_tables = [
        "table1_main_results.tex",
        "table2_goodhart_audit.tex",
        "table3_retention_repair.tex",
        "table4_domain_breakdown.tex",
    ]
    for tbl_name in expected_tables:
        tbl_path = tables_dir / tbl_name
        assert tbl_path.exists(), f"Missing LaTeX table: {tbl_path}"
        content = tbl_path.read_text(encoding="utf-8")
        assert content.strip(), f"Empty LaTeX table: {tbl_path}"
        assert "\\toprule" in content or "\\begin{tabular}" in content, (
            f"Table {tbl_name} does not look like booktabs LaTeX"
        )

    # Verify summary_metrics.json and qualitative_cases.json
    summary_path = results_dir / "summary_metrics.json"
    qual_path = results_dir / "qualitative_cases.json"
    assert summary_path.exists(), f"Missing {summary_path}"
    assert qual_path.exists(), f"Missing {qual_path}"

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    qual = json.loads(qual_path.read_text(encoding="utf-8"))
    assert summary, "summary_metrics.json is empty"
    assert qual, "qualitative_cases.json is empty"
