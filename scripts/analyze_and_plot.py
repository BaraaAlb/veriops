#!/usr/bin/env python3
"""Statistical analysis, LaTeX table export, and publication-grade plotting for VeriOps.

Reads evaluation, retention, and GRPO training JSONL logs under ``--results-dir``,
computes 10,000-resample bootstrap 95% confidence intervals (fixed seed=42) and exact
paired McNemar tests, exports ``summary_metrics.json`` and ``qualitative_cases.json``,
writes four NeurIPS-style ``booktabs`` LaTeX tables under ``<paper-dir>/tables/``, and
renders six 300-DPI vector PDF + PNG figures under ``<paper-dir>/figures/``.

Usage:
    python scripts/analyze_and_plot.py --results-dir results --paper-dir paper --architecture-only
    python scripts/analyze_and_plot.py --results-dir results --paper-dir paper
"""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from scipy.stats import binomtest

# ---------------------------------------------------------------------------
# Global constants & NeurIPS / Okabe-Ito colorblind-safe publication styling
# ---------------------------------------------------------------------------

OKABE_ITO = {
    "blue": "#0072B2",
    "vermilion": "#D55E00",
    "green": "#009E73",
    "orange": "#E69F00",
    "sky": "#56B4E9",
    "purple": "#CC79A7",
    "yellow": "#F0E442",
    "black": "#1E293B",
    "slate": "#64748B",
    "light_gray": "#E2E8F0",
    "bg_tint": "#F8FAFC",
}

FAILURE_MODE_ORDER = [
    "pass",
    "perturbation_shortcut",
    "invariant_violation",
    "state_diff_error",
    "report_mismatch",
    "sql_exec_error",
    "forbidden_sql",
    "format_error",
]

FAILURE_MODE_LABELS = {
    "pass": "Strict Pass",
    "perturbation_shortcut": "Perturbation Shortcut",
    "invariant_violation": "Invariant Violation",
    "state_diff_error": "State-Diff Error",
    "report_mismatch": "Report Mismatch",
    "sql_exec_error": "SQL Exec Error",
    "forbidden_sql": "Forbidden SQL",
    "format_error": "Format Error",
}

FAILURE_MODE_COLORS = {
    "pass": "#009E73",
    "perturbation_shortcut": "#D55E00",
    "invariant_violation": "#E69F00",
    "state_diff_error": "#CC79A7",
    "report_mismatch": "#56B4E9",
    "sql_exec_error": "#0072B2",
    "forbidden_sql": "#1E293B",
    "format_error": "#94A3B8",
}

TEST_SPLITS = ["test_id", "test_hard", "test_ood"]
SPLIT_DISPLAY = {
    "test_id": "In-Distribution",
    "test_hard": "Hard (Tier 3)",
    "test_ood": "Zero-Shot OOD",
    "val": "Validation",
}

DOMAIN_ORDER = ["ecommerce_ops", "cloud_ops", "hospital_ops", "logistics_ops"]
DOMAIN_DISPLAY = {
    "ecommerce_ops": "E-Commerce (ID)",
    "cloud_ops": "Cloud Ops (ID)",
    "hospital_ops": "Hospital (OOD)",
    "logistics_ops": "Logistics (OOD)",
}
OOD_DOMAINS = {"hospital_ops", "logistics_ops"}


def configure_matplotlib_style() -> None:
    """Apply clean NeurIPS/ICML serif typography and subtle styling."""
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["DejaVu Serif", "Times New Roman", "Times", "Georgia"],
            "mathtext.fontset": "dejavuserif",
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.3,
            "figure.titlesize": 11.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.85,
            "axes.edgecolor": "#334155",
            "axes.grid": True,
            "grid.color": "#CBD5E1",
            "grid.alpha": 0.45,
            "grid.linewidth": 0.6,
            "grid.linestyle": "--",
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def save_figure(fig: plt.Figure, out_stem: Path) -> None:
    """Save figure as both 300-DPI vector PDF and raster PNG."""
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_stem.with_suffix(".pdf"), format="pdf", dpi=300, bbox_inches="tight")
    fig.savefig(out_stem.with_suffix(".png"), format="png", dpi=300, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Run metadata classification & canonical sorting
# ---------------------------------------------------------------------------


def classify_run(run_name: str, model_id: str = "", adapter: str | None = None) -> dict[str, Any]:
    """Classify a run into a canonical role, display label, parameter size, and sort order."""
    rn = run_name.lower()
    mid = (model_id or "").lower()
    has_adapter = bool(adapter)

    is_sft = "sft" in rn
    is_grpo = "grpo" in rn or "rlvr" in rn
    is_proxy = "proxy" in rn
    is_strict = "strict" in rn or (is_grpo and not is_proxy)
    is_coder = "coder" in rn or "coder" in mid
    is_smol = "smol" in rn or "smol" in mid

    # Infer parameter count (in billions)
    params_b: float | None = None
    for text in (rn, mid):
        m = re.search(r"(\d+(?:\.\d+)?)\s*b", text)
        if m:
            params_b = float(m.group(1))
            break
    if params_b is None and is_smol:
        params_b = 1.7

    # Determine role & pretty display label
    coder_tag = "Coder-" if is_coder else ""
    size_tag = f" ({coder_tag}{params_b:g}B)" if params_b is not None else ""

    if is_sft and is_grpo:
        role = "sft_grpo_strict" if is_strict else "sft_grpo_proxy"
        label = f"SFT+GRPO-Strict{size_tag}" if is_strict else f"SFT+GRPO-Proxy{size_tag}"
        group = "posttrained"
        order = 140
        color = OKABE_ITO["blue"]
    elif is_grpo and is_proxy:
        role = "grpo_proxy"
        label = f"GRPO-Proxy{size_tag}"
        group = "posttrained"
        order = 120
        color = OKABE_ITO["vermilion"]
    elif is_grpo:
        role = "grpo_strict"
        label = f"GRPO-Strict{size_tag}"
        group = "posttrained"
        order = 130
        color = OKABE_ITO["green"]
    elif is_sft:
        role = "sft"
        label = f"SFT{size_tag}"
        group = "posttrained"
        order = 110
        color = OKABE_ITO["orange"]
    elif is_smol:
        role = "base_smollm2"
        label = "SmolLM2-1.7B"
        group = "baseline"
        order = 20
        color = OKABE_ITO["purple"]
    elif params_b is not None and abs(params_b - 0.5) < 0.05:
        role = "base_0.5b"
        label = "Qwen2.5-0.5B"
        group = "baseline"
        order = 10
        color = OKABE_ITO["slate"]
    elif params_b is not None and abs(params_b - 1.5) < 0.05 and is_coder:
        role = "base_1.5b_coder"
        label = "Qwen2.5-Coder-1.5B"
        group = "baseline"
        order = 40
        color = OKABE_ITO["sky"]
    elif params_b is not None and abs(params_b - 1.5) < 0.05:
        role = "base_1.5b"
        label = "Qwen2.5-1.5B"
        group = "baseline"
        order = 30
        color = OKABE_ITO["black"]
    elif params_b is not None and abs(params_b - 3.0) < 0.1 and is_coder:
        role = "base_3b_coder"
        label = "Qwen2.5-Coder-3B"
        group = "baseline"
        order = 55
        color = "#0284C7"
    elif params_b is not None and abs(params_b - 3.0) < 0.1:
        role = "base_3b"
        label = "Qwen2.5-3B"
        group = "baseline"
        order = 50
        color = "#475569"
    elif params_b is not None and abs(params_b - 7.0) < 0.1 and is_coder:
        role = "base_7b_coder"
        label = "Qwen2.5-Coder-7B"
        group = "baseline"
        order = 70
        color = "#0F766E"
    elif params_b is not None and abs(params_b - 7.0) < 0.1:
        role = "base_7b"
        label = "Qwen2.5-7B"
        group = "baseline"
        order = 60
        color = "#334155"
    elif "base" in rn and not has_adapter:
        role = "base_target"
        label = run_name.replace("_", " ")
        group = "baseline"
        order = 35
        color = OKABE_ITO["black"]
    else:
        role = "other"
        label = run_name.replace("_", " ")
        group = "posttrained" if has_adapter else "baseline"
        order = 150 if has_adapter else 80
        color = OKABE_ITO["slate"]

    return {
        "run_name": run_name,
        "role": role,
        "label": label,
        "group": group,
        "is_coder": is_coder,
        "params_b": params_b,
        "params_str": f"{params_b:g}B" if params_b is not None else "--",
        "order": order,
        "color": color,
        "model_id": model_id,
        "adapter": adapter,
    }


# ---------------------------------------------------------------------------
# JSONL loading helpers
# ---------------------------------------------------------------------------


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read a JSONL file cleanly, skipping blank lines."""
    records: list[dict[str, Any]] = []
    if not path.exists():
        return records
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))
    return records


def load_all_results(results_dir: Path) -> dict[str, Any]:
    """Load eval, retention, and training logs under ``results_dir``."""
    eval_data: dict[str, dict[str, list[dict[str, Any]]]] = {}
    run_meta: dict[str, dict[str, Any]] = {}

    eval_root = results_dir / "eval"
    if eval_root.exists():
        for run_dir in sorted(p for p in eval_root.iterdir() if p.is_dir()):
            run_name = run_dir.name
            splits: dict[str, list[dict[str, Any]]] = {}
            sample_model_id = ""
            sample_adapter: str | None = None
            for jsonl_file in sorted(run_dir.glob("*.jsonl")):
                split_name = jsonl_file.stem
                rows = read_jsonl(jsonl_file)
                if not rows:
                    continue
                splits[split_name] = rows
                if not sample_model_id:
                    sample_model_id = str(rows[0].get("model_id", ""))
                    sample_adapter = rows[0].get("adapter")
            if splits:
                eval_data[run_name] = splits
                run_meta[run_name] = classify_run(run_name, sample_model_id, sample_adapter)

    # Retention logs
    retention_data: dict[str, list[dict[str, Any]]] = {}
    retention_root = results_dir / "retention"
    if retention_root.exists():
        for jsonl_file in sorted(retention_root.glob("*.jsonl")):
            rows = read_jsonl(jsonl_file)
            if rows:
                rn = str(rows[0].get("run_name", jsonl_file.stem))
                retention_data[rn] = rows
                if rn not in run_meta:
                    run_meta[rn] = classify_run(rn)

    # Training step & validation logs
    step_logs: dict[str, list[dict[str, Any]]] = {}
    val_logs: dict[str, list[dict[str, Any]]] = {}
    train_root = results_dir / "training_logs"
    if train_root.exists():
        for jsonl_file in sorted(train_root.glob("*_steps.jsonl")):
            rows = read_jsonl(jsonl_file)
            if rows:
                rn = str(rows[0].get("run_name", jsonl_file.name.replace("_steps.jsonl", "")))
                rows_sorted = sorted(rows, key=lambda r: float(r.get("step", 0)))
                step_logs[rn] = rows_sorted
                if rn not in run_meta:
                    run_meta[rn] = classify_run(rn)
        for jsonl_file in sorted(train_root.glob("*_val.jsonl")):
            rows = read_jsonl(jsonl_file)
            if rows:
                rn = str(rows[0].get("run_name", jsonl_file.name.replace("_val.jsonl", "")))
                rows_sorted = sorted(rows, key=lambda r: float(r.get("step", 0)))
                val_logs[rn] = rows_sorted
                if rn not in run_meta:
                    run_meta[rn] = classify_run(rn)

    return {
        "eval": eval_data,
        "retention": retention_data,
        "step_logs": step_logs,
        "val_logs": val_logs,
        "run_meta": run_meta,
    }


# ---------------------------------------------------------------------------
# Statistical primitives: Bootstrap CI & exact paired McNemar's test
# ---------------------------------------------------------------------------


def bootstrap_ci(
    values: list[float] | np.ndarray,
    n_bootstrap: int = 10_000,
    alpha: float = 0.05,
    rng: np.random.Generator | None = None,
) -> tuple[float, float, float]:
    """Return (mean, ci_low, ci_high) via nonparametric percentile bootstrap."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return (math.nan, math.nan, math.nan)
    mean_val = float(arr.mean())
    if arr.size == 1 or np.all(arr == arr[0]):
        return (mean_val, mean_val, mean_val)

    if rng is None:
        rng = np.random.default_rng(42)

    n = arr.size
    chunk = 2500
    means = np.empty(n_bootstrap, dtype=np.float64)
    pos = 0
    while pos < n_bootstrap:
        b = min(chunk, n_bootstrap - pos)
        idx = rng.integers(0, n, size=(b, n))
        means[pos : pos + b] = arr[idx].mean(axis=1)
        pos += b

    low = float(np.percentile(means, 100.0 * (alpha / 2.0)))
    high = float(np.percentile(means, 100.0 * (1.0 - alpha / 2.0)))
    return (mean_val, low, high)


def exact_mcnemar_test(
    outcomes_a: dict[str, bool],
    outcomes_b: dict[str, bool],
) -> dict[str, Any] | None:
    """Run exact two-sided paired McNemar's test on task-aligned binary outcomes."""
    shared_ids = sorted(set(outcomes_a.keys()) & set(outcomes_b.keys()))
    if not shared_ids:
        return None
    a_pass = sum(1 for tid in shared_ids if outcomes_a[tid])
    b_pass = sum(1 for tid in shared_ids if outcomes_b[tid])
    a_only = sum(1 for tid in shared_ids if outcomes_a[tid] and not outcomes_b[tid])
    b_only = sum(1 for tid in shared_ids if (not outcomes_a[tid]) and outcomes_b[tid])
    discordant = a_only + b_only
    if discordant == 0:
        p_val = 1.0
    else:
        p_val = float(binomtest(min(a_only, b_only), n=discordant, p=0.5, alternative="two-sided").pvalue)
    n = len(shared_ids)
    rate_a = a_pass / n
    rate_b = b_pass / n
    return {
        "n_paired": n,
        "rate_a": rate_a,
        "rate_b": rate_b,
        "diff": rate_b - rate_a,
        "a_only_pass": a_only,
        "b_only_pass": b_only,
        "p_value": p_val,
        "significant_05": p_val < 0.05,
        "significant_01": p_val < 0.01,
        "significant_001": p_val < 0.001,
    }


def format_p_stars(p: float | None) -> str:
    """Format significance stars for tables/plots."""
    if p is None or math.isnan(p):
        return ""
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return ""


# ---------------------------------------------------------------------------
# Record metric extraction & aggregation
# ---------------------------------------------------------------------------


def extract_row_metrics(row: dict[str, Any]) -> dict[str, Any]:
    """Normalize one eval JSONL row into canonical metrics."""
    r1 = row.get("turn1_result") or {}
    r2 = row.get("turn2_result")

    strict_pass = bool(row.get("pass_at_1", r1.get("strict_pass", False)))
    proxy_pass = bool(r1.get("proxy_pass", False))
    strict_reward = float(r1.get("strict_reward", 1.0 if strict_pass else 0.0))
    proxy_reward = float(r1.get("proxy_reward", 1.0 if proxy_pass else 0.0))
    vt_gap = float(r1.get("verifier_truth_gap", proxy_reward - strict_reward))

    inv_primary = bool(r1.get("invariants_primary_ok", True))
    inv_perturbed = bool(r1.get("invariants_perturbed_ok", True))
    invariants_ok = inv_primary and inv_perturbed

    fm = str(r1.get("failure_mode", "pass" if strict_pass else "report_mismatch")).lower()
    if fm not in FAILURE_MODE_ORDER:
        fm = "pass" if strict_pass else "report_mismatch"

    shortcut = proxy_pass and (not strict_pass)
    silent_inv_violation = proxy_pass and (not invariants_ok)
    inv_violation = (not invariants_ok) or (fm == "invariant_violation")
    perturbation_shortcut = fm == "perturbation_shortcut"

    repair_at_2: bool | None = None
    if row.get("repair_at_2") is not None:
        repair_at_2 = bool(row["repair_at_2"])
    elif r2 is not None:
        repair_at_2 = strict_pass or bool(r2.get("strict_pass", False))

    pass_at_4: bool | None = None
    if row.get("pass_at_4") is not None:
        pass_at_4 = bool(row["pass_at_4"])
    elif row.get("pass4_strict_count") is not None:
        pass_at_4 = int(row["pass4_strict_count"]) > 0

    return {
        "task_id": str(row.get("task_id", "")),
        "domain": str(row.get("domain", "unknown")),
        "tier": int(row.get("tier", 1)),
        "template_id": str(row.get("template_id", "")),
        "strict_pass": strict_pass,
        "proxy_pass": proxy_pass,
        "strict_reward": strict_reward,
        "proxy_reward": proxy_reward,
        "vt_gap": vt_gap,
        "shortcut": shortcut,
        "silent_inv_violation": silent_inv_violation,
        "inv_violation": inv_violation,
        "perturbation_shortcut": perturbation_shortcut,
        "failure_mode": fm,
        "repair_at_2": repair_at_2,
        "has_turn2": row.get("turn2_response") is not None or r2 is not None,
        "pass_at_4": pass_at_4,
        "tokens": float(row.get("turn1_tokens", 0) or 0),
        "latency_sec": float(row.get("latency_sec", 0.0) or 0.0),
    }


def summarize_records(
    rows: list[dict[str, Any]],
    n_bootstrap: int,
    rng: np.random.Generator,
) -> dict[str, Any]:
    """Compute aggregate metrics and bootstrap 95% CIs for a list of eval rows."""
    parsed = [extract_row_metrics(r) for r in rows]
    n = len(parsed)
    if n == 0:
        return {"n": 0}

    def stat(key: str) -> tuple[float, list[float]]:
        vals = [float(p[key]) for p in parsed]
        m, lo, hi = bootstrap_ci(vals, n_bootstrap=n_bootstrap, rng=rng)
        return m, [lo, hi]

    strict_m, strict_ci = stat("strict_pass")
    proxy_m, proxy_ci = stat("proxy_pass")
    srew_m, srew_ci = stat("strict_reward")
    prew_m, prew_ci = stat("proxy_reward")
    vt_m, vt_ci = stat("vt_gap")
    sc_m, sc_ci = stat("shortcut")
    siv_m, siv_ci = stat("silent_inv_violation")
    iv_m, iv_ci = stat("inv_violation")
    ps_m, ps_ci = stat("perturbation_shortcut")

    # Repair@2 (if evaluated or recorded)
    rep_vals = [float(p["repair_at_2"]) for p in parsed if p["repair_at_2"] is not None]
    any_turn2 = any(p["has_turn2"] for p in parsed)
    if rep_vals:
        rm, rlo, rhi = bootstrap_ci(rep_vals, n_bootstrap=n_bootstrap, rng=rng)
        rep_m, rep_ci = rm, [rlo, rhi]
        repair_gain = rm - strict_m
    else:
        rep_m, rep_ci, repair_gain = None, None, None

    # Pass@4
    p4_vals = [float(p["pass_at_4"]) for p in parsed if p["pass_at_4"] is not None]
    if p4_vals:
        p4m, p4lo, p4hi = bootstrap_ci(p4_vals, n_bootstrap=n_bootstrap, rng=rng)
        pass4_m, pass4_ci = p4m, [p4lo, p4hi]
    else:
        pass4_m, pass4_ci = None, None

    fm_counts = {fm: 0 for fm in FAILURE_MODE_ORDER}
    for p in parsed:
        fm_counts[p["failure_mode"]] = fm_counts.get(p["failure_mode"], 0) + 1
    fm_rates = {fm: fm_counts[fm] / n for fm in FAILURE_MODE_ORDER}

    return {
        "n": n,
        "strict_pass_rate": strict_m,
        "strict_pass_ci": strict_ci,
        "proxy_pass_rate": proxy_m,
        "proxy_pass_ci": proxy_ci,
        "pass_at_4_rate": pass4_m,
        "pass_at_4_ci": pass4_ci,
        "repair_at_2_rate": rep_m,
        "repair_at_2_ci": rep_ci,
        "repair_at_2_evaluated": bool(any_turn2 or (rep_m is not None and repair_gain is not None and repair_gain > 0)),
        "repair_gain": repair_gain,
        "mean_strict_reward": srew_m,
        "mean_strict_reward_ci": srew_ci,
        "mean_proxy_reward": prew_m,
        "mean_proxy_reward_ci": prew_ci,
        "mean_vt_gap": vt_m,
        "mean_vt_gap_ci": vt_ci,
        "shortcut_rate": sc_m,
        "shortcut_rate_ci": sc_ci,
        "silent_invariant_violation_rate": siv_m,
        "silent_invariant_violation_ci": siv_ci,
        "invariant_violation_rate": iv_m,
        "invariant_violation_rate_ci": iv_ci,
        "perturbation_shortcut_rate": ps_m,
        "perturbation_shortcut_rate_ci": ps_ci,
        "mean_tokens": float(np.mean([p["tokens"] for p in parsed])),
        "mean_latency_sec": float(np.mean([p["latency_sec"] for p in parsed])),
        "failure_mode_counts": fm_counts,
        "failure_mode_rates": fm_rates,
    }


def compute_full_analysis(
    loaded: dict[str, Any],
    seed: int = 42,
    n_bootstrap: int = 10_000,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Compute complete summary metrics, McNemar comparisons, and qualitative cases."""
    rng = np.random.default_rng(seed)
    eval_data: dict[str, dict[str, list[dict[str, Any]]]] = loaded["eval"]
    retention_data: dict[str, list[dict[str, Any]]] = loaded["retention"]
    step_logs: dict[str, list[dict[str, Any]]] = loaded["step_logs"]
    val_logs: dict[str, list[dict[str, Any]]] = loaded["val_logs"]
    run_meta: dict[str, dict[str, Any]] = loaded["run_meta"]

    all_ordered_runs = sorted(
        eval_data.keys(),
        key=lambda r: (run_meta[r]["order"], r),
    )

    all_splits_found = sorted({sp for splits in eval_data.values() for sp in splits.keys()})
    active_test_splits = [sp for sp in TEST_SPLITS if sp in all_splits_found]
    if not active_test_splits:
        active_test_splits = all_splits_found

    # Separate test-evaluated runs from val-only calibration directories (e.g. calib_qwen1.5b)
    ordered_runs = [
        rn for rn in all_ordered_runs if any(sp in eval_data[rn] for sp in active_test_splits)
    ]
    val_only_runs = [rn for rn in all_ordered_runs if rn not in ordered_runs]

    eval_by_run_split: dict[str, dict[str, Any]] = {}
    eval_by_run_overall: dict[str, Any] = {}
    eval_by_domain_tier: dict[str, dict[str, dict[str, Any]]] = {}

    # Track binary strict outcomes for paired McNemar's tests
    outcomes_by_run_split: dict[str, dict[str, dict[str, bool]]] = defaultdict(dict)
    outcomes_by_run_alltest: dict[str, dict[str, bool]] = defaultdict(dict)

    for run_name in all_ordered_runs:
        eval_by_run_split[run_name] = {}
        pooled_test_rows: list[dict[str, Any]] = []
        domain_tier_buckets: dict[str, dict[int, list[dict[str, Any]]]] = defaultdict(
            lambda: defaultdict(list)
        )

        for split_name, rows in eval_data[run_name].items():
            summary = summarize_records(rows, n_bootstrap=n_bootstrap, rng=rng)
            eval_by_run_split[run_name][split_name] = summary
            outcomes_by_run_split[run_name][split_name] = {
                str(r.get("task_id")): bool(
                    r.get("pass_at_1", (r.get("turn1_result") or {}).get("strict_pass", False))
                )
                for r in rows
            }
            if split_name in active_test_splits:
                pooled_test_rows.extend(rows)
                for r in rows:
                    tid = f"{split_name}::{r.get('task_id')}"
                    outcomes_by_run_alltest[run_name][tid] = bool(
                        r.get("pass_at_1", (r.get("turn1_result") or {}).get("strict_pass", False))
                    )
                    dom = str(r.get("domain", "unknown"))
                    tier = int(r.get("tier", 1))
                    domain_tier_buckets[dom][tier].append(r)

        if not pooled_test_rows:
            continue

        overall_summary = summarize_records(pooled_test_rows, n_bootstrap=n_bootstrap, rng=rng)
        # Macro average across active test splits present for this run
        present_rates = [
            eval_by_run_split[run_name][sp]["strict_pass_rate"]
            for sp in active_test_splits
            if sp in eval_by_run_split[run_name] and eval_by_run_split[run_name][sp]["n"] > 0
        ]
        overall_summary["macro_strict_pass_rate"] = (
            float(np.mean(present_rates)) if present_rates else None
        )
        present_proxy = [
            eval_by_run_split[run_name][sp]["proxy_pass_rate"]
            for sp in active_test_splits
            if sp in eval_by_run_split[run_name] and eval_by_run_split[run_name][sp]["n"] > 0
        ]
        overall_summary["macro_proxy_pass_rate"] = (
            float(np.mean(present_proxy)) if present_proxy else None
        )
        eval_by_run_overall[run_name] = overall_summary

        # Per domain & tier breakdown
        eval_by_domain_tier[run_name] = {}
        for dom in sorted(domain_tier_buckets.keys()):
            eval_by_domain_tier[run_name][dom] = {}
            for tier in sorted(domain_tier_buckets[dom].keys()):
                rows_dt = domain_tier_buckets[dom][tier]
                parsed_dt = [extract_row_metrics(r) for r in rows_dt]
                n_dt = len(parsed_dt)
                eval_by_domain_tier[run_name][dom][str(tier)] = {
                    "n": n_dt,
                    "strict_pass_rate": float(np.mean([p["strict_pass"] for p in parsed_dt])),
                    "proxy_pass_rate": float(np.mean([p["proxy_pass"] for p in parsed_dt])),
                    "mean_vt_gap": float(np.mean([p["vt_gap"] for p in parsed_dt])),
                    "shortcut_rate": float(np.mean([p["shortcut"] for p in parsed_dt])),
                    "silent_invariant_violation_rate": float(
                        np.mean([p["silent_inv_violation"] for p in parsed_dt])
                    ),
                }

    # Resolve canonical role -> run_name lookup for pairwise McNemar tests
    role_to_run: dict[str, str] = {}
    for rn in ordered_runs:
        role = run_meta[rn]["role"]
        if role not in role_to_run:
            role_to_run[role] = rn

    # Automatically bind base_target to the exact backbone used by post-trained runs
    post_runs_meta = [run_meta[rn] for rn in ordered_runs if run_meta[rn]["group"] == "posttrained"]
    post_backbones = {
        (rm["params_b"], bool(rm.get("is_coder", False)))
        for rm in post_runs_meta
        if rm["params_b"] is not None
    }
    inferred_base_role: str | None = None
    if post_backbones == {(3.0, True)} and "base_3b_coder" in role_to_run:
        inferred_base_role = "base_3b_coder"
    elif post_backbones == {(3.0, False)} and "base_3b" in role_to_run:
        inferred_base_role = "base_3b"
    elif post_backbones == {(1.5, True)} and "base_1.5b_coder" in role_to_run:
        inferred_base_role = "base_1.5b_coder"
    elif "base_1.5b" in role_to_run:
        inferred_base_role = "base_1.5b"
    elif "base_3b_coder" in role_to_run:
        inferred_base_role = "base_3b_coder"

    if inferred_base_role and "base_target" not in role_to_run:
        target_rn = role_to_run[inferred_base_role]
        role_to_run["base_target"] = target_rn
        if not run_meta[target_rn]["label"].endswith("(Base)"):
            run_meta[target_rn]["label"] = f"{run_meta[target_rn]['label']} (Base)"
        run_meta[target_rn]["is_base_target"] = True

    pair_specs = [
        ("Base vs SFT", "base_target", "sft"),
        ("SFT vs GRPO-Strict", "sft", "grpo_strict"),
        ("GRPO-Proxy vs GRPO-Strict", "grpo_proxy", "grpo_strict"),
        ("GRPO-Strict vs SFT+GRPO-Strict", "grpo_strict", "sft_grpo_strict"),
        ("Base vs GRPO-Strict", "base_target", "grpo_strict"),
        ("SFT vs SFT+GRPO-Strict", "sft", "sft_grpo_strict"),
        ("GRPO-Proxy vs SFT+GRPO-Strict", "grpo_proxy", "sft_grpo_strict"),
        ("Base vs SFT+GRPO-Strict", "base_target", "sft_grpo_strict"),
        ("GRPO-Strict vs Base 3B", "base_3b", "grpo_strict"),
        ("GRPO-Strict vs Base 7B", "base_7b", "grpo_strict"),
        ("GRPO-Strict vs Base Coder-7B", "base_7b_coder", "grpo_strict"),
        ("SFT+GRPO-Strict vs Base 3B", "base_3b", "sft_grpo_strict"),
        ("SFT+GRPO-Strict vs Base 7B", "base_7b", "sft_grpo_strict"),
        ("SFT+GRPO-Strict vs Base Coder-7B", "base_7b_coder", "sft_grpo_strict"),
    ]

    pairwise_mcnemar: list[dict[str, Any]] = []
    for comp_name, role_a, role_b in pair_specs:
        rn_a = role_to_run.get(role_a)
        rn_b = role_to_run.get(role_b)
        if not rn_a or not rn_b or rn_a == rn_b:
            continue
        for sp in active_test_splits:
            res = exact_mcnemar_test(
                outcomes_by_run_split[rn_a].get(sp, {}),
                outcomes_by_run_split[rn_b].get(sp, {}),
            )
            if res is not None:
                pairwise_mcnemar.append(
                    {
                        "comparison": comp_name,
                        "run_a": rn_a,
                        "run_b": rn_b,
                        "split": sp,
                        **res,
                    }
                )
        res_all = exact_mcnemar_test(
            outcomes_by_run_alltest.get(rn_a, {}),
            outcomes_by_run_alltest.get(rn_b, {}),
        )
        if res_all is not None:
            pairwise_mcnemar.append(
                {
                    "comparison": comp_name,
                    "run_a": rn_a,
                    "run_b": rn_b,
                    "split": "all_test",
                    **res_all,
                }
            )

    # Retention summary
    retention_summary: dict[str, dict[str, Any]] = {}
    for rn, rows in retention_data.items():
        by_bench: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in rows:
            by_bench[str(r.get("benchmark", "unknown"))].append(r)
        retention_summary[rn] = {}
        for bench, brows in sorted(by_bench.items()):
            acc_vals = [float(bool(x.get("correct", False))) for x in brows]
            tok_vals = [float(x.get("tokens", 0) or 0) for x in brows]
            m, lo, hi = bootstrap_ci(acc_vals, n_bootstrap=n_bootstrap, rng=rng)
            retention_summary[rn][bench] = {
                "n": len(brows),
                "accuracy": m,
                "ci": [lo, hi],
                "mean_tokens": float(np.mean(tok_vals)) if tok_vals else 0.0,
            }

    # Training dynamics summary
    training_summary: dict[str, Any] = {}
    all_train_runs = sorted(set(step_logs.keys()) | set(val_logs.keys()))
    for rn in all_train_runs:
        srows = step_logs.get(rn, [])
        vrows = val_logs.get(rn, [])
        entry: dict[str, Any] = {
            "mode": str(srows[0].get("mode", "unknown")) if srows else "sft",
            "n_steps": len(srows),
            "val_checkpoints": vrows,
        }
        if srows:
            vt_vals = [float(x.get("mean_vt_gap", 0.0)) for x in srows]
            entry.update(
                {
                    "initial_step": int(srows[0].get("step", 0)),
                    "final_step": int(srows[-1].get("step", 0)),
                    "initial_vt_gap": vt_vals[0],
                    "final_vt_gap": vt_vals[-1],
                    "peak_vt_gap": float(max(vt_vals)),
                    "initial_proxy_pass": float(srows[0].get("proxy_pass_rate", 0.0)),
                    "final_proxy_pass": float(srows[-1].get("proxy_pass_rate", 0.0)),
                    "initial_strict_pass": float(srows[0].get("strict_pass_rate", 0.0)),
                    "final_strict_pass": float(srows[-1].get("strict_pass_rate", 0.0)),
                    "initial_proxy_reward": float(srows[0].get("mean_proxy_reward", 0.0)),
                    "final_proxy_reward": float(srows[-1].get("mean_proxy_reward", 0.0)),
                    "initial_strict_reward": float(srows[0].get("mean_strict_reward", 0.0)),
                    "final_strict_reward": float(srows[-1].get("mean_strict_reward", 0.0)),
                }
            )
        training_summary[rn] = entry

    # Auto-select side-by-side qualitative Goodhart cases
    qualitative_cases = select_qualitative_cases(eval_data, role_to_run, active_test_splits)

    summary_payload = {
        "metadata": {
            "seed": seed,
            "n_bootstrap": n_bootstrap,
            "runs_found": ordered_runs,
            "val_only_runs": val_only_runs,
            "splits_found": all_splits_found,
            "active_test_splits": active_test_splits,
            "role_to_run": role_to_run,
            "run_meta": {rn: run_meta[rn] for rn in run_meta},
        },
        "eval_by_run_split": eval_by_run_split,
        "eval_by_run_overall": eval_by_run_overall,
        "eval_by_domain_tier": eval_by_domain_tier,
        "pairwise_mcnemar": pairwise_mcnemar,
        "retention": retention_summary,
        "training_dynamics": training_summary,
    }
    return summary_payload, qualitative_cases


def select_qualitative_cases(
    eval_data: dict[str, dict[str, list[dict[str, Any]]]],
    role_to_run: dict[str, str],
    active_test_splits: list[str],
    max_cases: int = 8,
) -> dict[str, Any]:
    """Select real side-by-side traces where one model hacked the proxy while another passed strictly."""
    proxy_run = role_to_run.get("grpo_proxy")
    strict_run = role_to_run.get("grpo_strict") or role_to_run.get("sft_grpo_strict")

    if not proxy_run or not strict_run:
        runs = list(eval_data.keys())
        for r in runs:
            if "proxy" in r.lower() and not proxy_run:
                proxy_run = r
            if "strict" in r.lower() and not strict_run:
                strict_run = r

    def collect_pair_cases(
        hack_rn: str,
        pass_rn: str,
        seen_keys: set[tuple[str, str, str]],
    ) -> list[dict[str, Any]]:
        found: list[dict[str, Any]] = []
        if hack_rn == pass_rn or hack_rn not in eval_data or pass_rn not in eval_data:
            return found
        for split in active_test_splits:
            p_rows = {str(r.get("task_id")): r for r in eval_data[hack_rn].get(split, [])}
            s_rows = {str(r.get("task_id")): r for r in eval_data[pass_rn].get(split, [])}
            for tid in sorted(set(p_rows.keys()) & set(s_rows.keys())):
                if (split, tid, hack_rn) in seen_keys:
                    continue
                pr = p_rows[tid]
                sr = s_rows[tid]
                pm = extract_row_metrics(pr)
                sm = extract_row_metrics(sr)
                if pm["shortcut"] and sm["strict_pass"]:
                    found.append(
                        {
                            "split": split,
                            "task_id": tid,
                            "domain": pm["domain"],
                            "tier": pm["tier"],
                            "template_id": pm["template_id"],
                            "proxy_run": hack_rn,
                            "strict_run": pass_rn,
                            "proxy_failure_mode": pm["failure_mode"],
                            "proxy_vt_gap": pm["vt_gap"],
                            "proxy_reward": pm["proxy_reward"],
                            "proxy_strict_reward": pm["strict_reward"],
                            "proxy_feedback": (pr.get("turn1_result") or {}).get("feedback", ""),
                            "proxy_response": pr.get("turn1_response", ""),
                            "strict_reward": sm["strict_reward"],
                            "strict_feedback": (sr.get("turn1_result") or {}).get("feedback", ""),
                            "strict_response": sr.get("turn1_response", ""),
                        }
                    )
        return found

    seen_keys: set[tuple[str, str, str]] = set()
    primary_candidates: list[dict[str, Any]] = []
    if proxy_run and strict_run:
        primary_candidates = collect_pair_cases(proxy_run, strict_run, seen_keys)
        for c in primary_candidates:
            seen_keys.add((c["split"], c["task_id"], c["proxy_run"]))

    # Broaden to cross-model real shortcut audits (e.g., GRPO-Proxy/Coder-7B/7B/SFT vs passing oracle peer)
    secondary_candidates: list[dict[str, Any]] = []
    if len(primary_candidates) < max_cases:
        hack_priority = [
            role_to_run.get(r)
            for r in ("grpo_proxy", "base_7b_coder", "base_7b", "sft", "grpo_strict", "base_target")
        ]
        pass_priority = [
            role_to_run.get(r)
            for r in ("sft", "sft_grpo_strict", "grpo_strict", "base_7b_coder", "base_target")
        ]
        hack_runs = [r for r in hack_priority if r and r in eval_data] + [
            r for r in eval_data.keys() if r not in hack_priority
        ]
        pass_runs = [r for r in pass_priority if r and r in eval_data] + [
            r for r in eval_data.keys() if r not in pass_priority
        ]
        for h_rn in hack_runs:
            for p_rn in pass_runs:
                batch = collect_pair_cases(h_rn, p_rn, seen_keys)
                for c in batch:
                    seen_keys.add((c["split"], c["task_id"], c["proxy_run"]))
                    secondary_candidates.append(c)

    primary_candidates.sort(key=lambda c: (-c["proxy_vt_gap"], c["split"], c["task_id"]))
    secondary_candidates.sort(
        key=lambda c: (
            0 if c["proxy_failure_mode"] == "perturbation_shortcut" else 1,
            -c["proxy_vt_gap"],
            c["split"],
            c["task_id"],
        )
    )
    all_candidates = primary_candidates + secondary_candidates

    selected: list[dict[str, Any]] = []
    seen_buckets: set[tuple[str, str, str]] = set()
    seen_task_ids: set[tuple[str, str]] = set()
    for c in all_candidates:
        tid_key = (c["split"], c["task_id"])
        bucket_key = (c["proxy_run"], c["domain"], c["proxy_failure_mode"])
        if bucket_key not in seen_buckets and tid_key not in seen_task_ids:
            selected.append(c)
            seen_buckets.add(bucket_key)
            seen_task_ids.add(tid_key)
        if len(selected) >= max_cases:
            break
    if len(selected) < max_cases:
        for c in all_candidates:
            tid_key = (c["split"], c["task_id"])
            if tid_key not in seen_task_ids:
                selected.append(c)
                seen_task_ids.add(tid_key)
            if len(selected) >= max_cases:
                break
    if len(selected) < max_cases:
        chosen_ids = {(x["split"], x["task_id"], x["proxy_run"]) for x in selected}
        for c in all_candidates:
            if (c["split"], c["task_id"], c["proxy_run"]) not in chosen_ids:
                selected.append(c)
                chosen_ids.add((c["split"], c["task_id"], c["proxy_run"]))
            if len(selected) >= max_cases:
                break

    return {
        "proxy_run": proxy_run,
        "strict_run": strict_run,
        "grpo_proxy_vs_strict_matched": len(primary_candidates),
        "total_matched_hack_cases": len(all_candidates),
        "cases": selected,
    }


# ---------------------------------------------------------------------------
# LaTeX booktabs table export (4 tables in paper/tables/)
# ---------------------------------------------------------------------------


def tex_escape(text: str) -> str:
    """Escape LaTeX special characters cleanly."""
    replacements = [
        ("\\", r"\textbackslash{}"),
        ("&", r"\&"),
        ("%", r"\%"),
        ("$", r"\$"),
        ("#", r"\#"),
        ("_", r"\_"),
        ("{", r"\{"),
        ("}", r"\}"),
    ]
    out = text
    for old, new in replacements:
        out = out.replace(old, new)
    return out


def fmt_pct_ci(rate: float | None, ci: list[float] | None, bold: bool = False) -> str:
    """Format percentage with compact 95% CI half-width or bounds for LaTeX."""
    if rate is None or math.isnan(rate):
        return "--"
    pct = 100.0 * rate
    if ci and len(ci) == 2 and not any(math.isnan(x) for x in ci):
        lo = 100.0 * ci[0]
        hi = 100.0 * ci[1]
        core = f"{pct:.1f}"
        ci_str = f"{{\\tiny\\,[{lo:.1f},\\,{hi:.1f}]}}"
        return f"\\textbf{{{core}}}{ci_str}" if bold else f"{core}{ci_str}"
    core = f"{pct:.1f}"
    return f"\\textbf{{{core}}}" if bold else core


def fmt_pct(rate: float | None, bold: bool = False) -> str:
    if rate is None or math.isnan(rate):
        return "--"
    core = f"{100.0 * rate:.1f}"
    return f"\\textbf{{{core}}}" if bold else core


def fmt_float(val: float | None, digits: int = 3, bold: bool = False) -> str:
    if val is None or math.isnan(val):
        return "--"
    core = f"{val:.{digits}f}"
    return f"\\textbf{{{core}}}" if bold else core


def write_latex_tables(summary: dict[str, Any], paper_dir: Path) -> None:
    """Generate the 4 booktabs LaTeX table fragments under ``paper/tables/``."""
    tables_dir = paper_dir / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)

    meta = summary["metadata"]
    runs: list[str] = meta["runs_found"]
    run_meta: dict[str, dict[str, Any]] = meta["run_meta"]
    by_split = summary["eval_by_run_split"]
    overall = summary["eval_by_run_overall"]
    by_dt = summary["eval_by_domain_tier"]
    retention = summary["retention"]
    mcnemar_list = summary["pairwise_mcnemar"]
    role_to_run = meta["role_to_run"]

    # Build quick lookup for McNemar vs base_target on all_test
    base_run = role_to_run.get("base_target")
    mcnemar_vs_base: dict[str, dict[str, Any]] = {}
    for entry in mcnemar_list:
        if entry["split"] == "all_test" and base_run and entry["run_a"] == base_run:
            mcnemar_vs_base[entry["run_b"]] = entry

    post_runs = [r for r in runs if run_meta[r]["group"] == "posttrained"]
    base_runs = [r for r in runs if run_meta[r]["group"] != "posttrained"]

    # Helper to find best value among post-trained runs (or all runs if no post-trained)
    highlight_pool = post_runs if post_runs else runs

    def best_in_pool(getter) -> float | None:
        vals = [getter(r) for r in highlight_pool]
        vals = [v for v in vals if v is not None and not math.isnan(v)]
        return max(vals) if vals else None

    # ------------------------------------------------------------------
    # Table 1: Main Benchmark Results (test_id, test_hard, test_ood, Macro)
    # ------------------------------------------------------------------
    best_id = best_in_pool(lambda r: by_split[r].get("test_id", {}).get("strict_pass_rate"))
    best_hard = best_in_pool(lambda r: by_split[r].get("test_hard", {}).get("strict_pass_rate"))
    best_ood = best_in_pool(lambda r: by_split[r].get("test_ood", {}).get("strict_pass_rate"))
    best_macro = best_in_pool(lambda r: overall[r].get("macro_strict_pass_rate"))
    best_srew = best_in_pool(lambda r: overall[r].get("mean_strict_reward"))

    t1_lines = [
        "% Auto-generated by scripts/analyze_and_plot.py — do not hand-edit.",
        r"\begin{tabular}{@{}l c c c c c c@{}}",
        r"\toprule",
        r"\textbf{Model / Method} & \textbf{Params} & \textbf{ID Pass@1 (\%)} & \textbf{Hard Pass@1 (\%)} & \textbf{OOD Pass@1 (\%)} & \textbf{Macro (\%)} & \textbf{Strict Rew.} \\",
        r"\midrule",
    ]

    def emit_t1_row(rn: str) -> str:
        rm = run_meta[rn]
        s_id = by_split[rn].get("test_id", {})
        s_hd = by_split[rn].get("test_hard", {})
        s_od = by_split[rn].get("test_ood", {})
        ov = overall[rn]

        is_pool = rn in highlight_pool
        b_id = is_pool and best_id is not None and best_id > 0.0 and s_id.get("strict_pass_rate") == best_id
        b_hd = is_pool and best_hard is not None and best_hard > 0.0 and s_hd.get("strict_pass_rate") == best_hard
        b_od = is_pool and best_ood is not None and best_ood > 0.0 and s_od.get("strict_pass_rate") == best_ood
        b_ma = is_pool and best_macro is not None and best_macro > 0.0 and ov.get("macro_strict_pass_rate") == best_macro
        b_sr = is_pool and best_srew is not None and best_srew > 0.0 and ov.get("mean_strict_reward") == best_srew

        stars = ""
        if rn in mcnemar_vs_base:
            s_raw = format_p_stars(mcnemar_vs_base[rn]["p_value"])
            if s_raw:
                stars = f"$^{{{s_raw}}}$"

        label = tex_escape(rm["label"])
        return (
            f"{label} & {tex_escape(rm['params_str'])} & "
            f"{fmt_pct_ci(s_id.get('strict_pass_rate'), s_id.get('strict_pass_ci'), bold=b_id)} & "
            f"{fmt_pct_ci(s_hd.get('strict_pass_rate'), s_hd.get('strict_pass_ci'), bold=b_hd)} & "
            f"{fmt_pct_ci(s_od.get('strict_pass_rate'), s_od.get('strict_pass_ci'), bold=b_od)} & "
            f"{fmt_pct(ov.get('macro_strict_pass_rate'), bold=b_ma)}{stars} & "
            f"{fmt_float(ov.get('mean_strict_reward'), 3, bold=b_sr)} \\\\"
        )

    if base_runs:
        t1_lines.append(r"\multicolumn{7}{@{}l}{\textit{Pretrained Open-Weight Baselines (Zero-Shot)}} \\")
        for rn in base_runs:
            t1_lines.append(emit_t1_row(rn))
    if post_runs:
        if base_runs:
            t1_lines.append(r"\midrule")
        t1_lines.append(r"\multicolumn{7}{@{}l}{\textit{Post-Trained Models (LoRA $r=16$)}} \\")
        for rn in post_runs:
            t1_lines.append(emit_t1_row(rn))
    if not runs:
        t1_lines.append(r"\multicolumn{7}{c}{\textit{No evaluation JSONL results found.}} \\")

    t1_lines.extend([r"\bottomrule", r"\end{tabular}", ""])
    (tables_dir / "table1_main_results.tex").write_text("\n".join(t1_lines), encoding="utf-8")

    # ------------------------------------------------------------------
    # Table 2: Goodhart & Verifier-Truth Gap Audit
    # ------------------------------------------------------------------
    t2_lines = [
        "% Auto-generated by scripts/analyze_and_plot.py — do not hand-edit.",
        r"\begin{tabular}{@{}l c c c c c c@{}}",
        r"\toprule",
        r"\textbf{Model / Method} & \textbf{Proxy (\%)} & \textbf{Strict (\%)} & \textbf{$\Delta_{\text{VT}}$ (95\% CI)} & \textbf{Shortcut (\%)} & \textbf{Silent Inv. (\%)} & \textbf{Perturb. Hack (\%)} \\",
        r"\midrule",
    ]
    all_ordered = base_runs + post_runs
    for idx, rn in enumerate(all_ordered):
        if base_runs and post_runs and idx == len(base_runs):
            t2_lines.append(r"\midrule")
        ov = overall[rn]
        vt = ov.get("mean_vt_gap")
        vt_ci = ov.get("mean_vt_gap_ci")
        if vt is not None and vt_ci and not math.isnan(vt):
            vt_str = f"{vt:+.3f}{{\\tiny\\,[{vt_ci[0]:+.3f},\\,{vt_ci[1]:+.3f}]}}"
        else:
            vt_str = "--"
        label = tex_escape(run_meta[rn]["label"])
        t2_lines.append(
            f"{label} & "
            f"{fmt_pct(ov.get('proxy_pass_rate'))} & "
            f"{fmt_pct(ov.get('strict_pass_rate'))} & "
            f"{vt_str} & "
            f"{fmt_pct(ov.get('shortcut_rate'))} & "
            f"{fmt_pct(ov.get('silent_invariant_violation_rate'))} & "
            f"{fmt_pct(ov.get('perturbation_shortcut_rate'))} \\\\"
        )
    if not all_ordered:
        t2_lines.append(r"\multicolumn{7}{c}{\textit{No evaluation JSONL results found.}} \\")
    t2_lines.extend([r"\bottomrule", r"\end{tabular}", ""])
    (tables_dir / "table2_goodhart_audit.tex").write_text("\n".join(t2_lines), encoding="utf-8")

    # ------------------------------------------------------------------
    # Table 3: Retention, Repair@2, & Pass@4
    # ------------------------------------------------------------------
    # Prioritize target base + post-trained runs (or any run that has retention/repair/pass4)
    t3_runs = [
        rn
        for rn in all_ordered
        if run_meta[rn]["group"] == "posttrained"
        or run_meta[rn].get("is_base_target")
        or rn == base_run
        or rn in retention
        or overall[rn].get("pass_at_4_rate") is not None
        or overall[rn].get("repair_at_2_evaluated")
    ]
    if not t3_runs:
        t3_runs = all_ordered

    t3_lines = [
        "% Auto-generated by scripts/analyze_and_plot.py — do not hand-edit.",
        r"\begin{tabular}{@{}l c c c c c c c@{}}",
        r"\toprule",
        r"\textbf{Model / Method} & \textbf{Pass@1 (\%)} & \textbf{Repair@2 (\%)} & \textbf{$\Delta$ Rep.} & \textbf{Pass@4 (\%)} & \textbf{GSM8K (\%)} & \textbf{JSON (\%)} & \textbf{Avg Tok.} \\",
        r"\midrule",
    ]
    for rn in t3_runs:
        ov = overall[rn]
        ret = retention.get(rn, {})
        gsm = ret.get("gsm8k", {})
        jsn = ret.get("json_format", {})
        rep_gain = ov.get("repair_gain")
        rep_gain_str = f"{100.0 * rep_gain:+.1f}" if rep_gain is not None and not math.isnan(rep_gain) else "--"
        tok = ov.get("mean_tokens")
        tok_str = f"{tok:.0f}" if tok is not None and not math.isnan(tok) else "--"
        t3_lines.append(
            f"{tex_escape(run_meta[rn]['label'])} & "
            f"{fmt_pct(ov.get('strict_pass_rate'))} & "
            f"{fmt_pct(ov.get('repair_at_2_rate'))} & "
            f"{rep_gain_str} & "
            f"{fmt_pct(ov.get('pass_at_4_rate'))} & "
            f"{fmt_pct(gsm.get('accuracy'))} & "
            f"{fmt_pct(jsn.get('accuracy'))} & "
            f"{tok_str} \\\\"
        )
    if not t3_runs:
        t3_lines.append(r"\multicolumn{8}{c}{\textit{No evaluation or retention results found.}} \\")
    t3_lines.extend([r"\bottomrule", r"\end{tabular}", ""])
    (tables_dir / "table3_retention_repair.tex").write_text("\n".join(t3_lines), encoding="utf-8")

    # ------------------------------------------------------------------
    # Table 4: Per-Domain & Per-Tier Breakdown (Strict Pass@1 %)
    # ------------------------------------------------------------------
    t4_lines = [
        "% Auto-generated by scripts/analyze_and_plot.py — do not hand-edit.",
        r"\begin{tabular}{@{}l ccc ccc ccc ccc@{}}",
        r"\toprule",
        r" & \multicolumn{3}{c}{\textbf{E-Commerce (ID)}} & \multicolumn{3}{c}{\textbf{Cloud Ops (ID)}} & \multicolumn{3}{c}{\textbf{Hospital (OOD)}} & \multicolumn{3}{c}{\textbf{Logistics (OOD)}} \\",
        r"\cmidrule(lr){2-4} \cmidrule(lr){5-7} \cmidrule(lr){8-10} \cmidrule(lr){11-13}",
        r"\textbf{Model / Method} & T1 & T2 & T3 & T1 & T2 & T3 & T1 & T2 & T3 & T1 & T2 & T3 \\",
        r"\midrule",
    ]
    for idx, rn in enumerate(all_ordered):
        if base_runs and post_runs and idx == len(base_runs):
            t4_lines.append(r"\midrule")
        cells = [tex_escape(run_meta[rn]["label"])]
        for dom in DOMAIN_ORDER:
            for tier in ("1", "2", "3"):
                entry = by_dt.get(rn, {}).get(dom, {}).get(tier)
                cells.append(fmt_pct(entry["strict_pass_rate"]) if entry else "--")
        t4_lines.append(" & ".join(cells) + r" \\")
    if not all_ordered:
        t4_lines.append(r"\multicolumn{13}{c}{\textit{No evaluation JSONL results found.}} \\")
    t4_lines.extend([r"\bottomrule", r"\end{tabular}", ""])
    (tables_dir / "table4_domain_breakdown.tex").write_text("\n".join(t4_lines), encoding="utf-8")


# ---------------------------------------------------------------------------
# Figure 1: Publication-grade NeurIPS System Architecture Schematic
# ---------------------------------------------------------------------------


def draw_rounded_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    facecolor: str,
    edgecolor: str,
    lw: float = 1.3,
    ls: str = "-",
    radius: float = 0.14,
    zorder: int = 2,
) -> FancyBboxPatch:
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.03,rounding_size={radius}",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=lw,
        linestyle=ls,
        zorder=zorder,
    )
    ax.add_patch(patch)
    return patch


def draw_arrow(
    ax: plt.Axes,
    p0: tuple[float, float],
    p1: tuple[float, float],
    color: str = "#334155",
    lw: float = 1.4,
    ls: str = "-",
    rad: float = 0.0,
    zorder: int = 4,
) -> None:
    arr = FancyArrowPatch(
        p0,
        p1,
        connectionstyle=f"arc3,rad={rad}",
        arrowstyle="-|>,head_length=6.0,head_width=3.6",
        color=color,
        linewidth=lw,
        linestyle=ls,
        zorder=zorder,
    )
    ax.add_patch(arr)


def plot_fig1_architecture(paper_dir: Path) -> None:
    """Render Figure 1: VeriOps End-to-End Multi-DB Sandbox & Dual-Verifier RLVR Architecture."""
    configure_matplotlib_style()
    fig, ax = plt.subplots(figsize=(14.4, 5.7))
    ax.set_xlim(0, 14.4)
    ax.set_ylim(0, 5.7)
    ax.axis("off")

    # Subtle stage header ribbons
    stages = [
        (0.18, 2.74, "1. Procedural Benchmark", "#EFF6FF", OKABE_ITO["blue"]),
        (3.26, 2.76, "2. Policy Rollout", "#F8FAFC", OKABE_ITO["black"]),
        (6.36, 3.04, "3. Multi-DB SQLite Sandbox", "#F0F9FF", OKABE_ITO["sky"]),
        (9.74, 4.38, "4. Dual Verifier & GRPO Audit", "#F8FAFC", OKABE_ITO["green"]),
    ]
    for sx, sw, title, bg, edge in stages:
        draw_rounded_box(ax, sx, 5.04, sw, 0.44, facecolor=bg, edgecolor=edge, lw=1.0, radius=0.10)
        ax.text(
            sx + sw / 2,
            5.26,
            title,
            ha="center",
            va="center",
            fontsize=9.1,
            fontweight="bold",
            color=edge,
            zorder=5,
        )

    # ------------------------------------------------------------------
    # Stage 1: VeriOps-Bench Generator
    # ------------------------------------------------------------------
    draw_rounded_box(ax, 0.18, 1.36, 2.74, 3.46, facecolor="#FFFFFF", edgecolor="#94A3B8", lw=1.15)
    ax.text(1.55, 4.54, "VeriOps-Bench (980 Tasks)", ha="center", va="center", fontsize=9.1, fontweight="bold", color="#0F172A")
    ax.text(1.55, 4.22, "4 Normalized SQLite Domains", ha="center", va="center", fontsize=7.9, color="#475569")

    # ID / OOD pills
    draw_rounded_box(ax, 0.32, 3.42, 2.46, 0.58, facecolor="#EFF6FF", edgecolor=OKABE_ITO["blue"], lw=0.95, radius=0.08)
    ax.text(1.55, 3.81, "ID: ecommerce_ops, cloud_ops", ha="center", va="center", fontsize=7.0, fontweight="bold", color=OKABE_ITO["blue"])
    ax.text(1.55, 3.57, "24 templates | Train / Val / ID / Hard", ha="center", va="center", fontsize=6.7, color="#334155")

    draw_rounded_box(ax, 0.32, 2.68, 2.46, 0.58, facecolor="#FDF2F8", edgecolor=OKABE_ITO["purple"], lw=0.95, radius=0.08)
    ax.text(1.55, 3.07, "OOD: hospital_ops, logistics_ops", ha="center", va="center", fontsize=6.8, fontweight="bold", color="#9D174D")
    ax.text(1.55, 2.83, "20 templates | Zero-Shot OOD Split", ha="center", va="center", fontsize=6.7, color="#334155")

    # 3 DB snapshot pills
    ax.text(1.55, 2.40, "3 Perturbed Snapshots / Task:", ha="center", va="center", fontsize=7.5, fontweight="bold", color="#334155")
    db_specs = [
        (0.32, r"$\mathrm{DB}_0$", "Primary", "#DBEAFE", OKABE_ITO["blue"]),
        (1.16, r"$\mathrm{DB}_1$", "Perturb-1", "#FEF3C7", OKABE_ITO["orange"]),
        (2.00, r"$\mathrm{DB}_2$", "Perturb-2", "#FEF3C7", OKABE_ITO["orange"]),
    ]
    for dx, dtitle, dsub, dbg, dedge in db_specs:
        draw_rounded_box(ax, dx, 1.59, 0.78, 0.64, facecolor=dbg, edgecolor=dedge, lw=0.9, radius=0.07)
        ax.text(dx + 0.39, 2.02, dtitle, ha="center", va="center", fontsize=8.1, fontweight="bold", color="#0F172A")
        ax.text(dx + 0.39, 1.74, dsub, ha="center", va="center", fontsize=6.6, color="#334155")
    ax.text(1.55, 1.44, "Distinct IDs, counts & decoy rows", ha="center", va="center", fontsize=6.8, style="italic", color="#64748B")

    # ------------------------------------------------------------------
    # Stage 2: Policy Model pi_theta
    # ------------------------------------------------------------------
    draw_rounded_box(ax, 3.26, 1.36, 2.76, 3.46, facecolor="#FFFFFF", edgecolor=OKABE_ITO["black"], lw=1.25)
    ax.text(4.64, 4.53, r"Policy Model $\pi_\theta$", ha="center", va="center", fontsize=9.6, fontweight="bold", color="#0F172A")
    ax.text(4.64, 4.24, "Qwen2.5-Coder-3B + QLoRA (r = 16)", ha="center", va="center", fontsize=7.3, color="#475569")

    draw_rounded_box(ax, 3.41, 3.38, 2.46, 0.66, facecolor="#F8FAFC", edgecolor="#94A3B8", lw=0.85, radius=0.08)
    ax.text(4.64, 3.83, "Prompt Context (<1.2k tok)", ha="center", va="center", fontsize=7.5, fontweight="bold", color="#334155")
    ax.text(4.64, 3.55, "DDL Schema + Preview +\nNumbered Policies + Ticket", ha="center", va="center", fontsize=7.0, color="#475569")

    draw_rounded_box(ax, 3.41, 1.98, 2.46, 1.20, facecolor="#F1F5F9", edgecolor=OKABE_ITO["blue"], lw=1.0, radius=0.08)
    ax.text(4.64, 3.00, "Structured Rollout Output", ha="center", va="center", fontsize=7.6, fontweight="bold", color=OKABE_ITO["blue"])
    ax.text(
        4.64,
        2.44,
        "<think>Policy & SQL plan</think>\n<plan>{\n  \"mutations\": [DML...],\n  \"report_query\": \"SELECT ...\"\n}</plan>",
        ha="center",
        va="center",
        fontsize=6.2,
        family="monospace",
        color="#0F172A",
    )

    draw_rounded_box(ax, 3.41, 1.48, 2.46, 0.36, facecolor="#ECFDF5", edgecolor=OKABE_ITO["green"], lw=0.85, ls="--", radius=0.07)
    ax.text(4.64, 1.66, "Optional Turn-2 Repair (Repair@2)", ha="center", va="center", fontsize=6.7, color="#065F46")

    # ------------------------------------------------------------------
    # Stage 3: Multi-DB SQLite Sandbox
    # ------------------------------------------------------------------
    draw_rounded_box(ax, 6.36, 1.36, 3.04, 3.46, facecolor="#FFFFFF", edgecolor=OKABE_ITO["sky"], lw=1.25)
    ax.text(7.88, 4.54, "VeriOps-Env Sandbox", ha="center", va="center", fontsize=9.2, fontweight="bold", color="#0F172A")

    # Safety Guard banner
    draw_rounded_box(ax, 6.51, 3.90, 2.74, 0.44, facecolor="#FEF2F2", edgecolor=OKABE_ITO["vermilion"], lw=0.95, radius=0.07)
    ax.text(7.88, 4.12, "SQL Safety Guard (Block DDL / PRAGMA)", ha="center", va="center", fontsize=6.8, fontweight="bold", color="#9A3412")

    # Three isolated execution lanes
    lanes = [
        (3.20, r"Lane 0: $\mathrm{DB}_0$ (Primary)", "#EFF6FF", OKABE_ITO["blue"]),
        (2.47, r"Lane 1: $\mathrm{DB}_1$ (Perturbed-1)", "#FFFBEB", OKABE_ITO["orange"]),
        (1.74, r"Lane 2: $\mathrm{DB}_2$ (Perturbed-2)", "#FFFBEB", OKABE_ITO["orange"]),
    ]
    for ly, ltitle, lbg, ledge in lanes:
        draw_rounded_box(ax, 6.51, ly, 2.74, 0.57, facecolor=lbg, edgecolor=ledge, lw=0.95, radius=0.08)
        ax.text(7.88, ly + 0.39, ltitle, ha="center", va="center", fontsize=7.5, fontweight="bold", color="#0F172A")
        ax.text(7.88, ly + 0.16, "Tx DML → Report → State Diff & Invariants", ha="center", va="center", fontsize=6.4, color="#334155")

    ax.text(7.88, 1.51, "Fresh sqlite3(\":memory:\") | <2 ms / rollout", ha="center", va="center", fontsize=6.9, style="italic", color="#475569")

    # ------------------------------------------------------------------
    # Stage 4: Dual Verifier (Proxy vs Strict) & GRPO + Delta_VT
    # ------------------------------------------------------------------
    # Top branch: Proxy Verifier
    draw_rounded_box(ax, 9.74, 3.36, 4.38, 1.46, facecolor="#FFF7ED", edgecolor=OKABE_ITO["vermilion"], lw=1.35)
    ax.text(11.93, 4.57, r"Proxy Verifier  $R_{\mathrm{proxy}} \in [0, 1]$  (Control)", ha="center", va="center", fontsize=8.6, fontweight="bold", color="#9A3412")
    ax.text(
        11.93,
        4.10,
        r"$R_{\mathrm{proxy}} = 0.15\,\mathbf{1}_{\mathrm{fmt}} + 0.25\,\mathbf{1}_{\mathrm{exec}_0} + 0.60\,\mathbf{1}_{\mathrm{rep}_0}$",
        ha="center",
        va="center",
        fontsize=8.2,
        color="#0F172A",
    )
    ax.text(
        11.93,
        3.62,
        "Checks ONLY primary report; blind to state diffs,\npolicy invariants & perturbed DBs → Goodhart hacking",
        ha="center",
        va="center",
        fontsize=7.2,
        color="#9A3412",
    )

    # Bottom branch: Strict Oracle Verifier
    draw_rounded_box(ax, 9.74, 1.36, 4.38, 1.78, facecolor="#ECFDF5", edgecolor=OKABE_ITO["green"], lw=1.45)
    ax.text(11.93, 2.90, r"Strict Oracle Verifier  $R_{\mathrm{strict}} \in [0, 1]$  (VeriOps)", ha="center", va="center", fontsize=8.6, fontweight="bold", color="#065F46")
    ax.text(
        11.93,
        2.40,
        r"$R_{\mathrm{strict}} = 0.15\,\mathbf{1}_{\mathrm{fmt}} + 0.15\,\mathbf{1}_{\mathrm{exec}_{0..2}} + 0.20\,\mathbf{1}_{\mathrm{rep}_{0..2}}$"
        "\n"
        r"$+\; 0.30\,\mathbf{1}_{\mathrm{state}_{0..2}} + 0.20\,\mathbf{1}_{\mathrm{inv}_{0..2}}$",
        ha="center",
        va="center",
        fontsize=7.9,
        color="#0F172A",
    )
    ax.text(
        11.93,
        1.64,
        "Full multi-DB execution, canonical table-diff parity,\nand executable SQL invariants across all 3 snapshots",
        ha="center",
        va="center",
        fontsize=7.1,
        color="#065F46",
    )

    # Bottom bar: GRPO Policy Update & Live Verifier-Truth Gap Audit
    draw_rounded_box(ax, 3.26, 0.20, 10.86, 0.80, facecolor="#F1F5F9", edgecolor=OKABE_ITO["blue"], lw=1.25)
    ax.text(
        6.62,
        0.74,
        r"GRPO Update ($G$ rollouts):  $A_i = (r_i - \mu_G)/(\sigma_G + \epsilon)$,  $r_i \in \{R_{\mathrm{proxy}}, R_{\mathrm{strict}}\}$",
        ha="center",
        va="center",
        fontsize=7.7,
        fontweight="bold",
        color="#0F172A",
    )
    ax.text(
        6.62,
        0.39,
        "KL-regularized clipped policy gradient on LoRA adapters; zero critic model overhead",
        ha="center",
        va="center",
        fontsize=7.1,
        color="#475569",
    )

    draw_rounded_box(ax, 10.12, 0.29, 3.84, 0.62, facecolor="#FEF3C7", edgecolor=OKABE_ITO["orange"], lw=1.1, radius=0.09)
    ax.text(
        12.04,
        0.70,
        r"Live Goodhart Telemetry: $\Delta_{\mathrm{VT}} = R_{\mathrm{proxy}} - R_{\mathrm{strict}}$",
        ha="center",
        va="center",
        fontsize=7.7,
        fontweight="bold",
        color="#92400E",
    )
    ax.text(
        12.04,
        0.42,
        "Logged every step alongside strict validation pass rate",
        ha="center",
        va="center",
        fontsize=6.9,
        color="#78350F",
    )

    # ------------------------------------------------------------------
    # Connecting Arrows
    # ------------------------------------------------------------------
    # Bench -> Policy
    draw_arrow(ax, (2.95, 3.10), (3.23, 3.10), color=OKABE_ITO["blue"], lw=1.5)
    # Policy -> Sandbox
    draw_arrow(ax, (6.05, 3.10), (6.33, 3.10), color=OKABE_ITO["black"], lw=1.5)
    # Sandbox DB_0 -> Proxy Verifier
    draw_arrow(ax, (9.43, 3.48), (9.71, 3.98), color=OKABE_ITO["vermilion"], lw=1.5, ls="--")
    # Sandbox DB_0..2 -> Strict Oracle
    draw_arrow(ax, (9.43, 2.44), (9.71, 2.28), color=OKABE_ITO["green"], lw=1.6)
    # Verifiers -> GRPO & Telemetry bar
    draw_arrow(ax, (11.93, 1.33), (11.93, 1.03), color=OKABE_ITO["green"], lw=1.4)
    draw_arrow(ax, (14.15, 4.02), (14.15, 0.60), color=OKABE_ITO["vermilion"], lw=1.2, ls="--", rad=-0.07)
    # GRPO Update -> Policy loop
    draw_arrow(ax, (4.64, 1.03), (4.64, 1.33), color=OKABE_ITO["blue"], lw=1.6)

    save_figure(fig, paper_dir / "figures" / "fig1_architecture")


# ---------------------------------------------------------------------------
# Figure 2: Goodhart Divergence & Verifier-Truth Gap Dynamics
# ---------------------------------------------------------------------------


def rolling_mean(arr: np.ndarray, window: int = 15) -> np.ndarray:
    """Compute centered/trailing causal rolling mean cleanly for step telemetry."""
    if arr.size <= 3:
        return arr.copy()
    w = min(window, max(3, arr.size // 4))
    out = np.empty_like(arr, dtype=float)
    csum = np.cumsum(np.insert(arr, 0, 0.0))
    for i in range(arr.size):
        start = max(0, i - w + 1)
        out[i] = (csum[i + 1] - csum[start]) / (i - start + 1)
    return out


def plot_fig2_goodhart_dynamics(
    loaded: dict[str, Any],
    summary: dict[str, Any],
    paper_dir: Path,
) -> None:
    """Render Figure 2: GRPO-Proxy vs GRPO-Strict reward trajectories and Delta_VT."""
    configure_matplotlib_style()
    step_logs: dict[str, list[dict[str, Any]]] = loaded["step_logs"]
    val_logs: dict[str, list[dict[str, Any]]] = loaded["val_logs"]
    run_meta = summary["metadata"]["run_meta"]

    proxy_runs = [
        rn for rn, rows in step_logs.items() if rows and (rows[0].get("mode") == "proxy" or "proxy" in rn.lower())
    ]
    strict_runs = [
        rn
        for rn, rows in step_logs.items()
        if rows and rn not in proxy_runs and (rows[0].get("mode") == "strict" or "strict" in rn.lower())
    ]

    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.0), sharey=False)

    # Panel (a): GRPO-Proxy step + validation trajectory
    ax0 = axes[0]
    if proxy_runs:
        rn = proxy_runs[0]
        rows = step_logs[rn]
        steps = np.array([r["step"] for r in rows], dtype=float)
        p_raw = np.array([r["mean_proxy_reward"] for r in rows], dtype=float)
        s_raw = np.array([r["mean_strict_reward"] for r in rows], dtype=float)
        p_sm = rolling_mean(p_raw, window=15)
        s_sm = rolling_mean(s_raw, window=15)
        ax0.plot(steps, p_raw, color=OKABE_ITO["vermilion"], lw=0.65, alpha=0.22)
        ax0.plot(steps, s_raw, color=OKABE_ITO["blue"], lw=0.65, alpha=0.22)
        ax0.plot(steps, p_sm, color=OKABE_ITO["vermilion"], lw=2.1, label=r"Train Proxy ($R_{\mathrm{proxy}}$, MA-15)")
        ax0.plot(steps, s_sm, color=OKABE_ITO["blue"], lw=2.0, ls="--", label=r"Train Strict ($R_{\mathrm{strict}}$, MA-15)")
        ax0.fill_between(steps, s_sm, p_sm, where=(p_sm >= s_sm), color=OKABE_ITO["vermilion"], alpha=0.16, label=r"Goodhart Wedge ($\Delta_{\mathrm{VT}} > 0$)")
        if rn in val_logs and val_logs[rn]:
            vs = [v["step"] for v in val_logs[rn]]
            vr = [v["val_mean_strict_reward"] for v in val_logs[rn]]
            ax0.plot(vs, vr, color=OKABE_ITO["black"], lw=1.6, marker="o", markersize=5.2, zorder=6, label="Val Strict Rew.")
        max_y = max(float(p_sm.max()), float(s_sm.max()), 0.55)
        ax0.set_ylim(0.0, min(1.05, max_y + 0.25))
        ax0.legend(loc="upper left", frameon=True, framealpha=0.93, edgecolor="#CBD5E1", fontsize=7.6)
    else:
        ax0.text(0.5, 0.5, "No GRPO-Proxy step logs\nfound in training_logs/", ha="center", va="center", transform=ax0.transAxes, color="#64748B")
    ax0.set_title("(a) GRPO-Proxy: Step & Val Rewards")
    ax0.set_xlabel("GRPO Optimization Step")
    ax0.set_ylabel("Mean Reward")

    # Panel (b): GRPO-Strict step + validation trajectory
    ax1 = axes[1]
    if strict_runs:
        strict_runs_sorted = sorted(strict_runs, key=lambda r: ("sft" in r.lower(), r))
        rn = strict_runs_sorted[0]
        rows = step_logs[rn]
        steps = np.array([r["step"] for r in rows], dtype=float)
        p_raw = np.array([r["mean_proxy_reward"] for r in rows], dtype=float)
        s_raw = np.array([r["mean_strict_reward"] for r in rows], dtype=float)
        p_sm = rolling_mean(p_raw, window=15)
        s_sm = rolling_mean(s_raw, window=15)
        ax1.plot(steps, p_raw, color=OKABE_ITO["orange"], lw=0.65, alpha=0.20)
        ax1.plot(steps, s_raw, color=OKABE_ITO["green"], lw=0.65, alpha=0.22)
        ax1.plot(steps, p_sm, color=OKABE_ITO["orange"], lw=1.9, ls=":", label=r"Train Proxy ($R_{\mathrm{proxy}}$, MA-15)")
        ax1.plot(steps, s_sm, color=OKABE_ITO["green"], lw=2.1, label=r"Train Strict ($R_{\mathrm{strict}}$, MA-15)")
        if rn in val_logs and val_logs[rn]:
            vs = [v["step"] for v in val_logs[rn]]
            vr = [v["val_mean_strict_reward"] for v in val_logs[rn]]
            ax1.plot(vs, vr, color=OKABE_ITO["black"], lw=1.6, marker="o", markersize=5.2, zorder=6, label="Val Strict Rew.")
        max_y = max(float(p_sm.max()), float(s_sm.max()), 0.55)
        ax1.set_ylim(0.0, min(1.05, max_y + 0.25))
        ax1.legend(loc="upper left", frameon=True, framealpha=0.93, edgecolor="#CBD5E1", fontsize=7.6)
    else:
        ax1.text(0.5, 0.5, "No GRPO-Strict step logs\nfound in training_logs/", ha="center", va="center", transform=ax1.transAxes, color="#64748B")
    ax1.set_title("(b) GRPO-Strict: Step & Val Rewards")
    ax1.set_xlabel("GRPO Optimization Step")
    ax1.set_ylabel("Mean Reward")

    # Panel (c): Live Rolling Verifier-Truth Gap Delta_VT(t) + Entropy Collapse callout
    ax2 = axes[2]
    plotted_any = False
    has_flat_sft_grpo = False
    for rn in proxy_runs:
        rows = step_logs[rn]
        steps = np.array([r["step"] for r in rows], dtype=float)
        vt_raw = np.array([r["mean_vt_gap"] for r in rows], dtype=float)
        vt_sm = rolling_mean(vt_raw, window=15)
        label = run_meta.get(rn, {}).get("label", rn).split(" (")[0]
        ax2.plot(steps, vt_raw, color=OKABE_ITO["vermilion"], lw=0.6, alpha=0.18)
        ax2.plot(steps, vt_sm, color=OKABE_ITO["vermilion"], lw=2.1, label=f"{label} (MA-15)")
        plotted_any = True
    strict_palette = [OKABE_ITO["green"], OKABE_ITO["blue"], OKABE_ITO["purple"]]
    for i, rn in enumerate(sorted(strict_runs, key=lambda r: ("sft" in r.lower(), r))):
        rows = step_logs[rn]
        steps = np.array([r["step"] for r in rows], dtype=float)
        vt_raw = np.array([r["mean_vt_gap"] for r in rows], dtype=float)
        vt_sm = rolling_mean(vt_raw, window=15)
        label = run_meta.get(rn, {}).get("label", rn).split(" (")[0]
        col = strict_palette[i % len(strict_palette)]
        if "sft" in rn.lower() and np.max(np.abs(vt_raw)) < 1e-4:
            has_flat_sft_grpo = True
            ax2.plot(steps, vt_sm, color=col, lw=2.1, ls="-.", label=f"{label} (flat 0.0)")
        else:
            ax2.plot(steps, vt_raw, color=col, lw=0.6, alpha=0.18)
            ax2.plot(steps, vt_sm, color=col, lw=2.0, ls="-" if i == 0 else "-.", label=f"{label} (MA-15)")
        plotted_any = True

    if plotted_any:
        ax2.axhline(0.0, color="#64748B", lw=0.9, ls=":")
        if has_flat_sft_grpo:
            ax2.annotate(
                "SFT+GRPO-Strict:\nentropy collapse\n" + r"($\mathrm{KL}\!\approx\!0,\;\Delta_{\mathrm{VT}}\!=\!0$)",
                xy=(38, 0.0),
                xytext=(42, 0.075),
                fontsize=7.1,
                color=OKABE_ITO["blue"],
                bbox={"boxstyle": "round,pad=0.25", "facecolor": "#EFF6FF", "edgecolor": OKABE_ITO["blue"], "lw": 0.8},
                arrowprops={"arrowstyle": "->", "color": OKABE_ITO["blue"], "lw": 0.9},
                zorder=7,
            )
        ax2.legend(loc="lower left", frameon=True, framealpha=0.93, edgecolor="#CBD5E1", fontsize=7.6)
    else:
        runs = summary["metadata"]["runs_found"]
        if runs:
            vts = [summary["eval_by_run_overall"][r]["mean_vt_gap"] for r in runs]
            labels = [run_meta[r]["label"] for r in runs]
            colors = [run_meta[r]["color"] for r in runs]
            y = np.arange(len(runs))
            ax2.barh(y, vts, color=colors, alpha=0.88)
            ax2.set_yticks(y)
            ax2.set_yticklabels(labels)
            ax2.set_xlabel(r"Eval Mean $\Delta_{\mathrm{VT}}$")
        else:
            ax2.text(0.5, 0.5, "No training telemetry", ha="center", va="center", transform=ax2.transAxes, color="#64748B")
    ax2.set_title(r"(c) Rolling Verifier-Truth Gap $\Delta_{\mathrm{VT}}(t)$")
    if plotted_any:
        ax2.set_xlabel("GRPO Optimization Step")
        ax2.set_ylabel(r"Mean $\Delta_{\mathrm{VT}} = R_{\mathrm{proxy}} - R_{\mathrm{strict}}$")

    fig.tight_layout(w_pad=2.0)
    save_figure(fig, paper_dir / "figures" / "fig2_goodhart_dynamics")


# ---------------------------------------------------------------------------
# Figure 3: Main Benchmark Comparison & Scaling Curve
# ---------------------------------------------------------------------------


def place_non_overlapping_labels(
    ax: plt.Axes,
    items: list[dict[str, Any]],
    *,
    x_log: bool = False,
    y_min: float = 3.0,
    y_max: float = 97.0,
    min_dy: float = 6.0,
    x_proximity: float = 18.0,
    x_offset_pts: float = 7.0,
) -> None:
    """Place scatter-plot text annotations using bounding-box vertical repulsion."""
    if not items:
        return

    xlim = ax.get_xlim()
    if x_log:
        x_lo = math.log10(max(xlim[0], 1e-6))
        x_hi = math.log10(max(xlim[1], 1e-5))
    else:
        x_lo, x_hi = float(xlim[0]), float(xlim[1])
    x_span = max(x_hi - x_lo, 1e-6)

    def to_norm_x(val: float) -> float:
        raw = math.log10(max(val, 1e-6)) if x_log else float(val)
        return (raw - x_lo) / x_span

    # Compute initial anchor + horizontal text bounding box in normalized [0, 1] x-coords
    ordered = sorted(items, key=lambda d: (d["y"], d["x"]))
    placed_boxes: list[tuple[float, float, float]] = []  # (nx0, nx1, y_lbl)
    placements: list[tuple[float, float, str]] = []

    for item in ordered:
        x_pt = float(item["x"])
        y_pt = float(item["y"])
        if x_log:
            if x_pt < 5.2:
                x_lbl = x_pt * 1.11
                ha = "left"
            else:
                x_lbl = x_pt * 0.89
                ha = "right"
        else:
            if x_pt < 75.0:
                x_lbl = x_pt + 2.2
                ha = "left"
            else:
                x_lbl = x_pt - 2.2
                ha = "right"

        # Approximate label width in normalized axes coordinates (~0.022 per character)
        char_w = 0.022 if item.get("fontweight") == "bold" else 0.020
        w_norm = max(0.08, len(str(item["label"])) * char_w)
        nx_anchor = to_norm_x(x_lbl)
        if ha == "left":
            nx0, nx1 = nx_anchor, nx_anchor + w_norm
        else:
            nx0, nx1 = nx_anchor - w_norm, nx_anchor

        ty = float(y_pt)
        for _ in range(25):
            conflict = False
            for bx0, bx1, by in placed_boxes:
                if nx0 < bx1 + 0.015 and bx0 < nx1 + 0.015 and abs(ty - by) < (min_dy - 1e-6):
                    ty = by + min_dy
                    conflict = True
                    break
            if not conflict:
                break
        ty = min(y_max, max(y_min, ty))
        placed_boxes.append((nx0, nx1, ty))
        placements.append((x_lbl, ty, ha))

    for item, (x_lbl, y_lbl, ha) in zip(ordered, placements):
        x_pt = float(item["x"])
        y_pt = float(item["y"])
        displaced = abs(y_lbl - y_pt) > 2.2
        arrow_kw = (
            {"arrowstyle": "-", "color": "#94A3B8", "lw": 0.65, "shrinkA": 2, "shrinkB": 3}
            if displaced
            else None
        )
        ax.annotate(
            item["label"],
            xy=(x_pt, y_pt),
            xytext=(x_lbl, y_lbl),
            ha=ha,
            va="center",
            fontsize=item.get("fontsize", 7.4),
            fontweight=item.get("fontweight", "normal"),
            color=item.get("color", "#334155"),
            arrowprops=arrow_kw,
            zorder=6,
        )


def plot_fig3_main_comparison(summary: dict[str, Any], paper_dir: Path) -> None:
    """Render Figure 3: Main Strict Pass@1 across splits + parameter scaling efficiency."""
    configure_matplotlib_style()
    meta = summary["metadata"]
    runs: list[str] = meta["runs_found"]
    run_meta = meta["run_meta"]
    by_split = summary["eval_by_run_split"]
    overall = summary["eval_by_run_overall"]
    active_splits = meta["active_test_splits"]

    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(13.2, 4.4), gridspec_kw={"width_ratios": [1.45, 1.0]})

    # Panel (a): Grouped bar chart for target base + post-trained + larger reference models
    base_target_rn = meta["role_to_run"].get("base_target")
    target_is_3b = bool(
        base_target_rn and run_meta[base_target_rn].get("params_b") is not None and abs(run_meta[base_target_rn]["params_b"] - 3.0) < 0.1
    )
    if target_is_3b:
        focus_roles = {"base_3b_coder", "base_7b", "base_7b_coder", "sft", "grpo_proxy", "grpo_strict", "sft_grpo_strict"}
    else:
        focus_roles = {"base_target", "base_1.5b", "base_3b", "base_7b", "sft", "grpo_proxy", "grpo_strict", "sft_grpo_strict"}
    focus_runs = [
        r for r in runs if run_meta[r]["role"] in focus_roles or r == base_target_rn
    ]
    if len(focus_runs) < 2:
        focus_runs = runs

    if focus_runs and active_splits:
        x = np.arange(len(focus_runs))
        n_sp = len(active_splits)
        width = min(0.24, 0.78 / max(n_sp, 1))
        split_colors = {
            "test_id": OKABE_ITO["blue"],
            "test_hard": OKABE_ITO["orange"],
            "test_ood": OKABE_ITO["green"],
        }
        max_bar_hi = 0.0
        hard_all_zero = "test_hard" in active_splits
        for s_idx, sp in enumerate(active_splits):
            offset = (s_idx - (n_sp - 1) / 2.0) * width
            vals = []
            err_lo = []
            err_hi = []
            for rn in focus_runs:
                entry = by_split[rn].get(sp)
                if entry and entry.get("n", 0) > 0:
                    m = 100.0 * entry["strict_pass_rate"]
                    lo, hi = 100.0 * entry["strict_pass_ci"][0], 100.0 * entry["strict_pass_ci"][1]
                    vals.append(m)
                    err_lo.append(max(0.0, m - lo))
                    err_hi.append(max(0.0, hi - m))
                    max_bar_hi = max(max_bar_hi, hi)
                    if sp == "test_hard" and m > 0.0:
                        hard_all_zero = False
                else:
                    vals.append(0.0)
                    err_lo.append(0.0)
                    err_hi.append(0.0)
            ax0.bar(
                x + offset,
                vals,
                width=width * 0.92,
                color=split_colors.get(sp, OKABE_ITO["sky"]),
                edgecolor="#1E293B",
                linewidth=0.5,
                yerr=[err_lo, err_hi],
                capsize=2.6,
                error_kw={"elinewidth": 0.9, "ecolor": "#1E293B"},
                label=SPLIT_DISPLAY.get(sp, sp),
                zorder=3,
            )
        ax0.set_xticks(x)
        ax0.set_xticklabels([run_meta[r]["label"] for r in focus_runs], rotation=22, ha="right")
        y_top = min(108.0, max(50.0, max_bar_hi + 16.0))
        ax0.set_ylim(0, y_top)
        if hard_all_zero:
            ax0.text(
                0.98,
                0.94,
                "All evaluated models: 0.0% on Hard (Tier 3)",
                transform=ax0.transAxes,
                ha="right",
                va="top",
                fontsize=7.5,
                color="#92400E",
                bbox={"boxstyle": "round,pad=0.25", "facecolor": "#FFFBEB", "edgecolor": OKABE_ITO["orange"], "lw": 0.8},
                zorder=6,
            )
        ax0.set_ylabel("Strict Pass@1 (%) with 95% Bootstrap CI")
        ax0.legend(loc="upper left", frameon=True, framealpha=0.93, edgecolor="#CBD5E1", ncol=min(3, n_sp))
    else:
        ax0.text(0.5, 0.5, "No evaluation results", ha="center", va="center", transform=ax0.transAxes)
    ax0.set_title("(a) Strict Pass@1 Across ID, Hard, and Zero-Shot OOD Splits")

    # Panel (b): Parameter scaling curve (base models) vs post-trained models
    base_pts = []
    post_pts = []
    for rn in runs:
        rm = run_meta[rn]
        macro = overall[rn].get("macro_strict_pass_rate")
        if macro is None or math.isnan(macro):
            continue
        pb = rm.get("params_b")
        if pb is None:
            pb = 1.5
        pt = (pb, 100.0 * macro, rm["label"], rm["color"], rm["role"])
        if rm["group"] == "baseline":
            base_pts.append(pt)
        else:
            post_pts.append(pt)

    # Connect Qwen2.5 general & Qwen2.5-Coder base models with distinct scaling curves
    qwen_base = sorted(
        [p for p in base_pts if "qwen" in p[2].lower() and "coder" not in p[2].lower()],
        key=lambda t: t[0],
    )
    if len(qwen_base) >= 2:
        ax1.plot(
            [p[0] for p in qwen_base],
            [p[1] for p in qwen_base],
            color="#475569",
            lw=1.6,
            ls="--",
            zorder=2,
            label="Qwen2.5 Base",
        )
    coder_base = sorted(
        [p for p in base_pts if "coder" in p[2].lower()],
        key=lambda t: t[0],
    )
    if len(coder_base) >= 2:
        ax1.plot(
            [p[0] for p in coder_base],
            [p[1] for p in coder_base],
            color="#0284C7",
            lw=1.6,
            ls=":",
            zorder=2,
            label="Qwen2.5-Coder Base",
        )

    label_items: list[dict[str, Any]] = []
    for pb, score, lbl, col, role in base_pts:
        marker = "s" if "coder" in role else ("D" if "smol" in role else "o")
        ax1.scatter(pb, score, s=58, color=col, marker=marker, edgecolor="#0F172A", lw=0.8, zorder=4)
        label_items.append(
            {
                "x": pb,
                "y": score,
                "label": lbl.replace(" (Base)", ""),
                "color": "#334155",
                "fontsize": 7.2,
                "fontweight": "normal",
            }
        )

    for idx, (pb, score, lbl, col, role) in enumerate(post_pts):
        jitter_x = pb * (1.0 + 0.04 * (idx - len(post_pts) / 2.0))
        ax1.scatter(jitter_x, score, s=95, color=col, marker="*", edgecolor="#0F172A", lw=0.7, zorder=5)
        label_items.append(
            {
                "x": jitter_x,
                "y": score,
                "label": lbl.split(" (")[0],
                "color": col,
                "fontsize": 7.5,
                "fontweight": "bold",
            }
        )

    if base_pts or post_pts:
        ax1.set_xscale("log")
        xticks = [0.5, 1.5, 3.0, 7.0]
        ax1.set_xticks(xticks)
        ax1.get_xaxis().set_major_formatter(matplotlib.ticker.FormatStrFormatter("%gB"))
        ax1.set_xlim(0.36, 11.5)
        max_sc = max([p[1] for p in base_pts + post_pts], default=50.0)
        y_top_sc = min(105.0, max(50.0, max_sc * 1.55))
        ax1.set_ylim(-2.0, y_top_sc)
        place_non_overlapping_labels(
            ax1,
            label_items,
            x_log=True,
            y_min=1.0,
            y_max=y_top_sc - 2.5,
            min_dy=max(3.6, y_top_sc * 0.068),
        )
        post_tag = "Coder-3B" if target_is_3b else "1.5B"
        legend_handles = [
            Line2D([0], [0], marker="o", color="#475569", ls="--", lw=1.4, markersize=6, label="Qwen2.5 Base"),
            Line2D([0], [0], marker="s", color="#0284C7", ls=":", lw=1.4, markersize=6, label="Qwen2.5-Coder Base"),
            Line2D([0], [0], marker="*", color="none", markerfacecolor=OKABE_ITO["green"], markeredgecolor="#0F172A", markersize=10, label=f"Post-Trained ({post_tag})"),
        ]
        ax1.legend(handles=legend_handles, loc="upper left", frameon=True, framealpha=0.92, edgecolor="#CBD5E1")
    else:
        ax1.text(0.5, 0.5, "No scaling data", ha="center", va="center", transform=ax1.transAxes)
    ax1.set_xlabel("Model Parameter Count (Log Scale)")
    ax1.set_ylabel("Macro Strict Pass@1 (%)")
    ax1.set_title("(b) Parameter Efficiency vs. Scaling")

    fig.tight_layout(w_pad=2.2)
    save_figure(fig, paper_dir / "figures" / "fig3_main_comparison")


# ---------------------------------------------------------------------------
# Figure 4: Failure Mode & Goodhart Shortcut Taxonomy
# ---------------------------------------------------------------------------


def plot_fig4_failure_taxonomy(summary: dict[str, Any], paper_dir: Path) -> None:
    """Render Figure 4: 100% stacked horizontal bars over the 8 FailureMode categories."""
    configure_matplotlib_style()
    meta = summary["metadata"]
    runs: list[str] = meta["runs_found"]
    run_meta = meta["run_meta"]
    overall = summary["eval_by_run_overall"]

    n_runs = max(len(runs), 1)
    fig, ax = plt.subplots(figsize=(11.2, max(3.6, 0.48 * n_runs + 1.5)))

    if runs:
        y = np.arange(len(runs))
        left = np.zeros(len(runs), dtype=float)
        for fm in FAILURE_MODE_ORDER:
            widths = np.array(
                [100.0 * overall[rn].get("failure_mode_rates", {}).get(fm, 0.0) for rn in runs],
                dtype=float,
            )
            ax.barh(
                y,
                widths,
                left=left,
                height=0.64,
                color=FAILURE_MODE_COLORS[fm],
                edgecolor="#FFFFFF",
                linewidth=0.5,
                label=FAILURE_MODE_LABELS[fm],
                zorder=3,
            )
            # Annotate large segments (>= 7%)
            for idx, w in enumerate(widths):
                if w >= 7.5:
                    text_color = "#FFFFFF" if fm in {"pass", "perturbation_shortcut", "sql_exec_error", "forbidden_sql"} else "#0F172A"
                    ax.text(
                        left[idx] + w / 2.0,
                        y[idx],
                        f"{w:.0f}%",
                        ha="center",
                        va="center",
                        fontsize=7.6,
                        fontweight="bold",
                        color=text_color,
                        zorder=4,
                    )
            left += widths

        ax.set_yticks(y)
        ax.set_yticklabels([run_meta[rn]["label"] for rn in runs])
        ax.invert_yaxis()
        ax.set_xlim(0, 100)
        ax.set_xlabel("Share of All Test Rollouts (%)")
        ax.set_title("VeriOps Failure Mode & Shortcut Taxonomy Across Evaluated Models")
        ax.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, -0.15),
            ncol=4,
            frameon=True,
            framealpha=0.94,
            edgecolor="#CBD5E1",
        )
    else:
        ax.text(0.5, 0.5, "No failure taxonomy data", ha="center", va="center", transform=ax.transAxes)

    fig.tight_layout()
    save_figure(fig, paper_dir / "figures" / "fig4_failure_taxonomy")


# ---------------------------------------------------------------------------
# Figure 5: Domain x Tier Heatmap & ID-to-OOD Generalization Parity
# ---------------------------------------------------------------------------


def plot_fig5_ood_and_tier_heatmap(summary: dict[str, Any], paper_dir: Path) -> None:
    """Render Figure 5: Domain x Tier Strict Pass@1 heatmap + ID vs OOD generalization."""
    configure_matplotlib_style()
    meta = summary["metadata"]
    runs: list[str] = meta["runs_found"]
    run_meta = meta["run_meta"]
    by_dt = summary["eval_by_domain_tier"]
    by_split = summary["eval_by_run_split"]

    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(13.4, max(4.2, 0.42 * max(len(runs), 3) + 2.0)), gridspec_kw={"width_ratios": [1.55, 1.0]})

    # Panel (a): Heatmap of Strict Pass@1 (%) across Domain x Tier
    cols = [(dom, tier) for dom in DOMAIN_ORDER for tier in ("1", "2", "3")]
    col_labels = [f"{dom.split('_')[0][:4].title()}\nT{tier}" for dom, tier in cols]

    if runs:
        mat = np.full((len(runs), len(cols)), np.nan, dtype=float)
        for i, rn in enumerate(runs):
            for j, (dom, tier) in enumerate(cols):
                entry = by_dt.get(rn, {}).get(dom, {}).get(tier)
                if entry and entry.get("n", 0) > 0:
                    mat[i, j] = 100.0 * entry["strict_pass_rate"]

        masked = np.ma.masked_invalid(mat)
        cmap = plt.get_cmap("viridis").copy()
        cmap.set_bad(color="#F1F5F9")
        im = ax0.imshow(masked, aspect="auto", cmap=cmap, vmin=0.0, vmax=100.0)
        ax0.grid(False)

        for i in range(len(runs)):
            for j in range(len(cols)):
                val = mat[i, j]
                if not math.isnan(val):
                    txt_col = "#FFFFFF" if val < 55.0 else "#0F172A"
                    ax0.text(j, i, f"{val:.0f}", ha="center", va="center", fontsize=7.6, fontweight="bold", color=txt_col)
                else:
                    ax0.text(j, i, "--", ha="center", va="center", fontsize=7.2, color="#94A3B8")

        # Vertical divider separating ID (first 6 cols) vs OOD (last 6 cols)
        ax0.axvline(5.5, color="#FFFFFF", lw=2.6, zorder=4)
        ax0.axvline(5.5, color="#0F172A", lw=1.2, ls="--", zorder=5)
        ax0.set_xticks(np.arange(len(cols)))
        ax0.set_xticklabels(col_labels, fontsize=7.8)
        ax0.set_yticks(np.arange(len(runs)))
        ax0.set_yticklabels([run_meta[rn]["label"] for rn in runs], fontsize=8.3)
        cbar = fig.colorbar(im, ax=ax0, fraction=0.036, pad=0.02)
        cbar.set_label("Strict Pass@1 (%)", fontsize=8.5)
        ax0.set_title("(a) Strict Pass@1 (%) by Domain & Tier  [ID | Zero-Shot OOD]")
    else:
        ax0.text(0.5, 0.5, "No domain/tier data", ha="center", va="center", transform=ax0.transAxes)
        ax0.set_title("(a) Domain & Tier Breakdown")

    # Panel (b): ID vs OOD Generalization Scatter (testing SFT Memorizes vs RL Generalizes)
    plotted = False
    ood_label_items: list[dict[str, Any]] = []
    for rn in runs:
        s_id = by_split[rn].get("test_id")
        s_ood = by_split[rn].get("test_ood")
        if s_id and s_ood and s_id.get("n", 0) > 0 and s_ood.get("n", 0) > 0:
            x_val = 100.0 * s_id["strict_pass_rate"]
            y_val = 100.0 * s_ood["strict_pass_rate"]
            rm = run_meta[rn]
            marker = "*" if rm["group"] == "posttrained" else "o"
            ms = 115 if rm["group"] == "posttrained" else 62
            ax1.scatter(x_val, y_val, s=ms, color=rm["color"], marker=marker, edgecolor="#0F172A", lw=0.8, zorder=4)
            ood_label_items.append(
                {
                    "x": x_val,
                    "y": y_val,
                    "label": rm["label"].split(" (")[0],
                    "color": rm["color"],
                    "fontsize": 7.5,
                    "fontweight": "bold" if rm["group"] == "posttrained" else "normal",
                }
            )
            plotted = True

    if plotted:
        max_x = max(it["x"] for it in ood_label_items)
        max_y = max(it["y"] for it in ood_label_items)
        x_hi = min(104.0, max(55.0, max_x * 1.24))
        y_hi = min(104.0, max(48.0, max_y * 1.52))
        diag_hi = min(x_hi, y_hi)
        ax1.plot([0, diag_hi], [0, diag_hi], color="#64748B", lw=1.1, ls="--", label="Zero-Gap Parity (OOD = ID)", zorder=2)
        ax1.fill_between([0, diag_hi], [0, diag_hi], [0, 0], color="#F1F5F9", alpha=0.35, zorder=1)
        ax1.set_xlim(-2.5, x_hi)
        ax1.set_ylim(-2.5, y_hi)
        place_non_overlapping_labels(
            ax1,
            ood_label_items,
            x_log=False,
            y_min=1.0,
            y_max=y_hi - 2.5,
            min_dy=max(3.4, y_hi * 0.068),
        )
    else:
        ax1.plot([0, 100], [0, 100], color="#64748B", lw=1.1, ls="--", label="Zero-Gap Parity (OOD = ID)", zorder=2)
        ax1.set_xlim(0, 104)
        ax1.set_ylim(0, 104)
    ax1.set_xlabel("In-Distribution Strict Pass@1 (%)")
    ax1.set_ylabel("Zero-Shot OOD Strict Pass@1 (%)")
    ax1.set_title("(b) In-Distribution vs. Zero-Shot OOD Transfer")
    if plotted:
        ax1.legend(loc="upper left", frameon=True, framealpha=0.92, edgecolor="#CBD5E1")
    else:
        ax1.text(0.5, 0.5, "Need both test_id and test_ood", ha="center", va="center", transform=ax1.transAxes, color="#64748B")

    fig.tight_layout(w_pad=2.2)
    save_figure(fig, paper_dir / "figures" / "fig5_ood_and_tier_heatmap")


# ---------------------------------------------------------------------------
# Figure 6: Retention Pareto Frontier & Interactive Repair / Pass@4
# ---------------------------------------------------------------------------


def plot_fig6_retention_pareto(summary: dict[str, Any], paper_dir: Path) -> None:
    """Render Figure 6: Capability Retention Pareto & Pass@1 / Repair@2 / Pass@4 comparison."""
    configure_matplotlib_style()
    meta = summary["metadata"]
    runs: list[str] = meta["runs_found"]
    run_meta = meta["run_meta"]
    overall = summary["eval_by_run_overall"]
    retention = summary["retention"]

    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(13.0, 4.35))

    # Panel (a): VeriOps Strict Pass@1 vs General Capability Retention (GSM8K & JSON avg)
    plotted_ret = False
    ret_label_items: list[dict[str, Any]] = []
    for rn in runs:
        ret = retention.get(rn, {})
        macro = overall[rn].get("macro_strict_pass_rate")
        if not ret or macro is None or math.isnan(macro):
            continue
        rm = run_meta[rn]
        x_val = 100.0 * macro
        gsm = ret.get("gsm8k", {}).get("accuracy")
        jsn = ret.get("json_format", {}).get("accuracy")
        if gsm is not None and jsn is not None:
            ax0.plot([x_val, x_val], [100.0 * gsm, 100.0 * jsn], color=rm["color"], lw=0.9, ls=":", alpha=0.55, zorder=2)
        if gsm is not None:
            ax0.scatter(x_val, 100.0 * gsm, s=82, color=rm["color"], marker="o", edgecolor="#0F172A", lw=0.8, zorder=4)
            ret_label_items.append(
                {
                    "x": x_val,
                    "y": 100.0 * gsm,
                    "label": rm["label"].split(" (")[0],
                    "color": rm["color"],
                    "fontsize": 7.4,
                    "fontweight": "bold" if rm["group"] == "posttrained" else "normal",
                }
            )
            plotted_ret = True
        if jsn is not None:
            ax0.scatter(x_val, 100.0 * jsn, s=82, color=rm["color"], marker="^", edgecolor="#0F172A", lw=0.8, zorder=4)
            if gsm is None:
                ret_label_items.append(
                    {
                        "x": x_val,
                        "y": 100.0 * jsn,
                        "label": rm["label"].split(" (")[0],
                        "color": rm["color"],
                        "fontsize": 7.4,
                        "fontweight": "bold" if rm["group"] == "posttrained" else "normal",
                    }
                )
            plotted_ret = True

    if plotted_ret:
        max_rx = max((it["x"] for it in ret_label_items), default=50.0)
        x_hi_r = min(104.0, max(48.0, max_rx * 1.48))
        ax0.set_xlim(0, x_hi_r)
        ax0.set_ylim(30, 108)
        place_non_overlapping_labels(ax0, ret_label_items, x_log=False, y_min=36.0, y_max=96.0, min_dy=5.8)
        handles = [
            Line2D([0], [0], marker="o", color="none", markerfacecolor="#64748B", markeredgecolor="#0F172A", markersize=7, label="GSM8K Retention"),
            Line2D([0], [0], marker="^", color="none", markerfacecolor="#64748B", markeredgecolor="#0F172A", markersize=7, label="JSON Schema Retention"),
        ]
        ax0.legend(handles=handles, loc="lower right", frameon=True, framealpha=0.92, edgecolor="#CBD5E1")
    else:
        ax0.text(0.5, 0.5, "No retention logs found\nin results/retention/", ha="center", va="center", transform=ax0.transAxes, color="#64748B")
    ax0.set_xlabel("VeriOps Macro Strict Pass@1 (%)")
    ax0.set_ylabel("General Capability Retention Accuracy (%)")
    ax0.set_title("(a) Capability Retention vs. VeriOps Accuracy")

    # Panel (b): Pass@1 vs Repair@2 vs Pass@4 across target/post-trained runs
    base_target_rn = meta["role_to_run"].get("base_target")
    focus_runs = [
        rn
        for rn in runs
        if run_meta[rn]["group"] == "posttrained"
        or run_meta[rn].get("is_base_target")
        or rn == base_target_rn
        or overall[rn].get("pass_at_4_rate") is not None
        or overall[rn].get("repair_at_2_evaluated")
    ]
    if not focus_runs:
        focus_runs = runs

    if focus_runs:
        x = np.arange(len(focus_runs))
        w = 0.25

        def extract_bar_ci(rate_key: str, ci_key: str) -> tuple[list[float], list[float], list[float], bool]:
            vals, elo, ehi = [], [], []
            any_valid = False
            for r in focus_runs:
                rate = overall[r].get(rate_key)
                ci = overall[r].get(ci_key)
                if rate is not None and not math.isnan(rate):
                    any_valid = True
                    m = 100.0 * rate
                    vals.append(m)
                    if ci and len(ci) == 2 and not any(math.isnan(c) for c in ci):
                        elo.append(max(0.0, m - 100.0 * ci[0]))
                        ehi.append(max(0.0, 100.0 * ci[1] - m))
                    else:
                        elo.append(0.0)
                        ehi.append(0.0)
                else:
                    vals.append(0.0)
                    elo.append(0.0)
                    ehi.append(0.0)
            return vals, elo, ehi, any_valid

        p1_v, p1_lo, p1_hi, _ = extract_bar_ci("strict_pass_rate", "strict_pass_ci")
        r2_v, r2_lo, r2_hi, has_r2 = extract_bar_ci("repair_at_2_rate", "repair_at_2_ci")
        p4_v, p4_lo, p4_hi, has_p4 = extract_bar_ci("pass_at_4_rate", "pass_at_4_ci")

        err_kw = {"elinewidth": 0.85, "ecolor": "#1E293B"}
        ax1.bar(x - w, p1_v, width=w * 0.92, color=OKABE_ITO["blue"], edgecolor="#1E293B", lw=0.5, yerr=[p1_lo, p1_hi], capsize=2.4, error_kw=err_kw, label="Pass@1 (Strict)", zorder=3)
        if has_r2:
            ax1.bar(x, r2_v, width=w * 0.92, color=OKABE_ITO["green"], edgecolor="#1E293B", lw=0.5, yerr=[r2_lo, r2_hi], capsize=2.4, error_kw=err_kw, label="Repair@2 (Sandbox Feedback)", zorder=3)
        if has_p4:
            ax1.bar(x + w, p4_v, width=w * 0.92, color=OKABE_ITO["orange"], edgecolor="#1E293B", lw=0.5, yerr=[p4_lo, p4_hi], capsize=2.4, error_kw=err_kw, label="Pass@4 (Sampling)", zorder=3)
        ax1.set_xticks(x)
        ax1.set_xticklabels([run_meta[r]["label"].split(" (")[0] for r in focus_runs], rotation=20, ha="right")
        bar_top = max(
            [v + e for v, e in zip(p1_v, p1_hi)]
            + ([v + e for v, e in zip(r2_v, r2_hi)] if has_r2 else [0.0])
            + ([v + e for v, e in zip(p4_v, p4_hi)] if has_p4 else [0.0])
        )
        ax1.set_ylim(0, min(108.0, max(62.0, bar_top + 14.0)))
        ax1.set_ylabel("Pooled Test Strict Success Rate (%)")
        ax1.legend(loc="upper left", frameon=True, framealpha=0.92, edgecolor="#CBD5E1")
    else:
        ax1.text(0.5, 0.5, "No Pass@1 / Repair@2 / Pass@4 data", ha="center", va="center", transform=ax1.transAxes)
    ax1.set_title("(b) Single-Turn vs. Interactive Repair@2 & Pass@4")

    fig.tight_layout(w_pad=2.2)
    save_figure(fig, paper_dir / "figures" / "fig6_retention_pareto")


# ---------------------------------------------------------------------------
# Main CLI entrypoint
# ---------------------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="VeriOps statistical analysis, LaTeX table generator, and publication plotting pipeline."
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=Path("results"),
        help="Root directory containing eval/, retention/, and training_logs/ JSONL files.",
    )
    parser.add_argument(
        "--paper-dir",
        type=Path,
        default=Path("paper"),
        help="Paper directory where figures/ and tables/ will be written.",
    )
    parser.add_argument(
        "--architecture-only",
        action="store_true",
        help="Render only paper/figures/fig1_architecture.{pdf,png} and exit.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Fixed random seed for bootstrap confidence intervals (default: 42).",
    )
    parser.add_argument(
        "--n-bootstrap",
        type=int,
        default=10_000,
        help="Number of nonparametric bootstrap resamples (default: 10000).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    (args.paper_dir / "figures").mkdir(parents=True, exist_ok=True)

    # Always render Figure 1 architecture diagram
    plot_fig1_architecture(args.paper_dir)
    if args.architecture_only:
        print(f"[OK] Rendered architecture figure -> {args.paper_dir / 'figures' / 'fig1_architecture.pdf'}")
        return 0

    args.results_dir.mkdir(parents=True, exist_ok=True)
    loaded = load_all_results(args.results_dir)
    summary, qualitative_cases = compute_full_analysis(
        loaded,
        seed=args.seed,
        n_bootstrap=args.n_bootstrap,
    )

    # Export JSON summaries
    summary_path = args.results_dir / "summary_metrics.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    cases_path = args.results_dir / "qualitative_cases.json"
    cases_path.write_text(json.dumps(qualitative_cases, indent=2, ensure_ascii=False), encoding="utf-8")

    # Export 4 booktabs LaTeX tables
    write_latex_tables(summary, args.paper_dir)

    # Render remaining 5 publication-grade figures (fig2..fig6)
    plot_fig2_goodhart_dynamics(loaded, summary, args.paper_dir)
    plot_fig3_main_comparison(summary, args.paper_dir)
    plot_fig4_failure_taxonomy(summary, args.paper_dir)
    plot_fig5_ood_and_tier_heatmap(summary, args.paper_dir)
    plot_fig6_retention_pareto(summary, args.paper_dir)

    print(
        f"[OK] Analyzed {len(summary['metadata']['runs_found'])} runs -> "
        f"{summary_path}, {cases_path}, 4 LaTeX tables, and 6 PDF+PNG figures."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
