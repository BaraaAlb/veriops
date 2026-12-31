#!/usr/bin/env python3
"""Package VeriOps code, scripts, and data splits into a lightweight Google Colab bundle.

Creates `veriops_colab_bundle.zip` (< 5 MB) containing:
- pyproject.toml
- veriops/
- scripts/
- data/
"""

from __future__ import annotations

import argparse
import sys
import zipfile
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent

INCLUDE_FILES = [
    "pyproject.toml",
]
INCLUDE_DIRS = [
    "veriops",
    "scripts",
    "data",
]
EXPECTED_DATA_SPLITS = [
    "train.jsonl",
    "val.jsonl",
    "test_id.jsonl",
    "test_hard.jsonl",
    "test_ood.jsonl",
]
EXCLUDED_DIR_NAMES = {
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".venv",
    ".git",
    "checkpoints",
    "results",
}
EXCLUDED_SUFFIXES = {
    ".pyc",
    ".pyo",
    ".pyd",
    ".zip",
    ".tmp",
    ".log",
}
EXCLUDED_FILE_NAMES = {
    ".DS_Store",
    "Thumbs.db",
}


def should_include_file(rel_path: Path) -> bool:
    """Return True if a file under an included directory should be bundled."""
    for part in rel_path.parts[:-1]:
        if part in EXCLUDED_DIR_NAMES or part.endswith(".egg-info"):
            return False
    if rel_path.name in EXCLUDED_FILE_NAMES:
        return False
    if rel_path.suffix.lower() in EXCLUDED_SUFFIXES:
        return False
    return True


def collect_bundle_files(root: Path, allow_missing_data: bool = False) -> list[tuple[Path, str]]:
    """Collect (absolute_path, posix_arcname) pairs in deterministic sorted order."""
    entries: list[tuple[Path, str]] = []

    for fname in INCLUDE_FILES:
        fpath = root / fname
        if not fpath.is_file():
            raise FileNotFoundError(f"Required file missing: {fpath}")
        entries.append((fpath, fname))

    for dname in INCLUDE_DIRS:
        dpath = root / dname
        if not dpath.is_dir():
            if dname == "data" and allow_missing_data:
                continue
            raise FileNotFoundError(f"Required directory missing: {dpath}")

        if dname == "data" and not allow_missing_data:
            missing_splits = [s for s in EXPECTED_DATA_SPLITS if not (dpath / s).is_file()]
            if missing_splits:
                raise FileNotFoundError(
                    f"Missing data splits under {dpath}: {missing_splits}. "
                    f"Run `python -m veriops.generator --out-dir data --seed 42` first."
                )

        for fpath in sorted(dpath.rglob("*")):
            if not fpath.is_file():
                continue
            rel = fpath.relative_to(root)
            if should_include_file(rel):
                entries.append((fpath, rel.as_posix()))

    entries.sort(key=lambda item: item[1])
    return entries


def build_bundle(
    root: Path,
    output_path: Path,
    max_mb: float = 5.0,
    allow_missing_data: bool = False,
) -> dict[str, Any]:
    """Create the compressed Colab bundle zip and return packaging metadata."""
    entries = collect_bundle_files(root, allow_missing_data=allow_missing_data)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    raw_bytes = 0
    with zipfile.ZipFile(
        output_path,
        mode="w",
        compression=zipfile.ZIP_DEFLATED,
        compresslevel=9,
    ) as zf:
        for abs_path, arcname in entries:
            raw_bytes += abs_path.stat().st_size
            zf.write(abs_path, arcname=arcname)

    zip_bytes = output_path.stat().st_size
    zip_mb = zip_bytes / (1024 * 1024)
    raw_mb = raw_bytes / (1024 * 1024)

    if zip_mb > max_mb:
        raise ValueError(
            f"Bundle {output_path} is {zip_mb:.2f} MB, exceeding max limit of {max_mb:.2f} MB."
        )

    return {
        "output_path": str(output_path),
        "file_count": len(entries),
        "raw_bytes": raw_bytes,
        "raw_mb": round(raw_mb, 3),
        "zip_bytes": zip_bytes,
        "zip_mb": round(zip_mb, 3),
        "files": [arc for _p, arc in entries],
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Package VeriOps into veriops_colab_bundle.zip for Google Colab.")
    parser.add_argument("--root", type=str, default=str(REPO_ROOT), help="Repository root directory.")
    parser.add_argument(
        "--output",
        type=str,
        default=str(REPO_ROOT / "veriops_colab_bundle.zip"),
        help="Destination zip path.",
    )
    parser.add_argument("--max-mb", type=float, default=5.0, help="Maximum allowed zip size in MB.")
    parser.add_argument(
        "--allow-missing-data",
        action="store_true",
        help="Allow packaging even if data/*.jsonl splits have not been generated yet.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    info = build_bundle(
        root=Path(args.root).resolve(),
        output_path=Path(args.output).resolve(),
        max_mb=args.max_mb,
        allow_missing_data=args.allow_missing_data,
    )
    print(
        f"[package_for_colab] Built {info['output_path']}\n"
        f"  files        : {info['file_count']}\n"
        f"  uncompressed : {info['raw_mb']:.3f} MB\n"
        f"  compressed   : {info['zip_mb']:.3f} MB (limit: {args.max_mb:.1f} MB)\n"
        f"  next step    : Upload to Google Drive at /MyDrive/VeriOps_Research/veriops_colab_bundle.zip\n"
        f"                 and open notebooks/veriops_colab_runner.ipynb in Google Colab.",
        flush=True,
    )


if __name__ == "__main__":
    main()
