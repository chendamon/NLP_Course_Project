#!/usr/bin/env python3
"""Prepare balanced BFCL v4 Multi-Turn train/val subsets from the audited SkillOpt split
(zero cross-split scenario leakage: train=200, val=200, test=400 across 4 categories)
and emit per-case INSTRUCTION.md files for Skill-Transfer's TrajectoryAbstractor.
"""
from __future__ import annotations
import os

import argparse
import collections
import json
import sys
from pathlib import Path

ROOT = Path(os.environ.get('PROJECT_ROOT', '.'))
SKILLOPT_BFCL = ROOT / "experiments/skillopt/bfcl_v4"
SPLITS_DIR = SKILLOPT_BFCL / "splits"

# Reuse BFCL runtime for reading task questions & tool schemas (never ground truth!)
BF_RUN = ROOT / "experiments/bfcl-v4/runs/qwen3-1.7b-sft-v8a-ck600-thinking-full-1x-c192-20261214T024522Z"
sys.path.insert(0, str(BF_RUN / "runtime"))
from bfcl_eval.eval_checker.eval_runner import load_dataset_entry  # noqa: E402


def render_instruction_md(item: dict, task_entry: dict) -> str:
    """Render clean task prompt + available tool signatures (NO ground truth!)."""
    lines = [
        f"# BFCL v4 Multi-Turn Task: {item['id']}",
        "",
        f"- **Category**: `{item['task_type']}`",
        f"- **Split**: `{item.get('split', 'unknown')}`",
        "",
        "## User Turns",
        "",
    ]
    for idx, turn in enumerate(task_entry.get("question", []), 1):
        user_texts = [
            str(m.get("content", "")).strip()
            for m in turn
            if m.get("role") == "user"
        ]
        if user_texts:
            lines.append(f"### Turn {idx}")
            lines.append("\n".join(user_texts))
            lines.append("")

    funcs = task_entry.get("function", [])
    if funcs:
        lines.append(f"## Available Tools ({len(funcs)})")
        lines.append("")
        for fn in funcs:
            name = fn.get("name", "unknown")
            desc = (fn.get("description") or "").replace("\n", " ").strip()[:180]
            params = list((fn.get("parameters") or {}).get("properties", {}).keys())
            lines.append(f"- `{name}({', '.join(params)})`: {desc}")
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["train", "val", "test"], required=True)
    ap.add_argument("--per-cat", type=int, default=5, help="Tasks per category (0 = all)")
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()

    src = SPLITS_DIR / args.split / "tasks.json"
    all_items = json.loads(src.read_text(encoding="utf-8"))

    by_cat = collections.defaultdict(list)
    for it in all_items:
        by_cat[it["task_type"]].append(it)

    selected = []
    for cat in sorted(by_cat):
        items = by_cat[cat]
        selected.extend(items if args.per_cat <= 0 else items[: args.per_cat])

    # Load full BFCL entries (questions + tools only)
    entries = {}
    for cat in sorted(by_cat):
        for row in load_dataset_entry(cat):
            entries[row["id"]] = row

    args.out_dir.mkdir(parents=True, exist_ok=True)
    cases_dir = args.out_dir / "cases"
    cases_dir.mkdir(parents=True, exist_ok=True)

    for it in selected:
        it["split"] = args.split
        cdir = cases_dir / it["id"]
        cdir.mkdir(parents=True, exist_ok=True)
        (cdir / "INSTRUCTION.md").write_text(
            render_instruction_md(it, entries[it["id"]]), encoding="utf-8"
        )

    (args.out_dir / "tasks.json").write_text(
        json.dumps(selected, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    counts = collections.Counter(it["task_type"] for it in selected)
    print(f"Prepared {len(selected)} tasks ({dict(counts)}) -> {args.out_dir}")


if __name__ == "__main__":
    main()
