#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
scripts/eval_run.py

Permanent scorer that:
- Walks a run directory containing per-(paper,model) files named like:
    <stem>__openai_gpt-4o.json
    <stem>__anthropic_claude-3-haiku-20240307.json
    <stem>__hf_Qwen_Qwen2.5-7B-Instruct.json
  (plus optional plain <stem>.json)

- Skips non-prediction artifacts: run_meta.json, *.error.json, *.invalid.txt
- Validates predictions against a JSON Schema
- Groups files by model suffix (provider_model) and *strips* the suffix when
  staging into temporary per-group folders so stems match the gold filenames
- Runs the evaluator per group and aggregates results.

Usage:
  PYTHONPATH=. python scripts/eval_run.py \
    --run-dir outputs/runs/<stamp> \
    --schema configs/schema/prime_16_fields.schema.json \
    --gold-dir data/gold \
    --out outputs/tables/eval_all_<stamp>.json
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import tempfile
from pathlib import Path
from typing import Dict, List, Tuple

from src.evaluation.validate import validate_file
from src.evaluation.evaluate import evaluate_directory

# Matches filenames like "<stem>__openai_gpt-4o.json"
SUFFIX_RE = re.compile(r"^(?P<stem>.+?)__(?P<prov>openai|anthropic|hf)_(?P<model>.+)\.json$", re.IGNORECASE)


def list_candidate_jsons(run_dir: Path) -> List[Path]:
    """Return all JSONs that look like predictions, skipping known artifacts."""
    out = []
    for p in run_dir.glob("*.json"):
        name = p.name
        if name == "run_meta.json":
            continue
        if name.endswith(".error.json"):
            continue
        out.append(p)
    return out


def stage_group_files(
    files: List[Path],
    strip_suffix: bool,
    work_parent: Path,
) -> Dict[str, Path]:
    """
    Copy files into per-group staging folders with suffix stripped so gold filenames match.

    Returns: {group_id -> staged_dir_path}
    where group_id is e.g. "openai_gpt-4o", "anthropic_claude-3-haiku-20240307", "hf_Qwen_Qwen2.5-7B-Instruct", or "unsuffixed".
    """
    groups: Dict[str, List[Tuple[Path, str]]] = {}

    for p in files:
        m = SUFFIX_RE.match(p.name)
        if m:
            stem = m.group("stem")
            group_id = f"{m.group('prov')}_{m.group('model')}"
            out_name = f"{stem}.json" if strip_suffix else p.name
        else:
            # No suffix → keep as-is or normalize to <stem>.json if stripping
            stem = p.stem
            group_id = "unsuffixed"
            out_name = f"{stem}.json" if strip_suffix else p.name

        groups.setdefault(group_id, []).append((p, out_name))

    staged_dirs: Dict[str, Path] = {}
    root = work_parent / "_eval_stage"
    root.mkdir(exist_ok=True)

    for gid, items in groups.items():
        gdir = Path(tempfile.mkdtemp(prefix=f"{gid}__", dir=str(root)))
        for src, out_name in items:
            dst = gdir / out_name
            shutil.copy2(src, dst)
        staged_dirs[gid] = gdir

    return staged_dirs


def main():
    ap = argparse.ArgumentParser(description="Validate and score a benchmark run (per model, automatically).")
    ap.add_argument("--run-dir", required=True, help="outputs/runs/<timestamp> or a per-model dir")
    ap.add_argument("--schema", default="configs/schema/prime_16_fields.schema.json", help="JSON Schema path")
    ap.add_argument("--gold-dir", default="data/gold", help="Directory with gold JSONs")
    ap.add_argument("--out", default=None, help="Optional path to write consolidated evaluation JSON")
    ap.add_argument("--no-strip", action="store_true", help="Do not strip '__provider_model' suffix when staging")
    args = ap.parse_args()

    run_dir = Path(args.run_dir).resolve()
    schema_path = Path(args.schema).resolve()
    gold_dir = Path(args.gold_dir).resolve()
    strip_suffix = not args.no_strip  # <-- fixed: argparse turns --no-strip into args.no_strip

    # 1) Collect candidate JSONs
    candidates = list_candidate_jsons(run_dir)

    # 2) Validate each JSON; keep only valid ones for staging
    considered = 0
    valid: List[Path] = []
    invalid_schema = []

    for p in candidates:
        considered += 1
        ok, errors = validate_file(p, schema_path)
        if not ok:
            invalid_schema.append({"file": p.name, "errors": errors})
        else:
            valid.append(p)

    # 3) Stage into per-group temp folders, stripping suffix so stems match gold
    staged_dirs = stage_group_files(valid, strip_suffix=strip_suffix, work_parent=run_dir)

    # 4) Score each staged folder against gold
    per_group_results = {}
    for gid, staged in staged_dirs.items():
        res = evaluate_directory(staged, gold_dir)
        per_group_results[gid] = res

    # Summary
    summary = {
        "run_dir": str(run_dir),
        "gold_dir": str(gold_dir),
        "counts": {
            "considered": considered,
            "valid": len(valid),
            "invalid": len(invalid_schema),
            "invalid_details": invalid_schema[:100],
        },
        "groups": per_group_results,
    }

    print(json.dumps(summary, indent=2))

    if args.out:
        outp = Path(args.out)
        outp.parent.mkdir(parents=True, exist_ok=True)
        outp.write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
