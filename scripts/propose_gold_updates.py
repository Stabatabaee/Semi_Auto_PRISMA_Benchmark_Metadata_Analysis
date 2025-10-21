#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
scripts/propose_gold_updates.py

Purpose
-------
Propose (and optionally apply) updates to the gold labels using agreement
across multiple model outputs from a single run directory.

Consensus Policies
------------------
- --strategy all-agree: requires unanimity among non-"Not reported" values.
- --strategy majority: requires the most common non-"Not reported" value to
  appear at least --min-agree times (e.g., 2-of-3).

By default we only update when the current gold is "Not reported".
Pass --allow-overwrite to allow flipping an existing non-"Not reported" gold
value if the consensus threshold is met.

Inputs
------
- --run-dir: e.g., outputs/runs/<timestamp>
- --gold-dir: e.g., data/gold (per-paper JSON with the prime 16-field schema)

Outputs
-------
- If --write-updates is NOT passed: prints a JSON report to stdout (and
  optionally --out saves it).
- If --write-updates IS passed: updates gold files in-place (with optional
  --backup) and prints a JSON report.

Notes
-----
- Skips files like run_meta.json and *.error.json.
- Groups model outputs by study stem (prefix before "__provider_model.json").
- Only considers keys present in the schema of the FIRST gold file found for
  that study; if not present, falls back to PRIME_KEYS below.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# Default PRIME schema fallback (keys & order)
PRIME_KEYS = [
    "File",
    "Modality",
    "Datasets (train)",
    "Datasets (eval)",
    "Paired",
    "VLM?",
    "Model",
    "Family",
    "Class",
    "Task",
    "Vision Enc",
    "Lang Dec",
    "Fusion",
    "Objectives",
    "RAG",
    "Metrics (primary)",
]


def load_json(p: Path) -> Optional[dict]:
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None


def is_run_result_file(p: Path) -> bool:
    """Exclude meta and error artifacts; only include per-model JSON outputs."""
    name = p.name
    if not name.endswith(".json"):
        return False
    if name == "run_meta.json":
        return False
    if name.endswith(".error.json"):
        return False
    # Per-model result file pattern: <stem>__<prov>_<model>.json
    return "__" in name


def stem_from_result_filename(name: str) -> str:
    """Extract study stem before the '__provider_model.json' suffix."""
    return name.split("__", 1)[0]


def consensus_value(values: List[str], strategy: str, min_agree: int) -> Optional[str]:
    """
    Decide whether there is enough consensus among model values.

    - Drop "Not reported" and blanks.
    - all-agree: every non-Not reported value must be identical,
                 and count >= min_agree.
    - majority: the most common value must appear >= min_agree.
    """
    norm = [
        v.strip()
        for v in values
        if isinstance(v, str) and v.strip() and v.strip() != "Not reported"
    ]
    if not norm:
        return None

    c = Counter(norm)

    if strategy == "all-agree":
        if len(c) == 1 and len(norm) >= min_agree:
            return norm[0]
        return None

    if strategy == "majority":
        val, cnt = c.most_common(1)[0]
        if cnt >= min_agree:
            return val
        return None

    raise ValueError(f"Unknown strategy: {strategy}")


def make_report_entry() -> dict:
    return {
        "considered": 0,
        "skipped_no_gold": 0,
        "papers": {},
        "totals": {
            "papers_considered": 0,
            "fields_proposed": 0,
            "fields_applied": 0,
        },
    }


def main():
    ap = argparse.ArgumentParser(
        description="Propose/apply gold updates from multi-model consensus"
    )
    ap.add_argument("--run-dir", required=True, help="Path to outputs/runs/<timestamp>")
    ap.add_argument("--gold-dir", required=True, help="Path to data/gold")
    ap.add_argument(
        "--strategy",
        choices=["all-agree", "majority"],
        default="all-agree",
        help="Consensus strategy",
    )
    ap.add_argument(
        "--min-agree",
        type=int,
        default=3,
        help="Minimum agreeing models (e.g., 3 for all-agree, 2 for 2-of-3 majority)",
    )
    ap.add_argument(
        "--allow-overwrite",
        action="store_true",
        help='Allow flipping a non-"Not reported" gold value if consensus met',
    )
    ap.add_argument(
        "--write-updates",
        action="store_true",
        help="Apply updates to gold files in-place (otherwise report-only)",
    )
    ap.add_argument(
        "--backup",
        action="store_true",
        help="Write a .bak alongside each updated gold file",
    )
    ap.add_argument(
        "--out",
        default=None,
        help="Optional path to save the JSON report (in addition to stdout)",
    )
    args = ap.parse_args()

    run_dir = Path(args.run_dir).resolve()
    gold_dir = Path(args.gold_dir).resolve()

    # Collect per-model outputs grouped by stem
    grouped: Dict[str, List[dict]] = defaultdict(list)
    for p in sorted(run_dir.glob("*.json")):
        if not is_run_result_file(p):
            continue
        data = load_json(p)
        if not isinstance(data, dict):
            continue
        stem = stem_from_result_filename(p.name)
        grouped[stem].append(data)

    report = make_report_entry()

    for stem, model_objs in grouped.items():
        gold_path = gold_dir / f"{stem}.json"
        if not gold_path.exists():
            report["skipped_no_gold"] += 1
            continue

        gold = load_json(gold_path)
        if not isinstance(gold, dict):
            report["skipped_no_gold"] += 1
            continue

        # Derive key order from gold (preferred), else fallback to PRIME_KEYS
        keys = [k for k in gold.keys()] or PRIME_KEYS[:]

        # Aggregate model values per key
        values_per_key: Dict[str, List[str]] = {k: [] for k in keys}
        for obj in model_objs:
            for k in keys:
                v = obj.get(k, "Not reported")
                # Ensure str
                if not isinstance(v, str):
                    v = str(v)
                values_per_key[k].append(v)

        proposed_updates: Dict[str, Tuple[str, List[str]]] = {}  # key -> (new_val, raw_values)
        applied_updates: Dict[str, str] = {}

        for k in keys:
            model_vals = values_per_key[k]
            agreed = consensus_value(model_vals, args.strategy, args.min_agree)
            if agreed is None:
                continue

            gold_val = gold.get(k, "Not reported")
            # Only propose if gold is "Not reported" or overwriting is allowed
            if gold_val == "Not reported" or args.allow_overwrite:
                # Avoid no-op
                if gold_val != agreed:
                    proposed_updates[k] = (agreed, model_vals)

        # If nothing to do, skip
        report["considered"] += 1
        if not proposed_updates:
            continue

        # Apply if requested
        if args.write_updates:
            if args.backup and gold_path.exists():
                bak_path = gold_path.with_suffix(gold_path.suffix + ".bak")
                bak_path.write_text(gold_path.read_text(encoding="utf-8"), encoding="utf-8")

            for k, (new_val, _) in proposed_updates.items():
                gold[k] = new_val
                applied_updates[k] = new_val

            gold_path.write_text(
                json.dumps(gold, ensure_ascii=False, indent=2), encoding="utf-8"
            )

        # Update report
        report["papers"].setdefault(stem, {})
        report["papers"][stem]["proposed"] = {
            k: {
                "consensus": proposed_updates[k][0],
                "model_values": proposed_updates[k][1],
                "gold_before": gold.get(k, "Not reported")
                if not args.write_updates
                else applied_updates.get(k, proposed_updates[k][0]),
            }
            for k in proposed_updates
        }
        if args.write_updates:
            report["papers"][stem]["applied"] = applied_updates

        report["totals"]["papers_considered"] += 1
        report["totals"]["fields_proposed"] += len(proposed_updates)
        if args.write_updates:
            report["totals"]["fields_applied"] += len(applied_updates)

    # Pretty output
    text = json.dumps(report, ensure_ascii=False, indent=2)
    print(text)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
