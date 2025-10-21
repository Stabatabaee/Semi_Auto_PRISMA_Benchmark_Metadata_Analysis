#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
scripts/summarize_v18_run.py

Summarize a PRIME-v18 style run:
- Reads eval_all_models_<timestamp>.json (output of scripts/eval_run.py)
- Produces:
  1) Markdown report: v18_summary_<timestamp>.md (pasteable into paper/supplement)
  2) CSV: v18_agg_by_model_<timestamp>.csv (availability/coverage/yield per field per model)
  3) CSV: v18_field_leaderboard_<timestamp>.csv (which model leads each field)
  4) CSV: v18_per_file_gaps_<timestamp>.csv (available==1.0 but coverage==0.0 → likely alias/retrieval misses)
"""

from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path
from typing import Dict, Any, Tuple, List

FIELDS_ORDER = [
    "File", "Modality", "Datasets (train)", "Datasets (eval)",
    "Paired", "VLM?", "Model", "Family", "Class", "Task",
    "Vision Enc", "Lang Dec", "Fusion", "Objectives",
    "RAG", "Metrics (primary)",
]

def load_eval(fp: Path) -> Dict[str, Any]:
    data = json.loads(fp.read_text(encoding="utf-8"))
    assert "groups" in data and isinstance(data["groups"], dict), "Invalid eval JSON shape"
    return data

def safe_get_triplet(d: Dict[str, Any], field: str):
    x = d.get(field, {})
    return float(x.get("available", 0.0)), float(x.get("coverage", 0.0)), float(x.get("yield", 0.0))

def write_csv(path: Path, header: List[str], rows: List[List[Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)

def summarize_aggregate(eval_data: Dict[str, Any], out_dir: Path, tag: str) -> Dict[str, Any]:
    agg_csv = out_dir / f"v18_agg_by_model_{tag}.csv"
    rows: List[List[Any]] = []
    headline = {}

    for model_key, group in eval_data["groups"].items():
        n_files = group.get("n_files", 0)
        agg = group.get("aggregate", {})
        for field in FIELDS_ORDER:
            a, c, y = safe_get_triplet(agg, field)
            rows.append([model_key, n_files, field, a, c, y])

        include_fields = [f for f in FIELDS_ORDER if f != "File"]
        avgs, covs, ylds = [], [], []
        for f in include_fields:
            a, c, y = safe_get_triplet(agg, f)
            avgs.append(a)
            covs.append(0.0 if c == -1.0 else c)  # ignore sentinel
            ylds.append(0.0 if y == -1.0 else y)
        headline[model_key] = {
            "n_files": n_files,
            "mean_availability": sum(avgs)/len(avgs) if avgs else 0.0,
            "mean_coverage":    sum(covs)/len(covs) if covs else 0.0,
            "mean_yield":       sum(ylds)/len(ylds) if ylds else 0.0,
        }

    write_csv(agg_csv,
              ["model", "n_files", "field", "availability", "coverage", "yield"],
              rows)
    return headline

def field_leaderboard(eval_data: Dict[str, Any], out_dir: Path, tag: str) -> None:
    by_field: Dict[str, Dict[str, Tuple[float, float]]] = {f: {} for f in FIELDS_ORDER if f != "File"}
    for model_key, group in eval_data["groups"].items():
        agg = group.get("aggregate", {})
        for field in by_field.keys():
            a, c, y = safe_get_triplet(agg, field)
            c_eff = -1e9 if c == -1.0 else c
            y_eff = -1e9 if y == -1.0 else y
            by_field[field][model_key] = (c_eff, y_eff)

    rows: List[List[Any]] = []
    for field, md in by_field.items():
        max_cov = max((v[0] for v in md.values())) if md else -1e9
        cov_leads = sorted([m for m, (c, _) in md.items() if c == max_cov])
        max_yld = max((v[1] for v in md.values())) if md else -1e9
        yld_leads = sorted([m for m, (_, y) in md.items() if y == max_yld])
        rows.append([field, ", ".join(cov_leads), max_cov, ", ".join(yld_leads), max_yld])

    write_csv(out_dir / f"v18_field_leaderboard_{tag}.csv",
              ["field", "coverage_leader(s)", "coverage_max", "yield_leader(s)", "yield_max"],
              rows)

def per_file_gap_audit(eval_data: Dict[str, Any], out_dir: Path, tag: str) -> None:
    rows: List[List[Any]] = []
    for model_key, group in eval_data["groups"].items():
        per_file = group.get("per_file", {})
        for file_id, metrics in per_file.items():
            for field in FIELDS_ORDER:
                if field not in metrics:
                    continue
                a = float(metrics[field].get("available", 0.0))
                c = float(metrics[field].get("coverage", 0.0))
                if a == 1.0 and c == 0.0:
                    rows.append([model_key, file_id, field])

    write_csv(out_dir / f"v18_per_file_gaps_{tag}.csv",
              ["model", "paper_id", "field_missing_despite_available"],
              rows)

def write_markdown(eval_data: Dict[str, Any], headline: Dict[str, Any], out_dir: Path, tag: str) -> None:
    md = []
    md.append(f"# PRIME-v18 Run Summary  \n(tag: `{tag}`)\n")
    md.append(f"- run_dir: `{eval_data.get('run_dir','?')}`")
    md.append(f"- gold_dir: `{eval_data.get('gold_dir','?')}`\n")

    counts = eval_data.get("counts", {})
    md.append("## Run status\n")
    md.append(f"- considered: **{counts.get('considered',0)}**, valid: **{counts.get('valid',0)}**, invalid: **{counts.get('invalid',0)}**\n")

    md.append("## Aggregate (macro) by model\n")
    md.append("| Model | n_files | mean availability | mean coverage | mean yield |")
    md.append("|---|---:|---:|---:|---:|")
    for model, h in headline.items():
        md.append(f"| `{model}` | {h['n_files']} | {h['mean_availability']:.3f} | {h['mean_coverage']:.3f} | {h['mean_yield']:.3f} |")
    md.append("")

    favored = ["Paired","VLM?","Fusion","Model","Vision Enc","Lang Dec","Objectives","Datasets (train)","Datasets (eval)"]
    md.append("## Field highlights (coverage / yield)\n")
    md.append("| Field | " + " | ".join([f"`{m}` cov/yld" for m in headline.keys()]) + " |")
    md.append("|---|" + "|".join(["---:" for _ in headline.keys()]) + "|")
    by_model_agg = {m: eval_data["groups"][m]["aggregate"] for m in eval_data["groups"]}
    for field in favored:
        row = [field]
        for m in headline.keys():
            a, c, y = safe_get_triplet(by_model_agg[m], field)
            c_disp = "-" if c == -1.0 else f"{c:.3f}"
            y_disp = "-" if y == -1.0 else f"{y:.3f}"
            row.append(f"{c_disp}/{y_disp}")
        md.append("| " + " | ".join(row) + " |")

    md.append("\n**Artifacts**")
    md.append(f"- `v18_agg_by_model_{tag}.csv` — per-field metrics per model")
    md.append(f"- `v18_field_leaderboard_{tag}.csv` — field leaders by coverage/yield")
    md.append(f"- `v18_per_file_gaps_{tag}.csv` — available==1 & coverage==0 gaps")
    md.append("")
    (out_dir / f"v18_summary_{tag}.md").write_text("\n".join(md), encoding="utf-8")

def main():
    ap = argparse.ArgumentParser(description="Summarize a PRIME-v18 eval json into paper-ready tables.")
    ap.add_argument("--eval-json", required=True, help="Path to outputs/tables/eval_all_models_<timestamp>.json")
    ap.add_argument("--out-dir", default="outputs/tables", help="Directory to write summary artifacts")
    args = ap.parse_args()

    eval_fp = Path(args.eval_json)
    out_dir = Path(args.out_dir)
    tag = eval_fp.stem.replace("eval_all_models_", "")

    data = load_eval(eval_fp)
    out_dir.mkdir(parents=True, exist_ok=True)

    headline = summarize_aggregate(data, out_dir, tag)
    field_leaderboard(data, out_dir, tag)
    per_file_gap_audit(data, out_dir, tag)
    write_markdown(data, headline, out_dir, tag)

    print(json.dumps({
        "summary_written": str(out_dir / f"v18_summary_{tag}.md"),
        "agg_csv": str(out_dir / f"v18_agg_by_model_{tag}.csv"),
        "leaderboard_csv": str(out_dir / f"v18_field_leaderboard_{tag}.csv"),
        "gap_audit_csv": str(out_dir / f"v18_per_file_gaps_{tag}.csv"),
    }, indent=2))

if __name__ == "__main__":
    main()
