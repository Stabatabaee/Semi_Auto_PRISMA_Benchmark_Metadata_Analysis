#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
scripts/make_v18_tables.py

Create LaTeX tables + CSVs from eval_all_models_<tag>.json:
- table1_macro.tex / .csv
- table2_field_leaders.tex / .csv
- tableS1_gap_counts.tex / .csv
"""

from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path
from typing import Dict, Any, List, Tuple

FIELDS = [
    "Modality", "Datasets (train)", "Datasets (eval)",
    "Paired", "VLM?", "Model", "Family", "Class", "Task",
    "Vision Enc", "Lang Dec", "Fusion", "Objectives",
    "RAG", "Metrics (primary)",
]

def load_eval(fp: Path) -> Dict[str, Any]:
    return json.loads(fp.read_text(encoding="utf-8"))

def get_triplet(d: Dict[str, Any], field: str) -> Tuple[float,float,float]:
    x = d.get(field, {})
    return float(x.get("available",0.0)), float(x.get("coverage",0.0)), float(x.get("yield",0.0))

def write_csv(path: Path, header: List[str], rows: List[List[str]]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)

def latex_table(path: Path, caption: str, label: str, header: List[str], rows: List[List[str]]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        f.write("\\begin{table}[t]\n\\centering\n")
        f.write("\\small\n")
        f.write("\\begin{tabular}{" + "l" + "r"*(len(header)-1) + "}\n")
        f.write("\\toprule\n")
        f.write(" & ".join(header) + " \\\\\n")
        f.write("\\midrule\n")
        for r in rows:
            f.write(" & ".join(r) + " \\\\\n")
        f.write("\\bottomrule\n")
        f.write("\\end{tabular}\n")
        f.write(f"\\caption{{{caption}}}\n")
        f.write(f"\\label{{{label}}}\n")
        f.write("\\end{table}\n")

def main():
    ap = argparse.ArgumentParser(description="Make LaTeX tables for PRIME-v18 run.")
    ap.add_argument("--eval-json", required=True)
    ap.add_argument("--out-dir", default="outputs/tables")
    args = ap.parse_args()

    data = load_eval(Path(args.eval_json))
    out_dir = Path(args.out_dir)
    tag = Path(args.eval_json).stem.replace("eval_all_models_", "")

    # Table 1: macro means per model
    rows_csv, rows_tex = [], []
    header = ["Model", "n_files", "Mean availability", "Mean coverage", "Mean yield"]
    for m, grp in data["groups"].items():
        agg = grp["aggregate"]
        n = grp.get("n_files", 0)
        avs, covs, ylds = [], [], []
        for f in FIELDS:
            a,c,y = get_triplet(agg, f)
            avs.append(a)
            covs.append(0.0 if c == -1.0 else c)
            ylds.append(0.0 if y == -1.0 else y)
        r = [m, str(n), f"{sum(avs)/len(avs):.3f}", f"{sum(covs)/len(covs):.3f}", f"{sum(ylds)/len(ylds):.3f}"]
        rows_csv.append(r)
        rows_tex.append([m.replace("_","\\_"), str(n), r[2], r[3], r[4]])

    write_csv(out_dir / f"table1_macro_{tag}.csv", header, rows_csv)
    latex_table(out_dir / f"table1_macro_{tag}.tex",
                "Macro means (availability, coverage, yield) per model over all fields (excluding File).",
                f"tab:macro_{tag}", header, rows_tex)

    # Table 2: field leaders
    header2 = ["Field", "Coverage leader(s)", "Coverage max", "Yield leader(s)", "Yield max"]
    rows2_csv, rows2_tex = [], []
    for f in FIELDS:
        best_cov = -1e9
        cov_leads = []
        best_yld = -1e9
        yld_leads = []
        for m, grp in data["groups"].items():
            _, c, y = get_triplet(grp["aggregate"], f)
            c_eff = -1e9 if c == -1.0 else c
            y_eff = -1e9 if y == -1.0 else y
            if c_eff > best_cov: best_cov, cov_leads = c_eff, [m]
            elif c_eff == best_cov: cov_leads.append(m)
            if y_eff > best_yld: best_yld, yld_leads = y_eff, [m]
            elif y_eff == best_yld: yld_leads.append(m)
        rows2_csv.append([f, ", ".join(cov_leads), f"{best_cov:.3f}", ", ".join(yld_leads), f"{best_yld:.3f}"])
        rows2_tex.append([f.replace("_","\\_"),
                          ", ".join([x.replace("_","\\_") for x in cov_leads]),
                          f"{best_cov:.3f}",
                          ", ".join([x.replace("_","\\_") for x in yld_leads]),
                          f"{best_yld:.3f}"])

    write_csv(out_dir / f"table2_field_leaders_{tag}.csv", header2, rows2_csv)
    latex_table(out_dir / f"table2_field_leaders_{tag}.tex",
                "Field-wise leaders by coverage and yield.",
                f"tab:leaders_{tag}", header2, rows2_tex)

    # Table S1: gap counts per field × model
    header3 = ["Model"] + FIELDS + ["Total"]
    rows3_csv, rows3_tex = [], []
    for m, grp in data["groups"].items():
        pf = grp.get("per_file", {})
        counts = {f: 0 for f in FIELDS}
        for _file, dd in pf.items():
            for f in FIELDS:
                if f in dd:
                    a = float(dd[f].get("available", 0.0))
                    c = float(dd[f].get("coverage", 0.0))
                    if a == 1.0 and c == 0.0:
                        counts[f] += 1
        total = sum(counts.values())
        row = [m] + [str(counts[f]) for f in FIELDS] + [str(total)]
        rows3_csv.append(row)
        rows3_tex.append([m.replace("_","\\_")] + [str(counts[f]) for f in FIELDS] + [str(total)])

    write_csv(out_dir / f"tableS1_gap_counts_{tag}.csv", header3, rows3_csv)
    latex_table(out_dir / f"tableS1_gap_counts_{tag}.tex",
                "Gap counts (available==1 & coverage==0) by field and model.",
                f"tab:gaps_{tag}", header3, rows3_tex)

    print(json.dumps({
        "tables_written": [
            str(out_dir / f"table1_macro_{tag}.tex"),
            str(out_dir / f"table2_field_leaders_{tag}.tex"),
            str(out_dir / f"tableS1_gap_counts_{tag}.tex"),
        ]
    }, indent=2))

if __name__ == "__main__":
    main()
