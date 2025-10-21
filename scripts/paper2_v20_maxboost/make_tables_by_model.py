#!/usr/bin/env python3
import json, glob, pathlib, csv
from statistics import mean

BASE = pathlib.Path("outputs/paper2_v20_maxboost")
IN_DIR = BASE / "reval_by_model"
OUT_DIR = BASE / "tables_by_model"
OUT_DIR.mkdir(parents=True, exist_ok=True)

FIELDS = ["Modality","Datasets (train)","Datasets (eval)","Paired","VLM?","Model",
          "Family","Class","Task","Vision Enc","Lang Dec","Fusion","Objectives","RAG","Metrics (primary)"]

def summarize(eval_json_path):
    J = json.load(open(eval_json_path, encoding="utf-8"))
    per_file = J["groups"]["union"]["per_file"]
    n = len(per_file) or 1
    sums = {f:[0.0,0.0,0.0] for f in FIELDS}
    for _, pf in per_file.items():
        for f in FIELDS:
            s = pf.get(f, {"available":0,"coverage":0,"yield":0})
            sums[f][0] += float(s.get("available",0))
            sums[f][1] += float(s.get("coverage",0))
            sums[f][2] += float(s.get("yield",0))
    rows=[]
    for f in FIELDS:
        a,c,y = (sums[f][0]/n, sums[f][1]/n, sums[f][2]/n)
        rows.append({"Field": f, "Availability": a, "Coverage": c, "Yield": y})
    return rows, n

stack_rows=[]; macro_rows=[]

for p in sorted(glob.glob(str(IN_DIR / "eval_*.json"))):
    name = pathlib.Path(p).stem.replace("eval_","")
    rows, n = summarize(p)

    out_csv = OUT_DIR / f"performance_by_field__{name}.csv"
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["Field","Availability","Coverage","Yield"])
        w.writeheader(); w.writerows(rows)

    for r in rows:
        stack_rows.append({"ModelRun": name, **r})

    macro_rows.append({
        "ModelRun": name,
        "FilesEvaluated": n,
        "AvgAvailability": mean([r["Availability"] for r in rows]),
        "AvgCoverage": mean([r["Coverage"] for r in rows]),
        "AvgYield": mean([r["Yield"] for r in rows]),
    })

# stacked per-field
stack_csv = OUT_DIR / "performance_by_field__STACKED.csv"
with open(stack_csv, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["ModelRun","Field","Availability","Coverage","Yield"])
    w.writeheader(); w.writerows(stack_rows)

# macro comparison
macro_csv = OUT_DIR / "performance_macro__STACKED.csv"
with open(macro_csv, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["ModelRun","FilesEvaluated","AvgAvailability","AvgCoverage","AvgYield"])
    w.writeheader(); w.writerows(sorted(macro_rows, key=lambda x: (-x["AvgCoverage"], x["ModelRun"])))

print("Wrote per-model tables to", OUT_DIR)
