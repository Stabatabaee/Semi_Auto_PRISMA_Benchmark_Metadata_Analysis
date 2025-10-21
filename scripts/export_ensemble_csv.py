#!/usr/bin/env python3
import json, csv, sys, os
from pathlib import Path

root = Path(sys.argv[1])
outs = []
for p in sorted(root.glob("*.json")):
    if p.name == "run_meta.json": continue
    if p.name.startswith("_"): continue
    try:
        obj = json.loads(p.read_text(encoding="utf-8"))
        # normalize minimal set of keys; keep blanks if missing
        row = {k: obj.get(k, "") for k in [
            "File","Modality","Datasets (train)","Datasets (eval)","Paired","VLM?",
            "Model","Family","Class","Task","Vision Enc","Lang Dec","Fusion",
            "Objectives","RAG","Metrics(primary)"
        ]}
        # if File is blank, use the stem
        if not row["File"]:
            row["File"] = p.stem
        outs.append(row)
    except Exception as e:
        print(f"skip {p.name}: {e}")

out_fp = root / "ensemble.csv"
with out_fp.open("w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(outs[0].keys()) if outs else [])
    w.writeheader()
    for r in outs: w.writerow(r)
print(str(out_fp))
