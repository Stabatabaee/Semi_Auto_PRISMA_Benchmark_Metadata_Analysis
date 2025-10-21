#!/usr/bin/env python3
import csv, json, sys, pathlib, re
from collections import defaultdict

csv_fp = pathlib.Path(sys.argv[1])
gold   = json.loads(pathlib.Path("outputs/gold_vocab.json").read_text(encoding="utf-8"))
FIELDS = ["Vision Enc","Lang Dec","Fusion","Objectives","Task","Metrics (primary)"]

def split_multi(s):
    if not s: return []
    s = re.sub(r"[\uFF0C；;|/]", ",", s)
    s = re.sub(r"\s*\+\s*", ",", s)
    s = re.sub(r"\s*&\s*", ",", s)
    s = re.sub(r"\s+and\s+", ",", s, flags=re.I)
    return [t.strip() for t in s.split(",") if t.strip()]

per_file = {}
agg = {k:{"available":0.0,"coverage":0.0,"yield":0.0,"n":0} for k in FIELDS}

with open(csv_fp, newline='', encoding='utf-8') as f:
    r = csv.DictReader(f)
    for row in r:
        fid = row.get("File","")
        per_file[fid] = per_file.get(fid,{})
        for k in FIELDS:
            toks = split_multi(row.get(k,""))
            available = 1.0  # the field exists in CSV
            if not toks:
                coverage = 0.0
            else:
                gset = set(gold[k])
                coverage = 1.0 if all(t in gset for t in toks) else 0.0
            yld = coverage  # align with coverage for these fields

            per_file[fid][k] = {"available": available, "coverage": coverage, "yield": yld}
            a = agg[k]
            a["available"] += available; a["coverage"] += coverage; a["yield"] += yld; a["n"] += 1

# average
aggregate = {k:{
    "available": a["available"]/a["n"] if a["n"] else 0.0,
    "coverage":  a["coverage"]/a["n"] if a["n"] else 0.0,
    "yield":     a["yield"]/a["n"] if a["n"] else 0.0
} for k,a in agg.items()}

print(json.dumps({"by_file": per_file, "aggregate": aggregate}, indent=2))
