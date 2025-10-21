#!/usr/bin/env python3
import csv, json, sys, re, pathlib
from collections import Counter

csv_fp  = pathlib.Path(sys.argv[1])
gold    = json.loads(pathlib.Path("outputs/gold_vocab.json").read_text(encoding="utf-8"))

FIELDS = ["Vision Enc","Lang Dec","Fusion","Objectives","Task","Metrics (primary)"]

def split_multi(s):
    if not s: return []
    s = re.sub(r"[\uFF0C；;|/]", ",", s)
    s = re.sub(r"\s*\+\s*", ",", s)
    s = re.sub(r"\s*&\s*", ",", s)
    s = re.sub(r"\s+and\s+", ",", s, flags=re.I)
    return [t.strip() for t in s.split(",") if t.strip()]

unknown = {k: Counter() for k in FIELDS}
with open(csv_fp, newline='', encoding='utf-8') as f:
    r = csv.DictReader(f)
    for row in r:
        for k in FIELDS:
            gset = set(gold[k])
            for tok in split_multi(row.get(k,"")):
                if tok and tok not in gset:
                    unknown[k][tok] += 1

out = {"summary": {}}
for k in FIELDS:
    out["summary"][k] = {
        "gold_count": len(gold[k]),
        "unknown_count": len(unknown[k]),
        "unknown_top20": unknown[k].most_common(20),
    }
out["hint"] = "Any token listed in unknown_top20 is not in GOLD; map or expand GOLD."
print(json.dumps(out, indent=2))
