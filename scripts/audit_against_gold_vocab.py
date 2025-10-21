#!/usr/bin/env python3
import json, csv, sys, re
from pathlib import Path
from collections import defaultdict, Counter

run_dir   = Path(sys.argv[1])     # ENSEMBLE_DIR
gold_dir  = Path(sys.argv[2])     # data/gold (directory with gold JSON/CSV)

FIELDS = ["Vision Enc","Lang Dec","Fusion","Objectives","Task","Metrics (primary)"]

def split_multi(s):
    if not s: return []
    s = re.sub(r"[\uFF0C；;|/]", ",", s)
    s = re.sub(r"\s*\+\s*", ",", s)
    s = re.sub(r"\s*&\s*", ",", s)
    s = re.sub(r"\s+and\s+", ",", s, flags=re.I)
    return [t.strip() for t in s.split(",") if t.strip()]

def read_gold_values(gdir):
    vocab = {k:set() for k in FIELDS}
    for p in gdir.rglob("*"):
        if p.suffix.lower()==".json":
            try:
                obj=json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                continue
            for k in FIELDS:
                v=obj.get(k,"")
                for t in split_multi(v):
                    vocab[k].add(t)
        elif p.suffix.lower()==".csv":
            try:
                import csv
                with p.open(newline="", encoding="utf-8") as f:
                    r=csv.DictReader(f)
                    for row in r:
                        for k in FIELDS:
                            v=row.get(k,"")
                            for t in split_multi(v):
                                vocab[k].add(t)
            except Exception:
                pass
    return {k:sorted(v) for k,v in vocab.items()}

def read_my_values(rundir):
    seen = {k:Counter() for k in FIELDS}
    for p in sorted(rundir.glob("*.json")):
        if p.name=="run_meta.json" or p.name.startswith("_"): continue
        try:
            obj=json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        for k in FIELDS:
            v=obj.get(k,"")
            for t in split_multi(v):
                seen[k][t]+=1
    return seen

gold = read_gold_values(gold_dir)
mine = read_my_values(run_dir)

report = {}
for k in FIELDS:
    goldset = set(gold[k])
    unknown = [(tok, cnt) for tok,cnt in mine[k].most_common() if tok not in goldset and tok!=""]
    report[k] = {
        "gold_count": len(gold[k]),
        "unknown_count": len(unknown),
        "unknown_top20": unknown[:20],
    }

print(json.dumps({
    "summary": report,
    "hint": "Tokens listed in unknown_top20 are not in GOLD; patch or map them."
}, indent=2))
