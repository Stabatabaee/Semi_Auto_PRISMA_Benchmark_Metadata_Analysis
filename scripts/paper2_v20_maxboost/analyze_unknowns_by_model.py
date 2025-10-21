#!/usr/bin/env python3
import json, glob, pathlib, sys
from collections import Counter, defaultdict

BASE = pathlib.Path("outputs/paper2_v20_maxboost")
REVAL = BASE / "reval_by_model"
AUDIT = BASE / "audit"

def load_unknowns():
    out={}
    for p in sorted(glob.glob(str(AUDIT / "unknown_after_mapping_*.json"))):
        gid = pathlib.Path(p).stem.replace("unknown_after_mapping_","")
        J = json.load(open(p, encoding="utf-8"))
        # J = {field: {token: count}}
        dd = {f:Counter(d) for f,d in J.items()}
        out[gid]=dd
    return out

def topn(dd, n=15):
    return [(tok, cnt) for tok, cnt in dd.most_common(n) if tok.strip()]

U = load_unknowns()
if not U:
    print("No per-model unknowns found. Run the per-model evaluator first.", file=sys.stderr); sys.exit(1)

FIELDS = ["Family","Vision Enc","Lang Dec","Model","Objectives","Datasets (train)","Datasets (eval)","Metrics (primary)","RAG","Paired"]
for gid, per_field in U.items():
    print(f"\n=== {gid} ===")
    for f in FIELDS:
        c = per_field.get(f, Counter())
        if not c: continue
        print(f"[{f}]")
        for tok, cnt in topn(c, 20):
            print(f"  {cnt:4d}  {tok}")
