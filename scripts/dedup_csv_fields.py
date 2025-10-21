#!/usr/bin/env python3
import csv, sys, re, pathlib

fp_in  = pathlib.Path(sys.argv[1])
fp_out = pathlib.Path(sys.argv[2])
FIELDS = ["Vision Enc","Lang Dec","Fusion","Objectives","Task","Metrics (primary)"]

def split_multi(s):
    if not s: return []
    return [t.strip() for t in s.split(",") if t.strip()]

def dedup_keep_order(seq):
    seen = set(); out = []
    for x in seq:
        if x not in seen:
            seen.add(x); out.append(x)
    return out

with open(fp_in, newline='', encoding='utf-8') as f, open(fp_out, 'w', newline='', encoding='utf-8') as g:
    r = csv.DictReader(f)
    w = csv.DictWriter(g, fieldnames=r.fieldnames)
    w.writeheader()
    for row in r:
        for k in FIELDS:
            toks = split_multi(row.get(k, ""))
            row[k] = ", ".join(dedup_keep_order(toks))
        w.writerow(row)
print(fp_out)
