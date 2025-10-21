#!/usr/bin/env python3
import sys, json, csv, gzip, pathlib, itertools
from collections import defaultdict, Counter

gold = pathlib.Path("data/gold")
files = sorted([p for p in gold.rglob("*") if p.is_file()])

def open_any(p):
    if p.suffix == ".gz":
        return gzip.open(p, "rt", encoding="utf-8")
    return open(p, "rt", encoding="utf-8")

print("# Files under data/gold")
for p in files: print(p)

def show_csv(p):
    with open_any(p) as f:
        r = csv.reader(f)
        hdr = next(r, [])
        print(f"\n[CSV] {p} -> columns: {hdr}")
        for row in itertools.islice(r, 5):
            print("  ", row)

def show_json(p):
    with open_any(p) as f:
        try:
            obj = json.load(f)
        except Exception as e:
            print(f"\n[JSON] {p} -> could not parse: {e}")
            return
        print(f"\n[JSON] {p}")
        if isinstance(obj, dict):
            print("  top-level keys:", list(obj.keys())[:20])
            # if it looks like a schema with allowed/enums, show those
            for k,v in obj.items():
                if isinstance(v, (list,tuple)) and len(v) and isinstance(v[0], str):
                    if k in {"Vision Enc","Lang Dec","Fusion","Objectives","Task","Metrics (primary)"}:
                        print(f"  vocab for {k}: {sorted(set(v))[:30]}")
                        break
        elif isinstance(obj, list) and obj and isinstance(obj[0], dict):
            # show union of keys and sample field values
            keys = set().union(*[d.keys() for d in obj[:50]])
            print("  record keys:", sorted(keys))
            fields = ["Vision Enc","Lang Dec","Fusion","Objectives","Task","Metrics (primary)"]
            for fld in fields:
                vals = [d.get(fld,"") for d in obj[:500]]
                vals = [v for v in vals if isinstance(v,str) and v.strip()]
                if vals:
                    c = Counter(vals)
                    print(f"  top values for {fld}:", c.most_common(10))
        else:
            print("  (scalar/other json)")

for p in files:
    if p.suffix.lower().endswith("csv"):
        show_csv(p)
    elif p.suffix.lower().endswith("json") or p.suffix.lower().endswith("gz"):
        show_json(p)

print("\nDone.")
