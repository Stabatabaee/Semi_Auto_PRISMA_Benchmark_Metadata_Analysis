#!/usr/bin/env python3
import csv, sys, collections, pathlib
in_csv = pathlib.Path(sys.argv[1])
out_csv = pathlib.Path(sys.argv[2])

def split_multi(s):
    return [t.strip() for t in (s or "").split(",") if t and t.strip()]

rows = list(csv.DictReader(open(in_csv, newline='', encoding='utf-8')))
tasks = sorted({(r.get("Task") or "").strip() for r in rows if r.get("Task")})
objs  = sorted({t for r in rows for t in split_multi(r.get("Objectives",""))})

# build counts
counts = collections.defaultdict(lambda: collections.Counter())
for r in rows:
    task = (r.get("Task") or "").strip()
    if not task: continue
    for o in split_multi(r.get("Objectives","")):
        counts[task][o] += 1

# write a wide CSV: Task as rows, Objectives as columns
with open(out_csv, "w", newline='', encoding='utf-8') as f:
    w = csv.writer(f)
    w.writerow(["Task"] + objs)
    for task in tasks:
        w.writerow([task] + [counts[task].get(o, 0) for o in objs])
print(out_csv)
