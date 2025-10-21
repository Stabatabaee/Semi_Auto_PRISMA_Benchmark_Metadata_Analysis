#!/usr/bin/env python3
import csv, sys, collections, itertools
fp = sys.argv[1]
cols = ["File","Lang Dec","Vision Enc","Model","Family","Metrics(primary)"]

def split_multi(s: str):
    import re
    if not s: return []
    s = re.sub(r"[\uFF0C；;|/]", ",", s)
    s = re.sub(r"\s*\+\s*", ",", s)
    s = re.sub(r"\s*&\s*", ",", s)
    s = re.sub(r"\s+and\s+", ",", s, flags=re.I)
    return [t.strip() for t in s.split(",") if t.strip()]

with open(fp, newline="", encoding="utf-8") as f:
    r = csv.DictReader(f)
    rows = list(r)

print("HEAD(20):")
print("\t".join(cols))
for row in rows[:20]:
    print("\t".join(row.get(c,"") for c in cols))

def top_map(col, k=20):
    ctr = collections.Counter()
    for row in rows:
        for t in split_multi(row.get(col,"")):
            ctr[t] += 1
    print(f"\nTop {k} tokens in {col}:")
    for v,c in ctr.most_common(k):
        print(f"{v}\t{c}")

top_map("Lang Dec")
top_map("Vision Enc")
top_map("Metrics(primary)")
