#!/usr/bin/env python3
import json, csv, pathlib, gzip, re, itertools
from collections import defaultdict
gold = pathlib.Path("data/gold")
files = sorted([p for p in gold.rglob("*") if p.is_file()])
FIELDS = ["Vision Enc","Lang Dec","Fusion","Objectives","Task","Metrics (primary)"]

def open_any(p):
    return (gzip.open(p, "rt", encoding="utf-8") if p.suffix==".gz"
            else open(p, "rt", encoding="utf-8"))

def split_multi(s):
    if not s: return []
    s = re.sub(r"[\uFF0C；;|/]", ",", s)
    s = re.sub(r"\s*\+\s*", ",", s)
    s = re.sub(r"\s*&\s*", ",", s)
    s = re.sub(r"\s+and\s+", ",", s, flags=re.I)
    return [t.strip() for t in s.split(",") if t.strip()]

vocab = {f:set() for f in FIELDS}
for p in files:
    try:
        with open_any(p) as f:
            obj = json.load(f)
        if isinstance(obj, dict):
            for fld in FIELDS:
                val = obj.get(fld, "")
                for tok in split_multi(val):
                    vocab[fld].add(tok)
    except Exception:
        pass

out = {k: sorted(v) for k,v in vocab.items()}
pathlib.Path("outputs").mkdir(exist_ok=True)
with open("outputs/gold_vocab.json","w",encoding="utf-8") as f:
    json.dump(out, f, indent=2, ensure_ascii=False)
print("Wrote outputs/gold_vocab.json")
for k,v in out.items(): print(f"{k}: {len(v)} tokens")
