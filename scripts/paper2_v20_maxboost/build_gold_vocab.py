#!/usr/bin/env python3
import json, csv, re
from pathlib import Path

# Same fields your audits use
FIELDS = ["Vision Enc","Lang Dec","Fusion","Objectives","Task","Metrics (primary)"]

def split_multi(s: str):
    if not s: return []
    s = re.sub(r"[\uFF0C；;|/]", ",", s)
    s = re.sub(r"\s*\+\s*", ",", s)
    s = re.sub(r"\s*&\s*", ",", s)
    s = re.sub(r"\s+and\s+", ",", s, flags=re.I)
    return [t.strip() for t in s.split(",") if t.strip()]

def read_gold_values(gold_dir: Path):
    vocab = {k:set() for k in FIELDS}
    for p in gold_dir.rglob("*"):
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

def main():
    gold_dir = Path("data/gold")
    out_fp   = Path("outputs/gold_vocab.json")
    out_fp.parent.mkdir(parents=True, exist_ok=True)
    vocab = read_gold_values(gold_dir)
    out_fp.write_text(json.dumps(vocab, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[OK] Wrote GOLD vocab -> {out_fp}")

if __name__ == "__main__":
    main()
