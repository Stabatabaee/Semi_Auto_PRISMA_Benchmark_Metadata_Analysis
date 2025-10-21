#!/usr/bin/env python3
# scripts/repair_outputs.py
from __future__ import annotations
import json
import argparse
from pathlib import Path
from src.adapters.base import extract_first_json_object

def try_repair(invalid_path: Path) -> bool:
    raw = invalid_path.read_text(encoding="utf-8", errors="ignore")
    frag = extract_first_json_object(raw or "")
    if not frag:
        return False
    try:
        obj = json.loads(frag)
        out = invalid_path.with_suffix("").with_suffix(".json")
        out.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
        return True
    except Exception:
        return False

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True, help="Directory containing *.invalid.txt")
    args = ap.parse_args()

    d = Path(args.dir)
    repaired = 0
    for p in d.glob("*.invalid.txt"):
        if try_repair(p):
            repaired += 1
            print(f"Repaired -> {p.with_suffix('').with_suffix('.json').name}")
    print(f"Done. Repaired {repaired} file(s).")

if __name__ == "__main__":
    main()
