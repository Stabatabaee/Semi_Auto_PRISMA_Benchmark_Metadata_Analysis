#!/usr/bin/env python3
import json, argparse, pathlib, shutil

DEFAULT = "outputs/paper2_v20_maxboost/mapping/rules.v4.7.merged.json"

FIELDS_TO_RELAX = [
    "Metrics (primary)",
    "Task",
    # Uncomment if you want no hard allow-lists anywhere:
    # "Datasets (train)", "Datasets (eval)", "Model", "Family",
    # "Vision Enc", "Lang Dec", "Objectives"
]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rules", default=DEFAULT)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    p = pathlib.Path(args.rules)
    R = json.load(open(p, encoding="utf-8"))

    outp = pathlib.Path(args.out) if args.out else p
    if args.out is None:
        shutil.copy2(p, p.with_suffix(p.suffix + ".bak"))

    for f in FIELDS_TO_RELAX:
        spec = R.setdefault(f, {"allowed": [], "aliases": {}, "drop": []})
        spec["allowed"] = []  # allow-all
    json.dump(R, open(outp, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print("Relaxed allow-lists for:", ", ".join(FIELDS_TO_RELAX))
    print("Wrote:", outp)

if __name__ == "__main__":
    main()
