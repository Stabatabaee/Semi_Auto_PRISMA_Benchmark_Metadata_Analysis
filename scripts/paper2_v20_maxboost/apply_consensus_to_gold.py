#!/usr/bin/env python3
import json, pathlib, shutil, datetime, argparse

ROOT = pathlib.Path(".")
GOLD_DIR = ROOT / "data/gold"
SUGG_FP  = ROOT / "outputs/paper2_v20_maxboost/reval/suggested_gold_updates.json"

def backup_gold():
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_dir = ROOT / f"data/gold_backup_{ts}"
    shutil.copytree(GOLD_DIR, backup_dir)
    return backup_dir

def load_json(p): 
    return json.load(open(p, encoding="utf-8"))

def save_json(p, obj):
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suggestions", type=str, default=str(SUGG_FP),
                    help="Path to suggested_gold_updates.json")
    ap.add_argument("--mode", choices=["fill-only","replace-allowed"], default="fill-only",
                    help="fill-only: only fills GOLD-empty/placeholder fields; replace-allowed: also replaces non-empty when consensus disagrees.")
    args = ap.parse_args()

    suggestions = load_json(pathlib.Path(args.suggestions))
    per_file = suggestions.get("per_file", {})

    print(f"[info] applying suggestions from {args.suggestions} with mode={args.mode}")
    bk = backup_gold()
    print(f"[info] GOLD backup -> {bk}")

    applied = 0
    for stem, fields in per_file.items():
        gp = GOLD_DIR / f"{stem}.json"
        if not gp.exists():
            continue
        row = load_json(gp)
        changed=False
        for field, info in fields.items():
            action = info.get("action","")
            if action == "fill_empty_with_consensus":
                row[field] = info.get("consensus", [])
                changed=True
            elif action == "replace_with_consensus" and args.mode == "replace-allowed":
                row[field] = info.get("consensus", [])
                changed=True
        if changed:
            save_json(gp, row)
            applied += 1
    print(f"[OK] applied updates to {applied} GOLD files.")

if __name__ == "__main__":
    main()
