#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Generate 2-of-N consensus suggestions from multiple voter dirs and GOLD.

Inputs:
  - CONSENSUS_DIRS env var: comma-separated list of voter directories
  - data/gold/*.json        : current gold labels
  - optional mapping rules  : canonicalization (aliases/allowed/drop)

Outputs:
  - outputs/paper2_v20_maxboost/reval/suggested_gold_updates.json
  - outputs/paper2_v20_maxboost/reval/suggested_gold_updates.md
"""
import os, re, json, argparse, pathlib, collections

FIELDS = [
  "File","Modality","Datasets (train)","Datasets (eval)","Paired","VLM?",
  "Model","Family","Class","Task","Vision Enc","Lang Dec",
  "Fusion","Objectives","RAG","Metrics (primary)"
]

NEG_PAT = re.compile(r"(?i)^(?:not\s*reported|not\s*stated|n/?a|none|unknown|unspecified|missing)\s*$")

def load_json(p): return json.load(open(p, encoding="utf-8"))

def split_tokens(v):
    if v is None: return []
    if isinstance(v, list): return [str(x).strip() for x in v if str(x).strip()]
    return [p.strip() for p in re.split(r"[,;/]", str(v)) if p.strip()]

def load_rules(path):
    if not path or not pathlib.Path(path).exists():
        return {f: {"allowed": [], "aliases": {}, "drop": []} for f in FIELDS}
    R = load_json(path)
    for f in FIELDS:
        R.setdefault(f, {"allowed": [], "aliases": {}, "drop": []})
        R[f].setdefault("allowed", [])
        R[f].setdefault("aliases", {})
        R[f].setdefault("drop", [])
    return R

def canonicalize(field, toks, rules):
    spec = rules.get(field, {})
    allowed = set(spec.get("allowed", []))
    aliases = spec.get("aliases", {})
    drop_pats = [re.compile(p, re.I) for p in spec.get("drop", [])]

    kept=[]
    for t in toks:
        if not t: continue
        if NEG_PAT.match(t):
            continue
        if any(p.search(t) for p in drop_pats):
            continue
        kept.append(t)

    mapped=[]
    for t in kept:
        mt=None
        for pat, canon in aliases.items():
            try:
                if re.search(pat, t, flags=re.I):
                    mt=canon; break
            except re.error:
                sp = pat.replace("(?i)", "") if "(?i)" in pat else pat
                try:
                    if re.search(sp, t, flags=re.I):
                        mt=canon; break
                except re.error:
                    pass
        mapped.append(mt if mt is not None else t)

    finals = [m for m in mapped if not allowed or m in allowed]
    seen=set(); out=[]
    for x in finals:
        if x not in seen:
            seen.add(x); out.append(x)
    return out

def list_voter_dirs(env_var="CONSENSUS_DIRS"):
    raw = os.environ.get(env_var, "")
    dirs = []
    for part in raw.split(","):
        p = pathlib.Path(part.strip())
        if p.exists() and p.is_dir():
            dirs.append(p)
        elif str(part).strip():
            print(f"[warn] CONSENSUS_DIRS entry not found: {part}")
    return dirs

def load_voter_jsons(voter_dir):
    out = {}
    for fp in voter_dir.glob("*.json"):
        if fp.name.endswith((".context.txt",".raw.txt",".error.json")):
            continue
        try:
            obj = load_json(fp)
            stem = str(obj.get("File") or fp.stem.split("__",1)[0]).strip()
            if not stem: continue
            out.setdefault(stem, []).append(obj)
        except Exception as e:
            print(f"[warn] skip {fp}: {e}")
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold-dir", default="data/gold")
    ap.add_argument("--rules", default="outputs/paper2_v20_maxboost/mapping/rules.v4.7.merged.json")
    ap.add_argument("--min-agree", type=int, default=2)
    ap.add_argument("--out-json", default="outputs/paper2_v20_maxboost/reval/suggested_gold_updates.json")
    ap.add_argument("--out-md",   default="outputs/paper2_v20_maxboost/reval/suggested_gold_updates.md")
    args = ap.parse_args()

    rules = load_rules(args.rules)
    gold_dir = pathlib.Path(args.gold_dir)
    out_json = pathlib.Path(args.out_json); out_json.parent.mkdir(parents=True, exist_ok=True)
    out_md   = pathlib.Path(args.out_md)

    GOLD = {}
    for gp in gold_dir.glob("*.json"):
        try:
            GOLD[gp.stem] = load_json(gp)
        except Exception as e:
            print(f"[warn] bad GOLD {gp}: {e}")

    voter_dirs = list_voter_dirs()
    if not voter_dirs:
        raise SystemExit("No voter dirs found in CONSENSUS_DIRS")

    VOTES = collections.defaultdict(lambda: collections.defaultdict(list))
    origins = collections.defaultdict(lambda: collections.defaultdict(lambda: collections.defaultdict(list)))

    for vd in voter_dirs:
        per_file = load_voter_jsons(vd)
        for stem, objs in per_file.items():
            for obj in objs:
                for f in FIELDS:
                    if f == "File": continue
                    toks = canonicalize(f, split_tokens(obj.get(f, "")), rules)
                    if toks:
                        key = tuple(toks)
                        VOTES[stem][f].append(key)
                        origins[stem][f][key].append(vd.name)

    suggestions = {}
    lines = ["# Suggested GOLD updates (2-of-N consensus)\n"]
    for stem in sorted(VOTES.keys()):
        if stem not in GOLD:
            continue
        for f in FIELDS:
            if f == "File": continue
            gold_now = canonicalize(f, split_tokens(GOLD[stem].get(f, "")), rules)
            ctr = collections.Counter(VOTES[stem][f])
            if not ctr:
                continue
            key, cnt = ctr.most_common(1)[0]
            if cnt < args.min_agree:
                continue
            proposed = list(key)
            if set(proposed) == set(gold_now):
                continue
            action = "fill" if len(gold_now)==0 else "overwrite"
            suggestions.setdefault(stem, {})[f] = {
                "action": action,
                "proposed": proposed,
                "support": int(cnt),
                "support_dirs": sorted(origins[stem][f][key]),
                "gold_now": gold_now,
            }
            lines.append(f"- **{stem}** · **{f}** → {action.upper()} to `{proposed}` "
                         f"(support={cnt} from {sorted(origins[stem][f][key])}; gold_now={gold_now})")

    out_json.write_text(json.dumps(suggestions, indent=2, ensure_ascii=False), encoding="utf-8")
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[OK] Wrote {out_json} and {out_md}")
    if not suggestions:
        print("[note] No suggestions met the threshold. Add more voter dirs or lower --min-agree.")

if __name__ == "__main__":
    main()
