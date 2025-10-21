#!/usr/bin/env python3
import os, json, re, pathlib, collections, argparse, datetime

ROOT = pathlib.Path(".")
GOLD_DIR = ROOT / "data/gold"
MAP_FP   = ROOT / "outputs/paper2_v20_maxboost/mapping/rules.v4.7.merged.json"
OUT_AUDIT = ROOT / "outputs/paper2_v20_maxboost/reval/suggested_gold_updates.json"

FIELDS = ["File","Modality","Datasets (train)","Datasets (eval)","Paired","VLM?","Model",
          "Family","Class","Task","Vision Enc","Lang Dec","Fusion","Objectives","RAG","Metrics (primary)"]

NEG_MARKERS = re.compile(r"(?i)\b(not\s*reported|not\s*stated|n/?a|none|unknown|unspecified|missing)\b")

def split_tokens(v):
    if v is None: return []
    if isinstance(v, list): out = []
    else: out = [p.strip() for p in re.split(r"[,/;]", str(v)) if p.strip()]
    # normalize whitespace
    return [x for x in (out if isinstance(v,list) else out)]

def load_rules():
    R = json.load(open(MAP_FP, encoding="utf-8"))
    for f in FIELDS:
        R.setdefault(f, {"allowed": [], "aliases": {}, "drop": []})
        R[f].setdefault("allowed", [])
        R[f].setdefault("aliases", {})
        R[f].setdefault("drop", [])
    return R

def canonicalize(field, raw_tokens, rules):
    spec = rules.get(field, {})
    allowed = set(spec.get("allowed", []))
    aliases = spec.get("aliases", {})
    drop_pats = [re.compile(p, re.I) for p in spec.get("drop", [])]
    kept=[t for t in raw_tokens if t and not any(p.search(t) for p in drop_pats)]

    mapped=[]
    for t in kept:
        mt = None
        for pat, canon in aliases.items():
            try:
                if re.search(pat, t, flags=re.I):
                    mt = canon; break
            except re.error:
                sp = pat.replace("(?i)", "") if "(?i)" in pat else pat
                try:
                    if re.search(sp, t, flags=re.I):
                        mt = canon; break
                except re.error:
                    pass
        mapped.append(mt if mt is not None else t)

    # if allowed list exists, keep only allowed (except Metrics has fallback handled elsewhere in eval code)
    finals = [c for c in mapped if not allowed or c in allowed]

    # de-dup preserving order
    seen=set(); out=[]
    for c in finals:
        if c and c not in seen:
            seen.add(c); out.append(c)
    return out

def load_gold():
    G={}
    for gp in GOLD_DIR.glob("*.json"):
        try:
            G[gp.stem] = json.load(open(gp, encoding="utf-8"))
        except Exception as e:
            print(f"[warn] failed GOLD {gp}: {e}")
    return G

def read_voters_from_dirs(dir_list):
    """Return dict: file_stem -> list[dict(field->value)] across all voter JSONs."""
    pool = collections.defaultdict(list)
    for d in dir_list:
        d = d.strip()
        if not d: continue
        p = pathlib.Path(d)
        if not p.exists():
            print(f"[warn] voter dir not found: {d}")
            continue
        for fp in p.glob("*.json"):
            try:
                rec = json.load(open(fp, encoding="utf-8"))
                if not isinstance(rec, dict): 
                    continue
                stem = fp.name.split("__",1)[0]
                pool[stem].append(rec)
            except Exception as e:
                print(f"[warn] skip {fp}: {e}")
    return pool

def is_negative_placeholder(s):
    if not s: return False
    return bool(NEG_MARKERS.search(str(s)))

def tokens_from_cell(cell):
    if isinstance(cell, list):
        toks = sum([split_tokens(x) for x in cell], [])
    else:
        toks = split_tokens(cell)
    # filter obvious placeholders
    toks = [t for t in toks if not is_negative_placeholder(t)]
    return toks

def majority_tokens(voter_records, field, rules, k_needed=2):
    """
    For one file & one field, compute tokens that have at least k_needed votes across voters.
    Returns canonicalized list (order by frequency desc, then alpha).
    """
    counter = collections.Counter()
    for rec in voter_records:
        toks = tokens_from_cell(rec.get(field,""))
        toks = canonicalize(field, toks, rules)
        # de-dup per voter before counting
        seen=set()
        for t in toks:
            if t not in seen:
                seen.add(t); counter[t]+=1
    # take tokens with >= k_needed votes
    winners = [t for t,c in counter.items() if c >= k_needed]
    # stable order: by count desc then lex
    winners.sort(key=lambda x: (-counter[x], x))
    return winners, counter

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--consensus-dirs", type=str, default=os.environ.get("CONSENSUS_DIRS",""),
                    help="Comma-separated voter dirs (JSON). If empty, use RUN_DIRS fallback.")
    ap.add_argument("--k", type=int, default=2, help="Votes needed for consensus.")
    args = ap.parse_args()

    rules = load_rules()
    gold  = load_gold()

    # Build voter pool
    dirs = [d for d in args.consensus_dirs.split(",") if d.strip()]
    if not dirs:
        # fallback: use archived v18 run only (won’t help consensus)
        fallback = sorted((ROOT/"outputs/archive/v18").glob("*/run"))
        if not fallback:
            print("[err] No consensus dirs and no v18 fallback. Set CONSENSUS_DIRS.")
            return
        dirs = [str(fallback[-1])]
        print(f"[info] Using fallback voter dir: {dirs[0]}")

    voters = read_voters_from_dirs(dirs)
    if not voters:
        print("[err] No voter JSONs found in the provided dirs.")
        return

    suggestions = {
        "_meta": {
            "dirs": dirs,
            "k_needed": args.k,
            "timestamp": datetime.datetime.now().isoformat(timespec="seconds")
        },
        "per_file": {}
    }

    changed = 0
    for stem, recs in voters.items():
        if stem not in gold: 
            continue
        gold_row = gold[stem]
        per_field = {}
        any_change = False

        for field in FIELDS:
            g_raw = gold_row.get(field, "")
            g_toks = tokens_from_cell(g_raw)
            g_can  = canonicalize(field, g_toks, rules)

            maj, counts = majority_tokens(recs, field, rules, k_needed=args.k)

            # Decide if we should propose an update:
            # Rule A: GOLD empty or placeholder → if majority non-empty → suggest maj
            gold_empty = (len(g_can)==0)
            gold_placeholder = (isinstance(g_raw,str) and is_negative_placeholder(g_raw))
            if (gold_empty or gold_placeholder) and maj:
                per_field[field] = {
                    "gold": g_raw,
                    "gold_can": g_can,
                    "consensus": maj,
                    "vote_counts": counts,
                    "action": "fill_empty_with_consensus"
                }
                any_change = True
                continue

            # Rule B: GOLD non-empty but majority disagrees and GOLD ⊄ majority and majority strong
            if g_can and maj and not set(g_can).issubset(set(maj)):
                per_field[field] = {
                    "gold": g_raw,
                    "gold_can": g_can,
                    "consensus": maj,
                    "vote_counts": counts,
                    "action": "replace_with_consensus"
                }
                any_change = True
                continue

            # Rule C: no change
            # (keep quiet unless you want to record ‘same/skip’)

        if any_change:
            suggestions["per_file"][stem] = per_field
            changed += 1

    OUT_AUDIT.parent.mkdir(parents=True, exist_ok=True)
    json.dump(suggestions, open(OUT_AUDIT, "w"), indent=2, ensure_ascii=False)
    print(f"[OK] wrote suggestions for {changed} files -> {OUT_AUDIT}")

if __name__ == "__main__":
    main()
