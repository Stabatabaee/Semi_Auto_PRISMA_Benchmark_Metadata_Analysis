import json, pathlib, re, collections, sys

ROOT = pathlib.Path(".")
# Use the existing union eval by default. Change to *_fuzzy.json only if you created it.
EVAL_FP = ROOT/"outputs/paper2_v20_maxboost/reval/eval_union_v4.json"
MAP_FP  = ROOT/"outputs/paper2_v20_maxboost/mapping/rules.v4.1.json"
GOLD_DIR = ROOT/"data/gold"
PRED_DIRS = sorted((ROOT/"outputs/archive/v18").glob("*/run"))
if not PRED_DIRS:
    sys.exit("No v18 prediction runs found under outputs/archive/v18/*/run")
PRED_DIR = PRED_DIRS[-1]

FIELDS = ["File","Modality","Datasets (train)","Datasets (eval)","Paired","VLM?","Model",
          "Family","Class","Task","Vision Enc","Lang Dec","Fusion","Objectives","RAG","Metrics (primary)"]

def split_tokens(v):
    """Split strings/lists (and flatten) into tokens; ignore empties."""
    if v is None:
        return []
    if isinstance(v, list):
        out=[]
        for x in v:
            out.extend(split_tokens(x))
        return out
    if isinstance(v, dict):
        out=[]
        for x in v.values():
            out.extend(split_tokens(x))
        return out
    parts = re.split(r"[,/;]", str(v))
    return [p.strip() for p in parts if p.strip()]

# Load eval + rules
try:
    J=json.load(open(EVAL_FP, encoding="utf-8"))
except FileNotFoundError:
    sys.exit(f"Eval file not found: {EVAL_FP}\nDid you run ensemble_union_reval.py yet?")

R=json.load(open(MAP_FP,  encoding="utf-8"))

# --- Build GOLD catalogs
gold_catalog = {f:set() for f in FIELDS}
G={}
for gp in GOLD_DIR.glob("*.json"):
    obj=json.load(open(gp,encoding="utf-8"))
    G[gp.stem]=obj
    for f in FIELDS:
        for t in split_tokens(obj.get(f,"")):
            gold_catalog[f].add(t)
gold_catalog = {k: sorted(v) for k,v in gold_catalog.items()}

# --- Collect raw prediction tokens per field (ignore unknown keys)
pred_catalog = {f: collections.Counter() for f in FIELDS}
for fp in sorted(PRED_DIR.glob("*.json")):
    base=fp.name
    if base.endswith((".context.txt",".raw.txt",".error.json")):
        continue
    try:
        P=json.load(open(fp,encoding="utf-8"))
    except Exception:
        continue
    if not isinstance(P, dict):
        continue
    for f, val in P.items():
        if f not in FIELDS:  # <== the important guard
            continue
        for t in split_tokens(val):
            pred_catalog[f][t]+=1

# --- Compute per-field misses (gold tokens that never get covered)
miss_count = {f: collections.Counter() for f in FIELDS}
union = J.get("groups",{}).get("union",{})
for file_stem, fields in union.get("per_file",{}).items():
    g = G.get(file_stem, {})
    for f, metr in fields.items():
        if f not in FIELDS:
            continue
        try:
            cov = float(metr.get("coverage",0))
        except Exception:
            cov = 0.0
        if cov >= 1.0:
            continue
        for gtok in split_tokens(g.get(f,"")):
            miss_count[f][gtok]+=1

# --- Write report
OUT = ROOT/"outputs/paper2_v20_maxboost/audit/miss_report.json"
report = {
  "miss_top_per_field": {f: miss_count[f].most_common(30) for f in FIELDS},
  "pred_top_per_field": {f: pred_catalog[f].most_common(30) for f in FIELDS},
}
OUT.parent.mkdir(parents=True, exist_ok=True)
json.dump(report, open(OUT,"w"), indent=2)
print("Wrote", OUT)

# --- Auto-generate alias proposals for simple spacing/case diffs
PROPOSE = ROOT/"outputs/paper2_v20_maxboost/audit/alias_proposals.txt"
with open(PROPOSE,"w",encoding="utf-8") as f:
    for fld in FIELDS:
        f.write(f"\n== {fld} ==\n")
        golds = set(gold_catalog[fld])
        for tok, cnt in pred_catalog[fld].most_common(200):
            if tok in golds:
                continue
            tnorm = re.sub(r"[\s\-_]+","", tok).lower()
            for gtok in golds:
                gnorm = re.sub(r"[\s\-_]+","", gtok).lower()
                if tnorm == gnorm:
                    # propose a case/spacing-insensitive alias
                    safe = re.escape(tok)
                    safe = safe.replace("\\ ", "\\s*").replace("\\-", "[-\\s]*").replace("_","[-\\s_]*")
                    f.write(f'  PROPOSE: "{tok}" (x{cnt}) => {gtok}\n')
                    f.write(f'    alias regex: (?i){safe}\n')
                    break
print("Wrote", PROPOSE)
