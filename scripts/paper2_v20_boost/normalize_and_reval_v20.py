import json, re, sys, os, pathlib, collections

# --- Inputs/outputs ---
ROOT = pathlib.Path(".")
GOLD_DIR = ROOT/"data/gold"
# pick the newest archive/v18/*/run
RUN_DIRS = sorted((ROOT/"outputs/archive/v18").glob("*/run"))
if not RUN_DIRS: sys.exit("No v18 archive runs found under outputs/archive/v18/*/run")
PRED_DIR = RUN_DIRS[-1]
MAP_FP   = ROOT/"outputs/paper2_v20_boost/mapping/rules.v3.json"
OUT_JSON = ROOT/"outputs/paper2_v20_boost/reval/eval_all_models_v20_boost.json"
UNKNOWN_LOG = ROOT/"outputs/paper2_v20_boost/audit/unknown_after_mapping.json"

FIELDS = ["File","Modality","Datasets (train)","Datasets (eval)","Paired","VLM?","Model",
          "Family","Class","Task","Vision Enc","Lang Dec","Fusion","Objectives","RAG","Metrics (primary)"]

# --- Load GOLD ---
G = {}
for gp in GOLD_DIR.glob("*.json"):
    try:
        G[gp.stem] = json.load(open(gp, encoding="utf-8"))
    except Exception as e:
        print(f"[warn] failed to read GOLD {gp}: {e}")

# --- Load mapping rules ---
R = json.load(open(MAP_FP, encoding="utf-8"))

def split_tokens(v):
    # Accept strings or lists; split on , ; /
    if v is None: return []
    if isinstance(v, list):
        toks = []
        for x in v:
            toks.extend(split_tokens(x))
        return toks
    s = str(v).strip()
    if not s: return []
    parts = re.split(r"[,/;]", s)
    return [p.strip() for p in parts if p.strip()]

def canonicalize(field, raw_tokens, unknown_bucket):
    spec = R.get(field, {})
    aliases = spec.get("aliases", {})
    allowed = set(spec.get("allowed", []))
    drop_pats = [re.compile(p) for p in spec.get("drop", [])]

    # drop obvious out-of-scope tokens first (for Task)
    kept = []
    for t in raw_tokens:
        if any(p.search(t) for p in drop_pats):
            continue
        kept.append(t)

    cands = []
    for t in kept:
        mapped = None
        for pat, canon in aliases.items():
            if re.search(pat, t):
                mapped = canon
                break
        if mapped is None:
            # keep original if it's already canonical/allowed
            mapped = t
        cands.append(mapped)

    # For Metrics(primary): if nothing maps to allowed, optionally use fallback
    if field == "Metrics (primary)":
        fallback = spec.get("fallback")
        # keep only allowed
        finals = [c for c in cands if c in allowed]
        if not finals:
            if fallback:
                finals = [fallback]
        cands = finals

    # For other fields with "allowed": keep only allowed
    if allowed:
        finals = [c for c in cands if c in allowed]
        # collect unknowns (for auditing)
        for c in cands:
            if c not in allowed:
                unknown_bucket[field][c] += 1
        cands = finals

    # De-dup preserve order
    seen = set()
    out = []
    for c in cands:
        if c not in seen:
            seen.add(c); out.append(c)
    return out

def intersect(pred, gold):
    return int(bool(set(pred) & set(gold)))

def per_file_eval(pred_fields, gold_fields, unknown_bucket):
    # pred_fields/gold_fields: dict[field] -> tokens list or str
    out = {}
    for f in FIELDS:
        raw_pred_tokens = split_tokens(pred_fields.get(f, ""))
        avail = 1 if raw_pred_tokens else 0

        gold_tokens = split_tokens(gold_fields.get(f, ""))
        pred_tokens = canonicalize(f, raw_pred_tokens, unknown_bucket)

        cov = intersect(pred_tokens, gold_tokens) if (gold_tokens and pred_tokens) else 0
        yld = cov if avail else 0
        out[f] = {"available": float(avail), "coverage": float(cov), "yield": float(yld)}
    return out

# --- Collect predictions ---
def model_from_name(basename):
    # "<file>__<model>.json" -> model
    if "__" in basename:
        return basename.split("__", 1)[1].removesuffix(".json")
    return "unspecified"

groups = collections.defaultdict(lambda: {"n_files":0, "per_file": collections.OrderedDict()})
unknown = collections.defaultdict(lambda: collections.Counter())

for fp in sorted(PRED_DIR.glob("*.json")):
    base = fp.name
    if base.endswith(".context.txt") or base.endswith(".raw.txt") or base.endswith(".error.json"):
        continue
    try:
        P = json.load(open(fp, encoding="utf-8"))
    except Exception as e:
        print(f"[warn] skipping {fp}: {e}")
        continue

    # Many of your per-file JSONs are already dicts keyed by fields.
    # We assume P itself is the fields dict.
    pred_fields = P

    file_stem = base.split("__", 1)[0]
    model = model_from_name(base)
    if file_stem not in G:
        # no gold → skip
        continue

    per_f = per_file_eval(pred_fields, G[file_stem], unknown)
    groups[model]["per_file"][file_stem] = per_f
    groups[model]["n_files"] += 1

# Write outputs
OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
with open(OUT_JSON, "w", encoding="utf-8") as f:
    json.dump({"run_dir": str(PRED_DIR), "gold_dir": str(GOLD_DIR),
               "groups": groups}, f, indent=2)

# Unknown tokens (post-mapping but pre-allowed-filter) for audit
with open(UNKNOWN_LOG, "w", encoding="utf-8") as f:
    json.dump({k: dict(v) for k,v in unknown.items()}, f, indent=2)

print("Wrote", OUT_JSON)
print("Unknowns audit ->", UNKNOWN_LOG)
