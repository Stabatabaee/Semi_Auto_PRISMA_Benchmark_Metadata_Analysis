import json, re, os, sys, pathlib, collections, math
from difflib import SequenceMatcher

ROOT = pathlib.Path(".")
GOLD_DIR = ROOT/"data/gold"
RUN_DIRS = sorted((ROOT/"outputs/archive/v18").glob("*/run"))
if not RUN_DIRS: sys.exit("No v18 archive runs under outputs/archive/v18/*/run")
PRED_DIR = RUN_DIRS[-1]
MAP_FP   = ROOT/"outputs/paper2_v20_maxboost/mapping/rules.v4.1.json"
OUT_JSON = ROOT/"outputs/paper2_v20_maxboost/reval/eval_union_v4_fuzzy.json"
UNKNOWN  = ROOT/"outputs/paper2_v20_maxboost/audit/unknown_after_mapping_union_fuzzy.json"

FIELDS = ["File","Modality","Datasets (train)","Datasets (eval)","Paired","VLM?","Model",
          "Family","Class","Task","Vision Enc","Lang Dec","Fusion","Objectives","RAG","Metrics (primary)"]

# Which fields to enable fuzzy fallback for (you can tweak)
FUZZY_ON = {
  "Vision Enc": True,
  "Lang Dec": True,
  "Fusion": True,
  "Objectives": True,
  "Task": True,
  "Model": True,
  "Family": True,
  "Class": True,
  "Modality": True,
  "Metrics (primary)": True,
}

# similarity threshold per field (0..1); start conservative on crowded fields
FUZZY_THRESH = {
  "Vision Enc": 0.78,
  "Lang Dec": 0.80,
  "Fusion": 0.80,
  "Objectives": 0.80,
  "Task": 0.85,
  "Model": 0.88,
  "Family": 0.88,
  "Class": 0.88,
  "Modality": 0.80,
  "Metrics (primary)": 0.92,
}

def split_tokens(v):
    if v is None: return []
    if isinstance(v, list):
        out=[] 
        for x in v: out.extend(split_tokens(x))
        return out
    parts = re.split(r"[,/;]", str(v))
    return [p.strip() for p in parts if p.strip()]

# Load GOLD and build per-field "gold catalog" (canonical targets)
G = {}
gold_catalog = {f:set() for f in FIELDS}
for gp in GOLD_DIR.glob("*.json"):
    try:
        obj = json.load(open(gp,encoding="utf-8"))
        G[gp.stem]=obj
        for f in FIELDS:
            for t in split_tokens(obj.get(f,"")):
                gold_catalog[f].add(t)
    except Exception:
        pass
gold_catalog = {k: sorted(v) for k,v in gold_catalog.items()}

# Load rules
R = json.load(open(MAP_FP, encoding="utf-8"))

def norm_basic(s:str)->str:
    return re.sub(r"[\s\-_]+","", s).lower()

def best_fuzzy_match(field, tok):
    """Return best gold token if similarity >= threshold; else None."""
    tgt = gold_catalog.get(field, [])
    if not tgt: return None
    nt = norm_basic(tok)
    best = (0.0, None)
    for g in tgt:
        score = SequenceMatcher(None, nt, norm_basic(g)).ratio()
        if score > best[0]:
            best = (score, g)
    return best[1] if best[0] >= FUZZY_THRESH.get(field, 0.85) else None

def canonicalize(field, raw_tokens, unknown_bucket):
    spec = R.get(field, {})
    aliases = spec.get("aliases", {})
    allowed = set(spec.get("allowed", []))
    drop_pats = [re.compile(p) for p in spec.get("drop", [])]
    fallback = spec.get("fallback")

    kept=[]
    for t in raw_tokens:
        if any(p.search(t) for p in drop_pats):
            continue
        kept.append(t)

    mapped=[]
    for t in kept:
        m = None
        for pat, canon in aliases.items():
            if re.search(pat, t):
                m = canon
                break
        mapped.append(m if m is not None else t)

    # filter to allowed; count unknowns
    if allowed:
        finals = [c for c in mapped if c in allowed]
        unmapped = [c for c in mapped if c not in allowed]
        for c in unmapped:
            unknown_bucket[field][c] += 1
        mapped = finals

    # Fuzzy fallback: try to land unmapped into the *closest* GOLD token,
    # then pass through rules again (in case that token is alias → allowed)
    if FUZZY_ON.get(field, False):
        # tokens that survived allowed-filter are fine; we only process unknowns
        # Gather newly recognized candidates
        candidates=[]
        # Start from raw kept tokens to have full space
        for t in kept:
            # if already allowed, skip
            if t in mapped: 
                continue
            # Try fuzzy to gold token
            b = best_fuzzy_match(field, t)
            if b:
                # If rules enforce allowed set, only keep it if allowed contains it
                if not allowed or b in allowed:
                    candidates.append(b)

        if candidates:
            mapped = list(dict.fromkeys(list(mapped) + candidates))  # dedup preserve order

    # Apply field-specific fallback (metrics)
    if field == "Metrics (primary)" and not mapped and fallback:
        mapped = [fallback]

    # final dedup
    seen=set(); out=[]
    for c in mapped:
        if c not in seen:
            seen.add(c); out.append(c)
    return out

def intersect(pred, gold):
    return int(bool(set(pred) & set(gold)))

# UNION across model predictions per file
file_union = collections.OrderedDict()
for fp in sorted(PRED_DIR.glob("*.json")):
    base = fp.name
    if base.endswith(".context.txt") or base.endswith(".raw.txt") or base.endswith(".error.json"):
        continue
    try:
        P = json.load(open(fp, encoding="utf-8"))
    except Exception:
        continue
    file_stem = base.split("__", 1)[0]
    if file_stem not in G:
        continue
    U = file_union.setdefault(file_stem, {f: [] for f in FIELDS})
    for f, val in P.items():
        U.setdefault(f, [])
        U[f].extend(split_tokens(val))

# evaluate union vs GOLD
unknown = collections.defaultdict(lambda: collections.Counter())
per_file = collections.OrderedDict()
for file_stem, fields in file_union.items():
    g = G[file_stem]
    scores={}
    for f in FIELDS:
        raw_pred = split_tokens(fields.get(f, []))
        gold_tok = split_tokens(g.get(f, []))
        pred_tok = canonicalize(f, raw_pred, unknown)
        avail = 1 if raw_pred else 0
        cov = intersect(pred_tok, gold_tok) if (pred_tok and gold_tok) else 0
        yld = cov if avail else 0
        scores[f] = {"available": float(avail), "coverage": float(cov), "yield": float(yld)}
    per_file[file_stem]=scores

OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
json.dump({"strategy":"UNION+FUZZY",
           "run_dir": str(PRED_DIR),
           "groups": {"union": {"n_files": len(per_file), "per_file": per_file}}},
          open(OUT_JSON,"w"), indent=2)

UNKNOWN.parent.mkdir(parents=True, exist_ok=True)
json.dump({k: dict(v) for k,v in unknown.items()}, open(UNKNOWN,"w"), indent=2)

print("Wrote", OUT_JSON)
print("Unknowns audit ->", UNKNOWN)
