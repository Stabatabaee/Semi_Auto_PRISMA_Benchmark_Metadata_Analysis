import json, pathlib, re, collections

ROOT = pathlib.Path(".")
GOLD_DIR   = ROOT / "data/gold"
BASE_RULES = ROOT / "outputs/paper2_v20_maxboost/mapping/rules.v4.json"
OUT_RULES  = ROOT / "outputs/paper2_v20_maxboost/mapping/rules.v4.1.json"

# Fields that still lagged in coverage and benefit from exact GOLD spellings
LOW_FIELDS = ["Model","Family","Class","Modality","Metrics (primary)"]

def split_tokens(v):
    if v is None: return []
    if isinstance(v, list):
        out=[] 
        for x in v: out.extend(split_tokens(x))
        return out
    parts = re.split(r"[,/;]", str(v))
    return [p.strip() for p in parts if p.strip()]

# 1) Build GOLD vocab
gold_vocab = collections.defaultdict(set)
for gp in GOLD_DIR.glob("*.json"):
    try:
        obj = json.load(open(gp, encoding="utf-8"))
    except Exception:
        continue
    for f, val in obj.items():
        for tok in split_tokens(val):
            gold_vocab[f].add(tok)

# 2) Load your base (v4) rules
if not BASE_RULES.exists():
    raise SystemExit(f"Missing base rules file: {BASE_RULES}. Create outputs/paper2_v20_maxboost/mapping/rules.v4.json first.")
rules = json.load(open(BASE_RULES, encoding="utf-8"))

def norm_variants(tok: str):
    """Generate a few regex aliases for the exact GOLD token `tok`."""
    esc = re.escape(tok)
    compact = re.sub(r"[\s\-\_/]+", "", tok.lower())
    return {
        fr"(?i)^{esc}$": tok,
        fr"(?i)^{re.sub(r'[\s\-_]+', r'[\\s\\-_]?', esc)}$": tok,
        fr"(?i)^{re.sub(r'[\s\-_]+', r'\\s*', esc)}$": tok,
        fr"(?i)^{compact}$": tok,
    }

# 3) For LOW_FIELDS: set allowed = GOLD tokens; add friendly aliases
for field in LOW_FIELDS:
    allowed = sorted(gold_vocab.get(field, set()))
    if not allowed:
        continue
    sec = rules.get(field, {})
    sec.setdefault("allowed", [])
    sec.setdefault("aliases", {})
    sec.setdefault("drop", [])

    sec["allowed"] = allowed
    for tok in allowed:
        for pat, canon in norm_variants(tok).items():
            sec["aliases"].setdefault(pat, canon)

    # fallback only meaningful for Metrics (primary)
    if field == "Metrics (primary)":
        if "Not reported" in allowed:
            sec["fallback"] = "Not reported"
        else:
            sec.pop("fallback", None)

    rules[field] = sec

# 4) Save v4.1
OUT_RULES.parent.mkdir(parents=True, exist_ok=True)
json.dump(rules, open(OUT_RULES, "w", encoding="utf-8"), indent=2)
print("Wrote", OUT_RULES)
