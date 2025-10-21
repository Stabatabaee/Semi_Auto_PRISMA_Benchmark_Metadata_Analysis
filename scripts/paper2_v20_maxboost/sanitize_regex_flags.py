import json, pathlib, re, sys
rules_fp_in  = pathlib.Path("outputs/paper2_v20_maxboost/mapping/rules.v4.6.json")
rules_fp_out = pathlib.Path("outputs/paper2_v20_maxboost/mapping/rules.v4.6.sanitized.json")

R = json.load(open(rules_fp_in, encoding="utf-8"))

def sanitize_pat(pat: str) -> str:
    # Move any (?i) seen anywhere to the very front; remove duplicates
    # Also collapse accidental "\b(?i)" → "(?i)\b"
    s = pat
    # strip all inline (?i)
    s_wo = re.sub(r"\(\?i\)", "", s)
    # put a single (?i) at the front
    s_fix = "(?i)" + s_wo
    # tidy any double prefixes like (?i)(?i)..
    s_fix = re.sub(r"^\(\?i\)+", "(?i)", s_fix)
    # remove things like \b(?i) → (?), then reinsert \b after (?i)
    s_fix = s_fix.replace(r"\b(?i)", "(?i)\\b")
    return s_fix

for fld, spec in R.items():
    if not isinstance(spec, dict): 
        continue
    aliases = spec.get("aliases", {})
    new_aliases = {}
    for pat, tgt in aliases.items():
        try:
            re.compile(pat)
            new_aliases[pat] = tgt
        except re.error:
            new_aliases[sanitize_pat(pat)] = tgt
    spec["aliases"] = new_aliases

json.dump(R, open(rules_fp_out, "w", encoding="utf-8"), indent=2)
print("Wrote", rules_fp_out)
