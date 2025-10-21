import os
import json, pathlib, re, sys

ROOT = pathlib.Path(".")
RULES = ROOT/"outputs/paper2_v20_maxboost/mapping/rules.v4.1.json"
PROPOSALS = ROOT/"outputs/paper2_v20_maxboost/audit/alias_proposals.txt"
OUT = ROOT/"outputs/paper2_v20_maxboost/mapping/rules.v4.2.json"

# sections look like:
# == Vision Enc ==
#   PROPOSE: "ResNet-101" (x8) => ResNet50
#     alias regex: (?i)ResNet[-\s]*101
#
# We attach each alias under that field's "aliases" mapping:
#   "aliases": { "(?i)ResNet[-\s]*101": "ResNet50", ... }

def load_rules(fp):
    return json.load(open(fp,encoding="utf-8"))

def save_rules(obj, fp):
    fp.parent.mkdir(parents=True, exist_ok=True)
    json.dump(obj, open(fp,"w",encoding="utf-8"), indent=2)

rules = load_rules(RULES)

current_field = None
adds = 0

if not os.path.exists(PROPOSALS):
    print("No alias proposals found -- skipping")
    open(OUT,"w").write(open(RULES).read()); print("Wrote", OUT); sys.exit(0)
with open(PROPOSALS, encoding="utf-8") as f:
    for line in f:
        line=line.rstrip("\n")
        m = re.match(r"^==\s*(.+?)\s*==\s*$", line)
        if m:
            current_field = m.group(1)
            continue
        if current_field is None:
            continue
        m = re.match(r'^\s*PROPOSE:\s*"(.+?)"\s*\(x\d+\)\s*=>\s*(.+?)\s*$', line)
        if m:
            # next line should contain alias regex
            rx_line = next(f, "").rstrip("\n")
            mrx = re.search(r'alias regex:\s*(.+)$', rx_line)
            if not mrx:
                continue
            regex = mrx.group(1).strip()
            canon = m.group(2).strip()
            # ensure field exists
            rules.setdefault(current_field, {})
            rules[current_field].setdefault("aliases", {})
            # avoid duplicates
            if regex not in rules[current_field]["aliases"]:
                rules[current_field]["aliases"][regex] = canon
                adds += 1

save_rules(rules, OUT)
print(f"Added {adds} alias regexes → {OUT}")
