#!/usr/bin/env python3
import csv, sys, pathlib, collections, itertools

fp = pathlib.Path(sys.argv[1])
outdir = pathlib.Path("outputs/summary"); outdir.mkdir(parents=True, exist_ok=True)

FIELDS = ["Vision Enc","Lang Dec","Fusion","Objectives","Task","Metrics (primary)"]

def split_multi(s):
    return [t.strip() for t in (s or "").split(",") if t and t.strip()]

rows = []
with fp.open(newline='', encoding='utf-8') as f:
    r = csv.DictReader(f)
    for row in r:
        rows.append(row)

# 1) Per-bucket counts
for field in FIELDS:
    ctr = collections.Counter()
    for row in rows:
        for tok in split_multi(row.get(field, "")):
            ctr[tok] += 1
    ofp = outdir / f"{field.replace(' ', '_').lower()}_counts.csv"
    with ofp.open("w", newline='', encoding='utf-8') as g:
        w = csv.writer(g)
        w.writerow([field, "count"])
        for k, v in ctr.most_common():
            w.writerow([k, v])

# 2) Vision Enc × Lang Dec co-occurrence
ve_vals = sorted({tok for row in rows for tok in split_multi(row.get("Vision Enc",""))})
ld_vals = sorted({tok for row in rows for tok in split_multi(row.get("Lang Dec",""))})
grid = { (ve, ld): 0 for ve in ve_vals for ld in ld_vals }
for row in rows:
    ves = split_multi(row.get("Vision Enc",""))
    lds = split_multi(row.get("Lang Dec",""))
    for ve, ld in itertools.product(ves, lds):
        grid[(ve, ld)] += 1

ofp = outdir / "vision_enc__by__lang_dec.csv"
with ofp.open("w", newline='', encoding='utf-8') as g:
    w = csv.writer(g)
    w.writerow(["Vision Enc"] + ld_vals)
    for ve in ve_vals:
        w.writerow([ve] + [grid[(ve, ld)] for ld in ld_vals])

# 3) Tiny README with totals
totals = {f: sum(1 for row in rows if row.get(f,"").strip()) for f in FIELDS}
with (outdir/"README.md").open("w", encoding="utf-8") as g:
    g.write("# GOLD Summary Outputs\n\n")
    g.write(f"- Source CSV: `{fp}`\n")
    g.write("- Files generated here:\n")
    for field in FIELDS:
        g.write(f"  - `{field.replace(' ', '_').lower()}_counts.csv`\n")
    g.write("  - `vision_enc__by__lang_dec.csv`\n\n")
    g.write("## Non-empty coverage by field (rows with at least one token)\n")
    for k,v in totals.items():
        g.write(f"- {k}: {v}\n")
print(outdir)
