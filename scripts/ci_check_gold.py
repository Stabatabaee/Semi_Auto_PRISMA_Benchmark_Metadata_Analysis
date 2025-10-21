#!/usr/bin/env python3
import json, sys, subprocess
run_dir = sys.argv[1]
out = subprocess.check_output(
    ["python","scripts/audit_against_gold_vocab.py",run_dir,"data/gold"],
    text=True
)
j = json.loads(out)
bad = []
for k,blk in j["summary"].items():
    if blk["unknown_count"] != 0:
        bad.append((k, blk["unknown_count"]))
if bad:
    print("Non-GOLD tokens detected:", bad)
    sys.exit(1)
print("OK: all tokens in GOLD.")
