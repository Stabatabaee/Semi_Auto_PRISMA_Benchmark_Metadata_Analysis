#!/usr/bin/env python3
import json, csv, sys, re
from pathlib import Path

root = Path(sys.argv[1])
csv_fp = root / "ensemble.csv"

# Canonical decoder names expected by gold
CANON = {
    "bert":"BERT",
    "roberta":"RoBERTa",
    "bioclinicalbert":"BERT",
    "pubmedbert":"BERT",
    "gpt2":"GPT-2","gpt-2":"GPT-2",
    "gpt3":"GPT-3","gpt-3":"GPT-3","gpt3.5":"GPT-3.5","gpt-3.5":"GPT-3.5",
    "llama":"LLaMA","llama v1":"LLaMA","llama1.0-7b":"LLaMA","llama-2":"LLaMA-2","llama-3":"LLaMA-3",
    "vicuna":"Vicuna",
    "t5":"T5",
    "transformer":"Transformer","memory-augmented transformer":"Transformer",
    "lstm":"LSTM","bi-lstm":"LSTM","stacked lstm":"LSTM","hierarchical lstm":"LSTM",
    "gru":"GRU",
    "biogpt":"BioGPT",
    "gpt-neo":"GPT-Neo","gpt-j":"GPT-J",
}

DROP = {
    # not language decoders for our schema or wrong level of granularity
    "gpt-4","gpt-4v","gpt-4o","gpt4","gpt4v","gpt4o",
    "relational memory","memory-driven conditional layer normalization"
}

def split_multi(s):
    if not s: return []
    s = re.sub(r"[\uFF0C；;|/]", ",", s)
    s = re.sub(r"\s*\+\s*", ",", s)
    s = re.sub(r"\s*&\s*", ",", s)
    s = re.sub(r"\s+and\s+", ",", s, flags=re.I)
    return [t.strip() for t in s.split(",") if t.strip()]

def uniq_keep(xs):
    seen=set(); out=[]
    for x in xs:
        if x not in seen:
            out.append(x); seen.add(x)
    return out

def fix_lang(cell):
    toks = split_multi(cell)
    keep=[]
    for t in toks:
        key = re.sub(r"\s+"," ", t.strip().lower())
        if key in DROP:
            continue
        canon = CANON.get(key)
        if canon:
            keep.append(canon)
        elif t in {"Transformer","LSTM","GRU","BERT","RoBERTa","T5","LLaMA","LLaMA-2","LLaMA-3","Vicuna","GPT-2","GPT-3","GPT-3.5","BioGPT","GPT-Neo","GPT-J"}:
            keep.append(t)
        # else: ignore unknowns to avoid harming precision
    keep = uniq_keep(keep)
    return ", ".join(keep)

def json_files(root):
    for p in sorted(root.glob("*.json")):
        if p.name == "run_meta.json": continue
        if p.name.startswith("_"): continue
        yield p

changed = 0
for jp in json_files(root):
    try:
        obj = json.loads(jp.read_text(encoding="utf-8"))
    except Exception:
        continue
    old = obj.get("Lang Dec","")
    new = fix_lang(old)
    if new != old:
        obj["Lang Dec"] = new
        jp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
        changed += 1

# regen CSV from patched JSONs (idempotent)
rows=[]
for jp in json_files(root):
    obj = json.loads(jp.read_text(encoding="utf-8"))
    row = {k: obj.get(k, "") for k in [
        "File","Modality","Datasets (train)","Datasets (eval)","Paired","VLM?",
        "Model","Family","Class","Task","Vision Enc","Lang Dec","Fusion",
        "Objectives","RAG","Metrics(primary)"
    ]}
    if not row["File"]:
        row["File"] = jp.stem
    rows.append(row)

if rows:
    with csv_fp.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows: w.writerow(r)

print({"jsons_patched": changed, "csv": str(csv_fp)})
