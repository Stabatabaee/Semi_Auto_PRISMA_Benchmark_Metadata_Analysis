#!/usr/bin/env python3
import json, re, sys
from pathlib import Path

root = Path(sys.argv[1])

SCHEMA_KEYS = [
  "File","Modality","Datasets (train)","Datasets (eval)","Paired","VLM?",
  "Model","Family","Class","Task","Vision Enc","Lang Dec","Fusion",
  "Objectives","RAG","Metrics (primary)"
]

# simple canon maps
DECODER_CANON = {
  "bert":"BERT","roberta":"RoBERTa","bioclinicalbert":"BERT","pubmedbert":"BERT",
  "gpt2":"GPT-2","gpt-2":"GPT-2","gpt3":"GPT-3","gpt-3":"GPT-3","gpt3.5":"GPT-3.5","gpt-3.5":"GPT-3.5",
  "llama":"LLaMA","llama v1":"LLaMA","llama1.0-7b":"LLaMA","llama-2":"LLaMA-2","llama-3":"LLaMA-3",
  "vicuna":"Vicuna","t5":"T5","lstm":"LSTM","gru":"GRU","transformer":"Transformer",
  "bi-lstm":"LSTM","gpt-neo":"GPT-Neo","gpt-j":"GPT-J","biogpt":"BioGPT"
}
VISION_CANON = {
  "vit":"ViT","vision transformer":"ViT",
  "clip":"CLIP",
  "swin":"Swin","swin transformer":"Swin",
  "efficientnet":"EfficientNet",
  "convnext":"ConvNeXt",
  "densenet":"DenseNet","densenet121":"DenseNet","densenet-121":"DenseNet",
  "resnet":"ResNet","resnet50":"ResNet50","resnet-50":"ResNet50",
  "resnet101":"ResNet101","resnet-101":"ResNet101","resnet152":"ResNet152","resnet-152":"ResNet152",
  "inception-v3":"Inception"
}
OBJ_ALLOW = {"contrastive","ITM","MLM","MIM","MRM","captioning","coverage","cross-entropy","NSP","RL","BCE"}

def split_multi(s):
    if not s: return []
    s = re.sub(r"[\uFF0C；;|/]", ",", s)
    s = re.sub(r"\s*\+\s*", ",", s)
    s = re.sub(r"\s*&\s*", ",", s)
    s = re.sub(r"\s+and\s+", ",", s, flags=re.I)
    return [t.strip() for t in s.split(",") if t.strip()]

def uniq_keep(seq):
    seen=set(); out=[]
    for x in seq:
        k=x.lower()
        if k not in seen:
            out.append(x); seen.add(k)
    return out

def canon_dec_list(cell):
    toks = split_multi(cell)
    out=[]
    for t in toks:
        k=t.strip().lower()
        out.append(DECODER_CANON.get(k, t.strip().replace("  "," ")))
    return ", ".join(uniq_keep(out))

def canon_vis_list(cell):
    toks = split_multi(cell)
    out=[]
    for t in toks:
        k=t.strip().lower().replace(" ","")
        # keep numbered resnets
        if k in ("resnet-101","resnet101"): out.append("ResNet101"); continue
        if k in ("resnet-50","resnet50"):   out.append("ResNet50");  continue
        base = t.strip().lower()
        out.append(VISION_CANON.get(base, VISION_CANON.get(base.replace(" ",""), t.strip())))
    return ", ".join(uniq_keep(out))

def canon_task(s):
    if not s: return ""
    if re.search(r"\bradiology\s+report\b.*\bgenerat(ion|e)\b", s, re.I) or re.search(r"\breport\s+generat(ion|e|ing|or)\b", s, re.I):
        return "report-generation"
    return s.strip()

def canon_objectives(s):
    toks = split_multi(s)
    out=[]
    for t in toks:
        tt=t.strip()
        low=tt.lower()
        if re.search(r"\bitm\b|image[-\s]?text\s+matching", low): out.append("ITM"); continue
        if "contrast" in low or "infonce" in low or "triplet" in low: out.append("contrastive"); continue
        if re.search(r"\bmlm\b|masked\s+language", low): out.append("MLM"); continue
        if re.search(r"\bmim\b|masked\s+image", low): out.append("MIM"); continue
        if re.search(r"\bmrm\b|masked\s+region", low): out.append("MRM"); continue
        if "caption" in low: out.append("captioning"); continue
        if "coverage" in low: out.append("coverage"); continue
        if re.search(r"\bcross[-\s]?entropy\b|\bce\b|\bxe\b", low): out.append("cross-entropy"); continue
        if re.search(r"\bnsp\b|next\s+sentence", low): out.append("NSP"); continue
        if re.search(r"\brl\b|reinforcement", low): out.append("RL"); continue
        if re.search(r"\bbce\b|binary\s+cross[-\s]?entropy", low): out.append("BCE"); continue
    out = [x for x in out if x in OBJ_ALLOW]
    return ", ".join(uniq_keep(out))

patched = 0
for p in sorted(root.glob("*.json")):
    if p.name.startswith("_") or p.name=="run_meta.json": continue
    try:
        obj = json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        continue

    # rename Metrics key if needed
    if "Metrics(primary)" in obj and "Metrics (primary)" not in obj:
        obj["Metrics (primary)"] = obj.pop("Metrics(primary)")
    elif "Metrics" in obj and "Metrics (primary)" not in obj:
        obj["Metrics (primary)"] = obj.pop("Metrics")

    # ensure keys exist
    for k in SCHEMA_KEYS:
        obj.setdefault(k, "")

    # canonize fields
    obj["Lang Dec"]  = canon_dec_list(obj.get("Lang Dec",""))
    obj["Vision Enc"]= canon_vis_list(obj.get("Vision Enc",""))
    obj["Task"]      = canon_task(obj.get("Task",""))
    obj["Objectives"]= canon_objectives(obj.get("Objectives",""))

    p.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    patched += 1

# rebuild a fresh CSV snapshot (optional convenience)
import csv
csv_fp = root / "ensemble.csv"
with csv_fp.open("w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=SCHEMA_KEYS)
    w.writeheader()
    for p in sorted(root.glob("*.json")):
        if p.name.startswith("_") or p.name=="run_meta.json": continue
        try:
            obj = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        w.writerow({k: obj.get(k,"") for k in SCHEMA_KEYS})

print(json.dumps({"jsons_patched": patched, "csv": str(csv_fp)}, indent=2))
