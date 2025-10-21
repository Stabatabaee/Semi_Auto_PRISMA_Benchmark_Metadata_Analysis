#!/usr/bin/env python3
import csv, json, sys, re, pathlib
ENSEMBLE = pathlib.Path(sys.argv[1])
GOLD = json.loads(pathlib.Path("outputs/gold_vocab.json").read_text(encoding="utf-8"))
GSET = {k:set(v) for k,v in GOLD.items()}
FIELDS = ["Vision Enc","Lang Dec","Fusion","Objectives","Task","Metrics (primary)"]

def split_multi(s):
    if not s: return []
    s = re.sub(r"[\uFF0C；;|/]", ",", s)
    s = re.sub(r"\s*\+\s*", ",", s)
    s = re.sub(r"\s*&\s*", ",", s)
    s = re.sub(r"\s+and\s+", ",", s, flags=re.I)
    return [t.strip() for t in s.split(",") if t.strip()]

def nk(s): return re.sub(r"[^a-z0-9]", "", s.lower())

# === Canonicalizers bound to the GOLD vocab you extracted ===
def map_vision(tok):
    raw = tok.strip()
    key = nk(raw)
    # direct hits
    if raw in GSET["Vision Enc"]: return raw
    # families -> gold tokens
    if key.startswith("resnet"):
        # Only ResNet50 exists in gold; collapse all to it
        return "ResNet50" if "ResNet50" in GSET["Vision Enc"] else ""
    if key.startswith("densenet"):
        return "DenseNet" if "DenseNet" in GSET["Vision Enc"] else ""
    if key.startswith("vit"):
        return "ViT" if "ViT" in GSET["Vision Enc"] else ""
    if key.startswith("clip") or key in {"blip2","llava","biomedclip","medclip"}:
        return "CLIP" if "CLIP" in GSET["Vision Enc"] else ""
    if key.startswith("swin"):
        return "Swin" if "Swin" in GSET["Vision Enc"] else ""
    if key.startswith("cvt"):
        return "CvT" if "CvT" in GSET["Vision Enc"] else ""
    if key in {"cnn","convnet"}:
        return "CNN" if "CNN" in GSET["Vision Enc"] else ""
    return ""

def map_lang(tok):
    raw = tok.strip()
    if raw in GSET["Lang Dec"]: return raw
    key = nk(raw)
    alias = {
        "bert":"BERT","biolstm":"Bi-LSTM","bilstm":"Bi-LSTM","lstm":"LSTM","gru":"GRU",
        "t5":"T5","transformer":"Transformer","vicuna":"Vicuna","llama":"LLaMA",
        "gpt2":"GPT-2","distilgpt2":"DistilGPT2","gpt3":"GPT-3","gpt35":"GPT-3",
    }.get(key,"")
    if alias and alias in GSET["Lang Dec"]: return alias
    return ""

def map_fusion(tok):
    raw = tok.strip().lower()
    if raw in {"cross-attention","cross attention"} and "cross-attention" in GSET["Fusion"]:
        return "cross-attention"
    if raw in {"co-attention","coattention"} and "co-attention" in GSET["Fusion"]:
        return "co-attention"
    # heuristics
    if "cross" in raw and "attention" in raw and "cross-attention" in GSET["Fusion"]:
        return "cross-attention"
    if "co-" in raw and "attention" in raw and "co-attention" in GSET["Fusion"]:
        return "co-attention"
    return ""

def map_obj(tok):
    raw = tok.strip()
    if raw in GSET["Objectives"]: return raw
    key = nk(raw)
    alias = {
        "ce":"cross-entropy","crossentropy":"cross-entropy",
        "itm":"ITM","itc":"contrastive","contrastivelearning":"contrastive",
        "coverage":"coverage"
    }.get(key,"")
    if alias and alias in GSET["Objectives"]: return alias
    return ""

def map_task(tok):
    raw = tok.strip()
    if raw in GSET["Task"]: return raw
    key = nk(raw)
    # collapse wide task phrasings to report-generation when about reporting
    if any(k in key for k in ["report","radiologyreport","reportgeneration","automaticmedicalreport"]):
        return "report-generation" if "report-generation" in GSET["Task"] else \
               "Radiology report generation" if "Radiology report generation" in GSET["Task"] else ""
    # simple zero-shot classification catch
    if "zero" in key and "class" in key:
        return "zero-shot classification" if "zero-shot classification" in GSET["Task"] else ""
    return ""

def map_metric_list(toks, had_any_before):
    mapped = []
    for t in toks:
        raw = t.strip()
        if raw in GSET["Metrics (primary)"]:
            mapped.append(raw); continue
        key = nk(raw)
        if key.startswith("bleu"):
            if "BLEU" in GSET["Metrics (primary)"]: mapped.append("BLEU"); continue
        if key.startswith("rouge"):
            if "ROUGE" in GSET["Metrics (primary)"]: mapped.append("ROUGE"); continue
    # If we had something but none survived, mark "Not reported" (since gold only allows BLEU/ROUGE/Not reported)
    if not mapped and had_any_before and "Not reported" in GSET["Metrics (primary)"]:
        mapped = ["Not reported"]
    return mapped

out_fp = ENSEMBLE.with_name("ensemble.normalized.csv")
with open(ENSEMBLE, newline="", encoding="utf-8") as f, open(out_fp, "w", newline="", encoding="utf-8") as g:
    r = csv.DictReader(f)
    w = csv.DictWriter(g, fieldnames=r.fieldnames); w.writeheader()
    for row in r:
        # Vision Enc
        v_mapped = []
        for t in split_multi(row.get("Vision Enc","")):
            m = map_vision(t)
            if m and m not in v_mapped: v_mapped.append(m)
        if not v_mapped and row.get("Vision Enc","").strip() and "Not reported" in GSET["Vision Enc"]:
            v_mapped = ["Not reported"]
        row["Vision Enc"] = ", ".join(v_mapped)

        # Lang Dec
        l_mapped = []
        for t in split_multi(row.get("Lang Dec","")):
            m = map_lang(t)
            if m and m not in l_mapped: l_mapped.append(m)
        row["Lang Dec"] = ", ".join(l_mapped)

        # Fusion
        f_mapped = []
        for t in split_multi(row.get("Fusion","")):
            m = map_fusion(t)
            if m and m not in f_mapped: f_mapped.append(m)
        row["Fusion"] = ", ".join(f_mapped)

        # Objectives
        o_mapped = []
        for t in split_multi(row.get("Objectives","")):
            m = map_obj(t)
            if m and m not in o_mapped: o_mapped.append(m)
        row["Objectives"] = ", ".join(o_mapped)

        # Task
        t_mapped = []
        for t in split_multi(row.get("Task","")):
            m = map_task(t)
            if m and m not in t_mapped: t_mapped.append(m)
        row["Task"] = ", ".join(t_mapped)

        # Metrics (primary)
        toks = split_multi(row.get("Metrics (primary)",""))
        row["Metrics (primary)"] = ", ".join(map_metric_list(toks, had_any_before=bool(toks)))

        w.writerow(row)
print(str(out_fp))
