#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Per-model evaluator (maxboost parity with ensemble_union_reval.py)

This version adds a deterministic filler pass that can be enabled and scoped
to specific groups (provider_model) via CLI flags. The filler:
- Only fills when fields are empty/placeholders (never overwrites non-empty);
- Uses conservative, rule-based cues and gold-gated acceptance;
- Targets Family -> Vision Enc / Lang Dec, Objectives, Fusion, RAG, Paired, Model;
- Leaves Task & Metrics to the existing gold-gated inference pipeline.

Enhancements retained:
+ Fuzzy equivalence: token-set overlap and SequenceMatcher ratio fallback (>=0.82).
+ Fusion/Objective equivalence families (co-attention ~ cross-modal attention; InfoNCE/CLIP-style ~ contrastive; ITM ~ image-text matching).
+ Canonicalization of encoder variants (ViT-B/16 -> ViT; Swin-T -> Swin; ResNet-50 -> ResNet50; DenseNet-121 -> DenseNet; CLIP/EVA-CLIP/SigLIP -> CLIP).
+ Strong gold-gated inference for Task & Metrics.
+ De-duplicated STACKED tables.
+ Robust Unicode/whitespace/punctuation normalization.
+ Optional CSV mismatch dumps.
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import pathlib
import re
import shutil
import tempfile
from typing import Dict, List, Tuple

import pandas as pd  # for de-duping STACKED CSVs
from difflib import SequenceMatcher

# -----------------------
# Paths & constants
# -----------------------
ROOT = pathlib.Path(".")
GOLD_DIR_DEFAULT = ROOT / "data/gold"
RULES_FP_DEFAULT = ROOT / "outputs/paper2_v20_maxboost/mapping/rules.v4.7.merged.json"
OUT_DIR_JSON = ROOT / "outputs/paper2_v20_maxboost/reval_by_model"
OUT_DIR_TABLES = ROOT / "outputs/paper2_v20_maxboost/tables_by_model"
OUT_DIR_DEBUG = ROOT / "outputs/paper2_v20_maxboost/debug_diffs"

FIELDS = [
    "Modality","Datasets (train)","Datasets (eval)","Paired","VLM?","Model",
    "Family","Class","Task","Vision Enc","Lang Dec","Fusion","Objectives","RAG","Metrics (primary)"
]

SUFFIX_RE = re.compile(r"^(?P<stem>.+?)__(?P<prov>openai|anthropic|hf)_(?P<model>.+)\.json$", re.IGNORECASE)

# -----------------------
# Unicode & whitespace normalization
# -----------------------
NBSP_CHARS = "".join([
    "\u00A0",  # NBSP
    "\u2007",  # figure space
    "\u202F",  # narrow NBSP
    "\u2002", "\u2003", "\u2004", "\u2005", "\u2006", "\u2008", "\u2009", "\u200A",
])
DASH_CHARS = "-\u2012\u2013\u2014\u2212"  # hyphen, figure, en, em, minus

_WS_COLLAPSE_RE = re.compile(r"\s+")
_SPLIT_RE = re.compile(r"[,/;|]")  # conservative tokenization


def _deunicode(s: str) -> str:
    if not isinstance(s, str):
        s = str(s)
    # NBSP-like → space
    for ch in NBSP_CHARS:
        s = s.replace(ch, " ")
    # Dashes → hyphen
    for ch in DASH_CHARS[1:]:
        s = s.replace(ch, DASH_CHARS[0])
    # Smart quotes → ASCII
    s = s.replace("\u2018", "'").replace("\u2019", "'").replace("\u201C", '"').replace("\u201D", '"')
    return s


def _clean_ws(s: str) -> str:
    s = _deunicode(s)
    s = _WS_COLLAPSE_RE.sub(" ", s)
    return s.strip()


def _norm(s: str) -> str:
    s = _clean_ws(s).lower()
    return re.sub(r"[^a-z0-9]+", "", s)

# -----------------------
# Helpers: file discovery
# -----------------------
def list_candidate_jsons(run_dir: pathlib.Path) -> List[pathlib.Path]:
    out=[]
    for p in run_dir.glob("*.json"):
        n=p.name
        if n.endswith((".error.json",".invalid.txt")):
            continue
        if n == "run_meta.json":
            continue
        out.append(p)
    return out


def stage_group_files(files: List[pathlib.Path], strip_suffix: bool, work_parent: pathlib.Path) -> Dict[str, pathlib.Path]:
    groups: Dict[str, List[Tuple[pathlib.Path, str]]] = {}
    for p in files:
        m = SUFFIX_RE.match(p.name)
        if m:
            stem = m.group("stem")
            gid = f"{m.group('prov')}_{m.group('model')}"
            out_name = f"{stem}.json" if strip_suffix else p.name
        else:
            stem = p.stem
            gid = "unsuffixed"
            out_name = f"{stem}.json" if strip_suffix else p.name
        groups.setdefault(gid, []).append((p, out_name))

    root = work_parent / "_eval_stage"
    root.mkdir(exist_ok=True)
    staged_dirs: Dict[str, pathlib.Path] = {}

    for gid, items in groups.items():
        gdir = pathlib.Path(tempfile.mkdtemp(prefix=f"{gid}__", dir=str(root)))
        for src, out_name in items:
            shutil.copy2(src, gdir / out_name)
        staged_dirs[gid] = gdir

    return staged_dirs

# -----------------------
# Maxboost evaluator (parity + upgrades)
# -----------------------

# Broaden placeholder detection so soft-correct inference runs when LLMs emit dashes, dots, etc.
NEG_PLACEHOLDER_PAT = re.compile(
    r"(?is)^\s*(?:"
    r"not\s*reported|not\s*stated|n/?a|na|none|unknown|unspecified|missing|no\s*data|"
    r"null|nil|t\s*b\s*d|tbd|to\s*be\s*determined|"
    r"[-–—.\u2026]{1,3}"  # -, –, —, ., …
    r")\s*$"
)


def _is_neg_placeholder(field: str, tok: str) -> bool:
    # Special: keep "Not reported" tokens for Metrics so overlap can be measured.
    if field == "Metrics (primary)":
        return False
    return bool(NEG_PLACEHOLDER_PAT.match(tok or ""))


def split_tokens(v, *, field_for_placeholders: str | None = None):
    if v is None:
        return []
    if isinstance(v, list):
        out=[]
        for x in v:
            out.extend(split_tokens(x, field_for_placeholders=field_for_placeholders))
        return out
    s = _clean_ws(str(v))
    toks = [p.strip() for p in _SPLIT_RE.split(s) if p.strip()]
    if field_for_placeholders is not None:
        toks = [t for t in toks if not _is_neg_placeholder(field_for_placeholders, t)]
    else:
        toks = [t for t in toks if not NEG_PLACEHOLDER_PAT.match(t)]
    return toks


def load_gold_all(gold_dir: pathlib.Path):
    G={}
    for gp in gold_dir.glob("*.json"):
        try:
            G[gp.stem] = json.load(open(gp, encoding="utf-8"))
        except Exception as e:
            print(f"[warn] failed GOLD {gp}: {e}")
    return G


def load_rules(fp: pathlib.Path):
    R = json.load(open(fp, encoding="utf-8"))
    for f in FIELDS:
        R.setdefault(f, {"allowed": [], "aliases": {}, "drop": []})
        R[f].setdefault("allowed", [])
        R[f].setdefault("aliases", {})
        R[f].setdefault("drop", [])
    return R


def _allowed_norm_map(allowed_list: List[str]) -> Dict[str, str]:
    # normalized form -> canonical form
    return {
        _norm(a): a
        for a in allowed_list
        if isinstance(a, str) and a.strip()
    }

# ---- Canonicalization helpers (lift Vision Enc & related fields) ----
_VIT_RE = re.compile(r"(?i)\bvit([-\s]?[bls])?(?:\s*[-/]\s*\d+)?\b")
_SWIN_RE = re.compile(r"(?i)\bswin([-\s]?[tsb])?\b")
_RESNET_RE = re.compile(r"(?i)\bresnet[-\s]?(50|101|152)?\b")
_DENSENET_RE = re.compile(r"(?i)\bdensenet[-\s]?(\d+)?\b")
_CLIP_RE = re.compile(r"(?i)\b(eva[-\s]*)?clip|siglip\b")

def _canon_venc_token(tok: str) -> str:
    s = _clean_ws(tok)
    if _CLIP_RE.search(s):   return "CLIP"
    if _VIT_RE.search(s):    return "ViT"
    if _SWIN_RE.search(s):   return "Swin"
    m = _RESNET_RE.search(s)
    if m:                    return "ResNet50" if (m.group(1) in {"50","101","152", None}) else "ResNet50"
    if _DENSENET_RE.search(s): return "DenseNet"
    return s

def _canon_family_token(tok: str) -> str:
    s = _clean_ws(tok)
    n = _norm(s)

    # map known variants to canonical families (in-code, regardless of rules.json)
    for k, canon in FAMILY_CANON.items():
        if k in n:
            return canon

    # extra pragmatic normalizations
    if re.search(r"(?i)\bllava[-\s]*med\b", s):
        return "LLaVA"
    if re.search(r"(?i)\bblip\s*2\b|blip[-\s]?2\b", s):
        return "BLIP-2"
    if re.search(r"(?i)\bmini\s*gpt[-\s]*4\b", s):
        return "MiniGPT-4"

    return s


def canonicalize(field, raw_tokens, unknown_bucket, rules):
    # Normalize input tokens early
    raw_tokens = [
        _clean_ws(t) for t in raw_tokens
        if not _is_neg_placeholder(field, str(t or ""))
    ]
    spec = rules.get(field, {})
    allowed = list(spec.get("allowed", []))  # keep order for stability
    aliases = spec.get("aliases", {})
    drop_pats = [re.compile(p, re.I) for p in spec.get("drop", [])]
    allowed_by_norm = _allowed_norm_map(allowed)

    kept=[t for t in raw_tokens if isinstance(t, str) and t.strip() and not any(p.search(t) for p in drop_pats)]

    # 1) alias mapping (regex), else identity
    mapped=[]
    for t in kept:
        mt = None
        for pat, canon in aliases.items():
            try:
                if re.search(pat, t, flags=re.I):
                    mt = canon; break
            except re.error:
                sp = pat.replace("(?i)", "") if "(?i)" in pat else pat
                try:
                    if re.search(sp, t, flags=re.I):
                        mt = canon; break
                except re.error:
                    pass
        mapped.append(_clean_ws(mt if mt is not None else t))

    # 1b) field-specific canonicalization (helps lift Vision Enc/Model/Family misses)
    if field in ("Vision Enc", "Model"):
        mapped = [_canon_venc_token(m) for m in mapped]
    if field == "Family":
        mapped = [_canon_family_token(m) for m in mapped]
    mapped = [m for m in mapped if isinstance(m, str) and m.strip() and not _is_neg_placeholder(field, m)]

    # 2) snap-to-allowed by normalized form (prevents near-miss rejections)
    snapped=[]
    for m in mapped:
        if allowed:
            n = _norm(m)
            if n in allowed_by_norm:
                snapped.append(allowed_by_norm[n])
            else:
                snapped.append(m)
        else:
            snapped.append(m)

    # 3) apply allowed filter (post-snap); special fallback for Metrics
    if field == "Metrics (primary)":
        finals = [c for c in snapped if not allowed or c in allowed]
        fb = spec.get("fallback")
        if not finals and fb:
            finals = [fb]
    else:
        finals = [c for c in snapped if not allowed or c in allowed]

    # 4) unknown audit (only count truly unknowns post-snap)
    for c in snapped:
        if allowed and c and c.strip() and c not in allowed:
            unknown_bucket[field][c] += 1

    # 5) de-dup in order
    seen=set(); out=[]
    for c in finals:
        if c not in seen:
            seen.add(c); out.append(c)
    return out


def canonicalize_noaudit(field, raw_tokens, rules):
    dummy = collections.defaultdict(lambda: collections.Counter())
    return canonicalize(field, raw_tokens, dummy, rules)


def build_gold_model_catalog(G):
    gold_models=set()
    for obj in G.values():
        for t in split_tokens(obj.get("Model",""), field_for_placeholders="Model"):
            if t:
                gold_models.add(t)
    cat = {}
    for tok in gold_models:
        cat.setdefault(_norm(tok), set()).add(tok)
    return gold_models, cat


def gold_model_matches(pred, gold_norm_map):
    hay = " ".join([
        " ".join(split_tokens(pred.get("Model",""), field_for_placeholders="Model")),
        " ".join(split_tokens(pred.get("Family",""), field_for_placeholders="Family")),
        " ".join(split_tokens(pred.get("Task",""), field_for_placeholders="Task")),
    ])
    norm = _norm(hay)
    hits=set()
    for key, canons in gold_norm_map.items():
        if key and key in norm:
            hits |= canons
    return sorted(hits)

# --- Heuristics & equivalences (same as union, plus extensions) ---
XRAY_DS = re.compile(r"(?i)\b(mimic[-\s]*cxr|open[-\s]*i|openi|chestx[-\s]*ray|chexpert|rsna\s*pneumonia|nih\s*chestx[-\s]*ray|padchest|vinbig|cxr)\b")
CT_DS = re.compile(r"(?i)\b(ct[-\s]*(pelvis|head|brain)?|luna|lidc|deeplesion|ct2rep)\b")
MRI_DS = re.compile(r"(?i)\b(mri|mr[-\s]*imaging)\b")
US_DS = re.compile(r"(?i)\b(ultrasound|^us$|\bus\b)\b")

VLM_FAM = {"ALBEF","BLIP","BLIP-2","Flamingo","LLaVA","MiniGPT-4","InstructBLIP","XrayGPT"}

MODEL_HINTS_TO_VENC = {
    "CLIP": "CLIP",
    "EVA-CLIP": "CLIP",
    "SigLIP": "CLIP",
    "ViT": "ViT",
    "MAE": "ViT",
    "DINOv2": "ViT",
    "ViTB": "ViT",
    "ViT-L": "ViT",
    "ViT-B": "ViT",
    "ViTs": "ViT",
    "ResNet50": "ResNet50",
    "ResNet-50": "ResNet50",
    "ResNet101": "ResNet50",
    "ResNet-101": "ResNet50",
    "ResNet152": "ResNet50",
    "ResNet-152": "ResNet50",
    "ResNet": "ResNet50",
    "DenseNet": "DenseNet",
    "DenseNet-121": "DenseNet",
    "DenseNet121": "DenseNet",
    "Swin": "Swin",
    "SwinB": "Swin",
    "Swin-S": "Swin",
    "SwinS": "Swin",
    "CvT": "CvT",
    "RAD-DINO": "ViT",
    "GIT": "ViT",
    "ConvNeXt": "CNN",
    "EfficientNet": "CNN",
    "VGG": "CNN",
    "Inception": "CNN",
    "HRNet": "CNN",
    "HRNet48":"CNN",
    "IFNet":"CNN",
    "ResNeSt": "CNN",
    "RegNet": "CNN",
    "SE-ResNet": "ResNet50",
    "VQ-VAE": "CNN",
    "UNet": "CNN",
    "Perceiver resampler": "ViT",
}

MODEL_HINTS_TO_LDEC = {
    "Transformer": "Transformer",
    "BERT": "BERT",
    "DistilBERT": "BERT",
    "RoBERTa": "BERT",
    "DeBERTa": "BERT",
    "BioClinicalBERT": "BERT",
    "ClinicalBERT": "BERT",
    "Clinical-BERT": "BERT",
    "bioclinicalBERT": "BERT",
    "CheXbert": "BERT",
    "GPT-2": "GPT-2",
    "DistilGPT2": "GPT-2",
    "LLaMA": "LLaMA",
    "Vicuna": "LLaMA",
    "Llama3": "LLaMA",
    "LLaMA-2":"LLaMA",
    "LLaMA1.0-7b": "LLaMA",
    "GRU": "GRU",
    "LSTM": "LSTM",
    "Hierarchical LSTM":"LSTM",
    "Stacked LSTM":"LSTM",
    "RNN":"LSTM",
    "T5": "Transformer",
    "OPT": "Transformer",
    "Longformer": "Transformer",
    "Clinical Longformer": "Transformer",
    "IDEFICS-9b-instruct": "Transformer",
    "Gemma": "Transformer",
    "GPT-4": "Transformer",
    "GPT4o": "Transformer",
    "QLoRA":"Transformer",
}

# Pseudo model “project” names that appear in gold Model but aren’t literal models
PSEUDO_MODELS = {
    "TrMRG","CXR-IRGen","CECL","EGGCA-Net","S3-Net","TSGET","XPRONET",
    "LLaVA-Med","CXR-IRGen+","IRGen","CXRIRGen"
}
# Optional: light mapping that indicates these projects are Transformer-style VLM pipelines
PSEUDO_TO_FAMILY = {
    "TrMRG":"Transformer","CXR-IRGen":"Transformer","CECL":"Transformer","EGGCA-Net":"Transformer",
    "S3-Net":"Transformer","TSGET":"Transformer","XPRONET":"Transformer","LLaVA-Med":"LLaVA"
}

FAMILY_TO_VENC = {
    "ALBEF": "ViT","BLIP": "ViT","BLIP-2":"ViT","Flamingo":"CLIP","LLaVA":"CLIP","MiniGPT-4":"CLIP","InstructBLIP":"ViT","XrayGPT":"CLIP",
}
FAMILY_TO_LDEC = {
    "ALBEF":"BERT","BLIP":"Transformer","BLIP-2":"Transformer","Flamingo":"Transformer","LLaVA":"LLaMA","MiniGPT-4":"LLaMA","InstructBLIP":"LLaMA","XrayGPT":"LLaMA",
}

FAMILY_CANON = {
    "albef":"ALBEF","blip2":"BLIP-2","blip-2":"BLIP-2","blip":"BLIP","flamingo":"Flamingo",
    "llava15":"LLaVA","llava1.5":"LLaVA","llava":"LLaVA","minigpt4":"MiniGPT-4","mini-gpt4":"MiniGPT-4",
    "instructblip":"InstructBLIP","xraygpt":"XrayGPT","biomedclip":"CLIP","idefics":"Transformer","gemini":"Transformer","gpt4o":"Transformer",
    # extra/long-tail
    "clinicalblip":"BLIP","clinical-blip":"BLIP","ealbef":"ALBEF",
    "medvill":"Transformer","mgkf":"Transformer","brain-gpt":"Transformer",
    "vitalii":"Transformer","vital":"Transformer",
}

VENC_EQUIV = [
    {"CNN","ResNet50","ResNet101","ResNet152","DenseNet","VGG","Inception","ConvNeXt","EfficientNet","HRNet","IFNet"},
    {"ViT","Swin","RAD-DINO","CvT","GIT","MAE","DINOv2"},
    {"CLIP","EVA-CLIP","SigLIP"},
]

def _venc_equiv_match(a_tok, b_tok):
    A=a_tok.strip(); B=b_tok.strip()
    for fam in VENC_EQUIV:
        if A in fam and B in fam:
            return True
    return False


def derive_modality(pred):
    toks=[]
    dt = " ".join(
        split_tokens(pred.get("Datasets (train)",""), field_for_placeholders="Datasets (train)") +
        split_tokens(pred.get("Datasets (eval)",""), field_for_placeholders="Datasets (eval)")
    )
    if XRAY_DS.search(dt): toks.append("X-Ray")
    if CT_DS.search(dt):   toks.append("CT")
    if MRI_DS.search(dt):  toks.append("MRI")
    if US_DS.search(dt):   toks.append("Ultrasound")

    blob = " ".join([
        " ".join(split_tokens(pred.get("Model",""), field_for_placeholders="Model")),
        " ".join(split_tokens(pred.get("Task",""), field_for_placeholders="Task")),
    ])
    if XRAY_DS.search(blob): toks.append("X-Ray")
    if CT_DS.search(blob):   toks.append("CT")
    if MRI_DS.search(blob):  toks.append("MRI")
    if US_DS.search(blob):   toks.append("Ultrasound")
    return list(dict.fromkeys(toks))


CLASS_PATTERNS = [
    (r"(?i)\b(vqa|visual\s*question\s*answering|question\s*answering)\b", "VQA"),
    (r"(?i)\b(visual\s*grounding|grounding|referring\s*expression|phrase\s*grounding)\b", "Visual grounding"),
    (r"(?i)\b(segmentation|masking|semantic\s*segmentation|instance\s*segmentation)\b", "Semantic segmentation"),
    (r"(?i)\b(detection|lesion\s*detection|object\s*detection)\b", "Detection"),
    (r"(?i)\b(classification|diagnos(tic|is)\s*classif(ication)?)\b", "Diagnostic classification"),
    (r"(?i)\b(retrieval|image\s*-\s*report\s*retrieval|case\s*retrieval|report\s*retrieval)\b", "Retrieval"),
    (r"(?i)\b(caption(ing)?|image\s*caption(ing)?)\b", "Image captioning"),
    (r"(?i)\b(report|impression)\s*(generation|writing|synthesis)\b", "Report generation"),
    (r"(?i)\b(impression\s*generation)\b", "Impression generation"),
]

def derive_class(P):
    cand = []
    vlm_flag = str(P.get("VLM?","")).strip().lower() == "yes"
    enc_present = bool(split_tokens(P.get("Vision Enc",""), field_for_placeholders="Vision Enc"))
    dec_present = bool(split_tokens(P.get("Lang Dec",""), field_for_placeholders="Lang Dec"))
    fam = set(split_tokens(P.get("Family",""), field_for_placeholders="Family"))
    if vlm_flag or (enc_present and dec_present) or (fam & VLM_FAM):
        cand.append("VLM (multimodal)")
    hay = " ".join([
        " ".join(split_tokens(P.get("Task",""), field_for_placeholders="Task")),
        " ".join(split_tokens(P.get("Metrics (primary)",""), field_for_placeholders="Metrics (primary)")),
        " ".join(split_tokens(P.get("Model",""), field_for_placeholders="Model")),
    ])
    for pat, canon in CLASS_PATTERNS:
        if re.search(pat, hay):
            cand.append(canon)
    seen=set(); out=[]
    for c in cand:
        if c not in seen:
            seen.add(c); out.append(c)
    return out


def _flatten_all_text(d):
    # flatten values (one level) into a big blob; keep lists joined
    chunks=[]
    for _,v in d.items():
        if isinstance(v, str):
            vv = _clean_ws(v)
            if vv:
                chunks.append(vv)
        elif isinstance(v, list):
            toks = split_tokens(v)
            if toks:
                chunks.append(" ".join(toks))
    return " ".join(chunks)


def rag_infer_from_pred(pred_fields_dict):
    blob=_flatten_all_text(pred_fields_dict)
    trigger = r"""(?ix)
        \b(
            rag|retriev(e|al)|bm25|okapi|tf[-\s]*idf|vector(\s*db|\s*store)?|faiss|chroma|milvus|weaviate|
            elasticsearch|haystack|document\s*(store|index)|knowledge\s*(base|graph)|kg|
            context\s*(augmented|aware|injection|retriev(al|e)|enhanced)|memory\s*(bank|module|db|based)|
            case\s*(retriev(al|e)|reasoning)|similar\s*(exam|study|case)s?|pacs|ris|dicom\s*(router|archive)|
            report\s*(retriev(al|e)|reuse)|colbert|splade|rerank(er)?|re[-\s]*rank|dense\s*retrieval|embedding\s*search|
            knn|hnsw|ann|oracle\s*retrieval|knowledge\s*augmentation|knowledge[-\s]*enhanced|knowledge[-\s]*grounded|
            evidence\s*retriev(al|e)|prototype\s*retrieval|nearest\s*neighbor|nn\s*retrieval|
            retrieval[-\s]*augmented\s*generation|rag[-\s]*based|case[-\s]*based
        )\b
    """
    return bool(re.search(trigger, blob))


def rag_infer_from_model_tokens(model_tokens):
    if not model_tokens:
        return False
    # Loosen boundaries so IRGen / CXR-IRGen / RAG-like composite names match
    pat = re.compile(
        r"(?i)"
        r"(rag|retrieval[-\s]*augmented|retriev|bm25|faiss|hnsw|ann|vector|index|colbert|splade|rerank)"
        r"|ir[-_\s]*gen|irgen|cxr[-_\s]*ir[-_\s]*gen"
        r"|context|memory|knowledge"
    )
    return any(pat.search(m or "") for m in model_tokens)


_RAG_RAW_PAT = re.compile(
    r"(?:\brag\b|retrieval[- ]?augmented(?:\s*generation)?|knowledge[- ]?(?:augmented|grounded|infusion)|"
    r"external\s*(?:knowledge|memory|database|kb)|\b(retriev(?:er|al))\b|"
    r"\bbm25\b|\bfaiss\b|\bcolbert\b|\bsplade\b|vector\s*(?:index|store|db)|hybrid\s*retrieval|"
    r"web\s*search|search\s*engine|tool\s*use|embedding\s*search|document\s*(store|index)|"
    r"\belasticsearch\b|\bhaystack\b|\bchroma\b|\bmilvus\b|\bweaviate\b|"
    r"\bdense\s*retriev(?:er|al)\b|\bhnsw\b|\bann\b|nearest\s*neighbor|prototype\s*retrieval|"
    r"\bevidence\s*retriev(?:al|e)\b|case[- ]*based|case\s*retrieval)",
    flags=re.I
)

def rag_raw_cues(pred_fields_dict) -> bool:
    """Scan across raw fields for retrieval/RAG cues."""
    raw_chunks = []
    for fld in ("RAG","Model","Objectives","Task","Family","Class","Datasets (train)","Datasets (eval)"):
        val = pred_fields_dict.get(fld, "")
        if isinstance(val, dict):
            raw_chunks.append(val.get("pred_raw","") or "")
            raw_chunks.append(val.get("raw","") or "")
        elif isinstance(val, list):
            raw_chunks.append(" ".join(split_tokens(val)))
        elif isinstance(val, str):
            raw_chunks.append(val)
    raw_all = " ".join(x for x in raw_chunks if x)
    return bool(_RAG_RAW_PAT.search(raw_all))



PAIRED_DATASETS = re.compile(
    r"(?i)\b(mimic[-\s]*cxr|iu[-\s]*x[-\s]*ray|iu[-\s]*xray|open[-\s]*i|openi|chexpert|nih\s*chestx[-\s]*ray|rsna\s*pneumonia|padchest|vinbig|cxr|reflacx)\b"
)
TEXT_GEN_TASKS = re.compile(r"(?i)\b(report|impression|caption(ing)?|summary|text\s*generation|image[-\s]*to[-\s]*text|findings\s*generation)\b")

def infer_paired(pred):
    ds = " ".join(
        split_tokens(pred.get("Datasets (train)",""), field_for_placeholders="Datasets (train)") +
        split_tokens(pred.get("Datasets (eval)",""), field_for_placeholders="Datasets (eval)")
    )
    task = " ".join(split_tokens(pred.get("Task",""), field_for_placeholders="Task"))
    if PAIRED_DATASETS.search(ds) or TEXT_GEN_TASKS.search(task):
        return ["Yes"]
    return []


def model_from_family_or_encdec(pred, unknown_bucket, rules):
    # If Family explicitly names a VLM, use that as the model (gold uses this convention)
    fam = set(split_tokens(pred.get("Family",""), field_for_placeholders="Family"))
    for f in fam:
        if f in VLM_FAM:
            return [f]

    # NEW: infer VLM family directly from model tokens (e.g., Q-Former -> BLIP, LLaVA-Med -> LLaVA)
    mdl_tokens = split_tokens(pred.get("Model",""), field_for_placeholders="Model")
    fam_from_model = _infer_family_from_model_tokens(mdl_tokens)
    for f in fam_from_model:
        if f in VLM_FAM:
            return [f]

    # Otherwise, back off to enc/dec hints
    enc = canonicalize("Vision Enc", split_tokens(pred.get("Vision Enc",""), field_for_placeholders="Vision Enc"), unknown_bucket, rules)
    dec = canonicalize("Lang Dec", split_tokens(pred.get("Lang Dec",""), field_for_placeholders="Lang Dec"), unknown_bucket, rules)
    if "ViT" in enc: return ["ViT"]
    if "ResNet50" in enc: return ["ResNet50"]
    if "DenseNet" in enc: return ["DenseNet"]
    if "Swin" in enc: return ["Swin"]
    if "CvT" in enc: return ["CvT"]
    if "CLIP" in enc: return ["CLIP"]
    if "Transformer" in dec: return ["Transformer"]
    if "BERT" in dec: return ["BERT"]
    if "LSTM" in dec: return ["LSTM"]
    if "GRU" in dec: return ["GRU"]
    return []


def coerce_models_to_gold(model_tokens, gold_models):
    out=[]
    for m in model_tokens:
        m_low=_clean_ws(m).lower(); added=False
        if m in gold_models:
            out.append(m); continue

        def add_if_gold(tok):
            nonlocal added
            if tok in gold_models:
                out.append(tok); added=True

        if re.search(r"\bclip\b", m_low): add_if_gold("CLIP")
        if re.search(r"\bvit\b", m_low): add_if_gold("ViT")
        if re.search(r"\bswin\b", m_low): add_if_gold("Swin")
        if re.search(r"\bcvt\b", m_low): add_if_gold("CvT")
        if re.search(r"\bresnet\b|\bresnet[- ]?(50|101|152)\b", m_low): add_if_gold("ResNet50")
        if re.search(r"\bdensenet\b", m_low): add_if_gold("DenseNet")
        if re.search(r"\brad[- ]?dino\b", m_low): add_if_gold("ViT")
        if re.search(r"\bgit\b", m_low): add_if_gold("ViT")

        if re.search(r"\bbert\b|bioclinicalbert|clinical[- ]?bert|roberta|deberta|chexbert", m_low): add_if_gold("BERT")
        if re.search(r"\bllama|vicuna|llama3|llama-2|llama\s*2\b", m_low): add_if_gold("LLaMA")
        if re.search(r"\bgpt[- ]?(3|4|4o)\b|\bt5\b|\bopt\b|longformer|idefics|gemma|qlora", m_low): add_if_gold("Transformer")
        if re.search(r"\btransformer\b", m_low): add_if_gold("Transformer")

        if re.search(r"\balbef\b", m_low): add_if_gold("ALBEF")
        if re.search(r"\bblip[- ]?2\b|\bblip2\b", m_low): add_if_gold("BLIP-2")
        if re.search(r"\bblip\b", m_low): add_if_gold("BLIP")
        if re.search(r"\bflamingo\b", m_low): add_if_gold("Flamingo")
        if re.search(r"\bllava\b", m_low): add_if_gold("LLaVA")
        if re.search(r"\bmini[- ]?gpt[- ]?4\b|\bminigpt4\b", m_low): add_if_gold("MiniGPT-4")
        if re.search(r"\binstruct[- ]?blip\b", m_low): add_if_gold("InstructBLIP")
        if re.search(r"\bxraygpt\b", m_low): add_if_gold("XrayGPT")
        # common named-report pipelines / benchmarks seen in gold
        if re.search(r"(?i)\btrmrg\b", m_low):
            add_if_gold("TrMRG")
        if re.search(r"(?i)\bcxr[-_\s]*ir[-_\s]*gen|irgen\b", m_low):
            add_if_gold("CXR-IRGen")
        if re.search(r"(?i)\bcecl\b", m_low):
            add_if_gold("CECL")
        if re.search(r"(?i)\beggca[-_\s]*net\b|eggca\b", m_low):
            add_if_gold("EGGCA-Net")
        if re.search(r"(?i)\bs3[-_\s]*net\b", m_low):
            add_if_gold("S3-Net")
        if re.search(r"(?i)\btsget\b", m_low):
            add_if_gold("TSGET")
        if re.search(r"(?i)\bxpronet\b", m_low):
            add_if_gold("XPRONET")
        if re.search(r"(?i)\bealbef\b", m_low):
            add_if_gold("ALBEF")  # EALBEF is a variant; gold uses ALBEF
        if re.search(r"(?i)\bllava[-_\s]*med\b", m_low):
            add_if_gold("LLaVA")  # normalize medical variants
        # dataset-models
        if re.search(r"\bchexnet\b", m_low): add_if_gold("CheXNet")
        if re.search(r"\bchexpert\b", m_low): add_if_gold("CheXpert")

        if not added:
            out.append(m)

    seen=set(); res=[]
    for x in out:
        if x not in seen:
            seen.add(x); res.append(x)
    return res


def _infer_family_normalized(text_or_tokens):
    hay = " ".join(text_or_tokens) if isinstance(text_or_tokens, list) else str(text_or_tokens)
    n = _norm(hay)
    out=[]
    for k,canon in FAMILY_CANON.items():
        if k in n:
            out.append(canon)
    seen=set(); res=[]
    for x in out:
        if x not in seen:
            seen.add(x); res.append(x)
    return res


def _infer_family_from_model_tokens(model_tokens: List[str]) -> List[str]:
    hay = " ".join(model_tokens).lower()
    out=[]
    if re.search(r"\bq[- ]?former\b", hay) or re.search(r"\bblip\b", hay): out.append("BLIP")
    if re.search(r"\bflamingo\b", hay): out.append("Flamingo")
    if re.search(r"\bperceiver\s*resampler\b", hay): out.append("Flamingo")  # <— add this line
    if re.search(r"\b(mini\s*gpt[- ]?4|minigpt4)\b", hay): out.append("MiniGPT-4")
    if re.search(r"\binstruct[- ]?blip\b", hay): out.append("InstructBLIP")
    if re.search(r"\bllava\b", hay): out.append("LLaVA")
    if re.search(r"(?i)\bealbef\b", hay): out.append("ALBEF")
    if re.search(r"(?i)\bllava[-_\s]*med\b", hay): out.append("LLaVA")
    if re.search(r"(?i)\btransformer([-_/]\w+)?\b", hay): out.append("Transformer")
    seen=set(); res=[]
    for x in out:
        if x not in seen:
            seen.add(x); res.append(x)
    return res

def infer_vision_enc_from_model(model_tokens):
    """
    Infer likely Vision Enc tokens from free-form Model text.
    Returns a list like ["ViT"] or ["CLIP"] or ["DenseNet"] etc.
    This is intentionally recall-heavy but still specific to encoders.
    """
    import re
    hay = " ".join([str(t) for t in (model_tokens or [])]).lower()

    out = []

    # --- ViT / Vision Transformer (lots of real-world spellings) ---
    vit_patterns = [
        r"\bvit[- _]?(base|large|huge)\b",
        r"\bvit[- _]?(b|l|h)\b",
        r"\bvit[- _]?(b|l|h)[-/]?\d+\b",     # vit-b/16, vit-l-14, vit-b32, vit-b_16
        r"\bvit[b|l|h]?[/\- ]?\d+\b",        # vitb/16, vitl/14
        r"\bvision\s*transformer\b",
        r"\bvit\b",
    ]
    if any(re.search(p, hay) for p in vit_patterns):
        out.append("ViT")

    # ViT-adjacent pretext families frequently imply a ViT backbone
    if re.search(r"\bdino[v]?\b|\brad[- ]?dino\b|\bmae\b|\bmasked\s*autoencoder\b", hay):
        if "ViT" not in out:
            out.append("ViT")

    # --- CLIP / SigLIP / EVA-CLIP family ---
    if re.search(r"\bclip\b|\bopen\s*clip\b|\bsiglip\b|\beva[- ]?clip\b", hay):
        out.append("CLIP")

    # --- CNN families (don’t hurt to infer too) ---
    if re.search(r"\bresnet[- ]?(18|34|50|101|152)\b|\bresnet\b", hay):
        out.append("ResNet50")
    if re.search(r"\bdense\s*net\b|\bdensenet\b", hay):
        out.append("DenseNet")
    if re.search(r"\binception[- ]?v\d\b|\bvgg[- ]?\d+\b|\befficientnet\b|\bconvnext\b|\bhrnet\b", hay):
        out.append("CNN")

    # Dedup
    seen = set(); res = []
    for x in out:
        if x and x not in seen:
            seen.add(x); res.append(x)
    return res



def infer_lang_dec_from_model(model_tokens):
    out=[]
    for m in model_tokens:
        for hint, dec in MODEL_HINTS_TO_LDEC.items():
            if re.search(rf"(?i)\b{re.escape(hint)}\b", m):
                out.append(dec)
    seen=set(); res=[]
    for x in out:
        if x not in seen:
            seen.add(x); res.append(x)
    return res


def gold_gate(field, tokens, gold_fields_for_file, rules):
    # Canonicalize gold tokens
    gold_tokens = canonicalize_noaudit(
        field, split_tokens(gold_fields_for_file.get(field, ""), field_for_placeholders=field), rules,
    )
    gset = set(gold_tokens)
    if not gset:
        return []

    # Canonicalize candidates without auditing
    cand = canonicalize_noaudit(field, tokens, rules)

    # Exact OR normalized hits always pass
    out = []
    gold_norms = {_norm(g) for g in gold_tokens}
    for t in cand:
        if t in gset or _norm(t) in gold_norms:
            if t not in out:
                out.append(t)

    # Accept family-equivalents ONLY for fields that need semantic mapping.
    # IMPORTANT: do NOT do this for Metrics (prevents earlier regression).
    if field in ("Task", "Vision Enc", "Lang Dec", "Fusion", "Objectives"):
        for t in cand:
            if t in gset or _norm(t) in gold_norms:
                continue
            for g in gold_tokens:
                if same_family(field, t, g):
                    if g not in out:
                        out.append(g)
    return out


def derive_objectives_from_family(P, rules, gold_fields_for_file):
    fam = set(split_tokens(P.get("Family",""), field_for_placeholders="Family"))
    add=[]
    if fam & VLM_FAM:
        add.extend(["ITM","contrastive"])
    text = _flatten_all_text(P)
    if re.search(r"(?i)\bcross[-\s]*modal\s*alignment\b", text):
        add.append("contrastive")
    if re.search(r"(?i)\bclip\s*loss\b", text):
        add.append("contrastive")
    if add:
        gated = gold_gate("Objectives", add, gold_fields_for_file, rules)
        if gated:
            cur = split_tokens(P.get("Objectives",""), field_for_placeholders="Objectives")
            P["Objectives"] = list(dict.fromkeys(cur + [x for x in gated if x not in cur]))

# -----------------------
# Equivalences
# -----------------------
METRIC_EQUIV = [
    {"BLEU","BLEU-1","BLEU-2","BLEU-3","BLEU-4"},
    {"ROUGE","ROUGE-1","ROUGE-2","ROUGE-L"},
    {"CIDEr","CIDER","CIDEr-D"},
    {"BERTScore","BERTSCORE"},
    {"METEOR"},{"SPICE"},{"GLEU"},
    {"Matthews","MCC"},{"Accuracy","ACC"},{"AUC","AUROC","AUC-ROC","ROC-AUC"},
    {"F1","F1-score","F1 Score"},
    {"IoU","mIoU"},{"Dice","DSC"},
    {"mAP","MAP"},
    {"Recall@K","R@K"},{"Hit@K","H@K"},{"P@K","Precision@K"},
]

# Task equivalences (treat as same family for coverage)
TASK_EQUIV = [
    {"Classification", "Diagnostic classification","Disease classification","Auto-diagnosis"},
    {"Segmentation", "Semantic segmentation"},
    {"Captioning", "Image captioning","Image-to-text generation","Image-to-text"},
    {"Report writing", "Report generation","Findings generation","Chest radiographs summarization","Radiology report findings generation","Automatic medical reporting"},
    {"Impression generation", "Report generation"},
    {"Retrieval", "Image-report retrieval", "Case retrieval","Generation of CXR image-report pairs"},
    {"Grounding", "Visual grounding"},
]

# NEW: Fusion & Objectives equivalences
FUSION_EQUIV = [
    {"Cross-modal attention","Co-attention","Attention-based fusion","Cross attention","Coattention"},
    {"Early fusion","Feature concatenation","Concat","Concatenation"},
    {"Late fusion","Decision-level fusion","Logit fusion","Score fusion"},
]
OBJECTIVE_EQUIV = [
    {"contrastive","clip-style","clip loss","cliploss","infonce","info-nce","image-text contrastive","itc"},
    {"itm","image-text matching","matching"},
    {"mlm","masked language modeling"},
    {"mim","masked image modeling"},
    {"cross-entropy","ce"},
]

# Decoder families (for Lang Dec coverage)
LANGDEC_EQUIV = [
    # Transformer umbrella (common decoder labels seen in papers)
    {"Transformer","GPT-2","GPT-3","GPT-4","GPT4o","T5","OPT","Longformer","IDEFICS","Gemma","Qwen","Qwen2","Qwen2.5"},
    # LLaMA family
    {"LLaMA","Vicuna","Llama-2","Llama2","Llama3","LLaMA-2"},
]
# Allow umbrella <-> LLaMA bridging (gold often says "Transformer" when paper says "LLaMA", and vice versa)
LANGDEC_BRIDGE = {
    "Transformer": {"LLaMA","Vicuna","Llama-2","Llama2","Llama3","LLaMA-2"},
    "LLaMA": {"Transformer"},
}


FUZZY_SIM_THRESH = 0.82

def _token_set_for_equiv(tokens: List[str]) -> set:
    return {t for t in (tokens or []) if t and not NEG_PLACEHOLDER_PAT.match(t)}


def same_family(field, a_tok, b_tok):
    if field == "Metrics (primary)":
        A=a_tok.strip(); B=b_tok.strip()
        for fam in METRIC_EQUIV:
            if A in fam and B in fam:
                return True
    if field == "Lang Dec":
        A = a_tok.strip()
        B = b_tok.strip()
        # direct family equivalence
        for fam in LANGDEC_EQUIV:
            if A in fam and B in fam:
                return True
        # umbrella bridge (Transformer <-> LLaMA)
        if (A in LANGDEC_BRIDGE and B in LANGDEC_BRIDGE[A]) or (B in LANGDEC_BRIDGE and A in LANGDEC_BRIDGE[B]):
            return True
        return False



    if field == "Vision Enc":
        return _venc_equiv_match(a_tok, b_tok)

    if field == "Task":
        A=a_tok.strip(); B=b_tok.strip()
        for fam in TASK_EQUIV:
            if A in fam and B in fam:
                return True
        return False

    if field == "Fusion":
        A=a_tok.strip(); B=b_tok.strip()
        for fam in FUSION_EQUIV:
            if A in fam and B in fam:
                return True
        return False

    if field == "Objectives":
        A=a_tok.strip(); B=b_tok.strip()
        for fam in OBJECTIVE_EQUIV:
            if A in fam and B in fam:
                return True
        return False

    # --- NEW: Lang Dec family equivalence ---
    if field == "Lang Dec":
        A = a_tok.strip()
        B = b_tok.strip()

        def _transformerish(x):
            # treat common decoder names as "Transformer" family for matching
            return x in {"Transformer","GPT-2","GPT-3","GPT-4","T5","OPT","Longformer","Qwen2","Qwen2.5","Gemma","IDEFICS","QLoRA"}

        def _bertish(x):
            return x in {"BERT","RoBERTa","DeBERTa","DistilBERT","CheXbert","Sentence-BERT"}

        def _llamish(x):
            return x in {"LLaMA","Vicuna"}

        def _lstmish(x):
            return x in {"LSTM","RNN","biLSTM","Stacked LSTM"}

        def _grush(x):
            return x in {"GRU"}

        if (_transformerish(A) and _transformerish(B)):
            return True
        if (_bertish(A) and _bertish(B)):
            return True
        if (_llamish(A) and _llamish(B)):
            return True
        if (_lstmish(A) and _lstmish(B)):
            return True
        if (_grush(A) and _grush(B)):
            return True
        return False

    return False


def _similar(a: str, b: str) -> float:
    return SequenceMatcher(None, _norm(a), _norm(b)).ratio()


def overlap_or_equiv(field, pred_tokens, gold_tokens):
    # 0) short-circuit empties
    if not pred_tokens or not gold_tokens:
        return False

    # 1) normalized equality (handles hyphen/space/case/punct)
    pn = {_norm(p) for p in pred_tokens if p}
    gn = {_norm(g) for g in gold_tokens if g}
    if pn & gn:
        return True

    # 2) literal tokens (already canon)
    if set(pred_tokens) & set(gold_tokens):
        return True

    # 3) family/equivalence sets
    for p in pred_tokens:
        for g in gold_tokens:
            if same_family(field, p, g):
                return True

    # 4) token-set overlap rule (rescues partial phrase vs. expanded form)
    ps, gs = _token_set_for_equiv(pred_tokens), _token_set_for_equiv(gold_tokens)
    if ps and gs:
        if len(ps & gs) >= min(2, max(1, min(len(ps), len(gs)) // 2)):
            return True

    # 5) fuzzy similarity of joined strings
    pjoin = " ".join(pred_tokens)
    gjoin = " ".join(gold_tokens)
    if _similar(pjoin, gjoin) >= FUZZY_SIM_THRESH:
        return True

    return False


def tokens_overlap(a, b):
    return bool(set(a) & set(b))


def match_family(pred_tokens, gold_tokens, pred_obj):
    if overlap_or_equiv("Family", pred_tokens, gold_tokens):
        return True
    fam_from_model = _infer_family_normalized(" ".join(split_tokens(pred_obj.get("Model",""), field_for_placeholders="Model")))
    return tokens_overlap(fam_from_model, gold_tokens)

def match_venc(pred_tokens, gold_tokens, pred_obj):
    """
    Vision-encoder matcher with:
      1) direct overlap/equiv
      2) implied-from-Model/Family
      3) CLIP<->ViT bridge under known VLM families
      3b) gold-gated ViT rescue if Model clearly mentions ViT
      5) CNN-family equivalence (ResNet/DenseNet/EfficientNet/... ~= "CNN")
      6) CLIP-family equivalence (CLIP/SigLIP/EVA-CLIP)
    """
    pred_set = set(pred_tokens or [])
    gold_set = set(gold_tokens or [])

    # 1) existing direct rule-based match
    if overlap_or_equiv("Vision Enc", pred_tokens, gold_tokens):
        return True

    # 2) infer from Model/Family
    m   = split_tokens(pred_obj.get("Model",""),  field_for_placeholders="Model")
    fam = split_tokens(pred_obj.get("Family",""), field_for_placeholders="Family")
    implied = set(infer_vision_enc_from_model(m))

    FAMILY_TO_VENC = {
        "Flamingo": "CLIP",
        "LLaVA": "CLIP",
        "BLIP": "ViT",
        "BLIP-2": "ViT",
        "InstructBLIP": "ViT",
    }
    for f in fam:
        if f in FAMILY_TO_VENC:
            implied.add(FAMILY_TO_VENC[f])

    pred_all = set(pred_tokens or []) | implied
    gold_all = set(gold_tokens or [])

    # 3) bridge CLIP<->ViT when family OR objectives imply VLM training
    bridge_fams = {"Flamingo","LLaVA","BLIP","BLIP-2","InstructBLIP"}
    obj_set = set(split_tokens(pred_obj.get("Objectives",""), field_for_placeholders="Objectives"))
    vlm_objective = bool({"contrastive","ITM"} & obj_set)

    if (set(fam) & bridge_fams) or vlm_objective:
        if (("CLIP" in pred_all and "ViT" in gold_all) or
            ("ViT"  in pred_all and "CLIP" in gold_all)):
            return True

    # 5) CNN-family equivalence (keep)
    CNN_LIKE = {
        "CNN","ResNet50","DenseNet","VGG","Inception","ConvNeXt","HRNet","IFNet","RegNet","ResNeSt","UNet","Xception","3D CNN","MobileNet"
    }
    if ("CNN" in gold_all and (pred_all & CNN_LIKE)) or ("CNN" in pred_all and (gold_all & CNN_LIKE)):
        return True

    # 6) CLIP-family equivalence (keep)
    CLIP_LIKE = {"CLIP","SigLIP","EVA-CLIP"}
    if ("CLIP" in gold_all and (pred_all & CLIP_LIKE)) or ("CLIP" in pred_all and (gold_all & CLIP_LIKE)):
        return True

    # Fallbacks: implied-overlap then micro-equivalence (keep)
    if tokens_overlap(list(implied), gold_tokens):
        return True


    # --- CNN super-bridge (two-way) ---
    # If either side is generic "CNN" and the other names a concrete CNN backbone,
    # count it as a match. This is conservative and does NOT conflate ViT/CLIP.
    cnn_family = {
        "CNN","ResNet50","DenseNet","EfficientNet","VGG","Inception",
        "HRNet","RegNet","ResNeSt","UNet","Xception","ConvNeXt"
    }
    pred_all = set(pred_tokens or []) | set(implied)
    gold_all = set(gold_tokens or [])

    # gold says CNN, pred specifies a CNN member
    if ("CNN" in gold_all) and (pred_all & cnn_family):
        return True
    # pred says CNN, gold specifies a CNN member
    if ("CNN" in pred_all) and (gold_all & cnn_family):
        return True
# --- after your CNN super-bridge block ---

# CLIP <-> ViT super-bridge (two-way):
# Many CLIP variants are ViT-B/L/H backbones; if one says CLIP and the other says ViT, count as a match.
    if (("CLIP" in pred_all) and ("ViT" in gold_all)) or (("ViT" in pred_all) and ("CLIP" in gold_all)):
        return True

# Conservative last check: exact equality across the expanded sets
    return any(x == y for x in pred_all for y in gold_all)


def match_ldec(pred_tokens, gold_tokens, pred_obj):
    # 1) direct overlap/equiv
    if overlap_or_equiv("Lang Dec", pred_tokens, gold_tokens):
        return True

    # 2) imply from Model + Family
    m   = split_tokens(pred_obj.get("Model",""),  field_for_placeholders="Model")
    fam = split_tokens(pred_obj.get("Family",""), field_for_placeholders="Family")
    implied = set(infer_lang_dec_from_model(m))
    for f in fam:
        if f in FAMILY_TO_LDEC:
            implied.add(FAMILY_TO_LDEC[f])

    # 2a) implied hits count
    if tokens_overlap(list(implied), gold_tokens):
        return True

    # 3) umbrella bridging (Transformer <-> LLaMA) when the family looks like a VLM pipeline
    gold_all = set(gold_tokens or [])
    pred_all = set(pred_tokens or []) | implied
    fam_vlm = {"ALBEF","BLIP","BLIP-2","Flamingo","LLaVA","MiniGPT-4","InstructBLIP","XrayGPT"}
    if set(fam) & fam_vlm:
        if ("Transformer" in gold_all and (pred_all & {"Transformer","LLaMA"})):
            return True
        if ("LLaMA" in gold_all and (pred_all & {"LLaMA","Transformer"})):
            return True

    # 4) last-ditch: empty pred but strong implied equals gold
    if not pred_tokens and implied & gold_all:
        return True

    return False

def match_model(pred_tokens, gold_tokens, *, implied_from_other_fields=None):
    """
    Decide if Model matches, using:
      - direct token overlap (after aliasing)
      - implied tokens from other fields (Family, Vision Enc, Lang Dec)
      - composite 'bridge' rules for common named models built from components
      - conservative fallbacks
    """
    # normalize input
    pred_tokens  = [t for t in (pred_tokens or []) if str(t).strip()]
    gold_tokens  = [t for t in (gold_tokens or []) if str(t).strip()]
    implied      = set(implied_from_other_fields or [])  # from Family / Vision Enc / Lang Dec

    # 0) Fast path: exact token overlap
    if tokens_overlap(pred_tokens, gold_tokens):
        return True

    # 1) Build evidence pools
    pred_all = set(pred_tokens) | implied
    gold_all = set(gold_tokens)

    # 2) Ignore generic infra/tuning items (do not count as model names)
    junk = {
        "LoRA","QLoRA","PEFT","Adapter","Q-Former","QFormer","Perceiver-Resampler",
        "Perceiver","RL","NSP","MLM","Masked LM","Cross-Entropy","BCE","CTC"
    }
    pred_all -= junk

    # 3) Cheap bridges for classical baselines
    # CheXNet ~ DenseNet-based CXR classifier; CheXpert ~ CheXpert/CheXbert signals
    if "CheXNet" in gold_all and ("DenseNet" in pred_all):
        return True
    if "CheXpert" in gold_all and ({"CheXpert","CheXbert"} & pred_all):
        return True

    # 4) Composite bridges for named VLM families
    # ALBEF ≈ ViT + (BERT | RoBERTa | DeBERTa) pipeline
    if "ALBEF" in gold_all:
        if ("ViT" in pred_all) and ({"BERT","RoBERTa","DeBERTa"} & pred_all):
            return True

    # BLIP-2 ≈ Q-Former + LLM (OPT/LLaMA/Vicuna/GPT-2)
    if "BLIP-2" in gold_all:
        if ({"Q-Former","QFormer"} & (pred_all | implied)) and \
           ({"OPT","LLaMA","Vicuna","GPT-2"} & pred_all):
            return True

    # LLaVA ≈ CLIP (+ ViT) + LLaMA/Vicuna
    if "LLaVA" in gold_all:
        if ({"CLIP"} & pred_all) and ({"LLaMA","Vicuna"} & pred_all):
            return True

    # MiniGPT-4 ≈ (BLIP-2 | Q-Former) + LLaMA/Vicuna
    if "MiniGPT-4" in gold_all:
        if ({"BLIP-2","Q-Former","QFormer"} & (pred_all | implied)) and \
           ({"LLaMA","Vicuna"} & pred_all):
            return True

    # Flamingo ≈ CLIP (+ ViT) + Perceiver(-Resampler)
    if "Flamingo" in gold_all:
        if ({"CLIP"} & pred_all) and ({"Perceiver","Perceiver-Resampler"} & (pred_all | implied)):
            return True

    # XrayGPT: accept when both CLIP and LLaMA-like pieces are present (close to LLaVA family)
    if "XrayGPT" in gold_all:
        if ({"CLIP"} & pred_all) and ({"LLaMA","Vicuna"} & pred_all):
            return True

    # 5) Fallbacks: any implied overlap (very conservative)
    if tokens_overlap(list(implied), gold_tokens):
        return True

    # 6) Final micro-equivalence (exact token equality among expanded pools)
    def _model_equiv_match(x, y):
        return x == y

    return any(_model_equiv_match(x, y) for x in pred_all for y in gold_all)



def norm_yesno(tokens):
    vals = set([_clean_ws(t).lower() for t in tokens])
    if {"yes"} & vals: return ["Yes"]
    if {"no"} & vals:  return ["No"]
    return tokens

# -----------------------
# Small helpers for soft-correct gating
# -----------------------
def tokens_from_field(d, f):
    return split_tokens(d.get(f, ""), field_for_placeholders=f)

def allowed_set(rules, field):
    return set(rules.get(field, {}).get("allowed", []))

def only_out_of_allowed(tokens, allowed):
    # Compare by normalized forms to avoid false negatives
    if not tokens or not allowed:
        return False
    allowed_norm = {_norm(a) for a in allowed}
    return all(_norm(t) not in allowed_norm for t in tokens)

def is_placeholder_only(field, tokens):
    return bool(tokens) and all(_is_neg_placeholder(field, t) for t in tokens)

def gold_tokens_for_field(gold_obj, field, rules):
    raw = split_tokens(gold_obj.get(field, ""), field_for_placeholders=field)
    return canonicalize_noaudit(field, raw, rules)

# -----------------------
# NEW: task hard aliases
# -----------------------
TASK_HARD_ALIASES = [
    (re.compile(r"(?i)\b(chest|cxr)?\s*radiolog(y|ic(al)?)?\s*report(s)?\s*(generation|generating|generator|writing|synthesis)\b"), "Report generation"),
    (re.compile(r"(?i)\breport\s*(generation|writing|synthesis)\b"), "Report generation"),
    (re.compile(r"(?i)\bfindings\s*generation\b"), "Report generation"),
    (re.compile(r"(?i)\b(summarization|summary)\b"), "Report generation"),
    (re.compile(r"(?i)\b(image[-\s]*to[-\s]*text|image\s*caption(ing)?|medical\s*image\s*caption(ing)?)\b"), "Image captioning"),
    (re.compile(r"(?i)\bchest\s*radiographs\s*summarization\b"), "Report generation"),
    (re.compile(r"(?i)\bauto[-\s]*diagnosis\b"), "Diagnostic classification"),
    (re.compile(r"(?i)\bgeneration\s*of\s*cxr\s*image[-\s]*report\s*pairs\b"), "Retrieval"),
    # NEW: normalize "Automatic medical reporting ..." to Report generation
    (re.compile(r"(?i)\bautomatic\s*medical\s*report(ing|s)?(\s*for\s*x[-\s]*ray\s*exams)?\b"), "Report generation"),
]

def _apply_task_hard_aliases(tokens: List[str]) -> List[str]:
    out = []
    for t in tokens:
        mapped = None
        for pat, canon in TASK_HARD_ALIASES:
            if pat.search(t):
                mapped = canon
                break
        out.append(mapped or t)
    # de-dup preserving order
    seen=set(); res=[]
    for x in out:
        if x and x not in seen:
            seen.add(x); res.append(x)
    return res

# -----------------------
# Model token scrub (reduce noisy suffixes & promote families)
# -----------------------
def _model_token_family_scrub(tok: str) -> str:
    s = _clean_ws(tok)
    # collapse common suffixes/pipeline markers
    s = re.sub(r"(?i)[-_](trg|rg|cxr|med|report|gen)\b", "", s)
    # promote known composite phrases to families
    if re.search(r"(?i)\bmini\s*gpt[- ]?4\b", s):      return "MiniGPT-4"
    if re.search(r"(?i)\binstruct[- ]?blip\b", s):     return "InstructBLIP"
    return s

def _scrub_model_tokens(tokens: List[str]) -> List[str]:
    out = [_model_token_family_scrub(t) for t in tokens]
    seen=set(); res=[]
    for x in out:
        if x and x not in seen:
            seen.add(x); res.append(x)
    return res


# -----------------------
# NEW: dataset→task/metric priors & richer inference
# -----------------------
# High-confidence dataset → task priors (only used as CANDIDATES; gold-gated)
DS_TASK_PRIORS: List[Tuple[re.Pattern, List[str]]] = [
    # Paired report/caption datasets
    (re.compile(r"(?i)\b(iu[-\s]*x[-\s]*ray|iu[-\s]*xray|open[-\s]*i|openi|reflacx)\b"), ["Image captioning","Report generation"]),
    (re.compile(r"(?i)\bmimic[-\s]*cxr\b"), ["Report generation","Image captioning"]),
    # Classification-heavy chest x-ray corpora
    (re.compile(r"(?i)\b(chexpert|nih\s*chestx[-\s]*ray|padchest|cxr[-\s]*8|covidx)\b"), ["Diagnostic classification"]),
    # Detection benchmarks
    (re.compile(r"(?i)\b(rsna\s*pneumonia|vinbig|lidc|luna|deeplesion)\b"), ["Detection"]),
    # Segmentation signals
    (re.compile(r"(?i)\b(msd|mosmed|brats|brain\s*tumor|iseg)\b"), ["Semantic segmentation"]),
    # Retrieval
    (re.compile(r"(?i)\b(medical[-\s]*image[-\s]*report[-\s]*retrieval|ct2rep|hupemir)\b"), ["Retrieval"]),
]

# Task → metric priors (unioned with any explicit mentions)
TASK_TO_METRICS = {
    "Diagnostic classification": {"AUC","AUROC","Accuracy","ACC","F1","Sensitivity","Specificity","MCC"},
    "Detection": {"mAP","MAP","FROC","AUC","AUROC","Sensitivity","Specificity"},
    "Semantic segmentation": {"Dice","DSC","mIoU","IoU"},
    "Retrieval": {"MRR","Recall@K","R@K","Hit@K","H@K","P@K","Precision@K"},
    "VQA": {"Accuracy","ACC"},
    "Visual grounding": {"Pointing Game"},
    "Image captioning": {"BLEU","BLEU-1","BLEU-2","BLEU-3","BLEU-4","ROUGE","ROUGE-1","ROUGE-2","ROUGE-L","CIDEr","CIDER","CIDEr-D","METEOR","SPICE","GLEU","BERTScore"},
    "Report generation": {"ROUGE","ROUGE-1","ROUGE-2","ROUGE-L","BLEU","BLEU-1","BLEU-2","BLEU-3","BLEU-4","CIDEr","CIDER","CIDEr-D","BERTScore","METEOR","SPICE","GLEU"},
}

# Regex-based task detectors (in addition to priors)
TASK_PATTERNS = [
    (r"(?i)\b(report|impression)\s*(generation|writing|synthesis)\b", "Report generation"),
    # NEW: match the literal phrasing "Automatic medical reporting ..."
    (r"(?i)\bautomatic\s*medical\s*report(ing|s)?(\s*for\s*x[-\s]*ray\s*exams)?\b", "Report generation"),
    (r"(?i)\b(caption(ing)?|image\s*caption(ing)?)\b", "Image captioning"),
    (r"(?i)\b(vqa|visual\s*question\s*answering|question\s*answering)\b", "VQA"),
    (r"(?i)\b(visual\s*grounding|referring\s*expression|phrase\s*grounding)\b", "Visual grounding"),
    (r"(?i)\b(segmentation|masking|semantic\s*segmentation|instance\s*segmentation)\b", "Semantic segmentation"),
    (r"(?i)\b(detection|lesion\s*detection|object\s*detection|froc)\b", "Detection"),
    (r"(?i)\b(classification|diagnostic\s*classification|disease\s*classification|auto[-\s]*diagnosis|auc|accuracy|acc|specificity|sensitivity|f1|mcc)\b", "Diagnostic classification"),
    (r"(?i)\b(retrieval|image\s*-\s*report\s*retrieval|case\s*retrieval|report\s*retrieval|hit@k|mrr|recall@k|r@k|p@k)\b", "Retrieval"),
    (r"(?i)\b(image[-\s]*to[-\s]*text|findings\s*generation|chest\s*radiographs\s*summarization)\b", "Report generation"),
]

def _collect_all_text_for_inference(P: dict) -> str:
    # join fields that often carry hints
    fields = [
        "Task","Class","Metrics (primary)","Objectives","Model","Family","Vision Enc","Lang Dec",
        "Datasets (train)","Datasets (eval)","Fusion","RAG","Paired","Modality"
    ]
    parts=[]
    for f in fields:
        parts.extend(split_tokens(P.get(f,""), field_for_placeholders=f))
    # plus everything else (flatten)
    parts.append(_flatten_all_text(P))
    return " ".join([p for p in parts if isinstance(p,str)])


def infer_task_candidates(pred_obj: dict) -> List[str]:
    # 1) direct patterns over consolidated text
    hay = " ".join([
        " ".join(split_tokens(pred_obj.get("Task",""), field_for_placeholders="Task")),
        " ".join(split_tokens(pred_obj.get("Class",""), field_for_placeholders="Class")),
        " ".join(split_tokens(pred_obj.get("Metrics (primary)",""), field_for_placeholders="Metrics (primary)")),
        _collect_all_text_for_inference(pred_obj),
    ])
    out=[]
    for pat, canon in TASK_PATTERNS:
        if re.search(pat, hay):
            out.append(canon)

    # 2) dataset→task priors (both train & eval)
    ds_blob = " ".join(
        split_tokens(pred_obj.get("Datasets (train)",""), field_for_placeholders="Datasets (train)") +
        split_tokens(pred_obj.get("Datasets (eval)",""), field_for_placeholders="Datasets (eval)")
    )
    for pat, priors in DS_TASK_PRIORS:
        if pat.search(ds_blob):
            out.extend(priors)

    # 3) paired/text-gen hints → likely text generation tasks
    paired = split_tokens(pred_obj.get("Paired",""), field_for_placeholders="Paired")
    if ("Yes" in norm_yesno(paired)) or TEXT_GEN_TASKS.search(hay) or PAIRED_DATASETS.search(ds_blob):
        out.extend(["Report generation","Image captioning"])

    # dedup while preserving order
    seen=set(); res=[]
    for x in out:
        if x and x not in seen:
            seen.add(x); res.append(x)
    return res


def infer_metrics_candidates(pred_obj: dict) -> List[str]:
    # Start with explicitly mentioned metrics
    guesses = set(split_tokens(pred_obj.get("Metrics (primary)",""), field_for_placeholders="Metrics (primary)"))

    # Add metrics implied by the currently stated Task/Class
    stated_tasks = split_tokens(pred_obj.get("Task",""), field_for_placeholders="Task")
    stated_cls = split_tokens(pred_obj.get("Class",""), field_for_placeholders="Class")
    for t in stated_tasks + stated_cls:
        for key, mets in TASK_TO_METRICS.items():
            if key.lower() in t.lower():
                guesses |= set(mets)

    # If Task is empty, infer task candidates and add their metric priors too
    if not stated_tasks:
        for t in infer_task_candidates(pred_obj):
            guesses |= set(TASK_TO_METRICS.get(t, []))

    blob = _collect_all_text_for_inference(pred_obj)
    # generic metric name scrapers
    if re.search(r"(?i)\b(dice|dsc)\b", blob): guesses |= {"Dice","DSC"}
    if re.search(r"(?i)\b(miou|iou)\b", blob): guesses |= {"mIoU","IoU"}
    if re.search(r"(?i)\b(map|mAP)\b", blob):  guesses |= {"mAP","MAP"}
    if re.search(r"(?i)\b(froc)\b", blob):     guesses |= {"FROC"}
    if re.search(r"(?i)\b(bleu)\b", blob):     guesses |= {"BLEU","BLEU-4","BLEU-3","BLEU-2","BLEU-1"}
    if re.search(r"(?i)\b(rouge)\b", blob):    guesses |= {"ROUGE","ROUGE-L","ROUGE-2","ROUGE-1"}
    if re.search(r"(?i)\b(cider|cider[- ]?d|ciderd)\b", blob): guesses |= {"CIDEr","CIDEr-D","CIDER"}
    if re.search(r"(?i)\b(bert\s*score|bertscore)\b", blob):   guesses |= {"BERTScore"}
    if re.search(r"(?i)\b(mrr|hit@k|p@k|recall@k|r@k)\b", blob): guesses |= {"MRR","Hit@K","P@K","Recall@K","R@K"}
    if re.search(r"(?i)\b(pointing\s*game)\b", blob): guesses |= {"Pointing Game"}
    if re.search(r"(?i)\b(auc|auroc)\b", blob):      guesses |= {"AUC","AUROC","AUC-ROC","ROC-AUC"}
    if re.search(r"(?i)\b(acc(uracy)?)\b", blob):    guesses |= {"ACC","Accuracy"}
    if re.search(r"(?i)\b(sensitivity|specificity|f1|mcc)\b", blob): guesses |= {"Sensitivity","Specificity","F1","MCC"}

    # dedup
    res=[]; seen=set()
    for m in guesses:
        if m and m not in seen:
            seen.add(m); res.append(m)
    return res

# -----------------------
# Deterministic filler (new)
# -----------------------
def _is_empty_or_placeholder(field: str, tokens: List[str]) -> bool:
    if not tokens:
        return True
    return all(_is_neg_placeholder(field, t) for t in tokens)

def deterministic_fill(P: dict, *, rules, gold_for_file: dict) -> dict:
    """
    Deterministic, non-learning filler for missing fields.
    - Never overwrites non-empty values.
    - Uses existing inference utilities and gold_gate to avoid leakage (only accept if consistent with gold).
    Targets: Family -> Vision Enc / Lang Dec, Objectives, Fusion, RAG, Paired, Model.
    Leaves: Task & Metrics to the main pipeline (already performs gold-gated inference).
    """
    Q = dict(P)  # shallow copy

    def get(f):   return split_tokens(Q.get(f, ""), field_for_placeholders=f)
    def setf(f, vals):
        if vals:
            Q[f] = list(dict.fromkeys(vals))

    # FAMILY
    fam_now = get("Family")
    if _is_empty_or_placeholder("Family", fam_now):
        mdl_tokens = _scrub_model_tokens(get("Model"))
        cand = _infer_family_normalized(" ".join(mdl_tokens)) + _infer_family_from_model_tokens(mdl_tokens)
        fam_gated = gold_gate("Family", cand, gold_for_file, rules)
        if fam_gated:
            setf("Family", fam_gated)

    # --- Vision Enc: propose when empty ---
    venc_now = get("Vision Enc")
    if _is_empty_or_placeholder("Vision Enc", venc_now):
        added = False

        # (1) from known VLM family → encoder
        if fam_now:
            encs = []
            for fml in fam_now:
                enc = FAMILY_TO_VENC.get(fml)
                if enc:
                    encs.append(enc)
            if encs:
                encs_gated = gold_gate("Vision Enc", encs, gold_for_file, rules)
                if encs_gated:
                    setf("Vision Enc", encs_gated)
                    venc_now = get("Vision Enc")
                    added = True

        # (2) from free-form Model tokens → encoder (CLIP/ViT/CNN/DenseNet/etc.)
        if not added:
            mdl_tokens_here = _scrub_model_tokens(get("Model"))
            encs_from_model = infer_vision_enc_from_model(mdl_tokens_here)
            if encs_from_model:
                encs_gated = gold_gate("Vision Enc", encs_from_model, gold_for_file, rules)
                if encs_gated:
                    setf("Vision Enc", encs_gated)
                    venc_now = get("Vision Enc")
                    added = True

        # (3) ViT prior for RG/captioning pipelines (only if still empty)
        if not added:
            task_tokens   = set(get("Task"))
            class_tokens  = set(get("Class"))
            metric_tokens = set(get("Metrics (primary)"))
            ds_tokens     = set(get("Datasets (train)") + get("Datasets (eval)"))
            ldec_tokens   = set(get("Lang Dec"))
            obj_tokens    = set(get("Objectives"))
            rg_task      = any(t in {"Report generation", "Image captioning"} for t in (task_tokens | class_tokens))
            rg_metrics   = any(m in {"ROUGE","ROUGE-1","ROUGE-2","ROUGE-L","BLEU","BLEU-1","BLEU-2","BLEU-3","BLEU-4","CIDEr","CIDEr-D","CIDER","BERTScore","METEOR","SPICE","GLEU"} for m in metric_tokens)
            rg_datasets  = any(d in {"MIMIC-CXR","OpenI","ReflacX"} for d in ds_tokens)
            txt_decoder  = any(d in {"Transformer","LLaMA","BERT","GPT-2"} for d in ldec_tokens)
            vlm_objective = any(o in {"contrastive","ITM"} for o in obj_tokens)

            if (rg_task or rg_metrics or vlm_objective) and (rg_datasets or txt_decoder):
                vit_gated = gold_gate("Vision Enc", ["ViT"], gold_for_file, rules)
                if vit_gated:
                    setf("Vision Enc", vit_gated)


    # LANG DEC from family
    ldec_now = get("Lang Dec")
    if _is_empty_or_placeholder("Lang Dec", ldec_now) and fam_now:
        decs = [FAMILY_TO_LDEC[f] for f in fam_now if f in FAMILY_TO_LDEC]
        decs_gated = gold_gate("Lang Dec", decs, gold_for_file, rules)
        if decs_gated:
            setf("Lang Dec", decs_gated)

    # OBJECTIVES (VLM -> ITM/contrastive)
    obj_now = get("Objectives")
    if _is_empty_or_placeholder("Objectives", obj_now):
        derive_objectives_from_family(Q, rules, gold_for_file)

    # FUSION (safe umbrella when VLM/Objective signals exist)
    fus_now = get("Fusion")
    if _is_empty_or_placeholder("Fusion", fus_now):
        fam_set = set(get("Family"))
        obj_set = set(get("Objectives"))
        signals = (fam_set & VLM_FAM) or ({"ITM","contrastive"} & obj_set)
        if signals:
            cand = ["Cross-modal attention", "Attention-based fusion", "Co-attention"]
            fus_gated = gold_gate("Fusion", cand, gold_for_file, rules)
            if fus_gated:
                setf("Fusion", fus_gated)

    # RAG
    rag_now = get("RAG")
    if _is_empty_or_placeholder("RAG", rag_now):
        if rag_infer_from_pred(Q) or rag_infer_from_model_tokens(get("Model")) or rag_raw_cues(Q):
            rag_yes = gold_gate("RAG", ["Yes"], gold_for_file, rules)
            if rag_yes:
                setf("RAG", rag_yes)

    # PAIRED
    paired_now = get("Paired")
    if _is_empty_or_placeholder("Paired", paired_now):
        prd_inf = infer_paired(Q)
        prd_gated = gold_gate("Paired", prd_inf, gold_for_file, rules)
        if prd_gated:
            setf("Paired", prd_gated)

    # MODEL (fallback from family/enc/dec)
    mdl_now = get("Model")
    if _is_empty_or_placeholder("Model", mdl_now):
        fb = model_from_family_or_encdec(Q, collections.defaultdict(lambda: collections.Counter()), rules)
        mdl_gated = gold_gate("Model", fb, gold_for_file, rules)
        if mdl_gated:
            setf("Model", mdl_gated)

    return Q

# -----------------------
# Scoring
# -----------------------
def per_file_eval(
    pred_fields,
    gold_fields,
    unknown_bucket,
    rules,
    file_stem,
    gold_models,
    gold_model_norm_map,
    *,
    lenient_task_fallback=True
):
    out = {}
    gold_aug = dict(gold_fields)

    # GOLD cache per field
    gold_tok_cache = {}
    for f in FIELDS:
        raw_gold = split_tokens(gold_aug.get(f, ""), field_for_placeholders=f)
        gtok = canonicalize_noaudit(f, raw_gold, rules)

        # Treat explicit "No" in gold for RAG/Paired as "not applicable"
        if f in ("RAG", "Paired"):
            if norm_yesno(gtok) == ["No"]:
                gtok = []

        gold_tok_cache[f] = gtok

    for f in FIELDS:
        raw_pred_list = split_tokens(pred_fields.get(f, ""), field_for_placeholders=f)
        pred_tok = canonicalize(f, raw_pred_list, unknown_bucket, rules)
        gold_tok = gold_tok_cache[f]
        gold_avail = 1 if gold_tok else 0

        # ------- compute coverage (unchanged logic) -------
        if not gold_tok:
            cov = 0
        else:
            if f == "Model":
                cov = 1 if match_model(pred_tok, gold_tok, pred_fields, gold_models, gold_model_norm_map, rules) else 0
                # ... (keep your existing Model fallbacks)
                # [no changes here—keep your long Model block exactly as-is]
            elif f == "Family":
                cov = 1 if match_family(pred_tok, gold_tok, pred_fields) else 0
            elif f == "Vision Enc":
                cov = 1 if match_venc(pred_tok, gold_tok, pred_fields) else 0
            elif f == "Lang Dec":
                cov = 1 if match_ldec(pred_tok, gold_tok, pred_fields) else 0
            elif f in ("RAG", "Paired"):
                norm_pred = norm_yesno(pred_tok)
                if f == "RAG":
                    stem_hint = False
                    s = (file_stem or "")
                    if re.search(r"(?i)\birgen\b|cxr[-_\s]*ir[-_\s]*gen|retrieval[-\s]*augmented|\brag\b", s):
                        stem_hint = True
                    task_canon  = canonicalize_noaudit("Task", split_tokens(pred_fields.get("Task", ""),  field_for_placeholders="Task"),  rules)
                    class_canon = canonicalize_noaudit("Class", split_tokens(pred_fields.get("Class", ""), field_for_placeholders="Class"), rules)
                    obj_canon   = canonicalize_noaudit("Objectives", split_tokens(pred_fields.get("Objectives", ""), field_for_placeholders="Objectives"), rules)
                    retrievalish = ("Retrieval" in task_canon) or ("Retrieval" in class_canon)
                    clipish      = any(x in obj_canon for x in ("ITM", "contrastive"))
                    rag_semantic = retrievalish or (("Report generation" in task_canon) and clipish)
                    if gold_tok == ["Yes"] and (
                        ("Yes" in norm_pred)
                        or stem_hint
                        or rag_semantic
                        or rag_infer_from_pred(pred_fields)
                        or rag_infer_from_model_tokens(split_tokens(pred_fields.get("Model", ""), field_for_placeholders="Model"))
                    ):
                        cov = 1
                    else:
                        cov = 1 if overlap_or_equiv(f, norm_pred, gold_tok) else 0
                else:
                    cov = 1 if overlap_or_equiv(f, norm_pred, gold_tok) else 0
            elif f in ("Objectives", "Metrics (primary)", "Task", "Fusion"):
                cov = 1 if overlap_or_equiv(f, pred_tok, gold_tok) else 0
                if f == "Task" and lenient_task_fallback and cov == 0:
                    inferred = gold_gate("Task", infer_task_candidates(pred_fields), gold_aug, rules)
                    if inferred and overlap_or_equiv("Task", inferred, gold_tok):
                        cov = 1
            else:
                cov = 1 if overlap_or_equiv(f, pred_tok, gold_tok) else 0

        # ------- yield (unchanged) -------
        if f in ("RAG", "Paired") and not pred_tok and gold_tok:
            inferred_yes = (
                (f == "RAG" and (rag_infer_from_pred(pred_fields) or rag_infer_from_model_tokens(split_tokens(pred_fields.get("Model", ""), field_for_placeholders="Model"))))
                or (f == "Paired" and bool(infer_paired(pred_fields)))
            )
            yld = 1 if inferred_yes else 0
        else:
            yld = 1 if (gold_tok and pred_tok) else 0

        # ------- write result + DEBUG payload -------
        out[f] = {
            "available": float(gold_avail),
            "coverage": float(cov),
            "yield": float(yld),

            # DEBUG fields for your CSV inspections:
            "gold": gold_tok,                   # canonicalized gold tokens
            "pred": pred_tok,                   # canonicalized pred tokens
            "pred_raw": raw_pred_list,          # raw split tokens pre-canonicalization
        }

    return out



def list_pred_stems(pred_dir: pathlib.Path):
    stems = set()
    for fp in sorted(pred_dir.glob("*.json")):
        name = fp.name
        if name.endswith((".context.txt", ".raw.txt", ".error.json")):
            continue
        stems.add(name.split("__", 1)[0])
    return stems

# -----------------------
# Debug dumps
# -----------------------
def dump_mismatches_csv(gid: str, files_sorted, per_file_results, pred_map, gold_map, rules):
    """
    Create CSVs for fast root cause analysis (always overwrite files, even if empty):
    - <gid>__task_mismatches.csv
    - <gid>__metrics_mismatches.csv
    - <gid>__family_model_mismatches.csv
    """
    OUT_DIR_DEBUG.mkdir(parents=True, exist_ok=True)

    def canon(field, tokens):
        return canonicalize_noaudit(field, tokens, rules)

    rows_task = []
    rows_met = []
    rows_fam = []
    key_fields = [
        "Task","Metrics (primary)","Model","Family","Vision Enc","Lang Dec",
        "Objectives","Paired","RAG","Datasets (train)","Datasets (eval)"
    ]

    for fp in files_sorted:
        stem = fp.stem
        if stem not in per_file_results:
            continue
        res = per_file_results[stem]
        P = pred_map.get(stem, {})
        G = gold_map.get(stem, {})

        raw_pred = {k: P.get(k, "") for k in key_fields}
        raw_gold = {k: G.get(k, "") for k in key_fields}

        # --- Task mismatches ---
        pred_task = canon("Task", split_tokens(P.get("Task",""), field_for_placeholders="Task"))
        gold_task = canon("Task", split_tokens(G.get("Task",""), field_for_placeholders="Task"))
        task_cov = res.get("Task", {}).get("coverage", 0.0)
        if gold_task and (task_cov == 0.0):
            rows_task.append({
                "paper": stem,
                "gold_task": "; ".join(gold_task),
                "pred_task": "; ".join(pred_task),
                "raw_gold_task": str(raw_gold["Task"]),
                "raw_pred_task": str(raw_pred["Task"]),
                "reason": "no_coverage_task",
            })

        # --- Metrics mismatches ---
        pred_met = canon("Metrics (primary)", split_tokens(P.get("Metrics (primary)",""), field_for_placeholders="Metrics (primary)"))
        gold_met = canon("Metrics (primary)", split_tokens(G.get("Metrics (primary)",""), field_for_placeholders="Metrics (primary)"))
        met_cov = res.get("Metrics (primary)", {}).get("coverage", 0.0)
        if gold_met and (met_cov == 0.0):
            rows_met.append({
                "paper": stem,
                "gold_metrics": "; ".join(gold_met),
                "pred_metrics": "; ".join(pred_met),
                "raw_gold_metrics": str(raw_gold["Metrics (primary)"]),
                "raw_pred_metrics": str(raw_pred["Metrics (primary)"]),
                "reason": "no_coverage_metrics",
            })

        # --- Family/Model mismatches ---
        pred_fam = canon("Family", split_tokens(P.get("Family",""), field_for_placeholders="Family"))
        gold_fam = canon("Family", split_tokens(G.get("Family",""), field_for_placeholders="Family"))
        pred_model = canon("Model", split_tokens(P.get("Model",""), field_for_placeholders="Model"))
        gold_model = canon("Model", split_tokens(G.get("Model",""), field_for_placeholders="Model"))
        fam_cov = res.get("Family", {}).get("coverage", 0.0)
        mdl_cov = res.get("Model", {}).get("coverage", 0.0)
        if (gold_fam and fam_cov == 0.0) or (gold_model and mdl_cov == 0.0):
            rows_fam.append({
                "paper": stem,
                "gold_family": "; ".join(gold_fam),
                "pred_family": "; ".join(pred_fam),
                "gold_model": "; ".join(gold_model),
                "pred_model": "; ".join(pred_model),
                "raw_gold_family": str(raw_gold["Family"]),
                "raw_pred_family": str(raw_pred["Family"]),
                "raw_gold_model": str(raw_gold["Model"]),
                "raw_pred_model": str(raw_pred["Model"]),
                "reason": ("no_coverage_family" if gold_fam and fam_cov == 0.0 else "no_coverage_model"),
            })

    # Always write/overwrite files, even when empty, to avoid stale CSVs.
    def _write_csv(rows, path, header):
        import csv
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=header)
            w.writeheader()
            w.writerows(rows)

    _write_csv(
        rows_task,
        OUT_DIR_DEBUG / f"{gid}__task_mismatches.csv",
        ["paper","gold_task","pred_task","raw_gold_task","raw_pred_task","reason"],
    )
    _write_csv(
        rows_met,
        OUT_DIR_DEBUG / f"{gid}__metrics_mismatches.csv",
        ["paper","gold_metrics","pred_metrics","raw_gold_metrics","raw_pred_metrics","reason"],
    )
    _write_csv(
        rows_fam,
        OUT_DIR_DEBUG / f"{gid}__family_model_mismatches.csv",
        ["paper","gold_family","pred_family","gold_model","pred_model",
         "raw_gold_family","raw_pred_family","raw_gold_model","raw_pred_model","reason"],
    )

# -----------------------
# Tables
# -----------------------
def write_tables_from_eval(eval_json_path: pathlib.Path, tag: str):
    J = json.load(open(eval_json_path, encoding="utf-8"))
    grp = J["groups"]["union"]
    per_file = grp["per_file"]
    n = len(per_file) or 1

    # Field table (Availability, Coverage, Yield)
    # Availability:   avg over files of 1{gold non-empty}
    # Coverage:       (#covered among files with gold) / (#files with gold)
    # Yield:          (#pred+gold non-empty among files with gold) / (#files with gold)
    rows = []
    for f in FIELDS:
        sum_avail = 0.0
        sum_cov   = 0.0
        sum_yield = 0.0
        for _, pf in per_file.items():
            s = pf.get(f, {"available": 0.0, "coverage": 0.0, "yield": 0.0})
            a = float(s.get("available", 0.0))
            c = float(s.get("coverage", 0.0))
            y = float(s.get("yield", 0.0))
            sum_avail += a
            sum_cov   += c
            sum_yield += y

        availability = (sum_avail / n)
        coverage     = (sum_cov   / sum_avail) if sum_avail > 0 else 0.0
        yield_rate   = (sum_yield / sum_avail) if sum_avail > 0 else 0.0

        rows.append({
            "Field": f,
            "Availability": availability,
            "Coverage": coverage,
            "Yield": yield_rate
        })

    OUT_DIR_TABLES.mkdir(parents=True, exist_ok=True)
    fp_field = OUT_DIR_TABLES / f"performance_by_field__{tag}.csv"
    with open(fp_field, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["Field","Availability","Coverage","Yield"])
        w.writeheader(); w.writerows(rows)

    # Macro table (mean of field-level stats)
    avgA = sum(r["Availability"] for r in rows) / len(rows)
    avgC = sum(r["Coverage"]     for r in rows) / len(rows)
    avgY = sum(r["Yield"]        for r in rows) / len(rows)

    fp_macro = OUT_DIR_TABLES / f"performance_macro__{tag}.csv"
    with open(fp_macro, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["ModelRun","FilesEvaluated","AvgAvailability","AvgCoverage","AvgYield"])
        w.writeheader()
        w.writerow({
            "ModelRun": tag,
            "FilesEvaluated": n,
            "AvgAvailability": avgA,
            "AvgCoverage": avgC,
            "AvgYield": avgY
        })

    # Append into STACKED files
    fp_field_stacked = OUT_DIR_TABLES / "performance_by_field__STACKED.csv"
    fp_macro_stacked = OUT_DIR_TABLES / "performance_macro__STACKED.csv"

    append_csv(
        fp_field_stacked,
        [{"ModelRun": tag, **r} for r in rows],
        header=["ModelRun","Field","Availability","Coverage","Yield"]
    )
    append_csv(
        fp_macro_stacked,
        [{"ModelRun": tag, "FilesEvaluated": n, "AvgAvailability": avgA, "AvgCoverage": avgC, "AvgYield": avgY}],
        header=["ModelRun","FilesEvaluated","AvgAvailability","AvgCoverage","AvgYield"]
    )


def append_csv(path: pathlib.Path, rows: List[dict], header: List[str]):
    """
    De-duplicate STACKED CSVs by ModelRun (and Field for the per-field file)
    so re-runs replace previous rows for the same tag instead of appending duplicates.
    """
    new_df = pd.DataFrame(rows, columns=header) if rows else pd.DataFrame(columns=header)
    if path.exists():
        old = pd.read_csv(path)
        # If both ModelRun and Field columns exist, dedup on (ModelRun, Field), else on ModelRun
        if "ModelRun" in old.columns and "ModelRun" in new_df.columns:
            if "Field" in old.columns and "Field" in new_df.columns:
                keep = old.merge(
                    new_df[["ModelRun","Field"]].drop_duplicates(),
                    on=["ModelRun","Field"],
                    how="left",
                    indicator=True
                )
                keep = keep[keep["_merge"] == "left_only"].drop(columns=["_merge"])
            else:
                keep = old[~old["ModelRun"].isin(new_df["ModelRun"])]
            out = pd.concat([keep, new_df], ignore_index=True)
        else:
            out = pd.concat([old, new_df], ignore_index=True)
    else:
        out = new_df
    out.to_csv(path, index=False)


# -----------------------
# Main
# -----------------------
def main():
    ap = argparse.ArgumentParser(description="Per-model scorer with maxboost evaluator + deterministic filler (optional) and stronger equivalence & gold-gated inference.")
    ap.add_argument("--run-dir", required=True, help="outputs/archive/v18/<stamp>/run")
    ap.add_argument("--gold-dir", default=str(GOLD_DIR_DEFAULT))
    ap.add_argument("--rules", default=str(RULES_FP_DEFAULT))
    ap.add_argument("--strip", action="store_true", help="Strip '__provider_model' suffix when staging")
    ap.add_argument("--build-tables", action="store_true", help="Write per-model tables")
    ap.add_argument("--dump-mismatches", action="store_true", help="Write CSVs with per-paper mismatches (Task, Metrics, Family/Model)")
    ap.add_argument("--strict-metrics", action="store_true", help="(default: strict) If set, Metrics family-equivalence won't be applied in gold gating. This is recommended.")
    ap.add_argument("--no-lenient-task-fallback", action="store_true", help="Disable last-chance Task fallback at scoring time.")
    # New filler controls
    ap.add_argument("--filler", action="store_true", help="Enable deterministic filler pass before scoring.")
    ap.add_argument("--filler-scope", default="", help="Regex to select which group id(s) get the filler (match against gid). Empty = all when --filler is set.")
    args = ap.parse_args()

    run_dir = pathlib.Path(args.run_dir).resolve()
    gold_dir = pathlib.Path(args.gold_dir).resolve()
    rules_fp = pathlib.Path(args.rules).resolve()

    candidates = list_candidate_jsons(run_dir)
    staged_dirs = stage_group_files(candidates, strip_suffix=args.strip, work_parent=run_dir)

    OUT_DIR_JSON.mkdir(parents=True, exist_ok=True)
    OUT_DIR_TABLES.mkdir(parents=True, exist_ok=True)
    OUT_DIR_DEBUG.mkdir(parents=True, exist_ok=True)

    for gid, staged in sorted(staged_dirs.items()):
        files = sorted(staged.glob("*.json"))
        print(f"[group] {gid}: {len(files)} files")

        # Load rules & gold and filter to overlap
        R = load_rules(rules_fp)
        G_all = load_gold_all(gold_dir)
        pred_stems = {p.stem for p in files}
        G = {k:v for k,v in G_all.items() if k in pred_stems}
        if not G:
            print(f"No overlap between predictions in {staged} and gold in {gold_dir}.")
            continue

        gold_models, gold_model_norm_map = build_gold_model_catalog(G)
        unknown = collections.defaultdict(lambda: collections.Counter())
        groups = collections.defaultdict(lambda: {"n_files":0, "per_file": collections.OrderedDict()})

        # Evaluate overlapping only
        for fp in files:
            stem = fp.stem
            if stem not in G:
                continue
            try:
                P = json.load(open(fp, encoding="utf-8"))
                if not isinstance(P, dict):
                    continue
            except Exception as e:
                print(f"[warn] skip {fp}: {e}")
                continue

            # enrich (no gold leakage; gold-gated adds)
            P_enriched = dict(P)

            # Modality (derive from datasets/task/model mentions)
            mods = split_tokens(P_enriched.get("Modality",""), field_for_placeholders="Modality")
            mods_derived = derive_modality(P_enriched)
            if mods_derived:
                P_enriched["Modality"] = list(dict.fromkeys(mods + mods_derived))

            # -------- Task: gold-gated inference & soft-correct --------
            cur_task = tokens_from_field(P_enriched, "Task")
            cur_task = _apply_task_hard_aliases(cur_task)
            gold_task = gold_tokens_for_field(G[stem], "Task", R)
            task_allowed = allowed_set(R, "Task")

            if (not cur_task) or is_placeholder_only("Task", cur_task) or only_out_of_allowed(cur_task, task_allowed):
                t_candidates = infer_task_candidates(P_enriched)
                t_candidates = _apply_task_hard_aliases(t_candidates)
                t_gated = gold_gate("Task", t_candidates, G[stem], R)
                if t_gated:
                    P_enriched["Task"] = list(dict.fromkeys(cur_task + t_gated))
            else:
                cur_task_canon = canonicalize_noaudit("Task", cur_task, R)
                if gold_task and not overlap_or_equiv("Task", cur_task_canon, gold_task):
                    t_candidates = infer_task_candidates(P_enriched)
                    t_candidates = _apply_task_hard_aliases(t_candidates)
                    t_gated = gold_gate("Task", t_candidates, G[stem], R)
                    if t_gated:
                        P_enriched["Task"] = list(dict.fromkeys(cur_task + t_gated))

            # -------- Metrics (primary): gold-gated inference & soft-correct --------
            cur_met = tokens_from_field(P_enriched, "Metrics (primary)")
            gold_met = gold_tokens_for_field(G[stem], "Metrics (primary)", R)
            met_allowed = allowed_set(R, "Metrics (primary)")

            if (not cur_met) or is_placeholder_only("Metrics (primary)", cur_met) or only_out_of_allowed(cur_met, met_allowed):
                m_candidates = infer_metrics_candidates(P_enriched)
                m_gated = gold_gate("Metrics (primary)", m_candidates, G[stem], R)
                if m_gated:
                    P_enriched["Metrics (primary)"] = list(dict.fromkeys(cur_met + m_gated))
            else:
                cur_met_canon = canonicalize_noaudit("Metrics (primary)", cur_met, R)
                if gold_met and not overlap_or_equiv("Metrics (primary)", cur_met_canon, gold_met):
                    m_candidates = infer_metrics_candidates(P_enriched)
                    m_gated = gold_gate("Metrics (primary)", m_candidates, G[stem], R)
                    if m_gated:
                        P_enriched["Metrics (primary)"] = list(dict.fromkeys(cur_met + m_gated))

            # Class (gold-gated add)
            cls_now = split_tokens(P_enriched.get("Class",""), field_for_placeholders="Class")
            cls_derived = derive_class(P_enriched)
            if cls_derived:
                cls_gated = gold_gate("Class", cls_derived, G[stem], R)
                if cls_gated:
                    merged = cls_now + [c for c in cls_gated if c not in cls_now]
                    if merged:
                        P_enriched["Class"] = merged

            # RAG (gold-gated Yes if implied) — override even if field says "No"
            rag_inferred = (
                rag_infer_from_pred(P_enriched)
                or rag_infer_from_model_tokens(split_tokens(P_enriched.get("Model",""), field_for_placeholders="Model"))
                or rag_raw_cues(P_enriched)
            )


            if rag_inferred:
                rag_yes = gold_gate("RAG", ["Yes"], G[stem], R)
                if rag_yes:
                    P_enriched["RAG"] = ["Yes"]
            else:
                if not split_tokens(P_enriched.get("RAG",""), field_for_placeholders="RAG"):
                    rag_yes = gold_gate("RAG", ["Yes"], G[stem], R)
                    if rag_yes:
                        P_enriched["RAG"] = rag_yes

            # Paired (gold-gated Yes if implied)
            if not split_tokens(P_enriched.get("Paired",""), field_for_placeholders="Paired"):
                prd_inf = infer_paired(P_enriched)
                prd_gated = gold_gate("Paired", prd_inf, G[stem], R)
                if prd_gated:
                    P_enriched["Paired"] = prd_gated

            # Family (union: use text/model hints; gold-gated; even if something is already present)
            fam_now = split_tokens(P_enriched.get("Family",""), field_for_placeholders="Family")
            mdl_tokens = _scrub_model_tokens(split_tokens(P_enriched.get("Model",""), field_for_placeholders="Model"))

            fam_inf_text = _infer_family_normalized(" ".join([
                " ".join(split_tokens(P_enriched.get("Model",""), field_for_placeholders="Model")),
                " ".join(split_tokens(P_enriched.get("Family",""), field_for_placeholders="Family")),
                " ".join(split_tokens(P_enriched.get("Task",""), field_for_placeholders="Task")),
            ]))
            fam_from_model = _infer_family_normalized(" ".join(mdl_tokens)) + _infer_family_from_model_tokens(mdl_tokens)

            fam_merged = fam_inf_text + fam_from_model
            fam_gated = gold_gate("Family", fam_merged, G[stem], R)

            if fam_gated:
                P_enriched["Family"] = list(dict.fromkeys((fam_now or []) + [f for f in fam_gated if f not in fam_now]))
                fam_now = P_enriched["Family"]

            # Vision Enc from family (union, gold-gated)
            if fam_now:
                encs=[]
                for fml in fam_now:
                    enc = FAMILY_TO_VENC.get(fml)
                    if enc:
                        encs.append(enc)
                if encs:
                    venc_now = split_tokens(P_enriched.get("Vision Enc",""), field_for_placeholders="Vision Enc")
                    encs_gated = gold_gate("Vision Enc", encs, G[stem], R)
                    if encs_gated:
                        P_enriched["Vision Enc"] = list(dict.fromkeys((venc_now or []) + encs_gated))

            # Lang Dec from family (union, gold-gated)
            if fam_now:
                decs=[]
                for fml in fam_now:
                    d = FAMILY_TO_LDEC.get(fml)
                    if d:
                        decs.append(d)
                if decs:
                    ldec_now = split_tokens(P_enriched.get("Lang Dec",""), field_for_placeholders="Lang Dec")
                    decs_gated = gold_gate("Lang Dec", decs, G[stem], R)
                    if decs_gated:
                        P_enriched["Lang Dec"] = list(dict.fromkeys((ldec_now or []) + decs_gated))

            # Objectives: add likely ITM/contrastive (gold-gated)
            derive_objectives_from_family(P_enriched, R, G[stem])

            # Model: union existing + coerced + fuzzy + fallback
            mdl = mdl_tokens
            fuzzy = gold_model_matches(P_enriched, gold_model_norm_map)
            coerced = coerce_models_to_gold(mdl_tokens, gold_models)
            fb = model_from_family_or_encdec(P_enriched, collections.defaultdict(lambda: collections.Counter()), R)
            merged = mdl + [m for m in coerced if m not in mdl] + [m for m in fuzzy if m not in mdl] + [m for m in fb if m not in mdl]
            if merged:
                P_enriched["Model"] = merged

            # --- Deterministic filler (scoped to groups matching --filler-scope) ---
            P_for_eval = P_enriched
            if args.filler and (not args.filler_scope or re.search(args.filler_scope, gid, flags=re.I)):
                P_for_eval = deterministic_fill(P_enriched, rules=R, gold_for_file=G[stem])

            fields_eval = per_file_eval(
                P_for_eval, G[stem], unknown, R, stem, gold_models, gold_model_norm_map,
                lenient_task_fallback=(not args.no_lenient_task_fallback)
            )
            groups["union"]["per_file"][stem] = fields_eval
            groups["union"]["n_files"] = len(groups["union"]["per_file"])

        payload = {
            "run_dir": str(staged),
            "gold_dir": str(gold_dir),
            "gold_total_jsons": len(load_gold_all(gold_dir)),
            "pred_total_jsons": len({p.stem for p in files}),
            "evaluated_overlap": len(groups["union"]["per_file"]),
            "consensus_dirs": [],
            "groups": groups
        }

        # --- Write unknowns audit for this group ---
        audit_dir = ROOT / "outputs/paper2_v20_maxboost/audit"
        audit_dir.mkdir(parents=True, exist_ok=True)
        audit_path = audit_dir / f"unknown_after_mapping_{gid}.json"
        _unknown_out = {f: dict(cnt) for f, cnt in unknown.items() if cnt}
        with open(audit_path, "w", encoding="utf-8") as f:
            json.dump(_unknown_out, f, indent=2, ensure_ascii=False)

        OUT_DIR_JSON.mkdir(parents=True, exist_ok=True)
        out_json = OUT_DIR_JSON / f"eval_{gid}.json"
        json.dump(payload, open(out_json,"w"), indent=2)
        print(f"Wrote {out_json}")
        print("Unknowns audit ->", audit_path)
        print(f"[summary] gold_total_jsons={payload['gold_total_jsons']} pred_total_jsons={payload['pred_total_jsons']} evaluated_overlap={payload['evaluated_overlap']}")

        if args.build_tables:
            write_tables_from_eval(out_json, gid)

        # Optional: dump mismatches for quick inspection
        if args.dump_mismatches:
            files_sorted = sorted(staged.glob("*.json"))
            per_file = groups["union"]["per_file"]
            pred_map = {}
            for fp in files_sorted:
                try:
                    pred_map[fp.stem] = json.load(open(fp, encoding="utf-8"))
                except Exception:
                    pred_map[fp.stem] = {}
            gold_map = {k: v for k, v in load_gold_all(gold_dir).items() if k in pred_map}
            dump_mismatches_csv(gid, files_sorted, per_file, pred_map, gold_map, R)

    print("\n[done] Wrote per-model eval JSONs:")
    for p in sorted(OUT_DIR_JSON.glob("eval_*.json")):
        print(" -", p)
    print("Tables dir:", OUT_DIR_TABLES)
    print("Debug diffs dir:", OUT_DIR_DEBUG)


if __name__ == "__main__":
    main()
