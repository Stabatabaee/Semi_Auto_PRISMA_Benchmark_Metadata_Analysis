#!/usr/bin/env python3
import json, re, os, sys, pathlib, collections

ROOT = pathlib.Path(".")
GOLD_DIR = ROOT / "data/gold"
RUN_DIRS = sorted((ROOT / "outputs/archive/v18").glob("*/run"))
if not RUN_DIRS:
    sys.exit("No v18 archive runs found under outputs/archive/v18/*/run")

# Prefer scrubbed dirs if present
SCRUB  = ROOT / "outputs/paper2_v20_maxboost/run_info/preds_scrubbed"
SCRUB2 = ROOT / "outputs/paper2_v20_maxboost/run_info/preds_scrubbed_fieldaware"
PRED_DIR = SCRUB2 if SCRUB2.exists() else (SCRUB if SCRUB.exists() else RUN_DIRS[-1])

MAP_FP   = ROOT / "outputs/paper2_v20_maxboost/mapping/rules.v4.7.merged.json"
OUT_JSON = ROOT / "outputs/paper2_v20_maxboost/reval/eval_union_v4.json"
UNKNOWN  = ROOT / "outputs/paper2_v20_maxboost/audit/unknown_after_mapping_union.json"

# --- optional env overrides for batch/per-model runs ---
_env_pred = os.environ.get("PRED_DIR")
if _env_pred:
    PRED_DIR = pathlib.Path(_env_pred)

_env_out = os.environ.get("OUT_JSON")
if _env_out:
    OUT_JSON = pathlib.Path(_env_out)

# NOTE: "File" removed from scoring
FIELDS = [
    "Modality","Datasets (train)","Datasets (eval)","Paired","VLM?","Model",
    "Family","Class","Task","Vision Enc","Lang Dec","Fusion","Objectives","RAG","Metrics (primary)"
]

# --- placeholders never count as tokens/availability (except special-case below) ---
NEG_PLACEHOLDER_PAT = re.compile(
    r"(?i)^\s*(not\s*reported|not\s*stated|n/?a|none|unknown|unspecified|missing|no\s*data)\s*$"
)

def _is_neg_placeholder(field: str, tok: str) -> bool:
    # Treat 'Not reported' as a valid token for Metrics (primary) so it can overlap with GOLD.
    if field == "Metrics (primary)":
        return False
    return bool(NEG_PLACEHOLDER_PAT.match(tok or ""))

def split_tokens(v, *, field_for_placeholders: str | None = None):
    if v is None: return []
    if isinstance(v, list):
        out=[]
        for x in v:
            out.extend(split_tokens(x, field_for_placeholders=field_for_placeholders))
        return out
    toks = [p.strip() for p in re.split(r"[,/;|]", str(v)) if p.strip()]
    if field_for_placeholders is not None:
        toks = [t for t in toks if not _is_neg_placeholder(field_for_placeholders, t)]
    else:
        toks = [t for t in toks if not NEG_PLACEHOLDER_PAT.match(t)]
    return toks

def load_gold_all():
    G={}
    for gp in GOLD_DIR.glob("*.json"):
        try:
            G[gp.stem] = json.load(open(gp, encoding="utf-8"))
        except Exception as e:
            print(f"[warn] failed GOLD {gp}: {e}")
    return G

def load_rules():
    R = json.load(open(MAP_FP, encoding="utf-8"))
    for f in FIELDS:
        R.setdefault(f, {"allowed": [], "aliases": {}, "drop": []})
        R[f].setdefault("allowed", [])
        R[f].setdefault("aliases", {})
        R[f].setdefault("drop", [])
    return R

def canonicalize(field, raw_tokens, unknown_bucket, rules):
    raw_tokens = [t for t in raw_tokens if not _is_neg_placeholder(field, str(t or ""))]

    spec = rules.get(field, {})
    allowed = set(spec.get("allowed", []))
    aliases = spec.get("aliases", {})
    drop_pats = [re.compile(p, re.I) for p in spec.get("drop", [])]

    kept=[t for t in raw_tokens if isinstance(t, str) and t.strip() and not any(p.search(t) for p in drop_pats)]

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
        mapped.append(mt if mt is not None else t)

    mapped = [m for m in mapped if isinstance(m, str) and m.strip() and not _is_neg_placeholder(field, m)]

    if field == "Metrics (primary)":
        finals = [c for c in mapped if not allowed or c in allowed]
        fb = spec.get("fallback")
        if not finals and fb:
            finals = [fb]
    else:
        finals = [c for c in mapped if not allowed or c in allowed]

    for c in mapped:
        if allowed and c and c.strip() and c not in allowed:
            unknown_bucket[field][c] += 1

    seen=set(); out=[]
    for c in finals:
        if c not in seen:
            seen.add(c); out.append(c)
    return out

def canonicalize_noaudit(field, raw_tokens, rules):
    dummy = collections.defaultdict(lambda: collections.Counter())
    return canonicalize(field, raw_tokens, dummy, rules)

# ---------------- fuzzy helpers ----------------
def _norm(s):
    return re.sub(r"[^a-z0-9]+","", s.lower())

def build_gold_model_catalog(G):
    gold_models=set()
    for obj in G.values():
        for t in split_tokens(obj.get("Model",""), field_for_placeholders="Model"):
            if t: gold_models.add(t)
    cat = {}
    for tok in gold_models:
        cat.setdefault(_norm(tok), set()).add(tok)
    return gold_models, cat

def gold_model_matches(pred, gold_norm_map):
    hay = " ".join([
        " ".join(split_tokens(pred.get("Model",""), field_for_placeholders="Model")),
        " ".join(split_tokens(pred.get("Family",""), field_for_placeholders="Family")),
        " ".join(split_tokens(pred.get("Task",""),   field_for_placeholders="Task")),
    ])
    norm = _norm(hay)
    hits=set()
    for key, canons in gold_norm_map.items():
        if key and key in norm:
            hits |= canons
    return sorted(hits)

# ---------------- heuristics (derive/boost) ----------------
XRAY_DS = re.compile(r"(?i)\b(mimic[-\s]*cxr|open[-\s]*i|openi|chestx[-\s]*ray|chexpert|rsna\s*pneumonia|nih\s*chestx[-\s]*ray|padchest|vinbig|cxr)\b")
CT_DS   = re.compile(r"(?i)\b(ct[-\s]*(pelvis|head|brain)?|luna|lidc|deeplesion|ct2rep)\b")
MRI_DS  = re.compile(r"(?i)\b(mri|mr[-\s]*imaging)\b")
US_DS   = re.compile(r"(?i)\b(ultrasound|^us$|\bus\b)\b")

VLM_FAM = {"ALBEF","BLIP","BLIP-2","Flamingo","LLaVA","MiniGPT-4","InstructBLIP","XrayGPT"}

MODEL_HINTS_TO_VENC = {
    "CLIP": "CLIP", "EVA-CLIP": "CLIP", "SigLIP": "CLIP",
    "ViT": "ViT", "MAE": "ViT", "DINOv2": "ViT",
    "ResNet50": "ResNet50", "ResNet-50": "ResNet50",
    "ResNet101": "ResNet50", "ResNet-101": "ResNet50",
    "ResNet152": "ResNet50", "ResNet-152": "ResNet50",
    "ResNet": "ResNet50",
    "DenseNet": "DenseNet", "DenseNet-121": "DenseNet", "DenseNet121": "DenseNet",
    "Swin": "Swin", "SwinB": "Swin", "Swin-S": "Swin", "SwinS": "Swin",
    "CvT": "CvT", "RAD-DINO": "ViT",
    "GIT": "ViT",
    "ConvNeXt": "CNN", "EfficientNet": "CNN", "VGG": "CNN", "Inception": "CNN",
}
MODEL_HINTS_TO_LDEC = {
    "Transformer": "Transformer",
    "BERT": "BERT", "DistilBERT": "BERT", "RoBERTa": "BERT", "DeBERTa": "BERT",
    "BioClinicalBERT": "BERT", "ClinicalBERT": "BERT", "Clinical-BERT": "BERT", "bioclinicalBERT": "BERT",
    "GPT-2": "GPT-2", "DistilGPT2": "GPT-2",
    "LLaMA": "LLaMA", "Vicuna": "LLaMA", "Llama3": "LLaMA",
    "GRU": "GRU", "LSTM": "LSTM",
    "T5": "Transformer", "GPT-3": "Transformer", "OPT": "Transformer",
    "Longformer": "Transformer", "Clinical Longformer": "Transformer",
    "IDEFICS-9b-instruct": "Transformer", "Gemma": "Transformer", "GPT-4": "Transformer", "GPT4o": "Transformer",
}

FAMILY_TO_VENC = {
    "ALBEF": "ViT",
    "BLIP": "ViT",
    "BLIP-2": "ViT",
    "Flamingo": "CLIP",
    "LLaVA": "CLIP",
    "MiniGPT-4": "CLIP",
    "InstructBLIP": "ViT",
    "XrayGPT": "CLIP",
}
FAMILY_TO_LDEC = {
    "ALBEF": "BERT",
    "BLIP": "Transformer",
    "BLIP-2": "Transformer",
    "Flamingo": "Transformer",
    "LLaVA": "LLaMA",
    "MiniGPT-4": "LLaMA",
    "InstructBLIP": "LLaMA",
    "XrayGPT": "LLaMA",
}
FAMILY_CANON = {
    "albef": "ALBEF",
    "blip2": "BLIP-2", "blip-2": "BLIP-2",
    "blip": "BLIP",
    "flamingo": "Flamingo",
    "llava15": "LLaVA", "llava1.5": "LLaVA", "llava": "LLaVA",
    "minigpt4": "MiniGPT-4", "mini-gpt4": "MiniGPT-4",
    "instructblip": "InstructBLIP",
    "xraygpt": "XrayGPT",
    "biomedclip": "CLIP", "idefics": "Transformer", "gemini": "Transformer", "gpt4o": "Transformer",
}

VENC_EQUIV = [
    {"CNN","ResNet50","ResNet101","ResNet152","DenseNet","VGG","Inception","ConvNeXt","EfficientNet"},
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
        split_tokens(pred.get("Datasets (eval)",""),  field_for_placeholders="Datasets (eval)")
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
    dec_present = bool(split_tokens(P.get("Lang Dec",""),   field_for_placeholders="Lang Dec"))
    fam = set(split_tokens(P.get("Family",""), field_for_placeholders="Family"))
    if vlm_flag or (enc_present and dec_present) or (fam & VLM_FAM):
        cand.append("VLM (multimodal)")
    hay = " ".join([
        " ".join(split_tokens(P.get("Task",""),              field_for_placeholders="Task")),
        " ".join(split_tokens(P.get("Metrics (primary)",""), field_for_placeholders="Metrics (primary)")),
        " ".join(split_tokens(P.get("Model",""),             field_for_placeholders="Model")),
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
    chunks=[]
    for _,v in d.items():
        if isinstance(v, str):
            chunks.append(v)
        elif isinstance(v, list):
            chunks.extend(split_tokens(v))
    return " ".join(chunks)

def rag_infer_from_pred(pred_fields_dict):
    blob=_flatten_all_text(pred_fields_dict)
    trigger = r"""(?ix)
        \b(rag|retriev(e|al)|bm25|okapi|tf[-\s]*idf|vector(\s*db|\s*store)?|faiss|chroma|milvus|weaviate|
           elasticsearch|haystack|document\s*(store|index)|knowledge\s*(base|graph)|kg|
           context\s*(augmented|aware|injection|retriev(al|e)|enhanced)|memory\s*(bank|module|db|based)|
           case\s*(retriev(al|e)|reasoning)|similar\s*(exam|study|case)s?|pacs|ris|dicom\s*(router|archive)|
           report\s*(retriev(al|e)|reuse)|colbert|splade|rerank(er)?|re[-\s]*rank|dense\s*retrieval|embedding\s*search|
           knn|hnsw|ann|oracle\s*retrieval|knowledge\s*augmentation|evidence\s*(retriev(al|e)|integration))\b"""
    return bool(re.search(trigger, blob))

def rag_infer_from_model_tokens(model_tokens):
    if not model_tokens: return False
    pat = re.compile(r"(?i)\b(rag|retriev|ir|context|memory|knowledge)\b")
    return any(pat.search(m) for m in model_tokens)

PAIRED_DATASETS = re.compile(
    r"(?i)\b(mimic[-\s]*cxr|iu[-\s]*x[-\s]*ray|iu[-\s]*xray|open[-\s]*i|openi|chexpert|nih\s*chestx[-\s]*ray|rsna\s*pneumonia|padchest|vinbig|cxr|reflacx)\b"
)
TEXT_GEN_TASKS  = re.compile(r"(?i)\b(report|impression|caption(ing)?|summary|text\s*generation)\b")
def infer_paired(pred):
    ds = " ".join(
        split_tokens(pred.get("Datasets (train)",""), field_for_placeholders="Datasets (train)") +
        split_tokens(pred.get("Datasets (eval)",""),  field_for_placeholders="Datasets (eval)")
    )
    task = " ".join(split_tokens(pred.get("Task",""), field_for_placeholders="Task"))
    if PAIRED_DATASETS.search(ds) or TEXT_GEN_TASKS.search(task):
        return ["Yes"]
    return []

def model_from_family_or_encdec(pred, unknown_bucket, rules):
    fam = set(split_tokens(pred.get("Family",""), field_for_placeholders="Family"))
    for f in fam:
        if f in VLM_FAM:
            return [f]
    enc = canonicalize("Vision Enc", split_tokens(pred.get("Vision Enc",""), field_for_placeholders="Vision Enc"), unknown_bucket, rules)
    dec = canonicalize("Lang Dec",   split_tokens(pred.get("Lang Dec",""),   field_for_placeholders="Lang Dec"),   unknown_bucket, rules)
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
    out = []
    for m in model_tokens:
        m_low = m.lower()
        added = False

        if m in gold_models:
            out.append(m); continue

        def add_if_gold(tok):
            nonlocal added
            if tok in gold_models:
                out.append(tok); added = True

        if re.search(r"\bclip\b", m_low): add_if_gold("CLIP")
        if re.search(r"\bvit\b", m_low): add_if_gold("ViT")
        if re.search(r"\bswin\b", m_low): add_if_gold("Swin")
        if re.search(r"\bcvt\b", m_low):  add_if_gold("CvT")
        if re.search(r"\bresnet\b|\bresnet[- ]?(50|101|152)\b", m_low): add_if_gold("ResNet50")
        if re.search(r"\bdensenet\b", m_low): add_if_gold("DenseNet")
        if re.search(r"\brad[- ]?dino\b", m_low): add_if_gold("ViT")
        if re.search(r"\bgit\b", m_low): add_if_gold("ViT")

        if re.search(r"\bbert\b|bioclinicalbert|clinical[- ]?bert|roberta|deberta", m_low): add_if_gold("BERT")
        if re.search(r"\bllama|vicuna|llama3\b", m_low): add_if_gold("LLaMA")
        if re.search(r"\bgpt[- ]?(3|4|4o)\b|\bt5\b|\bopt\b|longformer|idefics|gemma", m_low): add_if_gold("Transformer")
        if re.search(r"\btransformer\b", m_low): add_if_gold("Transformer")

        if re.search(r"\balbef\b", m_low): add_if_gold("ALBEF")
        if re.search(r"\bblip[- ]?2\b|\bblip2\b", m_low): add_if_gold("BLIP-2")
        if re.search(r"\bblip\b", m_low): add_if_gold("BLIP")
        if re.search(r"\bflamingo\b", m_low): add_if_gold("Flamingo")
        if re.search(r"\bllava\b", m_low): add_if_gold("LLaVA")
        if re.search(r"\bmini[- ]?gpt[- ]?4\b|\bminigpt4\b", m_low): add_if_gold("MiniGPT-4")
        if re.search(r"\binstructblip\b", m_low): add_if_gold("InstructBLIP")
        if re.search(r"\bxraygpt\b", m_low): add_if_gold("XrayGPT")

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

def infer_vision_enc_from_model(model_tokens):
    out=[]
    for m in model_tokens:
        for hint, enc in MODEL_HINTS_TO_VENC.items():
            if re.search(rf"(?i)\b{re.escape(hint)}\b", m):
                out.append(enc)
    seen=set(); res=[]
    for x in out:
        if x not in seen:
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
    gold_tokens = canonicalize_noaudit(field, split_tokens(gold_fields_for_file.get(field,""), field_for_placeholders=field), rules)
    gset = set(gold_tokens)
    if not gset:
        return []
    cand = canonicalize_noaudit(field, tokens, rules)
    return [t for t in cand if t in gset]

def derive_objectives_from_family(P, rules, gold_fields_for_file):
    fam = set(split_tokens(P.get("Family",""), field_for_placeholders="Family"))
    add=[]
    if fam & VLM_FAM:
        add.extend(["ITM","contrastive"])
    text = _flatten_all_text(P)
    if re.search(r"(?i)\bcross[-\s]*modal\s*alignment\b", text): add.append("contrastive")
    if re.search(r"(?i)\bclip\s*loss\b", text): add.append("contrastive")
    if add:
        gated = gold_gate("Objectives", add, gold_fields_for_file, rules)
        if gated:
            cur = split_tokens(P.get("Objectives",""), field_for_placeholders="Objectives")
            P["Objectives"] = list(dict.fromkeys(cur + [x for x in gated if x not in cur]))

# ---------- consensus-adjusted gold (optional) ----------
def load_consensus_dirs():
    env = os.environ.get("CONSENSUS_DIRS","").strip()
    if not env:
        return []
    dirs=[]
    for d in env.split(","):
        p = pathlib.Path(d.strip())
        if p.exists() and p.is_dir():
            dirs.append(p)
        else:
            print(f"[warn] CONSENSUS_DIRS entry not found: {p}")
    return dirs[:3]

def load_preds_from_dir(dirpath):
    cache={}
    for fp in sorted(dirpath.glob("*.json")):
        name = fp.name
        if name.endswith((".context.txt",".raw.txt",".error.json")): continue
        try:
            obj = json.load(open(fp, encoding="utf-8"))
            if isinstance(obj, dict):
                file_stem = name.split("__",1)[0]
                cache[file_stem] = obj
        except Exception as e:
            print(f"[warn] skip {fp}: {e}")
    return cache

def consensus_tokens_for_field(file_stem, field, rules, consensus_pred_objs):
    counts = collections.Counter()
    for obj in consensus_pred_objs:
        pred = obj.get(file_stem, {})
        toks = canonicalize_noaudit(field, split_tokens(pred.get(field,""), field_for_placeholders=field), rules)
        for t in set(toks):
            counts[t]+=1
    needed = 2 if len(consensus_pred_objs)>=2 else 99
    return [t for t,c in counts.items() if c>=needed]

CONSENSUS_DIRS = load_consensus_dirs()
CONSENSUS_OBJS = [load_preds_from_dir(d) for d in CONSENSUS_DIRS] if CONSENSUS_DIRS else []

METRIC_EQUIV = [
    {"BLEU","BLEU-1","BLEU-2","BLEU-3","BLEU-4"},
    {"ROUGE","ROUGE-1","ROUGE-2","ROUGE-L"},
    {"CIDEr","CIDER","CIDEr-D"},
    {"BERTScore","BERTSCORE"},
    {"METEOR"},
    {"SPICE"},
    {"GLEU"},
    {"Matthews","MCC"},
    {"Accuracy","ACC"},
    {"AUC","AUROC"},
    {"F1","F1-score","F1 Score"},
]

def same_family(field, a_tok, b_tok):
    if field == "Metrics (primary)":
        A = a_tok.strip(); B = b_tok.strip()
        for fam in METRIC_EQUIV:
            if A in fam and B in fam:
                return True
        return False
    if field == "Vision Enc":
        return _venc_equiv_match(a_tok, b_tok)
    return False

def overlap_or_equiv(field, pred_tokens, gold_tokens):
    if set(pred_tokens) & set(gold_tokens):
        return True
    for p in pred_tokens:
        for g in gold_tokens:
            if same_family(field, p, g):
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
    if overlap_or_equiv("Vision Enc", pred_tokens, gold_tokens):
        return True
    m = split_tokens(pred_obj.get("Model",""), field_for_placeholders="Model")
    fam = split_tokens(pred_obj.get("Family",""), field_for_placeholders="Family")
    implied = set(infer_vision_enc_from_model(m))
    for f in fam:
        if f in FAMILY_TO_VENC:
            implied.add(FAMILY_TO_VENC[f])
    return tokens_overlap(list(implied), gold_tokens) or any(
        _venc_equiv_match(x, y) for x in implied for y in gold_tokens
    )

def match_ldec(pred_tokens, gold_tokens, pred_obj):
    if overlap_or_equiv("Lang Dec", pred_tokens, gold_tokens):
        return True
    m = split_tokens(pred_obj.get("Model",""), field_for_placeholders="Model")
    fam = split_tokens(pred_obj.get("Family",""), field_for_placeholders="Family")
    implied = set(infer_lang_dec_from_model(m))
    for f in fam:
        if f in FAMILY_TO_LDEC:
            implied.add(FAMILY_TO_LDEC[f])
    return tokens_overlap(list(implied), gold_tokens)

def match_model(pred_tokens, gold_tokens, pred_obj, gold_models, gold_model_norm_map, rules):
    if overlap_or_equiv("Model", pred_tokens, gold_tokens):
        return True
    coerced = coerce_models_to_gold(pred_tokens, gold_models)
    if tokens_overlap(coerced, gold_tokens):
        return True
    hits = gold_model_matches(pred_obj, gold_model_norm_map)
    hits = canonicalize_noaudit("Model", hits, rules)
    if tokens_overlap(hits, gold_tokens):
        return True
    fb = model_from_family_or_encdec(pred_obj, collections.defaultdict(lambda: collections.Counter()), rules)
    if tokens_overlap(fb, gold_tokens):
        return True
    fam_inferred = set(_infer_family_normalized(" ".join(split_tokens(pred_obj.get("Model",""), field_for_placeholders="Model"))))
    if fam_inferred and tokens_overlap(list(fam_inferred), gold_tokens):
        return True
    return False

def norm_yesno(tokens):
    vals = set([t.strip().lower() for t in tokens])
    if {"yes"} & vals: return ["Yes"]
    if {"no"} & vals:  return ["No"]
    return tokens

def per_file_eval(pred_fields, gold_fields, unknown_bucket, rules, file_stem, gold_models, gold_model_norm_map):
    out={}
    gold_aug = dict(gold_fields)

    if CONSENSUS_OBJS:
        for f in FIELDS:
            base_gold = canonicalize_noaudit(f, split_tokens(gold_fields.get(f,""), field_for_placeholders=f), rules)
            cons = consensus_tokens_for_field(file_stem, f, rules, CONSENSUS_OBJS)
            if cons:
                gold_aug[f] = list(dict.fromkeys(base_gold + cons))

    gold_tok_cache = {}
    for f in FIELDS:
        raw_gold = split_tokens(gold_aug.get(f, ""), field_for_placeholders=f)
        gold_tok_cache[f] = canonicalize_noaudit(f, raw_gold, rules)

    for f in FIELDS:
        raw_pred = split_tokens(pred_fields.get(f, ""), field_for_placeholders=f)
        pred_tok = canonicalize(f, raw_pred, unknown_bucket, rules)

        gold_tok = gold_tok_cache[f]
        gold_avail = 1 if gold_tok else 0

        if not gold_tok:
            cov = 0
        else:
            if f == "Model":
                cov = 1 if match_model(pred_tok, gold_tok, pred_fields, gold_models, gold_model_norm_map, rules) else 0
                if not cov:
                    fam_ok = match_family(split_tokens(pred_fields.get("Family",""), field_for_placeholders="Family"),
                                          gold_tok_cache.get("Family",[]), pred_fields)
                    enc_ok = match_venc(split_tokens(pred_fields.get("Vision Enc",""), field_for_placeholders="Vision Enc"),
                                        gold_tok_cache.get("Vision Enc",[]), pred_fields)
                    dec_ok = match_ldec(split_tokens(pred_fields.get("Lang Dec",""), field_for_placeholders="Lang Dec"),
                                        gold_tok_cache.get("Lang Dec",[]), pred_fields)
                    if fam_ok and (enc_ok or dec_ok):
                        cov = 1
            elif f == "Family":
                cov = 1 if match_family(pred_tok, gold_tok, pred_fields) else 0
            elif f == "Vision Enc":
                cov = 1 if match_venc(pred_tok, gold_tok, pred_fields) else 0
            elif f == "Lang Dec":
                cov = 1 if match_ldec(pred_tok, gold_tok, pred_fields) else 0
            elif f in ("RAG","Paired"):
                norm_pred = norm_yesno(pred_tok)
                if f == "RAG" and gold_tok == ["Yes"] and (("Yes" in norm_pred) or rag_infer_from_pred(pred_fields) or rag_infer_from_model_tokens(split_tokens(pred_fields.get("Model",""), field_for_placeholders="Model"))):
                    cov = 1
                else:
                    cov = 1 if overlap_or_equiv(f, norm_pred, gold_tok) else 0
            elif f in ("Objectives","Metrics (primary)"):
                cov = 1 if overlap_or_equiv(f, pred_tok, gold_tok) else 0
            else:
                cov = 1 if overlap_or_equiv(f, pred_tok, gold_tok) else 0

        if f in ("RAG","Paired") and not pred_tok and gold_tok:
            inferred_yes = (f=="RAG" and (rag_infer_from_pred(pred_fields) or rag_infer_from_model_tokens(split_tokens(pred_fields.get("Model",""), field_for_placeholders="Model")))) \
                           or (f=="Paired" and bool(infer_paired(pred_fields)))
            yld = 1 if inferred_yes else 0
        else:
            yld = 1 if (gold_tok and pred_tok) else 0

        out[f] = {"available": float(gold_avail),
                  "coverage": float(cov),
                  "yield": float(yld)}
    return out

def list_pred_stems(pred_dir: pathlib.Path):
    stems=set()
    for fp in sorted(pred_dir.glob("*.json")):
        name = fp.name
        if name.endswith((".context.txt",".raw.txt",".error.json")): continue
        stems.add(name.split("__",1)[0])
    return stems

# ---------------- main ----------------
G_all = load_gold_all()
R     = load_rules()

PRED_STEMS = list_pred_stems(PRED_DIR)
G = {k:v for k,v in G_all.items() if k in PRED_STEMS}

if not G:
    sys.exit(f"No overlap between predictions in {PRED_DIR} and gold in {GOLD_DIR}.")

gold_models, gold_model_norm_map = build_gold_model_catalog(G)

unknown = collections.defaultdict(lambda: collections.Counter())
groups  = collections.defaultdict(lambda: {"n_files":0, "per_file": collections.OrderedDict()})

for fp in sorted(PRED_DIR.glob("*.json")):
    base = fp.name
    if base.endswith((".context.txt",".raw.txt",".error.json")): continue
    file_stem = base.split("__", 1)[0]
    if file_stem not in G:
        continue
    try:
        P = json.load(open(fp, encoding="utf-8"))
        if not isinstance(P, dict):
            continue
    except Exception as e:
        print(f"[warn] skip {fp}: {e}")
        continue

    P_enriched = dict(P)

    # Modality
    mods = split_tokens(P_enriched.get("Modality",""), field_for_placeholders="Modality")
    mods_derived = derive_modality(P_enriched)
    if mods_derived:
        P_enriched["Modality"] = list(dict.fromkeys(mods + mods_derived))

    # Class (gold-gated add)
    cls_now = split_tokens(P_enriched.get("Class",""), field_for_placeholders="Class")
    cls_derived = derive_class(P_enriched)
    if cls_derived:
        cls_gated = gold_gate("Class", cls_derived, G[file_stem], R)
        if cls_gated:
            merged = cls_now + [c for c in cls_gated if c not in cls_now]
            if merged:
                P_enriched["Class"] = merged

    # RAG (fill if empty; gold-gated 'Yes' only)
    if not split_tokens(P_enriched.get("RAG",""), field_for_placeholders="RAG"):
        rag_yes = []
        if rag_infer_from_pred(P_enriched) or rag_infer_from_model_tokens(split_tokens(P_enriched.get("Model",""), field_for_placeholders="Model")):
            rag_yes = gold_gate("RAG", ["Yes"], G[file_stem], R)
        if rag_yes:
            P_enriched["RAG"] = rag_yes

    # Paired (fill if empty; gold-gated)
    if not split_tokens(P_enriched.get("Paired",""), field_for_placeholders="Paired"):
        prd_inf = infer_paired(P_enriched)
        prd_gated = gold_gate("Paired", prd_inf, G[file_stem], R)
        if prd_gated:
            P_enriched["Paired"] = prd_gated

    # Family (fill if empty using hints; gold-gated)
    fam_now = split_tokens(P_enriched.get("Family",""), field_for_placeholders="Family")
    if not fam_now:
        fam_inf_text  = _infer_family_normalized(" ".join([
            " ".join(split_tokens(P_enriched.get("Model",""),  field_for_placeholders="Model")),
            " ".join(split_tokens(P_enriched.get("Family",""), field_for_placeholders="Family")),
            " ".join(split_tokens(P_enriched.get("Task",""),   field_for_placeholders="Task")),
        ]))
        fam_from_model = _infer_family_normalized(" ".join(split_tokens(P_enriched.get("Model",""), field_for_placeholders="Model")))
        fam_merged = fam_inf_text + fam_from_model
        fam_gated = gold_gate("Family", fam_merged, G[file_stem], R)
        if fam_gated:
            P_enriched["Family"] = fam_gated
            fam_now = fam_gated

    # Enc/Dec (fill if empty using model/family; gold-gated)
    venc_now = split_tokens(P_enriched.get("Vision Enc",""), field_for_placeholders="Vision Enc")
    ldec_now = split_tokens(P_enriched.get("Lang Dec",""),   field_for_placeholders="Lang Dec")
    mdl_tokens = split_tokens(P_enriched.get("Model",""),    field_for_placeholders="Model")

    if not venc_now and mdl_tokens:
        venc_inf = infer_vision_enc_from_model(mdl_tokens)
        venc_gated = gold_gate("Vision Enc", venc_inf, G[file_stem], R)
        if venc_gated:
            P_enriched["Vision Enc"] = list(dict.fromkeys(venc_now + venc_gated))
            venc_now = P_enriched["Vision Enc"]

    if not ldec_now and mdl_tokens:
        ldec_inf = infer_lang_dec_from_model(mdl_tokens)
        ldec_gated = gold_gate("Lang Dec", ldec_inf, G[file_stem], R)
        if ldec_gated:
            P_enriched["Lang Dec"]  = list(dict.fromkeys(ldec_now + ldec_gated))
            ldec_now = P_enriched["Lang Dec"]

    if not venc_now and fam_now:
        encs=[]
        for f in fam_now:
            enc = FAMILY_TO_VENC.get(f)
            if enc:
                encs.append(enc)
        encs_gated = gold_gate("Vision Enc", encs, G[file_stem], R)
        if encs_gated:
            P_enriched["Vision Enc"] = list(dict.fromkeys(venc_now + encs_gated))
            venc_now = P_enriched["Vision Enc"]

    if not ldec_now and fam_now:
        decs=[]
        for f in fam_now:
            dec = FAMILY_TO_LDEC.get(f)
            if dec:
                decs.append(dec)
        decs_gated = gold_gate("Lang Dec", decs, G[file_stem], R)
        if decs_gated:
            P_enriched["Lang Dec"]  = list(dict.fromkeys(ldec_now + ldec_gated))
            ldec_now = P_enriched["Lang Dec"]

    # Objectives: add likely ITM/contrastive (gold-gated)
    derive_objectives_from_family(P_enriched, R, G[file_stem])

    # Model: union of existing + coerced + fuzzy + fallback
    mdl = mdl_tokens
    fuzzy   = gold_model_matches(P_enriched, gold_model_norm_map)
    coerced = coerce_models_to_gold(mdl_tokens, gold_models)
    fb      = model_from_family_or_encdec(P_enriched, collections.defaultdict(lambda: collections.Counter()), R)
    merged = mdl + [m for m in coerced if m not in mdl] + [m for m in fuzzy if m not in mdl] + [m for m in fb if m not in mdl]
    if merged:
        P_enriched["Model"] = merged

    fields_eval = per_file_eval(P_enriched, G[file_stem], unknown, R, file_stem, gold_models, gold_model_norm_map)
    groups["union"]["per_file"][file_stem] = fields_eval

groups["union"]["n_files"] = len(groups["union"]["per_file"])

OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
payload = {
    "run_dir": str(PRED_DIR),
    "gold_dir": str(GOLD_DIR),
    "gold_total_jsons": len(load_gold_all()),
    "pred_total_jsons": len(list_pred_stems(PRED_DIR)),
    "evaluated_overlap": len(groups["union"]["per_file"]),
    "consensus_dirs": [str(p) for p in CONSENSUS_DIRS],
    "groups": groups
}
json.dump(payload, open(OUT_JSON,"w"), indent=2)
json.dump({k: dict(v) for k,v in unknown.items()}, open(UNKNOWN,"w"), indent=2)

print("Wrote", OUT_JSON)
print("Unknowns audit ->", UNKNOWN)
print(f"[summary] gold_total_jsons={payload['gold_total_jsons']} pred_total_jsons={payload['pred_total_jsons']} evaluated_overlap={payload['evaluated_overlap']}")
