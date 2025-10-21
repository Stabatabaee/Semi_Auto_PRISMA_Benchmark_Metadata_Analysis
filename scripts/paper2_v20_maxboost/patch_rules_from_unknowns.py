#!/usr/bin/env python3
import json, re
from pathlib import Path

RULES_FP   = Path("outputs/paper2_v20_maxboost/mapping/rules.v4.7.merged.json")
UNKNOWN_FP = Path("outputs/paper2_v20_maxboost/audit/unknown_after_mapping_union.json")

# --------------------------
# Helpers
# --------------------------
NEG_PAT = re.compile(r"(?i)\b(not\s*reported|not\s*stated|n/?a|none|unknown|unspecified|missing)\b")

def load_json(p: Path):
    with p.open(encoding="utf-8") as f:
        return json.load(f)

def ensure_field(rules, field):
    rules.setdefault(field, {"allowed": [], "aliases": {}, "drop": []})
    rules[field].setdefault("allowed", [])
    rules[field].setdefault("aliases", {})
    rules[field].setdefault("drop", [])

def plausible(tok: str) -> bool:
    if not tok: return False
    if NEG_PAT.search(tok): return False
    if len(tok) > 80: return False
    return True

# --------------------------
# Curated alias patches
# (regex) -> canonical token
# --------------------------
ALIAS_PATCHES = {
    "Model": {
        r"(?i)\b(gpt[-\s]?3(\.5)?|gpt[-\s]?3)\b": "Transformer",
        r"(?i)\bopt(\-\d+(\.\d+)?[bB])?\b": "Transformer",
        r"(?i)\bt5\b": "Transformer",
        r"(?i)\blongformer\b": "Transformer",
        r"(?i)\bidefics[-\s]*9b[-\s]*instruct\b": "Transformer",
        r"(?i)\b(llama|vicuna)\b": "LLaMA",
        r"(?i)\brad[-\s]?dino\b": "ViT",
        r"(?i)\bresnet(?:[-\s]?(18|50|101|152))?\b": "ResNet50",
        r"(?i)\bdensenet(?:[-\s]*121)?\b": "DenseNet",
        r"(?i)\bswin\b": "Swin",
        r"(?i)\bcvt\b": "CvT",
        r"(?i)\bclip\b": "CLIP",
        # VLM family names that sometimes land in "Model":
        r"(?i)\balbef\b": "ALBEF",
        r"(?i)\bblip[-\s]?2\b": "BLIP-2",
        r"(?i)\bblip\b": "BLIP",
        r"(?i)\bflamingo\b": "Flamingo",
        r"(?i)\bllava\b": "LLaVA",
        r"(?i)\bmini[-\s]?gpt[-\s]?4|minigpt4\b": "MiniGPT-4",
        r"(?i)\binstructblip\b": "InstructBLIP",
        r"(?i)\bxraygpt\b": "XrayGPT",
    },
    "Vision Enc": {
        r"(?i)\bresnet(?:[-\s]?(18|50|101|152))?\b": "ResNet50",
        r"(?i)\bdensenet(?:[-\s]*121)?\b": "DenseNet",
        r"(?i)\bvit\b": "ViT",
        r"(?i)\bswin\b": "Swin",
        r"(?i)\bcvt\b": "CvT",
        r"(?i)\bclip\b": "CLIP",
        r"(?i)\brad[-\s]?dino\b": "ViT",
        # Drop parser noise like "16","32","32]","14"
        r"^(16|32|14|32\])$": "",   # empty = drop
        r"(?i)\b(spatial\s*transformer|causal\s*transformer)\b": "Transformer",
    },
    "Lang Dec": {
        r"(?i)\b(bert|bioclinicalbert|clinical[-\s]?bert|roberta|deberta)\b": "BERT",
        r"(?i)\b(distilgpt|gpt[-\s]?2)\b": "GPT-2",
        r"(?i)\b(llama|vicuna)\b": "LLaMA",
        r"(?i)\b(longformer|t5|opt|gpt[-\s]?3(\.5)?|gpt[-\s]?3|idefics)\b": "Transformer",
        # junk like "512 width" "8 heads]"
        r"(?i)\b(512\s*width|8\s*heads\])\b": "",
    },
    "Objectives": {
        r"(?i)\btriplet(\s*margin)?\s*loss\b": "triplet",
        r"(?i)\b(itm|image[-\s]*text\s*matching)\b": "ITM",
        r"(?i)\bcontrastive\b": "contrastive",
        r"(?i)\bcross[-\s]*entropy\b|^CE$": "cross-entropy",
        r"(?i)\blanguage\s*model(ing|ling)\b": "LM",
        r"(?i)\birm\b": "IRM",
    },
    "Metrics (primary)": {
        # IMPORTANT: canon is MCC; map Matthews → MCC (not the other way around)
        r"(?i)\bMatthews\b": "MCC",
        r"(?i)\bspice\b": "SPICE",
        r"(?i)\bgleu\b": "GLEU",
        r"(?i)\bjaccard\b": "Jaccard",
        r"(?i)\bmrr\b": "MRR",
        r"(?i)\b(hit@k|p@k)\b": "Hit@K",
        r"(?i)\bperplexity\b": "Perplexity",
        r"(?i)\bfid\b": "FID",
        r"(?i)\bpointing\s*game( score)?\b": "Pointing Game",
        r"(?i)\bdice( score)?\b": "Dice",
        # keep Sensitivity/Specificity literal; don't remap to AUROC/AUPRC.
    },
    "Fusion": {
        r"(?i)\bcross[-\s]*modal\s*(attention|fusion)\b": "Cross-attention",
        r"(?i)\bmulti[-\s]*head\s*attention\b": "Cross-attention",
        r"(?i)\bvisual[-–]\s*textual\s*alignment\b": "Cross-attention",
        r"(?i)\bvisual[-–]\s*label\s*alignment\b": "Cross-attention",
        r"(?i)\bmulti[-\s]*level\s*attention\b": "Cross-attention",
        r"(?i)\bmulti[-\s]*granular\s*knowledge\s*fusion\b": "Cross-attention",
        r"(?i)\battention\b": "Cross-attention",
        r"(?i)\bcross[-\s]*attention\b": "Cross-attention",
    },
    "RAG": {
        r"(?i)\b(bm25|faiss|chroma|retriev(al|e)|rag|vector\s*(db|store)|knn|ann|hnsw|weaviate|milvus|elastic)\b": "Yes",
    },
    "Family": {
        r"(?i)\balbef\b": "ALBEF",
        r"(?i)\bblip[-\s]?2\b": "BLIP-2",
        r"(?i)\bblip\b": "BLIP",
        r"(?i)\bflamingo\b": "Flamingo",
        r"(?i)\bllava\b": "LLaVA",
        r"(?i)\bmini[-\s]?gpt[-\s]?4|minigpt4\b": "MiniGPT-4",
        r"(?i)\binstructblip\b": "InstructBLIP",
        r"(?i)\bxraygpt\b": "XrayGPT",
    },
    "Paired": {
        r"(?i)\byes\b": "Yes",
        r"(?i)\bno\b": "No",
    },
}

# --------------------------
# Canonical tokens we want allowed immediately
# --------------------------
NEED_ALLOW = {
    "Fusion": ["Cross-attention"],
    "Objectives": ["triplet","LM","contrastive","cross-entropy","ITM","IRM"],
    "Metrics (primary)": [
        "MCC","SPICE","GLEU","Jaccard","MRR","Hit@K","Perplexity","FID","Pointing Game","Dice",
        "Sensitivity","Specificity","mIoU"
    ],
}

# --------------------------
# Main
# --------------------------
rules   = load_json(RULES_FP)
unknown = load_json(UNKNOWN_FP)

# Ensure skeleton fields exist (cover both curated and any unknown buckets)
for f in set(list(ALIAS_PATCHES.keys()) + list(unknown.keys()) + list(NEED_ALLOW.keys())):
    ensure_field(rules, f)

added_alias = 0
added_drops = 0

# 1) Apply curated alias patches (and 'drop' where canon == "")
for field, patmap in ALIAS_PATCHES.items():
    aliases = rules[field]["aliases"]
    drops   = rules[field]["drop"]
    for pat, canon in patmap.items():
        if canon == "":
            drops.append(pat)
            added_drops += 1
        else:
            aliases[pat] = canon
            added_alias += 1

# 2) Seed 'allowed' with the curated tokens we know we want
for field, toks in NEED_ALLOW.items():
    allow = set(rules[field]["allowed"])
    allow.update(toks)
    rules[field]["allowed"] = sorted(allow)

# 3) Expand 'allowed' using plausible unknowns from the audit
for field, bucket in unknown.items():
    allow = set(rules[field]["allowed"])
    # bucket is typically a dict: token -> count
    for tok, cnt in bucket.items():
        if plausible(str(tok)):
            allow.add(str(tok))
    rules[field]["allowed"] = sorted(allow)

# 4) Save back
RULES_FP.write_text(json.dumps(rules, ensure_ascii=False, indent=2), encoding="utf-8")
print(f"[OK] Rules patched: +{added_alias} aliases, +{added_drops} drop-patterns, 'allowed' expanded.")
