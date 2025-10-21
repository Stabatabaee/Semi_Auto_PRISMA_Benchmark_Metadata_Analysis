#!/usr/bin/env python3
"""
Patch / (re)build mapping rules with robust, permanent aliases & drops.

Goals:
- Be permissive by default (allow-all for most fields) so coverage doesn't crater.
- Normalize common near-misses via regex aliases (Task, Metrics, Family, Enc/Dec, Model, Datasets, Objectives).
- Keep science-safe: no gold leakage; only canonicalization/normalization.
- Idempotent & resilient: auto-repair malformed JSON; --force-skeleton to start clean; backup on write.
- Optional --strict mode to enforce curated 'allowed' sets if/when you want whitelists.

Usage:
  python scripts/paper2_v20_maxboost/patch_rules_aliases.py
  python scripts/paper2_v20_maxboost/patch_rules_aliases.py --force-skeleton
  python scripts/paper2_v20_maxboost/patch_rules_aliases.py --strict
"""

import argparse
import json
import pathlib
import re
import shutil
import sys
from typing import Dict, Any, List

RULES_DEFAULT = "outputs/paper2_v20_maxboost/mapping/rules.v4.7.merged.json"

FIELDS_ALL = [
    "Modality","Datasets (train)","Datasets (eval)","Paired","VLM?","Model",
    "Family","Class","Task","Vision Enc","Lang Dec","Fusion","Objectives","RAG","Metrics (primary)"
]

# -----------------------------
# Aliases (regex -> canonical)
# -----------------------------

ALIASES_FAMILY = {
    r"(?i)\bblip\s*2\b": "BLIP-2",
    r"(?i)\bblip\b": "BLIP",
    r"(?i)\bmini\s*[- ]?gpt\s*[- ]?4\b": "MiniGPT-4",
    r"(?i)\bllava(\s*1\.5)?\b": "LLaVA",
    r"(?i)\binstruct\s*blip\b": "InstructBLIP",
    r"(?i)\bflamingo\b": "Flamingo",
    r"(?i)\balbef\b": "ALBEF",
    r"(?i)\bbiomed\s*clip\b": "CLIP",
    r"(?i)\bgpt4o\b": "Transformer",  # modeling family, used in evaluator enc/dec inference
}

ALIASES_VENC = {
    r"(?i)\bresnet[- ]?(18|34|50|101|152)\b": "ResNet50",
    r"(?i)\bdense\s*net(121)?\b": "DenseNet",
    r"(?i)\bopen\s*clip\b": "CLIP",
    r"(?i)\bclip\b": "CLIP",
    r"(?i)\b(siglip|eva[- ]?clip)\b": "CLIP",
    r"(?i)\bvit([- ]?b|[- ]?l|[- ]?h)?\b": "ViT",
    r"(?i)\bvision\s*transformer\b": "ViT",
    r"(?i)\bdino[v]?\s*2?\b": "ViT",
    r"(?i)\b(mae|rad[- ]?dino|cvt|git)\b": "ViT",
    r"(?i)\bswin(\s*transformer)?\b": "Swin",
    r"(?i)\bspatial\s*transformer\b": "ViT",
    r"(?i)\bcvt\b": "CvT",
}

ALIASES_LDEC = {
    r"(?i)\bbert(\s*[- ]?base)?\b": "BERT",
    r"(?i)\bpubmed\s*bert\b": "BERT",
    r"(?i)\bclinical\s*bert\b": "BERT",
    r"(?i)\bbioclinical\s*bert\b": "BERT",
    r"(?i)\broberta|deberta\b": "BERT",
    r"(?i)\bdistil\s*gpt(2)?\b": "GPT-2",
    r"(?i)\b(opt|gpt[- ]?3|gpt[- ]?4|t5|longformer|idefics|gemma|qwen2(\.5)?)\b": "Transformer",
    r"(?i)\btransformer(\s*\[.*\])?\b": "Transformer",
    r"(?i)\b(llama|vicuna|llama3)\b": "LLaMA",
    r"(?i)\bhierarchical\s*lstm\b": "LSTM",
    r"(?i)\bstacked\s*lstm\b": "LSTM",
    r"(?i)\bgru\b": "GRU",
}

ALIASES_MODEL = {
    # encoder/decoder hints that gold model catalogs often include as canons
    r"(?i)\bresnet[- ]?(50|101|152)\b": "ResNet50",
    r"(?i)\bdense\s*net(121)?\b": "DenseNet",
    r"(?i)\bclip\b": "CLIP",
    r"(?i)\bopen\s*clip\b": "CLIP",
    r"(?i)\bvit\b": "ViT",
    r"(?i)\bvision\s*transformer\b": "ViT",
    r"(?i)\bswin(\s*transformer)?\b": "Swin",
    r"(?i)\bcvt\b": "CvT",
    r"(?i)\brad[- ]?dino\b": "ViT",
    r"(?i)\bvi[tT]-[BLH]\b": "ViT",
    # vlm families appear as "Model" labels in some gold sets
    r"(?i)\bblip\s*2\b": "BLIP-2",
    r"(?i)\bblip\b": "BLIP",
    r"(?i)\bmini\s*[- ]?gpt\s*[- ]?4\b": "MiniGPT-4",
    r"(?i)\bllava\b": "LLaVA",
    r"(?i)\binstruct\s*blip\b": "InstructBLIP",
    r"(?i)\bxraygpt\b": "XrayGPT",
    r"(?i)\bvicuna(\s*[- ]?7b)?\b": "LLaMA",
}

ALIASES_OBJECTIVES = {
    r"(?i)\bitm\b": "ITM",
    r"(?i)\b(itc|clip\s*loss|contrastive(\s*learning)?|cross[- ]?modal\s*alignment)\b": "contrastive",
    r"(?i)\btriplet(\s*margin)?\s*loss\b": "contrastive",
}

ALIASES_METRICS = {
    # n-gram / retrieval-ish metrics
    r"(?i)\bcider[- ]?d?\b": "CIDEr",
    r"(?i)\brouge[- ]?(1|2|l)\b": "ROUGE",
    r"(?i)\brouge[- ]?l\b": "ROUGE-L",
    r"(?i)\bbleu[- ]?(1|2|3|4)\b": "BLEU",
    r"(?i)\bspice\b": "SPICE",
    r"(?i)\bbertscore\b": "BERTScore",
    r"(?i)\bhit@k|p@k\b": "Hit@K",
    r"(?i)\bmrr\b": "MRR",
    # classification / segmentation
    r"(?i)\bacc(uracy)?\b": "Accuracy",
    r"(?i)\bauroc?\b": "AUC",
    r"(?i)\bf1(\s*[- ]?score)?\b": "F1",
    r"(?i)\bmcc|matthews\b": "Matthews",
    r"(?i)\bdice( score)?\b": "Dice",
    r"(?i)\bm(i|)ou\b": "mIoU",
    r"(?i)\bjaccard\b": "Jaccard",
    # misc
    r"(?i)\bperplexity\b": "Perplexity",
    r"(?i)\bfid\b": "FID",
    r"(?i)\bpointing\s*game( score)?\b": "Pointing Game",
}

ALIASES_TASK = {
    # VQA & QA
    r"(?i)\b(vqa|visual\s*question\s*answering|question\s*answering)\b": "VQA",
    # Captioning / Report generation
    r"(?i)\b(image\s*caption(ing)?|caption(ing)?)\b": "Image captioning",
    r"(?i)\b(report|impression)\s*(generation|writing|synthesis)\b": "Report generation",
    r"(?i)\b(impression\s*generation)\b": "Impression generation",
    # Retrieval
    r"(?i)\b(retrieval|report\s*retrieval|image\s*-\s*report\s*retrieval|case\s*retrieval)\b": "Retrieval",
    # Grounding / segmentation / detection / classification
    r"(?i)\b(visual\s*grounding|grounding|phrase\s*grounding|referring\s*expression)\b": "Visual grounding",
    r"(?i)\b(segmentation|semantic\s*segmentation|instance\s*segmentation|masking)\b": "Semantic segmentation",
    r"(?i)\b(detection|lesion\s*detection|object\s*detection)\b": "Detection",
    r"(?i)\b(classification|diagnostic\s*classification|diagnosis\s*classification)\b": "Diagnostic classification",
}

# Common CXR & medical datasets (train/eval) to stabilize Modality* and Datasets*
ALIASES_DATASETS = {
    r"(?i)\bmimic[-\s]*cxr\b": "MIMIC-CXR",
    r"(?i)\bchexpert\b": "CheXpert",
    r"(?i)\bopen[-\s]*i\b|\bopeni\b": "OpenI",
    r"(?i)\bnih\s*chestx[-\s]*ray\b|\bchestx[-\s]*ray14\b": "NIH ChestX-ray",
    r"(?i)\brsna\s*pneumonia\b": "RSNA Pneumonia",
    r"(?i)\bpadchest\b": "PadChest",
    r"(?i)\bvinbig\b": "VinBig",
    r"(?i)\bref(l|)acx\b": "ReflacX",
    r"(?i)\bchestx[-\s]*ray\b|\bcxr\b": "ChestX-ray",
    r"(?i)\bluna\b|\blidc\b|\bdeeplesion\b": "CT collection",
    r"(?i)\bct2rep\b": "CT2Rep",
}

# --------------------------------
# Drops (blacklist regex patterns)
# --------------------------------
DROPS_COMMON = [
    r"(?i)^\s*(not\s*reported|not\s*stated|n/?a|none|unknown|unspecified|missing|no\s*data)\s*$",
    r"^\s*$",
    r"^\d+$",
    r"\]$",
]

ADD_DROPS: Dict[str, List[str]] = {
    "Vision Enc": DROPS_COMMON,
    "Model":      DROPS_COMMON + [r"(?i)^\s*not\s*reported\s*$"],
    "Lang Dec":   DROPS_COMMON,
    "Task":       DROPS_COMMON,
    "Metrics (primary)": DROPS_COMMON + [r"(?i)\bchexpert\b"],  # dataset posing as metric
    "Paired":     [r"(?i)^\s*not\s*reported\s*$"],
}

# --------------------------------
# Allow-list strategy
# --------------------------------
# Permissive (default): clear allowed[] so we don't drop valid-but-not-yet-cataloged tokens.
# Strict (optional --strict): curated allow-lists below.
STRICT_ALLOWED = {
    "Family": ["ALBEF","BLIP","BLIP-2","Flamingo","LLaVA","MiniGPT-4","InstructBLIP","XrayGPT","CLIP","Transformer"],
    "Vision Enc": ["CLIP","ViT","ResNet50","DenseNet","Swin","CvT"],
    "Lang Dec": ["BERT","GPT-2","Transformer","LLaMA","LSTM","GRU"],
    "Objectives": ["ITM","contrastive"],
    "Metrics (primary)": [
        "CIDEr","ROUGE","ROUGE-1","ROUGE-2","ROUGE-L",
        "BLEU","BLEU-1","BLEU-2","BLEU-3","BLEU-4",
        "BERTScore","Accuracy","AUC","F1","Matthews",
        "Hit@K","MRR","Perplexity","FID","Pointing Game","Dice","SPICE","Jaccard","mIoU"
    ],
    # Leave Task/Datasets/Model permissive even in strict mode unless you really want to freeze vocab.
}

# -----------------------------
# JSON repair helpers
# -----------------------------
def try_load_json(p: pathlib.Path) -> Any:
    """Try to load JSON; do a couple of targeted repairs if it fails."""
    txt = p.read_text(encoding="utf-8")

    # Fix a common bug: dangling BLEU alias without value
    if '"(?i)\\bbleu[- ]?(1|2|3|4)\\b":' in txt and '"(?i)\\bbleu[- ]?(1|2|3|4)\\b": "BLEU",' not in txt:
        txt = txt.replace('"(?i)\\bbleu[- ]?(1|2|3|4)\\b":', '"(?i)\\bbleu[- ]?(1|2|3|4)\\b": "BLEU",')

    # Remove trailing commas before } or ]
    txt = re.sub(r',\s*([}\]])', r'\1', txt)

    return json.loads(txt)

def ensure_field_spec(R: Dict[str, Any], field: str) -> Dict[str, Any]:
    spec = R.setdefault(field, {})
    spec.setdefault("allowed", [])
    spec.setdefault("aliases", {})
    spec.setdefault("drop", [])
    return spec

def merge_aliases(spec: Dict[str, Any], aliases: Dict[str, str]) -> None:
    out = spec.setdefault("aliases", {})
    out.update(aliases)

def merge_drops(spec: Dict[str, Any], drops: List[str]) -> None:
    cur = spec.setdefault("drop", [])
    for pat in drops:
        if pat not in cur:
            cur.append(pat)

# -----------------------------
# Main
# -----------------------------
def main():
    ap = argparse.ArgumentParser(description="Patch mapping rules with permanent, robust aliases/drops.")
    ap.add_argument("--rules", default=RULES_DEFAULT, help="Path to rules JSON")
    ap.add_argument("--out", default=None, help="Optional output path (default: overwrite in-place)")
    ap.add_argument("--force-skeleton", action="store_true", help="Ignore existing file and seed a clean skeleton")
    ap.add_argument("--strict", action="store_true", help="Enable curated allow-lists (default is permissive/allow-all)")
    args = ap.parse_args()

    rp = pathlib.Path(args.rules)
    if args.force_skeleton or not rp.exists():
        R = {f: {"allowed": [], "aliases": {}, "drop": []} for f in FIELDS_ALL}
    else:
        try:
            R = try_load_json(rp)
        except Exception as e:
            print(f"[warn] rules JSON malformed: {e}")
            print("[info] Rebuilding clean skeleton (use --force-skeleton to suppress this message).")
            R = {f: {"allowed": [], "aliases": {}, "drop": []} for f in FIELDS_ALL}

    # Backup when overwriting in-place
    outp = pathlib.Path(args.out) if args.out else rp
    if args.out is None and rp.exists():
        shutil.copy2(rp, rp.with_suffix(rp.suffix + ".bak"))

    # Ensure all fields exist
    for f in FIELDS_ALL:
        ensure_field_spec(R, f)

    # ---- Merge aliases ----
    merge_aliases(R["Family"], ALIASES_FAMILY)
    merge_aliases(R["Vision Enc"], ALIASES_VENC)
    merge_aliases(R["Lang Dec"], ALIASES_LDEC)
    merge_aliases(R["Model"], ALIASES_MODEL)
    merge_aliases(R["Objectives"], ALIASES_OBJECTIVES)
    merge_aliases(R["Metrics (primary)"], ALIASES_METRICS)
    merge_aliases(R["Task"], ALIASES_TASK)
    # Datasets appear in both train/eval
    merge_aliases(R["Datasets (train)"], ALIASES_DATASETS)
    merge_aliases(R["Datasets (eval)"],  ALIASES_DATASETS)

    # ---- Merge drops ----
    for field, drops in ADD_DROPS.items():
        merge_drops(R[field], drops)

    # ---- Allow-list strategy ----
    if args.strict:
        # Enforce curated allow-lists where defined
        for field, allowed in STRICT_ALLOWED.items():
            spec = ensure_field_spec(R, field)
            # de-dup
            seen = set(spec["allowed"])
            for tok in allowed:
                if tok not in seen:
                    spec["allowed"].append(tok); seen.add(tok)
    else:
        # Permissive: clear allow-lists that are known to harm recall if too tight
        for f in ["Task","Metrics (primary)","Datasets (train)","Datasets (eval)",
                  "Model","Family","Vision Enc","Lang Dec","Objectives"]:
            R[f]["allowed"] = []

    # Write out
    outp.parent.mkdir(parents=True, exist_ok=True)
    with open(outp, "w", encoding="utf-8") as f:
        json.dump(R, f, indent=2, ensure_ascii=False)

    print("Patched rules ->", outp)
    if not args.strict:
        print("[info] Permissive mode: cleared allow-lists for key fields (better recall/coverage).")
    else:
        print("[info] Strict mode: curated allow-lists enforced for selected fields.")

if __name__ == "__main__":
    main()
