#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
scripts/ensemble_v20.py

Fuse per-paper outputs from multiple models (PRIME-20 style) into a single JSON per paper.
- Input: a run dir with <paper>__openai_*.json, <paper>__anthropic_*.json, <paper>__hf_*.json
- Output: new run dir outputs/runs/<timestamp>_v20_ensemble/<paper>.json

Fusion policy (per field, excluding "File"):
  1) Drop "Not reported"; canonicalize lightweight aliases.
  2) If a value has >= min_votes (default 2) → choose it.
  3) Else prefer candidates that match field-specific evidence regexes.
  4) Else pick the longest non-empty candidate (tie→lexicographic).
"""

from __future__ import annotations
import argparse
import datetime as dt
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Any

PRIME_KEYS = [
    "File", "Modality", "Datasets (train)", "Datasets (eval)",
    "Paired", "VLM?", "Model", "Family", "Class", "Task",
    "Vision Enc", "Lang Dec", "Fusion", "Objectives",
    "RAG", "Metrics (primary)",
]

YESNO_FIELDS = {"Paired", "RAG", "VLM?"}

# Light aliasing/canonicalization (expand as needed)
CANON_MAP = {
    "iu x ray": "IU-Xray",
    "iu-xray": "IU-Xray",
    "iu x-ray": "IU-Xray",
    "mimic cxr": "MIMIC-CXR",
    "mimic-cxr": "MIMIC-CXR",
    "openi": "Open-i",
    "open-i": "Open-i",
    "chestx-ray14": "ChestX-ray14",
    "cvt-21": "CvT-21",
    "cvt": "CvT",
    "vit": "ViT",
    "swin": "Swin",
    "ce": "cross-entropy",
}

DATASET_PAT = re.compile(
    r'\b('
    r'MIMIC[- ]?CXR|MIMIC|IU[- ]?X[- ]?ray|Open[- ]?i|CheXpert|PadChest|VinDr[- ]?CXR|VinDr|'
    r'RSNA(?:[- ]?(?:Pneumonia|CXR))?|ChestX[- ]?ray[- ]?14|NIH(?:[- ]?14)?|MS[- ]?CXR|'
    r'Shenzhen|Montgomery|BRAX|COVIDx|ZGT(?: hospital)?|Ziekenhuisgroep Twente|SIIM(?:[- ]?ACR)?'
    r')\b', re.I)

VISION_MODEL_PAT = re.compile(
    r'\b('
    r'DenseNet(?:-\d+)?|ResNet(?:-\d+)?|ViT[-A-Z0-9]*|Swin[-A-Z0-9]*|CvT(?:-\d+)?|CLIP|ALBEF|BLIP[- ]?2|LLaVA|Flamingo'
    r')\b', re.I)

LANG_MODEL_PAT = re.compile(
    r'\b('
    r'Bi[- ]?LSTM|LSTM|GRU|BERT|GPT[- ]?2|GPT[- ]?3(?:\.5)?|T5|LLaMA(?:[- ]?\d+[Bb])?|DistilGPT2|Transformer'
    r')\b', re.I)

FUSION_PAT = re.compile(
    r'\b('
    r'cross[- ]?attention|co[- ]?attention|multi[- ]?head attention|late fusion|early fusion|gated'
    r')\b', re.I)

OBJ_PAT = re.compile(
    r'\b('
    r'contrastive|MLM|NSP|cross[- ]?entropy|CE\b|RL\b|ITM|triplet loss|label smoothing'
    r')\b', re.I)

def canon_yesno(field: str, val: str) -> str:
    if field not in YESNO_FIELDS:
        return val
    s = (val or "").strip().lower()
    if s in {"yes","y","true","1"}: return "Yes"
    if s in {"no","n","false","0"}: return "No"
    if not s or "not reported" in s or s in {"n/a","na","unknown"}: return "Not reported"
    return "Not reported"

def canon_value(raw: str) -> str:
    if not raw: return ""
    s = raw.strip().strip(",.;").lower()
    s = CANON_MAP.get(s, s)
    # capitalize canonical tokens
    if s in {"iu-xray","mimic-cxr","open-i","chestx-ray14","cvt","cvt-21","vit","swin"}:
        return CANON_MAP.get(s, s).replace("-", "-")
    # fix CE → cross-entropy inside comma lists
    s = re.sub(r'\bce\b', 'cross-entropy', s)
    return s

def restore_title(val: str) -> str:
    # simple title-casing for known dataset tokens; otherwise return as-is with basic casing
    if not val: return val
    x = val
    x = x.replace("iu-xray", "IU-Xray").replace("mimic-cxr","MIMIC-CXR").replace("open-i","Open-i")
    x = x.replace("chestx-ray14","ChestX-ray14").replace("cvt","CvT").replace("cvt-21","CvT-21")
    x = x.replace("vit","ViT").replace("swin","Swin")
    # de-duplicate commas
    x = ", ".join([p.strip() for p in x.split(",") if p.strip()])
    return x

def matches_vocab(field: str, s: str) -> bool:
    if not s: return False
    if field in {"Datasets (train)", "Datasets (eval)"}:
        return bool(DATASET_PAT.search(s))
    if field == "Vision Enc":
        return bool(VISION_MODEL_PAT.search(s))
    if field == "Lang Dec":
        return bool(LANG_MODEL_PAT.search(s))
    if field == "Fusion":
        return bool(FUSION_PAT.search(s))
    if field == "Objectives":
        return bool(OBJ_PAT.search(s))
    return False

def choose_candidate(field: str, candidates: List[str], min_votes: int) -> str:
    # 1) drop Not reported and empty
    vals = [v for v in candidates if v and v.lower() != "not reported"]
    if not vals:
        return "Not reported"

    # 2) canonicalize for voting
    canons = [canon_value(v) for v in vals]
    counts = Counter(canons)
    winner, votes = counts.most_common(1)[0]
    if votes >= min_votes:
        return restore_title(winner)

    # 3) prefer evidence-matching vocab candidates
    evid = [v for v in vals if matches_vocab(field, v)]
    if evid:
        # pick the most frequent among evidence-matching; tie-break by length then lexicographic
        evid_counts = Counter([canon_value(v) for v in evid])
        best = sorted(evid, key=lambda v: (-evid_counts[canon_value(v)], -len(v), v.lower()))[0]
        return restore_title(canon_value(best))

    # 4) fallback: longest non-empty (stable)
    best = sorted(vals, key=lambda v: (-len(v), v.lower()))[0]
    return restore_title(canon_value(best))

def normalize_yesno_fields(rec: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(rec)
    for f in YESNO_FIELDS:
        out[f] = canon_yesno(f, out.get(f, "Not reported"))
    return out

def main():
    ap = argparse.ArgumentParser(description="Fuse per-paper outputs into PRIME-20 style ensemble.")
    ap.add_argument("--run-dir", required=True, help="Baseline run dir with per-model JSONs")
    ap.add_argument("--out-suffix", default="_v20_ensemble", help="Suffix for new run dir")
    ap.add_argument("--min-votes", type=int, default=2, help="Votes needed to accept a value (2=majority of 3)")
    args = ap.parse_args()

    run_dir = Path(args.run_dir).resolve()
    assert run_dir.exists(), f"Run dir not found: {run_dir}"

    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = run_dir.parent / f"{run_dir.name}{args.out_suffix}_{stamp}"
    out_dir.mkdir(parents=True, exist_ok=True)

    # group files by paper stem (before __)
    per_paper: Dict[str, List[Path]] = defaultdict(list)
    for p in run_dir.glob("*.json"):
        stem = p.stem.split("__")[0]
        per_paper[stem].append(p)

    n_papers = 0
    for paper, files in per_paper.items():
        # collect field values across models
        pool: Dict[str, List[str]] = {k: [] for k in PRIME_KEYS}
        for fp in files:
            try:
                rec = json.loads(fp.read_text(encoding="utf-8"))
            except Exception:
                continue
            for k in PRIME_KEYS:
                pool[k].append(rec.get(k, "Not reported"))

        fused: Dict[str, Any] = {}
        fused["File"] = paper
        for k in PRIME_KEYS:
            if k == "File":
                continue
            fused[k] = choose_candidate(k, pool[k], min_votes=args.min_votes)

        fused = normalize_yesno_fields(fused)

        (out_dir / f"{paper}.json").write_text(json.dumps(fused, ensure_ascii=False, indent=2), encoding="utf-8")
        n_papers += 1

    # run meta
    (out_dir / "run_meta.json").write_text(json.dumps({
        "source_run_dir": str(run_dir),
        "timestamp": stamp,
        "policy": {
            "min_votes": args.min_votes,
            "tie_breakers": ["regex-vocab preference", "longest non-empty", "lexicographic"],
            "canon_rules": list(CANON_MAP.items()),
        },
        "prime_keys": PRIME_KEYS,
    }, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps({"ensemble_dir": str(out_dir), "papers_fused": n_papers}, indent=2))

if __name__ == "__main__":
    main()
