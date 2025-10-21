#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
scripts/run_benchmark.py

Multi-LLM schema-locked extraction harness for Paper 2 (per-study).
- Reads PRIME prompt from configs/prompts/prime_extraction_v1.txt
- Iterates over data/snippets/*.txt (configurable via --glob/--max-docs)
- Optional retrieval: assemble higher-recall context from Chroma index (PRIME-v18 style)
- Queries: OpenAI, Anthropic, HuggingFace (local/weights)
- Coerces output to JSON (brace-scan), normalizes to PRIME 16-field schema
- Ensures "File" == study stem for evaluator pairing
- Writes one JSON per (study, model) into a timestamped run dir
- On parse/validation issues, writes *.invalid.txt and *.error.json for forensics
- Maintains outputs/runs/latest symlink (absolute target)
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from types import SimpleNamespace

# Adapters & utils
from src.adapters import (
    LLMConfig,
    OpenAIAdapter,
    AnthropicAdapter,
    HFAdapter,
)
from src.adapters.base import coerce_json_text

# ---------------- Prompt loading ---------------- #

def load_prompt(prompt_path: Path) -> str:
    if not prompt_path.exists():
        raise FileNotFoundError(f"Prompt file not found: {prompt_path}")
    return prompt_path.read_text(encoding="utf-8").strip()

# ---------------- Normalization ---------------- #

PLACEHOLDER_STRINGS = {
    "<Yes | No | Not reported>",
    "<CT | CXR | MRI | multimodal | Not reported>",
    "<comma-separated names or Not reported>",
    "<specific model name(s) or Not reported>",
    "<Transformer | ALBEF | BLIP-2 | LLaVA | Flamingo | etc. | Not reported>",
    "<Report generation | Impression generation | Diagnostic classification | Not reported>",
    "<task type | Not reported>",
    "<ViT | Swin | ResNet | CLIP | etc. | Not reported>",
    "<BERT | GPT-2 | LLaMA | T5 | etc. | Not reported>",
    "<cross-attention | co-attention | late fusion | early fusion | gated | Not reported>",
    "<comma-separated: contrastive | MLM | NSP | cross-entropy | RL | ITM | etc. | Not reported>",
    "<comma-separated: BLEU | ROUGE | CIDEr | METEOR | RadGraph | CheXbert | AUC | F1 | RadCliQ | BERTScore | etc. | Not reported>",
    "<string identifier if provided or Not reported>",
}

YESNO_FIELDS = {"Paired", "RAG", "VLM?"}

PRIME_KEYS = [
    "File", "Modality", "Datasets (train)", "Datasets (eval)",
    "Paired", "VLM?", "Model", "Family", "Class", "Task",
    "Vision Enc", "Lang Dec", "Fusion", "Objectives",
    "RAG", "Metrics (primary)",
]

def _looks_like_placeholder(val: str) -> bool:
    s = (val or "").strip()
    if not s:
        return False
    if s in PLACEHOLDER_STRINGS:
        return True
    return s.startswith("<") and s.endswith(">")

def normalize_field(k: str, v: Any) -> str:
    if v is None:
        return "Not reported"
    if isinstance(v, str):
        s = v.strip()
        if not s:
            return "Not reported"
        # Strip accidental outer quotes
        if (s.startswith('"') and s.endswith('"')) or (s.startswith("'") and s.endswith("'")):
            s = s[1:-1].strip()
        # Placeholder scaffolds → Not reported
        if _looks_like_placeholder(s):
            return "Not reported"
        # Strict canonicalization for Yes/No fields
        if k in YESNO_FIELDS:
            low = s.lower()
            if low in {"yes", "y", "true", "1"}:
                return "Yes"
            if low in {"no", "n", "false", "0"}:
                return "No"
            if "not reported" in low or low in {"n/a", "na", "unknown"}:
                return "Not reported"
            return "Not reported"
        return s.strip().strip(",.;")
    return str(v)

def normalize_record(obj: Dict[str, Any]) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for k in PRIME_KEYS:
        out[k] = normalize_field(k, obj.get(k))
    return out

# ---------------- Evidence + constrained-inference enricher ---------------- #
# Canonicalization maps + patterns (datasets, metrics, objectives)

DATASET_CANON: Dict[str, str] = {
    # CXR staples
    r'\b(?:mimic[- ]?cxr|mimic)\b': "MIMIC-CXR",
    r'\b(?:iu[- ]?x[- ]?ray|iu[- ]?xray|iu[- ]?xr|open[- ]?i|openi|open[- ]?I)\b': "IU X-ray",
    r'\bchexpert\+?\b': "CheXpert",
    r'\bvin(?:dr)?[- ]?cxr\b': "VinDr-CXR",
    r'\bpadchest\b': "PadChest",
    r'\brsna(?:[- ]?(?:pneumonia|cxr))?\b': "RSNA Pneumonia",
    r'\b(?:chestx[- ]?ray[- ]?14|nih(?:[- ]?14)?|nih dataset)\b': "ChestX-ray14",
    r'\bms[- ]?cxr[- ]?t?\b': "MS-CXR",
    r'\bshenzhen\b': "Shenzhen",
    r'\bmontgomery\b': "Montgomery",
    r'\b(?:zgt(?: hospital)?|ziekenhuisgroep twente)\b': "ZGT hospital",
    # non-CXR but sometimes mentioned for pretraining/auxiliary
    r'\bcoco\b': "COCO",
    r'\bimagenet\b': "ImageNet",
}
DATASET_PAT = re.compile('(' + '|'.join(p.strip(r'\b') for p in DATASET_CANON.keys()) + ')', re.I)

METRICS_CANON: Dict[str, str] = {
    r'\bbleu(?:[- ]?\d+)?\b': "BLEU",
    r'\brouge(?:[- ]?(?:l|1|2))?\b': "ROUGE",
    r'\bcider(?:[- ]?d)?\b': "CIDEr",
    r'\bmeteor\b': "METEOR",
    r'\bbert[- ]?score\b': "BERTScore",
    r'\brad[- ]?graph\b': "RadGraph",
    r'\bchexbert\b': "CheXbert",
    r'\bradcliq\b': "RadCliQ",
    r'\bf1[- ]?score?\b': "F1",
    r'\bauc(?:[- ]?roc)?\b': "AUC",
}
METRICS_PAT = re.compile('(' + '|'.join(p.strip(r'\b') for p in METRICS_CANON.keys()) + ')', re.I)

OBJECTIVE_CANON: Dict[str, str] = {
    r'\bx(?:e|ent)\b': "cross-entropy",
    r'\bcross[- ]?entropy\b': "cross-entropy",
    r'\bnll\b': "cross-entropy",
    r'\bitm\b': "ITM",
    r'\bmlm\b': "MLM",
    r'\bnsp\b': "NSP",
    r'\bcontrastive\b': "contrastive",
    r'\btriplet[- ]?loss\b': "triplet loss",
    r'\brl\b': "RL",
    r'\blabel[- ]?smoothing\b': "label smoothing",
}
OBJ_PAT = re.compile('(' + '|'.join(p.strip(r'\b') for p in OBJECTIVE_CANON.keys()) + ')', re.I)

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

MOD_PAT = re.compile(
    r'\b('
    r'CT|MRI|CXR|X[- ]?ray|Chest X[- ]?ray|radiograph|radiography|multimodal'
    r')\b', re.I)

PAIRED_HINTS = re.compile(
    r'(associated (radiology )?reports|paired (image[- ]?text|data)|'
    r'trained on .* images? .* and .* reports|'
    r'(report generation|free[- ]?text) trained using images? and reports?|'
    r'corresponding radiology reports)',
    re.I)

VLM_HINTS = re.compile(
    r'(vision[- ]?language|multimodal|image[- ]?text|'
    r'vision encoder .* (language|text) (decoder|model)|'
    r'image features .* (decoder|LM))', re.I)

CROSS_ATT_HINTS = re.compile(
    r'(cross[- ]?attention between (image|visual) and (text|language)|'
    r'keys?\/values? from image .* queries? from text|'
    r'co[- ]?attention)', re.I)

RAG_HINTS = re.compile(
    r'(retrieve|retrieval|retriever|RAG|knowledge base|external (memory|KB|database)|search (API|index)|FAISS|Elasticsearch)',
    re.I)

def _dedup_join(items):
    seen, out = set(), []
    for x in items:
        k = (x or "").strip()
        if not k:
            continue
        if k.lower() not in seen:
            seen.add(k.lower()); out.append(k)
    return ", ".join(out) if out else None

def _canon_join(found_list: List[str], mapping: Dict[str, str]) -> Optional[str]:
    """Map regex hits to canonical labels and dedup."""
    if not found_list:
        return None
    outs, seen = [], set()
    for t in found_list:
        s = (t or "").lower()
        canon = None
        for pat, lab in mapping.items():
            if re.search(pat, s, flags=re.I):
                canon = lab
                break
        if canon and canon.lower() not in seen:
            seen.add(canon.lower())
            outs.append(canon)
    return ", ".join(outs) if outs else None

def _canon_modality(s: str) -> str:
    s = s.lower()
    # order matters: detect explicit names first
    if "multimodal" in s:
        return "multimodal"
    if "ct" in s or "computed tomography" in s:
        return "CT"
    if "mri" in s or "magnetic resonance" in s:
        return "MRI"
    if "cxr" in s or "x-ray" in s or "x ray" in s or "chest x-ray" in s or "radiograph" in s or "radiography" in s:
        return "CXR"
    return "Not reported"

def enrich_with_inference(obj: Dict[str, Any], context: str) -> Dict[str, Any]:
    """
    Fill only fields that are 'Not reported' using:
      - literal matches (datasets, model names, metrics terms), and
      - constrained inferences when the paper clearly implies them.
    Never overwrite a field that already has a concrete value.

    Surgical nudges added:
      - Paired -> Yes when paired image–text/report pairing is present, or in report-generation with known image–report datasets.
      - Fusion -> cross-attention when VLM + Vision Enc + Lang Dec in report generation.
      - RAG -> No when no retrieval/KB/search/memory evidence is present.
    """
    ctx = context or ""
    out = dict(obj)

    # ----- DATASETS (canonicalized) -----
    ds_hits = DATASET_PAT.findall(ctx)
    ds_canon = _canon_join(ds_hits, DATASET_CANON)
    for key in ("Datasets (train)", "Datasets (eval)"):
        if out.get(key, "Not reported") == "Not reported" and ds_canon:
            out[key] = ds_canon

    # ----- MODALITY -----
    if out.get("Modality", "Not reported") == "Not reported":
        mm = MOD_PAT.findall(ctx)
        if mm:
            out["Modality"] = _canon_modality(" ".join(mm))

    # ----- Vision Enc / Lang Dec -----
    if out.get("Vision Enc", "Not reported") == "Not reported":
        v = _dedup_join(VISION_MODEL_PAT.findall(ctx))
        if v: out["Vision Enc"] = v
    if out.get("Lang Dec", "Not reported") == "Not reported":
        l = _dedup_join(LANG_MODEL_PAT.findall(ctx))
        if l: out["Lang Dec"] = l

    # ----- Model (pairing signal) -----
    if out.get("Model", "Not reported") == "Not reported":
        m_vision = _dedup_join(VISION_MODEL_PAT.findall(ctx)) or ""
        m_lang = _dedup_join(LANG_MODEL_PAT.findall(ctx)) or ""
        if m_vision and m_lang:
            out["Model"] = f"{m_vision.split(',')[0]}, {m_lang.split(',')[0]}"
        elif m_vision:
            out["Model"] = m_vision

    # ----- Family -----
    if out.get("Family", "Not reported") == "Not reported":
        if re.search(r'\b(ViT|Swin|CvT|Transformer)\b', ctx, re.I):
            out["Family"] = "Transformer"

    # ----- Fusion (direct evidence first) -----
    if out.get("Fusion", "Not reported") == "Not reported":
        if CROSS_ATT_HINTS.search(ctx):
            out["Fusion"] = "cross-attention"
        else:
            f = _dedup_join(FUSION_PAT.findall(ctx))
            if f: out["Fusion"] = f

    # Fusion heuristic: VLM + enc + dec + report generation -> cross-attention
    if out.get("Fusion", "Not reported") == "Not reported":
        if out.get("VLM?", "") == "Yes" \
           and out.get("Vision Enc", "Not reported") != "Not reported" \
           and out.get("Lang Dec", "Not reported") != "Not reported" \
           and "report generation" in (out.get("Class", "") or "").lower():
            out["Fusion"] = "cross-attention"

    # ----- Objectives (canonicalized) -----
    if out.get("Objectives", "Not reported") == "Not reported":
        obj_hits = OBJ_PAT.findall(ctx)
        obj_canon = _canon_join(obj_hits, OBJECTIVE_CANON)
        if obj_canon:
            out["Objectives"] = obj_canon

    # ----- Metrics (primary) (canonicalized) -----
    if out.get("Metrics (primary)", "Not reported") == "Not reported":
        met_hits = METRICS_PAT.findall(ctx)
        met_canon = _canon_join(met_hits, METRICS_CANON)
        if met_canon:
            out["Metrics (primary)"] = met_canon

    # ----- VLM? -----
    if out.get("VLM?", "Not reported") == "Not reported":
        if VLM_HINTS.search(ctx) or (
            re.search(r'\breport generation\b', ctx, re.I) and
            (VISION_MODEL_PAT.search(ctx) or re.search(r'\bCNN|ResNet|DenseNet|ViT|Swin|CvT\b', ctx, re.I)) and
            (LANG_MODEL_PAT.search(ctx) or re.search(r'\bLSTM|Bi[- ]?LSTM|Transformer|GPT|T5|BERT\b', ctx, re.I))
        ):
            out["VLM?"] = "Yes"

    # ----- Paired (explicit indicators) -----
    if out.get("Paired", "Not reported") == "Not reported":
        if PAIRED_HINTS.search(ctx):
            out["Paired"] = "Yes"

    # Paired heuristic: report generation + known image–report datasets
    if out.get("Paired", "Not reported") == "Not reported":
        ds_all = (out.get("Datasets (train)", "") + ", " + out.get("Datasets (eval)", "")).lower()
        if "report generation" in (out.get("Class", "") or "").lower() and any(
            kw in ds_all for kw in [
                "mimic-cxr", "iu x-ray", "iu-xray", "openi", "open-i",
                "vindr-cxr", "vindr", "chestx-ray14", "padchest"
            ]
        ):
            out["Paired"] = "Yes"

    # ----- RAG (surgical: default No if nothing suggests retrieval) -----
    if out.get("RAG", "Not reported") == "Not reported":
        if RAG_HINTS.search(ctx):
            out["RAG"] = "Yes"
        else:
            out["RAG"] = "No"

    return out

# ---------------- Retrieval helpers (optional) ---------------- #

def approx_token_len(s: str) -> int:
    # conservative ~ 4 chars per token
    return max(1, int(len(s) / 4))

SECTION_ORDER_DEFAULT = [
    # prioritize where datasets/metrics usually live
    "methods","dataset","data","materials",
    "architecture","implementation",
    "experiments","evaluation","results","tables","appendix","supplement",
    "discussion","abstract","introduction"
]

def assemble_context_from_index(
    paper_id: str,
    budget_tokens: int = 8000,
    section_priority: Optional[List[str]] = None,
    retrieval_k: int = 28,
) -> Optional[str]:
    """
    Pull chunks for a given paper_id from Chroma (collection='prime_v18_snippets'),
    sort by section priority, pack under budget.
    """
    try:
        import chromadb
    except Exception:
        return None

    section_priority = section_priority or SECTION_ORDER_DEFAULT
    pri_map = {sec.lower(): i for i, sec in enumerate(section_priority)}

    try:
        client = chromadb.PersistentClient(path="index/chroma")
        coll = client.get_collection("prime_v18_snippets")
    except Exception:
        return None

    # Try to fetch all chunks for this paper_id
    try:
        # Newer Chroma filters: {"paper_id": {"$eq": paper_id}}
        data = coll.get(where={"paper_id": {"$eq": paper_id}})
        docs = data.get("documents", []) or []
        metas = data.get("metadatas", []) or []
        if not docs:
            return None
    except Exception:
        return None

    # Sort by section priority then keep order within a section
    items: List[Tuple[int, str]] = []
    for doc, meta in zip(docs, metas):
        sec = (meta or {}).get("section", "") or ""
        rank = pri_map.get(sec.lower(), 999)
        items.append((rank, doc))

    items.sort(key=lambda t: t[0])
    # Pack within budget
    buf: List[str] = []
    used = 0
    for _, chunk in items:
        tlen = approx_token_len(chunk)
        if used + tlen > budget_tokens:
            break
        buf.append(chunk.strip())
        used += tlen

    return "\n\n".join(buf).strip() if buf else None

# ---------------- IO helpers ---------------- #

def gather_snippets(glob_pattern: str = "*.txt") -> List[Path]:
    snip_dir = Path("data/snippets")
    return sorted(snip_dir.glob(glob_pattern))

def build_prompt(base_prompt: str, user_text: str) -> str:
    # Prompt file already contains INSTRUCTIONS + 16 keys; append the USER section.
    return f"{base_prompt}\n\nUSER:\n{user_text.strip()}"

# ---------------- Runner (per-study) ---------------- #

def run_one(name: str, adapter, prompt: str, out_dir: Path, ctx_text: str) -> None:
    """
    Call adapter.run(prompt), write .raw/.context, parse/normalize/save outputs,
    or emit artifacts on failure.
    """
    fn_json    = out_dir / f"{name}.json"
    fn_invalid = out_dir / f"{name}.invalid.txt"
    fn_error   = out_dir / f"{name}.error.json"
    fn_raw     = out_dir / f"{name}.raw.txt"
    fn_ctx     = out_dir / f"{name}.context.txt"

    # Persist context for forensic/debug
    try:
        fn_ctx.write_text(ctx_text or "", encoding="utf-8")
    except Exception:
        pass

    try:
        raw = adapter.run(prompt)  # may be str OR an object (e.g., LLMResponse)
        # --- normalize to plain text ---
        if isinstance(raw, str):
            raw_text = raw
        elif hasattr(raw, "text") and isinstance(raw.text, str):
            raw_text = raw.text
        elif hasattr(raw, "content") and isinstance(raw.content, str):
            raw_text = raw.content
        elif isinstance(raw, dict) and isinstance(raw.get("text"), str):
            raw_text = raw["text"]
        else:
            raw_text = str(raw)
        try:
            fn_raw.write_text(raw_text, encoding="utf-8")
        except Exception:
            pass
    except Exception as e:
        fn_error.write_text(json.dumps({"error": str(e)}, ensure_ascii=False, indent=2))
        return

    # coerce_json_text may return a dict OR (dict, raw_fragment)
    coerced = coerce_json_text(raw_text)
    if coerced is None:
        fn_invalid.write_text(raw_text)
        return

    obj = coerced[0] if isinstance(coerced, tuple) else coerced
    if not isinstance(obj, dict):
        fn_invalid.write_text(raw_text)
        return

    # Constrained inference using the context we assembled (includes surgical rules)
    enriched = enrich_with_inference(obj, ctx_text)
    norm = normalize_record(enriched)

    # Ensure PRIME "File" equals the study stem (before __model suffix)
    stem_only = fn_json.stem.split("__")[0]
    if not norm.get("File") or norm["File"] == "Not reported":
        norm["File"] = stem_only

    fn_json.write_text(json.dumps(norm, ensure_ascii=False, indent=2), encoding="utf-8")

# ---------------- Main ---------------- #

def main():
    ap = argparse.ArgumentParser(description="Run per-study multi-LLM PRIME extraction")
    ap.add_argument("--prompt", default="configs/prompts/prime_extraction_v1.txt")
    ap.add_argument("--openai-model", default=None)
    ap.add_argument("--anthropic-model", default=None)
    ap.add_argument("--hf-model", default=None)
    ap.add_argument("--glob", default="*.txt", help="Which snippets to run (e.g., '2024*.txt')")
    ap.add_argument("--max-docs", type=int, default=10, help="Limit docs (use -1 for all)")
    # retrieval
    ap.add_argument("--use-retrieval", action="store_true", help="Assemble context from Chroma index (prime_v18_snippets)")
    ap.add_argument("--context-budget-tokens", type=int, default=8000)
    ap.add_argument("--retrieval-k", type=int, default=28)  # reserved for future expansion
    ap.add_argument("--mmr-lambda", type=float, default=0.45)  # reserved for future expansion
    args = ap.parse_args()

    base_prompt = load_prompt(Path(args.prompt))

    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path("outputs/runs") / stamp
    out_dir.mkdir(parents=True, exist_ok=True)

    # Minimal run meta
    (out_dir / "run_meta.json").write_text(
        json.dumps(
            {
                "timestamp": stamp,
                "prompt_path": args.prompt,
                "prime_keys": PRIME_KEYS,
                "models": {k: v for k, v in {
                    "openai": args.openai_model,
                    "anthropic": args.anthropic_model,
                    "hf": args.hf_model
                }.items() if v},
                "glob": args.glob,
                "max_docs": args.max_docs,
                "use_retrieval": bool(args.use_retrieval),
                "context_budget_tokens": args.context_budget_tokens,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    # Collect snippets (for stems)
    snippets = gather_snippets(args.glob)
    if args.max_docs is not None and args.max_docs > 0:
        snippets = snippets[: args.max_docs]  # default small smoke test

    # -------- Instantiate adapters -------- #
    openai_adapter = None
    if args.openai_model:
        openai_cfg = LLMConfig(
            provider="openai",
            model=args.openai_model,   # e.g., "gpt-4o"
            max_tokens=4096,
            temperature=0.0,
        )
        openai_adapter = OpenAIAdapter(openai_cfg)

    anthropic_adapter = None
    if args.anthropic_model:
        anthropic_cfg = LLMConfig(
            provider="anthropic",
            model=args.anthropic_model,  # e.g., "claude-3-haiku-20240307"
            max_tokens=4096,
            temperature=0.0,
        )
        anthropic_adapter = AnthropicAdapter(anthropic_cfg)

    # HF: pass device="" so HFAdapter decides cuda/cpu internally
    hf_adapter = None
    if args.hf_model:
        hf_cfg = SimpleNamespace(
            provider="hf",
            model=args.hf_model,   # e.g., "Qwen/Qwen2.5-7B-Instruct"
            device="",             # let HFAdapter decide via torch.cuda.is_available()
            max_tokens=4096,
            temperature=0.0,
            load_8bit=False,
        )
        hf_adapter = HFAdapter(hf_cfg)

    # -------- Run per study -------- #
    for snip in snippets:
        stem = snip.stem

        if args.use_retrieval:
            ctx = assemble_context_from_index(
                paper_id=stem,
                budget_tokens=args.context_budget_tokens,
                retrieval_k=args.retrieval_k,
            )
            # Fallback to snippet text if index missing
            if not ctx:
                ctx = snip.read_text(encoding="utf-8")
        else:
            ctx = snip.read_text(encoding="utf-8")

        prompt_full = build_prompt(base_prompt, ctx)

        if openai_adapter:
            name = f"{stem}__openai_{args.openai_model}"
            run_one(name, openai_adapter, prompt_full, out_dir, ctx)

        if anthropic_adapter:
            name = f"{stem}__anthropic_{args.anthropic_model}"
            run_one(name, anthropic_adapter, prompt_full, out_dir, ctx)

        if hf_adapter:
            name = f"{stem}__hf_{args.hf_model.replace('/', '_')}"
            run_one(name, hf_adapter, prompt_full, out_dir, ctx)

    # Maintain a 'latest' symlink for convenience (absolute target to avoid double-prefix bugs)
    latest = Path("outputs/runs/latest")
    try:
        if latest.is_symlink() or latest.exists():
            latest.unlink()
        latest.symlink_to(out_dir.resolve())
    except Exception:
        pass

if __name__ == "__main__":
    main()
