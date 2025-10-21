# -*- coding: utf-8 -*-
from __future__ import annotations
import json
from pathlib import Path
from typing import Dict, Tuple, List

FIELDS = [
    "File", "Modality", "Datasets (train)", "Datasets (eval)",
    "Paired", "VLM?", "Model", "Family", "Class", "Task",
    "Vision Enc", "Lang Dec", "Fusion", "Objectives", "RAG",
    "Metrics (primary)"
]

def load_json(path: Path) -> Dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def field_metrics(pred: Dict, gold: Dict) -> Dict[str, Dict[str, float]]:
    """
    Returns availability, coverage (conditional accuracy), and yield per field for a single (pred, gold) pair.
    - availability: 1 if pred != "Not reported"
    - coverage:    correct@available  (only when gold != 'Not reported')
    - yield:       correct over all items (including gold 'Not reported' allowed to be 'Not reported')
    """
    stats = {}
    for k in FIELDS:
        p = str(pred.get(k, "Not reported"))
        g = str(gold.get(k, "Not reported"))

        available = 1.0 if p != "Not reported" else 0.0
        correct = 1.0 if p == g else 0.0
        # coverage only counts when information exists in gold
        denom_cov = 1.0 if g != "Not reported" else 0.0
        coverage = (1.0 if (denom_cov and p == g) else 0.0) if denom_cov else None
        # yield counts correctness over all (including if both are Not reported)
        yield_ = 1.0 if p == g else 0.0

        stats[k] = {
            "available": available,
            "coverage": coverage if coverage is not None else -1.0,  # mark N/A as -1
            "yield": yield_
        }
    return stats

def aggregate(metrics_list: List[Dict[str, Dict[str, float]]]) -> Dict[str, Dict[str, float]]:
    """
    Mean across files; coverage ignores -1 entries.
    """
    out = {k: {"available": 0.0, "coverage": 0.0, "coverage_n": 0, "yield": 0.0} for k in FIELDS}
    for m in metrics_list:
        for k in FIELDS:
            out[k]["available"] += m[k]["available"]
            if m[k]["coverage"] >= 0:
                out[k]["coverage"] += m[k]["coverage"]
                out[k]["coverage_n"] += 1
            out[k]["yield"] += m[k]["yield"]
    n = float(len(metrics_list) or 1.0)
    for k in FIELDS:
        out[k]["available"] /= n
        out[k]["yield"] /= n
        if out[k]["coverage_n"] > 0:
            out[k]["coverage"] = out[k]["coverage"] / float(out[k]["coverage_n"])
        else:
            out[k]["coverage"] = -1.0  # N/A
        del out[k]["coverage_n"]
    return out

def evaluate_directory(pred_dir: Path, gold_dir: Path) -> Dict:
    """
    Expects pred_dir to contain model outputs named <file_id>.json
    and gold_dir to contain gold files named <file_id>.json.
    We pair by the overlapping file stems.
    """
    pred_files = {p.stem: p for p in pred_dir.glob("*.json")}
    gold_files = {g.stem: g for g in gold_dir.glob("*.json")}
    common = sorted(set(pred_files).intersection(gold_files))

    metrics_all = []
    per_file = {}
    for fid in common:
        pred = load_json(pred_files[fid])
        gold = load_json(gold_files[fid])
        m = field_metrics(pred, gold)
        metrics_all.append(m)
        per_file[fid] = m

    agg = aggregate(metrics_all) if metrics_all else {}
    return {"n_files": len(common), "per_file": per_file, "aggregate": agg}
