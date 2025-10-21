#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
scripts/plot_v18_run.py

Generate paper-ready plots from eval_all_models_<tag>.json:
- Heatmaps (coverage & yield) fields × models
- Macro bars: mean availability/coverage/yield per model
- Radar plots per model on key fields
- Gap counts: available==1 & coverage==0 by field per model

Saves PNG (300 dpi) + optional PDF (vector) into outputs/figures/<tag>/
"""

from __future__ import annotations
import argparse
import json
from pathlib import Path
from typing import Dict, Any, List, Tuple
import math

import numpy as np
import matplotlib
matplotlib.use("Agg")  # headless
import matplotlib.pyplot as plt

FIELDS = [
    "Modality", "Datasets (train)", "Datasets (eval)",
    "Paired", "VLM?", "Model", "Family", "Class", "Task",
    "Vision Enc", "Lang Dec", "Fusion", "Objectives",
    "RAG", "Metrics (primary)",
]
FAVORED = ["Fusion", "Model", "Vision Enc", "Lang Dec", "Objectives", "Datasets (train)", "Datasets (eval)"]

def load_eval(fp: Path) -> Dict[str, Any]:
    data = json.loads(fp.read_text(encoding="utf-8"))
    assert "groups" in data, "Bad eval JSON: missing 'groups'"
    return data

def get_triplet(d: Dict[str, Any], field: str) -> Tuple[float,float,float]:
    x = d.get(field, {})
    a = float(x.get("available", 0.0))
    c = float(x.get("coverage", 0.0))
    y = float(x.get("yield", 0.0))
    return a, c, y

def ensure_dir(p: Path): p.mkdir(parents=True, exist_ok=True)

def plot_heatmap(matrix: np.ndarray, row_labels: List[str], col_labels: List[str],
                 title: str, out_png: Path, vmin=0.0, vmax=1.0):
    fig, ax = plt.subplots(figsize=(1.2*len(col_labels)+2, 0.42*len(row_labels)+2))
    im = ax.imshow(matrix, aspect="auto", vmin=vmin, vmax=vmax)
    ax.set_xticks(np.arange(len(col_labels)))
    ax.set_xticklabels(col_labels, rotation=45, ha="right")
    ax.set_yticks(np.arange(len(row_labels)))
    ax.set_yticklabels(row_labels)
    ax.set_title(title)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.set_ylabel("score", rotation=-90, va="bottom")
    fig.tight_layout()
    fig.savefig(out_png, dpi=300)
    plt.close(fig)

def plot_macro_bars(models: List[str], avail: List[float], cov: List[float], yld: List[float], out_png: Path):
    x = np.arange(len(models))
    width = 0.25
    fig, ax = plt.subplots(figsize=(max(6, 1.3*len(models)), 4.5))
    ax.bar(x - width, avail, width, label="availability")
    ax.bar(x,          cov,   width, label="coverage")
    ax.bar(x + width,  yld,   width, label="yield")
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=20, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("mean score")
    ax.set_title("Macro means across fields (excl. File)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_png, dpi=300)
    plt.close(fig)

def plot_radar(field_vals: Dict[str, float], title: str, out_png: Path):
    labels = FAVORED
    values = [max(0.0, field_vals.get(k, 0.0)) for k in labels]
    # Close the polygon
    labels_cycle = labels + [labels[0]]
    values_cycle = values + [values[0]]

    angles = np.linspace(0, 2*math.pi, len(labels_cycle), endpoint=False)
    fig = plt.figure(figsize=(5.5, 5.5))
    ax = plt.subplot(111, polar=True)
    ax.plot(angles, values_cycle, linewidth=2)
    ax.fill(angles, values_cycle, alpha=0.15)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_yticks([0.25, 0.5, 0.75, 1.0])
    ax.set_ylim(0, 1.0)
    ax.set_title(title, y=1.08)
    fig.tight_layout()
    fig.savefig(out_png, dpi=300)
    plt.close(fig)

def plot_gap_bars(models: List[str], per_model_field_counts: Dict[str, Dict[str, int]], out_png: Path):
    # stacked bars by field order FIELDS
    x = np.arange(len(models))
    fig, ax = plt.subplots(figsize=(max(7, 1.5*len(models)), 5.0))
    bottoms = np.zeros(len(models))
    for field in FIELDS:
        vals = [per_model_field_counts.get(m, {}).get(field, 0) for m in models]
        ax.bar(x, vals, bottom=bottoms, label=field)
        bottoms += np.array(vals, dtype=float)
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=20, ha="right")
    ax.set_ylabel("gap count (# papers with available==1 & coverage==0)")
    ax.set_title("Gap counts by model (stacked by field)")
    ax.legend(fontsize=8, ncol=2, frameon=False)
    fig.tight_layout()
    fig.savefig(out_png, dpi=300)
    plt.close(fig)

def main():
    ap = argparse.ArgumentParser(description="Plot journal-ready figures for PRIME-v18 eval.")
    ap.add_argument("--eval-json", required=True, help="outputs/tables/eval_all_models_<tag>.json")
    ap.add_argument("--out-dir", default="outputs/figures", help="where to save figures")
    ap.add_argument("--tag", default=None, help="override tag (otherwise derived from eval filename)")
    ap.add_argument("--also-pdf", action="store_true", help="also save PDF vector versions")
    args = ap.parse_args()

    data = load_eval(Path(args.eval_json))
    tag = args.tag or Path(args.eval_json).stem.replace("eval_all_models_", "")
    fig_dir = Path(args.out_dir) / tag
    ensure_dir(fig_dir)

    # 1) matrices for heatmaps
    models = list(data["groups"].keys())
    cov_mat = np.zeros((len(FIELDS), len(models)))
    yld_mat = np.zeros((len(FIELDS), len(models)))
    macro_av, macro_cov, macro_yld = [], [], []

    for j, m in enumerate(models):
        agg = data["groups"][m]["aggregate"]
        # macro means (exclude File)
        avs, covs, ylds = [], [], []
        for f in FIELDS:
            a, c, y = get_triplet(agg, f)
            avs.append(a)
            covs.append(0.0 if c == -1.0 else c)
            ylds.append(0.0 if y == -1.0 else y)
            cov_mat[FIELDS.index(f), j] = 0.0 if c == -1.0 else c
            yld_mat[FIELDS.index(f), j] = 0.0 if y == -1.0 else y
        macro_av.append(sum(avs)/len(avs))
        macro_cov.append(sum(covs)/len(covs))
        macro_yld.append(sum(ylds)/len(ylds))

    # Heatmaps
    plot_heatmap(cov_mat, FIELDS, models, "Coverage heatmap (fields × models)",
                 fig_dir / "v18_heatmap_coverage.png")
    plot_heatmap(yld_mat, FIELDS, models, "Yield heatmap (fields × models)",
                 fig_dir / "v18_heatmap_yield.png")

    # Macro bars
    plot_macro_bars(models, macro_av, macro_cov, macro_yld,
                    fig_dir / "v18_macro_means.png")

    # Radar plots per model on favored fields (use coverage)
    for m in models:
        agg = data["groups"][m]["aggregate"]
        vals = {}
        for f in FAVORED:
            a, c, y = get_triplet(agg, f)
            vals[f] = 0.0 if c == -1.0 else c
        plot_radar(vals, f"{m} — coverage (favored fields)", fig_dir / f"v18_radar_{m}.png")

    # Gap counts
    per_model_field_counts: Dict[str, Dict[str, int]] = {}
    for m in models:
        counts = {f: 0 for f in FIELDS}
        pf = data["groups"][m].get("per_file", {})
        for _file, d in pf.items():
            for f in FIELDS:
                if f in d:
                    a = float(d[f].get("available", 0.0))
                    c = float(d[f].get("coverage", 0.0))
                    if a == 1.0 and c == 0.0:
                        counts[f] += 1
        per_model_field_counts[m] = counts

    plot_gap_bars(models, per_model_field_counts, fig_dir / "v18_gap_counts_stacked.png")

    # Optional PDFs
    if args.also_pdf:
        for png in fig_dir.glob("*.png"):
            pdf = png.with_suffix(".pdf")
            img = matplotlib.image.imread(png)
            h, w = img.shape[0], img.shape[1]
            fig = plt.figure(figsize=(w/100, h/100))
            plt.axis("off")
            plt.imshow(img)
            fig.savefig(pdf, dpi=300, bbox_inches="tight", pad_inches=0)
            plt.close(fig)

    print(json.dumps({
        "fig_dir": str(fig_dir),
        "artifacts": sorted([p.name for p in fig_dir.glob("*.png")]),
    }, indent=2))

if __name__ == "__main__":
    main()
