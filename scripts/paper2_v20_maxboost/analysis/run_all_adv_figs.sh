#!/usr/bin/env bash
set -euo pipefail

CSV="outputs/paper2_v20_maxboost/analysis_qwen_best/extracted_metadata__qwen_best.csv"
OUTDIR="outputs/paper2_v20_maxboost/analysis_qwen_best/adv_figures"

mkdir -p "$OUTDIR"

echo "[1/5] Concept map…"
python scripts/paper2_v20_maxboost/analysis/concept_map.py --csv "$CSV" --outdir "$OUTDIR"

echo "[2/5] Circular maps…"
python scripts/paper2_v20_maxboost/analysis/circular_maps.py --csv "$CSV" --outdir "$OUTDIR"

echo "[3/5] Radar + summary tables…"
python scripts/paper2_v20_maxboost/analysis/radar_and_tables.py --csv "$CSV" --outdir "$OUTDIR"

echo "[4/5] Topic model + network…"
python scripts/paper2_v20_maxboost/analysis/topic_network.py --csv "$CSV" --outdir "$OUTDIR"

echo "[5/5] Done. Figures @ $OUTDIR"
