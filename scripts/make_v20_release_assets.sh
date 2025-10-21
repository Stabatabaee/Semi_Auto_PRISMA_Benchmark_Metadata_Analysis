#!/usr/bin/env bash
set -euo pipefail

: "${ENSEMBLE_DIR:?Set ENSEMBLE_DIR (your v20 run dir)}"
V20_CSV="$ENSEMBLE_DIR/ensemble.csv"
OUTDIR="outputs/v20_assets"

# Optional: set V18_ENSEMBLE to include comparisons
V18_CSV="${V18_ENSEMBLE:-}"

echo "Building v20 assets from: $V20_CSV"
if [[ -n "${V18_CSV}" ]]; then
  echo "Including v18 comparison from: $V18_CSV"
  python scripts/v20_make_assets.py "$V20_CSV" --outdir "$OUTDIR" --v18_csv "$V18_CSV"
else
  python scripts/v20_make_assets.py "$V20_CSV" --outdir "$OUTDIR"
fi

echo "Done. See $OUTDIR (tables/, figures/, comparison/)."
