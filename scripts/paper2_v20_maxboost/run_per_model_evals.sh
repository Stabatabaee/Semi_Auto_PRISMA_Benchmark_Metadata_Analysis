#!/usr/bin/env bash
set -euo pipefail

mkdir -p outputs/paper2_v20_maxboost/reval_by_model
for RUN in outputs/archive/v18/*/run; do
  NAME=$(basename "$(dirname "$RUN")")
  OUT="outputs/paper2_v20_maxboost/reval_by_model/eval_${NAME}.json"
  echo "[eval] $NAME -> $OUT"
  PRED_DIR="$RUN" OUT_JSON="$OUT" \
    python scripts/paper2_v20_maxboost/ensemble_union_reval.py
done

python scripts/paper2_v20_maxboost/make_tables_by_model.py
