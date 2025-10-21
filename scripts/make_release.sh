set -euo pipefail
ENSEMBLE_DIR="${ENSEMBLE_DIR:?set ENSEMBLE_DIR}"
cp "$ENSEMBLE_DIR/ensemble.csv" "$ENSEMBLE_DIR/ensemble.csv.prepatch.bak"
python scripts/patch_tokens_before_dedup.py "$ENSEMBLE_DIR/ensemble.csv" "$ENSEMBLE_DIR/ensemble.patched.csv"
python scripts/dedup_csv_fields.py "$ENSEMBLE_DIR/ensemble.patched.csv" "$ENSEMBLE_DIR/ensemble.csv"
python scripts/patch_run_json_to_gold.py "$ENSEMBLE_DIR"
python scripts/audit_against_gold_vocab.py "$ENSEMBLE_DIR" data/gold | tee outputs/gold_audit/final_audit.json
python scripts/make_gold_summary.py "$ENSEMBLE_DIR/ensemble.csv"
tar -czf outputs/gold_clean_run.tgz "$ENSEMBLE_DIR"
echo "Release ready: outputs/gold_clean_run.tgz"
