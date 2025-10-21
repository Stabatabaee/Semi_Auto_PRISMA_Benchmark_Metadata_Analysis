#!/usr/bin/env python3
import csv, json, pathlib, re, argparse, sys

ROOT   = pathlib.Path(".")
FIELDS = ["File","Modality","Datasets (train)","Datasets (eval)","Paired","VLM?","Model",
          "Family","Class","Task","Vision Enc","Lang Dec","Fusion","Objectives","RAG","Metrics (primary)"]

def split_tokens(v):
    if v is None: return []
    if isinstance(v, list): return v
    # split on comma/semicolon/slash
    return [p.strip() for p in re.split(r"[,/;]", str(v)) if p.strip()]

def row_to_pred(row):
    pred = {}
    for f in FIELDS:
        cell = row.get(f, "")
        toks = split_tokens(cell)
        # store as list for multi-valued fields; keep as string if single and not obviously list-like
        pred[f] = toks if len(toks) > 1 else (toks[0] if toks else "")
    return pred

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True, help="Path to a v22 CSV (strict/hybrid)")
    ap.add_argument("--outdir", required=True, help="Directory to write JSON voters")
    ap.add_argument("--tag", default="", help="Short tag to embed in filename (e.g., v22_strict)")
    args = ap.parse_args()

    csv_path = pathlib.Path(args.csv)
    outdir   = pathlib.Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    n=0
    with open(csv_path, newline="", encoding="utf-8") as f:
        R = csv.DictReader(f)
        # require at least File column
        if "File" not in R.fieldnames:
            print(f"[err] CSV missing 'File' column: {csv_path}", file=sys.stderr)
            sys.exit(2)
        for row in R:
            stem = pathlib.Path(row["File"]).stem or row["File"].strip()
            pred = row_to_pred(row)
            # create a synthetic “model tag” suffix so different voters don’t overwrite each other
            suffix = args.tag.strip() or "v22"
            # name format: <file_stem>__consensus_<tag>.json (same pattern as other voters)
            fp = outdir / f"{stem}__consensus_{suffix}.json"
            fp.write_text(json.dumps(pred, ensure_ascii=False, indent=2), encoding="utf-8")
            n += 1
    print(f"[OK] Wrote {n} voter JSONs to {outdir}")

if __name__ == "__main__":
    main()
