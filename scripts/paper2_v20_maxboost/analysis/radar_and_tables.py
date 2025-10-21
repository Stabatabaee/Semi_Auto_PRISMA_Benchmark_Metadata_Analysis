# scripts/analysis/radar_and_tables.py
import argparse, pandas as pd, numpy as np, matplotlib.pyplot as plt
from pathlib import Path

def radar(ax, categories, values, title=None):
    N = len(categories)
    angles = np.linspace(0, 2*np.pi, N, endpoint=False).tolist()
    values = values.tolist()
    values += values[:1]; angles += angles[:1]
    ax.plot(angles, values, linewidth=2)
    ax.fill(angles, values, alpha=0.15)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories)
    ax.set_yticklabels([])
    if title: ax.set_title(title, pad=12)

def main(csv, outdir):
    outdir = Path(outdir); outdir.mkdir(parents=True, exist_ok=True)

    # Load per-field performance you already generated
    perf = pd.read_csv("outputs/paper2_v20_maxboost/tables_by_model/performance_by_field__hf_Qwen_Qwen2.5-7B-Instruct.csv")
    # pick a consistent subset for radar
    radar_fields = ["Modality","Datasets (train)","Datasets (eval)","Paired","Model","Vision Enc","Lang Dec","Fusion","Objectives","RAG"]
    perf = perf[perf.Field.isin(radar_fields)].set_index("Field")

    fig = plt.figure(figsize=(9,9))
    ax = plt.subplot(111, polar=True)
    radar(ax, radar_fields, perf.loc[radar_fields, "Coverage"].values, title="Coverage by Field (Qwen2.5-7B-Instruct)")
    fig.tight_layout()
    fig.savefig(outdir/"radar__coverage_by_field.png", dpi=300); plt.close(fig)

    # Publication-style summary table from extracted metadata
    df = pd.read_csv(csv)
    table = {
        "N papers": [len(df)],
        "Any RAG present (n/%)": [f"{(df['RAG (str)'].fillna('').ne('').sum())} / {len(df)} ({100*df['RAG (str)'].fillna('').ne('').mean():.1f}%)"],
        "Any Paired text–image (n/%)": [f"{(df['Paired (str)'].eq('Yes').sum())} / {len(df)} ({100*df['Paired (str)'].eq('Yes').mean():.1f}%)"],
        "Top Modality": [df["Modality (str)"].str.split(";").explode().str.strip().value_counts().head(1).index.tolist()[0]],
        "Top Task": [df["Task (str)"].str.split(";").explode().str.strip().value_counts().head(1).index.tolist()[0]],
        "Top Vision Enc": [df["Vision Enc (str)"].str.split(";").explode().str.strip().value_counts().head(1).index.tolist()[0]],
        "Top Lang Dec": [df["Lang Dec (str)"].str.split(";").explode().str.strip().value_counts().head(1).index.tolist()[0]],
    }
    pd.DataFrame(table).to_csv(outdir/"summary_table__metadata.csv", index=False)
    print(f"[OK] radar + tables -> {outdir}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--outdir", required=True)
    args = ap.parse_args()
    main(args.csv, args.outdir)
