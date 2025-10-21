#!/usr/bin/env python3
import argparse, csv, os, pathlib, textwrap, math
from collections import Counter, defaultdict
import itertools
import json

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# ---------- helpers ----------

FIELDS = ["Vision Enc","Lang Dec","Fusion","Objectives","Task","Metrics (primary)"]

def split_multi(s):
    return [t.strip() for t in (s or "").split(",") if t and t.strip()]

def load_csv(fp):
    df = pd.read_csv(fp)
    # normalize multi-value columns to list[str]
    for col in FIELDS:
        if col in df.columns:
            df[col] = df[col].fillna("").apply(split_multi)
        else:
            df[col] = [[] for _ in range(len(df))]
    return df

def counts_from_lists(series):
    c = Counter()
    for lst in series:
        c.update(lst)
    return pd.DataFrame({"token": list(c.keys()), "count": list(c.values())}).sort_values("count", ascending=False)

def crosstab_from_lists(series_rows, series_cols, col_names):
    """
    Build a multi-hot cross tab between tokens from two list-valued columns.
    """
    row_tokens = sorted(set(itertools.chain.from_iterable(series_rows)))
    col_tokens = sorted(set(itertools.chain.from_iterable(series_cols)))
    grid = pd.DataFrame(0, index=row_tokens, columns=col_tokens, dtype=int)
    for rlst, clst in zip(series_rows, series_cols):
        for r in set(rlst):
            for c in set(clst):
                grid.loc[r, c] += 1
    grid.index.name = col_names[0]
    grid.columns.name = col_names[1]
    return grid

def ensure_dirs(outdir):
    outdir = pathlib.Path(outdir)
    (outdir/"tables").mkdir(parents=True, exist_ok=True)
    (outdir/"figures").mkdir(parents=True, exist_ok=True)
    (outdir/"comparison").mkdir(parents=True, exist_ok=True)
    return outdir

def save_df(df, path_csv, path_tex=None, index=False):
    path_csv = pathlib.Path(path_csv)
    df.to_csv(path_csv, index=index)
    if path_tex:
        # a simple latex export (booktabs-like)
        tex = df.to_latex(index=index, longtable=True, escape=True)
        pathlib.Path(path_tex).write_text(tex, encoding="utf-8")

def bar_figure(df_counts, xlabel, ylabel, title, out_png, out_pdf, top=None, rotate=0):
    if top is not None:
        df_counts = df_counts.head(top)
    plt.figure(figsize=(8, 4.5))
    plt.bar(df_counts.iloc[:,0], df_counts.iloc[:,1])
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(title)
    if rotate:
        plt.xticks(rotation=rotate, ha="right")
    plt.tight_layout()
    plt.savefig(out_png, dpi=300)
    plt.savefig(out_pdf)
    plt.close()

def heatmap(df, title, out_png, out_pdf):
    plt.figure(figsize=(10, 6))
    # Use imshow; avoid specifying colors per tool guidance in this environment
    data = df.values
    plt.imshow(data, aspect='auto')
    plt.xticks(range(len(df.columns)), df.columns, rotation=45, ha="right")
    plt.yticks(range(len(df.index)), df.index)
    plt.title(title)
    plt.colorbar()
    plt.tight_layout()
    plt.savefig(out_png, dpi=300)
    plt.savefig(out_pdf)
    plt.close()

def stacked_bar(df, title, xlabel, ylabel, out_png, out_pdf):
    """
    df: index = categories (x), columns = subcategories, values = counts
    """
    plt.figure(figsize=(9, 5))
    bottom = np.zeros(len(df))
    x = np.arange(len(df.index))
    for col in df.columns:
        plt.bar(df.index, df[col].values, bottom=bottom)
        bottom += df[col].values
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(out_png, dpi=300)
    plt.savefig(out_pdf)
    plt.close()

def jaccard(a, b):
    a, b = set(a), set(b)
    if not a and not b: return 1.0
    if not a or not b: return 0.0
    return len(a & b) / len(a | b)

# ---------- main pipeline ----------

def build_assets(v20_csv, outdir, v18_csv=None):
    outdir = ensure_dirs(outdir)
    df20 = load_csv(v20_csv)

    # ========== TABLES (v20) ==========
    # Counts per field
    counts = {}
    for field in FIELDS:
        cdf = counts_from_lists(df20[field]).rename(columns={"token": field})
        counts[field] = cdf
        save_df(cdf, outdir/"tables"/f"{field.lower().replace(' ','_')}_counts.csv",
                outdir/"tables"/f"{field.lower().replace(' ','_')}_counts.tex", index=False)

    # Cross-tabs (publication-friendly):
    vt = crosstab_from_lists(df20["Vision Enc"], df20["Lang Dec"], ("Vision Enc","Lang Dec"))
    save_df(vt, outdir/"tables"/"vision_enc__by__lang_dec.csv", outdir/"tables"/"vision_enc__by__lang_dec.tex")

    ot = crosstab_from_lists(df20["Objectives"], df20["Task"], ("Objectives","Task"))
    save_df(ot, outdir/"tables"/"objectives__by__task.csv", outdir/"tables"/"objectives__by__task.tex")

    ft = crosstab_from_lists(df20["Fusion"], df20["Task"], ("Fusion","Task"))
    save_df(ft, outdir/"tables"/"fusion__by__task.csv", outdir/"tables"/"fusion__by__task.tex")

    # Corpus summary table
    summary_rows = []
    summary_rows.append(("Num papers", len(df20)))
    for f in FIELDS:
        uniq = sorted(set(itertools.chain.from_iterable(df20[f])))
        summary_rows.append((f"Unique {f}", len(uniq)))
    summary_df = pd.DataFrame(summary_rows, columns=["Stat","Value"])
    save_df(summary_df, outdir/"tables"/"corpus_summary.csv", outdir/"tables"/"corpus_summary.tex", index=False)

    # ========== FIGURES (v20) ==========
    # Bars
    bar_figure(counts["Vision Enc"], "Vision Encoders", "Count",
               "Distribution of Vision Encoders (v20)",
               outdir/"figures"/"vision_enc_bar.png",
               outdir/"figures"/"vision_enc_bar.pdf", rotate=45)

    bar_figure(counts["Lang Dec"], "Language Decoders", "Count",
               "Distribution of Language Decoders (v20)",
               outdir/"figures"/"lang_dec_bar.png",
               outdir/"figures"/"lang_dec_bar.pdf", rotate=45)

    bar_figure(counts["Fusion"], "Fusion", "Count",
               "Fusion Strategies (v20)",
               outdir/"figures"/"fusion_bar.png",
               outdir/"figures"/"fusion_bar.pdf", rotate=45)

    bar_figure(counts["Objectives"], "Training Objectives", "Count",
               "Objectives (v20)",
               outdir/"figures"/"objectives_bar.png",
               outdir/"figures"/"objectives_bar.pdf", rotate=45)

    bar_figure(counts["Task"], "Task", "Count",
               "Task Distribution (v20)",
               outdir/"figures"/"task_bar.png",
               outdir/"figures"/"task_bar.pdf", rotate=45)

    bar_figure(counts["Metrics (primary)"], "Primary Metrics", "Count",
               "Primary Metrics (v20)",
               outdir/"figures"/"metrics_primary_bar.png",
               outdir/"figures"/"metrics_primary_bar.pdf", rotate=45)

    # Heatmaps
    heatmap(vt, "Vision Encoder × Language Decoder (v20)",
            outdir/"figures"/"vision_lang_heatmap.png",
            outdir/"figures"/"vision_lang_heatmap.pdf")

    heatmap(ot, "Objectives × Task (v20)",
            outdir/"figures"/"objectives_task_heatmap.png",
            outdir/"figures"/"objectives_task_heatmap.pdf")

    heatmap(ft, "Fusion × Task (v20)",
            outdir/"figures"/"fusion_task_heatmap.png",
            outdir/"figures"/"fusion_task_heatmap.pdf")

    # Objectives stacked-by-task (v20)
    stacked_bar(ot.T.T, "Objectives by Task (v20)", "Task", "Paper Count",
                outdir/"figures"/"objectives_by_task_stacked.png",
                outdir/"figures"/"objectives_by_task_stacked.pdf")

    # ---------- COMPARISON (v18 vs v20), optional ----------
    if v18_csv:
        df18 = load_csv(v18_csv)
        comp_dir = outdir/"comparison"

        def token_set(df, field):
            return set(itertools.chain.from_iterable(df[field]))

        # Delta counts per field
        for f in FIELDS:
            c18 = counts_from_lists(df18[f]).set_index("token")
            c20 = counts_from_lists(df20[f]).set_index("token")
            all_tokens = sorted(set(c18.index) | set(c20.index))
            comp = pd.DataFrame(index=all_tokens)
            comp["v18"] = c18["count"].reindex(all_tokens).fillna(0).astype(int)
            comp["v20"] = c20["count"].reindex(all_tokens).fillna(0).astype(int)
            comp["delta"] = comp["v20"] - comp["v18"]
            comp = comp.sort_values(["delta","v20"], ascending=[False, False])
            save_df(comp.reset_index().rename(columns={"index":"token"}),
                    comp_dir/f"{f.lower().replace(' ','_')}_delta.csv",
                    comp_dir/f"{f.lower().replace(' ','_')}_delta.tex",
                    index=False)

        # Jaccard overlaps
        jac_rows = []
        for f in FIELDS:
            j = jaccard(token_set(df18,f), token_set(df20,f))
            jac_rows.append((f, j))
        jac_df = pd.DataFrame(jac_rows, columns=["Field","JaccardOverlap"])
        save_df(jac_df, comp_dir/"token_jaccard.csv", comp_dir/"token_jaccard.tex", index=False)

        # Heatmap difference: Vision×Lang (v20 - v18)
        vt18 = crosstab_from_lists(df18["Vision Enc"], df18["Lang Dec"], ("Vision Enc","Lang Dec"))
        # align shapes
        rows = sorted(set(vt.index) | set(vt18.index))
        cols = sorted(set(vt.columns) | set(vt18.columns))
        vt_aligned = vt.reindex(index=rows, columns=cols).fillna(0).astype(int)
        vt18_aligned = vt18.reindex(index=rows, columns=cols).fillna(0).astype(int)
        diff = (vt_aligned - vt18_aligned)
        save_df(diff, comp_dir/"vision_enc__by__lang_dec_diff.csv", comp_dir/"vision_enc__by__lang_dec_diff.tex")
        heatmap(diff, "Δ (v20 − v18) Vision×Lang",
                comp_dir/"vision_lang_heatmap_delta.png",
                comp_dir/"vision_lang_heatmap_delta.pdf")

    # ---------- README ----------
    readme = textwrap.dedent(f"""
    # v20 Assets

    This folder contains publication-ready tables (CSV + LaTeX) and figures (PNG + PDF) built from:
    - v20 CSV: `{v20_csv}`
    {'- v18 CSV (for comparison): `' + str(v18_csv) + '`' if v18_csv else ''}

    ## Tables
    - `tables/corpus_summary.(csv|tex)`
    - `tables/vision_enc_counts.(csv|tex)`
    - `tables/lang_dec_counts.(csv|tex)`
    - `tables/fusion_counts.(csv|tex)`
    - `tables/objectives_counts.(csv|tex)`
    - `tables/task_counts.(csv|tex)`
    - `tables/metrics_(primary)_counts.(csv|tex)`
    - `tables/vision_enc__by__lang_dec.(csv|tex)`
    - `tables/objectives__by__task.(csv|tex)`
    - `tables/fusion__by__task.(csv|tex)`

    ## Figures
    - `figures/vision_enc_bar.(png|pdf)`
    - `figures/lang_dec_bar.(png|pdf)`
    - `figures/fusion_bar.(png|pdf)`
    - `figures/objectives_bar.(png|pdf)`
    - `figures/task_bar.(png|pdf)`
    - `figures/metrics_primary_bar.(png|pdf)`
    - `figures/vision_lang_heatmap.(png|pdf)`
    - `figures/objectives_task_heatmap.(png|pdf)`
    - `figures/fusion_task_heatmap.(png|pdf)`
    - `figures/objectives_by_task_stacked.(png|pdf)`

    ## Comparison (if v18 provided)
    - `comparison/*_delta.(csv|tex)` — token count deltas per field
    - `comparison/token_jaccard.(csv|tex)` — set-overlap scores
    - `comparison/vision_enc__by__lang_dec_diff.(csv|tex)` — cross-tab deltas
    - `comparison/vision_lang_heatmap_delta.(png|pdf)` — heatmap of deltas
    """).strip()
    (outdir/"README.md").write_text(readme + "\n", encoding="utf-8")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("v20_csv", help="Path to v20 ensemble.csv")
    ap.add_argument("--outdir", default="outputs/v20_assets", help="Output directory")
    ap.add_argument("--v18_csv", default=None, help="Optional path to v18 ensemble.csv for comparison")
    args = ap.parse_args()
    build_assets(args.v20_csv, args.outdir, args.v18_csv)

if __name__ == "__main__":
    main()
