# scripts/analysis/circular_maps.py
import argparse, pandas as pd, numpy as np, matplotlib.pyplot as plt
from pathlib import Path
from _common import multi_to_list

def arcbar(ax, start, extent, r0, r1, label=None):
    from matplotlib.patches import Wedge
    w = Wedge(center=(0,0), r=r1, theta1=np.degrees(start), theta2=np.degrees(start+extent),
              width=(r1-r0), ec="white")
    ax.add_patch(w)
    if label:
        ang = start + extent/2
        x = (r1+0.02)*(np.cos(ang)); y=(r1+0.02)*(np.sin(ang))
        ax.text(x, y, label, ha="center", va="center", rotation=np.degrees(ang),
                rotation_mode='anchor', fontsize=8)

def circular_distribution(df, major_col, minor_col, out_png):
    # Build counts for (major -> minor)
    major = df[major_col].fillna("").astype(str).map(multi_to_list)
    minor = df[minor_col].fillna("").astype(str).map(multi_to_list)

    pairs = []
    for M, m in zip(major, minor):
        for mm in m or ["(none)"]:
            for MM in M or ["(none)"]:
                pairs.append((MM, mm))
    crosstab = pd.DataFrame(pairs, columns=[major_col, minor_col]).value_counts().reset_index(name="n")

    majors = crosstab[major_col].unique().tolist()
    totals = crosstab.groupby(major_col)["n"].sum().reindex(majors)
    frac_major = totals / totals.sum()

    # Plot
    fig, ax = plt.subplots(figsize=(10,10), subplot_kw=dict(polar=True))
    start = 0.0
    for M in majors:
        extent = 2*np.pi*frac_major.loc[M]
        arcbar(ax, start, extent, 0.75, 1.00, label=f"{M} ({int(totals.loc[M])})")

        sub = crosstab[crosstab[major_col]==M]
        sub = sub.sort_values("n", ascending=False)
        sub_frac = sub["n"]/sub["n"].sum()

        sub_start = start
        for _,row in sub.iterrows():
            sub_extent = extent * (row["n"]/sub["n"].sum())
            arcbar(ax, sub_start, sub_extent, 0.45, 0.74, label=f"{row[minor_col]} ({row['n']})")
            sub_start += sub_extent

        start += extent

    ax.set_axis_off()
    ax.set_ylim(0,1.05)
    fig.tight_layout()
    fig.savefig(out_png, dpi=300)
    plt.close(fig)

def main(csv, outdir):
    outdir = Path(outdir); outdir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(csv)

    # a) Task x Modality (like your circular example)
    circular_distribution(df, "Task (str)", "Modality (str)", outdir/"circular__Task_by_Modality.png")

    # b) Objectives x Family
    circular_distribution(df, "Objectives (str)", "Family (str)", outdir/"circular__Objectives_by_Family.png")

    print(f"[OK] circular figures -> {outdir}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--outdir", required=True)
    args = ap.parse_args()
    main(args.csv, args.outdir)
