#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Co-occurrence network from PRISMA metadata
- Positive PMI edge weights
- Community coloring (greedy modularity)
- FancyArrow edges (no LineCollection warning)
- Adaptive labels; exports PNG/SVG + nodes/edges CSV
- Optional interactive HTML via pyvis (robust in headless envs)
"""

import argparse, itertools, math, pathlib, collections, statistics
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt

# Optional interactive export
try:
    from pyvis.network import Network  # type: ignore
    HAVE_PYVIS = True
except Exception:
    HAVE_PYVIS = False

PALETTE = [
    "#2563eb","#db2777","#059669","#f59e0b","#7c3aed",
    "#0ea5e9","#ef4444","#10b981","#a855f7","#eab308",
    "#14b8a6","#f97316"
]

def tokenize(s):
    if pd.isna(s) or not str(s).strip():
        return []
    return [x.strip() for x in str(s).split(";") if x.strip()]

def build_pairs(row, columns):
    tokens = []
    for c in columns:
        col = f"{c} (str)" if f"{c} (str)" in row.index else c
        tokens.extend(tokenize(row.get(col, "")))
    tokens = sorted(set(tokens))
    return list(itertools.combinations(tokens, 2))

def pmi_weight(count_ij, count_i, count_j, N):
    pij = count_ij / N
    pi  = count_i / N
    pj  = count_j / N
    return max(0.0, math.log2((pij + 1e-12) / (pi * pj + 1e-12)))

def build_graph(extracted_csv: pathlib.Path, fields, min_node_freq=4, min_edge_weight=0.6):
    df = pd.read_csv(extracted_csv)

    pair_counts = collections.Counter()
    node_counts = collections.Counter()

    for _, row in df.iterrows():
        paper_tokens = set()
        for c in fields:
            col = f"{c} (str)" if f"{c} (str)" in df.columns else c
            for t in tokenize(row.get(col, "")):
                paper_tokens.add(t)
        for t in paper_tokens:
            node_counts[t] += 1
        for a, b in build_pairs(row, fields):
            if a == b: 
                continue
            pair_counts[tuple(sorted((a, b)))] += 1

    keep_nodes = {n for n, c in node_counts.items() if c >= min_node_freq}
    N = max(1, len(df))

    G = nx.Graph()
    for n in keep_nodes:
        G.add_node(n, freq=node_counts[n])

    for (a, b), cij in pair_counts.items():
        if a not in keep_nodes or b not in keep_nodes:
            continue
        w = pmi_weight(cij, node_counts[a], node_counts[b], N)
        if w >= min_edge_weight:
            G.add_edge(a, b, weight=w, count=cij)

    return G

def draw_graph(G: nx.Graph, outdir: pathlib.Path):
    outdir.mkdir(parents=True, exist_ok=True)
    if G.number_of_nodes() == 0:
        print("[warn] Network empty after pruning; try lowering thresholds.")
        return

    # communities
    comms = list(nx.community.greedy_modularity_communities(G))
    color_map = {}
    for i, com in enumerate(sorted(comms, key=len, reverse=True)):
        color = PALETTE[i % len(PALETTE)]
        for n in com:
            color_map[n] = color

    freqs = [G.nodes[n].get("freq", 1) for n in G.nodes]
    med_f = statistics.median(freqs) if freqs else 1
    node_sizes  = [8 + 2.0 * math.sqrt(G.nodes[n].get("freq", 1)) for n in G.nodes]
    node_colors = [color_map.get(n, "#94a3b8") for n in G.nodes]
    edge_widths = [0.6 + 2.8 * G.edges[e]["weight"] for e in G.edges]
    edge_alphas = [min(0.12 + 0.45 * G.edges[e]["weight"], 0.65) for e in G.edges]

    # stable layout
    k = 0.52 / math.sqrt(max(1, G.number_of_nodes()))
    pos = nx.spring_layout(G, seed=42, k=k, iterations=200)

    fig = plt.figure(figsize=(18, 13), facecolor="white")
    ax = plt.gca(); ax.set_facecolor("white")

    # draw edges with FancyArrowPatches to use connectionstyle without warnings
    nx.draw_networkx_edges(
        G, pos,
        width=edge_widths, alpha=edge_alphas, edge_color="#475569",
        arrows=True, arrowstyle='-', min_source_margin=0, min_target_margin=0,
        connectionstyle="arc3,rad=0.085"
    )

    nx.draw_networkx_nodes(
        G, pos,
        node_size=[s * 48 for s in node_sizes],
        node_color=node_colors,
        linewidths=0.9, edgecolors="#ffffff"
    )

    labels_primary   = {n: n for n in G.nodes if G.nodes[n].get("freq", 1) >= med_f}
    labels_secondary = {n: n for n in G.nodes if n not in labels_primary}

    nx.draw_networkx_labels(
        G, pos, labels=labels_primary,
        font_size=11, font_weight="semibold", font_color="#111827",
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.9, boxstyle="round,pad=0.25")
    )
    if labels_secondary:
        nx.draw_networkx_labels(
            G, pos, labels=labels_secondary,
            font_size=9, font_color="#111827",
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.75, boxstyle="round,pad=0.18")
        )

    import matplotlib.patches as mpatches
    handles = []
    for i, com in enumerate(sorted(comms, key=len, reverse=True)[:6]):
        handles.append(mpatches.Patch(color=PALETTE[i % len(PALETTE)],
                                      label=f"Theme {i+1} (n={len(com)})"))
    if handles: 
        plt.legend(handles=handles, frameon=False, loc="upper left")

    plt.axis("off"); plt.tight_layout()
    svg = outdir / "network__cooc_weighted.svg"
    png = outdir / "network__cooc_weighted.png"
    plt.savefig(svg, bbox_inches="tight")
    plt.savefig(png, dpi=600, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Network → {svg}\n[OK] Network → {png}")

    # Tables
    pd.DataFrame(
        [{"node": n, "freq": G.nodes[n].get("freq", 0), "community_color": color_map.get(n, "#94a3b8")}
         for n in G.nodes]
    ).to_csv(outdir / "network_nodes.csv", index=False)
    pd.DataFrame(
        [{"source": u, "target": v, "weight": d.get("weight", 0.0), "count": d.get("count", 0)}
         for u, v, d in G.edges(data=True)]
    ).to_csv(outdir / "network_edges.csv", index=False)
    print(f"[OK] Nodes CSV → {outdir/'network_nodes.csv'}")
    print(f"[OK] Edges CSV → {outdir/'network_edges.csv'}")

    # Interactive (robust headless export)
    if HAVE_PYVIS:
        try:
            net = Network(height="900px", width="100%", bgcolor="#ffffff", font_color="#111827",
                          notebook=False, directed=False, cdn_resources="in_line")
            net.barnes_hut(gravity=-2200, central_gravity=0.25, spring_length=180,
                           spring_strength=0.03, damping=0.42)
            for n, d in G.nodes(data=True):
                net.add_node(
                    n, label=n, title=f"freq={d.get('freq',0)}",
                    color=color_map.get(n, "#94a3b8"),
                    size=10 + 2.2 * math.sqrt(d.get('freq', 1))
                )
            for u, v, d in G.edges(data=True):
                net.add_edge(u, v, value=1 + 6 * d.get("weight", 0.1), opacity=0.5, color="#64748b")
            html = outdir / "network__cooc_interactive.html"
            net.write_html(str(html), notebook=False)   # ← no template/render error
            print(f"[OK] Interactive network → {html}")
        except Exception as e:
            print(f"[warn] pyvis export skipped: {e}")
    else:
        print("[skip] pyvis not installed → interactive HTML not written (pip install pyvis)")

def main(extracted_csv: str, outdir: str, min_node_freq: int, min_edge_weight: float):
    fields = [
        "Modality","Datasets (train)","Datasets (eval)","Task",
        "Vision Enc","Lang Dec","Fusion","Objectives","RAG","Model","Family"
    ]
    G = build_graph(pathlib.Path(extracted_csv), fields,
                    min_node_freq=min_node_freq, min_edge_weight=min_edge_weight)
    draw_graph(G, pathlib.Path(outdir))

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="outputs/paper2_v20_maxboost/analysis_qwen_best/extracted_metadata__qwen_best.csv")
    ap.add_argument("--outdir", default="outputs/paper2_v20_maxboost/analysis_qwen_best/plots")
    ap.add_argument("--min-node-freq", type=int, default=4, help="drop nodes that appear in < N papers")
    ap.add_argument("--min-edge-weight", type=float, default=0.6, help="drop edges with PMI < x")
    args = ap.parse_args()
    main(args.csv, args.outdir, args.min_node_freq, args.min_edge_weight)
