#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse, pathlib, textwrap, math
import pandas as pd
import networkx as nx

try:
    from networkx.drawing.nx_agraph import to_agraph
    HAVE_PGV = True
except Exception:
    HAVE_PGV = False

SEED = 7
WRAP = 18

TOP = "PRISMA VLM Metadata Extraction"
L1 = [
    "Problem Scoping",
    "Measurement Metrics",
    "Strategies & Considerations",
    "Modeling Techniques",
]
L2 = [
    "Modality","Datasets (train)","Datasets (eval)","Class","Task","RAG",
    "Objectives","Paired","Fusion","Vision Enc","Lang Dec","Model","Family","VLM?"
]

THEME = {
    "bg": "#ffffff",
    "edge": "#6b7280",
    "root": "#0ea5e9",
    "l1":   "#64748b",
    "l2":   "#334155",
    "leaf": "#111827",
}

def wrap(s, w=WRAP):
    s = f"{s}"
    return "\n".join(textwrap.wrap(s, width=w, break_long_words=True)) if len(s) > w else s

def build_graph(extracted_csv: pathlib.Path) -> nx.DiGraph:
    df = pd.read_csv(extracted_csv)

    def list_series(col):
        # prefer "<col> (str)" if present, else raw name
        real = f"{col} (str)" if f"{col} (str)" in df.columns else col
        return (df[real].fillna("")
                      .astype(str)
                      .str.split(";")
                      .apply(lambda xs: [x.strip() for x in xs if x.strip()]))

    G = nx.DiGraph()
    G.add_node(TOP, level=0)
    for n in L1:
        G.add_edge(TOP, n); G.nodes[n]["level"] = 1

    parent = {
        "Modality": "Problem Scoping",
        "Datasets (train)": "Problem Scoping",
        "Datasets (eval)": "Problem Scoping",
        "Class": "Problem Scoping",
        "Task": "Measurement Metrics",
        "RAG": "Measurement Metrics",
        "Objectives": "Measurement Metrics",
        "Paired": "Strategies & Considerations",
        "Fusion": "Strategies & Considerations",
        "VLM?": "Strategies & Considerations",
        "Vision Enc": "Modeling Techniques",
        "Lang Dec": "Modeling Techniques",
        "Model": "Modeling Techniques",
        "Family": "Modeling Techniques",
    }
    for n in L2:
        G.add_edge(parent[n], n); G.nodes[n]["level"] = 2

    # attach leaf values (top-K per field)
    for col in L2:
        counts = {}
        for xs in list_series(col):
            for x in xs:
                counts[x] = counts.get(x, 0) + 1
        cap = 24  # keep it readable
        for name, c in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:cap]:
            leaf = f"{col}:::{name}"
            G.add_edge(col, leaf, weight=c)
            G.nodes[leaf]["level"] = 3
            G.nodes[leaf]["count"] = c
    return G

def style_and_draw(G: nx.DiGraph, outdir: pathlib.Path):
    outdir.mkdir(parents=True, exist_ok=True)

    # size by hierarchy / count
    sizes = {}
    for n in G.nodes:
        lvl = G.nodes[n].get("level", 3)
        if lvl == 0: sizes[n] = 1400
        elif lvl == 1: sizes[n] = 1100 + 40 * G.out_degree(n)
        elif lvl == 2: sizes[n] = 900 + 30 * G.out_degree(n)
        else: sizes[n] = 380 + 9 * math.sqrt(G.nodes[n].get("count", 1))

    colors = {}
    for n in G.nodes:
        lvl = G.nodes[n].get("level", 3)
        colors[n] = THEME["root"] if lvl==0 else THEME["l1"] if lvl==1 else THEME["l2"] if lvl==2 else THEME["leaf"]

    labels = {}
    for n in G.nodes:
        if ":::" in n:    # ← fixed: straight quotes
            _, txt = n.split(":::", 1)
            labels[n] = wrap(txt, 16)
        else:
            labels[n] = wrap(n, 20)

    if HAVE_PGV:
        A = to_agraph(G)
        A.graph_attr.update(rankdir="TB", splines="spline", bgcolor=THEME["bg"])
        for n in A.nodes():
            nn = str(n)
            lvl = G.nodes[nn].get("level", 3)
            n.attr.update(
                shape="box" if lvl <= 2 else "ellipse",
                style="rounded,filled",
                fillcolor=colors[nn],
                fontcolor="#ffffff" if lvl <= 2 else "#0f172a",
                fontsize="10" if lvl == 3 else "12",
                penwidth="1.1",
                width=f"{max(1.0, sizes[nn]/900):.2f}",
                height=f"{max(0.5, sizes[nn]/1800):.2f}",
                label=labels[nn],
            )
        # rank constraints
        for nodes in [[TOP], L1, L2]:
            A.add_subgraph(nodes=nodes, rank="same").graph_attr.update(color="white")
        for e in A.edges():
            e.attr.update(color=THEME["edge"], penwidth="1.0", arrowsize="0.6")

        svg = outdir / "concept_map__hierarchical.svg"
        pdf = outdir / "concept_map__hierarchical.pdf"
        png = outdir / "concept_map__hierarchical.png"
        A.draw(str(svg), prog="dot")
        A.draw(str(pdf), prog="dot")
        A.draw(str(png), prog="dot", args="-Gdpi=600")
        print(f"[OK] Concept map → {svg}\n[OK] Concept map → {pdf}\n[OK] Concept map → {png}")
        return

    # fallback (no pygraphviz)
    pos = nx.spring_layout(G, seed=SEED, k=1.0)
    import matplotlib.pyplot as plt
    plt.figure(figsize=(18, 10), facecolor=THEME["bg"])
    nx.draw_networkx_edges(G, pos, alpha=0.3, width=0.8, edge_color=THEME["edge"])
    for lvl in (0,1,2,3):
        nodes = [n for n in G if G.nodes[n].get("level",3)==lvl]
        nx.draw_networkx_nodes(G, pos, nodelist=nodes,
                               node_size=[sizes[n] for n in nodes],
                               node_color=[colors[n] for n in nodes],
                               linewidths=0.8, edgecolors="#ffffff")
    nx.draw_networkx_labels(G, pos, labels=labels,
                            font_size=8, font_color="#0f172a",
                            bbox=dict(boxstyle="round,pad=0.2", fc="#ffffff", ec="none", alpha=0.9))
    out = outdir / "concept_map__hierarchical_fallback.png"
    import matplotlib.pyplot as plt
    plt.tight_layout(); plt.savefig(out, dpi=600)
    print(f"[OK] Concept map (fallback) → {out}")

def main(extracted_csv: str, outdir: str):
    G = build_graph(pathlib.Path(extracted_csv))
    style_and_draw(G, pathlib.Path(outdir))

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="outputs/paper2_v20_maxboost/analysis_qwen_best/extracted_metadata__qwen_best.csv")
    ap.add_argument("--outdir", default="outputs/paper2_v20_maxboost/analysis_qwen_best/plots")
    args = ap.parse_args()
    main(args.csv, args.outdir)
