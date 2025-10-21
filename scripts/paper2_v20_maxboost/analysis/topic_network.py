# scripts/analysis/topic_network.py
import argparse, pandas as pd, numpy as np, matplotlib.pyplot as plt, networkx as nx
from pathlib import Path
from collections import Counter
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import NMF
from _common import multi_to_list, cooc_edges, radial_positions

SEED = 13

FIELDS_FOR_TEXT = [
    "Modality (str)","Task (str)","Objectives (str)","Vision Enc (str)","Lang Dec (str)",
    "Fusion (str)","Model (str)","Family (str)","Datasets (eval) (str)","Datasets (train) (str)"
]

def build_docs(df):
    docs = []
    for _,r in df.iterrows():
        toks = []
        for c in FIELDS_FOR_TEXT:
            toks.extend(multi_to_list(str(r.get(c,""))))
        docs.append(" ; ".join(toks))
    return docs

def nmf_topics(docs, n_topics=6, n_top_terms=10):
    vec = TfidfVectorizer(token_pattern=r"[^;]+", lowercase=False)  # tokens separated by ';'
    X = vec.fit_transform(docs)
    nmf = NMF(n_components=n_topics, random_state=SEED, init="nndsvd", max_iter=400).fit(X)
    W, H = nmf.transform(X), nmf.components_
    terms = np.array(vec.get_feature_names_out())
    topic_terms = []
    for k in range(n_topics):
        idx = np.argsort(H[k])[::-1][:n_top_terms]
        topic_terms.append(terms[idx].tolist())
    doc_topic = W.argmax(axis=1)
    return topic_terms, doc_topic

def draw_cooc_network(df, out_png, min_count=3):
    columns = ["Modality (str)","Task (str)","Vision Enc (str)","Lang Dec (str)","Fusion (str)","Objectives (str)","RAG (str)"]
    rows = []
    for _,r in df.iterrows():
        bag = []
        for c in columns:
            bag.extend(multi_to_list(str(r.get(c,""))))
        rows.append(bag)

    edges = cooc_edges(rows)
    edges = Counter({e:c for e,c in edges.items() if c >= min_count})

    nodes = sorted(set([u for (u,_) in edges] + [v for (_,v) in edges]))
    G = nx.Graph()
    for n in nodes:
        G.add_node(n, count=0)
    for (u,v),w in edges.items():
        G.add_edge(u,v, weight=w)

    # community (Louvain-like) using greedy modularity
    parts = nx.algorithms.community.greedy_modularity_communities(G)
    cluster = {}
    for i,comm in enumerate(parts):
        for n in comm:
            cluster[n] = i

    pos = nx.spring_layout(G, seed=SEED, weight="weight", k=0.9)
    plt.figure(figsize=(14,10))
    # edges
    widths = [1 + 1.5*np.log1p(G[u][v]['weight']) for u,v in G.edges()]
    nx.draw_networkx_edges(G, pos, width=widths, alpha=0.35)
    # nodes by cluster
    for i in sorted(set(cluster.values())):
        ns = [n for n in G.nodes() if cluster.get(n)==i]
        nx.draw_networkx_nodes(G, pos, nodelist=ns, node_size=300, alpha=0.9)
    nx.draw_networkx_labels(G, pos, font_size=8)
    plt.axis('off'); plt.tight_layout()
    plt.savefig(out_png, dpi=300); plt.close()
    return G, cluster

def main(csv, outdir):
    outdir = Path(outdir); outdir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(csv)

    # NMF topic model over concatenated metadata tokens
    docs = build_docs(df)
    topics, doc_topic = nmf_topics(docs, n_topics=6, n_top_terms=12)
    pd.DataFrame({"paper": df["paper"], "topic": doc_topic}).to_csv(outdir/"topics__doc_assignments.csv", index=False)
    with open(outdir/"topics__top_terms.txt","w") as f:
        for i,terms in enumerate(topics,1):
            f.write(f"Topic {i}: {', '.join(terms)}\n")
    print(f"[OK] topics -> {outdir/'topics__top_terms.txt'}")

    # Co-occurrence network with community detection
    G, cluster = draw_cooc_network(df, outdir/"network__cooc_weighted.png", min_count=3)
    # export for Gephi
    nx.write_gexf(G, outdir/"network__cooc_weighted.gexf")
    print(f"[OK] network + gexf -> {outdir}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--outdir", required=True)
    args = ap.parse_args()
    main(args.csv, args.outdir)
