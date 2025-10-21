#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse, re
from pathlib import Path

import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer

SEC_MAP = {
    "methods": ["methods","materials","methodology","approach"],
    "architecture": ["architecture","model","network"],
    "experiments": ["experiment","experimental","setup","implementation","training"],
    "implementation": ["implementation","training details","hyperparameters"],
    "results": ["results","evaluation","ablation"],
    "discussion": ["discussion","limitations","analysis"],
    "abstract": ["abstract","summary"],
    "introduction": ["introduction","background","related work","motivation"],
}

def guess_section(text: str) -> str:
    t = text.lower()
    for sec, kws in SEC_MAP.items():
        for kw in kws:
            if re.search(rf"\b{re.escape(kw)}\b", t):
                return sec
    return "other"

def main():
    ap = argparse.ArgumentParser(description="Build PRIME-v18 snippet index (MPNet + section tags)")
    ap.add_argument("--snip-dir", default="data/snippets", help="Folder containing *.txt snippet files")
    ap.add_argument("--chroma-dir", default="index/chroma", help="Directory to persist ChromaDB")
    ap.add_argument("--model", default="sentence-transformers/all-mpnet-base-v2")
    ap.add_argument("--collection", default="prime_v18_snippets")
    args = ap.parse_args()

    snip_dir = Path(args.snip_dir)
    snips = sorted(p for p in snip_dir.glob("*.txt") if p.is_file())
    if not snips:
        raise SystemExit(f"No .txt snippets found in {snip_dir}")

    # Use PersistentClient (modern Chroma)
    client = chromadb.PersistentClient(path=args.chroma_dir, settings=Settings(anonymized_telemetry=False))

    # Recreate the collection cleanly
    try:
        client.delete_collection(args.collection)
    except Exception:
        pass
    coll = client.create_collection(args.collection)

    enc = SentenceTransformer(args.model)

    ids, documents, metadatas = [], [], []
    for p in snips:
        text = p.read_text(encoding="utf-8", errors="ignore")
        paper_id = p.stem
        sec = guess_section(text[:2000])
        ids.append(paper_id)
        documents.append(text)
        metadatas.append({"paper_id": paper_id, "section": sec, "path": str(p)})

    embs = enc.encode(
        documents,
        convert_to_numpy=True,
        show_progress_bar=True,
        normalize_embeddings=True,
    )
    coll.add(ids=ids, documents=documents, metadatas=metadatas, embeddings=embs)

    # No client.persist() needed with PersistentClient—writes on add()
    print(f"Indexed {len(ids)} papers -> {args.chroma_dir} (collection={args.collection})")

if __name__ == "__main__":
    main()
