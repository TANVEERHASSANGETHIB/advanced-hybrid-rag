"""Build the BM25 and dense indexes.

usage: python ingest.py [--docs data/docs] [--embedder auto|sbert|tfidf]
"""
import argparse

from rag import HybridRAG


def main():
    p = argparse.ArgumentParser(description="Index documents for Hybrid RAG")
    p.add_argument("--docs", default="data/docs")
    p.add_argument("--index-dir", default="index")
    p.add_argument("--embedder", default="auto", choices=["auto", "sbert", "tfidf"])
    p.add_argument("--chunk-size", type=int, default=100)
    p.add_argument("--overlap", type=int, default=25)
    args = p.parse_args()

    HybridRAG(args.index_dir).build_index(args.docs, args.embedder, args.chunk_size, args.overlap)


if __name__ == "__main__":
    main()
