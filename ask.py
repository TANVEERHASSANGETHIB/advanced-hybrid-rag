"""Ask questions to the Hybrid RAG system.

usage:
  python ask.py "What is the late fee for library books?"
  python ask.py "..." --trace          show every stage of the pipeline
  python ask.py "..." --compare        compare bm25 / dense / hybrid / full retrieval
  python ask.py                        interactive mode
"""
import argparse

from rag import HybridRAG


def print_sources(chunks, key=None):
    for i, c in enumerate(chunks, 1):
        score = f" {key}={c[key]}" if key and key in c else ""
        print(f"  [{i}] {c['chunk_id']:<32} {c['section'][:38]:<38}{score}")


def run(rag, question, args):
    if args.compare:
        print(f"\nQuestion: {question}")
        for mode in ("bm25", "dense", "hybrid", "full"):
            chunks, _ = rag.retrieve(question, args.k, mode)
            print(f"\n-- {mode} --")
            print_sources(chunks)
        return

    result = rag.ask(question, args.k, args.mode, args.generator)
    if args.trace:
        t = result["trace"]
        print("\nQuery variants:")
        for q in t["queries"]:
            print("  -", q)
        if "bm25_top" in t:
            print("BM25 top-5 :", [rag.chunks[i]["chunk_id"] for i in t["bm25_top"]])
            print("Dense top-5:", [rag.chunks[i]["chunk_id"] for i in t["dense_top"]])
            print("RRF fused  :", t["fused_top"])
        if "reranked_top" in t:
            print(f"Re-ranked ({rag.reranker.name}):", t["reranked_top"])

    print(f"\nAnswer ({result['generator']}):\n{result['answer']}")
    print("\nSources used:")
    print_sources(result["sources"], "rerank_score" if args.mode == "full" else None)
    print()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("question", nargs="?")
    p.add_argument("-k", type=int, default=4)
    p.add_argument("--mode", default="full", choices=["bm25", "dense", "hybrid", "full"])
    p.add_argument("--generator", default="auto", choices=["auto", "llm", "extractive"])
    p.add_argument("--reranker", default="auto", choices=["auto", "cross-encoder", "lexical"])
    p.add_argument("--trace", action="store_true")
    p.add_argument("--compare", action="store_true")
    p.add_argument("--index-dir", default="index")
    args = p.parse_args()

    rag = HybridRAG(args.index_dir).load(args.reranker)
    print(f"[info] embedder={rag.embedder.name}  reranker={rag.reranker.name}")

    if args.question:
        run(rag, args.question, args)
        return

    print("Hybrid RAG - NIT student handbook. Type 'exit' to quit.")
    while True:
        try:
            q = input("\nQuestion: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if q.lower() in ("", "exit", "quit"):
            break
        run(rag, q, args)


if __name__ == "__main__":
    main()
