"""Compares the retrieval methods on a small labelled question set.

A retrieved chunk counts as relevant if it contains the expected answer text.
Metrics: Hit@1, Hit@k and MRR (mean reciprocal rank).

usage: python evaluate.py [-k 4] [--use-llm]
"""
import argparse
import json

from rag import HybridRAG


def first_relevant_rank(chunks, answer_text):
    target = answer_text.lower()
    for rank, c in enumerate(chunks, 1):
        if target in c["text"].lower():
            return rank
    return None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("-k", type=int, default=4)
    p.add_argument("--questions", default="data/eval_questions.json")
    p.add_argument("--use-llm", action="store_true", help="use Claude for query rewriting in full mode")
    p.add_argument("--reranker", default="auto", choices=["auto", "cross-encoder", "lexical"])
    p.add_argument("--verbose", action="store_true")
    args = p.parse_args()

    with open(args.questions, encoding="utf-8") as f:
        questions = json.load(f)
    rag = HybridRAG().load(args.reranker)
    print(f"embedder={rag.embedder.name}  reranker={rag.reranker.name}  questions={len(questions)}  k={args.k}\n")

    modes = ["bm25", "dense", "hybrid", "full"]
    results = {m: [] for m in modes}
    for q in questions:
        for m in modes:
            chunks, _ = rag.retrieve(q["question"], args.k, m, use_llm=args.use_llm)
            results[m].append(first_relevant_rank(chunks, q["answer_contains"]))
        if args.verbose:
            ranks = "  ".join(f"{m}={results[m][-1]}" for m in modes)
            print(f"{q['question'][:60]:<60} {ranks}")

    print(f"\n{'method':<26}{'Hit@1':>8}{'Hit@' + str(args.k):>8}{'MRR':>8}")
    names = {"bm25": "BM25 only (sparse)", "dense": "Dense only (vector)",
             "hybrid": "Hybrid (BM25+dense, RRF)", "full": "Full (+expand, rerank, MMR)"}
    n = len(questions)
    for m in modes:
        ranks = results[m]
        hit1 = sum(1 for r in ranks if r == 1) / n
        hitk = sum(1 for r in ranks if r) / n
        mrr = sum(1 / r for r in ranks if r) / n
        print(f"{names[m]:<26}{hit1:>8.2f}{hitk:>8.2f}{mrr:>8.3f}")


if __name__ == "__main__":
    main()
