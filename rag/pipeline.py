import json
import os
import time

from .loader import load_documents
from .chunker import chunk_documents
from .embedder import get_embedder, load_embedder
from .vector_store import VectorStore
from .bm25 import BM25Index
from .fusion import reciprocal_rank_fusion, mmr_select
from .reranker import get_reranker
from .query import expand_query
from .generator import generate


class HybridRAG:
    """Advanced RAG:
    query expansion -> BM25 + dense retrieval for every query -> RRF fusion
    -> re-ranking -> MMR diversity selection -> grounded generation."""

    def __init__(self, index_dir="index"):
        self.index_dir = index_dir
        self.chunks = []
        self.embedder = None
        self.vectors = None
        self.bm25 = None
        self.reranker = None

    # ---------- indexing ----------
    def build_index(self, docs_dir, embedder="auto", chunk_size=100, overlap=25):
        t0 = time.time()
        docs = load_documents(docs_dir)
        print(f"Loaded {len(docs)} documents from {docs_dir}")
        self.chunks = chunk_documents(docs, chunk_size, overlap)
        print(f"Created {len(self.chunks)} chunks (size={chunk_size} words, overlap={overlap})")
        texts = [self._index_text(c) for c in self.chunks]

        self.bm25 = BM25Index().fit(texts)
        print(f"Built BM25 index: vocabulary of {len(self.bm25.df)} terms, avg chunk length {self.bm25.avgdl:.1f} tokens")

        self.embedder = get_embedder(embedder).fit(texts)
        self.vectors = VectorStore()
        self.vectors.add(self.embedder.encode(texts), self.chunks)
        print(f"Built dense index with '{self.embedder.name}' embeddings (dimension {len(self.vectors.vectors[0])})")

        os.makedirs(self.index_dir, exist_ok=True)
        self.vectors.save(os.path.join(self.index_dir, "dense.json"), self.embedder.to_dict())
        self.bm25.save(os.path.join(self.index_dir, "bm25.json"))
        print(f"Saved indexes to {self.index_dir}/ in {time.time() - t0:.1f}s")

    @staticmethod
    def _index_text(c):
        return f"{c['title']}. {c['section']}. {c['text']}"

    def load(self, reranker="auto"):
        dense_path = os.path.join(self.index_dir, "dense.json")
        if not os.path.exists(dense_path):
            raise FileNotFoundError("Index not found. Run: python ingest.py")
        self.vectors, emb_info = VectorStore.load(dense_path)
        self.chunks = self.vectors.chunks
        self.embedder = load_embedder(emb_info)
        self.bm25 = BM25Index.load(os.path.join(self.index_dir, "bm25.json"))
        self.reranker = get_reranker(self.bm25, reranker)
        return self

    # ---------- retrieval ----------
    def _bm25_ranking(self, query, n):
        return [i for i, _ in self.bm25.search(query, n)]

    def _dense_ranking(self, query, n):
        q_vec = self.embedder.encode([query])[0]
        scored = [(sum(a * b for a, b in zip(q_vec, v)), i) for i, v in enumerate(self.vectors.vectors)]
        scored.sort(reverse=True)
        return [i for s, i in scored[:n] if s > 0]

    def retrieve(self, question, k=4, mode="hybrid", candidates=12, use_llm=True):
        """mode: 'bm25', 'dense', 'hybrid' (fusion only) or 'full' (fusion + rerank + MMR)."""
        trace = {"queries": [question]}
        if mode == "bm25":
            ids = self._bm25_ranking(question, k)
            return [dict(self.chunks[i]) for i in ids], trace
        if mode == "dense":
            ids = self._dense_ranking(question, k)
            return [dict(self.chunks[i]) for i in ids], trace

        queries = expand_query(question, use_llm=use_llm) if mode == "full" else [question]
        trace["queries"] = queries
        rankings = []
        for q in queries:
            rankings.append(self._bm25_ranking(q, candidates))
            rankings.append(self._dense_ranking(q, candidates))
        trace["bm25_top"] = rankings[0][:5]
        trace["dense_top"] = rankings[1][:5]

        fused = reciprocal_rank_fusion(rankings)[:candidates]
        cands = []
        for i, s in fused:
            c = dict(self.chunks[i])
            c["rrf_score"] = round(s, 4)
            cands.append(c)
        trace["fused_top"] = [c["chunk_id"] for c in cands[:5]]

        if mode == "hybrid":
            return cands[:k], trace

        reranked = self.reranker.rerank(question, cands)
        trace["reranked_top"] = [c["chunk_id"] for c in reranked[:5]]
        final = mmr_select(reranked, k)
        return final, trace

    def ask(self, question, k=4, mode="full", generator="auto"):
        chunks, trace = self.retrieve(question, k, mode)
        answer, used = generate(question, chunks, generator)
        return {"question": question, "answer": answer, "generator": used, "sources": chunks, "trace": trace}

