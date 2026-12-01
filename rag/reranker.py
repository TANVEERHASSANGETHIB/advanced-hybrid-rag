"""Re-ranking of the fused candidate list.

CrossEncoderReranker uses a cross-encoder (ms-marco-MiniLM-L-6-v2) that reads
the question and the chunk together, which is more accurate than comparing two
separate embeddings. LexicalReranker is the plain Python fallback: it scores how
many of the important (high IDF) question terms appear in the chunk, with a bonus
when they appear close together and when question bigrams appear as phrases.
"""
import math

from .text_utils import tokenize


class CrossEncoderReranker:
    name = "cross-encoder"

    def __init__(self, model_name="cross-encoder/ms-marco-MiniLM-L-6-v2"):
        from sentence_transformers import CrossEncoder
        self.model = CrossEncoder(model_name)

    def rerank(self, question, candidates):
        scores = self.model.predict([(question, c["text"]) for c in candidates])
        for c, s in zip(candidates, scores):
            c["rerank_score"] = float(s)
        return sorted(candidates, key=lambda c: c["rerank_score"], reverse=True)


class LexicalReranker:
    name = "lexical"

    def __init__(self, bm25):
        self.bm25 = bm25

    def _score(self, q_tokens, text):
        tokens = tokenize(text)
        if not tokens:
            return 0.0
        positions = {}
        for pos, t in enumerate(tokens):
            positions.setdefault(t, []).append(pos)

        idf = {t: self.bm25.idf(t) for t in set(q_tokens)}
        total = sum(idf.values()) or 1.0
        matched = [t for t in idf if t in positions]
        coverage = sum(idf[t] for t in matched) / total

        # proximity: smallest window that contains all matched terms
        proximity = 0.0
        if len(matched) > 1:
            pts = sorted((p, t) for t in matched for p in positions[t])
            need, have, left, best = len(matched), {}, 0, len(tokens)
            for right, (p, t) in enumerate(pts):
                have[t] = have.get(t, 0) + 1
                while len(have) == need:
                    best = min(best, p - pts[left][0] + 1)
                    lt = pts[left][1]
                    have[lt] -= 1
                    if have[lt] == 0:
                        del have[lt]
                    left += 1
            proximity = len(matched) / best

        text_l = " ".join(tokens)
        bigrams = [f"{a} {b}" for a, b in zip(q_tokens, q_tokens[1:])]
        phrase = sum(1 for bg in bigrams if bg in text_l) / max(len(bigrams), 1)

        return coverage + 0.5 * proximity + 0.3 * phrase

    def rerank(self, question, candidates):
        q = tokenize(question)
        for c in candidates:
            c["rerank_score"] = round(self._score(q, c["title"] + " " + c["section"] + " " + c["text"]), 4)
        return sorted(candidates, key=lambda c: c["rerank_score"], reverse=True)


def get_reranker(bm25, kind="auto"):
    if kind in ("auto", "cross-encoder"):
        try:
            return CrossEncoderReranker()
        except ImportError:
            if kind == "cross-encoder":
                raise
    return LexicalReranker(bm25)
