"""Reciprocal Rank Fusion and Maximal Marginal Relevance."""
import math
from collections import Counter, defaultdict

from .text_utils import tokenize


def reciprocal_rank_fusion(ranked_lists, k=60):
    """ranked_lists: list of lists of chunk indices, best first.
    Returns [(chunk_index, rrf_score)] sorted by score."""
    scores = defaultdict(float)
    for ranking in ranked_lists:
        for rank, idx in enumerate(ranking, start=1):
            scores[idx] += 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda x: x[1], reverse=True)


def _cosine_tokens(a, b):
    ca, cb = Counter(tokenize(a)), Counter(tokenize(b))
    dot = sum(ca[t] * cb[t] for t in ca if t in cb)
    na = math.sqrt(sum(v * v for v in ca.values()))
    nb = math.sqrt(sum(v * v for v in cb.values()))
    return dot / (na * nb) if na and nb else 0.0


def mmr_select(candidates, k, lambda_=0.75):
    """candidates: list of dicts with 'text' and 'rerank_score' (best first).
    Picks k chunks balancing relevance and novelty so the context is not
    filled with near-duplicate (overlapping) chunks."""
    if not candidates:
        return []
    max_s = max(c["rerank_score"] for c in candidates)
    min_s = min(c["rerank_score"] for c in candidates)
    span = (max_s - min_s) or 1.0
    rel = [(c["rerank_score"] - min_s) / span for c in candidates]

    selected, remaining = [], list(range(len(candidates)))
    while remaining and len(selected) < k:
        best, best_val = None, -1e9
        for i in remaining:
            redundancy = max((_cosine_tokens(candidates[i]["text"], candidates[j]["text"]) for j in selected), default=0.0)
            val = lambda_ * rel[i] - (1 - lambda_) * redundancy
            if val > best_val:
                best, best_val = i, val
        selected.append(best)
        remaining.remove(best)
    return [candidates[i] for i in selected]
