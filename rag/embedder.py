"""Embedding models.

Two options:
  - "sbert": sentence-transformers model (all-MiniLM-L6-v2 by default). This is
    the real dense embedding model and is used whenever the package is installed.
  - "tfidf": a small TF-IDF vectoriser written in plain Python. It is only a
    fallback so the project still runs on a machine without the ML libraries.
"""
import math
from collections import Counter

from .text_utils import tokenize


def _normalize(vec):
    norm = math.sqrt(sum(v * v for v in vec))
    return [v / norm for v in vec] if norm > 0 else vec


class SentenceTransformerEmbedder:
    name = "sbert"

    def __init__(self, model_name="sentence-transformers/all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer
        self.model_name = model_name
        self.model = SentenceTransformer(model_name)

    def fit(self, texts):
        return self  # pretrained, nothing to fit

    def encode(self, texts):
        vectors = self.model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        return [list(map(float, v)) for v in vectors]

    def to_dict(self):
        return {"type": self.name, "model_name": self.model_name}


class TfidfEmbedder:
    name = "tfidf"

    def __init__(self):
        self.vocab = {}
        self.idf = []

    def fit(self, texts):
        df = Counter()
        for t in texts:
            df.update(set(tokenize(t)))
        n = len(texts)
        terms = sorted(df)
        self.vocab = {term: i for i, term in enumerate(terms)}
        self.idf = [math.log((1 + n) / (1 + df[term])) + 1 for term in terms]
        return self

    def encode(self, texts):
        out = []
        for t in texts:
            counts = Counter(tok for tok in tokenize(t) if tok in self.vocab)
            vec = [0.0] * len(self.vocab)
            for tok, c in counts.items():
                idx = self.vocab[tok]
                vec[idx] = (1 + math.log(c)) * self.idf[idx]
            out.append(_normalize(vec))
        return out

    def to_dict(self):
        return {"type": self.name, "vocab": self.vocab, "idf": self.idf}

    @classmethod
    def from_dict(cls, d):
        e = cls()
        e.vocab = d["vocab"]
        e.idf = d["idf"]
        return e


def get_embedder(kind="auto"):
    if kind in ("auto", "sbert"):
        try:
            return SentenceTransformerEmbedder()
        except ImportError:
            if kind == "sbert":
                raise
            print("[info] sentence-transformers not installed, using TF-IDF vectors instead")
    return TfidfEmbedder()


def load_embedder(d):
    if d["type"] == "sbert":
        return SentenceTransformerEmbedder(d["model_name"])
    return TfidfEmbedder.from_dict(d)
