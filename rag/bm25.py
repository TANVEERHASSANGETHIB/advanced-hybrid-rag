"""Okapi BM25 keyword index (sparse retrieval)."""
import json
import math
from collections import Counter

from .text_utils import tokenize


class BM25Index:
    def __init__(self, k1=1.5, b=0.75):
        self.k1 = k1
        self.b = b
        self.doc_tf = []      # term frequencies per chunk
        self.doc_len = []
        self.df = {}
        self.avgdl = 0.0
        self.n = 0

    def fit(self, texts):
        df = Counter()
        for t in texts:
            tf = Counter(tokenize(t))
            self.doc_tf.append(dict(tf))
            self.doc_len.append(sum(tf.values()))
            df.update(tf.keys())
        self.df = dict(df)
        self.n = len(texts)
        self.avgdl = sum(self.doc_len) / self.n if self.n else 0.0
        return self

    def idf(self, term):
        df = self.df.get(term, 0)
        return math.log(1 + (self.n - df + 0.5) / (df + 0.5))

    def score(self, query_tokens, i):
        tf = self.doc_tf[i]
        dl = self.doc_len[i]
        s = 0.0
        for t in query_tokens:
            f = tf.get(t, 0)
            if f == 0:
                continue
            s += self.idf(t) * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * dl / self.avgdl))
        return s

    def search(self, query, k=10):
        q = tokenize(query)
        scores = [(self.score(q, i), i) for i in range(self.n)]
        scores = [x for x in scores if x[0] > 0]
        scores.sort(reverse=True)
        return [(i, s) for s, i in scores[:k]]

    def to_dict(self):
        return {"k1": self.k1, "b": self.b, "doc_tf": self.doc_tf, "doc_len": self.doc_len,
                "df": self.df, "avgdl": self.avgdl, "n": self.n}

    @classmethod
    def from_dict(cls, d):
        idx = cls(d["k1"], d["b"])
        idx.doc_tf, idx.doc_len, idx.df = d["doc_tf"], d["doc_len"], d["df"]
        idx.avgdl, idx.n = d["avgdl"], d["n"]
        return idx

    def save(self, path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f)

    @classmethod
    def load(cls, path):
        with open(path, encoding="utf-8") as f:
            return cls.from_dict(json.load(f))
