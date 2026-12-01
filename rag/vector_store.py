"""A simple vector store: keeps normalised vectors in memory, searches with
cosine similarity (dot product of unit vectors) and saves everything to JSON.
For a large collection you would swap this for FAISS or Chroma."""
import json
import heapq


class VectorStore:
    def __init__(self):
        self.vectors = []
        self.chunks = []

    def add(self, vectors, chunks):
        self.vectors.extend(vectors)
        self.chunks.extend(chunks)

    def search(self, query_vector, k=4):
        scores = []
        for i, vec in enumerate(self.vectors):
            score = sum(a * b for a, b in zip(query_vector, vec))
            scores.append((score, i))
        best = heapq.nlargest(k, scores)
        return [{**self.chunks[i], "score": round(s, 4)} for s, i in best]

    def __len__(self):
        return len(self.chunks)

    def save(self, path, embedder_info):
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"embedder": embedder_info, "chunks": self.chunks,
                       "vectors": [[round(x, 6) for x in v] for v in self.vectors]}, f)

    @classmethod
    def load(cls, path):
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        store = cls()
        store.add(data["vectors"], data["chunks"])
        return store, data["embedder"]
