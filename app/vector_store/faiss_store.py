import faiss
import numpy as np
import os
import pickle


class FaissStore:
    def __init__(self, dim: int, index_path: str):
        self.dim = dim
        self.index_path = index_path
        self.meta_path = index_path + ".meta"

        # Cosine similarity = Inner Product on normalized vectors
        self.index = faiss.IndexFlatIP(dim)
        self.metadata = []

        if os.path.exists(index_path):
            self._load()

    def add_vector(self, vector: np.ndarray, meta: dict):
        if vector.ndim == 1:
            vector = vector.reshape(1, -1)

        self.index.add(vector)
        self.metadata.append(meta)

    def search(self, query_vector: np.ndarray, top_k: int = 5):
        if query_vector.ndim == 1:
            query_vector = query_vector.reshape(1, -1)

        scores, indices = self.index.search(query_vector, top_k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                continue
            results.append({
                "score": float(score),
                "metadata": self.metadata[idx]
            })
        return results

    def save(self):
        faiss.write_index(self.index, self.index_path)
        with open(self.meta_path, "wb") as f:
            pickle.dump(self.metadata, f)

    def _load(self):
        self.index = faiss.read_index(self.index_path)
        with open(self.meta_path, "rb") as f:
            self.metadata = pickle.load(f)

    def reset(self):
        self.index = faiss.IndexFlatIP(self.dim)
        self.metadata = []