from sentence_transformers import SentenceTransformer
import numpy as np


class EmbeddingService:
    def __init__(self, model_name: str):
        self.model = SentenceTransformer(model_name)

    def embed_text(self, text: str) -> np.ndarray:
        if not text:
            raise ValueError("Text cannot be empty for embedding")
        embedding = self.model.encode(text, normalize_embeddings=True)
        return embedding
