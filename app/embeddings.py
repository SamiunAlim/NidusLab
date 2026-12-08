"""Step 4a - Sentence embeddings with BAAI/bge-small-en-v1.5.

bge-small: 384 dimensions, ~33M parameters, runs on CPU in seconds for this
book, and ranks well on retrieval benchmarks for its size. Vectors are
L2-normalised, so the inner product in FAISS equals cosine similarity.
bge expects a short instruction in front of *queries* (not passages).
"""

from __future__ import annotations

import numpy as np

from app.config import EMBEDDING_MODEL

QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class Embedder:
    def __init__(self, model_name: str = EMBEDDING_MODEL):
        from sentence_transformers import SentenceTransformer  # slow import, keep it local

        self.model = SentenceTransformer(model_name, device="cpu")
        self.dim = self.model.get_embedding_dimension()

    def encode_passages(self, texts: list[str]) -> np.ndarray:
        """Embed chunk texts -> float32 array (n, dim), unit length."""
        vecs = self.model.encode(texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False)
        return np.asarray(vecs, dtype="float32")

    def encode_query(self, question: str) -> np.ndarray:
        """Embed one question (with the bge query instruction) -> (1, dim)."""
        vec = self.model.encode([QUERY_PREFIX + question], normalize_embeddings=True)
        return np.asarray(vec, dtype="float32")
