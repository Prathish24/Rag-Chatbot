"""
embeddings.py
Wraps a free / open-source sentence-transformer embedding model.
The default model (all-MiniLM-L6-v2) is small (~80 MB), fast, and
works completely offline once downloaded.
"""

import logging
from typing import List

import numpy as np
from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)

# Default model — change this string to swap models.
# Other good free options:
#   "BAAI/bge-small-en-v1.5"     (better quality, slightly larger)
#   "thenlper/gte-small"          (good multilingual quality)
DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


class Embedder:
    """
    Thin wrapper around SentenceTransformer so the rest of the codebase
    only calls embed_texts() and does not care about the underlying model.
    """

    def __init__(self, model_name: str = DEFAULT_MODEL):
        logger.info("Loading embedding model: %s", model_name)
        print(f"Loading embedding model '{model_name}' (downloads once, then cached)...")
        self.model = SentenceTransformer(model_name)
        self.model_name = model_name
        # Embedding dimension — needed when setting up the vector index
        self.dimension = self.model.get_sentence_embedding_dimension()
        print(f"Embedding model ready. Dimension: {self.dimension}")

    def embed_texts(self, texts: List[str], batch_size: int = 64) -> np.ndarray:
        """
        Encode a list of strings into a float32 numpy array of shape
        (len(texts), self.dimension).

        Texts are processed in batches to keep memory reasonable.
        """
        if not texts:
            return np.empty((0, self.dimension), dtype=np.float32)

        logger.info("Embedding %d texts in batches of %d...", len(texts), batch_size)
        vectors = self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=len(texts) > 100,
            convert_to_numpy=True,
            normalize_embeddings=True,   # L2-normalize for cosine similarity via dot-product
        )
        return vectors.astype(np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        """Encode a single query string. Returns shape (dimension,)."""
        vec = self.model.encode(
            [query],
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        return vec[0].astype(np.float32)
