"""
vector_store.py
Persists embeddings and metadata using ChromaDB — a free, open-source,
local vector database that requires no external server.

Data is stored on disk in the ./chroma_db folder by default.
"""

import logging
from typing import List, Dict, Any, Optional

import numpy as np
import chromadb
from chromadb.config import Settings

logger = logging.getLogger(__name__)

# Default location on disk where ChromaDB will persist data
DEFAULT_PERSIST_DIR = "./chroma_db"
COLLECTION_NAME = "rag_chunks"


class VectorStore:
    """
    Wraps ChromaDB with a simple interface:
      - add_chunks()   : store embeddings + metadata
      - search()       : return top-K nearest neighbours
      - is_empty()     : check if the collection has any data
      - count()        : number of stored chunks
      - reset()        : wipe the collection (useful for re-ingestion)
    """

    def __init__(self, persist_dir: str = DEFAULT_PERSIST_DIR):
        self.persist_dir = persist_dir

        # Create a persistent ChromaDB client
        self.client = chromadb.PersistentClient(
            path=persist_dir,
            settings=Settings(anonymized_telemetry=False),
        )

        # Get or create the collection.
        # We use cosine similarity because our embeddings are L2-normalised.
        self.collection = self.client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )
        logger.info("VectorStore ready. Collection '%s' has %d chunks.", COLLECTION_NAME, self.count())

    # ------------------------------------------------------------------ #
    #  Write
    # ------------------------------------------------------------------ #

    def add_chunks(
        self,
        chunks: List[Dict[str, Any]],
        embeddings: np.ndarray,
    ) -> None:
        """
        Store a batch of chunks alongside their embeddings.

        chunks   : list of dicts with keys: text, pdf_id, filename, page,
                   chunk_index, language, filepath
        embeddings: numpy array of shape (len(chunks), dim)
        """
        if not chunks:
            return

        ids = []
        documents = []
        metadatas = []
        embedding_list = []

        for i, (chunk, vec) in enumerate(zip(chunks, embeddings)):
            # Unique ID — combine filename, page, and chunk index
            uid = f"{chunk['pdf_id']}_p{chunk['page']}_c{chunk['chunk_index']}"
            ids.append(uid)
            documents.append(chunk["text"])
            metadatas.append({
                "pdf_id":      chunk["pdf_id"],
                "filename":    chunk["filename"],
                "filepath":    chunk["filepath"],
                "page":        int(chunk["page"]),
                "chunk_index": int(chunk["chunk_index"]),
                "language":    chunk.get("language", "unknown"),
            })
            embedding_list.append(vec.tolist())

        # ChromaDB upserts in batches — safe to call multiple times
        BATCH = 500
        for start in range(0, len(ids), BATCH):
            self.collection.upsert(
                ids=ids[start: start + BATCH],
                documents=documents[start: start + BATCH],
                metadatas=metadatas[start: start + BATCH],
                embeddings=embedding_list[start: start + BATCH],
            )

        logger.info("Stored %d chunks in vector DB.", len(chunks))

    # ------------------------------------------------------------------ #
    #  Read
    # ------------------------------------------------------------------ #

    def search(
        self,
        query_vector: np.ndarray,
        top_k: int = 5,
        where: Optional[Dict] = None,
    ) -> List[Dict[str, Any]]:
        """
        Return the top_k most similar chunks.

        Returns a list of dicts:
          {
            "text":      str,
            "filename":  str,
            "page":      int,
            "pdf_id":    str,
            "score":     float,   # 1 - cosine_distance (higher is better)
          }
        """
        kwargs: Dict[str, Any] = {
            "query_embeddings": [query_vector.tolist()],
            "n_results": min(top_k, self.count()),
            "include": ["documents", "metadatas", "distances"],
        }
        if where:
            kwargs["where"] = where

        results = self.collection.query(**kwargs)

        hits = []
        for doc, meta, dist in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        ):
            hits.append({
                "text":     doc,
                "filename": meta.get("filename", ""),
                "page":     meta.get("page", 0),
                "pdf_id":   meta.get("pdf_id", ""),
                "filepath": meta.get("filepath", ""),
                "language": meta.get("language", "unknown"),
                "score":    float(1.0 - dist),   # convert cosine distance -> similarity
            })

        return hits

    # ------------------------------------------------------------------ #
    #  Utility
    # ------------------------------------------------------------------ #

    def is_empty(self) -> bool:
        return self.count() == 0

    def count(self) -> int:
        return self.collection.count()

    def reset(self) -> None:
        """Delete and recreate the collection, wiping all data."""
        self.client.delete_collection(COLLECTION_NAME)
        self.collection = self.client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )
        logger.info("Vector DB collection reset.")
