"""
chatbot.py
Ties together ingestion, embedding, vector storage, reranking,
and generation into a single RAGChatbot class.
"""

import logging
import time
from typing import List, Dict, Any

from ingestion import ingest_folder
from embeddings import Embedder
from vector_store import VectorStore
from reranker import get_reranker
from generator import get_generator

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s - %(message)s",
)
logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
#  Configuration knobs
# --------------------------------------------------------------------------- #

RETRIEVAL_TOP_K = 8        # candidates fetched from vector DB
RERANK_TOP_K = 3           # chunks kept after reranking
EMBEDDING_BATCH_SIZE = 64  # how many chunks to embed at once


class RAGChatbot:
    """
    Full RAG pipeline:
      ingest_pdfs()  ->  answer()
    """

    def __init__(self):
        # Core components are lazily initialised so startup is fast
        # when the knowledge base is already built.
        self.embedder = Embedder()
        self.vector_store = VectorStore()
        self.reranker = get_reranker(use_cross_encoder=True)
        self.generator = get_generator()

    # ------------------------------------------------------------------ #
    #  Ingestion
    # ------------------------------------------------------------------ #

    def ingest_pdfs(self, folder_path: str) -> None:
        """
        Full ingestion pipeline:
          1. Extract and chunk text from every PDF in folder_path
          2. Embed the chunks
          3. Upsert into the vector database
        """
        print(f"\nIngesting PDFs from '{folder_path}'...")
        t0 = time.perf_counter()

        # Step 1: Extract chunks
        chunks = ingest_folder(folder_path)
        if not chunks:
            print("No text extracted. Check that the folder contains valid PDFs.")
            return

        # Step 2: Embed
        print(f"Embedding {len(chunks)} chunks...")
        texts = [c["text"] for c in chunks]
        embeddings = self.embedder.embed_texts(texts, batch_size=EMBEDDING_BATCH_SIZE)

        # Step 3: Store
        print("Storing in vector database...")
        self.vector_store.add_chunks(chunks, embeddings)

        elapsed = time.perf_counter() - t0
        print(f"\nIngestion complete in {elapsed:.1f}s")
        print(f"Vector DB now contains {self.vector_store.count()} chunks.")

    # ------------------------------------------------------------------ #
    #  Query
    # ------------------------------------------------------------------ #

    def answer(self, question: str) -> Dict[str, Any]:
        """
        Full RAG query pipeline:
          1. Embed the question
          2. Retrieve top-K candidates from vector DB
          3. Rerank candidates
          4. Generate an answer using the LLM
          5. Return answer + source citations

        Returns:
          {
            "response": str,
            "sources":  [ {"file": str, "page": int, "score": float}, ... ],
            "latency_s": float,
          }
        """
        t0 = time.perf_counter()

        if self.vector_store.is_empty():
            return {
                "response": "The knowledge base is empty. Please ingest PDFs first.",
                "sources": [],
                "latency_s": 0.0,
            }

        # --- Embed query ---
        query_vec = self.embedder.embed_query(question)

        # --- Retrieve ---
        hits = self.vector_store.search(query_vec, top_k=RETRIEVAL_TOP_K)
        if not hits:
            return {
                "response": "No relevant content found in the knowledge base.",
                "sources": [],
                "latency_s": time.perf_counter() - t0,
            }

        # --- Rerank ---
        top_chunks = self.reranker.rerank(question, hits, top_k=RERANK_TOP_K)

        # --- Generate ---
        response_text = self.generator.generate(question, top_chunks)

        latency = time.perf_counter() - t0

        # Build clean source list (deduplicate same file+page)
        seen = set()
        sources: List[Dict[str, Any]] = []
        for chunk in top_chunks:
            key = (chunk["filename"], chunk["page"])
            if key not in seen:
                seen.add(key)
                sources.append({
                    "file":  chunk["filename"],
                    "page":  chunk["page"],
                    "score": round(chunk.get("rerank_score", chunk["score"]), 4),
                })

        return {
            "response":  response_text,
            "sources":   sources,
            "latency_s": round(latency, 3),
        }

    # ------------------------------------------------------------------ #
    #  Diagnostics
    # ------------------------------------------------------------------ #

    def print_stats(self) -> None:
        print(f"\nVector DB chunks : {self.vector_store.count()}")
        print(f"Embedding model  : {self.embedder.model_name}")
        print(f"Embedding dim    : {self.embedder.dimension}")
