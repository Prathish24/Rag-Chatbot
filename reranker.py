"""
reranker.py
Optional lightweight reranking step that re-scores the top-K candidates
retrieved from the vector store before sending them to the LLM.

Two strategies are available:
  1. CrossEncoderReranker  – uses a small open-source cross-encoder model
     (ms-marco-MiniLM-L-6-v2).  Best quality, ~85 MB download.
  2. KeywordReranker       – simple TF-style keyword overlap boost.
     Zero dependencies, works offline, slightly lower quality.

The ChatBot automatically falls back to KeywordReranker if
sentence-transformers is not installed.
"""

import logging
import re
from typing import List, Dict, Any

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
#  Cross-encoder reranker (preferred)
# --------------------------------------------------------------------------- #

class CrossEncoderReranker:
    """
    Re-scores (query, chunk) pairs using a cross-encoder model.
    Much more accurate than bi-encoder similarity alone.
    """

    DEFAULT_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    def __init__(self, model_name: str = DEFAULT_MODEL):
        from sentence_transformers import CrossEncoder
        logger.info("Loading cross-encoder reranker: %s", model_name)
        self.model = CrossEncoder(model_name, max_length=512)

    def rerank(
        self,
        query: str,
        hits: List[Dict[str, Any]],
        top_k: int = 3,
    ) -> List[Dict[str, Any]]:
        if not hits:
            return hits

        pairs = [(query, hit["text"]) for hit in hits]
        scores = self.model.predict(pairs)

        for hit, score in zip(hits, scores):
            hit["rerank_score"] = float(score)

        reranked = sorted(hits, key=lambda h: h["rerank_score"], reverse=True)
        return reranked[:top_k]


# --------------------------------------------------------------------------- #
#  Keyword-overlap reranker (fallback)
# --------------------------------------------------------------------------- #

def _tokenize(text: str) -> set:
    """Lowercase word tokens, strip punctuation."""
    return set(re.findall(r"\b[a-z]{3,}\b", text.lower()))


class KeywordReranker:
    """
    Boosts chunks that share more content words with the query.
    No additional dependencies required.
    """

    def rerank(
        self,
        query: str,
        hits: List[Dict[str, Any]],
        top_k: int = 3,
    ) -> List[Dict[str, Any]]:
        if not hits:
            return hits

        query_tokens = _tokenize(query)

        for hit in hits:
            chunk_tokens = _tokenize(hit["text"])
            overlap = len(query_tokens & chunk_tokens)
            # Combine original vector score with keyword overlap
            hit["rerank_score"] = hit["score"] + 0.05 * overlap

        reranked = sorted(hits, key=lambda h: h["rerank_score"], reverse=True)
        return reranked[:top_k]


# --------------------------------------------------------------------------- #
#  Factory
# --------------------------------------------------------------------------- #

def get_reranker(use_cross_encoder: bool = True):
    """
    Return the best available reranker.
    Falls back to KeywordReranker if cross-encoder import fails.
    """
    if use_cross_encoder:
        try:
            return CrossEncoderReranker()
        except Exception as e:
            logger.warning("Cross-encoder unavailable (%s). Using keyword reranker.", e)

    return KeywordReranker()
