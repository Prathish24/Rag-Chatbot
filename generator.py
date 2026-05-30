"""
generator.py
Takes retrieved + reranked chunks and generates a grounded answer.

Supported backends (tried in order):
  1. Ollama    – local LLM server (llama3, mistral, gemma2, etc.)
                 Best quality if you have Ollama installed.
  2. HuggingFace Transformers – runs a small model directly (Flan-T5 or similar).
                 Slower on CPU, no internet needed after first download.
  3. Fallback  – returns the best-matching chunk verbatim with a note.
                 Always works, zero dependencies.

Set the preferred backend in config.py or via the GENERATOR_BACKEND env var.
"""

import logging
import os
from typing import List, Dict, Any

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
#  Prompt builder
# --------------------------------------------------------------------------- #

SYSTEM_PROMPT = (
    "You are a helpful assistant that answers questions strictly based on the "
    "provided context excerpts from PDF documents. "
    "Always cite the source document name and page number at the end of your answer. "
    "If the context does not contain enough information to answer, say so honestly."
)


def build_prompt(question: str, chunks: List[Dict[str, Any]]) -> str:
    """Assemble the RAG prompt from the question and retrieved chunks."""
    context_lines = []
    for i, chunk in enumerate(chunks, start=1):
        context_lines.append(
            f"[{i}] (Source: {chunk['filename']}, Page {chunk['page']})\n{chunk['text']}"
        )
    context_text = "\n\n".join(context_lines)

    prompt = (
        f"Context:\n{context_text}\n\n"
        f"Question: {question}\n\n"
        "Answer (cite sources with filename and page number):"
    )
    return prompt


# --------------------------------------------------------------------------- #
#  Backend 1 – Ollama
# --------------------------------------------------------------------------- #

class OllamaGenerator:
    """
    Calls a locally running Ollama server.
    Install Ollama from https://ollama.com and run:
        ollama pull llama3
    Then start the server with:
        ollama serve
    """

    def __init__(self, model: str = "llama3", base_url: str = "http://localhost:11434"):
        self.model = model
        self.base_url = base_url
        self._check_connection()

    def _check_connection(self):
        import urllib.request
        try:
            urllib.request.urlopen(f"{self.base_url}/api/tags", timeout=3)
            logger.info("Ollama server is reachable at %s", self.base_url)
        except Exception as e:
            raise ConnectionError(f"Ollama not reachable at {self.base_url}: {e}")

    def generate(self, question: str, chunks: List[Dict[str, Any]]) -> str:
        import json
        import urllib.request

        prompt = build_prompt(question, chunks)
        full_prompt = f"{SYSTEM_PROMPT}\n\n{prompt}"

        payload = json.dumps({
            "model": self.model,
            "prompt": full_prompt,
            "stream": False,
        }).encode()

        req = urllib.request.Request(
            f"{self.base_url}/api/generate",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=120) as resp:
            data = json.loads(resp.read())
        return data.get("response", "").strip()


# --------------------------------------------------------------------------- #
#  Backend 2 – HuggingFace Transformers (Flan-T5)
# --------------------------------------------------------------------------- #

class HFGenerator:
    """
    Runs google/flan-t5-base locally.  Small (250 MB), works on CPU.
    Switch to flan-t5-large or flan-t5-xl for better quality if you have RAM.
    """

    DEFAULT_MODEL = "google/flan-t5-base"

    def __init__(self, model_name: str = DEFAULT_MODEL):
        from transformers import pipeline
        logger.info("Loading HuggingFace model: %s (downloads once, then cached)", model_name)
        print(f"Loading language model '{model_name}'... this may take a minute on first run.")
        self.pipe = pipeline("text2text-generation", model=model_name, max_new_tokens=512)
        self.model_name = model_name
        print("Language model ready.")

    def generate(self, question: str, chunks: List[Dict[str, Any]]) -> str:
        prompt = build_prompt(question, chunks)
        # Flan-T5 has a 512-token input limit; truncate if needed
        if len(prompt) > 1800:
            prompt = prompt[:1800] + "..."
        result = self.pipe(prompt)
        return result[0]["generated_text"].strip()


# --------------------------------------------------------------------------- #
#  Backend 3 – Verbatim fallback
# --------------------------------------------------------------------------- #

class VerbatimFallbackGenerator:
    """
    Returns the top chunk directly with source attribution.
    No model needed — always works.
    """

    def generate(self, question: str, chunks: List[Dict[str, Any]]) -> str:
        if not chunks:
            return "I could not find relevant information in the knowledge base."

        top = chunks[0]
        return (
            f"{top['text']}\n\n"
            f"[Source: {top['filename']}, Page {top['page']}]"
        )


# --------------------------------------------------------------------------- #
#  Factory
# --------------------------------------------------------------------------- #

def get_generator():
    """
    Return the best available generator in priority order.
    Override by setting environment variable GENERATOR_BACKEND to:
      "ollama", "hf", or "fallback"
    """
    backend = os.environ.get("GENERATOR_BACKEND", "auto").lower()

    if backend in ("ollama", "auto"):
        try:
            gen = OllamaGenerator()
            print("Using Ollama (local LLM) for generation.")
            return gen
        except Exception as e:
            if backend == "ollama":
                raise
            logger.info("Ollama not available: %s. Trying HuggingFace...", e)

    if backend in ("hf", "auto"):
        try:
            gen = HFGenerator()
            print("Using HuggingFace Flan-T5 for generation.")
            return gen
        except Exception as e:
            if backend == "hf":
                raise
            logger.info("HuggingFace unavailable: %s. Using verbatim fallback.", e)

    print("Using verbatim fallback generator (top chunk returned as-is).")
    return VerbatimFallbackGenerator()
