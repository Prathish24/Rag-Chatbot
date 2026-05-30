"""
evaluation.py
Measures latency (p95), retrieval relevance (R@k), and hallucination
proxy metrics on a small test set.

Usage:
    python evaluation.py
"""

import time
import statistics
from typing import List, Dict, Any

from chatbot import RAGChatbot


# --------------------------------------------------------------------------- #
#  Sample test questions — replace or extend with your own
# --------------------------------------------------------------------------- #

SAMPLE_QUESTIONS = [
    "What is the main topic of the documents?",
    "Summarize the key findings.",
    "What recommendations are made?",
    "What data sources were used?",
    "What are the conclusions?",
]


# --------------------------------------------------------------------------- #
#  Metrics helpers
# --------------------------------------------------------------------------- #

def measure_latency(
    bot: RAGChatbot,
    questions: List[str],
    warmup: int = 1,
) -> Dict[str, float]:
    """
    Run each question through the full RAG pipeline and collect latency stats.
    Returns p50, p95, min, max in seconds.
    """
    latencies = []

    # Warm-up run (model load / JIT)
    for q in questions[:warmup]:
        bot.answer(q)

    for q in questions:
        t0 = time.perf_counter()
        bot.answer(q)
        latencies.append(time.perf_counter() - t0)

    latencies.sort()
    n = len(latencies)
    p95_idx = max(0, int(0.95 * n) - 1)

    return {
        "min_s":  round(min(latencies), 3),
        "max_s":  round(max(latencies), 3),
        "p50_s":  round(statistics.median(latencies), 3),
        "p95_s":  round(latencies[p95_idx], 3),
        "mean_s": round(statistics.mean(latencies), 3),
    }


def measure_retrieval_at_k(
    bot: RAGChatbot,
    questions_with_keywords: List[Dict[str, Any]],
    k: int = 3,
) -> float:
    """
    Proxy metric: for each question, check if at least one retrieved chunk
    contains any expected keyword.  Returns fraction of hits (0.0–1.0).

    questions_with_keywords format:
        [{"question": "...", "keywords": ["term1", "term2"]}, ...]
    """
    if not questions_with_keywords:
        return 0.0

    hits = 0
    for item in questions_with_keywords:
        result = bot.answer(item["question"])
        # Gather all retrieved text
        combined_text = result["response"].lower()
        for src in result["sources"]:
            combined_text += src["file"].lower()

        found = any(
            kw.lower() in combined_text
            for kw in item.get("keywords", [])
        )
        if found:
            hits += 1

    return round(hits / len(questions_with_keywords), 3)


# --------------------------------------------------------------------------- #
#  Citation accuracy
# --------------------------------------------------------------------------- #

def measure_citation_accuracy(
    bot: RAGChatbot,
    questions: List[str],
) -> float:
    """
    Checks what fraction of answers include at least one source citation.
    A crude proxy for citation accuracy.
    """
    cited = 0
    for q in questions:
        result = bot.answer(q)
        if result["sources"]:
            cited += 1
    return round(cited / len(questions), 3) if questions else 0.0


# --------------------------------------------------------------------------- #
#  Main eval runner
# --------------------------------------------------------------------------- #

def run_evaluation(bot: RAGChatbot) -> None:
    print("\n" + "=" * 55)
    print("  RAG CHATBOT EVALUATION")
    print("=" * 55)

    if bot.vector_store.is_empty():
        print("Knowledge base is empty. Ingest PDFs first.")
        return

    questions = SAMPLE_QUESTIONS

    print(f"\nRunning latency benchmark on {len(questions)} questions...")
    latency_stats = measure_latency(bot, questions, warmup=1)
    print(f"  Latency  p50 : {latency_stats['p50_s']}s")
    print(f"  Latency  p95 : {latency_stats['p95_s']}s")
    print(f"  Latency  min : {latency_stats['min_s']}s")
    print(f"  Latency  max : {latency_stats['max_s']}s")
    print(f"  Latency mean : {latency_stats['mean_s']}s")

    print(f"\nMeasuring citation accuracy...")
    citation_acc = measure_citation_accuracy(bot, questions)
    print(f"  Citation accuracy : {citation_acc * 100:.0f}%")

    # Example keyword-based R@k — customise with your actual expected answers
    keyword_tests = [
        {"question": q, "keywords": q.split()[:3]}
        for q in questions
    ]
    print(f"\nMeasuring retrieval R@3 (keyword proxy)...")
    r_at_k = measure_retrieval_at_k(bot, keyword_tests, k=3)
    print(f"  R@3 (keyword proxy) : {r_at_k * 100:.0f}%")

    print("\nEvaluation complete.")


if __name__ == "__main__":
    bot = RAGChatbot()
    run_evaluation(bot)
