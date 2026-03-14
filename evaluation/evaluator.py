"""
evaluation/evaluator.py
-----------------------
RAG evaluation module — measures:
  - Faithfulness    : does answer stay within context?
  - Answer Relevancy: how well does answer address the question?
  - Context Recall  : how many relevant chunks were retrieved?
  - Hit Rate        : was any relevant chunk in top-k?
"""

import sys
import json
import re
import logging
from pathlib import Path
from typing import List, Dict, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

logger = logging.getLogger(__name__)


def _token_overlap(text_a: str, text_b: str) -> float:
    """Simple word-overlap score (0-1) as a lightweight similarity proxy."""
    a_words = set(re.findall(r"\w+", text_a.lower()))
    b_words = set(re.findall(r"\w+", text_b.lower()))
    if not a_words or not b_words:
        return 0.0
    return len(a_words & b_words) / len(a_words | b_words)


def evaluate_faithfulness(answer: str, chunks: List[Dict]) -> float:
    """
    Faithfulness = overlap of answer tokens with retrieved context.
    A low score suggests possible hallucination.
    """
    if not chunks:
        return 0.0
    context_text = " ".join(c["text"] for c in chunks)
    return round(_token_overlap(answer, context_text), 3)


def evaluate_answer_relevancy(query: str, answer: str) -> float:
    """Answer relevancy = overlap of query tokens with answer tokens."""
    return round(_token_overlap(query, answer), 3)


def evaluate_context_hit(expected_source: str, retrieved_chunks: List[Dict]) -> bool:
    """Did retrieval find the expected source document?"""
    retrieved_sources = {c.get("source", "") for c in retrieved_chunks}
    return expected_source in retrieved_sources


def evaluate_single(
    query: str,
    answer: str,
    retrieved_chunks: List[Dict],
    ground_truth: str = "",
    expected_source: str = "",
) -> Dict:
    """Evaluate a single Q&A turn."""
    faithfulness = evaluate_faithfulness(answer, retrieved_chunks)
    relevancy = evaluate_answer_relevancy(query, answer)
    answer_similarity = _token_overlap(answer, ground_truth) if ground_truth else None
    hit = evaluate_context_hit(expected_source, retrieved_chunks) if expected_source else None

    return {
        "query": query,
        "faithfulness": faithfulness,
        "answer_relevancy": relevancy,
        "answer_similarity": answer_similarity,
        "context_hit": hit,
        "top_source": retrieved_chunks[0]["source"] if retrieved_chunks else "N/A",
        "confidence": retrieved_chunks[0]["confidence"] if retrieved_chunks else 0.0,
    }


def run_evaluation(test_queries_path: Path) -> List[Dict]:
    """
    Run evaluation over a golden Q&A set.

    test_queries.json format:
    [
        {"query": "...", "expected_answer": "...", "expected_source": "..."},
        ...
    ]
    """
    from core.embedder import embed_query
    from core.retriever import retrieve
    from core.reranker import rerank
    from core.generator import generate_answer

    with open(test_queries_path, "r", encoding="utf-8") as f:
        test_cases = json.load(f)

    results = []
    for i, case in enumerate(test_cases, 1):
        query = case["query"]
        expected_answer = case.get("expected_answer", "")
        expected_source = case.get("expected_source", "")

        logger.info(f"[{i}/{len(test_cases)}] Evaluating: {query[:60]}...")

        try:
            q_emb = embed_query(query)
            candidates = retrieve(q_emb)
            top_chunks = rerank(query, candidates)
            answer, latency = generate_answer(query, top_chunks)

            result = evaluate_single(
                query=query,
                answer=answer,
                retrieved_chunks=top_chunks,
                ground_truth=expected_answer,
                expected_source=expected_source,
            )
            result["latency_s"] = latency
            result["status"] = "ok"
        except Exception as e:
            result = {"query": query, "status": "error", "error": str(e)}

        results.append(result)

    return results
