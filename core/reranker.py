"""
core/reranker.py
----------------
Cross-encoder re-ranking layer.
Takes top-k FAISS candidates and re-scores them using a
cross-encoder model (ms-marco-MiniLM-L-6-v2) for higher precision.

Falls back to score-based ordering if model not available.
"""

import logging
from typing import List, Dict, Optional

from config.settings import settings

logger = logging.getLogger(__name__)

_reranker = None
_reranker_loaded = False


def _load_reranker():
    global _reranker, _reranker_loaded

    if _reranker_loaded:
        return _reranker

    _reranker_loaded = True
    model_path = settings.retrieval.reranker_model

    if not model_path.exists():
        logger.warning(
            f"⚠️ Re-ranker model not found at {model_path}. "
            "Falling back to FAISS score ordering. "
            "Run scripts/download_models.py to enable re-ranking."
        )
        _reranker = None
        return None

    try:
        from sentence_transformers import CrossEncoder
        logger.info(f"Loading cross-encoder re-ranker from: {model_path}")
        _reranker = CrossEncoder(str(model_path), max_length=512)
        logger.info("✅ Re-ranker loaded")
    except ImportError:
        logger.warning("sentence-transformers CrossEncoder not available. Skipping re-ranking.")
        _reranker = None

    return _reranker


def rerank(
    query: str,
    candidates: List[Dict],
    top_n: Optional[int] = None,
) -> List[Dict]:
    """
    Re-rank FAISS candidates using a cross-encoder.

    Args:
        query: original user query string
        candidates: list of chunk dicts from retriever
        top_n: return this many results after re-ranking

    Returns:
        Re-ranked and trimmed list with 'rerank_score' added
    """
    n = top_n or settings.retrieval.top_n_after_rerank

    if not settings.retrieval.use_reranker:
        return candidates[:n]

    reranker = _load_reranker()

    if reranker is None:
        # No model — just return top_n by FAISS score
        return candidates[:n]

    # Build (query, passage) pairs
    pairs = [(query, c["text"]) for c in candidates]

    try:
        scores = reranker.predict(pairs, show_progress_bar=False)
    except Exception as e:
        logger.warning(f"Re-ranking failed: {e}. Using FAISS scores.")
        return candidates[:n]

    # Attach rerank scores
    for i, chunk in enumerate(candidates):
        chunk["rerank_score"] = float(scores[i])

    # Sort by rerank score (higher is better)
    reranked = sorted(candidates, key=lambda x: x.get("rerank_score", 0), reverse=True)
    return reranked[:n]
