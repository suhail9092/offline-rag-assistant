"""
core/retriever.py
-----------------
FAISS-based vector retriever with:
- Confidence scoring (normalized cosine distance → 0-1 score)
- Top-k dense retrieval
- Metadata filtering
- Source citation extraction
"""

import pickle
import logging
import numpy as np
import faiss
from pathlib import Path
from typing import List, Dict, Tuple, Optional

from config.settings import settings

logger = logging.getLogger(__name__)

_index: Optional[faiss.IndexFlatIP] = None
_chunks: Optional[List[Dict]] = None


def _load_store() -> Tuple[faiss.Index, List[Dict]]:
    """Load FAISS index and chunk metadata from disk."""
    global _index, _chunks

    if _index is not None and _chunks is not None:
        return _index, _chunks

    vector_dir = settings.paths.vector_dir
    index_path = vector_dir / "faiss.index"
    chunks_path = vector_dir / "chunks.pkl"

    # Try legacy paths too (for backwards compatibility)
    if not index_path.exists():
        legacy = vector_dir.parent / "faiss_index.index"
        if legacy.exists():
            index_path = legacy
        else:
            raise FileNotFoundError(
                f"❌ FAISS index not found at {index_path}\n"
                "Run scripts/ingest_docs.py first."
            )

    if not chunks_path.exists():
        legacy = vector_dir.parent / "chunks.pkl"
        if legacy.exists():
            chunks_path = legacy
        else:
            raise FileNotFoundError(
                f"❌ Chunks file not found at {chunks_path}\n"
                "Run scripts/ingest_docs.py first."
            )

    logger.info(f"Loading FAISS index from: {index_path}")
    _index = faiss.read_index(str(index_path))

    with open(chunks_path, "rb") as f:
        _chunks = pickle.load(f)

    logger.info(f"✅ Loaded {len(_chunks)} chunks from vector store")
    return _index, _chunks


def distance_to_confidence(distance: float) -> float:
    """
    Convert FAISS Inner Product score to a 0-1 confidence value.
    For normalized vectors with IP similarity: score is already in [-1, 1].
    Map to [0, 1].
    """
    return float(max(0.0, min(1.0, (distance + 1.0) / 2.0)))


def retrieve(
    query_embedding: np.ndarray,
    top_k: Optional[int] = None,
) -> List[Dict]:
    """
    Search the FAISS index for top-k similar chunks.

    Returns:
        List of dicts: {text, source, page, score, confidence, chunk_id}
        Sorted by score descending.
    """
    index, chunks = _load_store()
    k = top_k or settings.retrieval.top_k

    # Ensure correct dtype and shape
    query = np.array(query_embedding, dtype="float32")
    if query.ndim == 1:
        query = query.reshape(1, -1)

    # FAISS search
    distances, indices = index.search(query, k)

    results = []
    for dist, idx in zip(distances[0], indices[0]):
        if idx == -1:  # FAISS returns -1 for empty results
            continue

        chunk = chunks[idx]
        confidence = distance_to_confidence(float(dist))

        results.append({
            "chunk_id": int(idx),
            "text": chunk.get("text", ""),
            "source": chunk.get("source", "Unknown"),
            "page": chunk.get("page", "N/A"),
            "section": chunk.get("section", ""),
            "score": float(dist),
            "confidence": confidence,
        })

    return sorted(results, key=lambda x: x["score"], reverse=True)


def get_chunk_count() -> int:
    """Return total number of chunks in the vector store."""
    _, chunks = _load_store()
    return len(chunks)


def get_sources() -> List[str]:
    """Return unique source document names."""
    _, chunks = _load_store()
    return list(set(c.get("source", "Unknown") for c in chunks))
