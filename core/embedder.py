"""
core/embedder.py
----------------
Embedding model wrapper with:
- BGE-small (primary) or MiniLM (fallback) support
- CPU-optimised batch encoding
- Pickle-based embedding cache to skip re-embedding repeated queries
"""

import os
import pickle
import hashlib
import logging
import numpy as np
from pathlib import Path
from typing import List, Optional

from sentence_transformers import SentenceTransformer

from config.settings import settings

logger = logging.getLogger(__name__)

_model: Optional[SentenceTransformer] = None
_cache: dict = {}


def _load_cache() -> dict:
    cache_path = settings.embedding.cache_path
    if settings.embedding.cache_enabled and cache_path.exists():
        try:
            with open(cache_path, "rb") as f:
                return pickle.load(f)
        except Exception:
            return {}
    return {}


def _save_cache(cache: dict) -> None:
    if not settings.embedding.cache_enabled:
        return
    cache_path = settings.embedding.cache_path
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with open(cache_path, "wb") as f:
        pickle.dump(cache, f)


def _hash_text(text: str) -> str:
    return hashlib.md5(text.encode("utf-8")).hexdigest()


def get_embedding_model() -> SentenceTransformer:
    """Load and return the singleton embedding model."""
    global _model, _cache

    if _model is not None:
        return _model

    # Try primary, fall back if missing
    primary = settings.embedding.model_path
    fallback = settings.embedding.fallback_path

    model_path = primary if primary.exists() else fallback

    if not model_path.exists():
        raise FileNotFoundError(
            f"❌ No embedding model found at:\n"
            f"  Primary : {primary}\n"
            f"  Fallback: {fallback}\n"
            f"Run scripts/download_models.py to download models."
        )

    logger.info(f"Loading embedding model from: {model_path}")
    _model = SentenceTransformer(
        str(model_path), 
        device=settings.embedding.device
    )

    # BGE models use a special query prefix for retrieval
    if "bge" in str(model_path).lower():
        _model._query_prefix = "Represent this sentence for searching relevant passages: "
    else:
        _model._query_prefix = ""

    _cache = _load_cache()
    logger.info("✅ Embedding model loaded")
    return _model


def embed_texts(texts: List[str], is_query: bool = False) -> np.ndarray:
    """
    Embed a list of texts. Returns float32 numpy array of shape (N, dim).

    Args:
        texts: list of strings to embed
        is_query: if True, apply BGE query prefix for better retrieval accuracy
    """
    model = get_embedding_model()
    results = []
    uncached_texts = []
    uncached_indices = []

    # Resolve cache hits
    for i, text in enumerate(texts):
        key = _hash_text(text + ("_q" if is_query else ""))
        if key in _cache:
            results.append((i, _cache[key]))
        else:
            uncached_texts.append(text)
            uncached_indices.append(i)
            results.append((i, None))

    # Batch encode uncached texts
    if uncached_texts:
        prefix = getattr(model, "_query_prefix", "")
        prefixed = [prefix + t for t in uncached_texts] if prefix else uncached_texts

        embeddings = model.encode(
            prefixed,
            batch_size=settings.embedding.batch_size,
            normalize_embeddings=settings.embedding.normalize,
            show_progress_bar=len(uncached_texts) > 100,
        )

        for local_idx, global_idx in enumerate(uncached_indices):
            emb = embeddings[local_idx]
            key = _hash_text(uncached_texts[local_idx] + ("_q" if is_query else ""))
            _cache[key] = emb
            results[global_idx] = (global_idx, emb)

        _save_cache(_cache)

    # Reconstruct ordered array
    ordered = [r[1] for r in sorted(results, key=lambda x: x[0])]
    return np.array(ordered, dtype="float32")


def embed_query(query: str) -> np.ndarray:
    """Embed a single query string. Returns shape (1, dim)."""
    return embed_texts([query], is_query=True)
