"""
core/ingestor.py
----------------
Full ingestion pipeline:
1. Load documents from data/raw/
2. Chunk with metadata enrichment
3. Batch embed with the embedding model
4. Persist to FAISS index + chunks.pkl
"""

import pickle
import logging
from pathlib import Path
from typing import List, Dict, Optional

import numpy as np
import faiss

from config.settings import settings
from core.chunker import chunk_file
from core.embedder import embed_texts

logger = logging.getLogger(__name__)


def load_documents(data_dir: Optional[Path] = None) -> List[Path]:
    """List all supported document files in the data directory."""
    data_dir = data_dir or settings.paths.data_dir
    supported = set(settings.chunking.supported_extensions)
    files = [f for f in data_dir.rglob("*") if f.suffix.lower() in supported]
    logger.info(f"Found {len(files)} document(s) in {data_dir}")
    return files


def ingest(
    data_dir: Optional[Path] = None,
    vector_dir: Optional[Path] = None,
    overwrite: bool = False,
) -> Dict:
    """
    Run the full ingestion pipeline.

    Returns:
        Summary dict: {files_processed, total_chunks, embedding_dim}
    """
    data_dir = data_dir or settings.paths.data_dir
    vector_dir = vector_dir or settings.paths.vector_dir
    vector_dir.mkdir(parents=True, exist_ok=True)

    index_path = vector_dir / "faiss.index"
    chunks_path = vector_dir / "chunks.pkl"

    existing_chunks: List[Dict] = []
    existing_sources = set()

    # Load existing store (incremental ingest)
    if not overwrite and index_path.exists() and chunks_path.exists():
        logger.info("Existing vector store found — running incremental ingest.")
        with open(chunks_path, "rb") as f:
            existing_chunks = pickle.load(f)
        existing_sources = set(c.get("source", "") for c in existing_chunks)
        logger.info(f"  {len(existing_chunks)} existing chunks loaded from {len(existing_sources)} source(s)")

    # Discover and chunk documents
    files = load_documents(data_dir)
    if not files:
        logger.warning(f"No supported documents found in {data_dir}")
        return {"files_processed": 0, "total_chunks": len(existing_chunks)}

    new_chunks: List[Dict] = []
    files_processed = 0

    for file_path in files:
        if file_path.name in existing_sources:
            logger.info(f"  Skipping (already ingested): {file_path.name}")
            continue

        logger.info(f"  Chunking: {file_path.name}")
        try:
            chunks = chunk_file(file_path)
            new_chunks.extend(chunks)
            files_processed += 1
            logger.info(f"    → {len(chunks)} chunks")
        except Exception as e:
            logger.error(f"    ❌ Failed to chunk {file_path.name}: {e}")

    if not new_chunks:
        logger.info("No new documents to ingest.")
        return {"files_processed": 0, "total_chunks": len(existing_chunks)}

    # Embed new chunks
    logger.info(f"Embedding {len(new_chunks)} new chunks...")
    texts = [c["text"] for c in new_chunks]
    new_embeddings = embed_texts(texts, is_query=False)   # shape (N, dim)

    # Build / update FAISS index
    dim = new_embeddings.shape[1]
    all_chunks = existing_chunks + new_chunks

    if overwrite or not index_path.exists():
        logger.info(f"Building new FAISS index (dim={dim})")
        index = faiss.IndexFlatIP(dim)   # Inner product — works with normalized vectors
    else:
        logger.info("Loading existing FAISS index for update")
        index = faiss.read_index(str(index_path))
        if index.d != dim:
            logger.warning(
                f"Embedding dimension mismatch (existing={index.d}, new={dim}). "
                "Rebuilding index from scratch."
            )
            index = faiss.IndexFlatIP(dim)
            all_chunks = new_chunks
            # Re-embed all chunks
            texts_all = [c["text"] for c in all_chunks]
            new_embeddings = embed_texts(texts_all)

    index.add(new_embeddings)

    # Persist
    faiss.write_index(index, str(index_path))
    with open(chunks_path, "wb") as f:
        pickle.dump(all_chunks, f)

    logger.info(
        f"✅ Ingest complete — {files_processed} file(s), "
        f"{len(new_chunks)} new chunks, "
        f"{len(all_chunks)} total chunks"
    )

    return {
        "files_processed": files_processed,
        "new_chunks": len(new_chunks),
        "total_chunks": len(all_chunks),
        "embedding_dim": dim,
    }
