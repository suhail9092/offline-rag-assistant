"""
app/api/routes/admin.py
-----------------------
GET /api/admin/stats — system statistics dashboard data.
DELETE /api/admin/cache — clear the query + embedding cache.
"""

import logging
from pathlib import Path

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import List

from config.settings import settings

logger = logging.getLogger(__name__)
router = APIRouter()


class SystemStats(BaseModel):
    total_chunks: int
    unique_sources: List[str]
    vector_index_size_mb: float
    cache_size_mb: float
    logs_size_mb: float
    embedding_model: str
    llm_model: str
    llm_backend: str


@router.get("/admin/stats", response_model=SystemStats)
def get_stats():
    """Return system statistics for the admin dashboard."""
    try:
        from core.retriever import get_chunk_count, get_sources
        total_chunks = get_chunk_count()
        unique_sources = get_sources()
    except Exception:
        total_chunks = 0
        unique_sources = []

    def _dir_size_mb(path: Path) -> float:
        if not path.exists():
            return 0.0
        total = sum(f.stat().st_size for f in path.rglob("*") if f.is_file())
        return round(total / (1024 * 1024), 2)

    return SystemStats(
        total_chunks=total_chunks,
        unique_sources=unique_sources,
        vector_index_size_mb=_dir_size_mb(settings.paths.vector_dir),
        cache_size_mb=_dir_size_mb(settings.paths.cache_dir),
        logs_size_mb=_dir_size_mb(settings.paths.logs_dir),
        embedding_model=settings.embedding.model_name,
        llm_model=str(settings.llm.model_path.name),
        llm_backend=settings.llm.backend,
    )


@router.delete("/admin/cache")
def clear_cache():
    """Clear embedding and query cache."""
    cleared = []
    cache_dir = settings.paths.cache_dir
    for f in cache_dir.glob("*"):
        try:
            f.unlink()
            cleared.append(f.name)
        except Exception as e:
            logger.warning(f"Could not delete cache file {f.name}: {e}")
    return {"message": "Cache cleared", "files_removed": cleared}
