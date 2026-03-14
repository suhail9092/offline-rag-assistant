"""
app/api/routes/query.py
-----------------------
POST /api/query — Full RAG query endpoint.
"""

import logging
from datetime import datetime
from typing import Optional, List

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from config.settings import settings
from core.embedder import embed_query
from core.retriever import retrieve
from core.reranker import rerank
from core.generator import generate_answer
from core.memory import SessionMemoryManager

logger = logging.getLogger(__name__)
router = APIRouter()

# Multi-user session memory manager
_memory_manager = SessionMemoryManager()


class QueryRequest(BaseModel):
    query: str
    session_id: Optional[str] = "default"
    top_k: Optional[int] = None
    use_memory: Optional[bool] = True


class SourceCitation(BaseModel):
    source: str
    page: str | int
    confidence: float


class QueryResponse(BaseModel):
    query: str
    answer: str
    sources: List[SourceCitation]
    confidence: float          # Top chunk confidence
    latency_seconds: float
    timestamp: str


@router.post("/query", response_model=QueryResponse)
def query_rag(request: QueryRequest):
    """
    Main RAG query endpoint.
    Embeds query → retrieves → reranks → generates answer.
    """
    q = request.query.strip()
    if not q:
        raise HTTPException(status_code=400, detail="Query cannot be empty.")

    try:
        # 1. Embed query
        q_emb = embed_query(q)

        # 2. Dense retrieval
        candidates = retrieve(q_emb, top_k=request.top_k or settings.retrieval.top_k)

        # 3. Check confidence threshold
        if not candidates or candidates[0]["confidence"] < settings.retrieval.confidence_threshold:
            return QueryResponse(
                query=q,
                answer="I could not find relevant information in the provided documents.",
                sources=[],
                confidence=candidates[0]["confidence"] if candidates else 0.0,
                latency_seconds=0.0,
                timestamp=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            )

        # 4. Re-rank
        top_chunks = rerank(q, candidates)

        # 5. Memory Management (Session-based)
        session_memory = _memory_manager.get_memory(request.session_id)
        memory_text = session_memory.get_memory_text() if request.use_memory else ""

        # 6. Generate answer
        answer, latency = generate_answer(q, top_chunks, memory_text)

        # 7. Update memory for THIS session
        unique_sources = list({c["source"] for c in top_chunks})
        session_memory.add_turn(q, answer, unique_sources)

        # 8. Build response
        sources = [
            SourceCitation(
                source=c["source"],
                page=c["page"],
                confidence=round(c["confidence"], 3),
            )
            for c in top_chunks
        ]

        return QueryResponse(
            query=q,
            answer=answer,
            sources=sources,
            confidence=round(top_chunks[0]["confidence"], 3),
            latency_seconds=latency,
            timestamp=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        )

    except FileNotFoundError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        logger.exception(f"Query failed: {e}")
        raise HTTPException(status_code=500, detail=f"Internal error: {e}")
