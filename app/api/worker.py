"""
app/api/worker.py
-----------------
Dedicated LLM Worker (Slave) node.
Run with: uvicorn app.api.worker:app --host 0.0.0.0 --port 8001
"""

import time
import logging
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from config.settings import settings
from core.generator import generate_raw

logger = logging.getLogger(__name__)

app = FastAPI(
    title=settings.name + " - Slave Worker",
    version=settings.version,
    description="Offline AI RAG Assistant — LLM Worker Node",
)


class GenerateRequest(BaseModel):
    prompt: str
    do_sample: bool = False
    temperature: float = 0.1
    top_p: float = 0.9


class GenerateResponse(BaseModel):
    answer: str
    latency_seconds: float


@app.post("/generate", response_model=GenerateResponse)
def generate(request: GenerateRequest):
    """
    Accepts a raw prompt and returns the generated text from the local LLM.
    """
    if not request.prompt.strip():
        raise HTTPException(status_code=400, detail="Prompt cannot be empty.")

    try:
        t0 = time.time()
        answer = generate_raw(
            prompt=request.prompt,
            do_sample=request.do_sample,
            temperature=request.temperature,
            top_p=request.top_p
        )
        latency = round(time.time() - t0, 3)
        return GenerateResponse(answer=answer, latency_seconds=latency)
    except Exception as e:
        logger.exception(f"Worker generation failed: {e}")
        raise HTTPException(status_code=500, detail=f"Internal worker error: {e}")


@app.get("/health")
def health():
    return {"status": "ok", "role": "slave"}
