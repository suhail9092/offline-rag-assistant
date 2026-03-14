"""
app/api/main.py
---------------
FastAPI application factory.
Run with: uvicorn app.api.main:app --host 127.0.0.1 --port 8000
"""

import requests
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from config.settings import settings
from app.api.routes import query, ingest, admin

app = FastAPI(
    title=settings.name,
    version=settings.version,
    description="Offline AI RAG Assistant — REST API",
    docs_url="/docs",
    redoc_url=None,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:8501"],  # Streamlit origin
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(query.router,  prefix="/api", tags=["Query"])
app.include_router(ingest.router, prefix="/api", tags=["Ingest"])
app.include_router(admin.router,  prefix="/api", tags=["Admin"])


@app.get("/health", tags=["Health"])
def health():
    return {"status": "ok", "version": settings.version, "offline": settings.offline}


@app.get("/worker-status", tags=["Health"])
def worker_status():
    if getattr(settings, "worker_mode", "monolithic") != "master":
        return {"worker_mode": getattr(settings, "worker_mode", "monolithic"), "status": "not_master"}
    
    statuses = {}
    for url in getattr(settings, "slave_urls", []):
        try:
            # health endpoint on worker is /health. We'll derive it from the generate url.
            # Example slave url: http://127.0.0.1:8001/generate -> http://127.0.0.1:8001/health
            base_url = url.rsplit("/", 1)[0]
            health_url = f"{base_url}/health"
            resp = requests.get(health_url, timeout=2)
            statuses[url] = "online" if resp.status_code == 200 else "error"
        except Exception:
            statuses[url] = "offline"
            
    return {"worker_mode": "master", "slaves": statuses}
