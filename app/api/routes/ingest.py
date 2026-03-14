"""
app/api/routes/ingest.py
------------------------
POST /api/ingest — trigger document ingestion pipeline.
POST /api/ingest/upload — upload a file and ingest it.
"""

import shutil
import logging
from pathlib import Path

from fastapi import APIRouter, HTTPException, UploadFile, File, BackgroundTasks
from pydantic import BaseModel

from config.settings import settings
from core.ingestor import ingest

logger = logging.getLogger(__name__)
router = APIRouter()

_ingest_status = {"running": False, "last_result": None}


class IngestResponse(BaseModel):
    message: str
    files_processed: int
    total_chunks: int


def _run_ingest(overwrite: bool = False):
    _ingest_status["running"] = True
    try:
        result = ingest(overwrite=overwrite)
        _ingest_status["last_result"] = result
    except Exception as e:
        _ingest_status["last_result"] = {"error": str(e)}
        logger.error(f"Background ingest failed: {e}")
    finally:
        _ingest_status["running"] = False


@router.post("/ingest", response_model=IngestResponse)
def trigger_ingest(background_tasks: BackgroundTasks, overwrite: bool = False):
    """Trigger the ingestion pipeline on documents in data/raw/."""
    if _ingest_status["running"]:
        raise HTTPException(status_code=409, detail="Ingest is already running.")
    background_tasks.add_task(_run_ingest, overwrite=overwrite)
    return IngestResponse(message="Ingest started in background", files_processed=0, total_chunks=0)


@router.get("/ingest/status")
def ingest_status():
    """Check the status of the last ingest run."""
    return {
        "running": _ingest_status["running"],
        "last_result": _ingest_status["last_result"],
    }


@router.post("/ingest/upload")
async def upload_and_ingest(file: UploadFile = File(...)):
    """Upload a document file and ingest it immediately."""
    allowed_exts = set(settings.chunking.supported_extensions)
    suffix = Path(file.filename).suffix.lower()
    if suffix not in allowed_exts:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{suffix}'. Allowed: {allowed_exts}",
        )

    save_path = settings.paths.data_dir / file.filename
    save_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        with open(save_path, "wb") as f:
            shutil.copyfileobj(file.file, f)
        logger.info(f"Uploaded: {file.filename}")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Upload failed: {e}")

    # Run ingest synchronously for single file
    try:
        result = ingest()
        return {
            "message": f"'{file.filename}' uploaded and ingested.",
            "files_processed": result.get("files_processed", 0),
            "total_chunks": result.get("total_chunks", 0),
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ingest failed: {e}")
