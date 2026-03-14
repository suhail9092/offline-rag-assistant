"""
config/settings.py
------------------
Central configuration manager.
Loads config.yaml and resolves all paths relative to the project root.
Usage:
    from config.settings import settings
    print(settings.llm.model_path)
"""

import os
import yaml
from pathlib import Path
from dataclasses import dataclass, field
from typing import List, Optional

# ---------------------------------------------------
# Project root = parent of this file's directory
# ---------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _abs(relative_path: str) -> Path:
    """Resolve a relative path against the project root."""
    return PROJECT_ROOT / relative_path


# ---------------------------------------------------
# Dataclasses for each config section
# ---------------------------------------------------

@dataclass
class ModelInfo:
    id: str
    name: str
    description: str
    size: str


@dataclass
class PathsConfig:
    models_dir: Path
    vector_dir: Path
    data_dir: Path
    processed_dir: Path
    cache_dir: Path
    logs_dir: Path
    chat_history: Path


@dataclass
class EmbeddingConfig:
    model_name: str
    model_path: Path
    fallback_path: Path
    device: str
    batch_size: int
    normalize: bool
    cache_enabled: bool
    cache_path: Path


@dataclass
class LLMConfig:
    backend: str          # "llama_cpp" or "transformers"
    model_id: str
    model_path: Path
    fallback_id: str
    fallback_path: Path
    device: str
    n_ctx: int
    n_threads: int
    n_gpu_layers: int
    n_batch: int
    max_new_tokens: int
    temperature: float
    top_p: float
    repetition_penalty: float
    stop_sequences: List[str]


@dataclass
class RetrievalConfig:
    top_k: int
    top_n_after_rerank: int
    confidence_threshold: float
    use_reranker: bool
    reranker_model: Path


@dataclass
class ChunkingConfig:
    chunk_size: int
    chunk_overlap: int
    separators: List[str]
    supported_extensions: List[str]


@dataclass
class MemoryConfig:
    max_turns: int
    persist: bool
    path: Path


@dataclass
class CacheConfig:
    enabled: bool
    backend: str
    sqlite_path: Path
    ttl_seconds: int


@dataclass
class APIConfig:
    host: str
    port: int
    reload: bool
    api_key_enabled: bool


@dataclass
class LoggingConfig:
    level: str
    log_file: Path
    query_log: Path
    rotation: str
    retention: str


@dataclass
class AppConfig:
    name: str
    version: str
    debug: bool
    offline: bool
    worker_mode: str
    slave_urls: List[str]
    paths: PathsConfig
    embedding: EmbeddingConfig
    llm: LLMConfig
    retrieval: RetrievalConfig
    chunking: ChunkingConfig
    memory: MemoryConfig
    cache: CacheConfig
    api: APIConfig
    logging: LoggingConfig
    models_library: List[ModelInfo]


# ---------------------------------------------------
# Loader
# ---------------------------------------------------

def _load_config() -> AppConfig:
    config_path = PROJECT_ROOT / "config" / "config.yaml"
    with open(config_path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    p = raw["paths"]
    e = raw["embedding"]
    l = raw["llm"]
    r = raw["retrieval"]
    c = raw["chunking"]
    m = raw["memory"]
    ca = raw["cache"]
    api = raw["api"]
    lg = raw["logging"]
    app = raw["app"]

    return AppConfig(
        name=app["name"],
        version=app["version"],
        debug=app["debug"],
        offline=app["offline"],
        worker_mode=os.environ.get("WORKER_MODE", app.get("worker_mode", "monolithic")),
        slave_urls=app.get("slave_urls", ["http://127.0.0.1:8001/generate"]),
        paths=PathsConfig(
            models_dir=_abs(p["models_dir"]),
            vector_dir=_abs(p["vector_dir"]),
            data_dir=_abs(p["data_dir"]),
            processed_dir=_abs(p["processed_dir"]),
            cache_dir=_abs(p["cache_dir"]),
            logs_dir=_abs(p["logs_dir"]),
            chat_history=_abs(p["chat_history"]),
        ),
        embedding=EmbeddingConfig(
            model_name=e["model_name"],
            model_path=_abs(e["model_path"]),
            fallback_path=_abs(e["fallback_path"]),
            device=e["device"],
            batch_size=e["batch_size"],
            normalize=e["normalize"],
            cache_enabled=e["cache_enabled"],
            cache_path=_abs(e["cache_path"]),
        ),
        llm=LLMConfig(
            backend=l["backend"],
            model_id=l.get("model_id", ""),
            model_path=_abs(l["model_path"]),
            fallback_id=l.get("fallback_id", ""),
            fallback_path=_abs(l["fallback_path"]),
            device=l.get("device", "cpu"),
            n_ctx=l["n_ctx"],
            n_threads=l["n_threads"],
            n_gpu_layers=l["n_gpu_layers"],
            n_batch=l["n_batch"],
            max_new_tokens=l["max_new_tokens"],
            temperature=l["temperature"],
            top_p=l["top_p"],
            repetition_penalty=l["repetition_penalty"],
            stop_sequences=l["stop_sequences"],
        ),
        retrieval=RetrievalConfig(
            top_k=r["top_k"],
            top_n_after_rerank=r["top_n_after_rerank"],
            confidence_threshold=r["confidence_threshold"],
            use_reranker=r["use_reranker"],
            reranker_model=_abs(r["reranker_model"]),
        ),
        chunking=ChunkingConfig(
            chunk_size=c["chunk_size"],
            chunk_overlap=c["chunk_overlap"],
            separators=c["separators"],
            supported_extensions=c["supported_extensions"],
        ),
        memory=MemoryConfig(
            max_turns=m["max_turns"],
            persist=m["persist"],
            path=_abs(m["path"]),
        ),
        cache=CacheConfig(
            enabled=ca["enabled"],
            backend=ca["backend"],
            sqlite_path=_abs(ca["sqlite_path"]),
            ttl_seconds=ca["ttl_seconds"],
        ),
        api=APIConfig(
            host=api["host"],
            port=api["port"],
            reload=api["reload"],
            api_key_enabled=api["api_key_enabled"],
        ),
        logging=LoggingConfig(
            level=lg["level"],
            log_file=_abs(lg["log_file"]),
            query_log=_abs(lg["query_log"]),
            rotation=lg["rotation"],
            retention=lg["retention"],
        ),
        models_library=[
            ModelInfo(**m) for m in raw.get("models_library", [])
        ]
    )


# ---------------------------------------------------
# Singleton — import this everywhere
# ---------------------------------------------------
settings: AppConfig = _load_config()

# Ensure critical directories exist on import
for _dir in [
    settings.paths.cache_dir,
    settings.paths.logs_dir,
    settings.paths.vector_dir,
    settings.paths.models_dir,
]:
    _dir.mkdir(parents=True, exist_ok=True)

# Apply offline env vars immediately
if settings.offline:
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_HUB_OFFLINE"] = "1"
