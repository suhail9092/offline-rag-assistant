"""
scripts/download_models.py
--------------------------
Pre-download all required models for offline use.
Run ONCE while connected to the internet, then the system works fully offline.

Usage:
    python scripts/download_models.py
    python scripts/download_models.py --skip-llm   (skip large GGUF download)
"""

import sys
import os
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config.settings import settings

# --- FORCIBLY ALLOW INTERNET FOR DOWNLOAD ---
# settings.py sets these to '1' if app.offline is true. 
# We must override them here to actually download the models.
os.environ["TRANSFORMERS_OFFLINE"] = "0"
os.environ["HF_HUB_OFFLINE"] = "0"
if "TRANSFORMERS_OFFLINE" in os.environ: del os.environ["TRANSFORMERS_OFFLINE"]
if "HF_HUB_OFFLINE" in os.environ: del os.environ["HF_HUB_OFFLINE"]
# --------------------------------------------


def download_embedding_model(models_dir: Path):
    from sentence_transformers import SentenceTransformer
    print("\n[1/3] Downloading embedding model: BAAI/bge-small-en-v1.5")
    save_path = models_dir / "embeddings" / "bge-small-en-v1.5"
    save_path.mkdir(parents=True, exist_ok=True)
    model = SentenceTransformer("BAAI/bge-small-en-v1.5")
    model.save(str(save_path))
    print(f"    ✅ Saved to: {save_path}")


def download_reranker_model(models_dir: Path):
    from sentence_transformers import CrossEncoder
    print("\n[2/3] Downloading re-ranker: cross-encoder/ms-marco-MiniLM-L-6-v2")
    save_path = models_dir / "reranker" / "cross-encoder-ms-marco-MiniLM-L-6-v2"
    save_path.mkdir(parents=True, exist_ok=True)
    model = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
    model.save(str(save_path))
    print(f"    ✅ Saved to: {save_path}")


def download_llm_model(models_dir: Path):
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from config.settings import settings
    
    model_id = settings.llm.model_id
    save_path = settings.llm.model_path
    
    print(f"\n[3/3] Downloading LLM: {model_id}")
    print(f"    (This may take a while depending on your connection...)")
    
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(model_id, trust_remote_code=True)
    
    # Save locally to the path defined in config
    save_path.mkdir(parents=True, exist_ok=True)
    tokenizer.save_pretrained(str(save_path))
    model.save_pretrained(str(save_path))
    print(f"    ✅ Saved to: {save_path}")


def main():
    parser = argparse.ArgumentParser(description="Download all models for offline use.")
    parser.add_argument("--skip-embedding", action="store_true")
    parser.add_argument("--skip-reranker", action="store_true")
    parser.add_argument("--skip-llm", action="store_true")
    args = parser.parse_args()

    models_dir = Path(__file__).resolve().parent.parent / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*55}")
    print(f"  🧠 Offline RAG — Model Download (Transformers)")
    print(f"{'='*55}")
    print(f"  Saving to: {models_dir}")

    if not args.skip_embedding:
        download_embedding_model(models_dir)

    if not args.skip_reranker:
        download_reranker_model(models_dir)

    if not args.skip_llm:
        download_llm_model(models_dir)

    print("\n✅ All models ready. Your system can now work 100% offline.\n")


if __name__ == "__main__":
    main()
