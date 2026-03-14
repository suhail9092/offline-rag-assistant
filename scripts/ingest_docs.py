"""
scripts/ingest_docs.py
----------------------
One-shot CLI script to ingest all documents from data/raw/.
Usage:
    python scripts/ingest_docs.py
    python scripts/ingest_docs.py --overwrite
"""

import sys
import argparse
import logging
from pathlib import Path

# Ensure project root on path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config.settings import settings
from core.ingestor import ingest

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)


def main():
    parser = argparse.ArgumentParser(description="Ingest documents into the RAG vector store.")
    parser.add_argument("--overwrite", action="store_true", help="Rebuild index from scratch")
    parser.add_argument(
        "--data-dir", type=str, default=None,
        help=f"Path to documents folder (default: {settings.paths.data_dir})"
    )
    args = parser.parse_args()

    data_dir = Path(args.data_dir) if args.data_dir else settings.paths.data_dir

    print(f"\n{'='*55}")
    print(f"  🧠 Offline RAG Assistant — Document Ingestion")
    print(f"{'='*55}")
    print(f"  Data dir : {data_dir}")
    print(f"  Vector DB: {settings.paths.vector_dir}")
    print(f"  Overwrite: {args.overwrite}")
    print(f"{'='*55}\n")

    result = ingest(data_dir=data_dir, overwrite=args.overwrite)

    print(f"\n✅ Ingestion complete!")
    print(f"   Files processed : {result.get('files_processed', 0)}")
    print(f"   New chunks      : {result.get('new_chunks', 0)}")
    print(f"   Total chunks    : {result.get('total_chunks', 0)}")
    if "embedding_dim" in result:
        print(f"   Embedding dim   : {result['embedding_dim']}")


if __name__ == "__main__":
    main()
