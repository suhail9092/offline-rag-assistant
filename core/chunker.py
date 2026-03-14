"""
core/chunker.py
---------------
Document chunking strategies with metadata enrichment.
Supports: PDF, DOCX, TXT, Markdown

Output format per chunk:
    {
        "text": str,
        "source": str,        # filename
        "page": int | "N/A",
        "section": str,
        "char_count": int,
        "doc_type": str,
        "ingested_at": str,
    }
"""

import logging
from pathlib import Path
from datetime import datetime
from typing import List, Dict

from config.settings import settings

logger = logging.getLogger(__name__)


def _chunk_text(text: str, source: str, page=None, section: str = "") -> List[Dict]:
    """
    Split text into overlapping chunks using recursive character splitting.
    Returns list of chunk dicts with metadata.
    """
    cfg = settings.chunking
    chunk_size = cfg.chunk_size       # approximate char size (4 chars ≈ 1 token)
    char_size = chunk_size * 4        # convert tokens → chars
    overlap = cfg.chunk_overlap * 4

    separators = cfg.separators
    chunks = []
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # Simple recursive split
    def split(txt: str, seps: List[str]) -> List[str]:
        if not seps:
            return [txt[i:i + char_size] for i in range(0, len(txt), char_size - overlap)]
        sep = seps[0]
        parts = txt.split(sep) if sep else list(txt)
        result, current = [], ""
        for part in parts:
            candidate = current + sep + part if current else part
            if len(candidate) <= char_size:
                current = candidate
            else:
                if current:
                    result.append(current)
                if len(part) > char_size:
                    result.extend(split(part, seps[1:]))
                    current = ""
                else:
                    current = part
        if current:
            result.append(current)
        return result

    raw_pieces = split(text, separators)

    # Add overlap between consecutive chunks
    merged = []
    for i, piece in enumerate(raw_pieces):
        if i > 0 and len(merged) > 0:
            # Prepend tail of previous chunk as overlap context
            overlap_text = raw_pieces[i - 1][-overlap:] if len(raw_pieces[i - 1]) > overlap else raw_pieces[i - 1]
            piece = overlap_text + " " + piece
        merged.append(piece.strip())

    for piece in merged:
        if len(piece) < 50:   # Skip trivially short chunks
            continue
        chunks.append({
            "text": piece,
            "source": source,
            "page": page if page is not None else "N/A",
            "section": section,
            "char_count": len(piece),
            "doc_type": Path(source).suffix.lstrip(".") if source else "unknown",
            "ingested_at": timestamp,
        })

    return chunks


def chunk_txt(file_path: Path) -> List[Dict]:
    """Load a .txt or .md file and split into chunks."""
    text = file_path.read_text(encoding="utf-8", errors="ignore")
    return _chunk_text(text, source=file_path.name)


def chunk_pdf(file_path: Path) -> List[Dict]:
    """Load a PDF and split page-by-page into chunks."""
    try:
        import fitz  # PyMuPDF
    except ImportError:
        raise ImportError("Install PyMuPDF: pip install pymupdf")

    doc = fitz.open(str(file_path))
    all_chunks = []
    for page_num in range(len(doc)):
        page = doc[page_num]
        text = page.get_text("text").strip()
        if text:
            chunks = _chunk_text(text, source=file_path.name, page=page_num + 1)
            all_chunks.extend(chunks)
    doc.close()
    return all_chunks


def chunk_docx(file_path: Path) -> List[Dict]:
    """Load a .docx file and split into chunks, preserving heading structure."""
    try:
        from docx import Document
    except ImportError:
        raise ImportError("Install python-docx: pip install python-docx")

    doc = Document(str(file_path))
    all_chunks = []
    current_section = ""
    buffer = ""

    for para in doc.paragraphs:
        style_name = para.style.name.lower()
        text = para.text.strip()
        if not text:
            continue

        if "heading" in style_name:
            # Flush buffer before new section
            if buffer.strip():
                all_chunks.extend(_chunk_text(buffer.strip(), source=file_path.name, section=current_section))
            current_section = text
            buffer = ""
        else:
            buffer += " " + text

    if buffer.strip():
        all_chunks.extend(_chunk_text(buffer.strip(), source=file_path.name, section=current_section))

    return all_chunks


def chunk_file(file_path: Path) -> List[Dict]:
    """Route a file to the correct chunker based on extension."""
    ext = file_path.suffix.lower()
    if ext == ".pdf":
        return chunk_pdf(file_path)
    elif ext in (".txt", ".md"):
        return chunk_txt(file_path)
    elif ext == ".docx":
        return chunk_docx(file_path)
    else:
        logger.warning(f"Unsupported file type: {ext} — skipping {file_path.name}")
        return []
