"""
app/ui/pages/upload.py
----------------------
Document Upload page — drag-and-drop files, trigger ingestion pipeline.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent.parent))

import shutil
import streamlit as st

from config.settings import settings
from core.ingestor import ingest
from core.retriever import get_chunk_count, get_sources


def render():
    st.markdown("# 📁 Upload Documents")
    st.markdown(
        "<p style='color:#6b7280;margin-top:-8px'>Add PDF, DOCX, or TXT files to your knowledge base</p>",
        unsafe_allow_html=True,
    )
    st.divider()

    # ── Current Knowledge Base Status ───────────────────────────────
    try:
        chunk_count = get_chunk_count()
        sources = get_sources()
        has_db = True
    except Exception:
        chunk_count = 0
        sources = []
        has_db = False

    col1, col2 = st.columns(2)
    with col1:
        st.markdown(
            f"<div class='metric-card'>"
            f"<div style='font-size:2rem;font-weight:700;color:#6366f1'>{chunk_count}</div>"
            f"<div style='color:#6b7280;font-size:0.85rem'>Indexed Chunks</div></div>",
            unsafe_allow_html=True,
        )
    with col2:
        st.markdown(
            f"<div class='metric-card'>"
            f"<div style='font-size:2rem;font-weight:700;color:#22c55e'>{len(sources)}</div>"
            f"<div style='color:#6b7280;font-size:0.85rem'>Source Documents</div></div>",
            unsafe_allow_html=True,
        )

    if sources:
        st.markdown("**📚 Indexed Sources:**")
        for src in sorted(sources):
            st.markdown(f"  - `{src}`")

    st.divider()

    # ── File Upload ──────────────────────────────────────────────────
    st.markdown("### ➕ Add New Documents")
    uploaded_files = st.file_uploader(
        "Drag and drop files here",
        type=["pdf", "txt", "docx", "md"],
        accept_multiple_files=True,
        help="Supported formats: PDF, DOCX, TXT, Markdown",
    )

    data_dir = settings.paths.data_dir
    data_dir.mkdir(parents=True, exist_ok=True)

    if uploaded_files:
        st.markdown(f"**{len(uploaded_files)} file(s) ready to upload:**")
        for f in uploaded_files:
            st.markdown(f"  - 📄 `{f.name}` ({f.size / 1024:.1f} KB)")

        overwrite = st.checkbox("♻️ Rebuild index from scratch (overwrite)", value=False)

        if st.button("🚀 Upload & Ingest", type="primary", use_container_width=True):
            saved = []
            with st.status("Uploading files...", expanded=True) as status:
                for f in uploaded_files:
                    dest = data_dir / f.name
                    with open(dest, "wb") as out:
                        shutil.copyfileobj(f, out)
                    saved.append(f.name)
                    st.write(f"✅ Saved: `{f.name}`")

                status.update(label="Running ingestion pipeline...", state="running")
                try:
                    result = ingest(overwrite=overwrite)
                    status.update(label="✅ Ingestion complete!", state="complete")
                    st.success(
                        f"**Done!** Processed {result['files_processed']} file(s) → "
                        f"{result.get('new_chunks', 0)} new chunks "
                        f"({result['total_chunks']} total)"
                    )
                    st.balloons()
                except Exception as e:
                    status.update(label="❌ Ingestion failed", state="error")
                    st.error(f"Ingestion error: {e}")

    else:
        st.markdown(
            "<div class='card' style='text-align:center;color:#6b7280;padding:2rem'>"
            "📂 Drag files above to get started</div>",
            unsafe_allow_html=True,
        )

    st.divider()
    st.markdown("### 🗂️ Manual Ingest (from data/raw/ folder)")
    st.caption(f"Will ingest all documents from: `{data_dir}`")

    col_a, col_b = st.columns(2)
    with col_a:
        if st.button("▶ Run Ingest (incremental)", use_container_width=True):
            with st.spinner("Running..."):
                try:
                    result = ingest()
                    st.success(
                        f"✅ {result['files_processed']} new file(s), "
                        f"{result['total_chunks']} total chunks"
                    )
                except Exception as e:
                    st.error(f"Error: {e}")
    with col_b:
        if st.button("♻️ Rebuild (overwrite all)", use_container_width=True):
            with st.spinner("Rebuilding index..."):
                try:
                    result = ingest(overwrite=True)
                    st.success(f"✅ Rebuilt index — {result['total_chunks']} chunks")
                except Exception as e:
                    st.error(f"Error: {e}")
