"""
app/ui/pages/dashboard.py
--------------------------
Admin Dashboard: system metrics, query logs, knowledge base overview.
"""

import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent.parent))

import streamlit as st
from datetime import datetime

from config.settings import settings


def _load_history():
    path = settings.memory.path
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return []
    return []


def render():
    st.markdown("# 📊 Admin Dashboard")
    st.markdown(
        "<p style='color:#6b7280;margin-top:-8px'>System health, knowledge base stats, and query logs</p>",
        unsafe_allow_html=True,
    )
    st.divider()

    # ── System Metrics ───────────────────────────────────────────────
    st.markdown("### 🖥️ System Status")
    try:
        from core.retriever import get_chunk_count, get_sources
        chunk_count = get_chunk_count()
        sources = get_sources()
        db_ok = True
    except Exception:
        chunk_count = 0
        sources = []
        db_ok = False

    def _dir_mb(p: Path) -> str:
        if not p.exists():
            return "0 MB"
        sz = sum(f.stat().st_size for f in p.rglob("*") if f.is_file())
        return f"{sz / (1024*1024):.1f} MB"

    cols = st.columns(4)
    metrics = [
        ("🗂️ Total Chunks",    str(chunk_count),                      "#6366f1"),
        ("📚 Sources",         str(len(sources)),                     "#22c55e"),
        ("💾 Vector DB Size",  _dir_mb(settings.paths.vector_dir),    "#f59e0b"),
        ("⚡ Cache Size",      _dir_mb(settings.paths.cache_dir),     "#a78bfa"),
    ]
    for col, (label, value, color) in zip(cols, metrics):
        with col:
            st.markdown(
                f"<div class='metric-card'>"
                f"<div style='font-size:1.8rem;font-weight:700;color:{color}'>{value}</div>"
                f"<div style='color:#6b7280;font-size:0.8rem'>{label}</div></div>",
                unsafe_allow_html=True,
            )

    st.divider()

    # ── Model Info ───────────────────────────────────────────────────
    st.markdown("### 🤖 Model Configuration")
    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("<div class='card'>", unsafe_allow_html=True)
        st.markdown("**Embedding Model**")
        st.code(settings.embedding.model_name, language=None)
        st.markdown(f"Device: `{settings.embedding.device}`  |  Batch: `{settings.embedding.batch_size}`")
        st.markdown("</div>", unsafe_allow_html=True)
    with col_b:
        st.markdown("<div class='card'>", unsafe_allow_html=True)
        st.markdown("**LLM**")
        st.code(settings.llm.model_path.name, language=None)
        st.markdown(
            f"Backend: `{settings.llm.backend}`  |  "
            f"Context: `{settings.llm.n_ctx}`  |  "
            f"Threads: `{settings.llm.n_threads}`"
        )
        st.markdown("</div>", unsafe_allow_html=True)

    st.divider()

    # ── Knowledge Base ───────────────────────────────────────────────
    st.markdown("### 📚 Indexed Sources")
    if sources:
        for src in sorted(sources):
            st.markdown(f"  - 📄 `{src}`")
    else:
        st.info("No documents indexed yet. Go to **Upload Documents** to add files.")

    st.divider()

    # ── Query History ────────────────────────────────────────────────
    st.markdown("### 🕓 Recent Query History")
    history = _load_history()

    if not history:
        st.info("No queries logged yet.")
    else:
        st.markdown(f"Total conversations: **{len(history)}**")
        for turn in reversed(history[-20:]):   # Show last 20
            with st.expander(f"🧑 {turn['question'][:80]}...  —  {turn.get('timestamp','')}", expanded=False):
                st.markdown(f"**Answer:** {turn['answer'][:500]}")
                if turn.get("sources"):
                    st.markdown(f"**Sources:** {', '.join(turn['sources'])}")

    st.divider()

    # ── Cache Controls ───────────────────────────────────────────────
    st.markdown("### 🛠️ Maintenance")
    col1, col2 = st.columns(2)
    with col1:
        if st.button("🗑️ Clear Embedding Cache", use_container_width=True):
            cache_file = settings.embedding.cache_path
            if cache_file.exists():
                cache_file.unlink()
                st.success("Embedding cache cleared.")
            else:
                st.info("Cache is already empty.")
    with col2:
        if st.button("🗑️ Clear Query History", use_container_width=True):
            history_path = settings.memory.path
            if history_path.exists():
                history_path.write_text("[]", encoding="utf-8")
                st.success("Query history cleared.")
            else:
                st.info("History is already empty.")
