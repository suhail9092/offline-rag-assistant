"""
app/ui/streamlit_app.py
-----------------------
Main Streamlit entry point.
Run with: streamlit run app/ui/streamlit_app.py

Pages:
  💬 Chat       — interactive RAG Q&A
  📁 Upload     — document ingestion
  📊 Dashboard  — system statistics
"""

import sys
from pathlib import Path

# Ensure project root is on the path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import streamlit as st

# ── Page config (must be very first Streamlit call) ──────────────────
st.set_page_config(
    page_title="Offline RAG Assistant",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Minimal Global CSS ────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

/* Sidebar */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0f1117 0%, #1a1d2e 100%);
    border-right: 1px solid #2d3147;
}
[data-testid="stSidebar"] * { color: #e2e8f0 !important; }

/* Main background */
.stApp { background: #0d1117; color: #e2e8f0; }

/* Cards */
.card {
    background: #161b22;
    border: 1px solid #30363d;
    border-radius: 12px;
    padding: 1.2rem 1.5rem;
    margin-bottom: 1rem;
}
/* Chat bubbles */
.user-bubble {
    background: linear-gradient(135deg, #6366f1, #8b5cf6);
    color: white;
    padding: 0.8rem 1.1rem;
    border-radius: 18px 18px 4px 18px;
    margin: 0.4rem 0;
    max-width: 80%;
    margin-left: auto;
    box-shadow: 0 2px 8px rgba(99,102,241,0.3);
}
.ai-bubble {
    background: #1e2433;
    border: 1px solid #30363d;
    color: #e2e8f0;
    padding: 0.8rem 1.1rem;
    border-radius: 18px 18px 18px 4px;
    margin: 0.4rem 0;
    max-width: 88%;
    box-shadow: 0 2px 8px rgba(0,0,0,0.3);
}
.source-tag {
    display: inline-block;
    background: #0d2137;
    border: 1px solid #1e4976;
    color: #58a6ff;
    padding: 2px 10px;
    border-radius: 20px;
    font-size: 0.75rem;
    margin: 2px 3px;
}
.confidence-bar { width: 100%; background: #21262d; border-radius: 4px; height: 6px; }
.confidence-fill { background: linear-gradient(90deg, #f97316, #22c55e); border-radius: 4px; height: 6px; }
.metric-card {
    background: #161b22; border: 1px solid #30363d;
    border-radius: 10px; padding: 1rem;
    text-align: center;
}
</style>
""", unsafe_allow_html=True)

# ── Sidebar navigation ───────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🧠 RAG Assistant")
    st.markdown("*Offline · CPU-Optimised*")
    st.divider()
    page = st.radio(
        "Navigation",
        ["💬 Chat", "📁 Upload Documents", "📊 Dashboard"],
        label_visibility="collapsed",
    )
    st.divider()
    st.markdown(
        "<small style='color:#6b7280'>100% Offline · No Internet Required</small>",
        unsafe_allow_html=True,
    )

# ── Route to pages ───────────────────────────────────────────────────
if page == "💬 Chat":
    from app.ui.pages import chat
    chat.render()
elif page == "📁 Upload Documents":
    from app.ui.pages import upload
    upload.render()
elif page == "📊 Dashboard":
    from app.ui.pages import dashboard
    dashboard.render()
