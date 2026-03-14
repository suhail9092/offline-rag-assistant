"""
app/ui/pages/chat.py
--------------------
Interactive Chat page: ask questions, see answers with
source citations, confidence meter, and conversation history.
"""

import sys, time, uuid
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent.parent))

import streamlit as st

from config.settings import settings, PROJECT_ROOT
from core.embedder import embed_query
from core.retriever import retrieve
from core.reranker import rerank
from core.generator import generate_answer_stream, unload_model
from core.memory import ConversationMemory
import torch


# ── Session state ────────────────────────────────────────────────────
def _init_state():
    if "session_id" not in st.session_state:
        st.session_state.session_id = str(uuid.uuid4())[:8]
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []
    if "memory" not in st.session_state:
        # Each user gets a unique history file to prevent mixing data
        custom_path = None
        if settings.memory.persist:
            base_dir = settings.paths.logs_dir
            custom_path = base_dir / f"chat_{st.session_state.session_id}.json"
        st.session_state.memory = ConversationMemory(persist_path=custom_path)
    if "selected_model" not in st.session_state:
        st.session_state.selected_model = settings.llm.model_id
    if "downloading" not in st.session_state:
        st.session_state.downloading = False
    if "manager_expanded" not in st.session_state:
        st.session_state.manager_expanded = False
    if "download_id" not in st.session_state:
        st.session_state.download_id = None

_CONF_LOW   = 0.35
_CONF_MED   = 0.60
_CONF_HIGH  = 0.80

def _conf_color(c: float) -> str:
    if c >= _CONF_HIGH: return "#22c55e"
    if c >= _CONF_MED:  return "#f59e0b"
    return "#ef4444"

def _conf_label(c: float) -> str:
    if c >= _CONF_HIGH: return "High"
    if c >= _CONF_MED:  return "Medium"
    return "Low"


def render():
    _init_state()

    st.markdown("# 💬 Ask Your Documents")
    st.markdown(
        "<p style='color:#6b7280;margin-top:-8px'>Powered by offline LLM + semantic search</p>",
        unsafe_allow_html=True,
    )
    st.divider()

    # ── Sidebar options ──────────────────────────────────────────────
    with st.sidebar:
        st.markdown("### ⚙️ Options")
        
        # Download Status Placeholder (At the top for visibility)
        if st.session_state.downloading:
            st.warning("⏳ Download in progress... Please do not close the app.")
        
        use_memory = st.toggle("Conversation Memory", value=True)
        top_k = st.slider("Retrieved chunks (top-k)", 3, 15, 10)
        if st.button("🗑️ Clear History"):
            st.session_state.chat_history = []
            st.session_state.memory.clear()
            st.rerun()

        st.divider()
        st.markdown("### 🎭 Model Behavior")
        behavior = st.selectbox(
            "Select AI Mood",
            ["🎯 Professional", "📝 Balanced", "💡 Creative"],
            index=0,
            help="Professional: Fact-based, strict. Balanced: Natural summary. Creative: Expressive."
        )
        
        st.divider()
        use_general_ks = st.toggle(
            "Enable General Knowledge", 
            value=False,
            help="If ON, the AI will use its internal brain if no documents are found."
        )

        st.divider()
        st.markdown("### ⚡ Hardware Power")
        cuda_label = "Available ✅" if torch.cuda.is_available() else "Not Found ❌"
        st.info(f"NVIDIA GPU: {cuda_label}")
        
        hw_acceleration = st.radio(
            "Acceleration Mode",
            ["Auto-Detect", "CPU Only", "GPU (CUDA)"],
            index=0,
            help="GPU is much faster but requires NVIDIA hardware."
        )

        # Map to device parameter
        device_map = {
            "Auto-Detect": "auto",
            "CPU Only": "cpu",
            "GPU (CUDA)": "cuda"
        }
        target_hw = device_map[hw_acceleration]

        st.divider()
        with st.expander("📦 Model Manager", expanded=st.session_state.manager_expanded):
            st.markdown("### Available Models")
            
            # 1. Downloaded Models (Selector)
            downloaded_models = []
            for m in settings.models_library:
                slug = m.id.replace("/", "_")
                # Check different possible local paths (primary, fallback, or manager-downloaded)
                model_dir = settings.paths.models_dir / "llm" / slug
                is_local = model_dir.exists() or m.id == settings.llm.model_id or m.id == settings.llm.fallback_id
                if is_local:
                    downloaded_models.append(m)
            
            if downloaded_models:
                st.success("🧠 **Select Your AI Brain**")
                
                # Performance Tip
                st.info("💡 **Tip**: Use **Turbo (0.5B)** for the fastest generation on CPU. The Smart model is very slow without a GPU.")
                
                # Find index of currently selected model
                current_idx = 0
                for i, m in enumerate(downloaded_models):
                    if m.id == st.session_state.selected_model:
                        current_idx = i
                
                new_selection = st.radio(
                    "Model Toggle",
                    options=[m.id for m in downloaded_models],
                    format_func=lambda x: next(f"{m.name} (Ready)" for m in downloaded_models if m.id == x),
                    index=current_idx,
                    key="model_selector_radio",
                    label_visibility="collapsed"
                )
                
                if new_selection != st.session_state.selected_model:
                    with st.spinner("Switching Brains..."):
                        unload_model()
                        st.session_state.selected_model = new_selection
                        st.toast(f"Switched to {new_selection}!", icon="🧠")
                        time.sleep(0.5)
                        st.rerun()
            
            st.divider()
            
            # 2. Models available for download
            st.write("☁️ **Cloud Models (Download):**")
            for m in settings.models_library:
                slug = m.id.replace("/", "_")
                model_dir = settings.paths.models_dir / "llm" / slug
                is_local = model_dir.exists() or m.id == settings.llm.model_id or m.id == settings.llm.fallback_id
                
                if not is_local:
                    col1, col2 = st.columns([2, 1])
                    col1.markdown(f"**{m.name}**\n{m.size}")
                    if col2.button(f"Download", key=f"dl_{m.id}", disabled=st.session_state.downloading):
                        st.session_state.downloading = True
                        st.session_state.download_id = m.id
                        st.session_state.manager_expanded = True
                        st.rerun() 

    # Handle the actual download if triggered
    if st.session_state.downloading and st.session_state.download_id:
        target_id = st.session_state.download_id
        model_name = next((m.name for m in settings.models_library if m.id == target_id), "Model")
        slug = target_id.replace("/", "_")
        
        with st.sidebar:
            st.info(f"Downloading {model_name}...")
            # We use a placeholder here for detailed steps
            detail_placeholder = st.empty()
            
            try:
                import os, subprocess, sys
                
                detail_placeholder.write("📥 Starting background downloader...")
                
                # Get paths
                script_path = str(PROJECT_ROOT / "scripts" / "model_downloader.py")
                target_dir = str(settings.paths.models_dir / "llm" / slug)
                
                # Create a fresh environment for the subprocess
                env = os.environ.copy()
                env["HF_HUB_OFFLINE"] = "0"
                env["TRANSFORMERS_OFFLINE"] = "0"
                
                # Run the downloader in a NEW process
                # This is the ONLY way to bypass the "Sticky" offline flags in Windows
                result = subprocess.run(
                    [sys.executable, script_path, "--model_id", target_id, "--target_dir", target_dir],
                    env=env,
                    capture_output=True,
                    text=True
                )
                
                if result.returncode == 0:
                    st.success("Download Complete! You can now select it above.")
                    time.sleep(2)
                else:
                    st.error(f"Download failed: {result.stderr}")
                    time.sleep(5)
                    
            except Exception as e:
                st.error(f"System error: {e}")
                time.sleep(5)
            finally:
                st.session_state.downloading = False
                st.session_state.download_id = None
                st.rerun()

    # Map behavior to parameters
    if behavior == "🎯 Professional":
        do_sample, temperature, top_p = False, 0.1, 0.9
    elif behavior == "📝 Balanced":
        do_sample, temperature, top_p = True, 0.5, 0.9
    else:  # Creative
        do_sample, temperature, top_p = True, 0.85, 0.95

    # ── Chat history display ─────────────────────────────────────────
    for turn in st.session_state.chat_history:
        st.markdown(
            f"<div class='user-bubble'>🧑 {turn['query']}</div>",
            unsafe_allow_html=True,
        )
        st.markdown(
            f"<div class='ai-bubble'>🤖 {turn['answer']}</div>",
            unsafe_allow_html=True,
        )

        conf = turn.get("confidence", 0)
        col1, col2 = st.columns([3, 1])
        with col1:
            if turn.get("sources"):
                src_html = "".join(
                    f"<span class='source-tag'>📄 {s['source']} (p.{s['page']})</span>"
                    for s in turn["sources"]
                )
                st.markdown(src_html, unsafe_allow_html=True)
        with col2:
            color = _conf_color(conf)
            label = _conf_label(conf)
            st.markdown(
                f"<div style='text-align:right;font-size:0.78rem;color:{color}'>"
                f"● Confidence: {label} ({conf:.0%})</div>",
                unsafe_allow_html=True,
            )
        st.markdown("---")

    # ── Query input ──────────────────────────────────────────────────
    with st.form("chat_form", clear_on_submit=True):
        col_input, col_btn = st.columns([5, 1])
        with col_input:
            query = st.text_input(
                "Your question",
                placeholder="Ask anything from your documents...",
                label_visibility="collapsed",
            )
        with col_btn:
            submitted = st.form_submit_button("Send ➤", use_container_width=True)

    if submitted and query.strip():
        with st.spinner("🔍 Searching documents..."):
            try:
                q_emb = embed_query(query)
                candidates = retrieve(q_emb, top_k=top_k)

                # Decisions on whether we can answer
                can_answer_from_docs = candidates and candidates[0]["confidence"] >= _CONF_LOW

                if not can_answer_from_docs and not use_general_ks:
                    answer = "I could not find relevant information in the provided documents."
                    sources = []
                    confidence = candidates[0]["confidence"] if candidates else 0.0
                else:
                    top_chunks = rerank(query, candidates) if can_answer_from_docs else []
                    memory_text = st.session_state.memory.get_memory_text() if use_memory else ""

                    with st.chat_message("assistant"):
                        response_placeholder = st.empty()
                        full_answer = ""
                        
                        # Use write_stream for the typing effect, but safely accumulate the string
                        # because some Streamlit versions return a StreamingOutput object instead of str
                        accumulated_text = ""
                        def text_accumulator(iterator):
                            nonlocal accumulated_text
                            for chunk in iterator:
                                accumulated_text += chunk
                                yield chunk
                                
                        answer_iterator = generate_answer_stream(
                            query, 
                            top_chunks, 
                            memory_text,
                            do_sample=do_sample,
                            temperature=temperature,
                            top_p=top_p,
                            use_general_knowledge=use_general_ks,
                            device=target_hw,
                            model_id=st.session_state.selected_model
                        )
                        st.write_stream(text_accumulator(answer_iterator))
                        answer = accumulated_text

                    if can_answer_from_docs:
                        sources = [
                            {"source": c["source"], "page": c["page"], "confidence": c["confidence"]}
                            for c in top_chunks
                        ]
                        confidence = top_chunks[0]["confidence"]
                        unique_srcs = list({c["source"] for c in top_chunks})
                    else:
                        sources = []
                        confidence = 0.5 # Neutral confidence for general knowledge
                        unique_srcs = []

                    if use_memory:
                        st.session_state.memory.add_turn(query, answer, unique_srcs)

                st.session_state.chat_history.append({
                    "query": query,
                    "answer": answer,
                    "sources": sources,
                    "confidence": confidence,
                })

            except FileNotFoundError as e:
                st.error(f"❌ File Not Found: {e}")
            except Exception as e:
                st.error(f"❌ An error occurred: {e}")
