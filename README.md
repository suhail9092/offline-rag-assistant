# 🧠 Offline AI RAG Assistant

A fully offline, CPU-optimized RAG (Retrieval-Augmented Generation) system designed for extracting answers from local documents (PDFs, DOCX, TXT) securely, without sending data to external APIs.

## 🚀 Features
- **100% Offline**: Runs entirely on your local machine. No OpenAI or cloud APIs needed.
- **CPU Optimized**: Uses lightweight embeddings (`BAAI/bge-small-en-v1.5`) and quantized LLMs (`Mistral-7B-Instruct-v0.2 GGUF`) via `llama-cpp-python`.
- **FastAPI Backend**: Robust API with `/ingest` and `/query` endpoints.
- **Streamlit Frontend**: Clean, interactive UI for chatting and uploading documents.
- **Advanced Retrieval**: Uses FAISS vector search combined with a cross-encoder re-ranking layer (`ms-marco-MiniLM-L-6-v2`) for high accuracy.

## 🛠️ Setup & Installation

**1. Create a virtual environment & install dependencies:**
```cmd
python -m venv rag_env
rag_env\Scripts\activate
pip install -r requirements.txt
```

*(Note: If installing `llama-cpp-python` on Windows without MSVC, you may need a pre-compiled wheel.)*

**2. Configure Environment Variables:**
Copy `.env.example` to `.env`:
```cmd
copy .env.example .env
```

**3. Download Models (Offline Mode Preparation):**
Run the dedicated script to securely download the required models so they are available offline.
```cmd
python scripts/download_models.py
```

## 🎯 Running the Application

For a one-click startup on Windows, just run the batch script:
```cmd
scripts\run_all.bat
```

Alternatively, you can run the components manually:

**Start the FastAPI Backend:**
```cmd
python -m uvicorn app.api.main:app --port 8000
```

**Start the Streamlit UI (in a new terminal):**
```cmd
streamlit run app/ui/streamlit_app.py --server.port 8501
```

## 📁 Architecture Overview
- `app/api`: FastAPI REST layer
- `app/ui`: Streamlit interactive interface
- `core/`: Pure RAG logic (Embedder, Chunker, Retriever, Re-ranker, Generator)
- `config/`: System configuration and prompt templates
- `models/`: Local storage for downloaded LLM and embeddings
- `vectordb/`: Persistent FAISS index and encoded chunks

Enjoy your fully private AI assistant!
