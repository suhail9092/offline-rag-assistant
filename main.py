import os
import torch
import numpy as np
import faiss
import pickle
import json
from datetime import datetime
from transformers import AutoTokenizer, AutoModelForCausalLM
from sentence_transformers import SentenceTransformer
from model_selector import get_best_model

# -----------------------
# FORCE OFFLINE MODE
# -----------------------
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"

# -----------------------
# Paths
# -----------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")
VECTOR_DIR = os.path.join(BASE_DIR, "vector_store")

CHAT_HISTORY_PATH = os.path.join(BASE_DIR, "conversation_history.json")
INDEX_PATH = os.path.join(VECTOR_DIR, "faiss.index")
CHUNKS_PATH = os.path.join(VECTOR_DIR, "chunks.pkl")

# -----------------------
# Check required files
# -----------------------
if not os.path.exists(INDEX_PATH):
    raise ValueError("❌ FAISS index not found. Run ingest.py first.")

if not os.path.exists(CHUNKS_PATH):
    raise ValueError("❌ Chunks file not found. Run ingest.py first.")

# -----------------------
# Load FAISS index
# -----------------------
index = faiss.read_index(INDEX_PATH)

with open(CHUNKS_PATH, "rb") as f:
    chunks = pickle.load(f)

print(f"✅ Loaded {len(chunks)} chunks from persistent vector store")

# -----------------------
# Initialize conversation history file
# -----------------------
if not os.path.exists(CHAT_HISTORY_PATH):
    with open(CHAT_HISTORY_PATH, "w") as f:
        json.dump([], f)

# -----------------------
# Load Embedding Model (Local Only)
# -----------------------
EMBED_PATH = os.path.join(MODELS_DIR, "all-MiniLM-L6-v2")

if not os.path.exists(EMBED_PATH):
    raise ValueError("❌ Embedding model not found. Run ingest.py first.")

embed_model = SentenceTransformer(EMBED_PATH, device="cpu")
print("✅ Embedding model loaded (offline)")

# -----------------------
# Load LLM (Local Only)
# -----------------------
MODEL_NAME, device = get_best_model()
print(f"🔄 Loading LLM: {MODEL_NAME} on {device}")

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_NAME,
    local_files_only=True
)

model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    torch_dtype=torch.float16 if device == "cuda" else torch.float32,
    device_map="auto" if device == "cuda" else None,
    local_files_only=True
)

if device == "cpu":
    model = model.to("cpu")

print("✅ LLM loaded successfully (offline)")

# -----------------------
# Short runtime memory (last 8 turns)
# -----------------------
runtime_memory = []

# -----------------------
# Query loop
# -----------------------
while True:
    query = input("\nAsk a question (or type 'exit'): ")

    if query.lower() == "exit":
        print("👋 Exiting...")
        break

    # Embed query
    query_embedding = embed_model.encode(
        [query],
        normalize_embeddings=True
    )
    query_embedding = np.array(query_embedding).astype("float32")

    # Search top 5 chunks
    D, I = index.search(query_embedding, 5)

    retrieved_items = [chunks[i] for i in I[0]]
    retrieved_texts = [item["text"] for item in retrieved_items]
    retrieved_sources = list(set(item["source"] for item in retrieved_items))

    context_text = "\n\n".join(retrieved_texts)

    # Build memory text (last 8 messages)
    memory_text = ""
    for item in runtime_memory[-8:]:
        memory_text += f"User: {item['question']}\nAssistant: {item['answer']}\n\n"

    # Build prompt
    prompt = f"""
You are an intelligent academic assistant.

Instructions:
- Primarily base your answer on the provided context.
- You may improve clarity and explanation.
- Do NOT introduce unsupported facts.
- If not found in context, say "Not found in documents".

Conversation Memory:
{memory_text}

Context:
{context_text}

Question:
{query}

Detailed Answer:
"""

    inputs = tokenizer(prompt, return_tensors="pt").to(device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=300,
            temperature=0.7,
            top_p=0.9,
            repetition_penalty=1.1,
            do_sample=True
        )

    full_output = tokenizer.decode(outputs[0], skip_special_tokens=True)

    answer = full_output.split("Detailed Answer:")[-1].strip()

    print("\n📌 Answer:\n")
    print(answer)

    print("\n📚 Sources:")
    for src in retrieved_sources:
        print(f"- {src}")

    # -----------------------
    # Save conversation to JSON
    # -----------------------
    with open(CHAT_HISTORY_PATH, "r") as f:
        history = json.load(f)

    entry = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "question": query,
        "answer": answer,
        "sources": retrieved_sources
    }

    history.append(entry)

    with open(CHAT_HISTORY_PATH, "w") as f:
        json.dump(history, f, indent=4)

    # Update runtime memory
    runtime_memory.append({
        "question": query,
        "answer": answer
    })