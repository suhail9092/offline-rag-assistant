import os
import json
import pickle
import hashlib
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from utils import load_file, clean_text, chunk_text

# -----------------------
# Set folders
# -----------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODELS_DIR = os.path.join(BASE_DIR, "models")
VECTOR_DIR = os.path.join(BASE_DIR, "vector_store")

os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(VECTOR_DIR, exist_ok=True)

INDEX_PATH = os.path.join(VECTOR_DIR, "faiss.index")
CHUNKS_PATH = os.path.join(VECTOR_DIR, "chunks.pkl")
META_PATH = os.path.join(VECTOR_DIR, "metadata.json")

# -----------------------
# Load / Download Embedding Model
# -----------------------
EMBED_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
LOCAL_EMBED_PATH = os.path.join(MODELS_DIR, "all-MiniLM-L6-v2")

if not os.path.exists(LOCAL_EMBED_PATH):
    print("📥 Downloading embedding model...")
    SentenceTransformer(EMBED_MODEL_NAME, device="cpu").save(LOCAL_EMBED_PATH)
    print(f"✅ Saved embedding model at {LOCAL_EMBED_PATH}")
else:
    print(f"✅ Embedding model found at {LOCAL_EMBED_PATH}")

embed_model = SentenceTransformer(LOCAL_EMBED_PATH, device="cpu")

# -----------------------
# Load existing metadata
# -----------------------
if os.path.exists(META_PATH):
    with open(META_PATH, "r") as f:
        metadata = json.load(f)
else:
    metadata = {}

# -----------------------
# Load existing chunks
# -----------------------
if os.path.exists(CHUNKS_PATH):
    with open(CHUNKS_PATH, "rb") as f:
        all_texts = pickle.load(f)
else:
    all_texts = []

# -----------------------
# Load or create FAISS index
# -----------------------
if os.path.exists(INDEX_PATH):
    index = faiss.read_index(INDEX_PATH)
else:
    index = None

# -----------------------
# Process files (Persistent + Source Tracking)
# -----------------------
new_chunks = []

for file_name in os.listdir(DATA_DIR):
    path = os.path.join(DATA_DIR, file_name)

    with open(path, "rb") as f:
        file_hash = hashlib.md5(f.read()).hexdigest()

    if file_name in metadata and metadata[file_name] == file_hash:
        print(f"⏭ Skipping unchanged file: {file_name}")
        continue

    print(f"📄 Processing new/updated file: {file_name}")

    try:
        text = load_file(path)
        text = clean_text(text)
        chunks = chunk_text(text)

        # 🔥 Store text + source
        for chunk in chunks:
            new_chunks.append({
                "text": chunk,
                "source": file_name
            })

        metadata[file_name] = file_hash

    except Exception as e:
        print(f"⚠️ Skipping {file_name}: {e}")

# -----------------------
# Embed only new chunks
# -----------------------
if new_chunks:
    print(f"🧠 Embedding {len(new_chunks)} new chunks...")

    texts_only = [item["text"] for item in new_chunks]

    embeddings = embed_model.encode(
        texts_only,
        batch_size=32,
        normalize_embeddings=True
    )

    embeddings = np.array(embeddings).astype("float32")

    if index is None:
        dimension = embeddings.shape[1]
        index = faiss.IndexFlatIP(dimension)

    index.add(embeddings)
    all_texts.extend(new_chunks)

    print("✅ New embeddings added to FAISS")
else:
    print("✅ No new files to embed")

# -----------------------
# Save everything persistently
# -----------------------
if index is not None:
    faiss.write_index(index, INDEX_PATH)

with open(CHUNKS_PATH, "wb") as f:
    pickle.dump(all_texts, f)

with open(META_PATH, "w") as f:
    json.dump(metadata, f)

print("🎉 Persistent vector store updated successfully!")