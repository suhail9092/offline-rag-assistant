import faiss
import pickle
import numpy as np
from sentence_transformers import SentenceTransformer

INDEX_FILE = "faiss_index.bin"
META_FILE = "metadata.pkl"

embed_model = SentenceTransformer("BAAI/bge-base-en-v1.5")

index = faiss.read_index(INDEX_FILE)

with open(META_FILE, "rb") as f:
    chunks, metadata = pickle.load(f)

def retrieve(query, top_k=5, filter_source=None):
    query_embedding = embed_model.encode([query]).astype("float32")
    distances, indices = index.search(query_embedding, top_k)

    results = []

    for idx in indices[0]:
        if filter_source:
            if metadata[idx]["source"] != filter_source:
                continue
        results.append(chunks[idx])

    return results