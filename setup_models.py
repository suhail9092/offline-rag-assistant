import os
from transformers import AutoTokenizer, AutoModelForCausalLM
from sentence_transformers import SentenceTransformer
from model_selector import get_best_model

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(MODELS_DIR, exist_ok=True)

# -----------------------
# Download Embedding Model (CORRECT ONE)
# -----------------------
EMBED_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
LOCAL_EMBED_PATH = os.path.join(MODELS_DIR, "all-MiniLM-L6-v2")

if not os.path.exists(LOCAL_EMBED_PATH):
    print("📥 Downloading embedding model...")
    model = SentenceTransformer(EMBED_MODEL_NAME)
    model.save(LOCAL_EMBED_PATH)
    print("✅ Embedding model saved locally")

# -----------------------
# Download LLM
# -----------------------
MODEL_NAME, _ = get_best_model()
LOCAL_LLM_PATH = os.path.join(MODELS_DIR, MODEL_NAME.replace("/", "--"))

if not os.path.exists(LOCAL_LLM_PATH):
    print("📥 Downloading LLM...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)

    tokenizer.save_pretrained(LOCAL_LLM_PATH)
    model.save_pretrained(LOCAL_LLM_PATH)

    print("✅ LLM saved locally")

print("🎉 Setup complete. You can now run fully offline.")
