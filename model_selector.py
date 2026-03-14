import torch
import os

def get_best_model():
    # Create models folder if it doesn't exist
    MODELS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
    os.makedirs(MODELS_DIR, exist_ok=True)
    
    # Set transformers cache to models folder
    os.environ["HF_HOME"] = MODELS_DIR
    os.environ["TRANSFORMERS_CACHE"] = MODELS_DIR

    # Check for GPU
    if not torch.cuda.is_available():
        print("⚠️ No GPU detected. Using CPU-safe model.")
        return "TinyLlama/TinyLlama-1.1B-Chat-v1.0", "cpu"

    # Total VRAM in GB
    total_vram = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    print(f"🖥 GPU detected: {round(total_vram,2)} GB VRAM")

    if total_vram < 6:
        print("➡ Selecting TinyLlama 1.1B (Low GPU)")
        return "TinyLlama/TinyLlama-1.1B-Chat-v1.0", "cuda"
    elif total_vram < 16:
        print("➡ Selecting Qwen 3B (Medium GPU)")
        return "Qwen/Qwen2.5-3B-Instruct", "cuda"
    else:
        print("➡ Selecting Mistral 7B (High GPU)")
        return "mistralai/Mistral-7B-Instruct-v0.2", "cuda"