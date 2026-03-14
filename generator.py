import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from model_selector import get_best_model

MODEL_NAME, device = get_best_model()

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    torch_dtype=torch.float16 if device == "cuda" else torch.float32,
    device_map="auto" if device == "cuda" else None
)

if device == "cpu":
    model = model.to("cpu")


def generate_answer(query, contexts):
    context_text = "\n\n".join(contexts)

    prompt = f"""
You are a helpful AI assistant.
Answer ONLY from the provided context.
If not found, say "Not found in documents."

Context:
{context_text}

Question:
{query}

Answer:
"""

    inputs = tokenizer(prompt, return_tensors="pt").to(device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=400,
            temperature=0.7,
            top_p=0.9,
            repetition_penalty=1.1,
            do_sample=True
        )

    answer = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return answer.split("Answer:")[-1].strip()