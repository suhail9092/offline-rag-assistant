"""
core/generator.py
-----------------
LLM answer generator supporting two backends:
  1. llama_cpp  — GGUF quantized model via llama-cpp-python (recommended)
  2. transformers — HuggingFace AutoModelForCausalLM (legacy fallback)

Reads prompt templates from config/prompts/rag_prompt.txt.
"""

import logging
import os
import time
import threading
import requests
import random
from pathlib import Path
from typing import List, Dict, Optional, Tuple, Iterator

from config.settings import settings

logger = logging.getLogger(__name__)

_llm = None          # llama-cpp Llama instance
_hf_model = None     # transformers model
_hf_tokenizer = None
_last_device = None
_last_model_id = None

def unload_model():
    """Clear memory used by the models to allow hardware switching."""
    global _llm, _hf_model, _hf_tokenizer, _last_device, _last_model_id
    _llm = None
    _hf_model = None
    _hf_tokenizer = None
    _last_device = None
    _last_model_id = None
    import torch
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    logger.info("Models unloaded from memory.")


# ---------------------------------------------------
# Prompt template loader
# ---------------------------------------------------

def _load_prompt_template() -> str:
    template_path = Path(__file__).parent.parent / "config" / "prompts" / "rag_prompt.txt"
    if template_path.exists():
        return template_path.read_text(encoding="utf-8")
    # Hard-coded fallback (TinyLlama format)
    return (
        "<|system|>\nYou are an academic AI assistant. Answer ONLY from the context below. "
        "If not found, say: 'I could not find this in the provided documents.'</s>\n"
        "<|user|>\n{memory_section}\n\n--- RETRIEVED CONTEXT ---\n{context}\n--- END OF CONTEXT ---\n\n"
        "QUESTION: {query}</s>\n<|assistant|>\n"
    )


PROMPT_TEMPLATE = _load_prompt_template()

# General AI template (no RAG restriction)
GENERAL_AI_TEMPLATE = (
    "<|system|>\nYou are a helpful assistant. Use your internal brain to answer.</s>\n"
    "<|user|>\n{memory_section}\nQUESTION: {query}</s>\n<|assistant|>\n"
)

# Hybrid template (Uses RAG + Internal brain)
HYBRID_AI_TEMPLATE = (
    "<|system|>\nYou are a helpful assistant. Use the provided context if relevant, "
    "otherwise answer from your internal knowledge. If you use the context, cite it.</s>\n"
    "<|user|>\n{memory_section}\n\n--- RETRIEVED CONTEXT ---\n{context}\n--- END OF CONTEXT ---\n\n"
    "QUESTION: {query}</s>\n<|assistant|>\n"
)


def _build_prompt(
    query: str, 
    context_chunks: List[Dict], 
    memory_text: str,
    use_general_knowledge: bool = False
) -> str:
    """Build a full prompt string from retrieved chunks and memory."""
    context_parts = []
    for i, chunk in enumerate(context_chunks, 1):
        src = chunk.get("source", "Unknown")
        page = chunk.get("page", "N/A")
        conf = chunk.get("confidence", 0.0)
        context_parts.append(
            f"[{i}] Source: {src} | Page: {page} | Confidence: {conf:.0%}\n"
            f"{chunk['text']}"
        )
    context_text = "\n\n".join(context_parts)

    memory_section = memory_text if memory_text else ""

    # Mode 1: Pure General AI (No documents found OR user wants purely internal brain)
    if use_general_knowledge and not context_chunks:
        return GENERAL_AI_TEMPLATE.format(
            memory_section=memory_section,
            query=query
        )
    
    # Mode 2: Hybrid AI (User enabled General Knowledge AND some documents found)
    if use_general_knowledge and context_chunks:
        return HYBRID_AI_TEMPLATE.format(
            memory_section=memory_section,
            context=context_text,
            query=query
        )

    # Mode 3: Strict RAG (Standard behavior)
    return PROMPT_TEMPLATE.format(
        memory_section=memory_section,
        context=context_text,
        query=query,
    )


# ---------------------------------------------------
# Backend: llama-cpp-python
# ---------------------------------------------------

def _load_llama_cpp():
    global _llm
    if _llm is not None:
        return _llm

    try:
        from llama_cpp import Llama
    except ImportError:
        raise ImportError(
            "llama-cpp-python is not installed.\n"
            "Install it: pip install llama-cpp-python\n"
            "Or run: pip install llama-cpp-python --extra-index-url "
            "https://abetlen.github.io/llama-cpp-python/whl/cpu"
        )

    model_path = settings.llm.model_path
    if not model_path.exists():
        # Try fallback
        model_path = settings.llm.fallback_path
        if not model_path.exists():
            raise FileNotFoundError(
                f"❌ No GGUF model found.\n"
                f"  Primary : {settings.llm.model_path}\n"
                f"  Fallback: {settings.llm.fallback_path}\n"
                f"Download a GGUF model and place it in models/llm/"
            )

    import os
    n_threads = settings.llm.n_threads or os.cpu_count() or 4
    logger.info(f"Loading GGUF model: {model_path} ({n_threads} threads)")

    _llm = Llama(
        model_path=str(model_path),
        n_ctx=settings.llm.n_ctx,
        n_threads=n_threads,
        n_gpu_layers=settings.llm.n_gpu_layers,
        n_batch=settings.llm.n_batch,
        verbose=False,
    )
    logger.info("✅ GGUF model loaded (llama-cpp)")
    return _llm


def _generate_llama_cpp(prompt: str) -> str:
    llm = _load_llama_cpp()
    cfg = settings.llm

    response = llm(
        prompt,
        max_tokens=cfg.max_new_tokens,
        temperature=cfg.temperature,
        top_p=cfg.top_p,
        repeat_penalty=cfg.repetition_penalty,
        stop=cfg.stop_sequences,
        echo=False,
    )
    return response["choices"][0]["text"].strip()


# ---------------------------------------------------
# Backend: HuggingFace Transformers (legacy)
# ---------------------------------------------------

def _load_transformers(device_override: Optional[str] = None, model_id_override: Optional[str] = None):
    global _hf_model, _hf_tokenizer, _last_device, _last_model_id
    
    # Check if we need to reload due to hardware or model change
    target_device = device_override or settings.llm.device or "cpu"
    if target_device == "auto":
        import torch
        target_device = "cuda" if torch.cuda.is_available() else "cpu"

    target_model_id = model_id_override or settings.llm.model_id

    if _hf_model is not None and _last_device == target_device and _last_model_id == target_model_id:
        return _hf_model, _hf_tokenizer

    if _hf_model is not None:
        reason = "hardware" if _last_device != target_device else "model"
        logger.info(f"Switching {reason}. Reloading model to {target_device}...")
        unload_model()

    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM

    # Determine model path
    model_path = settings.llm.model_path
    if model_id_override:
        # Check if downloaded in models/llm/ (using slugified ID)
        model_slug = model_id_override.replace("/", "_")
        potential_path = settings.paths.models_dir / "llm" / model_slug
        if potential_path.exists():
            target = str(potential_path)
        else:
            target = model_id_override
    else:
        if model_path.exists():
            target = str(model_path)
        else:
            target = settings.llm.model_id
    
    # Try local path first
    if model_path.exists():
        target = str(model_path)
    elif settings.offline:
        raise FileNotFoundError(
            f"❌ Offline Mode Error: Local LLM model not found at '{model_path}'. "
            "Please ensure the model is downloaded to this folder."
        )
    else:
        target = model_id
    
    if target_device == "cuda" and not torch.cuda.is_available():
        logger.warning("CUDA requested but not available. Falling back to CPU.")
        target_device = "cpu"

    logger.info(f"Loading HF model: {target} on {target_device}")

    try:
        _hf_tokenizer = AutoTokenizer.from_pretrained(target, use_fast=False, trust_remote_code=True, local_files_only=True)
        _hf_model = AutoModelForCausalLM.from_pretrained(
            target,
            torch_dtype=torch.float16 if target_device == "cuda" else torch.float32,
            device_map="auto" if target_device == "cuda" else None,
            trust_remote_code=True,
            local_files_only=True,
        )
    except Exception as e:
        logger.warning(f"Failed to load primary model {target}: {e}. Trying fallback.")
        target = str(settings.llm.fallback_path) if settings.llm.fallback_path.exists() else settings.llm.fallback_id
        _hf_tokenizer = AutoTokenizer.from_pretrained(target, use_fast=False, trust_remote_code=True, local_files_only=True)
        _hf_model = AutoModelForCausalLM.from_pretrained(
            target,
            torch_dtype=torch.float16 if target_device == "cuda" else torch.float32,
            device_map="auto" if target_device == "cuda" else None,
            trust_remote_code=True,
            local_files_only=True,
        )

    if target_device == "cpu":
        _hf_model = _hf_model.to("cpu")

    _last_device = target_device
    _last_model_id = target_model_id
    logger.info(f"✅ HF Transformers model loaded ({target_model_id}) on {target_device}")
    return _hf_model, _hf_tokenizer


def _generate_transformers(
    prompt: str, 
    do_sample: bool = False, 
    temperature: float = 0.1, 
    top_p: float = 0.9,
    device: Optional[str] = None,
    model_id: Optional[str] = None
) -> str:
    import torch
    model, tokenizer = _load_transformers(device_override=device, model_id_override=model_id)
    device_obj = next(model.parameters()).device
    cfg = settings.llm

    # Optimize CPU threading for generation
    if device_obj.type == "cpu":
        # Capping threads at 8 usually provides better performance than using all cores (sync overhead)
        max_threads = 8 if (os.cpu_count() or 4) > 8 else (os.cpu_count() or 4)
        num_threads = cfg.n_threads if cfg.n_threads > 0 else max_threads
        torch.set_num_threads(num_threads)

    inputs = tokenizer(prompt, return_tensors="pt").to(device_obj)
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=cfg.max_new_tokens,
            repetition_penalty=cfg.repetition_penalty,
            do_sample=do_sample,
            temperature=temperature if do_sample else 1.0,
            top_p=top_p if do_sample else 1.0,
            pad_token_id=tokenizer.eos_token_id,
        )
    full = tokenizer.decode(outputs[0], skip_special_tokens=True)
    
    # Robust stripping: The output often contains the prompt. 
    # We find where the assistant markers end.
    if "<|assistant|>" in full:
        answer = full.split("<|assistant|>")[-1].strip()
    elif full.startswith(prompt):
        answer = full[len(prompt):].strip()
    else:
        answer = full.strip()
        
    # Safety: Remove any dangling markers that might have leaked
    for marker in ["<|assistant|>", "<|user|>", "<|system|>", "</s>"]:
        answer = answer.replace(marker, "")
        
    return answer.strip()


def _generate_transformers_stream(
    prompt: str,
    do_sample: bool = False,
    temperature: float = 0.1,
    top_p: float = 0.9,
    device: Optional[str] = None,
    model_id: Optional[str] = None
) -> Iterator[str]:
    import torch
    from transformers import TextIteratorStreamer
    
    model, tokenizer = _load_transformers(device_override=device, model_id_override=model_id)
    device_obj = next(model.parameters()).device
    cfg = settings.llm

    inputs = tokenizer(prompt, return_tensors="pt").to(device_obj)
    streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
    
    generation_kwargs = dict(
        **inputs,
        streamer=streamer,
        max_new_tokens=cfg.max_new_tokens,
        repetition_penalty=cfg.repetition_penalty,
        do_sample=do_sample,
        temperature=temperature if do_sample else 1.0,
        top_p=top_p if do_sample else 1.0,
        pad_token_id=tokenizer.eos_token_id,
    )
    
    thread = threading.Thread(target=model.generate, kwargs=generation_kwargs)
    thread.start()
    
    accumulated_text = ""
    for new_text in streamer:
        accumulated_text += new_text
        
        # Check for stop sequences
        stop_found = False
        for stop_seq in cfg.stop_sequences:
            if stop_seq in accumulated_text:
                # Cut the text at the stop sequence
                stop_found = True
                break
        
        if stop_found:
            # Yield the last bit before the stop sequence if any
            # (In greedy search with TextIteratorStreamer, the stop sequence
            # usually comes in its own chunk or as a suffix)
            break

        # Filter markers from the current chunk
        clean_text = new_text
        for marker in ["<|assistant|>", "<|user|>", "<|system|>", "</s>", "Assistant:", "User:", "Question:"]:
            clean_text = clean_text.replace(marker, "")
        
        if clean_text:
            yield clean_text


# ---------------------------------------------------
# Public API
# ---------------------------------------------------

def generate_raw(
    prompt: str,
    do_sample: bool = False,
    temperature: float = 0.1,
    top_p: float = 0.9,
    device: Optional[str] = None,
    model_id: Optional[str] = None
) -> str:
    """Raw text generation bypassing prompt formatting (for workers)."""
    backend = settings.llm.backend.lower()
    if backend == "llama_cpp":
        return _generate_llama_cpp(prompt) 
    elif backend == "transformers":
        return _generate_transformers(prompt, do_sample, temperature, top_p, device=device, model_id=model_id)
    else:
        raise ValueError(f"Unknown LLM backend: '{backend}'.")

def generate_answer(
    query: str,
    context_chunks: List[Dict],
    memory_text: str = "",
    do_sample: bool = False,
    temperature: float = 0.1,
    top_p: float = 0.9,
    use_general_knowledge: bool = False,
    device: Optional[str] = None,
    model_id: Optional[str] = None
) -> Tuple[str, float]:
    """
    Generate an answer given a query, retrieved chunks, and memory.

    Returns:
        (answer_text, latency_seconds)
    """
    prompt = _build_prompt(query, context_chunks, memory_text, use_general_knowledge)
    t0 = time.time()

    if getattr(settings, "worker_mode", "monolithic") == "master":
        if not settings.slave_urls:
            raise ValueError("No slave URLs configured for master mode.")
        slave_url = random.choice(settings.slave_urls)
        logger.info(f"Delegating generation to worker: {slave_url}")
        
        try:
            resp = requests.post(
                slave_url,
                json={
                    "prompt": prompt,
                    "do_sample": do_sample,
                    "temperature": temperature,
                    "top_p": top_p
                },
                timeout=300 # Wait up to 5 mins for slow CPUs
            )
            resp.raise_for_status()
            data = resp.json()
            latency = round(time.time() - t0, 2)
            return data["answer"], latency
        except Exception as e:
            logger.error(f"Failed to generate answer via worker {slave_url}: {e}")
            raise

    backend = settings.llm.backend.lower()
    if backend == "llama_cpp":
        # Add basic param support for llama_cpp if needed later
        answer = _generate_llama_cpp(prompt) 
    elif backend == "transformers":
        answer = _generate_transformers(prompt, do_sample, temperature, top_p, device=device, model_id=model_id)
    else:
        raise ValueError(f"Unknown LLM backend: '{backend}'. Use 'llama_cpp' or 'transformers'.")

    latency = round(time.time() - t0, 2)
    logger.info(f"Generated answer in {latency}s (backend={backend}, model={model_id or 'default'})")
    return answer, latency


def generate_answer_stream(
    query: str,
    context_chunks: List[Dict],
    memory_text: str = "",
    do_sample: bool = False,
    temperature: float = 0.1,
    top_p: float = 0.9,
    use_general_knowledge: bool = False,
    device: Optional[str] = None,
    model_id: Optional[str] = None
) -> Iterator[str]:
    """
    Generate an answer stream given a query, retrieved chunks, and memory.
    """
    prompt = _build_prompt(query, context_chunks, memory_text, use_general_knowledge)
    
    # MASTER MODE: Delegate to Slave
    if settings.worker_mode == "master":
        logger.info("Master mode detected in stream: delegating to slave...")
        full_tuple = generate_answer(
            query, context_chunks, memory_text, do_sample, temperature, top_p, use_general_knowledge, device, model_id
        )
        
        # generate_answer returns (answer_text, latency)
        # We only want to stream the text. Sometimes the slave might return it as a stringified tuple.
        import ast
        if isinstance(full_tuple, tuple) and len(full_tuple) == 2:
            answer_text = full_tuple[0]
        elif isinstance(full_tuple, str):
            try:
                # Try to parse stringified tuple e.g. "('Answer', 12.3)"
                parsed = ast.literal_eval(full_tuple)
                if isinstance(parsed, tuple) and len(parsed) == 2:
                    answer_text = parsed[0]
                else:
                    answer_text = full_tuple
            except (ValueError, SyntaxError):
                answer_text = full_tuple
        else:
            answer_text = str(full_tuple)
            
        # Simulate word-by-word streaming for the UI
        words = answer_text.split(" ")
        for i, word in enumerate(words):
            yield word + (" " if i < len(words) - 1 else "")
            # Small delay to create the ChatGPT typing effect
            time.sleep(0.03) 
        return

    backend = settings.llm.backend.lower()
    
    if backend == "transformers":
        yield from _generate_transformers_stream(prompt, do_sample, temperature, top_p, device=device, model_id=model_id)
    else:
        # Fallback for GGUF/llama-cpp if not yet implemented
        ans, _ = generate_answer(query, context_chunks, memory_text, do_sample, temperature, top_p, use_general_knowledge, device=device, model_id=model_id)
        yield ans
