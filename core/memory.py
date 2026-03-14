"""
core/memory.py
--------------
Conversation memory manager with sliding window + JSON persistence.
"""

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Optional

from config.settings import settings

logger = logging.getLogger(__name__)


class ConversationMemory:
    """Sliding-window conversation memory with JSON persistence."""

    def __init__(self, max_turns: Optional[int] = None, persist_path: Optional[Path] = None):
        self.max_turns = max_turns or settings.memory.max_turns
        self.persist_path = persist_path or settings.memory.path
        self._turns: List[Dict] = []  # In-memory buffer

        if settings.memory.persist:
            self._load_from_disk()

    def _load_from_disk(self) -> None:
        self.persist_path.parent.mkdir(parents=True, exist_ok=True)
        if self.persist_path.exists():
            try:
                with open(self.persist_path, "r") as f:
                    all_history = json.load(f)
                # Load only the last max_turns into runtime buffer
                self._turns = all_history[-self.max_turns:]
            except Exception as e:
                logger.warning(f"Could not load conversation history: {e}")
                self._turns = []

    def _save_to_disk(self, new_entry: Dict) -> None:
        """Append a single entry to the full history file."""
        self.persist_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            history = []
            if self.persist_path.exists():
                with open(self.persist_path, "r") as f:
                    history = json.load(f)
            history.append(new_entry)
            with open(self.persist_path, "w") as f:
                json.dump(history, f, indent=2)
        except Exception as e:
            logger.error(f"Failed to persist conversation: {e}")

    def _clean_text(self, text: str) -> str:
        """Remove any leaked chat markers from the text."""
        markers = ["<|system|>", "<|user|>", "<|assistant|>", "</s>", "--- CONVERSATION HISTORY ---", "--- END OF HISTORY ---"]
        for m in markers:
            text = text.replace(m, "")
        return text.strip()

    def add_turn(self, question: str, answer: str, sources: List[str] = None) -> None:
        """Add a Q&A turn to memory."""
        # Clean leaked markers before storing
        clean_question = self._clean_text(question)
        clean_answer = self._clean_text(answer)

        entry = {
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "question": clean_question,
            "answer": clean_answer,
            "sources": sources or [],
        }
        # Keep runtime buffer trimmed
        self._turns.append(entry)
        if len(self._turns) > self.max_turns:
            self._turns.pop(0)

        if settings.memory.persist:
            self._save_to_disk(entry)

    def get_memory_text(self) -> str:
        """Return formatted memory block for prompt injection."""
        if not self._turns:
            return ""
        lines = ["--- CONVERSATION HISTORY ---"]
        for turn in self._turns:
            lines.append(f"User: {turn['question']}")
            lines.append(f"Assistant: {turn['answer']}")
        lines.append("--- END OF HISTORY ---\n")
        return "\n".join(lines)

    def get_turns(self) -> List[Dict]:
        return list(self._turns)

    def clear(self) -> None:
        self._turns = []
        logger.info("Conversation memory cleared.")


class SessionMemoryManager:
    """Manages multiple ConversationMemory instances keyed by session_id."""

    def __init__(self):
        self._sessions: Dict[str, ConversationMemory] = {}

    def get_memory(self, session_id: str) -> ConversationMemory:
        if session_id not in self._sessions:
            # For production, we'd use session-specific persist paths
            # For now, we'll keep it in-memory for non-persistence if session_id != "default"
            # Or derive a unique path for each session
            unique_path = None
            if settings.memory.persist:
                base = Path(settings.memory.path)
                unique_path = base.parent / f"history_{session_id}.json"
            
            self._sessions[session_id] = ConversationMemory(
                persist_path=unique_path
            )
        return self._sessions[session_id]

    def clear_session(self, session_id: str) -> None:
        if session_id in self._sessions:
            self._sessions[session_id].clear()
            del self._sessions[session_id]
