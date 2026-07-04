from __future__ import annotations

import difflib
import json
import os
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional

MAX_PROMPT_TOKENS = 2048  # limit memory injected into system prompt


@dataclass
class MemoryEntry:
    key: str
    value: str
    type: str  # preference | environment | project_knowledge | experience
    session_id: str
    timestamp: str = ""


@dataclass
class MemoryStore:
    """Persistent long-term memory stored as JSON files.

    Four types: preference, environment, project_knowledge, experience.
    """

    memory_dir: str

    def __post_init__(self):
        self._index_path = os.path.join(self.memory_dir, "index.json")
        self._ensure_dir()

    def _ensure_dir(self):
        os.makedirs(self.memory_dir, exist_ok=True)

    def _type_path(self, type_name: str) -> str:
        return os.path.join(self.memory_dir, f"{type_name}.json")

    def _load_type(self, type_name: str) -> list[dict]:
        path = self._type_path(type_name)
        if not os.path.exists(path):
            return []
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)

    def _save_type(self, type_name: str, entries: list[dict]):
        path = self._type_path(type_name)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(entries, f, indent=2, ensure_ascii=False)

    def _update_index(self, type_name: str):
        """Maintain a lightweight index of all memory types."""
        index = {}
        if os.path.exists(self._index_path):
            with open(self._index_path, "r", encoding="utf-8") as f:
                index = json.load(f)
        index[type_name] = len(self._load_type(type_name))
        with open(self._index_path, "w", encoding="utf-8") as f:
            json.dump(index, f, indent=2)

    def save(self, key: str, value: str, type: str, session_id: str = ""):
        """Save a memory entry."""
        entries = self._load_type(type)
        # Update existing key or append
        for entry in entries:
            if entry["key"] == key:
                entry["value"] = value
                entry["timestamp"] = datetime.now(timezone.utc).isoformat()
                entry["session_id"] = session_id
                self._save_type(type, entries)
                self._update_index(type)
                return
        entries.append({
            "key": key,
            "value": value,
            "type": type,
            "session_id": session_id,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        })
        self._save_type(type, entries)
        self._update_index(type)

    def recall(self, query: str, type: Optional[str] = None, max_results: int = 5) -> list[dict]:
        """Fuzzy search across memory entries, ranked by relevance score."""
        scored: list[tuple[float, dict]] = []
        types = [type] if type else ["preference", "environment", "project_knowledge", "experience"]
        for t in types:
            for entry in self._load_type(t):
                key_score = difflib.SequenceMatcher(None, query.lower(), entry["key"].lower()).ratio()
                val_score = difflib.SequenceMatcher(None, query.lower(), entry["value"].lower()).ratio()
                # Also boost for exact substring match
                if query.lower() in entry["key"].lower() or query.lower() in entry["value"].lower():
                    best = max(key_score, val_score, 0.6)
                else:
                    best = max(key_score, val_score)
                if best >= 0.25:
                    scored.append((best, entry))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [e[1] for e in scored[:max_results]]

    def forget(self, key: str, type: Optional[str] = None) -> bool:
        """Delete a memory entry by key. Returns True if found and removed."""
        types = [type] if type else ["preference", "environment", "project_knowledge", "experience"]
        for t in types:
            entries = self._load_type(t)
            before = len(entries)
            entries = [e for e in entries if e["key"] != key]
            if len(entries) < before:
                self._save_type(t, entries)
                self._update_index(t)
                return True
        return False

    def list_memories(self, type: Optional[str] = None) -> dict[str, list[dict]]:
        """List all memories, grouped by type."""
        types = [type] if type else ["preference", "environment", "project_knowledge", "experience"]
        result = {}
        for t in types:
            entries = self._load_type(t)
            if entries:
                result[t] = entries
        return result

    def load_for_prompt(self) -> str:
        """Load memory as formatted text for system prompt injection.
        Limited to MAX_PROMPT_TOKENS (~2048 tokens, approximated by char count ~8000)."""
        parts: list[str] = []
        for type_name in ["preference", "environment", "project_knowledge", "experience"]:
            entries = self._load_type(type_name)
            if not entries:
                continue
            lines = [f"[{type_name}]"]
            for e in entries:
                lines.append(f"  {e['key']}: {e['value']}")
            parts.append("\n".join(lines))

        text = "\n\n".join(parts)
        # Rough token estimate: ~4 chars per token
        if len(text) > MAX_PROMPT_TOKENS * 4:
            text = text[: MAX_PROMPT_TOKENS * 4] + "\n... (truncated)"
        return text
