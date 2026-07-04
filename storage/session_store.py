from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Optional


@dataclass
class SessionInfo:
    session_id: str
    summary: str
    created_at: str
    message_count: int


@dataclass
class SessionStore:
    """Persist conversation sessions to JSON files.

    Files named: YYYY-MM-DD_HHMMSS_<summary>.json
    """

    sessions_dir: str

    def __post_init__(self):
        os.makedirs(self.sessions_dir, exist_ok=True)

    def _sanitize(self, text: str, max_len: int = 40) -> str:
        """Turn text into a filesystem-safe string for filenames."""
        safe = re.sub(r"[^\w\s-]", "", text, flags=re.UNICODE).strip()
        safe = re.sub(r"[\s_]+", "_", safe)
        return safe[:max_len].rstrip("_")

    def _extract_summary(self, messages: list) -> str:
        """Create a summary from the first user message."""
        for m in messages:
            if isinstance(m, dict) and m.get("role") == "user":
                content = m.get("content", "")
                if isinstance(content, list):
                    for part in content:
                        if isinstance(part, dict) and part.get("type") == "text":
                            return self._sanitize(part["text"])
                return self._sanitize(str(content)[:60])
        return "untitled"

    def _filename(self, session_id: str) -> str:
        return os.path.join(self.sessions_dir, f"{session_id}.json")

    async def save(self, messages: list, summary: str = "") -> str:
        """Save a conversation and return the session_id."""
        if not summary:
            summary = self._extract_summary(messages)
        now = datetime.now()
        timestamp = now.strftime("%Y-%m-%d_%H%M%S")
        session_id = f"{timestamp}_{summary}"

        data = {
            "session_id": session_id,
            "summary": summary,
            "created_at": now.isoformat(),
            "message_count": len(messages),
            "messages": messages,
        }

        with open(self._filename(session_id), "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

        return session_id

    def list_sessions(self) -> list[SessionInfo]:
        """List all saved sessions."""
        sessions = []
        if not os.path.isdir(self.sessions_dir):
            return sessions
        for fname in sorted(os.listdir(self.sessions_dir), reverse=True):
            if not fname.endswith(".json"):
                continue
            path = os.path.join(self.sessions_dir, fname)
            try:
                with open(path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                sessions.append(SessionInfo(
                    session_id=data.get("session_id", fname[:-5]),
                    summary=data.get("summary", ""),
                    created_at=data.get("created_at", ""),
                    message_count=data.get("message_count", 0),
                ))
            except (json.JSONDecodeError, KeyError):
                continue
        return sessions

    async def load(self, session_id: str) -> list:
        """Load messages from a saved session."""
        path = self._filename(session_id)
        if not os.path.exists(path):
            raise FileNotFoundError(f"Session not found: {session_id}")
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data.get("messages", [])

    def delete(self, session_id: str) -> bool:
        """Delete a saved session. Returns True if deleted."""
        path = self._filename(session_id)
        if os.path.exists(path):
            os.remove(path)
            return True
        return False
