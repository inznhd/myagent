from __future__ import annotations

from typing import Optional

from safety.levels import SafetyLevel
from storage.memory_store import MemoryStore
from tools.registry import ToolRegistry

# Set by the engine during initialization
_memory_store: Optional[MemoryStore] = None
_session_id: str = ""


def init(store: MemoryStore, session_id: str = ""):
    global _memory_store, _session_id
    _memory_store = store
    _session_id = session_id


def register_all(registry: ToolRegistry):
    """Register all memory tools."""
    registry.register_tool(remember, safety_level=SafetyLevel.L1)
    registry.register_tool(recall_memory, safety_level=SafetyLevel.L0)
    registry.register_tool(forget, safety_level=SafetyLevel.L1)
    registry.register_tool(list_memories, safety_level=SafetyLevel.L0)


def remember(key: str, value: str, type: str = "preference") -> str:
    """Save a piece of information to long-term memory.
    Types: preference, environment, project_knowledge, experience."""
    if _memory_store is None:
        return "Error: memory system not initialized"
    _memory_store.save(key=key, value=value, type=type, session_id=_session_id)
    return f"Saved to memory ({type}): {key}"


def recall_memory(query: str, type: Optional[str] = None) -> str:
    """Search long-term memory for information matching the query.
    Optionally filter by type: preference, environment, project_knowledge, experience.
    Results are ranked by relevance using fuzzy matching."""
    if _memory_store is None:
        return "Error: memory system not initialized"
    results = _memory_store.recall(query, type=type)
    if not results:
        return f"No memories found for: {query}"
    lines = ["Relevant memories (ranked):"]
    for r in results[:5]:
        lines.append(f"  [{r['type']}] {r['key']}: {r['value']}")
    return "\n".join(lines)


def forget(key: str, type: Optional[str] = None) -> str:
    """Delete a memory entry by its key. Optionally specify the type to narrow search."""
    if _memory_store is None:
        return "Error: memory system not initialized"
    if _memory_store.forget(key, type=type):
        return f"Forgotten: {key}"
    return f"Memory not found: {key}"


def list_memories(type: Optional[str] = None) -> str:
    """List all stored memories, optionally filtered by type."""
    if _memory_store is None:
        return "Error: memory system not initialized"
    grouped = _memory_store.list_memories(type=type)
    if not grouped:
        return "(no memories stored)"
    lines = []
    for type_name, entries in grouped.items():
        lines.append(f"── {type_name} ──")
        for e in entries:
            lines.append(f"  {e['key']}: {e['value']}")
    return "\n".join(lines)
