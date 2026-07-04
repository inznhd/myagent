from __future__ import annotations

from typing import Any, Optional

from safety.levels import SafetyLevel
from tools.registry import ToolRegistry

# Set by the engine during initialization
_engine: Any = None  # AgentEngine reference — set after engine init


def init_engine(engine: Any):
    """Called by AgentEngine after initialization to avoid circular imports."""
    global _engine
    _engine = engine


def register_all(registry: ToolRegistry):
    """Register all agent-level tools."""
    registry.register_tool(delegate_task, safety_level=SafetyLevel.L0)


def delegate_task(task_prompt: str, context_summary: Optional[str] = None) -> str:
    """Delegate a subtask to a sub-agent that runs independently.
    The sub-agent inherits the current system prompt and context.
    Provide context_summary to include key information without passing the full history."""
    if _engine is None:
        return "Error: agent engine not initialized"
    return _engine.run_sub_agent(task_prompt, context_summary=context_summary)
