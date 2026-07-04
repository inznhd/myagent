from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Optional

from safety.levels import SafetyLevel, ToolSecurity


@dataclass
class ToolWithSecurity:
    """A registered tool function paired with its safety level."""
    func: Callable
    security: ToolSecurity


class ToolRegistry:
    """Central registry for all tools available to the agent.

    Stores raw Python functions — wrapping into LangChain tools
    happens in the engine layer where safety checks are added.
    """

    def __init__(self):
        self._tools: dict[str, ToolWithSecurity] = {}

    def register(
        self,
        *,
        safety_level: SafetyLevel,
        name: Optional[str] = None,
        description: Optional[str] = None,
    ) -> Callable:
        """Decorator: register a function as a tool with a safety level."""
        def decorator(func: Callable) -> Callable:
            tool_name = name or func.__name__
            self._tools[tool_name] = ToolWithSecurity(
                func=func,
                security=ToolSecurity(tool_name=tool_name, safety_level=safety_level),
            )
            return func
        return decorator

    def register_tool(self, func: Callable, *, safety_level: SafetyLevel, name: Optional[str] = None) -> None:
        """Register a tool function (non-decorator usage)."""
        tool_name = name or func.__name__
        self._tools[tool_name] = ToolWithSecurity(
            func=func,
            security=ToolSecurity(tool_name=tool_name, safety_level=safety_level),
        )

    def all_tools(self) -> list[ToolWithSecurity]:
        """Return all registered tool entries."""
        return list(self._tools.values())

    def get(self, name: str) -> Optional[ToolWithSecurity]:
        """Look up a tool by name."""
        return self._tools.get(name)

    def list_tools(self) -> list[dict]:
        """Return a human-readable list of all registered tools."""
        result = []
        for name, tws in sorted(self._tools.items()):
            result.append({
                "name": name,
                "safety_level": tws.security.safety_level.name,
                "description": (tws.func.__doc__ or "").strip(),
            })
        return result
