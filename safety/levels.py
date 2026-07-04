from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class SafetyLevel(Enum):
    """Safety level for tools. Higher = more dangerous."""
    L0 = 0  # Read-only, always allowed
    L1 = 1  # Write operations, minor impact
    L2 = 2  # Shell execution, moderate impact
    L3 = 3  # Destructive operations, highest caution


class SafetyMode(Enum):
    """User-selectable safety modes."""
    ALLOW_ALL = "allow-all"  # 全通过: L0-L2 auto, L3 confirm
    EFFICIENT = "efficient"  # 高效模式: L0-L1 auto, L2+ confirm
    DEFAULT = "default"      # 默认模式: L0 auto, L1+ confirm
    SAFE = "safe"            # 安全模式: all confirm


@dataclass
class ToolSecurity:
    """Security metadata for a registered tool."""
    tool_name: str
    safety_level: SafetyLevel


@dataclass
class WhitelistEntry:
    """A whitelist rule: auto-allow tool + command pattern."""
    tool: str
    pattern: str  # matched against the command/args string


@dataclass
class BlacklistEntry:
    """A blacklist rule: auto-deny tool + command pattern."""
    tool: str
    pattern: str


def safety_mode_from_str(s: str) -> SafetyMode:
    """Parse a safety mode string, case-insensitive."""
    normalized = s.strip().lower().replace("-", "_")
    for mode in SafetyMode:
        if mode.value.replace("-", "_") == normalized:
            return mode
    raise ValueError(f"Unknown safety mode: {s}. Choose from: allow-all, efficient, default, safe")


def confirm_threshold(mode: SafetyMode) -> SafetyLevel:
    """Return the minimum SafetyLevel that requires confirmation for the given mode."""
    thresholds = {
        SafetyMode.ALLOW_ALL: SafetyLevel.L3,
        SafetyMode.EFFICIENT: SafetyLevel.L2,
        SafetyMode.DEFAULT: SafetyLevel.L1,
        SafetyMode.SAFE: SafetyLevel.L0,
    }
    return thresholds[mode]
