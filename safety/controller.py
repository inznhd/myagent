from __future__ import annotations

import json
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable, Optional

from safety.levels import (
    SafetyLevel,
    SafetyMode,
    ToolSecurity,
    WhitelistEntry,
    BlacklistEntry,
    confirm_threshold,
    safety_mode_from_str,
)


class CheckVerdict(Enum):
    ALLOW = "allow"
    DENY = "deny"
    CONFIRM = "confirm"


@dataclass
class CheckResult:
    verdict: CheckVerdict
    reason: str = ""


@dataclass
class SafetyController:
    """Manages tool safety checking: mode switching, whitelist, blacklist."""

    mode: SafetyMode = SafetyMode.DEFAULT
    whitelist: list[WhitelistEntry] = field(default_factory=list)
    blacklist: list[BlacklistEntry] = field(default_factory=list)

    # Injected callbacks — set by REPL/main layer
    confirm_callback: Optional[Callable[[str, dict], bool]] = None
    choice_callback: Optional[Callable[[str, list[tuple[str, str]]], str]] = None
    # 变更后自动持久化回调 — 由 main.py 注入，将内存状态同步回配置文件
    persist_callback: Optional[Callable[[], None]] = None

    # ── Mode ──

    def set_mode(self, mode: SafetyMode | str):
        if isinstance(mode, str):
            mode = safety_mode_from_str(mode)
        self.mode = mode
        if self.persist_callback:
            self.persist_callback()

    # ── Whitelist ──

    def whitelist_add(self, tool: str, pattern: str):
        self.whitelist.append(WhitelistEntry(tool=tool, pattern=pattern))
        if self.persist_callback:
            self.persist_callback()

    def whitelist_remove(self, tool: str, pattern: str) -> bool:
        before = len(self.whitelist)
        self.whitelist = [e for e in self.whitelist if not (e.tool == tool and e.pattern == pattern)]
        result = len(self.whitelist) < before
        if self.persist_callback:
            self.persist_callback()
        return result

    def whitelist_list(self) -> list[dict]:
        return [{"tool": e.tool, "pattern": e.pattern} for e in self.whitelist]

    # ── Blacklist ──

    def blacklist_add(self, tool: str, pattern: str):
        self.blacklist.append(BlacklistEntry(tool=tool, pattern=pattern))
        if self.persist_callback:
            self.persist_callback()

    def blacklist_remove(self, tool: str, pattern: str) -> bool:
        before = len(self.blacklist)
        self.blacklist = [e for e in self.blacklist if not (e.tool == tool and e.pattern == pattern)]
        result = len(self.blacklist) < before
        if self.persist_callback:
            self.persist_callback()
        return result

    def blacklist_list(self) -> list[dict]:
        return [{"tool": e.tool, "pattern": e.pattern} for e in self.blacklist]

    # ── Check ──

    def check(self, tool_security: ToolSecurity, args: dict) -> CheckResult:
        """Determine if a tool call should be allowed, denied, or needs confirm."""
        tool_name = tool_security.tool_name
        args_str = json.dumps(args, ensure_ascii=False)

        # Blacklist check — exact tool + pattern match
        for entry in self.blacklist:
            if entry.tool == tool_name and entry.pattern in args_str:
                return CheckResult(CheckVerdict.DENY, f"Blacklisted: {tool_name} matches '{entry.pattern}'")

        # Whitelist check — exact tool + pattern match
        for entry in self.whitelist:
            if entry.tool == tool_name and entry.pattern in args_str:
                return CheckResult(CheckVerdict.ALLOW, f"Whitelisted: {tool_name} matches '{entry.pattern}'")

        # Mode check
        if self.mode == SafetyMode.ALLOW_ALL:
            return CheckResult(CheckVerdict.ALLOW, "Allow-all mode")
        if self.mode == SafetyMode.SAFE:
            return CheckResult(CheckVerdict.CONFIRM, "Safe mode: all tools need confirmation")

        threshold = confirm_threshold(self.mode)
        if tool_security.safety_level.value >= threshold.value:
            return CheckResult(CheckVerdict.CONFIRM, f"{tool_name} needs confirmation (level={tool_security.safety_level.name})")

        return CheckResult(CheckVerdict.ALLOW, f"{tool_name} auto-allowed (level={tool_security.safety_level.name})")

    def confirm(self, tool_name: str, args: dict) -> bool:
        """Request interactive confirmation from the user."""
        if self.confirm_callback:
            return self.confirm_callback(tool_name, args)
        # Fallback: no UI attached, ask on stderr
        import sys
        print(f"\n[!] Allow {tool_name} with args: {json.dumps(args, indent=2)[:200]}?", file=sys.stderr)
        while True:
            reply = input("  Allow? (y/N): ").strip().lower()
            if reply in ("y", "yes"):
                return True
            if reply in ("", "n", "no"):
                return False
