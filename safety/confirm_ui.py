from __future__ import annotations

import json
import sys
from typing import Optional

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from safety.controller import SafetyController
from safety.levels import SafetyMode

console = Console()


def _flush_stdin():
    """Cross-platform stdin buffer flush.
    Discard any buffered input that was typed while LLM was processing.
    """
    try:
        # Windows
        import msvcrt
        while msvcrt.kbhit():
            msvcrt.getch()
    except ImportError:
        # Linux/Mac
        try:
            import select
            while select.select([sys.stdin], [], [], 0)[0]:
                sys.stdin.readline()
        except (ImportError, AttributeError):
            pass  # give up, fallback to empty-input retry logic


def attach_confirm_ui(controller: SafetyController):
    """Wire the rich confirm callback into the safety controller."""
    controller.confirm_callback = _confirm_dialog


def _confirm_dialog(tool_name: str, args: dict) -> bool:
    """Show a rich confirm dialog. Returns True if allowed."""
    _flush_stdin()

    def _confirm_loop(prompt_text: str) -> bool:
        """Keep asking until user explicitly types y or n."""
        while True:
            raw = input(f"  {prompt_text} (y/n): ").strip().lower()
            if raw == "y":
                return True
            if raw == "n":
                return False
            # raw == "" or anything else → re-ask
            console.print("[yellow]Please enter y or n[/yellow]")

    if tool_name == "read_file" and "target_bytes" in args:
        size_kb = args["target_bytes"] / 1024
        panel = Panel(
            f"[yellow]LLM 请求读取 {size_kb:.0f}KB 的文件内容[/yellow]\n"
            f"[dim]Path: {args.get('path', '')}[/dim]",
            title="[!] 大文件读取确认",
            border_style="yellow",
            padding=(1, 2),
        )
        console.print(panel)
        return _confirm_loop("允许读取?")

    args_preview = json.dumps(args, indent=2, ensure_ascii=False)[:500]
    panel = Panel(
        f"[yellow]Tool:[/yellow] {tool_name}\n"
        f"[yellow]Args:[/yellow]\n{args_preview}",
        title="[!] Safety Confirmation Required",
        border_style="yellow",
        padding=(1, 2),
    )
    console.print(panel)
    return _confirm_loop("Allow this operation?")


def attach_choice_ui(controller: SafetyController):
    """Wire the rich choice dialog into the safety controller."""
    controller.choice_callback = _choice_dialog


def _choice_dialog(title: str, options: list[tuple[str, str]]) -> str:
    """Show a choice dialog. options: [(key, label), ...]. Returns selected key or empty string."""
    _flush_stdin()

    panel = Panel(
        title,
        border_style="cyan",
        padding=(1, 2),
    )
    console.print(panel)
    for i, (key, label) in enumerate(options, 1):
        console.print(f"  [{i}] {label}")
    console.print("  [0] Cancel")
    while True:
        try:
            raw = input("  Your choice (0 to cancel): ").strip()
            if raw == "":
                console.print("[yellow]Input cannot be empty, please enter a number[/yellow]")
                continue
            idx = int(raw)
            if idx == 0:
                return ""
            if 1 <= idx <= len(options):
                return options[idx - 1][0]
            console.print(f"[red]Invalid choice. Enter 1-{len(options)} or 0 to cancel.[/red]")
        except (ValueError, TypeError):
            console.print("[red]Please enter a number.[/red]")


MODE_NAMES = {
    SafetyMode.ALLOW_ALL: "allow-all (全通过)",
    SafetyMode.EFFICIENT: "efficient (高效模式)",
    SafetyMode.DEFAULT: "default (默认模式)",
    SafetyMode.SAFE: "safe (安全模式)",
}


def show_safety_status(controller: SafetyController):
    """Display current safety status."""
    label = MODE_NAMES.get(controller.mode, controller.mode.value)
    console.print(f"\n[bold]Safety Mode:[/bold] {label}")

    wl = controller.whitelist_list()
    bl = controller.blacklist_list()

    if wl:
        table = Table(title="Whitelist")
        table.add_column("Tool", style="green")
        table.add_column("Pattern", style="cyan")
        for e in wl:
            table.add_row(e["tool"], e["pattern"])
        console.print(table)

    if bl:
        table = Table(title="Blacklist")
        table.add_column("Tool", style="red")
        table.add_column("Pattern", style="cyan")
        for e in bl:
            table.add_row(e["tool"], e["pattern"])
        console.print(table)

    if not wl and not bl:
        console.print("[dim]No whitelist or blacklist entries.[/dim]")
