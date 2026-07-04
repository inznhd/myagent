from __future__ import annotations

from typing import Any, Optional

from rich.console import Console
from rich.table import Table

console = Console()


def handle_safety(engine: Any, args: list[str]) -> str:
    """Handle /safety commands."""
    controller = engine.safety_controller

    if not args:
        from safety.confirm_ui import show_safety_status
        show_safety_status(controller)
        return ""

    cmd = args[0]

    if cmd in ("allow-all", "efficient", "default", "safe"):
        controller.set_mode(cmd)
        return f"Safety mode set to: {cmd}"

    if cmd == "whitelist" and len(args) >= 2:
        sub = args[1]
        if sub == "add" and len(args) >= 4:
            controller.whitelist_add(args[2], args[3])
            return f"Whitelist added: {args[2]} / {args[3]}"
        elif sub == "remove" and len(args) >= 4:
            ok = controller.whitelist_remove(args[2], args[3])
            return f"Whitelist removed: {args[2]} / {args[3]}" if ok else "Entry not found"
        elif sub == "list":
            entries = controller.whitelist_list()
            if not entries:
                return "(whitelist is empty)"
            table = Table("Tool", "Pattern")
            for e in entries:
                table.add_row(e["tool"], e["pattern"])
            console.print(table)
            return ""

    if cmd == "blacklist" and len(args) >= 2:
        sub = args[1]
        if sub == "add" and len(args) >= 4:
            controller.blacklist_add(args[2], args[3])
            return f"Blacklist added: {args[2]} / {args[3]}"
        elif sub == "remove" and len(args) >= 4:
            ok = controller.blacklist_remove(args[2], args[3])
            return f"Blacklist removed: {args[2]} / {args[3]}" if ok else "Entry not found"
        elif sub == "list":
            entries = controller.blacklist_list()
            if not entries:
                return "(blacklist is empty)"
            table = Table("Tool", "Pattern")
            for e in entries:
                table.add_row(e["tool"], e["pattern"])
            console.print(table)
            return ""

    return "Usage: /safety <allow-all|efficient|default|safe> | /safety whitelist|blacklist <add|remove|list> <tool> <pattern>"


def handle_session(engine: Any, args: list[str]) -> str:
    """Handle /session commands."""
    if not args:
        sessions = engine.session_store.list_sessions()
        if not sessions:
            return "(no saved sessions)"
        # table = Table("#", "ID", "Summary", "Messages", "Created")
        table = Table()
        table.add_column("#", style="dim")
        table.add_column("ID", style="cyan")
        table.add_column("Summary")
        table.add_column("Messages", justify="right")
        table.add_column("Created")
        for i, s in enumerate(sessions, 1):
            table.add_row(str(i), s.session_id[:40], s.summary, str(s.message_count), s.created_at[:19])
        console.print(table)
        return ""

    cmd = args[0]

    if cmd == "list":
        return handle_session(engine, [])

    if cmd == "load" and len(args) >= 2:
        try:
            # 支持按序号加载（数字）或按完整 session_id 加载（字符串）
            try:
                idx = int(args[1])
                sessions = engine.session_store.list_sessions()
                if idx < 1 or idx > len(sessions):
                    return f"Invalid index: {idx}. Use /session list to see available sessions."
                session_id = sessions[idx - 1].session_id
            except ValueError:
                session_id = args[1]
            import asyncio
            asyncio.run(engine.load_session(session_id))
            return f"Loaded session: {session_id}"
        except FileNotFoundError as e:
            return str(e)

    if cmd == "delete" and len(args) >= 2:
        success_delete = False
        return_string :str = ""

        # 支持按序号删除（数字）或按完整 session_id 删除（字符串）
        # for处理批量删除
        for arg in args[1:]:
            try:
                idx = int(arg)
                sessions = engine.session_store.list_sessions()
                if idx < 1 or idx > len(sessions):
                    return_string += f"Invalid index: {idx}. Use /session list to see available sessions.\n"
                    continue
                session_id = sessions[idx - 1].session_id
            except ValueError:
                session_id = arg
            # 处理删除结果
            ok = engine.session_store.delete(session_id)
            if ok:
                success_delete = True
                return_string += f"Session deleted: {session_id}\n"
            else:
                return_string += f"Session not found: {session_id}\n"
        if success_delete:
            return return_string

    return "Usage: /session list | load <id/#> | delete <id/#>+"


def handle_memory(engine: Any, args: list[str]) -> str:
    """Handle /memory commands."""
    from tools import memory_tools

    if not args:
        return memory_tools.list_memories()

    cmd = args[0]

    if cmd == "list":
        type_arg = args[1] if len(args) >= 2 else None
        return memory_tools.list_memories(type_arg)

    if cmd == "forget" and len(args) >= 2:
        type_arg = args[2] if len(args) >= 3 else None
        return memory_tools.forget(args[1], type_arg)

    if cmd == "clear":
        # Clear all memories
        engine.memory_store = engine.memory_store.__class__(engine.memory_store.memory_dir)
        return "All memories cleared"

    return "Usage: /memory list [type] | forget <key> [type] | clear"


def handle_model(engine: Any) -> str:
    """Handle /model commands."""
    info = engine.get_model_info()
    from rich.panel import Panel
    panel = Panel(
        f"[cyan]Provider:[/] {info['provider']}\n"
        f"[cyan]Model:[/] {info['name']}\n"
        f"[cyan]Base URL:[/] {info['base_url']}\n"
        f"[cyan]Context Window:[/] {info['context_window']} tokens\n"
        f"[cyan]Tool Calling:[/] {'✅ Yes' if info['supports_tool_calling'] else '❌ No'}\n"
        f"[cyan]Streaming:[/] {'✅ Yes' if info['supports_streaming'] else '❌ No'}",
        title="📋 Model Info",
        border_style="cyan",
    )
    console.print(panel)
    return ""


def handle_tools(engine: Any) -> str:
    """Handle /tools command — list all registered tools."""
    tools = engine.tool_registry.list_tools()
    if not tools:
        return "(no tools registered)"

    table = Table("Name", "Safety", "Description")
    table.add_column("Name", style="cyan")
    table.add_column("Safety", style="yellow")
    table.add_column("Description")
    for t in tools:
        table.add_row(t["name"], t["safety_level"], t["description"][:80])
    console.print(table)
    return ""


def handle_help(engine: Any) -> str:
    """Handle /help command."""
    cmds = [
        ("/help", "Show this help message"),
        ("/tools", "List all registered tools"),
        ("/clear", "Clear conversation history"),
        ("/model", "Show current model configuration"),
        ("/memory list [type]", "List long-term memories"),
        ("/memory forget <key> [type]", "Delete a memory"),
        ("/memory clear", "Clear all memories"),
        ("/safety <mode>", "Switch safety mode (allow-all/efficient/default/safe)"),
        ("/safety whitelist add|remove|list", "Manage whitelist"),
        ("/safety blacklist add|remove|list", "Manage blacklist"),
        ("/session list", "List saved sessions"),
        ("/session load <id/#>", "Load a session"),
        ("/session delete <id/#>+", "Delete a session"),
        ("/compact", "Manually compress conversation context"),
        ("/exit or Ctrl+C", "Exit the REPL"),
    ]
    table = Table("Command", "Description")
    table.add_column("Command", style="cyan", no_wrap=True)
    table.add_column("Description")
    for cmd, desc in cmds:
        table.add_row(cmd, desc)
    console.print(table)

    return ""
