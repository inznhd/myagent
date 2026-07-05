from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console

from agent.commands import handle_help, handle_memory, handle_model, handle_safety, handle_session, handle_tools
from agent.engine import AgentEngine
from safety.confirm_ui import attach_choice_ui, attach_confirm_ui
from safety.controller import SafetyController
from safety.levels import safety_mode_from_str
from storage.config_store import ConfigStore
from storage.memory_store import MemoryStore
from storage.session_store import SessionStore
from tools.registry import ToolRegistry

APP_NAME = "agent"
VERSION = "0.1.1"

app = typer.Typer(
    name=APP_NAME,
    help="AI Programming Agent — understand instructions, call tools, return results",
    # suggest_commands=True,
)


def _resolve_config_path(config_arg: Optional[str]) -> str:
    if config_arg:
        return os.path.abspath(config_arg)
    return str(Path.home() / ".agent" / "config.json")


def _get_config_store(config_path: str) -> ConfigStore:
    store = ConfigStore(config_path)
    store.load()
    return store


def _build_engine(cfg: object, work_dir: str, config_store: Optional[ConfigStore] = None) -> AgentEngine:
    """Create a fully initialized AgentEngine from config."""
    # Tool registry — register all tool modules
    registry = ToolRegistry()
    from tools import agent_tools, file_tools, git_tools, memory_tools, shell_tools, web_tools
    file_tools.register_all(registry)
    shell_tools.register_all(registry)
    git_tools.register_all(registry)
    memory_tools.register_all(registry)
    agent_tools.register_all(registry)
    web_tools.register_all(registry)

    # Safety controller
    mode = safety_mode_from_str(cfg.safety.mode)
    controller = SafetyController(mode=mode)
    for entry in cfg.safety.whitelist:
        controller.whitelist_add(entry["tool"], entry["pattern"])
    for entry in cfg.safety.blacklist:
        controller.blacklist_add(entry["tool"], entry["pattern"])
    # sessions目录转移，不再做此要求
    # # ── 硬编码黑名单：禁止 LLM 读取工作目录中 sessions 目录中的对话历史文件 ──
    # _session_dir = cfg.workspace.sessions_dir  # default: "sessions"
    # for _tool in ["read_file", "file_summary", "grep_files"]:
    #     controller.blacklist_add(_tool, _session_dir)

    # 注入持久化回调：黑白名单变更后自动同步到 config.json
    if config_store is not None:
        def _persist_safety():
            config_store.update_safety(
                mode=controller.mode.value,
                whitelist=controller.whitelist_list(),
                blacklist=controller.blacklist_list(),
            )
        controller.persist_callback = _persist_safety

    attach_confirm_ui(controller)
    attach_choice_ui(controller)

    # Storage — resolve paths under ~/.agent/
    home_agent = os.path.join(Path.home(), ".agent")
    memory_store = MemoryStore(os.path.join(home_agent, cfg.workspace.memory_dir))
    session_store = SessionStore(os.path.join(home_agent, cfg.workspace.sessions_dir))

    # Engine
    engine = AgentEngine(
        config=cfg,
        tool_registry=registry,
        safety_controller=controller,
        memory_store=memory_store,
        session_store=session_store,
    )
    return engine


def _run_async(coro):
    """Run an async coroutine synchronously."""
    return asyncio.run(coro)


@app.callback(invoke_without_command=True)
def main(
    ctx: typer.Context,
    config: Optional[str] = typer.Option(None, "--config", "-c", help="Path to config file"),
    version: bool = typer.Option(False, "--version", help="Show version and exit"),
):
    if version:
        typer.echo(f"{APP_NAME} v{VERSION}")
        raise typer.Exit()

    ctx.ensure_object(dict)
    ctx.obj["config_path"] = _resolve_config_path(config)

    # No subcommand → default to REPL
    if ctx.invoked_subcommand is None:
        repl(ctx)


@app.command()
def repl(ctx: typer.Context):
    """Start interactive REPL session."""
    config_store = _get_config_store(ctx.obj["config_path"])
    cfg = config_store.get()
    work_dir = os.path.abspath(cfg.workspace.work_dir)

    engine = _build_engine(cfg, work_dir, config_store=config_store)
    console = Console()

    # typer.echo(f"[AI] {APP_NAME} v{VERSION}")
    # typer.echo(f"   Model: {cfg.model.provider}/{cfg.model.name}")
    # typer.echo(f"   Safety mode: {cfg.safety.mode}")
    # typer.echo(f"   Config: {ctx.obj['config_path']}")
    # typer.echo(f"   Work dir: {work_dir}")
    # typer.echo("")

    # ── 启动横幅 ──
    from rich.panel import Panel
    console.print(Panel(
        f"[bold]{APP_NAME}[/] v[cyan]{VERSION}[/]\n"
        f"Model: [green]{cfg.model.provider}/{cfg.model.name}[/]\n"
        f"Safety mode: [yellow]{cfg.safety.mode}[/]\n"
        f"Config: [dim]{ctx.obj['config_path']}[/]\n"
        f"Work dir: [dim]{work_dir}[/]",
        title="🚀 Agent Started",
        border_style="green",
    ))

    def _save_and_exit():
        """Save session, print bill, then exit."""
        _run_async(engine.save_session())
        # 退出前确保 safety 配置已落盘
        if engine.safety_controller.persist_callback:
            engine.safety_controller.persist_callback()
        console.print(engine.get_bill(), style="dim")
        sys.exit(0)

    commands_map = {
        "/help": lambda _: handle_help(engine),
        "/tools": lambda _: handle_tools(engine),
        "/clear": lambda _: engine.clear_messages() or "Conversation cleared",
        "/model": lambda _: handle_model(engine),
        "/memory": lambda args: handle_memory(engine, args),
        "/safety": lambda args: handle_safety(engine, args),
        "/session": lambda args: handle_session(engine, args),
        "/compact": lambda _: engine.force_compress(),
        "/exit": lambda _: _save_and_exit(),
    }

    while True:
        try:
            user_input = typer.prompt("", prompt_suffix=">>> ").strip()
        except (EOFError, KeyboardInterrupt):
            typer.echo()
            _run_async(engine.save_session())
            console.print(engine.get_bill(), style="dim")
            break

        if not user_input:
            continue

        # Separator after user input, before processing
        console.print("─" * 60, style="dim")
        console.print("")

        # Check for slash commands
        if user_input.startswith("/"):
            parts = user_input.split()
            cmd = parts[0].lower()
            args = parts[1:]

            handler = commands_map.get(cmd)
            if handler:
                result = handler(args)
                if result:
                    typer.echo(result)
            else:
                typer.echo(f"Unknown command: {cmd}. Type /help for available commands.")
            continue

        # Process through agent engine
        _run_async(engine.process(user_input))

        # Show context window status
        status = engine.get_context_status()
        console.print(status, style="dim")

        # Separator after context status, before next user input
        console.print("")
        console.print("─" * 60, style="dim")

    typer.echo("Bye!")


@app.command()
def exec(
    ctx: typer.Context,
    instruction: str = typer.Argument(..., help="Instruction to execute"),
):
    """Execute a single instruction and exit."""
    config_store = _get_config_store(ctx.obj["config_path"])
    cfg = config_store.get()
    work_dir = os.path.abspath(cfg.workspace.work_dir)

    engine = _build_engine(cfg, work_dir)
    console = Console()

    from rich.panel import Panel
    console.print(Panel(
        f"[bold]{APP_NAME}[/] v[cyan]{VERSION}[/]\n"
        f"Instruction: [green]{instruction}[/]",
        title="⚡ Single Execution",
        border_style="green",
    ))

    _run_async(engine.process(instruction))

    console.print(engine.get_bill(), style="dim")


if __name__ == "__main__":
    app()
