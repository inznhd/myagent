from __future__ import annotations

import asyncio
import inspect
import os
from typing import Any, AsyncIterator, Callable, Optional

import typer
from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.messages.utils import count_tokens_approximately
from langchain_core.tools import StructuredTool
from pydantic import create_model, Field

from safety.controller import CheckVerdict
from storage.config_store import AppConfig
from storage.memory_store import MemoryStore
from storage.session_store import SessionStore
from tools.registry import ToolRegistry, ToolWithSecurity

BASE_SYSTEM_PROMPT = """You are an AI programming agent. You help users with coding tasks by understanding their instructions, calling tools, and returning results.

## Available tools

{tool_descriptions}

## Guidelines

1. Choose the right tool for each task. Read file contents before editing. List directories before navigating.
2. For file edits, use read_file first to see the content, then edit_file with exact strings.
3. When running shell commands, prefer safe commands. Use appropriate timeouts.
4. If a tool returns an error, analyze it and try an alternative approach.
5. Think step by step. Break complex tasks into smaller tool calls.
6. If a tool execution is cancelled or denied by the user (you receive a [CANCELLED] or [DENIED] message), stop making further tool calls. Ask the user about their intent — whether they want to adjust the approach, skip this step, or abort the task entirely.

### File reading workflow

- **Code files** (.py/.js/.ts/.rs/.go/.java): file_summary(mode="auto") first -> grep_files() to locate -> read_file(offset=start_line, limit=line_count).
- **Markdown files** (.md): file_summary(mode="auto") first -> read_file(offset=start_line, limit=line_count). No grep needed.
- **Plain files** (.txt/.log/.cfg/.yaml/.toml/.json): use read_file directly, no summary needed.

### read_file parameters

- `offset=N`: start at line N (1-based; 0 or 1 = first line).
- `limit=M`: read at most M lines (None = read to end).
- `force=True`: bypass the 50KB soft limit for larger reads.
- **≤50KB**: reads directly. **>50KB**: requires `force=True` (or use offset/limit to read a portion). **>200KB** with `force=True`: system will ask the user to confirm.
- Reference: 1KB ≈ 15-20 lines ≈ 250 tokens (reading 100 lines ≈ 5-6KB).

{long_term_memory}

IMPORTANT: Always use tools when appropriate. Do not just describe what you would do — actually do it."""


class AgentEngine:
    """Core agent engine using LangChain 1.0+ create_agent."""

    def __init__(
        self,
        config: AppConfig,
        tool_registry: ToolRegistry,
        safety_controller: Any,
        memory_store: MemoryStore,
        session_store: SessionStore,
    ):
        self.config = config
        self.tool_registry = tool_registry
        self.safety_controller = safety_controller
        self.memory_store = memory_store
        self.session_store = session_store

        # Message history (list of dicts with role/content)
        self.messages: list[dict] = []
        self.current_session_id: str = ""
        self._summarized = False
        self._latest_token_count = 0
        self._billing_usage = {
            "input_tokens": 0,    # 累计输入（含缓存命中）
            "output_tokens": 0,   # 累计输出
            "cache_read": 0,      # 累计缓存命中
            "reasoning": 0,       # 累计推理 token
        }

        if config.model.name_of_env_apikey:
            api_key = os.environ.get(config.model.name_of_env_apikey)
        elif config.model.api_key_value and isinstance(config.model.api_key_value, str):
            api_key = config.model.api_key_value
        else:
            typer.echo("[WARNING] No API key provided for model;please provide name_of_env_apikey or api_key_value in config.json")
            exit(0)
        # Init LLM via LangChain 1.0+ model API
        self.model = init_chat_model(
            model=config.model.name,
            model_provider="openai",
            base_url=config.model.base_url,
            api_key=api_key,
            temperature=config.model.temperature,
            max_tokens=config.model.max_tokens,
            streaming=config.model.streaming,
        )

        # Summarization model for context compression (DESIGN.md §10)
        self.summary_model = init_chat_model(
            model=config.model.name,
            model_provider="openai",
            base_url=config.model.base_url,
            api_key=api_key,
            temperature=0.3,
            max_tokens=2048,
            streaming=False,
        )

        # Build safe tools and create agent
        self._safe_tools = self._build_safe_tools()
        self.system_prompt = self._build_system_prompt()
        self.messages = [{"role": "system", "content": self.system_prompt}]
        self.agent = create_agent(
            model=self.model,
            tools=self._safe_tools,
            name="main_agent",
        )

        # Init tool modules that need engine reference
        from tools import agent_tools
        agent_tools.init_engine(self)

        from tools import memory_tools
        memory_tools.init(self.memory_store)

        # Init choice callback for file_summary multi-round compression UI
        from tools import file_tools
        file_tools.init_choice_callback(
            getattr(self.safety_controller, "choice_callback", None),
            getattr(self.safety_controller, "mode", None),
        )
        file_tools.init_safety_controller(self.safety_controller)

        from tools import web_tools
        web_tools.init_safety_controller(self.safety_controller)

    # ── Safety wrapper ──

    def _build_safe_tools(self) -> list[StructuredTool]:
        safe: list[StructuredTool] = []
        for _name, tws in self.tool_registry._tools.items():
            safe.append(self._wrap_tool(tws))
        return safe

    def _wrap_tool(self, tws: ToolWithSecurity) -> StructuredTool:
        """Wrap a raw function with safety checking into a StructuredTool."""
        orig = tws.func
        tool_name = tws.security.tool_name
        doc = (orig.__doc__ or "").strip()

        # Build args_schema from the original function's signature
        args_schema = self._func_to_model(orig)

        async def safe_execute(**kwargs: Any) -> Any:
            check = self.safety_controller.check(tws.security, kwargs)
            if check.verdict == CheckVerdict.DENY:
                return f"[DENIED] Safety denied: {check.reason}"
            if check.verdict == CheckVerdict.CONFIRM:
                allowed = self.safety_controller.confirm(tool_name, kwargs)
                if not allowed:
                    return "[CANCELLED] Cancelled by user"

            try:
                if inspect.iscoroutinefunction(orig):
                    return await orig(**kwargs)
                else:
                    return orig(**kwargs)
            except Exception as e:
                return f"Tool error: {e}"

        return StructuredTool(
            name=tool_name,
            description=doc,
            args_schema=args_schema,
            coroutine=safe_execute,
        )

    @staticmethod
    def _func_to_model(func: Callable) -> type:
        """Create a Pydantic model from a function's signature for structured tool calling."""
        sig = inspect.signature(func)
        fields: dict[str, tuple] = {}
        for name, param in sig.parameters.items():
            if name in ("self", "cls"):
                continue
            annotation = param.annotation if param.annotation != inspect.Parameter.empty else str
            default = ... if param.default == inspect.Parameter.empty else param.default
            fields[name] = (annotation, Field(default))
        return create_model(f"{func.__name__}Args", **fields)

    @staticmethod
    def _msg_to_dict(msg) -> dict:
        """Convert a LangChain message object to plain dict for storage/serialization."""
        if isinstance(msg, dict):
            return msg
        role_map = {"human": "user", "ai": "assistant", "tool": "tool", "system": "system"}
        msg_type = getattr(msg, "type", "user")
        d: dict = {"role": role_map.get(msg_type, msg_type), "content": getattr(msg, "content", "")}
        tool_calls = getattr(msg, "tool_calls", None)
        if tool_calls:
            d["tool_calls"] = tool_calls
        tool_call_id = getattr(msg, "tool_call_id", None)
        if tool_call_id:
            d["tool_call_id"] = tool_call_id
        return d

    # ── Token status display ──

    def get_context_status(self) -> str:
        """Return a context window status string for display after each turn."""
        count = self._latest_token_count

        BEST = 128000
        FORCE_COMPRESS = 256000

        if count >= FORCE_COMPRESS * 0.75:  # >= 192K
            return (
                f"超过最佳表现窗口大小，目前窗口大小：{count // 1000}K | "
                f"距离强制压缩剩余{FORCE_COMPRESS - count} tokens"
            )
        if count >= BEST:
            return f"超过最佳表现窗口大小，目前窗口大小：{count // 1000}K"
        if count >= BEST * 0.75:  # >= 96K
            return f"距离最佳128K上下文表现剩余{BEST - count} tokens"
        return f"当前上下文窗口 {count // 1000}K"

    # ── Billing display ──

    def get_bill(self) -> str:
        """Return a formatted billing summary for the current session."""
        u = self._billing_usage
        p = self.config.model.pricing
        input_total = u["input_tokens"]
        cache_hit = u["cache_read"]
        cache_miss = max(0, input_total - cache_hit)
        output = u["output_tokens"]

        def cost(tokens: int, price_per_million: float) -> float:
            return tokens / 1_000_000 * price_per_million

        hit_cost = cost(cache_hit, p["input_cache_hit"])
        miss_cost = cost(cache_miss, p["input_cache_miss"])
        output_cost = cost(output, p["output"])
        total = hit_cost + miss_cost + output_cost

        lines = [
            "── Billing ──",
            f"  输入（缓存命中）: {cache_hit:>8} tokens  →  {hit_cost:.4f} CNY",
            f"  输入（缓存未命中）: {cache_miss:>8} tokens  →  {miss_cost:.4f} CNY",
            f"  输出:             {output:>8} tokens  →  {output_cost:.4f} CNY",
            "─────────────────────────────",
            f"  总金额:                       {total:.4f} CNY",
        ]
        return "\n".join(lines)

    # ── Compression ──

    COMPRESSION_PROMPT = """
<role>
Context Extraction Assistant
</role>

<primary_objective>
Your sole objective in this task is to extract the highest quality/most relevant context from the conversation history below.
</primary_objective>

<objective_information>
You're nearing the total number of input tokens you can accept, so you must extract the highest quality/most relevant pieces of information from your conversation history.
This context will then overwrite the conversation history presented below. Because of this, ensure the context you extract is only the most important information to continue working toward your overall goal.
</objective_information>

<instructions>
The conversation history below will be replaced with the context you extract in this step.
You want to ensure that you don't repeat any actions you've already completed, so the context you extract from the conversation history should be focused on the most important information to your overall goal.

You should structure your summary using the following sections. Each section acts as a checklist - you must populate it with relevant information or explicitly state "None" if there is nothing to report for that section:

## SESSION INTENT

What is the user's primary goal or request? What overall task are you trying to accomplish? This should be concise but complete enough to understand the purpose of the entire session.

## SUMMARY

Extract and record all of the most important context from the conversation history. Include important choices, conclusions, or strategies determined during this conversation. Include the reasoning behind key decisions. Document any rejected options and why they were not pursued.

## ARTIFACTS

What artifacts, files, or resources were created, modified, or accessed during this conversation? For file modifications, list specific file paths and briefly describe the changes made to each. This section prevents silent loss of artifact information.

## NEXT STEPS

What specific tasks remain to be completed to achieve the session intent? What should you do next?

## USER CONSTRAINTS

Any explicit directives from the user about what not to modify, conditions to preserve, or restrictions to follow.

</instructions>

The user will message you with the full message history from which you'll extract context to create a replacement. Carefully read through it all and think deeply about what information is most important to your overall goal and should be saved:

With all of this in mind, please carefully read over the entire conversation history, and extract the most important and relevant context to replace it so that you can free up space in the conversation history.
Respond ONLY with the extracted context. Do not include any additional information, or text before or after the extracted context.
"""

    @staticmethod
    def _find_compact_cutoff(messages: list[dict], keep: int = 20) -> int:
        """Find cutoff at the nearest user message boundary before the keep window."""
        if len(messages) <= keep:
            return 0

        target = len(messages) - keep   # 下标语义与逻辑转换：target下标对应的消息是最早要保留的一条c

        # Search backward from target to find the first user message
        for i in range(target, -1, -1):
            if messages[i].get("role") == "user":
                return i        # i是要保留最早的一条消息

        print("warining: [_find_compact_cutoff] 没有找到倒数20条消息前的user消息")
        return target

    def _should_auto_compress(self) -> bool:
        """Check if auto-compression should trigger."""
        return self._latest_token_count >= self.config.session.max_context_tokens

    # ── Tool message truncation ──

    TRUNCATE_TOOL_CHARS: int = 1000
    """截断保留窗口中 tool 消息的最大字符数（≈250 tokens），超过此长度则截断并添加标记。"""

    @staticmethod
    def _truncate_tool_messages(messages: list[dict]) -> list[dict]:
        """截断保留窗口中过长的 tool 消息，返回新列表（浅拷贝）。"""
        result = []
        limit = AgentEngine.TRUNCATE_TOOL_CHARS
        for msg in messages:
            if msg.get("role") == "tool" and isinstance(msg.get("content"), str) and len(msg["content"]) > limit:
                original_len = len(msg["content"])
                estimated_tokens = original_len // 4
                truncated = msg["content"][:limit]
                truncated += (
                    f"\n...[truncated: 原始 {original_len} 字符 / "
                    f"~{estimated_tokens} tokens，已截断至 {limit} 字符]"
                )
                new_msg = dict(msg)
                new_msg["content"] = truncated
                print(f"[_truncate_tool_messages] debug print truncated tool_msg: {new_msg}")
                result.append(new_msg)
            else:
                result.append(msg)
        return result

    def _compress_messages(
        self, messages: list[dict], keep: int = 20
    ) -> tuple[list[dict], dict | None]:
        """Compress messages via summary model. Returns (new_message_list, usage_metadata)."""
        cutoff = self._find_compact_cutoff(messages, keep=keep)
        if cutoff <= 0:
            return messages, None

        to_keep = messages[cutoff:]

        # 截断保留窗口中过长的 tool 消息，控制保留窗口的 token 占用
        to_keep = self._truncate_tool_messages(to_keep)

        # Build input: full messages + compression instruction as last system msg
        compression_input = messages + [
            {"role": "user", "content": self.COMPRESSION_PROMPT}
        ]

        try:
            response = self.summary_model.invoke(compression_input)
            usage = getattr(response, "usage_metadata", None)
            summary_text = response.text.strip()

            # Debug output
            print(f"\n[_compress_messages] invoke直出的原始消息{response}"
                  f"\n[_compress_messages] usage提取{usage}"
                  f"\n[Compress Debug] Summary output ({len(summary_text)} chars):")
            print(summary_text)
            print("[/Compress Debug]\n")

            # Build new message list: system prompt + summary + kept messages
            system_prompt = messages[0]
            summary_msg = {
                "role": "user",
                "content": f"## Session Context\n\n{summary_text}",
            }
            result = [system_prompt, summary_msg, *to_keep]
            return result, usage

        except Exception as e:
            print(f"[Compress Error] {e}")
            return messages, None

    def force_compress(self, keep: int = 20) -> str:
        """Manually compress conversation context. Returns status message."""
        if len(self.messages) <= keep:
            self._latest_token_count = count_tokens_approximately(self.messages)
            return f"上下文较短无需压缩，当前约 {self._latest_token_count} tokens"

        new_messages, usage = self._compress_messages(self.messages, keep=keep)
        if new_messages is self.messages:
            return f"压缩未执行，当前约 {self._latest_token_count} tokens"

        self.messages = new_messages
        kept_count = len(new_messages) - 2  # minus system prompt and summary msg
        if usage:
            self._billing_usage["input_tokens"] += usage.get("input_tokens", 0)
            self._billing_usage["output_tokens"] += usage.get("output_tokens", 0)
            input_details = usage.get("input_token_details", {}) or {}
            self._billing_usage["cache_read"] += input_details.get("cache_read", 0)
            output_details = usage.get("output_token_details", {}) or {}
            self._billing_usage["reasoning"] += output_details.get("reasoning", 0)

        self._latest_token_count = count_tokens_approximately(self.messages)

        return (
            f"压缩完成，当前上下文约 {self._latest_token_count} tokens"
            f"（保留了最近 {kept_count} 条消息）"
        )

    # ── System prompt ──

    def _build_system_prompt(self) -> str:
        tool_lines = []
        for info in self.tool_registry.list_tools():
            tool_lines.append(f"  - {info['name']} [{info['safety_level']}]: {info['description']}")
        tool_descriptions = "\n".join(tool_lines)

        memory_text = self.memory_store.load_for_prompt()
        memory_block = ""
        if memory_text.strip():
            memory_block = f"## Long-term Memory\n\n{memory_text}\n"

        return BASE_SYSTEM_PROMPT.format(
            tool_descriptions=tool_descriptions,
            long_term_memory=memory_block,
        )

    # ── Sub-agent ──

    def run_sub_agent(self, task_prompt: str, context_summary: Optional[str] = None) -> str:
        import asyncio

        sub_prompt = (
            f"You are a sub-agent handling a delegated task.\n\n"
            f"## Context from main conversation\n{context_summary or '(no context provided)'}\n\n"
            f"## Your task\n{task_prompt}\n\n"
            f"Use the available tools to complete the task. Return your final answer clearly."
        )

        sub_model = init_chat_model(
            model=self.config.model.name,
            model_provider="openai",
            base_url=self.config.model.base_url,
            api_key=os.environ["DEEPSEEK_API_KEY"],
            temperature=0.3,
            streaming=False,
        )

        sub_agent = create_agent(
            model=sub_model,
            tools=self._safe_tools,
            system_prompt=sub_prompt,
            name="sub_agent",
        )

        try:
            loop = asyncio.new_event_loop()
            result = loop.run_until_complete(
                sub_agent.ainvoke({"messages": [{"role": "user", "content": task_prompt}]})
            )
            loop.close()
            # Extract final AI message content
            for m in reversed(result["messages"]):
                if isinstance(m, AIMessage) or (isinstance(m, dict) and m.get("role") == "assistant"):
                    content = m.get("content") if isinstance(m, dict) else m.content
                    if content:
                        return content
            return "No output from sub-agent"
        except Exception as e:
            return f"Sub-agent error: {e}"

    # ── Main processing ──

    async def process(self, user_input: str) -> None:
        """Process user input with streaming output to stdout."""
        if not user_input.strip():
            return

        # Sanitize output for Windows GBK console compatibility
        import sys
        _print_enc = getattr(sys.stdout, "encoding", None) or "utf-8"

        def _safe(text: str) -> str:
            try:
                text.encode(_print_enc, errors="strict")
                return text
            except UnicodeEncodeError:
                return text.encode(_print_enc, errors="replace").decode(_print_enc, errors="replace")

        from rich.console import Console
        from rich.panel import Panel
        from rich.markdown import Markdown

        _console = Console()
        _token_buffer = ""

        async for event in self._stream_process(user_input):
            if event["type"] == "token":
                if not _token_buffer:
                    # First token: print "🤖 Generating..." status line (same line, no newline)
                    sys.stdout.write("🤖 Generating...")
                    sys.stdout.flush()
                _token_buffer += _safe(event["content"])
            elif event["type"] == "tool_start":
                _console.print(f"\n[bold blue]> 🔧 {_safe(event['content'])}[/bold blue]")
            elif event["type"] == "tool_end":
                preview = _safe(str(event["content"]))[:200]
                _console.print(f"[dim]{preview}[/dim]")
            elif event["type"] == "error":
                _console.print(f"\n[bold red]> ❌ Error: {_safe(event['content'])}[/bold red]")
            elif event["type"] == "compress":
                _console.print(f"\n[bold yellow]> 🔄 Compress: {_safe(event['content'])}[/bold yellow]")

        # ── Overwrite the "🤖 Generating..." status line with the final Panel ──
        if _token_buffer.strip():
            # Carriage return to line start + spaces to clear + carriage return again
            sys.stdout.write("\r" + " " * 30 + "\r")
            sys.stdout.flush()

            try:
                md = Markdown(_token_buffer.strip())
            except Exception:
                md = _token_buffer.strip()
            _console.print(Panel(md, title="🤖 Assistant", border_style="blue"))

    async def stream_process(self, user_input: str) -> AsyncIterator[dict]:
        """Stream events for UI consumption."""
        if not user_input.strip():
            return
        async for event in self._stream_process(user_input):
            yield event
        # auto_save 已移除，仅在 /exit 时保存

    async def _stream_process(self, user_input: str) -> AsyncIterator[dict]:
        """Core async streaming. Passes full message history each turn."""
        known_count = len(self.messages)
        input_message = {"role": "user", "content": user_input}
        last_state = None

        retries = 2
        for attempt in range(retries + 1):
            try:
                async for state in self.agent.astream(
                    {"messages": self.messages[0:] + [input_message]},
                    {},
                    stream_mode="values",
                ):
                    last_state = state
                    msgs = state["messages"]

                    # Only process truly new messages (past our known history)
                    if len(msgs) <= known_count + 1:
                        continue
                    last = msgs[-1]
                    role = last.get("role") if isinstance(last, dict) else getattr(last, "type", "")

                    if role == "assistant" or isinstance(last, AIMessage):
# Track token usage
                        meta = getattr(last, "usage_metadata", None) or {}
                        print(meta)
                        # total_tokens: NOT accumulated — used for context window display
                        current_total = meta.get("total_tokens", 0)
                        if current_total:
                            self._latest_token_count = current_total
                        # billing_usage: accumulated for cost tracking
                        self._billing_usage["input_tokens"] += meta.get("input_tokens", 0)
                        self._billing_usage["output_tokens"] += meta.get("output_tokens", 0)
                        input_details = meta.get("input_token_details", {}) or {}
                        self._billing_usage["cache_read"] += input_details.get("cache_read", 0)
                        output_details = meta.get("output_token_details", {}) or {}
                        self._billing_usage["reasoning"] += output_details.get("reasoning", 0)
                        content = last.get("content") if isinstance(last, dict) else last.content
                        tool_calls = last.get("tool_calls") if isinstance(last, dict) else (
                            last.tool_calls if hasattr(last, "tool_calls") else []
                        )
                        if tool_calls:
                            for tc in tool_calls:
                                tc_name = tc.get("name") if isinstance(tc, dict) else tc.name
                                tc_args = tc.get("args") if isinstance(tc, dict) else tc.args
                                yield {"type": "tool_start", "content": f"{tc_name}({tc_args})"}
                        if content:
                            yield {"type": "token", "content": content}

                    elif role == "tool" or isinstance(last, ToolMessage):
                        content = last.get("content") if isinstance(last, dict) else last.content
                        yield {"type": "tool_end", "content": str(content)[:500]}

                # Sync state from agent output
                if last_state is not None:
                    self.messages = [self._msg_to_dict(m) for m in last_state["messages"]]

                # Auto-compress if token threshold exceeded
                if self._should_auto_compress():
                    new_messages, usage = self._compress_messages(self.messages)
                    if new_messages is not self.messages:
                        self.messages = new_messages
                        if usage:
                            self._billing_usage["input_tokens"] += usage.get("input_tokens", 0)
                            self._billing_usage["output_tokens"] += usage.get("output_tokens", 0)
                            input_details = usage.get("input_token_details", {}) or {}
                            self._billing_usage["cache_read"] += input_details.get("cache_read", 0)
                            output_details = usage.get("output_token_details", {}) or {}
                            self._billing_usage["reasoning"] += output_details.get("reasoning", 0)
                        self._latest_token_count = count_tokens_approximately(self.messages)
                        yield {"type": "compress", "content": f"上下文自动压缩完成，当前约 {self._latest_token_count} tokens"}

                break

            except Exception as e:
                if attempt < retries:
                    continue
                yield {"type": "error", "content": f"LLM request failed: {e}"}
                self.messages = list(self.messages)
                self.messages.append(input_message)
                self.messages.append({"role": "assistant", "content": f"Error: {e}"})

    # ── Session management ──

    async def save_session(self):
        if len(self.messages) > 1:
            self.current_session_id = await self.session_store.save(self.messages)

    async def load_session(self, session_id: str):
        self.messages = await self.session_store.load(session_id)
        self.current_session_id = session_id

    def clear_messages(self):
        self.messages = [{"role": "system", "content": self._build_system_prompt()}]
        self._summarized = False
        self._billing_usage = {k: 0 for k in self._billing_usage}
        self._latest_token_count = 0

    def get_model_info(self) -> dict:
        return {
            "provider": "openai",
            "name": self.config.model.name,
            "base_url": self.config.model.base_url,
            "context_window": 256000,
            "supports_tool_calling": True,
            "supports_streaming": True,
        }
