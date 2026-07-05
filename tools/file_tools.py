from __future__ import annotations

import os
import stat
import time
from pathlib import Path
from typing import Any, Callable, Optional

from safety.levels import SafetyLevel, SafetyMode
from safety.controller import SafetyController
from tools.registry import ToolRegistry


def register_all(registry: ToolRegistry):
    """Register all file tools."""
    registry.register_tool(read_file, safety_level=SafetyLevel.L0)
    registry.register_tool(write_file, safety_level=SafetyLevel.L1)
    registry.register_tool(edit_file, safety_level=SafetyLevel.L1)
    registry.register_tool(glob_files, safety_level=SafetyLevel.L0)
    registry.register_tool(grep_files, safety_level=SafetyLevel.L0)
    registry.register_tool(list_dir, safety_level=SafetyLevel.L0)
    registry.register_tool(file_info, safety_level=SafetyLevel.L0)
    registry.register_tool(mkdir, safety_level=SafetyLevel.L1)
    registry.register_tool(delete_file, safety_level=SafetyLevel.L3)
    registry.register_tool(rename, safety_level=SafetyLevel.L2)
    registry.register_tool(file_summary, safety_level=SafetyLevel.L0)


# ── Helpers ──

def _detect_encoding(path: str) -> str:
    """Detect file encoding. Falls back to utf-8."""
    try:
        import chardet
        with open(path, "rb") as f:
            raw = f.read(4096)
        result = chardet.detect(raw)
        return result.get("encoding", "utf-8") or "utf-8"
    except ImportError:
        return "utf-8"


def _is_binary(path: str) -> bool:
    """Check if file is binary by reading the first 8KB."""
    try:
        with open(path, "rb") as f:
            chunk = f.read(8192)
        return b"\0" in chunk
    except Exception:
        return False


# ── Tools ──

def read_file(path: str, offset: int = 0, limit: Optional[int] = None, force: bool = False) -> str:
    """Read file contents with line-level offset/limit support.
    offset=N:     start at line N (1-based; 0 or 1 = first line).
    limit=M:      read at most M lines (None = read to end).
    force=True:   bypass the 50KB soft limit when you need to read more.
    For .py/.js/.ts/.md files, use file_summary() first for an overview."""
    if not os.path.isfile(path):
        return f"Error: file not found: {path}"

    total_size = os.path.getsize(path)

    # ── Scan: build line byte-position index for exact estimation ──
    line_positions: list[tuple[int, int]] = []  # (start_byte, end_byte) per line
    with open(path, "rb") as f:
        while True:
            start = f.tell()
            line = f.readline()
            if not line:
                break
            line_positions.append((start, f.tell()))

    total_lines = len(line_positions)
    if total_lines == 0:
        return f"--- {path} (empty file) ---\n"

    # ── Resolve line range (1-based offset) ──
    start_idx = max(0, (offset or 1) - 1)
    if start_idx >= total_lines:
        return f"Error: offset {offset} exceeds line count ({total_lines})"

    if limit is not None:
        if limit <= 0:
            return f"--- {path} (no lines read) ---\n"
        end_idx = min(total_lines, start_idx + limit)
    else:
        end_idx = total_lines

    # ── Exact byte range for the selected lines ──
    byte_start = line_positions[start_idx][0]
    byte_end = line_positions[end_idx - 1][1]
    target_bytes = byte_end - byte_start

    # Build descriptive message
    read_desc = f"Reading ~{target_bytes / 1024:.0f}KB (offset={offset}, limit={limit})"

    # Level 2: >50KB, force=True required to proceed
    if target_bytes > 50 * 1024 and not force:
        return (
            f"[APPROVAL_REQUIRED] {read_desc} (~{target_bytes // 4000}K tokens).\n"
            f"File exceeds 50KB. Add force=True to read anyway, "
            f"use smaller offset/limit to read a portion,"
            f"or use file_summary() for MarkDown/Code file to locate the target lines first."
        )

    # Level 3: >200KB, 即使有 force=True 也要用户确认（基于实际读取量）
    if target_bytes > 200 * 1024:
        if _safety_controller:
            allowed = _safety_controller.confirm(
                "read_file",
                {"path": path, "target_bytes": target_bytes, "offset": offset, "limit": limit},
            )
            if not allowed:
                return "[CANCELLED] User declined to read a large file."

    # Level 1: ≤50KB or force=True or user confirmed, direct read
    if _is_binary(path):
        return f"[Binary file] {path} ({total_size} bytes)"

    encoding = _detect_encoding(path)

    # Read exact byte range → decode
    with open(path, "rb") as f:
        f.seek(byte_start)
        raw = f.read(target_bytes)

    text = raw.decode(encoding, errors="replace")
    if text and not text.endswith("\n"):
        text += "\n"

    header = f"--- {path} (lines {start_idx + 1}-{end_idx} of {total_lines}) ---\n"
    return header + text


def write_file(path: str, content: str, append: bool = False) -> str:
    """Write content to a file. Creates parent directories automatically.
    Set append=True to append instead of overwrite."""
    path_obj = Path(path)
    path_obj.parent.mkdir(parents=True, exist_ok=True)

    mode = "a" if append else "w"
    with open(path, mode, encoding="utf-8") as f:
        f.write(content)

    size = path_obj.stat().st_size
    return f"Written {size} bytes to {path}"


def edit_file(path: str, old_string: str, new_string: str) -> str:
    """Replace exactly one occurrence of old_string with new_string in a file.
    Fails if old_string is not found or found more than once."""
    if not os.path.isfile(path):
        return f"Error: file not found: {path}"

    with open(path, "r", encoding="utf-8") as f:
        content = f.read()

    count = content.count(old_string)
    if count == 0:
        return f"Error: string not found in {path}"
    if count > 1:
        return f"Error: string found {count} times in {path}. Use a more specific match."

    new_content = content.replace(old_string, new_string, 1)
    with open(path, "w", encoding="utf-8") as f:
        f.write(new_content)

    # Find line number of change
    before_line = content[: content.index(old_string)].count("\n") + 1
    lines_changed = old_string.count("\n") + 1
    return f"Replaced 1 occurrence at line {before_line} ({lines_changed} line(s)) in {path}"


def glob_files(pattern: str, path: str = ".") -> list[str]:
    """Search for files matching a glob pattern (e.g. **/*.py)."""
    matches = list(Path(path).rglob(pattern))
    return sorted(str(m) for m in matches if m.is_file())


def grep_files(pattern: str, search_dir: str = ".", glob: str = "*", context: int = 0) -> str:
    """Search file contents with a regex pattern. Returns file:line:match format.

    Workflow: grep_files() to locate → read_file(offset=N, limit=M)

    Search guidelines:
      - Use a specific pattern — avoid overly broad patterns like "." or "\\w+"
      - Use `glob` to restrict file types (e.g. glob="*.py", glob="*.{ts,tsx}")
      - Use `search_dir` to restrict to a subdirectory (e.g. search_dir="src/")
      - `context=N` adds N lines before/after each match — output multiplies by ~(2N+1)×
      - If the pattern is too broad, you will receive [SCOPE_TOO_BROAD] with a file map
        explaining which files matched and how many; narrow the scope and retry

    Args:
        pattern: Regex pattern to search for.
        search_dir: Root directory for search. Narrow to subdirectory for efficiency.
        glob: File glob pattern to filter files by name. Pass a specific filename (e.g. glob="session_store.py")
        context: Lines of surrounding context per match (0 = match line only).
    """
    import re

    MAX_RESULTS = 200
    MAX_BYTES = 32768

    # ── Phase 1: Lightweight scan — count matches per file, estimate output size ──
    file_hits: list[dict] = []  # {rel_path, match_count, estimated_bytes, file_path}
    total_matches = 0
    total_bytes_est = 0
    overflow = False

    for file_path in sorted(Path(search_dir).rglob(glob)):
        if not file_path.is_file():
            continue
        try:
            with open(file_path, "r", encoding="utf-8", errors="replace") as f:
                lines = f.readlines()
        except Exception:
            continue

        file_match_count = 0
        total_line_len = 0
        for line in lines:
            total_line_len += len(line.encode("utf-8"))
            if re.search(pattern, line):
                file_match_count += 1

        if file_match_count == 0:
            continue

        # Estimate output bytes for this file
        avg_line_bytes = total_line_len / len(lines) if lines else 80
        if context > 0:
            file_est_bytes = int(avg_line_bytes * file_match_count * (2 * context + 1))
        else:
            file_est_bytes = int(avg_line_bytes * file_match_count)

        rel_path = os.path.relpath(str(file_path), search_dir).replace("\\", "/")
        file_hits.append({
            "rel_path": rel_path,
            "match_count": file_match_count,
            "estimated_bytes": file_est_bytes,
            "file_path": str(file_path),
        })

        total_matches += file_match_count
        total_bytes_est += file_est_bytes

        # Stop scanning — bytes exceeded: output would harm context, go to file map
        # Matches-only exceeded: let Phase 2b handle with its own truncation
        if total_bytes_est > MAX_BYTES:
            overflow = True
            break
        if total_matches > MAX_RESULTS:
            # Performance: stop scanning, Phase 2b will truncate at MAX_RESULTS
            break

    if not file_hits:
        return f"No matches found for: {pattern}"

    # ── Phase 2a: Overflow — return file hit map ──
    if overflow:
        file_hits.sort(key=lambda x: x["match_count"], reverse=True)
        show_count = min(10, len(file_hits))

        lines = [
            f"[SCOPE_TOO_BROAD] Pattern \"{pattern}\" matched in {len(file_hits)} files "
            f"({total_matches} matches, ~{total_bytes_est} bytes / "
            f"~{total_bytes_est // 4000}K tokens estimated).\n",
            "Matched files (sorted by match count):\n",
        ]
        for h in file_hits[:show_count]:
            kb_display = f"{h['estimated_bytes'] // 1024}.{h['estimated_bytes'] % 1024 // 103}KB"
            lines.append(
                f"  {h['rel_path']:<45s} {h['match_count']:>4d} matches, ~{kb_display}"
            )
        if len(file_hits) > show_count:
            lines.append(f"  ... ({len(file_hits) - show_count} more files)")

        lines.extend([
            "",
            "Narrow your search and retry:",
            "  • Use a more specific pattern",
            "  • Restrict search_dir to a subdirectory (e.g. search_dir=\"src/\")",
            "  • Restrict file types (e.g. glob=\"*.py\")",
            "  • Or use read_file() to read a specific file directly",
        ])
        return "\n".join(lines)

    # ── Phase 2b: Within limits — build full output ──
    result_lines: list[str] = []
    matches_found = 0

    for h in file_hits:
        fp = h["file_path"]
        try:
            with open(fp, "r", encoding="utf-8", errors="replace") as f:
                lines = f.readlines()
        except Exception:
            continue

        for i, line in enumerate(lines):
            if re.search(pattern, line):
                if matches_found >= MAX_RESULTS:
                    result_lines.append(f"... (truncated at {MAX_RESULTS} matches)")
                    return "\n".join(result_lines)

                if context > 0:
                    start = max(0, i - context)
                    end = min(len(lines), i + context + 1)
                    for ci in range(start, end):
                        prefix = ">" if ci == i else " "
                        result_lines.append(f"{prefix} {fp}:{ci + 1}:{lines[ci].rstrip()}")
                    result_lines.append("---")
                else:
                    result_lines.append(f"{fp}:{i + 1}:{line.rstrip()}")
                matches_found += 1

    return "\n".join(result_lines)


def list_dir(path: str = ".", depth: int = 2) -> str:
    """List directory contents as a tree. Max depth controls recursion."""
    root = Path(path)
    if not root.is_dir():
        return f"Error: directory not found: {path}"

    exclude = {".git", "__pycache__", ".idea", ".DS_Store", "node_modules", ".venv", ".egg-info"}
    lines: list[str] = [f"{root.name}/"]

    def _walk(dir_path: Path, prefix: str, remaining: int):
        if remaining <= 0:
            return
        entries = sorted(
            [e for e in dir_path.iterdir() if e.name not in exclude],
            key=lambda e: (not e.is_dir(), e.name.lower()),
        )
        for i, entry in enumerate(entries):
            is_last = i == len(entries) - 1
            connector = "└── " if is_last else "├── "
            lines.append(prefix + connector + entry.name)
            if entry.is_dir():
                extension = "    " if is_last else "│   "
                _walk(entry, prefix + extension, remaining - 1)

    _walk(root, "", depth)
    return "\n".join(lines)


def file_info(path: str) -> str:
    """Get metadata for a file or directory."""
    if not os.path.exists(path):
        return f"Error: not found: {path}"

    st = os.stat(path)
    size = st.st_size
    mtime = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(st.st_mtime))
    kind = "directory" if os.path.isdir(path) else "file"
    perms = stat.filemode(st.st_mode)

    return (
        f"Path: {os.path.abspath(path)}\n"
        f"Type: {kind}\n"
        f"Size: {size} bytes\n"
        f"Modified: {mtime}\n"
        f"Permissions: {perms}"
    )


def mkdir(path: str) -> str:
    """Create a directory (recursively if needed)."""
    Path(path).mkdir(parents=True, exist_ok=True)
    return f"Created directory: {path}"


def delete_file(path: str, recursive: bool = False) -> str:
    """Delete a file or directory. Set recursive=True to delete non-empty directories.
    Safety: cannot delete the project root directory."""
    abs_path = os.path.abspath(path)
    if not os.path.exists(abs_path):
        return f"Error: not found: {path}"

    # Safety: prevent deleting project root
    root_candidates = [os.path.abspath("."), os.path.abspath(os.path.dirname(os.path.abspath(".")))]
    if abs_path in root_candidates or abs_path == os.path.abspath(os.sep):
        return "Error: cannot delete project root or system root"

    try:
        if os.path.isfile(abs_path) or os.path.islink(abs_path):
            os.remove(abs_path)
            return f"Deleted file: {path}"
        elif os.path.isdir(abs_path):
            if not recursive:
                return f"Error: '{path}' is a directory. Use recursive=True to delete directories."
            import shutil
            shutil.rmtree(abs_path)
            return f"Deleted directory: {path}"
        return f"Error: unknown file type: {path}"
    except Exception as e:
        return f"Error deleting {path}: {e}"


def rename(src: str, dst: str) -> str:
    """Move/rename a file or directory. Creates parent directories for dst automatically.
    Safety: cannot move the project root directory."""
    import shutil

    src_abs = os.path.abspath(src)
    dst_abs = os.path.abspath(dst)

    if not os.path.exists(src_abs):
        return f"Error: source not found: {src}"

    # Safety: prevent moving project root
    root_candidates = [os.path.abspath("."), os.path.abspath(os.path.dirname(os.path.abspath(".")))]
    if src_abs in root_candidates or src_abs == os.path.abspath(os.sep):
        return "Error: cannot move project root or system root"

    try:
        # Create parent directory of dst
        os.makedirs(os.path.dirname(dst_abs), exist_ok=True)
        shutil.move(src_abs, dst_abs)
        return f"Moved: {src} → {dst}"
    except Exception as e:
        return f"Error moving {src} to {dst}: {e}"


# Injection point for choice dialog (set by engine during init)
_choice_callback: Optional[Callable[[str, list[tuple[str, str]]], str]] = None
_safety_mode: Optional[SafetyMode] = None  # Set by init_choice_callback; for auto-pick in choice dialog
_safety_controller: Optional[SafetyController] = None  # Set by init_safety_controller; for 200KB user confirm


def init_choice_callback(
    callback: Optional[Callable[[str, list[tuple[str, str]]], str]],
    safety_mode: Any = None,
):
    """Set the choice dialog callback and safety mode (injected by engine during initialization)."""
    global _choice_callback, _safety_mode
    _choice_callback = callback
    _safety_mode = safety_mode


def init_safety_controller(controller: Optional[SafetyController]):
    """Set the safety controller for large file read confirmation (injected by engine)."""
    global _safety_controller
    _safety_controller = controller


def _is_markdown(path: str) -> bool:
    return path.endswith(".md")


def _is_code(path: str) -> bool:
    return path.endswith((".py", ".js", ".ts", ".rs", ".go", ".java", ".c", ".cpp"))


def _summary_size(text: str) -> int:
    return len(text.encode("utf-8"))


def file_summary(path: str, mode: str = "auto") -> str:
    """Get structural overview of code and Markdown files. For plain text files use read_file instead.
    mode="auto" (default, recommended for first call): returns a compressed summary of classes, functions, headings.
    mode="full": returns the complete structure with more detail.
    Workflow for code/markdown: file_summary() → grep_files() → read_file(offset=N, limit=M)."""
    if not os.path.isfile(path):
        return f"Error: file not found: {path}"

    raw_size = os.path.getsize(path)

    # ── Generate all compression levels ──
    is_md = _is_markdown(path)
    is_code = _is_code(path)

    if is_md:
        first = _summarize_markdown(path, mode="first")
        compact = _summarize_markdown(path, mode="compact")
        ultra = _summarize_markdown(path, mode="ultra")
    elif is_code:
        first = _summarize_python(path, compact=False) if path.endswith(".py") else _summarize_generic(path, compact=False)
        compact = _summarize_python(path, compact=True) if path.endswith(".py") else _summarize_generic(path, compact=True)
        ultra = None
    else:
        first = _summarize_generic(path, compact=False)
        compact = _summarize_generic(path, compact=True)
        ultra = None

    # ── mode="full": return first level directly ──
    if mode == "full":
        return f"[mode:full] Size: {raw_size} bytes\n{first}"

    # ── mode="auto": multi-round compression ──
    first_size = _summary_size(first)
    compact_size = _summary_size(compact) if compact else 0
    ultra_size = _summary_size(ultra) if ultra else 0

    # Thresholds
    MD_THRESHOLD = 8 * 1024  # 8KB
    CODE_FIRST_THRESHOLD = 4 * 1024  # 4KB
    CODE_COMPACT_THRESHOLD = 12 * 1024  # 12KB

    if is_md:
        # Round 1: first < 8KB
        if first_size < MD_THRESHOLD:
            return f"[mode:full] Size: {raw_size} bytes\n{first}"
        # Round 2: compact (h1/h2/h3) < 8KB
        if compact_size < MD_THRESHOLD:
            return f"[mode:compact] Size: {raw_size} bytes\n{compact}"
        # Round 3: ultra (h1/h2) < 8KB
        if ultra_size < MD_THRESHOLD:
            return f"[mode:ultra] Size: {raw_size} bytes\n{ultra}"
        # Final: all exceed → choice dialog
        options = [
            ("full", f"Full version ({first_size // 1024}KB)"),
            ("compact", f"Compact version ({compact_size // 1024}KB)"),
            ("ultra", f"Ultra version ({ultra_size // 1024}KB)"),
        ]
        choice = _ask_user_choice(f"'{path}' summary exceeds 8KB compression limit", options)
        if choice == "full":
            return f"[mode:full] Size: {raw_size} bytes\n{first}"
        elif choice == "compact":
            return f"[mode:compact] Size: {raw_size} bytes\n{compact}"
        elif choice == "ultra":
            return f"[mode:ultra] Size: {raw_size} bytes\n{ultra}"
        else:
            return "[CANCELLED] Summary cancelled by user."

    else:
        # Code / other files
        if first_size < CODE_FIRST_THRESHOLD:
            return f"[mode:full] Size: {raw_size} bytes\n{first}"
        if compact_size < CODE_COMPACT_THRESHOLD:
            return f"[mode:compact] Size: {raw_size} bytes\n{compact}"
        # Final: both exceed → choice dialog
        options = [
            ("full", f"Full version ({first_size // 1024}KB)"),
            ("compact", f"Compact version ({compact_size // 1024}KB)"),
        ]
        choice = _ask_user_choice(f"'{path}' summary exceeds compression limit", options)
        if choice == "full":
            return f"[mode:full] Size: {raw_size} bytes\n{first}"
        elif choice == "compact":
            return f"[mode:compact] Size: {raw_size} bytes\n{compact}"
        else:
            return "[CANCELLED] Summary cancelled by user."


def _ask_user_choice(title: str, options: list[tuple[str, str]]) -> str:
    """Ask the user to choose among options. In 全通过/高效模式, auto-pick most compressed version."""
    # 全通过/高效模式: auto-pick the most compressed option, user is not involved
    if _safety_mode in (SafetyMode.ALLOW_ALL, SafetyMode.EFFICIENT):
        return options[-1][0] if options else ""
    # 默认模式/安全模式: show choice dialog
    if _choice_callback:
        return _choice_callback(title, options)
    # Fallback: simple stdin prompt
    print(f"\n[!] {title}")
    for i, (key, label) in enumerate(options, 1):
        print(f"  [{i}] {label}")
    print("  [0] Cancel")
    while True:
        try:
            choice = input("  Your choice: ").strip()
            idx = int(choice)
            if idx == 0:
                return ""
            if 1 <= idx <= len(options):
                return options[idx - 1][0]
            print(f"  Invalid choice. Enter 1-{len(options)} or 0.")
        except (ValueError, TypeError):
            print("  Please enter a number.")



def _summarize_python(path: str, compact: bool = False) -> str:
    """Extract structural summary from a Python file using AST.
    compact=True: omits docstrings and private methods for brevity."""
    import ast

    with open(path, "r", encoding="utf-8") as f:
        source = f.read()

    try:
        tree = ast.parse(source)
    except SyntaxError as e:
        return f"Error parsing {path}: {e}"

    lines: list[str] = []
    size = len(source)

    # Module-level docstring
    if ast.get_docstring(tree):
        doc = ast.get_docstring(tree).split("\n")[0]
        lines.append(f"""Module: {doc}""")

    # Count top-level nodes
    classes: list[ast.ClassDef] = []
    functions: list[ast.FunctionDef | ast.AsyncFunctionDef] = []
    for node in ast.iter_child_nodes(tree):
        if isinstance(node, ast.ClassDef):
            classes.append(node)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            functions.append(node)

    lines.append(f"Size: {len(source.splitlines())} lines, {size} bytes")
    lines.append("")

    if functions:
        if compact:
            public = [f for f in functions if not f.name.startswith("_")]
            private = [f for f in functions if f.name.startswith("_")]
            pub_str = ", ".join(f.name for f in public[:10])
            if len(public) > 10:
                pub_str += f", ... ({len(public)} total)"
            parts = [f"Functions ({len(functions)}):"]
            parts.append(f"  Public: {pub_str}")
            if private:
                parts.append(f"  Private: {len(private)} private")
            lines.extend(parts)
        else:
            lines.append(f"Functions ({len(functions)}):")
            lines.append(f"  {'Name':30s} {'Line':6s}  Doc")
            lines.append(f"  {'-'*30} {'-'*6}  ---")
            for fn in functions:
                name = fn.name + (" (async)" if isinstance(fn, ast.AsyncFunctionDef) else "")
                doc = ast.get_docstring(fn) or ""
                doc_first = doc.split("\n")[0] if doc else ""
                lines.append(f"  {name:30s} {fn.lineno:<6d}  {doc_first}")
        lines.append("")

    if classes:
        for cls in classes:
            doc = ast.get_docstring(cls) or ""
            doc_first = doc.split("\n")[0] if doc else ""
            methods = [n for n in ast.iter_child_nodes(cls) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
            lines.append(f"Class: {cls.name} ({len(methods)} methods)")
            if doc_first:
                lines.append(f"  Doc: {doc_first}")
            if compact:
                m_names = ", ".join(m.name for m in methods[:15])
                if len(methods) > 15:
                    m_names += f", ... ({len(methods)} total)"
                lines.append(f"  Methods: {m_names}")
            else:
                for m in methods:
                    m_doc = ast.get_docstring(m) or ""
                    m_doc_first = m_doc.split("\n")[0] if m_doc else ""
                    m_name = m.name + (" (async)" if isinstance(m, ast.AsyncFunctionDef) else "")
                    lines.append(f"    - {m_name} (line {m.lineno})")
                    if m_doc_first:
                        lines.append(f"      {m_doc_first}")
            lines.append("")

    if not classes and not functions:
        lines = [f"No classes or functions found in {path}"]

    return "\n".join(lines).strip()


def _summarize_markdown(path: str, mode: str = "first") -> str:
    """Extract structural summary from a Markdown file.
    mode="compact": h1/h2/h3 only, no stats. mode="ultra": h1/h2 only."""
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        lines = f.readlines()

    total = len(lines)
    size = os.path.getsize(path)
    toc: list[tuple[int, str, str]] = []   # (level, heading, line_num)
    link_count = 0
    code_blocks = 0
    code_langs: set[str] = set()
    in_code = False

    for i, line in enumerate(lines, 1):
        stripped = line.rstrip()
        # Headings
        if stripped.startswith("#"):
            level = len(stripped) - len(stripped.lstrip("#"))
            if 1 <= level <= 6:
                heading = stripped.lstrip("#").strip()
                toc.append((level, heading, i))
        # Code blocks
        if stripped.startswith("```"):
            if in_code:
                code_blocks += 1
                in_code = False
            else:
                in_code = True
                lang = stripped[3:].strip()
                if lang:
                    code_langs.add(lang)
        if not in_code:
            link_count += stripped.count("[")  # rough link count

    # Build output
    if mode == "first":
        result: list[str] = [
            f"Size: {total} lines, {size} bytes",
            f"Code blocks: {code_blocks}" + (f" ({', '.join(sorted(code_langs))})" if code_langs else ""),
            f"Links: ~{link_count}",
            "",
        ]
    else:
        result: list[str] = [
            f"Size: {total} lines, {size} bytes",
            "",
        ]

    if toc:
        max_level = 3 if mode == "compact" else (2 if mode == "ultra" else 6)
        filtered = [(l, h, n) for l, h, n in toc if l <= max_level]
        result.append(f"Headings ({len(filtered)}):")
        for level, heading, ln in filtered:
            indent = "  " * (level - 1)
            result.append(f"{indent}- {'#' * level} {heading} (line {ln})")
    else:
        result.append("(no headings found)")

    return "\n".join(result)


def _summarize_generic(path: str, compact: bool = False) -> str:
    """Basic structural summary for non-Python files using heuristics.
    compact=True: fewer entries, no line numbers."""
    ext = os.path.splitext(path)[1]
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        lines = f.readlines()

    total_lines = len(lines)
    size = os.path.getsize(path)

    # Pattern-based extraction
    patterns = {
        ".js":  (r"^\s*(?:export\s+)?(?:async\s+)?function\s+(\w+)", r"^\s*class\s+(\w+)"),
        ".ts":  (r"^\s*(?:export\s+)?(?:async\s+)?function\s+(\w+)", r"^\s*(?:export\s+)?(?:abstract\s+)?class\s+(\w+)"),
        ".rs":  (r"^\s*fn\s+(\w+)", r"^\s*(?:pub\s+)?(?:struct|trait|impl|enum)\s+(\w+)"),
        ".go":  (r"^\s*func\s+(?:\(\w+\s+\*?\w+\)\s+)?(\w+)", r"^\s*type\s+(\w+)\s+(?:struct|interface)"),
        ".java":(r"^\s*(?:public|private|protected|static)?\s*\w+\s+(\w+)\s*\(", r"^\s*(?:public|private)?\s*(?:abstract|final)?\s*class\s+(\w+)"),
        ".c":   (r"^\s*\w+\s+(\w+)\s*\(", r"^\s*struct\s+(\w+)"),
        ".cpp": (r"^\s*\w+\s+(\w+)\s*\(", r"^\s*class\s+(\w+)"),
    }

    funcs = []
    class_like = []
    if ext in patterns:
        import re
        func_pat, class_pat = patterns[ext]
        for i, line in enumerate(lines, 1):
            f_match = re.search(func_pat, line)
            if f_match:
                funcs.append((f_match.group(1), i))
            c_match = re.search(class_pat, line)
            if c_match:
                class_like.append((c_match.group(1), i))

    parts = [f"Size: {total_lines} lines, {size} bytes"]
    if class_like:
        parts.append(f"\nTypes/Classes ({len(class_like)}):")
        for name, line in class_like:
            parts.append(f"  - {name}" + (f" (line {line})" if not compact else ""))
    if funcs:
        limit = 10 if compact else 30
        parts.append(f"\nFunctions ({len(funcs)}):")
        for name, line in funcs[:limit]:
            parts.append(f"  - {name}" + (f" (line {line})" if not compact else ""))
        if len(funcs) > limit:
            parts.append(f"  ... and {len(funcs) - limit} more")
    if not class_like and not funcs:
        parts.append(f"\n(no recognizable functions or types found)")

    return "\n".join(parts)
