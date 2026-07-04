from __future__ import annotations

from safety.levels import SafetyLevel
from tools.registry import ToolRegistry


def register_all(registry: ToolRegistry):
    """Register all git tools."""
    registry.register_tool(git_status, safety_level=SafetyLevel.L0)
    registry.register_tool(git_diff, safety_level=SafetyLevel.L0)
    registry.register_tool(git_log, safety_level=SafetyLevel.L0)
    registry.register_tool(git_commit, safety_level=SafetyLevel.L3)
    registry.register_tool(git_push, safety_level=SafetyLevel.L3)


def _git(*args: str) -> dict:
    """Run a git command via subprocess."""
    import subprocess
    try:
        result = subprocess.run(
            ["git", *args],
            capture_output=True,
            text=True,
            timeout=30,
        )
        return {"stdout": result.stdout, "stderr": result.stderr, "exit_code": result.returncode}
    except FileNotFoundError:
        return {"stdout": "", "stderr": "git not found", "exit_code": -1}
    except subprocess.TimeoutExpired:
        return {"stdout": "", "stderr": "git command timed out", "exit_code": -1}


def git_status() -> str:
    """Show working tree status (git status)."""
    r = _git("status")
    if r["exit_code"] != 0:
        return f"Error: {r['stderr']}"
    return r["stdout"].strip()


def git_diff(staged: bool = False, paths: str = "") -> str:
    """Show diff of unstaged or staged changes.

    If the diff is too large, returns a file breakdown with
    [DIFF_TOO_LARGE] — use paths="file.py" for targeted diffs.

    Workflow:
      git_diff() → if too large → git_status() for overview
      → git_diff(paths="specific_file.py") for targeted diff

    Args:
        staged: If True, show staged changes (git diff --staged).
        paths:  Space-separated file/directory paths to limit the diff.
                E.g. paths="src/main.py", paths="src/ tests/",
                paths="file1.py file2.py".
    """
    import re as _re

    MAX_DIFF_LINES = 500
    MAX_DIFF_CHARS = 30000

    # ── Phase 1: Lightweight stat to estimate size ──
    stat_args = ["diff", "--stat"]
    if staged:
        stat_args.append("--staged")
    if paths:
        stat_args.append("--")
        stat_args.extend(paths.split())

    stat_r = _git(*stat_args)
    if stat_r["exit_code"] != 0:
        return f"Error: {stat_r['stderr']}"

    stat_output = stat_r["stdout"].strip()
    if not stat_output:
        return "(no changes)"

    # Parse stat output into per-file entries
    stat_lines = stat_output.split("\n")
    file_entries: list[tuple[str, int]] = []  # (file_path, line_count)
    total_lines_changed = 0
    has_summary = False

    for line in stat_lines:
        # Summary line: "X files changed, Y insertions(+), Z deletions(-)"
        if "files changed" in line:
            has_summary = True
            ins_m = _re.search(r"(\d+) insertion", line)
            del_m = _re.search(r"(\d+) deletion", line)
            added = int(ins_m.group(1)) if ins_m else 0
            deleted = int(del_m.group(1)) if del_m else 0
            total_lines_changed = added + deleted
            continue

        # File line:  "src/file.py | 34 ++++++++++++++++++++++++++++++++"
        if "|" in line:
            parts = line.split("|")
            fp = parts[0].strip()
            cnt_str = parts[1].strip().split()[0]
            try:
                lc = int(cnt_str)
                file_entries.append((fp, lc))
            except ValueError:
                pass

    # If no summary line (unusual), sum from file entries
    if not has_summary:
        total_lines_changed = sum(lc for _, lc in file_entries)

    # Estimate full diff output size: headers + hunk headers + content lines
    estimated_chars = total_lines_changed * 80

    # ── Phase 2a: Within limits — return full diff ──
    if total_lines_changed <= MAX_DIFF_LINES and estimated_chars <= MAX_DIFF_CHARS:
        diff_args = ["diff"]
        if staged:
            diff_args.append("--staged")
        if paths:
            diff_args.append("--")
            diff_args.extend(paths.split())
        r = _git(*diff_args)
        if r["exit_code"] != 0:
            return f"Error: {r['stderr']}"
        result = r["stdout"].strip()
        return result if result else "(no changes)"

    # ── Phase 2b: Too large — return file map ──
    file_entries.sort(key=lambda x: x[1], reverse=True)
    show_count = min(10, len(file_entries))

    suffix = f" (filtered by: {paths})" if paths else ""
    lines_out = [
        f"[DIFF_TOO_LARGE] Full diff has {len(file_entries)} files with "
        f"~{total_lines_changed} lines changed "
        f"(~{estimated_chars} chars / ~{estimated_chars // 4000}K tokens estimated)"
        f"{suffix}.\n",
        "Changed files (sorted by size):\n",
    ]
    for fp, lc in file_entries[:show_count]:
        lines_out.append(f"  {fp:<45s} {lc:>4d} lines changed")
    if len(file_entries) > show_count:
        lines_out.append(f"  ... ({len(file_entries) - show_count} more files)")

    if paths:
        lines_out.extend([
            "",
            "The diff is still large after your paths filter. Try:",
            "  • Further restrict paths to a single file (e.g. paths=\"src/main.py\")",
            "  • Use read_file() to read specific files directly",
        ])
    else:
        lines_out.extend([
            "",
            "Get targeted diffs instead:",
            "  • Use paths=\"specific_file.py\" to diff a single file",
            "  • Use paths=\"src/\" to diff a directory",
            "  • Run git_status() first for an overview of all changes",
        ])

    return "\n".join(lines_out)


def git_log(count: int = 10) -> str:
    """Show recent commit history."""
    r = _git("log", f"--max-count={count}", "--oneline", "--decorate")
    if r["exit_code"] != 0:
        return f"Error: {r['stderr']}"
    return r["stdout"].strip()


def git_commit(message: str) -> str:
    """Create a new commit with the given message. Stages all tracked + untracked files first."""
    # Stage all
    _git("add", "-A")
    # Commit
    r = _git("commit", "-m", message)
    if r["exit_code"] != 0:
        return f"Commit failed: {r['stderr'].strip()}"
    return r["stdout"].strip()


def git_push(remote: str = "origin", branch: str = "") -> str:
    """Push commits to a remote repository.
    Args:
        remote: Remote name, defaults to "origin".
        branch: Branch to push. If empty, pushes current branch.
    Returns:
        Git output as a string."""
    args = ["push", remote]
    if branch:
        args.append(branch)
    r = _git(*args)
    if r["exit_code"] != 0:
        return f"Push failed: {r['stderr'].strip()}"
    return r["stdout"].strip()
