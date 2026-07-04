from __future__ import annotations

import asyncio
import os
from typing import Optional

from safety.levels import SafetyLevel
from tools.registry import ToolRegistry

MAX_OUTPUT_CHARS = 10000


def register_all(registry: ToolRegistry):
    """Register all shell tools."""
    registry.register_tool(run_command, safety_level=SafetyLevel.L2)


async def run_command(command: str, timeout: int = 30, work_dir: Optional[str] = None) -> dict:
    """Execute a shell command and return its output.
    Returns: {stdout, stderr, exit_code, truncated}
    Output is truncated at 10000 characters each.
    Timeout kills the process automatically."""
    cwd = work_dir or os.getcwd()

    try:
        proc = await asyncio.create_subprocess_shell(
            command,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            cwd=cwd,
        )

        try:
            stdout_bytes, stderr_bytes = await asyncio.wait_for(
                proc.communicate(), timeout=timeout
            )
        except asyncio.TimeoutError:
            proc.kill()
            await proc.wait()
            return {
                "stdout": "",
                "stderr": f"Command timed out after {timeout}s",
                "exit_code": -1,
                "truncated": False,
            }

    except FileNotFoundError:
        return {
            "stdout": "",
            "stderr": f"Command not found: {command.split()[0]}",
            "exit_code": -1,
            "truncated": False,
        }
    except Exception as e:
        return {
            "stdout": "",
            "stderr": f"Execution error: {e}",
            "exit_code": -1,
            "truncated": False,
        }

    stdout = stdout_bytes.decode("utf-8", errors="replace") if stdout_bytes else ""
    stderr = stderr_bytes.decode("utf-8", errors="replace") if stderr_bytes else ""

    truncated = False
    if len(stdout) > MAX_OUTPUT_CHARS:
        stdout = stdout[:MAX_OUTPUT_CHARS] + "\n... (truncated)"
        truncated = True
    if len(stderr) > MAX_OUTPUT_CHARS:
        stderr = stderr[:MAX_OUTPUT_CHARS] + "\n... (truncated)"
        truncated = True

    return {
        "stdout": stdout,
        "stderr": stderr,
        "exit_code": proc.returncode or 0,
        "truncated": truncated,
    }
