#!/usr/bin/env python3
"""Antigravity PreToolUse guard hook for the FVM-solver harness.

Reads hook JSON from stdin and emits camelCase JSON on stdout:
- Blocks direct cmake/ctest/ninja or fvm_tests runs via run_command.
- Prompts via force_ask before openfoam run_case (lazy or eager MCP form).
- Emits {} for all other tool calls and on malformed/empty input.
"""

from __future__ import annotations

import json
import os
import re
import sys

BLOCKED_TOOLS = {"cmake", "ctest", "ninja"}
_SEGMENT_SPLIT_RE = re.compile(r"(?:&&|\|\||[;|\r\n])")
_FIRST_TOKEN_RE = re.compile(r'^(?:"([^"]+)"|\'([^\']+)\'|([^\s"\']+))')


def _emit(payload: dict) -> int:
    sys.stdout.write(json.dumps(payload) + "\n")
    return 0


def _segment_executable(segment: str) -> str:
    text = segment.strip()
    if text.startswith("&"):
        text = text[1:].lstrip()
    if not text:
        return ""
    match = _FIRST_TOKEN_RE.match(text)
    if not match:
        return ""
    token = match.group(1) or match.group(2) or match.group(3) or ""
    base = os.path.basename(token.replace("\\", "/")).lower()
    if base.endswith(".exe"):
        base = base[:-4]
    return base


def _check_run_command(args: dict) -> dict:
    cmd = str(args.get("CommandLine") or args.get("command") or "")
    if "fvm_tests" in cmd.lower():
        return {
            "decision": "deny",
            "reason": (
                "Direct fvm_tests invocation is blocked; "
                "use the build-and-test MCP server instead."
            ),
        }
    for segment in _SEGMENT_SPLIT_RE.split(cmd):
        if _segment_executable(segment) in BLOCKED_TOOLS:
            return {
                "decision": "deny",
                "reason": (
                    "Direct cmake/ctest/ninja invocation is blocked; "
                    "use the build-and-test MCP server instead."
                ),
            }
    return {}


def _check_mcp_call(tool_name: str, args: dict) -> dict:
    ask_payload = {
        "decision": "force_ask",
        "reason": (
            "openfoam run_case creates a WSL case directory and starts "
            "foamRun; confirm with the user first."
        ),
    }
    if tool_name == "call_mcp_tool":
        server = str(
            args.get("ServerName")
            or args.get("serverName")
            or args.get("server_name")
            or ""
        ).lower()
        mcp_tool = str(
            args.get("ToolName")
            or args.get("toolName")
            or args.get("tool_name")
            or ""
        ).lower()
        if "openfoam" in server and (
            mcp_tool == "run_case" or mcp_tool.endswith("_run_case")
        ):
            return ask_payload
        return {}

    if tool_name.startswith("mcp_"):
        lower = tool_name.lower()
        if "openfoam" in lower and lower.endswith("run_case"):
            return ask_payload
    return {}


def main() -> int:
    raw = sys.stdin.read()
    if not raw or not raw.strip():
        return _emit({})
    try:
        payload = json.loads(raw)
    except Exception:
        return _emit({})
    if not isinstance(payload, dict):
        return _emit({})

    tool_call = payload.get("toolCall")
    if not isinstance(tool_call, dict):
        return _emit({})
    tool_name = str(tool_call.get("name") or "")
    args = tool_call.get("args")
    if not isinstance(args, dict):
        args = {}

    if tool_name == "run_command":
        return _emit(_check_run_command(args))
    if tool_name == "call_mcp_tool" or tool_name.startswith("mcp_"):
        return _emit(_check_mcp_call(tool_name, args))
    return _emit({})


if __name__ == "__main__":
    sys.exit(main())
