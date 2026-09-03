#!/usr/bin/env python3
"""Probe one installed ``daecore-mcp`` with the official MCP client.

The probe makes exactly one first tool call.  It does not hide cold-start
failures behind a client retry.  Output is a single content-free JSON object so
the parent verifier can record behavior without publishing corpus text.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path


def _ok(result) -> bool:
    return not bool(
        getattr(result, "isError", False)
        or getattr(result, "is_error", False)
    )


def _initial_result() -> dict[str, object]:
    return {
        "initialized": False,
        "tool_count": 0,
        "first_call": "recall_history",
        "first_call_started": 0,
        "first_call_completed": 0,
        "first_call_ok": False,
        "health_ok": False,
    }


def _failed_result(
    progress: dict[str, object], exc: BaseException,
) -> dict[str, object]:
    """Preserve the exact boundary reached before a probe failure."""
    return {**progress, "error_type": type(exc).__name__}


async def _probe(
    args: argparse.Namespace,
    result: dict[str, object],
) -> dict[str, object]:
    import anyio
    from mcp import ClientSession
    from mcp.client.stdio import StdioServerParameters, stdio_client

    params = StdioServerParameters(
        command=str(args.server),
        args=[],
        cwd=str(args.cwd),
        env=os.environ.copy(),
    )
    with anyio.fail_after(args.timeout):
        async with stdio_client(params) as (read, write):
            async with ClientSession(read, write) as session:
                initialized = await session.initialize()
                result["initialized"] = bool(initialized)
                listed = await session.list_tools()
                names = {tool.name for tool in listed.tools}
                result["tool_count"] = len(names)
                result["required_tools_present"] = {
                    "health", "recall", "recall_history"
                }.issubset(names)

                # This is deliberately the first tools/call and is invoked once.
                # If it fails, the probe fails; no verifier-side retry can make a
                # broken cold-start boundary look healthy.
                result["first_call_started"] = 1
                started = time.perf_counter()
                first = await session.call_tool("recall_history", {})
                # Cold recall: the first tools/call through the real relay,
                # measured inside the probe so daemon spawn and session setup
                # are excluded and the number is the host's wait for an answer.
                result["first_call_ms"] = round((time.perf_counter() - started) * 1000.0, 3)
                result["first_call_completed"] = 1
                result["first_call_ok"] = _ok(first)

                health = await session.call_tool("health", {})
                result["health_ok"] = _ok(health)
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--server", type=Path, required=True)
    parser.add_argument("--cwd", type=Path, required=True)
    parser.add_argument("--timeout", type=float, default=180.0)
    args = parser.parse_args(argv)

    payload = _initial_result()
    try:
        import anyio

        payload = anyio.run(_probe, args, payload)
    except BaseException as exc:  # noqa: BLE001 - reduced to content-free evidence
        payload = _failed_result(payload, exc)
    print(json.dumps(payload, sort_keys=True))
    required = [
        "initialized",
        "required_tools_present",
        "first_call_ok",
        "health_ok",
    ]
    passed = all(
        payload.get(name) is True
        for name in required
    ) and payload.get("first_call_started") == 1 \
        and payload.get("first_call_completed") == 1
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
