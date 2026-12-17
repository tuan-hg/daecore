#!/usr/bin/env python3
"""Probe one installed MCP server command with the official MCP client.

The probe makes exactly one first tool call.  It does not hide cold-start
failures behind a client retry.  While its session still holds the daemon's
conversation lease it also calls every daemon route once with no credential,
recording only status codes, the public health key names, and the refusal
kind, so the verifier can prove the installed gate without racing the
daemon's final-detach grace.  Output is a single content-free JSON object so
the parent verifier can record behavior without publishing corpus text.
"""
from __future__ import annotations

import argparse
import http.client
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from installation_verifier.daemon_transport import open_daemon_request

_JSONRPC_TOOLS_LIST = json.dumps(
    {"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
).encode("utf-8")


def _sweep_unauthenticated_routes(
    port: int, routes: list[tuple[str, str]],
) -> dict[str, object]:
    """Call each route with no credential; keep status codes and key names only."""
    statuses: dict[str, object] = {}
    public_health_keys: list[str] | None = None
    mcp_refusal_kind: str | None = None
    for method, path in routes:
        headers = {"Accept": "application/json, text/event-stream"}
        body = None
        if method == "POST":
            headers["Content-Type"] = "application/json"
            body = _JSONRPC_TOOLS_LIST if path == "/mcp" else b"{}"
        request = urllib.request.Request(
            f"https://127.0.0.1:{port}{path}", data=body, method=method, headers=headers,
        )
        try:
            with open_daemon_request(request, home=Path(os.environ['DAECORE_HOME']), timeout=5.0) as response:
                status, payload = response.status, response.read()
        except urllib.error.HTTPError as exc:
            status = exc.code
            try:
                payload = exc.read()
            except (OSError, http.client.HTTPException) as cut:
                # An answer whose body ends early fails this route alone; the
                # other routes are still judged.
                statuses[f"{method} {path}"] = f"error:{type(cut).__name__} after {status}"
                continue
        except (OSError, http.client.HTTPException) as exc:
            statuses[f"{method} {path}"] = f"error:{type(exc).__name__}"
            continue
        statuses[f"{method} {path}"] = status
        try:
            document = json.loads(payload.decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            document = None
        if path == "/health" and status == 200 and isinstance(document, dict):
            public_health_keys = sorted(document)
        if path == "/mcp" and method == "POST":
            # The typed JSON-RPC refusal answers the JSON-RPC POST; the
            # verifier compares this with the installed refusal kind. An
            # unreadable or shapeless body is named as such so the receipt
            # separates "no JSON-RPC refusal" from "a different kind".
            error = document.get("error") if isinstance(document, dict) else None
            data = error.get("data") if isinstance(error, dict) else None
            kind = data.get("kind") if isinstance(data, dict) else None
            mcp_refusal_kind = (
                kind if isinstance(kind, str)
                else f"unreadable:{status}" if document is None
                else f"shapeless:{status}"
            )
    return {
        "unauthenticated_routes": statuses,
        "public_health_keys": public_health_keys,
        "mcp_refusal_kind": mcp_refusal_kind,
    }


def _parse_route(value: str) -> tuple[str, str]:
    method, sep, path = value.partition(":")
    if not sep or method not in {"GET", "POST", "DELETE"} or not path.startswith("/"):
        raise argparse.ArgumentTypeError(f"route must be METHOD:/path, got {value!r}")
    return method, path


def _ok(result, *, tool: str) -> bool:
    """A served reply: no MCP error and one JSON body naming its outcome.

    Replies name neither their tool nor an internal success flag; only a
    failure carries a `code`. A read tool leaves out an empty `items` list.
    """
    if result.is_error:
        return False
    if len(result.content) != 1 or result.content[0].type != 'text':
        return False
    try:
        payload = json.loads(result.content[0].text)
    except ValueError:
        return False
    return (isinstance(payload, dict) and isinstance(payload.get('outcome'), str) and 'code' not in payload
            and (tool not in {'recent_context', 'recall'} or isinstance(payload.get('items', []), list)))


def _recall_offers_focus(tools) -> bool:
    """Whether recall carries the argument only the classifier's contract offers."""
    return any(tool.name == "recall" and "focus" in (tool.input_schema.get("properties") or {})
               for tool in tools)


def _initial_result(first_call: str) -> dict[str, object]:
    return {
        "initialized": False,
        "tool_count": 0,
        "first_call": first_call,
        "first_call_started": 0,
        "first_call_completed": 0,
        "first_call_ok": False,
        "health_ok": False,
    }


def _failed_result(
    progress: dict[str, object], exc: BaseException,
) -> dict[str, object]:
    """Preserve the exact boundary reached before a probe failure."""
    # The session and stdio contexts can each wrap the same error. A group
    # with several causes has no single error code to report.
    while isinstance(exc, BaseExceptionGroup) and len(exc.exceptions) == 1:
        exc = exc.exceptions[0]
    result = {**progress, "error_type": type(exc).__name__}
    if progress["first_call_started"] and not progress["first_call_completed"]:
        # The SDK has loaded by this point. Keep messages and arbitrary
        # server data out of the receipt, even on a failed run.
        from mcp.shared.exceptions import MCPError

        if isinstance(exc, MCPError):
            result["first_call_error_code"] = exc.code
            if isinstance(exc.data, dict) and exc.data.get("models_warming") is True:
                result["models_warming"] = True
                component = exc.data.get("cold_component")
                if component in ("recall-path", "reranker"):
                    result["cold_component"] = component
    return result


async def _probe(
    args: argparse.Namespace,
    result: dict[str, object],
) -> dict[str, object]:
    import anyio
    from mcp import ClientSession
    from mcp.client.stdio import StdioServerParameters, stdio_client

    params = StdioServerParameters(
        command=str(args.server),
        args=list(args.server_arg),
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
                    "health", "recall", "recent_context"
                }.issubset(names)
                result["recall_offers_focus"] = _recall_offers_focus(listed.tools)

                # This is deliberately the first tools/call and is invoked once.
                # If it fails, the probe fails; no verifier-side retry can make a
                # broken cold-start boundary look healthy. Release asks for a
                # real `recall` over the seeded query so the cold number compares
                # with warm recall. Quick checks recent context on first contact.
                result["first_call"] = args.first_call
                arguments = {"query": args.query} if args.first_call == "recall" else {}
                result["first_call_started"] = 1
                started = time.perf_counter()
                first = await session.call_tool(args.first_call, arguments)
                # Cold recall: the first tools/call through the real relay,
                # measured inside the probe so daemon spawn and session setup
                # are excluded and the number is the host's wait for an answer.
                result["first_call_ms"] = round((time.perf_counter() - started) * 1000.0, 3)
                result["first_call_completed"] = 1
                result["first_call_ok"] = _ok(first, tool=args.first_call)

                health = await session.call_tool("health", {})
                result["health_ok"] = _ok(health, tool='health')

                # The session's lease keeps the daemon resident; sweep the
                # routes now rather than after the pump closes and the
                # final-detach grace starts counting down. The sweep is
                # blocking urllib, so it runs on a worker thread: the event
                # loop keeps pumping the stdio session and the outer deadline
                # can still fire on a listener that never answers.
                if args.daemon_port is not None and args.route:
                    result.update(await anyio.to_thread.run_sync(
                        _sweep_unauthenticated_routes, args.daemon_port, args.route,
                    ))
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--server", type=Path, required=True)
    parser.add_argument(
        "--server-arg", action="append", default=[],
        help="One argument for the server command, as a host configures it; repeatable.",
    )
    parser.add_argument("--cwd", type=Path, required=True)
    parser.add_argument("--timeout", type=float, default=180.0)
    parser.add_argument(
        "--first-call", choices=("recent_context", "recall", "health"), default="recent_context",
        help=(
            "The one first tools/call: the model-free recent-context read, a real "
            "recall, or the memory-free health read."
        ),
    )
    parser.add_argument(
        "--query", default="",
        help="Query for a `recall` first call; ignored for recent_context.",
    )
    parser.add_argument(
        "--daemon-port", type=int, default=None,
        help="Loopback port of the daemon this session attaches to.",
    )
    parser.add_argument(
        "--route", type=_parse_route, action="append", default=[],
        help="METHOD:/path to call once with no credential while attached.",
    )
    args = parser.parse_args(argv)

    payload = _initial_result(args.first_call)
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
