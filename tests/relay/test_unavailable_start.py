"""A session started while Daecore is disabled gains its tools without a reconnect.

Hosts such as Claude Code do not restart a stdio server that exited and read its
tools once after the handshake, so the relay stays up, accepts the handshake
without tools, and announces them when its conversation worker attaches.
"""

from __future__ import annotations

import json
import sys
import threading

from tests.relay._support import load_relay

TOOLS = {"tools": [{"name": "recall", "inputSchema": {"type": "object"}}]}
LIST_CHANGED = {"jsonrpc": "2.0", "method": "notifications/tools/list_changed"}


def _frame(**fields) -> str:
    return json.dumps({"jsonrpc": "2.0", **fields}) + "\n"


class _HostPipe:
    """The host side of the relay's stdout, noting the tool announcement."""

    def __init__(self) -> None:
        self.lines: list[str] = []
        self.announced = threading.Event()

    def write(self, text: str) -> None:
        self.lines.append(text)
        if LIST_CHANGED["method"] in text:
            self.announced.set()

    def flush(self) -> None:
        pass


def test_session_started_while_disabled_gains_its_tools_once_enabled(monkeypatch, tmp_path):
    monkeypatch.setenv("DAECORE_HOME", str(tmp_path))
    relay = load_relay("daecore_mcp_relay_unavailable_start")
    sentinel = relay.user_sentinel_path(tmp_path)
    sentinel.write_text("{}", encoding="utf-8")
    violations: list[str] = []

    def daemon(url, payload, *, timeout, explicit=None):
        if sentinel.exists():
            violations.append(f"posted {payload['method']} while disabled")
        if payload["method"] == "server/discover":
            return [{"jsonrpc": "2.0", "id": payload["id"], "result": {"capabilities": {"tools": {}}}}]
        return [{"jsonrpc": "2.0", "id": payload["id"], "result": TOOLS}]

    def credentials(*_args):
        if sentinel.exists():
            violations.append("took a lease while disabled")
        return "127.0.0.1", 7424, "token"

    def probe(*_args, **_kwargs):
        if sentinel.exists():
            violations.append("probed while disabled")
        return not sentinel.exists()

    pipe = _HostPipe()

    def host():
        yield _frame(id=1, method="initialize", params={
            "protocolVersion": "2025-06-18", "capabilities": {},
            "clientInfo": {"name": "host", "version": "0"},
        })
        yield _frame(method="notifications/initialized")
        yield _frame(id=2, method="tools/list")
        sentinel.unlink()  # `daecore enable`; the daemon serves again
        if pipe.announced.wait(10):
            yield _frame(id=3, method="tools/list")

    monkeypatch.setattr(relay, "force_utf8_stdio", lambda: None)
    monkeypatch.setattr(relay, "start_parent_watchdog", lambda: None)
    monkeypatch.setattr(
        relay, "_resolve_daemon_url",
        lambda: ("http://127.0.0.1:7424/mcp", "127.0.0.1", 7424, False),
    )
    monkeypatch.setattr(relay, "_post_jsonrpc", daemon)
    monkeypatch.setattr(relay, "_attachment_credentials", credentials)
    monkeypatch.setattr(
        relay, "_post_attachment",
        lambda *_args, **_kwargs: (200, {"attachment_id": "lease", "expires_in_sec": 90.0}),
    )
    monkeypatch.setattr(relay, "tcp_alive", probe)
    monkeypatch.setattr(
        relay, "_maybe_spawn_daemon", lambda *_args: violations.append("spawned") or False,
    )
    monkeypatch.setattr(sys, "stdin", host())
    monkeypatch.setattr(sys, "stdout", pipe)

    relay.main()

    frames = [json.loads(line) for line in pipe.lines]
    by_id = {frame["id"]: frame for frame in frames if "id" in frame}
    assert by_id[1]["result"]["instructions"] == relay._UNAVAILABLE_INSTRUCTIONS
    assert by_id[2]["result"] == {"tools": []}
    assert frames.index(by_id[1]) < frames.index(LIST_CHANGED)
    assert by_id[3]["result"] == TOOLS
    assert violations == []
