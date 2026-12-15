"""Update proof headers and service startup logs."""

from __future__ import annotations

import os
import sys
from pathlib import Path

from tests.relay._support import SRC
from tests.relay._support import load_relay as _load_relay

if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


def test_daemon_headers_carry_version_method_and_name():
    from daecore.relay_support import http_transport as relay
    headers = relay.daemon_headers(
        {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "recall_decisions"}},
    )
    assert headers["MCP-Protocol-Version"] == "2026-07-28"
    assert headers["Mcp-Method"] == "tools/call"
    assert headers["Mcp-Name"] == "recall_decisions"
    assert "Mcp-Session-Id" not in headers

    listing = relay.daemon_headers(
        {"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}},
    )
    assert listing["MCP-Protocol-Version"] == "2026-07-28"
    assert listing["Mcp-Method"] == "tools/list"
    assert "Mcp-Name" not in listing


def test_daemon_headers_resources_read_names_by_uri():
    """resources/read is name-bearing by its ``uri`` param (the SDK's shared
    emit/validate table); omitting or misreading it fails every resource read
    with HEADER_MISMATCH daemon-side."""
    from daecore.relay_support import http_transport as relay
    headers = relay.daemon_headers(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "resources/read",
            "params": {"uri": "daecore://capabilities"},
        },
    )
    assert headers["Mcp-Name"] == "daecore://capabilities"
    # prompts/get still names by ``name``.
    prompts = relay.daemon_headers(
        {"jsonrpc": "2.0", "id": 2, "method": "prompts/get", "params": {"name": "daecore-brief"}},
    )
    assert prompts["Mcp-Name"] == "daecore-brief"
    # Non-name-bearing methods never get the header, even with a name param.
    listing = relay.daemon_headers(
        {"jsonrpc": "2.0", "id": 3, "method": "tools/list", "params": {"name": "stray"}},
    )
    assert "Mcp-Name" not in listing


def test_daemon_headers_skip_values_that_cannot_ride_a_header():
    """CR/LF or non-latin-1 in a host-controlled value must never reach
    http.client (ValueError/UnicodeEncodeError are outside the transport's
    except-contract); the header is skipped so the daemon answers with a
    structured rejection instead of the relay crashing."""
    from daecore.relay_support import http_transport as relay
    headers = relay.daemon_headers(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": "bad\r\nX-Injected: 1"},
        },
    )
    assert "Mcp-Name" not in headers
    unicode_headers = relay.daemon_headers(
        {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "nhớ_lại"}},
    )
    assert "Mcp-Name" not in unicode_headers


def test_relay_boot_log_writes_header_and_rotates(monkeypatch, tmp_path):
    monkeypatch.setenv("DAECORE_HOME", str(tmp_path))
    relay = _load_relay()

    handle = relay._open_daemon_boot_log(["py", "-m", "daecore.cli", "serve"])
    assert handle is not None
    handle.close()
    log = tmp_path / "daemon-boot.log"
    text = log.read_text(encoding="utf-8")
    assert text.startswith("--- spawn ")
    assert "daecore.cli" in text

    log.write_bytes(b"x" * (relay._BOOT_LOG_ROTATE_BYTES + 1))
    handle = relay._open_daemon_boot_log(["cmd"])
    assert handle is not None
    handle.close()
    assert (tmp_path / "daemon-boot.log.1").stat().st_size == (relay._BOOT_LOG_ROTATE_BYTES + 1)
    assert log.stat().st_size < 1024


def test_relay_boot_log_unopenable_falls_back_to_none(monkeypatch, tmp_path):
    monkeypatch.setenv("DAECORE_HOME", str(tmp_path))
    relay = _load_relay()
    (tmp_path / "daemon-boot.log").mkdir()

    assert relay._open_daemon_boot_log(["cmd"]) is None


def test_maybe_spawn_daemon_sends_stderr_to_boot_log(monkeypatch, tmp_path):
    import subprocess as subprocess_mod

    monkeypatch.setenv("DAECORE_HOME", str(tmp_path))
    relay = _load_relay()
    monkeypatch.setattr(relay, "_windows_process_in_job", lambda: False)
    monkeypatch.setattr(relay, "_native_uninstall_spawn_refusal", lambda: None)
    monkeypatch.setattr(relay, "_native_maintenance_artifact_refusal", lambda: None)
    monkeypatch.setattr(relay, "native_lifecycle_disabled", lambda: False)
    monkeypatch.setattr(relay, "_native_lifecycle_spawn_refusal", lambda: None)
    monkeypatch.setattr(relay, "_daecore_serve_commands", lambda _selection: [[sys.executable]])
    monkeypatch.setattr(relay, "_local_daemon_identity", lambda *_a, **_k: False)
    monkeypatch.setattr(relay, "tcp_alive", lambda *_a, **_k: False)
    monkeypatch.setattr(relay, "_wait_local_daemon_identity", lambda *_a, **_k: True)

    captured: dict = {}

    def fake_popen(cmd, **kwargs):
        captured["cmd"] = cmd
        captured["stderr"] = kwargs["stderr"]
        captured["creationflags"] = kwargs.get("creationflags")
        assert not kwargs["stderr"].closed
        return None

    monkeypatch.setattr(subprocess_mod, "Popen", fake_popen)
    assert relay.maybe_spawn_daemon("127.0.0.1", 7424, timeout=1.0) is True

    stderr = captured["stderr"]
    assert stderr is not subprocess_mod.DEVNULL
    assert Path(stderr.name) == tmp_path / "daemon-boot.log"
    assert stderr.closed, "relay must release its boot-log handle after spawn"
    assert captured["cmd"][-4:] == ["--host", "127.0.0.1", "--port", "7424"]
    if os.name == "nt":
        assert captured["creationflags"] & subprocess_mod.CREATE_BREAKAWAY_FROM_JOB
    text = (tmp_path / "daemon-boot.log").read_text(encoding="utf-8")
    assert text.startswith("--- spawn ")
