"""Daemon endpoint resolution: URL normalization and the env -> pidfile -> default ladder."""
from __future__ import annotations

import json

import pytest

from tests.relay._support import load_relay as _load_relay


@pytest.fixture
def relay(monkeypatch, tmp_path):
    monkeypatch.setenv("DAECORE_HOME", str(tmp_path / "home"))
    monkeypatch.delenv("DAECORE_DAEMON_URL", raising=False)
    monkeypatch.delenv("DAECORE_DAEMON_PORT", raising=False)
    return _load_relay()


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("https://127.0.0.1:7424", "https://127.0.0.1:7424/mcp"),
        ("https://127.0.0.1:7424/", "https://127.0.0.1:7424/mcp"),
        ("https://127.0.0.1:7424/mcp", "https://127.0.0.1:7424/mcp"),
        # An operator may proxy MCP under a prefix; that decision is kept.
        ("https://127.0.0.1:7424/v1/mcp", "https://127.0.0.1:7424/v1/mcp"),
        ("http://10.0.0.5:9000/proxy/daecore", "http://10.0.0.5:9000/proxy/daecore"),
        ("http://192.168.1.10:8080", "http://192.168.1.10:8080/mcp"),
    ],
)
def test_ensure_mcp_path_appends_mcp_only_to_a_bare_root(relay, url, expected):
    assert relay.ensure_mcp_path(url) == expected


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("https://127.0.0.1:7424", "https://127.0.0.1:7424/mcp"),
        ("https://127.0.0.1:7424/", "https://127.0.0.1:7424/mcp"),
        ("https://127.0.0.1:7424/mcp", "https://127.0.0.1:7424/mcp"),
        ("https://127.0.0.1:7424/v1/mcp", "https://127.0.0.1:7424/v1/mcp"),
    ],
)
def test_explicit_url_is_normalized_and_marked_explicit(relay, monkeypatch, url, expected):
    monkeypatch.setenv("DAECORE_DAEMON_URL", url)

    resolved, host, port, explicit = relay._resolve_daemon_url()

    assert (resolved, host, port, explicit) == (expected, "127.0.0.1", 7424, True)


@pytest.mark.parametrize(
    "url",
    [
        "127.0.0.1:7424",
        "ftp://127.0.0.1:7424",
        "http://:7424",
        "https://127.0.0.1:99999",
        "https://127.0.0.1:abc",
    ],
)
def test_malformed_explicit_url_raises(relay, monkeypatch, url):
    monkeypatch.setenv("DAECORE_DAEMON_URL", url)

    with pytest.raises(ValueError, match="daemon URL"):
        relay._resolve_daemon_url()


def _write_pidfile(home, **fields):
    home.mkdir(parents=True, exist_ok=True)
    document = {"schema": 3, "pid": 4321, "state": "running", **fields}
    (home / "daemon.pid").write_text(json.dumps(document), encoding="utf-8")


def test_pidfile_endpoint_wins_over_the_default_port(relay, tmp_path):
    _write_pidfile(tmp_path / "home", host="127.0.0.1", port=7500)

    resolved = relay._resolve_daemon_url()

    assert resolved == ("https://127.0.0.1:7500/mcp", "127.0.0.1", 7500, False)


@pytest.mark.parametrize(
    "fields",
    [
        {"host": "127.0.0.1", "port": True},
        {"host": "", "port": 7500},
        {"host": "127.0.0.1", "port": 70000},
        {"host": "127.0.0.1", "port": "seven"},
        {"host": "127.0.0.1", "port": float("inf")},  # JSON beyond float range parses as infinite
        {"host": "127.0.0.1"},
    ],
)
def test_unusable_pidfile_endpoint_falls_through_to_the_default(relay, tmp_path, fields):
    _write_pidfile(tmp_path / "home", **fields)

    resolved = relay._resolve_daemon_url()

    assert resolved == ("https://127.0.0.1:7424/mcp", "127.0.0.1", 7424, False)


def test_default_port_comes_from_the_environment(relay, monkeypatch):
    monkeypatch.setenv("DAECORE_DAEMON_PORT", "7431")

    resolved = relay._resolve_daemon_url()

    assert resolved == ("https://127.0.0.1:7431/mcp", "127.0.0.1", 7431, False)


@pytest.mark.parametrize("value", ["seven", "0", "70000", "74.24"])
def test_garbage_default_port_raises_instead_of_guessing(relay, monkeypatch, value):
    """A garbage port used to fall back to 7424 silently, so a typo probed the
    wrong endpoint with no diagnostic; it now fails loudly and ``main`` reports
    the invalid endpoint."""
    monkeypatch.setenv("DAECORE_DAEMON_PORT", value)

    with pytest.raises(ValueError, match="DAECORE_DAEMON_PORT"):
        relay._resolve_daemon_url()
