"""Endpoint selection by the console and the standalone startup helper."""

from __future__ import annotations

import json

import pytest

from daecore.daemon import pidfile as daemon_pidfile
from tests.relay._support import load_relay as _load_relay


def _endpoint_resolver(kind):
    """The endpoint ladder as the package and the relay expose it."""
    if kind == "control":
        from daecore.daemon import trust

        return trust.resolve_endpoint
    return _load_relay()._resolve_daemon_url


@pytest.mark.parametrize("kind", ["control", "relay"])
def test_pidfile_ipv6_host_is_bracketed(monkeypatch, tmp_path, kind):
    home = tmp_path / "home"
    home.mkdir()
    payload = {"schema": daemon_pidfile.PIDFILE_SCHEMA, "pid": 123, "host": "::1", "port": 7424}
    (home / "daemon.pid").write_text(json.dumps(payload), encoding="utf-8")
    monkeypatch.setenv("DAECORE_HOME", str(home))
    monkeypatch.delenv("DAECORE_DAEMON_URL", raising=False)
    resolve = _endpoint_resolver(kind)

    url, host, port, explicit = resolve()

    assert url == "https://[::1]:7424/mcp"
    assert (host, port, explicit) == ("::1", 7424, False)


@pytest.mark.parametrize("kind", ["control", "relay"])
def test_boolean_pidfile_port_falls_back_to_default(monkeypatch, tmp_path, kind):
    home = tmp_path / "home"
    home.mkdir()
    payload = {"schema": daemon_pidfile.PIDFILE_SCHEMA, "pid": 123, "host": "127.0.0.1", "port": True}
    (home / "daemon.pid").write_text(json.dumps(payload), encoding="utf-8")
    monkeypatch.setenv("DAECORE_HOME", str(home))
    monkeypatch.setenv("DAECORE_DAEMON_PORT", "7424")
    monkeypatch.delenv("DAECORE_DAEMON_URL", raising=False)
    resolve = _endpoint_resolver(kind)

    assert resolve() == (
        "https://127.0.0.1:7424/mcp",
        "127.0.0.1",
        7424,
        False,
    )


@pytest.mark.parametrize("kind", ["control", "relay"])
def test_out_of_range_default_port_is_refused(monkeypatch, tmp_path, kind):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("DAECORE_HOME", str(home))
    monkeypatch.setenv("DAECORE_DAEMON_PORT", "0")
    monkeypatch.delenv("DAECORE_DAEMON_URL", raising=False)
    resolve = _endpoint_resolver(kind)

    with pytest.raises(ValueError, match="between 1 and 65535"):
        resolve()


@pytest.mark.parametrize("kind", ["control", "relay"])
def test_invalid_explicit_endpoint_is_refused(monkeypatch, tmp_path, kind):
    monkeypatch.setenv("DAECORE_DAEMON_URL", "https://127.0.0.1:0/mcp")
    resolve = _endpoint_resolver(kind)

    with pytest.raises(ValueError, match="between 1 and 65535"):
        resolve()


def test_native_free_relay_treats_non_utf8_pidfile_as_unreadable(
    monkeypatch,
    tmp_path,
):
    home = tmp_path / "home"
    home.mkdir()
    (home / "daemon.pid").write_bytes(b"\xff\xfe")
    monkeypatch.setenv("DAECORE_HOME", str(home))
    monkeypatch.delenv("DAECORE_DAEMON_URL", raising=False)
    relay_module = _load_relay()

    assert relay_module._read_pidfile_record() is None
    assert relay_module._resolve_daemon_url() == (
        "https://127.0.0.1:7424/mcp",
        "127.0.0.1",
        7424,
        False,
    )
