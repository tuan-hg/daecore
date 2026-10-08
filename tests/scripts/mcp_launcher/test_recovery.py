"""Launcher routing: the auto-mode decision shape over the process-control owner.

Every test drives ``main()`` and stubs the owner's public interface and the
relay's public transport helpers; the proxy hand-off is observed on the relay
module the launcher imports at call time.
"""
from __future__ import annotations

import contextlib
import runpy

import pytest

from daecore.daemon import process_control as control
from daecore.relay_support import identity, transport
from tests.scripts.mcp_launcher._support import ROOT, assert_action_hint, load_launcher

URL = "http://127.0.0.1:7424/mcp"
HOST, PORT = "127.0.0.1", 7424


def test_repo_root_launcher_delegates_to_the_packaged_entry(monkeypatch):
    entrypoint = (ROOT / "scripts" / "mcp_launcher.py").resolve()
    calls = []
    monkeypatch.setattr(
        "daecore.scripts.mcp_launcher.run_source_entrypoint",
        calls.append,
    )

    runpy.run_path(str(entrypoint), run_name="__main__")

    assert calls == [entrypoint]


def _observe_proxy(monkeypatch, calls: list) -> None:
    """Record the relay hand-off instead of pumping stdio."""
    monkeypatch.setattr(transport, "force_utf8_stdio", lambda: None)
    monkeypatch.setattr(transport, "start_parent_watchdog", lambda: None)
    monkeypatch.setattr(transport, "start_readiness_reporter", lambda *_a, **_k: object())
    monkeypatch.setattr(
        transport, "run_relay", lambda **kwargs: calls.append(("proxy", kwargs["url"])),
    )


def _refuse_proxy(monkeypatch, reason: str) -> None:
    monkeypatch.setattr(transport, "force_utf8_stdio", lambda: pytest.fail(reason))
    monkeypatch.setattr(transport, "run_relay", lambda **_kwargs: pytest.fail(reason))


@contextlib.contextmanager
def _lock(calls: list, held: bool = True):
    calls.append("lock")
    try:
        yield held
    finally:
        calls.append("release")


def _auto_mode(monkeypatch, *, explicit: bool = False) -> None:
    monkeypatch.delenv("DAECORE_DAEMON_URL", raising=False)
    monkeypatch.setenv("DAECORE_DAEMON_MODE", "auto")
    monkeypatch.setattr(control, "resolve_endpoint", lambda: (URL, HOST, PORT, explicit))


def test_auto_mode_exits_when_untrusted_tcp_listener_cannot_be_replaced(
    monkeypatch, tmp_path, capsys,
):
    launcher = load_launcher(monkeypatch, tmp_path)
    _auto_mode(monkeypatch)
    monkeypatch.setattr(identity, "tcp_alive", lambda *_a, **_k: True)
    monkeypatch.setattr(control, "daemon_trusted", lambda *_a, **_k: False)
    monkeypatch.setattr(control, "recover_untrusted_daemon", lambda host, port: False)
    _refuse_proxy(monkeypatch, "untrusted daemon should not be proxied")

    with pytest.raises(SystemExit) as exc:
        launcher.main()

    assert exc.value.code == 2
    assert_action_hint(capsys.readouterr().err)


def test_route_replaces_a_daecore_daemon_it_cannot_trust_then_spawns(
    monkeypatch, tmp_path,
):
    launcher = load_launcher(monkeypatch, tmp_path)
    calls = []
    tcp_results = iter([True, True, False])
    _auto_mode(monkeypatch)
    monkeypatch.setattr(identity, "tcp_alive", lambda *_a, **_k: next(tcp_results))
    monkeypatch.setattr(control, "daemon_trusted", lambda *_a, **_k: False)
    monkeypatch.setattr(
        control, "recover_untrusted_daemon",
        lambda host, port: calls.append(("recover", host, port)) or True,
    )
    monkeypatch.setattr(control, "spawn_lock", lambda timeout_sec: _lock(calls))
    monkeypatch.setattr(
        control, "spawn_detached",
        lambda host, port: calls.append(("spawn", host, port, False)),
    )
    monkeypatch.setattr(control, 'wait_for_daemon', lambda *_a, **_k: True)
    _observe_proxy(monkeypatch, calls)

    launcher.main()

    assert calls == [
        "lock",
        ("recover", HOST, PORT),
        ("spawn", HOST, PORT, False),
        "release",
        ("proxy", URL),
    ]


def test_auto_mode_exits_when_recovery_cannot_clear_daemon(monkeypatch, tmp_path, capsys):
    launcher = load_launcher(monkeypatch, tmp_path)
    _auto_mode(monkeypatch)
    monkeypatch.setattr(identity, "tcp_alive", lambda *_a, **_k: True)
    monkeypatch.setattr(control, "daemon_trusted", lambda *_a, **_k: False)
    monkeypatch.setattr(control, "recover_untrusted_daemon", lambda host, port: False)
    _refuse_proxy(monkeypatch, "unhealthy daemon should not be proxied")

    with pytest.raises(SystemExit) as exc:
        launcher.main()

    assert exc.value.code == 2
    assert_action_hint(capsys.readouterr().err)


def test_route_trusts_explicit_daemon_url(monkeypatch, tmp_path):
    launcher = load_launcher(monkeypatch, tmp_path)
    calls = []
    _auto_mode(monkeypatch, explicit=True)
    monkeypatch.setattr(identity, "tcp_alive", lambda *_a, **_k: True)
    monkeypatch.setattr(
        identity, "read_daemon_health",
        lambda *_a, **_k: pytest.fail("explicit daemon URL should not require ownership"),
    )
    _observe_proxy(monkeypatch, calls)

    launcher.main()

    assert calls == [("proxy", URL)]


def test_route_never_spawns_for_an_unavailable_explicit_endpoint(monkeypatch, tmp_path, capsys):
    launcher = load_launcher(monkeypatch, tmp_path)
    monkeypatch.setenv("DAECORE_DAEMON_MODE", "auto")
    monkeypatch.setattr(
        control, "resolve_endpoint",
        lambda: ("http://remote.example:7424/mcp", "remote.example", 7424, True),
    )
    monkeypatch.setattr(identity, "tcp_alive", lambda *_a, **_k: False)
    monkeypatch.setattr(
        control, "spawn_lock",
        lambda **_kwargs: pytest.fail("explicit endpoint must not enter local spawn"),
    )
    monkeypatch.setattr(
        control, "spawn_and_wait", lambda *_args: pytest.fail("explicit endpoint must not spawn locally"),
    )

    with pytest.raises(SystemExit) as exc:
        launcher.main()

    assert exc.value.code == 2
    assert "explicit daemon endpoint" in capsys.readouterr().err


def test_auto_mode_waits_for_peer_spawn_when_spawn_lock_unavailable(monkeypatch, tmp_path):
    launcher = load_launcher(monkeypatch, tmp_path)
    calls = []
    _auto_mode(monkeypatch)
    monkeypatch.setattr(identity, "tcp_alive", lambda *_a, **_k: False)
    monkeypatch.setattr(control, "spawn_lock", lambda timeout_sec: _lock(calls, held=False))
    monkeypatch.setattr(
        control, "wait_for_daemon",
        lambda host, port, timeout_sec, explicit_url: calls.append(
            ("wait", host, port, timeout_sec, explicit_url)
        ) or True,
    )
    monkeypatch.setattr(
        control, "spawn_detached", lambda *_a, **_k: pytest.fail("spawn should not run without a lock"),
    )
    _observe_proxy(monkeypatch, calls)

    launcher.main()

    assert calls == [
        "lock",
        ("wait", HOST, PORT, 60.0, False),
        "release",
        ("proxy", URL),
    ]


def test_auto_mode_exits_when_spawn_lock_unavailable_and_peer_never_binds(
    monkeypatch, tmp_path, capsys,
):
    launcher = load_launcher(monkeypatch, tmp_path)
    calls = []
    _auto_mode(monkeypatch)
    monkeypatch.setattr(identity, "tcp_alive", lambda *_a, **_k: False)
    monkeypatch.setattr(control, "spawn_lock", lambda timeout_sec: _lock(calls, held=False))
    monkeypatch.setattr(
        control, "wait_for_daemon",
        lambda host, port, timeout_sec, explicit_url: calls.append(
            ("wait", host, port, timeout_sec, explicit_url)
        ) and False,
    )
    monkeypatch.setattr(
        control, "spawn_detached", lambda *_a, **_k: pytest.fail("spawn should not run without a lock"),
    )
    _refuse_proxy(monkeypatch, "no daemon became ready; nothing to proxy")

    with pytest.raises(SystemExit) as exc:
        launcher.main()

    assert exc.value.code == 2
    assert calls == ["lock", ("wait", HOST, PORT, 60.0, False), "release"]
    assert_action_hint(capsys.readouterr().err)


def test_auto_mode_exits_with_action_hint_when_spawn_retries_fail(monkeypatch, tmp_path, capsys):
    launcher = load_launcher(monkeypatch, tmp_path)
    calls = []
    _auto_mode(monkeypatch)
    monkeypatch.setattr(identity, "tcp_alive", lambda *_a, **_k: False)
    monkeypatch.setattr(control, "spawn_lock", lambda timeout_sec: _lock(calls))
    monkeypatch.setattr(control, "spawn_and_wait", lambda host, port, explicit_url, **_k: False)
    _refuse_proxy(monkeypatch, "a failed spawn must not be proxied")

    with pytest.raises(SystemExit) as exc:
        launcher.main()

    assert exc.value.code == 2
    assert calls == []
    assert_action_hint(capsys.readouterr().err)
