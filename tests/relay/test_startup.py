"""Cold-start election and maintenance recovery for the service launcher."""

from __future__ import annotations

import json
import time

import pytest

from tests._helpers.broken_stream import BrokenStream
from tests.relay._attachment_support import current_pidfile_document, write_pidfile
from tests.relay._support import LOOPBACK, installed_home, load_relay


@pytest.fixture
def relay():
    return load_relay("daecore_mcp_relay_startup_test")


@pytest.fixture(autouse=True)
def _installed_home(monkeypatch):
    """Every start here happens where Daecore is installed; a relay refuses a folder that is not there."""
    installed_home()
    monkeypatch.delenv("DAECORE_DAEMON_URL", raising=False)
    monkeypatch.setenv("DAECORE_DAEMON_PORT", "7424")


def _published_listener(relay, monkeypatch, *, answering=lambda: True):
    record = current_pidfile_document()
    write_pidfile(installed_home(), record)
    fields = json.loads(record)
    health = {"pid": fields["pid"], "version": fields["version"], "drain": {}}
    monkeypatch.setattr(relay, "read_daemon_health", lambda *_: health if answering() else None)


def _interrupted_update(relay):
    path = relay.maintenance_manifest_path(installed_home())
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"operation": "daecore.internal.runtime.update"}), encoding="utf-8")


@pytest.fixture
def seed_launcher(tmp_path, monkeypatch):
    launcher = tmp_path / "launcher.exe"
    launcher.touch()
    monkeypatch.setenv("DAECORE_CLI", str(launcher))
    monkeypatch.setenv("PATH", str(tmp_path))


def _no_listener(relay, monkeypatch):
    monkeypatch.setattr(relay, "tcp_alive", lambda *_a, **_k: False)
    monkeypatch.setattr(relay, "read_daemon_health", lambda *_: None)


def test_native_maintenance_delegates_recovery_to_package_serve(
    relay,
    monkeypatch,
    capsys,
):
    _interrupted_update(relay)
    monkeypatch.setattr(
        relay,
        "native_lifecycle_state",
        lambda: pytest.fail("package recovery election must happen first"),
    )

    assert relay._spawn_turn(LOOPBACK, 7424, deadline=time.monotonic() + 1) == "lead"
    # The recovery can take longer than an agent app waits for its tools.
    assert capsys.readouterr().err == (
        "daecore relay: Daecore first finishes an interrupted update or restore, then starts; "
        "run `daecore restart` if its tools do not appear.\n")


def test_a_listener_without_identity_is_never_started_into(relay, monkeypatch, capsys):
    """Settlement already ran for the elected caller; whatever still listens
    unidentified is no start's to replace, and a new `serve` could not bind."""
    monkeypatch.setattr(relay, "read_daemon_health", lambda *_: None)
    monkeypatch.setattr(relay, "tcp_alive", lambda *_a, **_k: True)
    monkeypatch.setattr(relay, "_OCCUPIED_GRACE_SEC", 0.2)
    monkeypatch.setattr(
        relay, "spawn_daemon_process",
        lambda *_a, **_k: pytest.fail("serve must not be started into an occupied port"),
    )

    assert relay._spawn_turn(LOOPBACK, 7424, deadline=time.monotonic() + 5) == "occupied"
    capsys.readouterr()
    assert relay.maybe_spawn_daemon(LOOPBACK, 7424, timeout=5.0) is False
    # The Rust program sees a port that answers and says nothing itself.
    assert capsys.readouterr().err == (
        "daecore relay: Daecore cannot start, because what answers at 127.0.0.1:7424 did not prove "
        "that it is this Daecore; run `daecore restart` to see the fix.\n")


def test_a_listener_is_not_judged_before_its_time_is_up(relay, monkeypatch, capsys):
    """A Daecore that has just started can still prove itself after this caller stops waiting."""
    monkeypatch.setattr(relay, "read_daemon_health", lambda *_: None)
    monkeypatch.setattr(relay, "tcp_alive", lambda *_a, **_k: True)

    assert relay._spawn_turn(LOOPBACK, 7424, deadline=time.monotonic() + 0.2) == "occupied"
    assert capsys.readouterr().err == ""


def test_a_listener_that_proves_its_identity_within_the_grace_is_adopted(relay, monkeypatch):
    """A published daemon can answer /health slowly just after it starts; that
    is not an occupied port, and its tools belong in the handshake."""
    monkeypatch.setattr(relay, "tcp_alive", lambda *_a, **_k: True)
    answers = iter((False, False, False, True))
    _published_listener(relay, monkeypatch, answering=lambda: next(answers, True))
    monkeypatch.setattr(relay.time, "sleep", lambda _seconds: None)

    assert relay._spawn_turn(LOOPBACK, 7424, deadline=time.monotonic() + 10) == "ready"


@pytest.mark.parametrize('stream_state', ['open', 'closed', 'broken-pipe'])
def test_native_maintenance_with_live_lifecycle_owner_is_refused(
    relay,
    monkeypatch,
    capsys,
    stream_state,
):
    refusal = {
        "kind": "daecore.lifecycle.maintenance",
        "active": True,
        "retryable": True,
        "reason": "lifecycle maintenance/startup lease is active",
    }
    _interrupted_update(relay)
    monkeypatch.setattr(relay, "_native_lifecycle_spawn_refusal", lambda: refusal)
    monkeypatch.setattr(
        relay,
        "native_lifecycle_state",
        lambda: pytest.fail("a live owner must refuse before package startup"),
    )

    with monkeypatch.context() as patch:
        if stream_state != 'open':
            error = ValueError('closed') if stream_state == 'closed' else BrokenPipeError('gone')
            patch.setattr(relay.sys, 'stderr', BrokenStream(error))
        assert relay._spawn_turn(LOOPBACK, 7424, deadline=time.monotonic() + 1) == "refused"
    captured = capsys.readouterr()
    if stream_state == 'open':
        # One plain sentence for people, then the record itself on one line.
        sentence, record = captured.err.strip().splitlines()
        assert sentence.startswith('daecore relay: Daecore ') and json.loads(record) == refusal
    assert captured.out == ''


def test_spawn_wait_stops_when_package_recovery_child_exits(
    relay,
    monkeypatch,
):
    monkeypatch.setattr(relay, "read_daemon_health", lambda *_: None)
    monkeypatch.setattr(
        relay.time,
        "sleep",
        lambda _seconds: pytest.fail("an exited recovery child must fail fast"),
    )
    process = type("Process", (), {"poll": lambda self: 2})()

    assert relay._wait_local_daemon_identity(
        LOOPBACK,
        7424,
        60.0,
        process=process,
    ) is False


def test_spawn_waits_for_lifecycle_owner_and_adopts_its_daemon(relay, monkeypatch):
    """An enable or competing spawn can hold the lifecycle lease briefly.

    That is a convergence signal, not a failed cold start: if its daemon
    becomes healthy inside this caller's budget, the first tool call must use
    it instead of returning retry-me.
    """
    monkeypatch.setattr(relay, "tcp_alive", lambda *_a, **_k: False)
    health = iter((False, True))
    _published_listener(relay, monkeypatch, answering=lambda: next(health, True))
    monkeypatch.setattr(
        relay,
        "_native_lifecycle_spawn_refusal",
        lambda: {"kind": "daecore.lifecycle.maintenance", "retryable": True},
    )
    monkeypatch.setattr(relay.time, "sleep", lambda _seconds: None)
    monkeypatch.setattr(
        relay,
        "_daecore_serve_commands",
        lambda _selection: pytest.fail("a peer-owned healthy daemon must be adopted"),
    )

    assert relay.maybe_spawn_daemon(LOOPBACK, 7424, timeout=1.0) is True


def test_spawn_waits_for_lifecycle_lease_then_starts_daemon(relay, monkeypatch, seed_launcher):
    """A lone relay arriving during `daecore enable` starts after the lease clears."""
    _no_listener(relay, monkeypatch)
    refusals = iter((
        {"kind": "daecore.lifecycle.maintenance", "retryable": True},
        None,
    ))
    spawned = []
    monkeypatch.setattr(
        relay,
        "_native_lifecycle_spawn_refusal",
        lambda: next(refusals, None),
    )
    monkeypatch.setattr(relay.time, "sleep", lambda _seconds: None)
    monkeypatch.setattr(relay, "_open_daemon_boot_log", lambda _cmd: None)
    monkeypatch.setattr(
        relay,
        "spawn_daemon_process",
        lambda *_a, **_k: (spawned.append(True) or True, object()),
    )
    monkeypatch.setattr(
        relay,
        "_wait_local_daemon_identity",
        lambda *_a, **_k: True,
    )

    assert relay.maybe_spawn_daemon(LOOPBACK, 7424, timeout=1.0) is True
    assert spawned == [True]


def test_spawn_does_not_try_another_launcher_after_child_exit(
    relay,
    monkeypatch,
):
    _no_listener(relay, monkeypatch)
    monkeypatch.setattr(
        relay,
        "_daecore_serve_commands",
        lambda _selection: [["broken"], ["broken"], ["safe"]],
    )
    monkeypatch.setattr(relay, "_open_daemon_boot_log", lambda _cmd: None)
    spawned = []

    class Process:
        def __init__(self, exit_code):
            self.exit_code = exit_code

        def poll(self):
            return self.exit_code

    def spawn(cmd, **_kwargs):
        spawned.append(cmd)
        return True, Process(2 if cmd[0] == "broken" else None)

    waits = iter((False, True))
    monkeypatch.setattr(relay, "spawn_daemon_process", spawn)
    monkeypatch.setattr(
        relay,
        "_wait_local_daemon_identity",
        lambda *_a, **_k: next(waits),
    )

    assert relay.maybe_spawn_daemon(LOOPBACK, 7424, timeout=1.0) is False
    assert [cmd[0] for cmd in spawned] == ["broken"]


def test_spawn_does_not_retry_while_the_first_child_is_still_running(
    relay,
    monkeypatch,
):
    _no_listener(relay, monkeypatch)
    monkeypatch.setattr(
        relay,
        "_daecore_serve_commands",
        lambda _selection: [["running"], ["must-not-spawn"]],
    )
    monkeypatch.setattr(relay, "_open_daemon_boot_log", lambda _cmd: None)
    spawned = []
    process = type("Process", (), {"poll": lambda self: None})()
    monkeypatch.setattr(
        relay,
        "spawn_daemon_process",
        lambda cmd, **_kwargs: (spawned.append(cmd) or True, process),
    )
    monkeypatch.setattr(
        relay,
        "_wait_local_daemon_identity",
        lambda *_a, **_k: False,
    )

    assert relay.maybe_spawn_daemon(LOOPBACK, 7424, timeout=1.0) is False
    assert [cmd[0] for cmd in spawned] == ["running"]
