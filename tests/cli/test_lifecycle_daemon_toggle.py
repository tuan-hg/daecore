"""Daemon process semantics for the enable/disable lifecycle commands."""
from __future__ import annotations

import io
import json
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

import daecore.cli.commands.lifecycle as lifecycle_commands
import daecore.daemon.disable as daemon_control
import daecore.daemon_process.stop as daemon_stop
from daecore import exit_codes
from daecore.relay_support import processes
from daecore.relay_support.protocol import PIDFILE_SCHEMA
from tests._helpers.broken_stream import full_stderr_pipe
from tests.term.shape import closing_verdicts, shape, terminal_screen


def _pidfile_fixture(pid, **fields):
    return json.dumps({'schema': PIDFILE_SCHEMA, 'state': 'running', 'pid': pid, **fields})


class _ColorTTY(io.StringIO):
    encoding = "utf-8"

    def isatty(self):
        return True


def _args(tmp_path):
    return SimpleNamespace(project_root=tmp_path)


def _switched(tmp_path, status):
    """What writing or removing the off switch answers."""
    return [SimpleNamespace(status=status, scope="user", target_path=tmp_path / ".daecore" / "disabled",
                            detail="access denied")]


def _daemon_result(status, detail="test daemon result"):
    return SimpleNamespace(status=status, detail=detail)


def _shown(capsys) -> tuple[list[str], list[str]]:
    """The closing line and the problem rows, without their times."""
    out, err = capsys.readouterr()
    return closing_verdicts(out), shape(err)


_REFUSED = "Your agents' requests are refused until `daecore enable`"
_OFF = "It is turned off: agents' requests are refused, and nothing starts it"


@pytest.mark.parametrize(("switch", "daemon", "code", "closing"), [
    ("created", "stopped", exit_codes.OK, f"Daecore disabled — {_REFUSED}"),
    ("created", "absent", exit_codes.OK, f"Daecore disabled — {_REFUSED}"),
    # An earlier run can have written the switch and then failed to stop Daecore.
    ("noop", "stopped", exit_codes.OK, f"Daecore disabled — {_REFUSED}"),
    ("noop", "absent", exit_codes.OK, "Daecore is already disabled — Nothing changed"),
    # A process that does not prove to be Daecore is left alone, and automation must see that.
    ("created", "unowned", exit_codes.DRIFT, "Daecore disabled — Test daemon result"),
    ("noop", "unowned", exit_codes.DRIFT, "Daecore disabled — Test daemon result"),
])
def test_disable_always_stops_daecore_and_names_the_result(tmp_path, monkeypatch, capsys, switch, daemon, code, closing):
    calls = []
    monkeypatch.setattr("daecore.enablement.disable", lambda **_kwargs: _switched(tmp_path, switch))
    monkeypatch.setattr(daemon_control, 'stop_disabled_daemon', lambda: calls.append("stop") or _daemon_result(daemon))

    assert lifecycle_commands.cmd_disable(_args(tmp_path)) == code
    assert calls == ["stop"]
    out, err = capsys.readouterr()
    [shown] = closing_verdicts(out)
    assert shown.lower() == closing.lower()
    assert (out.count("\n"), err) == (1, "")


@pytest.mark.parametrize(("switch", "daemon", "row"), [
    ("noop", "error", "FAIL Daecore did not stop — daemon remained reachable"),
    ("created", "error", "FAIL Daecore did not stop — daemon remained reachable"),
    ("error", "stopped", "FAIL Daecore could not be turned off — {switch}: access denied"),
])
def test_a_disable_that_fails_tells_its_cause_once_and_how_the_switch_stands(
    tmp_path, monkeypatch, capsys, switch, daemon, row,
):
    calls = []
    monkeypatch.setattr("daecore.enablement.disable", lambda **_kwargs: _switched(tmp_path, switch))
    monkeypatch.setattr("daecore.enablement.sentinel_state", lambda **_kwargs: "disabled")
    monkeypatch.setattr(daemon_control, 'stop_disabled_daemon',
                        lambda: calls.append("stop") or _daemon_result(daemon, "daemon remained reachable"))

    assert lifecycle_commands.cmd_disable(_args(tmp_path)) == exit_codes.FAILED
    # A switch that could not be written stops Daecore all the same.
    assert calls == ["stop"]
    [shown], problems = _shown(capsys)
    assert problems == [row.format(switch=tmp_path / ".daecore" / "disabled")]
    assert shown == f"{row.split(' — ')[0].removeprefix('FAIL ')} — {_OFF[0].lower()}{_OFF[1:]}"


@pytest.mark.parametrize("switch", ["removed", "noop"])
def test_enable_restarts_through_the_shared_restart_command(tmp_path, monkeypatch, capsys, switch):
    calls = []
    monkeypatch.setattr("daecore.enablement.enable", lambda **_kwargs: calls.append("enable") or _switched(tmp_path, switch))
    monkeypatch.setattr("daecore.enablement.sentinel_state", lambda **_kwargs: "enabled")

    def restart(_args, *, flow):
        assert calls == ["enable"]
        calls.append("restart")
        flow.stage('apply', 'Starting Daecore')
        return exit_codes.OK

    monkeypatch.setattr('daecore.cli.commands.restart.cmd_restart', restart)

    assert lifecycle_commands.cmd_enable(_args(tmp_path)) == exit_codes.OK
    assert calls == ["enable", "restart"]
    assert _shown(capsys) == (["Daecore enabled — open agent sessions reconnect by themselves"], [])


@pytest.mark.parametrize(("verb", "switching", "acting", "closing"), [
    ("enable", "Turning Daecore on", "Restarting", "Daecore enabled · 0.0s — open agent sessions reconnect by themselves"),
    ("disable", "Turning Daecore off", "Stopping Daecore",
     "Daecore disabled · 0.0s — your agents' requests are refused until daecore enable"),
])
def test_a_toggle_is_one_live_row_that_becomes_one_result_line(tmp_path, monkeypatch, verb, switching, acting, closing):
    stream = _ColorTTY()
    monkeypatch.setenv("FORCE_COLOR", "1")
    monkeypatch.setenv("COLUMNS", "120")
    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.setattr(sys, "stdout", stream)
    monkeypatch.setattr("daecore.enablement.sentinel_state", lambda **_kwargs: "enabled")
    # The row stands from the first second of a command on.
    monkeypatch.setattr("daecore.term.live_row.appear_at", lambda _since: 0.0)

    def visible(label):
        [row] = terminal_screen(stream.getvalue())
        assert label in row

    def switch(**_kwargs):
        visible(switching)
        return _switched(tmp_path, "removed" if verb == "enable" else "created")

    def restart(_args, *, flow):
        flow.stage('apply', acting)
        visible(acting)
        return exit_codes.OK

    monkeypatch.setattr(f"daecore.enablement.{verb}", switch)
    monkeypatch.setattr('daecore.cli.commands.restart.cmd_restart', restart)
    monkeypatch.setattr(daemon_control, 'stop_disabled_daemon', lambda: visible(acting) or _daemon_result("stopped"))

    assert getattr(lifecycle_commands, f"cmd_{verb}")(_args(tmp_path)) == exit_codes.OK
    [result] = terminal_screen(stream.getvalue())
    assert re.sub(r'· [\d.]+s', '· 0.0s', result) == f"✓ {closing}"


def test_enable_whose_restart_fails_adds_only_how_the_switch_stands(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr("daecore.enablement.enable", lambda **_kwargs: _switched(tmp_path, "noop"))
    monkeypatch.setattr("daecore.enablement.sentinel_state", lambda **_kwargs: "enabled")
    monkeypatch.setattr('daecore.cli.commands.restart.cmd_restart', lambda *_a, **_k: exit_codes.FAILED)

    assert lifecycle_commands.cmd_enable(_args(tmp_path)) == exit_codes.FAILED
    [shown], problems = _shown(capsys)
    # Restart has told its own failure.
    assert problems == [] and shown.startswith('Daecore did not start — it is turned on')


def test_enable_does_not_restart_when_the_switch_cannot_be_removed(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr("daecore.enablement.enable", lambda **_kwargs: _switched(tmp_path, "error"))
    monkeypatch.setattr('daecore.cli.commands.restart.cmd_restart',
                        lambda *_a, **_k: pytest.fail('restart ran although the switch still stands'))

    assert lifecycle_commands.cmd_enable(_args(tmp_path)) == exit_codes.FAILED
    [_shown_line], [problem] = _shown(capsys)
    assert problem.startswith('FAIL Daecore could not be turned on — ') and problem.endswith(': access denied')


def test_enable_preserves_a_concurrent_disable_before_restart(
    tmp_path, monkeypatch, capsys, control_plane_authority,
):
    from daecore import enablement as lifecycle
    from daecore.daemon import trust

    lifecycle.disable(scope="user")

    def endpoint():
        # The real enable has removed the switch; a newer disable wins before
        # the real restart guard can inspect it. No daemon may be contacted.
        assert lifecycle.sentinel_state(scope="user") == "enabled"
        lifecycle.disable(scope="user")
        return "http://127.0.0.1:7424/mcp", "127.0.0.1", 7424, False

    monkeypatch.setattr(trust, "resolve_endpoint", endpoint)
    monkeypatch.setattr(trust, "daemon_health", lambda *_a, **_k: pytest.fail(
        "restart contacted a daemon after a concurrent disable",
    ))

    assert lifecycle_commands.cmd_enable(_args(tmp_path)) == exit_codes.FAILED
    assert lifecycle.sentinel_state(scope="user") == "disabled"
    [shown], [refused] = _shown(capsys)
    assert refused.startswith("FAIL Daecore cannot start now — ") and shown == f"Daecore did not start — i{_OFF[1:]}"


@pytest.mark.parametrize(("final_state", "standing"), [
    ("disabled", f"i{_OFF[1:]}"),
    ("indeterminate", "whether it is turned on could not be read; see `daecore status`"),
])
def test_enable_checks_the_switch_again_after_the_restart(tmp_path, monkeypatch, capsys, final_state, standing):
    from daecore import enablement as lifecycle

    state = ["enabled"]
    monkeypatch.setattr(lifecycle, "sentinel_state", lambda **_kw: state[0])
    monkeypatch.setattr(lifecycle, "enable", lambda **_kwargs: _switched(tmp_path, "removed"))

    def restart(_args, *, flow):
        state[0] = final_state
        return exit_codes.OK

    monkeypatch.setattr("daecore.cli.commands.restart.cmd_restart", restart)

    assert lifecycle_commands.cmd_enable(_args(tmp_path)) == exit_codes.FAILED
    assert _shown(capsys) == ([f"Daecore did not stay enabled — {standing}"], [])


def test_stop_helper_drains_owned_daemon_under_lifecycle_lease(
    tmp_path, monkeypatch,
):
    from daecore import lifecycle_gate
    from daecore.daemon import replacement, trust
    from daecore.relay_support import identity

    released = []
    lease = SimpleNamespace(release=lambda: released.append(True))
    monkeypatch.setattr(
        lifecycle_gate,
        "acquire_lifecycle_lease",
        lambda *_args, **_kwargs: SimpleNamespace(lease=lease, decision=None),
    )
    monkeypatch.setattr(
        trust,
        "resolve_endpoint",
        lambda: ("http://127.0.0.1:7424/mcp", "127.0.0.1", 7424, False),
    )
    monkeypatch.setattr(identity, "tcp_alive", lambda *_args, **_kwargs: True)
    monkeypatch.setattr(
        trust, "daemon_health", lambda *_args, **_kwargs: {"service": "daecore"}
    )
    monkeypatch.setattr(identity, "health_identifies_daecore", lambda _health: True)
    monkeypatch.setattr(
        replacement, "request_replacement", lambda *_args, **_kwargs: "accepted",
    )
    monkeypatch.setattr(
        trust, "owned_daemon_pid", lambda *_args, **_kwargs: 4242,
    )
    monkeypatch.setattr(replacement, "terminate", lambda pid, _start: pid == 4242)
    monkeypatch.setattr(replacement, "wait_for_endpoint_down", lambda *_args: True)
    monkeypatch.setattr(trust, "pidfile_path", lambda: tmp_path / "daemon.pid")

    result = daemon_control.stop_disabled_daemon()

    assert result.status == "stopped"
    assert released == [True]


def _stop_helper_seams(
    monkeypatch,
    tmp_path,
    *,
    tcp_alive=True,
    pid=4242,
    terminate_ok=True,
    tcp_down_ok=True,
    process_exit_ok=True,
    health_owned=True,
    drain='accepted',
):
    """Wire `_stop_daemon_for_lifecycle`'s launcher seams; return the call log."""
    from daecore import lifecycle_gate
    from daecore.daemon import replacement, trust
    from daecore.relay_support import identity

    calls: dict = {'tcp_down': []}
    lease = SimpleNamespace(release=lambda: calls.setdefault('released', True))
    monkeypatch.setattr(
        lifecycle_gate,
        "acquire_lifecycle_lease",
        lambda *_args, **_kwargs: SimpleNamespace(lease=lease, decision=None),
    )
    monkeypatch.setattr(
        trust,
        "resolve_endpoint",
        lambda: ("http://127.0.0.1:7424/mcp", "127.0.0.1", 7424, False),
    )
    monkeypatch.setattr(
        identity, "tcp_alive", lambda *_args, **_kwargs: tcp_alive
    )
    monkeypatch.setattr(
        trust, "daemon_health", lambda *_args, **_kwargs: {"service": "daecore"}
    )
    monkeypatch.setattr(
        identity, "health_identifies_daecore", lambda _health: health_owned,
    )
    monkeypatch.setattr(
        replacement,
        "request_replacement",
        lambda *_args, **_kwargs: (calls.setdefault("drained", True), drain)[1],
    )
    monkeypatch.setattr(
        trust, "owned_daemon_pid", lambda *_args, **_kwargs: pid,
    )
    def terminate(pid, _start):
        calls.setdefault('terminated', []).append(pid)
        return terminate_ok

    monkeypatch.setattr(replacement, "terminate", terminate)
    monkeypatch.setattr(
        replacement,
        "wait_for_endpoint_down",
        lambda *args: (calls['tcp_down'].append(args), tcp_down_ok)[1],
    )
    monkeypatch.setattr(processes, "wait_for_process_exit",
        lambda *args: (calls.setdefault('process_down', []).append(args),
                       process_exit_ok)[1],
    )
    monkeypatch.setattr(trust, "pidfile_path", lambda: tmp_path / "daemon.pid")
    return calls


def test_stop_helper_accepts_a_down_port_when_terminate_was_unconfirmed(
    tmp_path, monkeypatch,
):
    # The reported incident: TerminateProcess was issued, the loaded host did
    # not surface the exit inside the poll budget, and the daemon died moments
    # later. Success rests on the process exit being CONFIRMED under its own
    # wider budget, not on the port closing; the freed port only licenses the
    # second poll. Reported honestly as slow-to-exit rather than as a failure.
    (tmp_path / "daemon.pid").write_text(
        _pidfile_fixture(4242), encoding="utf-8",
    )
    calls = _stop_helper_seams(monkeypatch, tmp_path, terminate_ok=False)

    result = daemon_control.stop_disabled_daemon()

    assert result.status == "stopped"
    assert "is down" in result.detail
    assert "4242" in result.detail and "exited after" in result.detail
    assert not (tmp_path / "daemon.pid").exists()
    assert calls.get("released") is True
    # The degraded path must widen its budget, not reuse the window that just
    # lost the race.
    (probe,) = calls["tcp_down"]
    assert probe == (
        "127.0.0.1", 7424, daemon_control._DEGRADED_TCP_DOWN_TIMEOUT_SEC,
    )
    # ...and the pidfile unlink is licensed by a confirmed process exit.
    (exit_probe,) = calls["process_down"]
    assert exit_probe == (
        4242, daemon_control._DEGRADED_PROCESS_EXIT_TIMEOUT_SEC,
    )


def test_stop_helper_keeps_pidfile_and_errors_when_the_process_never_exits(
    tmp_path, monkeypatch,
):
    # Port freed, process stuck: reporting 'stopped' here would exit 0 with a
    # live daemon, and clearing the pidfile would discard the only remaining
    # handle on it. The stop must surface an error naming the pid.
    (tmp_path / "daemon.pid").write_text(
        _pidfile_fixture(4242), encoding="utf-8",
    )
    calls = _stop_helper_seams(
        monkeypatch, tmp_path, terminate_ok=False, process_exit_ok=False,
    )

    result = daemon_control.stop_disabled_daemon()

    assert result.status == "error"
    assert "4242" in result.detail and "did not exit" in result.detail
    assert "pidfile was kept" in result.detail
    assert (tmp_path / "daemon.pid").exists()
    assert calls.get("released") is True


def test_stop_helper_refuses_before_drain_when_process_identity_changes(
    tmp_path, monkeypatch,
):
    # The pidfile/health pair passed the first check but changed before PID
    # capture. No drain or signal is safe after that race.

    pidfile = tmp_path / "daemon.pid"
    pidfile.write_text(
        _pidfile_fixture(4242, host='127.0.0.1', port=9999),
        "utf-8",
    )
    calls = _stop_helper_seams(
        monkeypatch, tmp_path, pid=None, tcp_down_ok=False,
    )
    monkeypatch.setattr(processes, "pid_is_alive", lambda _pid: True)

    result = daemon_control.stop_disabled_daemon()

    assert result.status == "unowned"
    assert "same Daecore process" in result.detail
    assert pidfile.exists()
    assert calls.get("released") is True
    assert "drained" not in calls
    assert "terminated" not in calls
    assert calls["tcp_down"] == [
        ("127.0.0.1", 7424, daemon_control._IDENTITY_SETTLE_TIMEOUT_SEC),
    ]
    assert "process_down" not in calls


def test_stop_helper_never_signals_from_health_identity_alone(
    tmp_path, monkeypatch,
):
    calls = _stop_helper_seams(
        monkeypatch,
        tmp_path,
        health_owned=True,
        pid=None,
        tcp_down_ok=False,
    )

    result = daemon_control.stop_disabled_daemon()

    assert result.status == "unowned"
    assert "same Daecore process" in result.detail
    assert "drained" not in calls
    assert "terminated" not in calls
    assert calls.get("released") is True


@pytest.mark.parametrize('drain,status', [('unproven', 'unowned'), ('refused', 'error')])
def test_stop_helper_preserves_the_process_and_releases_the_lease_when_drain_is_unsafe(
    tmp_path, monkeypatch, drain, status,
):
    pidfile = tmp_path / 'daemon.pid'
    pidfile.write_text('captured identity', encoding='utf-8')
    calls = _stop_helper_seams(monkeypatch, tmp_path, drain=drain, tcp_down_ok=False)

    result = daemon_control.stop_disabled_daemon()

    assert result.status == status
    assert 'left running' in result.detail
    assert 'terminated' not in calls
    assert calls['tcp_down'] == (
        [('127.0.0.1', 7424, daemon_control._IDENTITY_SETTLE_TIMEOUT_SEC)]
        if drain == 'unproven' else []
    )
    assert 'process_down' not in calls
    assert calls.get('released') is True
    assert pidfile.read_text(encoding='utf-8') == 'captured identity'


@pytest.mark.parametrize('alive,listening,expected', [
    (False, False, 'absent'), (True, False, 'unowned'), (False, True, 'unowned'),
])
def test_stop_helper_observes_exit_during_authentication_without_signalling(
    tmp_path, monkeypatch, alive, listening, expected,
):
    pidfile = tmp_path / 'daemon.pid'
    pidfile.write_text(_pidfile_fixture(4242), encoding='utf-8')
    calls = _stop_helper_seams(monkeypatch, tmp_path, drain='unproven',
                               tcp_down_ok=not listening, process_exit_ok=not alive)

    result = daemon_control.stop_disabled_daemon()

    assert result.status == expected
    assert 'terminated' not in calls
    assert calls['released'] is True
    # Losing authentication never licenses a signal or an identity-file write.
    assert pidfile.read_text(encoding='utf-8') == _pidfile_fixture(4242)


def test_stop_helper_captures_pid_before_drain_can_remove_pidfile(
    tmp_path, monkeypatch,
):
    """A graceful drain may return from ``run_http`` before worker threads exit.

    The daemon's main-thread cleanup removes ``daemon.pid`` in that window.  A
    lifecycle stop must therefore capture the owned process identity *before*
    requesting drain, then require that captured process to exit.  Treating a
    now-missing pidfile as proof of shutdown is the production race that left a
    headless watcher process alive after ``daecore disable``.
    """
    from daecore.daemon import replacement, trust

    pidfile = tmp_path / "daemon.pid"
    pidfile.write_text(
        '{"pid": 4242, "host": "127.0.0.1", "port": 7424}',
        encoding="utf-8",
    )
    calls = _stop_helper_seams(
        monkeypatch,
        tmp_path,
        terminate_ok=False,
        process_exit_ok=False,
    )
    drained = False

    def _pid_before_drain(_host, _port, **_kwargs):
        return 4242 if not drained else None

    def _drain(_host, _port, *, expected_pid):
        nonlocal drained
        assert expected_pid == 4242
        drained = True
        pidfile.unlink()
        return "accepted"

    monkeypatch.setattr(trust, "owned_daemon_pid", _pid_before_drain)
    monkeypatch.setattr(replacement, "request_replacement", _drain)

    result = daemon_control.stop_disabled_daemon()

    assert result.status == "error"
    assert "4242" in result.detail and "did not exit" in result.detail
    assert calls["process_down"] == [
        (4242, daemon_control._DEGRADED_PROCESS_EXIT_TIMEOUT_SEC)
    ]
    # The drain removed the ordinary pidfile, so the controller must restore a
    # durable recovery identity instead of losing its only handle on the live
    # process — written through the one schema-aware writer so every
    # classified reader trusts it.
    recovered = json.loads(pidfile.read_text(encoding="utf-8"))
    assert recovered == {
        "schema": 3,
        "host": "127.0.0.1",
        "pid": 4242,
        "port": 7424,
        "state": "shutdown-incomplete",
    }


def test_running_daemon_observes_user_disable_and_exits_after_drain(
    tmp_path, monkeypatch,
):
    """The sentinel is a live kill switch, not only a future spawn guard."""
    from daecore.daemon import drain

    pidfile = tmp_path / "daemon.pid"
    pidfile.write_text(
        _pidfile_fixture(os.getpid()),
        encoding="utf-8",
    )
    calls: list[object] = []

    controller = SimpleNamespace(
        request_drain=lambda: calls.append("request") or True,
        wait_for_drain=lambda: calls.append("wait") or drain.DrainState.DRAINED,
    )
    monkeypatch.setattr(drain, "get_controller", lambda: controller)
    monkeypatch.setattr(
        "daecore.enablement.sentinel_state",
        lambda **_kwargs: "disabled",
    )

    def _exit(code):
        calls.append(("exit", code))
        raise RuntimeError("test exit")

    with pytest.raises(RuntimeError, match="test exit"):
        daemon_stop.shutdown_daemon_if_lifecycle_fenced(
            pidfile,
            exit_process=_exit,
        )

    assert calls == ["request", "wait", ("exit", 0)]
    assert not pidfile.exists()


def test_lifecycle_shutdown_removes_pidfile_and_exits_with_a_full_stderr_pipe(tmp_path, monkeypatch):
    from daecore.daemon import drain, quiescence

    pidfile = tmp_path / 'daemon.pid'
    pidfile.write_text(_pidfile_fixture(os.getpid()), encoding='utf-8')
    controller = drain.DrainController()
    monkeypatch.setattr(drain, 'get_controller', lambda: controller)
    monkeypatch.setattr(quiescence, 'get_quiescence_controller', quiescence.MaintenanceQuiescenceController)
    monkeypatch.setattr('daecore.enablement.sentinel_state', lambda **_kwargs: 'disabled')
    exits = []
    with ThreadPoolExecutor(max_workers=1) as worker:
        with full_stderr_pipe(monkeypatch):
            future = worker.submit(daemon_stop.shutdown_daemon_if_lifecycle_fenced, pidfile,
                                   exit_process=exits.append)
            assert future.result(timeout=1) is True
            assert not pidfile.exists()
            assert exits == [0]


def test_stop_helper_confirmed_terminate_skips_the_process_exit_poll(
    tmp_path, monkeypatch,
):
    calls = _stop_helper_seams(monkeypatch, tmp_path)

    result = daemon_control.stop_disabled_daemon()

    assert result.status == "stopped"
    assert "process_down" not in calls


@pytest.mark.parametrize('stderr_state', ['open', 'closed', 'broken-pipe', 'missing'])
def test_unreadable_lifecycle_note_does_not_interrupt_the_next_tick(
    tmp_path, monkeypatch, capsys, stderr_state,
):
    import sys

    from tests._helpers.broken_stream import BrokenStream

    states = iter(['enabled', 'indeterminate', 'enabled', 'indeterminate', 'enabled'])
    monkeypatch.setattr('daecore.enablement.sentinel_state', lambda **_kw: next(states))
    with monkeypatch.context() as streams:
        if stderr_state != 'open':
            streams.setattr(sys, 'stderr', {
                'closed': BrokenStream(ValueError('closed stderr')),
                'broken-pipe': BrokenStream(BrokenPipeError('broken stderr')),
                'missing': None,
            }[stderr_state])
        for _ in range(5):
            assert daemon_stop.shutdown_daemon_if_lifecycle_fenced(
                tmp_path / 'daemon.pid',
                exit_process=lambda _code: pytest.fail('an unreadable sentinel cannot exit'),
            ) is False
    captured = capsys.readouterr()
    assert captured.out == ''
    if stderr_state == 'open':
        assert captured.err.count('lifecycle sentinel unreadable') == 2
        assert captured.err.count('background mutations stay fenced until it can be read') == 2
    else:
        assert captured.err == ''


def test_stop_helper_errors_naming_both_facts_when_the_port_stays_bound(
    tmp_path, monkeypatch,
):
    calls = _stop_helper_seams(
        monkeypatch, tmp_path, terminate_ok=False, tcp_down_ok=False,
    )

    result = daemon_control.stop_disabled_daemon()

    assert result.status == "error"
    assert "did not exit" in result.detail
    assert "still reachable" in result.detail
    assert "4242" in result.detail
    assert calls.get("released") is True


def test_stop_helper_confirmed_terminate_keeps_the_default_probe_budget(
    tmp_path, monkeypatch,
):
    # Kills a mutant that widens the wait unconditionally: only the degraded
    # path pays the longer wall-clock cost.
    calls = _stop_helper_seams(monkeypatch, tmp_path)

    result = daemon_control.stop_disabled_daemon()

    assert result.status == "stopped"
    assert "tearing down" not in result.detail
    assert calls["tcp_down"] == [("127.0.0.1", 7424)]


def test_stop_helper_clears_a_stale_pidfile_when_the_daemon_is_absent(
    tmp_path, monkeypatch,
):
    # A pidfile outliving its daemon is poison: pids are reused, so a later
    # lifecycle command can read it, find the recycled pid alive, and treat an
    # unrelated process as the daemon.

    pidfile = tmp_path / "daemon.pid"
    pidfile.write_text(
        _pidfile_fixture(4242, host='127.0.0.1', port=7424),
        "utf-8",
    )
    _stop_helper_seams(monkeypatch, tmp_path, tcp_alive=False)
    monkeypatch.setattr(processes, "pid_is_alive", lambda _pid: False)

    result = daemon_control.stop_disabled_daemon()

    assert result.status == "absent"
    assert not pidfile.exists()


def test_stop_helper_leaves_a_pidfile_whose_process_still_runs(
    tmp_path, monkeypatch,
):
    # Only a pid PROVEN dead may be cleared. A live process behind an
    # unreachable port is a diagnosis an operator still needs.

    pidfile = tmp_path / "daemon.pid"
    pidfile.write_text(
        _pidfile_fixture(4242, host='127.0.0.1', port=7424),
        "utf-8",
    )
    _stop_helper_seams(monkeypatch, tmp_path, tcp_alive=False)
    monkeypatch.setattr(processes, "pid_is_alive", lambda _pid: True)

    result = daemon_control.stop_disabled_daemon()

    assert result.status == "absent"
    assert pidfile.exists()


def test_stop_helper_leaves_a_pre_schema_pidfile_untouched(tmp_path, monkeypatch):
    # A pidfile from a daemon older than the versioned contract is not a
    # record: no reader adopts its pid or endpoint, so the recycled-pid hazard
    # the clearing rule exists for cannot arise, and an unreadable document is
    # left exactly as found rather than deleted on a guess.

    pidfile = tmp_path / "daemon.pid"
    pidfile.write_text('{"pid": 4242, "host": "127.0.0.1", "port": 7424}', "utf-8")
    _stop_helper_seams(monkeypatch, tmp_path, tcp_alive=False)
    monkeypatch.setattr(processes, "pid_is_alive",
        lambda _pid: pytest.fail("a pre-schema pidfile must not name a process"),
    )

    result = daemon_control.stop_disabled_daemon()

    assert result.status == "absent"
    assert pidfile.exists()
