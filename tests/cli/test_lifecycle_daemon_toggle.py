"""Daemon process semantics for the enable/disable lifecycle commands."""
from __future__ import annotations

import io
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

import daecore.cli.commands.lifecycle as lifecycle_commands
import daecore.daemon.disable as daemon_control
import daecore.daemon.serve as daemon_serve
from daecore import exit_codes
from daecore.relay_support.protocol import PIDFILE_SCHEMA
from tests._helpers.broken_stream import full_stderr_pipe
from tests.term.shape import terminal_screen


def _pidfile_fixture(pid, **fields):
    return json.dumps({'schema': PIDFILE_SCHEMA, 'state': 'running', 'pid': pid, **fields})


class _ColorTTY(io.StringIO):
    encoding = "utf-8"

    def isatty(self):
        return True


def _args(tmp_path, *, scope="user"):
    return SimpleNamespace(project_root=tmp_path, scope=scope)


def _sentinel_result(tmp_path, *, status, scope="user"):
    return SimpleNamespace(
        status=status,
        scope=scope,
        target_path=tmp_path / ".daecore" / "disabled",
        detail="test lifecycle result",
    )


def _daemon_result(status, detail="test daemon result"):
    return SimpleNamespace(status=status, detail=detail)


def test_disable_user_transition_stops_daemon(tmp_path, monkeypatch, capsys):
    calls = []
    monkeypatch.setattr(
        "daecore.enablement.is_disabled",
        lambda **_kwargs: True,
    )
    monkeypatch.setattr(
        "daecore.enablement.disable",
        lambda **_kwargs: [_sentinel_result(tmp_path, status="created")],
    )
    monkeypatch.setattr(
        daemon_control,
        'stop_disabled_daemon',
        lambda: calls.append("stop") or _daemon_result("stopped"),
        raising=False,
    )

    code = lifecycle_commands.cmd_disable(_args(tmp_path))

    assert code == exit_codes.OK
    assert calls == ["stop"]
    assert "disabled; Daecore stopped" in capsys.readouterr().out


def test_disable_user_noop_reconciles_daemon(tmp_path, monkeypatch):
    # The sentinel needing no change is not proof the daemon is actually
    # stopped: a prior `disable` could have written the sentinel and then
    # failed to stop the daemon. A same-scope no-op still has to verify (and
    # if needed repair) the daemon before reporting success.
    calls = []
    monkeypatch.setattr(
        "daecore.enablement.disable",
        lambda **_kwargs: [_sentinel_result(tmp_path, status="noop")],
    )
    monkeypatch.setattr(
        daemon_control,
        'stop_disabled_daemon',
        lambda: calls.append("stop") or _daemon_result("stopped"),
        raising=False,
    )

    assert lifecycle_commands.cmd_disable(_args(tmp_path)) == exit_codes.OK
    assert calls == ["stop"]


def test_disable_user_noop_daemon_reconciliation_failure_fails_command(
    tmp_path, monkeypatch, capsys,
):
    # This is the reported scenario end to end: a prior `disable` already
    # wrote the sentinel (so `is_disabled` reports the target state and the
    # pre-check finds no expected transition), and a retry lands on the
    # flat no-op path -- `_reconcile_daemon_for_noop` -> the
    # `_render_lifecycle_results` error branch, NOT the `_run_lifecycle_transition`
    # rail. Forcing `is_disabled` True pins that path; without it the test
    # would take the already-covered rail-error path instead.
    monkeypatch.setattr(
        "daecore.enablement.is_disabled",
        lambda **_kwargs: True,
    )
    monkeypatch.setattr(
        "daecore.enablement.disable",
        lambda **_kwargs: [_sentinel_result(tmp_path, status="noop")],
    )
    monkeypatch.setattr(
        daemon_control,
        'stop_disabled_daemon',
        lambda: _daemon_result("error", "daemon remained reachable"),
        raising=False,
    )

    code = lifecycle_commands.cmd_disable(_args(tmp_path))

    rendered = capsys.readouterr().out
    assert code == exit_codes.FAILED
    assert "  Disable Daecore\n" not in rendered
    assert "Daecore shutdown failed" in rendered
    assert "reconciliation" not in rendered
    assert "daemon remained reachable" in rendered


def test_disable_project_transition_does_not_touch_singleton_daemon(
    tmp_path, monkeypatch,
):
    calls = []
    monkeypatch.setattr(
        "daecore.enablement.disable",
        lambda **_kwargs: [
            _sentinel_result(tmp_path, status="created", scope="project")
        ],
    )
    monkeypatch.setattr(
        daemon_control,
        'stop_disabled_daemon',
        lambda: calls.append("stop") or _daemon_result("stopped"),
        raising=False,
    )

    assert lifecycle_commands.cmd_disable(
        _args(tmp_path, scope="project")
    ) == exit_codes.OK
    assert calls == []


def test_disable_project_noop_does_not_touch_daemon(tmp_path, monkeypatch):
    # Project scope never owns the singleton daemon, so a project-only no-op
    # must stay quiet on the daemon leg too — reconciliation is scoped to
    # 'user'/'all', not blanket "any no-op".
    calls = []
    monkeypatch.setattr(
        "daecore.enablement.disable",
        lambda **_kwargs: [
            _sentinel_result(tmp_path, status="noop", scope="project")
        ],
    )
    monkeypatch.setattr(
        daemon_control,
        'stop_disabled_daemon',
        lambda: calls.append("stop") or _daemon_result("stopped"),
        raising=False,
    )

    assert lifecycle_commands.cmd_disable(
        _args(tmp_path, scope="project")
    ) == exit_codes.OK
    assert calls == []


@pytest.mark.parametrize("sentinel_status", ["removed", "noop"])
def test_enable_user_restarts_through_the_shared_restart_command(
    tmp_path, monkeypatch, capsys,
    sentinel_status,
):
    calls = []
    monkeypatch.setattr(
        "daecore.enablement.is_disabled",
        lambda **_kwargs: False,
    )
    monkeypatch.setattr(
        "daecore.enablement.enable",
        lambda **_kwargs: calls.append("enable") or [_sentinel_result(tmp_path, status=sentinel_status)],
    )

    def restart(_args, *, flow):
        assert calls == ["enable"]
        calls.append("restart")
        flow.stage('verify', 'Verifying Daecore health')
        return exit_codes.OK

    monkeypatch.setattr(
        'daecore.cli.commands.restart.cmd_restart', restart,
    )

    code = lifecycle_commands.cmd_enable(_args(tmp_path))

    assert code == exit_codes.OK
    assert calls == ["enable", "restart"]
    rendered = capsys.readouterr().out
    assert "enabled; Daecore is running and verified" in rendered
    assert "nothing changed" not in rendered


@pytest.mark.parametrize(
    (
        "verb",
        "sentinel_status",
        "sentinel_disabled",
        "sentinel_stage",
        "daemon_stage",
        "daemon_status",
        "final_detail",
    ),
    [
        (
            "enable",
            "removed",
            True,
            "Removing disabled state",
            "Restarting Daecore",
            "started",
            "enabled; Daecore is running and verified",
        ),
        (
            "disable",
            "created",
            False,
            "Creating disabled state",
            "Stopping Daecore",
            "stopped",
            "disabled; Daecore stopped",
        ),
    ],
)
def test_user_transition_morphs_one_live_row_into_compact_verdict(
    tmp_path,
    monkeypatch,
    verb,
    sentinel_status,
    sentinel_disabled,
    sentinel_stage,
    daemon_stage,
    daemon_status,
    final_detail,
):
    stream = _ColorTTY()
    monkeypatch.setenv("FORCE_COLOR", "1")
    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.setattr(sys, "stdout", stream)
    monkeypatch.setattr(
        "daecore.enablement.is_disabled",
        lambda **_kwargs: sentinel_disabled,
    )

    def sentinel_transition(**_kwargs):
        visible = terminal_screen(stream.getvalue())
        assert len(visible) == 1
        assert sentinel_stage in visible[0]
        return [_sentinel_result(tmp_path, status=sentinel_status)]

    def daemon_transition():
        visible = terminal_screen(stream.getvalue())
        assert len(visible) == 1
        assert daemon_stage in visible[0]
        return _daemon_result(daemon_status)

    monkeypatch.setattr(
        f"daecore.enablement.{verb}",
        sentinel_transition,
    )
    if verb == "enable":
        def restart(_args, *, flow):
            daemon_transition()
            return exit_codes.OK

        monkeypatch.setattr('daecore.cli.commands.restart.cmd_restart', restart)
    else:
        monkeypatch.setattr(
            daemon_control,
            'stop_disabled_daemon',
            daemon_transition,
        )

    handler = getattr(lifecycle_commands, f"cmd_{verb}")
    assert handler(_args(tmp_path)) == exit_codes.OK

    visible = terminal_screen(stream.getvalue())
    assert len(visible) == 1
    assert final_detail in visible[0]
    assert not visible[0].startswith(("┌", "│", "└"))
    assert str(tmp_path) not in "\n".join(visible)
    assert sentinel_stage not in "\n".join(visible)
    if daemon_stage is not None:
        assert daemon_stage not in "\n".join(visible)


def test_enable_restart_failure_reports_the_enabled_state(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(
        "daecore.enablement.enable",
        lambda **_kwargs: [_sentinel_result(tmp_path, status="noop")],
    )
    monkeypatch.setattr(
        'daecore.cli.commands.restart.cmd_restart',
        lambda *_a, **_k: exit_codes.FAILED,
    )

    assert lifecycle_commands.cmd_enable(_args(tmp_path)) == exit_codes.FAILED
    output = capsys.readouterr().out
    assert 'restart failed' in output
    assert 'disabled state is absent' in output
    assert 'Daecore restarted and verified' not in output


def test_enable_does_not_restart_when_the_disabled_state_cannot_be_removed(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "daecore.enablement.enable",
        lambda **_kwargs: [_sentinel_result(tmp_path, status="error")],
    )
    monkeypatch.setattr(
        'daecore.cli.commands.restart.cmd_restart',
        lambda *_a, **_k: pytest.fail('restart ran after sentinel removal failed'),
    )

    assert lifecycle_commands.cmd_enable(_args(tmp_path)) == exit_codes.FAILED


def test_enable_preserves_a_concurrent_disable_before_restart(
    tmp_path, monkeypatch, capsys, control_plane_authority,
):
    from daecore import enablement as lifecycle
    from daecore.daemon import process_control

    lifecycle.disable(scope="user")

    def endpoint():
        # The real enable has removed the fence; a newer disable wins before
        # the real restart guard can inspect it. No daemon may be contacted.
        assert lifecycle.sentinel_state(scope="user") == "enabled"
        lifecycle.disable(scope="user")
        return "http://127.0.0.1:7424/mcp", "127.0.0.1", 7424, False

    monkeypatch.setattr(process_control, "resolve_endpoint", endpoint)
    monkeypatch.setattr(process_control, "daemon_health", lambda *_a, **_k: pytest.fail(
        "restart contacted a daemon after a concurrent disable",
    ))

    assert lifecycle_commands.cmd_enable(_args(tmp_path)) == exit_codes.FAILED
    assert lifecycle.sentinel_state(scope="user") == "disabled"
    output = capsys.readouterr().out
    assert "startups are blocked" in output
    assert "startups are allowed" not in output
    assert "Daecore restarted and verified" not in output


@pytest.mark.parametrize("final_state", ["disabled", "indeterminate"])
def test_enable_checks_the_final_state_after_restart(tmp_path, monkeypatch, capsys, final_state):
    from daecore import enablement as lifecycle

    state = ["enabled"]
    monkeypatch.setattr(lifecycle, "sentinel_state", lambda **_kw: state[0])

    def restart(_args, *, flow):
        state[0] = final_state
        return exit_codes.OK

    monkeypatch.setattr("daecore.cli.commands.restart.cmd_restart", restart)

    assert lifecycle_commands.cmd_enable(_args(tmp_path)) == exit_codes.FAILED
    output = capsys.readouterr().out
    assert "Daecore restarted and verified" not in output
    assert "startups are allowed" not in output


def test_enable_project_transition_does_not_touch_singleton_daemon(
    tmp_path, monkeypatch,
):
    calls = []
    monkeypatch.setattr(
        "daecore.enablement.enable",
        lambda **_kwargs: [
            _sentinel_result(tmp_path, status="removed", scope="project")
        ],
    )
    assert lifecycle_commands.cmd_enable(
        _args(tmp_path, scope="project")
    ) == exit_codes.OK
    assert calls == []


def test_daemon_transition_failure_makes_command_fail(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(
        "daecore.enablement.disable",
        lambda **_kwargs: [_sentinel_result(tmp_path, status="created")],
    )
    monkeypatch.setattr(
        daemon_control,
        'stop_disabled_daemon',
        lambda: _daemon_result("error", "daemon remained reachable"),
        raising=False,
    )

    code = lifecycle_commands.cmd_disable(_args(tmp_path))

    assert code == exit_codes.FAILED
    assert "daemon remained reachable" in capsys.readouterr().out


def test_stop_helper_drains_owned_daemon_under_lifecycle_lease(
    tmp_path, monkeypatch,
):
    from daecore import lifecycle_gate
    from daecore.daemon import process_control as control
    from daecore.relay_support import identity

    released = []
    lease = SimpleNamespace(release=lambda: released.append(True))
    monkeypatch.setattr(
        lifecycle_gate,
        "acquire_lifecycle_lease",
        lambda *_args, **_kwargs: SimpleNamespace(lease=lease, decision=None),
    )
    monkeypatch.setattr(
        control,
        "resolve_endpoint",
        lambda: ("http://127.0.0.1:7424/mcp", "127.0.0.1", 7424, False),
    )
    monkeypatch.setattr(identity, "tcp_alive", lambda *_args, **_kwargs: True)
    monkeypatch.setattr(
        control, "daemon_health", lambda *_args, **_kwargs: {"service": "daecore"}
    )
    monkeypatch.setattr(identity, "health_identifies_daecore", lambda _health: True)
    monkeypatch.setattr(
        control, "request_replacement", lambda *_args, **_kwargs: "accepted",
    )
    monkeypatch.setattr(
        control, "owned_daemon_pid", lambda *_args, **_kwargs: 4242,
    )
    monkeypatch.setattr(control, "terminate", lambda pid, _start: pid == 4242)
    monkeypatch.setattr(control, "wait_for_endpoint_down", lambda *_args: True)
    monkeypatch.setattr(control, "pidfile_path", lambda: tmp_path / "daemon.pid")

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
    from daecore.daemon import process_control as control
    from daecore.relay_support import identity

    calls: dict = {'tcp_down': []}
    lease = SimpleNamespace(release=lambda: calls.setdefault('released', True))
    monkeypatch.setattr(
        lifecycle_gate,
        "acquire_lifecycle_lease",
        lambda *_args, **_kwargs: SimpleNamespace(lease=lease, decision=None),
    )
    monkeypatch.setattr(
        control,
        "resolve_endpoint",
        lambda: ("http://127.0.0.1:7424/mcp", "127.0.0.1", 7424, False),
    )
    monkeypatch.setattr(
        identity, "tcp_alive", lambda *_args, **_kwargs: tcp_alive
    )
    monkeypatch.setattr(
        control, "daemon_health", lambda *_args, **_kwargs: {"service": "daecore"}
    )
    monkeypatch.setattr(
        identity, "health_identifies_daecore", lambda _health: health_owned,
    )
    monkeypatch.setattr(
        control,
        "request_replacement",
        lambda *_args, **_kwargs: (calls.setdefault("drained", True), drain)[1],
    )
    monkeypatch.setattr(
        control, "owned_daemon_pid", lambda *_args, **_kwargs: pid,
    )
    def terminate(pid, _start):
        calls.setdefault('terminated', []).append(pid)
        return terminate_ok

    monkeypatch.setattr(control, "terminate", terminate)
    monkeypatch.setattr(
        control,
        "wait_for_endpoint_down",
        lambda *args: (calls['tcp_down'].append(args), tcp_down_ok)[1],
    )
    monkeypatch.setattr(
        control,
        "wait_for_process_exit",
        lambda *args: (calls.setdefault('process_down', []).append(args),
                       process_exit_ok)[1],
    )
    monkeypatch.setattr(control, "pidfile_path", lambda: tmp_path / "daemon.pid")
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
    from daecore.daemon import process_control as control

    pidfile = tmp_path / "daemon.pid"
    pidfile.write_text(
        _pidfile_fixture(4242, host='127.0.0.1', port=9999),
        "utf-8",
    )
    calls = _stop_helper_seams(
        monkeypatch, tmp_path, pid=None, tcp_down_ok=False,
    )
    monkeypatch.setattr(control, "process_alive", lambda _pid: True)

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
    from daecore.daemon import process_control as control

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

    monkeypatch.setattr(control, "owned_daemon_pid", _pid_before_drain)
    monkeypatch.setattr(control, "request_replacement", _drain)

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
        daemon_serve._shutdown_daemon_if_lifecycle_fenced(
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
            future = worker.submit(daemon_serve._shutdown_daemon_if_lifecycle_fenced, pidfile,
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
            assert daemon_serve._shutdown_daemon_if_lifecycle_fenced(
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
    from daecore.daemon import process_control as control

    pidfile = tmp_path / "daemon.pid"
    pidfile.write_text(
        _pidfile_fixture(4242, host='127.0.0.1', port=7424),
        "utf-8",
    )
    _stop_helper_seams(monkeypatch, tmp_path, tcp_alive=False)
    monkeypatch.setattr(control, "process_alive", lambda _pid: False)

    result = daemon_control.stop_disabled_daemon()

    assert result.status == "absent"
    assert not pidfile.exists()


def test_stop_helper_leaves_a_pidfile_whose_process_still_runs(
    tmp_path, monkeypatch,
):
    # Only a pid PROVEN dead may be cleared. A live process behind an
    # unreachable port is a diagnosis an operator still needs.
    from daecore.daemon import process_control as control

    pidfile = tmp_path / "daemon.pid"
    pidfile.write_text(
        _pidfile_fixture(4242, host='127.0.0.1', port=7424),
        "utf-8",
    )
    _stop_helper_seams(monkeypatch, tmp_path, tcp_alive=False)
    monkeypatch.setattr(control, "process_alive", lambda _pid: True)

    result = daemon_control.stop_disabled_daemon()

    assert result.status == "absent"
    assert pidfile.exists()


def test_stop_helper_leaves_a_pre_schema_pidfile_untouched(tmp_path, monkeypatch):
    # A pidfile from a daemon older than the versioned contract is not a
    # record: no reader adopts its pid or endpoint, so the recycled-pid hazard
    # the clearing rule exists for cannot arise, and an unreadable document is
    # left exactly as found rather than deleted on a guess.
    from daecore.daemon import process_control as control

    pidfile = tmp_path / "daemon.pid"
    pidfile.write_text('{"pid": 4242, "host": "127.0.0.1", "port": 7424}', "utf-8")
    _stop_helper_seams(monkeypatch, tmp_path, tcp_alive=False)
    monkeypatch.setattr(
        control, "process_alive",
        lambda _pid: pytest.fail("a pre-schema pidfile must not name a process"),
    )

    result = daemon_control.stop_disabled_daemon()

    assert result.status == "absent"
    assert pidfile.exists()


def test_disable_partial_failure_states_that_the_sentinel_already_holds(
    tmp_path, monkeypatch, capsys, control_plane_authority,
):
    # The sentinel leg runs first and is durable. A bare "daemon pid X did not
    # terminate" reads as "disable did not work" and invites a retry of
    # something already done, so the verdict has to name the half that holds.
    monkeypatch.setattr(
        "daecore.enablement.is_disabled",
        lambda **_kwargs: False,
    )
    monkeypatch.setattr(
        daemon_control,
        'stop_disabled_daemon',
        lambda: _daemon_result("error", "daemon pid 34584 did not terminate"),
        raising=False,
    )

    code = lifecycle_commands.cmd_disable(_args(tmp_path))

    rendered = capsys.readouterr().out
    assert code == exit_codes.FAILED
    assert "daemon pid 34584 did not terminate" in rendered
    assert "the disabled state is in place" in rendered
    assert "startups are blocked" in rendered
    assert "only the live shutdown is unconfirmed" in rendered


def test_disable_retry_partial_failure_also_states_the_sentinel_holds(
    tmp_path, monkeypatch, capsys, control_plane_authority,
):
    # The likelier path after the incident: the operator re-runs `disable`,
    # the sentinel needs no change, and only the daemon leg fails again. That
    # lands on the flat renderer, not the rail.
    monkeypatch.setattr(
        "daecore.enablement.is_disabled",
        lambda **_kwargs: True,
    )
    from daecore.enablement import disable

    disable(scope="user")
    monkeypatch.setattr(
        daemon_control,
        'stop_disabled_daemon',
        lambda: _daemon_result("error", "daemon remained reachable"),
        raising=False,
    )

    code = lifecycle_commands.cmd_disable(_args(tmp_path))

    rendered = capsys.readouterr().out
    assert code == exit_codes.FAILED
    assert "Daecore shutdown failed" in rendered
    assert "reconciliation" not in rendered
    assert "the disabled state is in place" in rendered


def test_sentinel_failure_does_not_claim_the_state_holds(
    tmp_path, monkeypatch, capsys,
):
    # Kills a mutant that appends the reassurance unconditionally: when the
    # sentinel write itself failed, nothing is fenced and saying so would be
    # the opposite of the lie this note exists to remove.
    monkeypatch.setattr(
        "daecore.enablement.is_disabled",
        lambda **_kwargs: False,
    )
    monkeypatch.setattr(
        "daecore.enablement.disable",
        lambda **_kwargs: [_sentinel_result(tmp_path, status="error")],
    )
    monkeypatch.setattr(
        daemon_control,
        'stop_disabled_daemon',
        lambda: _daemon_result("error", "daemon remained reachable"),
        raising=False,
    )

    code = lifecycle_commands.cmd_disable(_args(tmp_path))

    rendered = capsys.readouterr().out
    assert code == exit_codes.FAILED
    assert "the disabled state is in place" not in rendered
