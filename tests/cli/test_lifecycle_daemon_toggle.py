"""Daemon process semantics for the enable/disable lifecycle commands."""
from __future__ import annotations

import io
from types import SimpleNamespace

import pytest

from daecore.cli import daemon_commands, exit_codes
from tests.term.shape import terminal_screen


class _ColorTTY(io.StringIO):
    encoding = "utf-8"

    def isatty(self):
        return True


def _args(tmp_path, *, scope="user", dry_run=False):
    return SimpleNamespace(
        project_root=tmp_path,
        scope=scope,
        dry_run=dry_run,
        reason=None,
    )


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
        "daecore.sentinel.lifecycle.is_disabled",
        lambda **_kwargs: True,
    )
    monkeypatch.setattr(
        "daecore.sentinel.lifecycle.disable",
        lambda **_kwargs: [_sentinel_result(tmp_path, status="created")],
    )
    monkeypatch.setattr(
        daemon_commands,
        "_stop_daemon_for_lifecycle",
        lambda: calls.append("stop") or _daemon_result("stopped"),
        raising=False,
    )

    code = daemon_commands.cmd_disable(_args(tmp_path))

    assert code == exit_codes.OK
    assert calls == ["stop"]
    assert "disabled; daemon stopped" in capsys.readouterr().out


def test_disable_user_noop_reconciles_daemon(tmp_path, monkeypatch):
    # The sentinel needing no change is not proof the daemon is actually
    # stopped: a prior `disable` could have written the sentinel and then
    # failed to stop the daemon. A same-scope no-op still has to verify (and
    # if needed repair) the daemon before reporting success.
    calls = []
    monkeypatch.setattr(
        "daecore.sentinel.lifecycle.disable",
        lambda **_kwargs: [_sentinel_result(tmp_path, status="noop")],
    )
    monkeypatch.setattr(
        daemon_commands,
        "_stop_daemon_for_lifecycle",
        lambda: calls.append("stop") or _daemon_result("stopped"),
        raising=False,
    )

    assert daemon_commands.cmd_disable(_args(tmp_path)) == exit_codes.OK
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
        "daecore.sentinel.lifecycle.is_disabled",
        lambda **_kwargs: True,
    )
    monkeypatch.setattr(
        "daecore.sentinel.lifecycle.disable",
        lambda **_kwargs: [_sentinel_result(tmp_path, status="noop")],
    )
    monkeypatch.setattr(
        daemon_commands,
        "_stop_daemon_for_lifecycle",
        lambda: _daemon_result("error", "daemon remained reachable"),
        raising=False,
    )

    code = daemon_commands.cmd_disable(_args(tmp_path))

    rendered = capsys.readouterr().out
    assert code == exit_codes.FAILED
    assert "lifecycle:" not in rendered
    assert "daemon reconciliation failed" in rendered
    assert "daemon remained reachable" in rendered


def test_disable_project_transition_does_not_touch_singleton_daemon(
    tmp_path, monkeypatch,
):
    calls = []
    monkeypatch.setattr(
        "daecore.sentinel.lifecycle.disable",
        lambda **_kwargs: [
            _sentinel_result(tmp_path, status="created", scope="project")
        ],
    )
    monkeypatch.setattr(
        daemon_commands,
        "_stop_daemon_for_lifecycle",
        lambda: calls.append("stop") or _daemon_result("stopped"),
        raising=False,
    )

    assert daemon_commands.cmd_disable(
        _args(tmp_path, scope="project")
    ) == exit_codes.OK
    assert calls == []


def test_disable_project_noop_does_not_touch_daemon(tmp_path, monkeypatch):
    # Project scope never owns the singleton daemon, so a project-only no-op
    # must stay quiet on the daemon leg too — reconciliation is scoped to
    # 'user'/'all', not blanket "any no-op".
    calls = []
    monkeypatch.setattr(
        "daecore.sentinel.lifecycle.disable",
        lambda **_kwargs: [
            _sentinel_result(tmp_path, status="noop", scope="project")
        ],
    )
    monkeypatch.setattr(
        daemon_commands,
        "_stop_daemon_for_lifecycle",
        lambda: calls.append("stop") or _daemon_result("stopped"),
        raising=False,
    )

    assert daemon_commands.cmd_disable(
        _args(tmp_path, scope="project")
    ) == exit_codes.OK
    assert calls == []


def test_enable_user_transition_starts_daemon(tmp_path, monkeypatch, capsys):
    calls = []
    monkeypatch.setattr(
        "daecore.sentinel.lifecycle.is_disabled",
        lambda **_kwargs: False,
    )
    monkeypatch.setattr(
        "daecore.sentinel.lifecycle.enable",
        lambda **_kwargs: [_sentinel_result(tmp_path, status="removed")],
    )
    monkeypatch.setattr(
        daemon_commands,
        "_start_daemon_for_lifecycle",
        lambda: calls.append("start") or _daemon_result("started"),
        raising=False,
    )

    code = daemon_commands.cmd_enable(_args(tmp_path))

    assert code == exit_codes.OK
    assert calls == ["start"]
    assert "enabled; daemon healthy" in capsys.readouterr().out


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
            "Remove disabled state",
            "Start daemon",
            "started",
            "enabled; daemon healthy",
        ),
        (
            "disable",
            "created",
            False,
            "Create disabled state",
            "Stop daemon",
            "stopped",
            "disabled; daemon stopped",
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
    monkeypatch.setattr(daemon_commands.sys, "stdout", stream)
    monkeypatch.setattr(
        "daecore.sentinel.lifecycle.is_disabled",
        lambda **_kwargs: sentinel_disabled,
    )

    def sentinel_transition(**_kwargs):
        visible = terminal_screen(stream.getvalue())
        assert len([row for row in visible if row.startswith("│")]) == 1
        assert sentinel_stage in visible[-1]
        return [_sentinel_result(tmp_path, status=sentinel_status)]

    def daemon_transition():
        visible = terminal_screen(stream.getvalue())
        assert len([row for row in visible if row.startswith("│")]) == 1
        assert daemon_stage in visible[-1]
        return _daemon_result(daemon_status)

    monkeypatch.setattr(
        f"daecore.sentinel.lifecycle.{verb}",
        sentinel_transition,
    )
    monkeypatch.setattr(
        daemon_commands,
        f"_{'start' if verb == 'enable' else 'stop'}_daemon_for_lifecycle",
        daemon_transition,
    )

    handler = getattr(daemon_commands, f"cmd_{verb}")
    assert handler(_args(tmp_path)) == exit_codes.OK

    visible = terminal_screen(stream.getvalue())
    assert len(visible) == 2
    assert f"daecore {verb}" in visible[0]
    assert final_detail in visible[1]
    assert str(tmp_path) not in "\n".join(visible)
    assert sentinel_stage not in "\n".join(visible)
    assert daemon_stage not in "\n".join(visible)


def test_enable_user_noop_reconciles_daemon(tmp_path, monkeypatch):
    # Symmetric with the disable case: a no-op `enable` on the sentinel does
    # not prove the daemon is actually running, so it must still be checked
    # (and restarted if a prior `enable` left it down).
    calls = []
    monkeypatch.setattr(
        "daecore.sentinel.lifecycle.enable",
        lambda **_kwargs: [_sentinel_result(tmp_path, status="noop")],
    )
    monkeypatch.setattr(
        daemon_commands,
        "_start_daemon_for_lifecycle",
        lambda: calls.append("start") or _daemon_result("started"),
        raising=False,
    )

    assert daemon_commands.cmd_enable(_args(tmp_path)) == exit_codes.OK
    assert calls == ["start"]


def test_enable_project_transition_does_not_touch_singleton_daemon(
    tmp_path, monkeypatch,
):
    calls = []
    monkeypatch.setattr(
        "daecore.sentinel.lifecycle.enable",
        lambda **_kwargs: [
            _sentinel_result(tmp_path, status="removed", scope="project")
        ],
    )
    monkeypatch.setattr(
        daemon_commands,
        "_start_daemon_for_lifecycle",
        lambda: calls.append("start") or _daemon_result("started"),
        raising=False,
    )

    assert daemon_commands.cmd_enable(
        _args(tmp_path, scope="project")
    ) == exit_codes.OK
    assert calls == []


def test_daemon_transition_failure_makes_command_fail(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(
        "daecore.sentinel.lifecycle.disable",
        lambda **_kwargs: [_sentinel_result(tmp_path, status="created")],
    )
    monkeypatch.setattr(
        daemon_commands,
        "_stop_daemon_for_lifecycle",
        lambda: _daemon_result("error", "daemon remained reachable"),
        raising=False,
    )

    code = daemon_commands.cmd_disable(_args(tmp_path))

    assert code == exit_codes.FAILED
    assert "daemon remained reachable" in capsys.readouterr().out


def test_disable_dry_run_never_touches_daemon(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(
        "daecore.sentinel.lifecycle.disable",
        lambda **_kwargs: [_sentinel_result(tmp_path, status="dry-run-create")],
    )
    monkeypatch.setattr(
        daemon_commands,
        "_stop_daemon_for_lifecycle",
        lambda: calls.append("stop") or _daemon_result("stopped"),
        raising=False,
    )

    assert daemon_commands.cmd_disable(
        _args(tmp_path, dry_run=True)
    ) == exit_codes.OK
    assert calls == []


def test_stop_helper_drains_owned_daemon_under_lifecycle_lease(
    tmp_path, monkeypatch,
):
    from daecore.daemon import lifecycle_gate
    from daecore.scripts import mcp_launcher

    released = []
    lease = SimpleNamespace(release=lambda: released.append(True))
    monkeypatch.setattr(
        lifecycle_gate,
        "acquire_lifecycle_lease",
        lambda *_args, **_kwargs: SimpleNamespace(lease=lease, decision=None),
    )
    monkeypatch.setattr(
        mcp_launcher,
        "_resolve_daemon_url",
        lambda: ("http://127.0.0.1:7424/mcp", "127.0.0.1", 7424, False),
    )
    monkeypatch.setattr(mcp_launcher, "_tcp_alive", lambda *_args, **_kwargs: True)
    monkeypatch.setattr(
        mcp_launcher, "_read_daemon_health", lambda *_args: {"service": "daecore"}
    )
    monkeypatch.setattr(mcp_launcher, "_health_claims_daecore", lambda _health: True)
    monkeypatch.setattr(mcp_launcher, "_pidfile_claims_daemon", lambda *_args: True)
    monkeypatch.setattr(mcp_launcher, "_request_daemon_replace", lambda *_args: True)
    monkeypatch.setattr(mcp_launcher, "_pidfile_daemon_pid", lambda *_args: 4242)
    monkeypatch.setattr(mcp_launcher, "_terminate_pid", lambda pid: pid == 4242)
    monkeypatch.setattr(mcp_launcher, "_wait_for_tcp_down", lambda *_args: True)
    monkeypatch.setattr(mcp_launcher, "_pidfile_path", lambda: tmp_path / "daemon.pid")

    result = daemon_commands._stop_daemon_for_lifecycle()

    assert result.status == "stopped"
    assert released == [True]


def test_start_helper_spawns_and_verifies_daemon(monkeypatch):
    from daecore.daemon import spawn_guard
    from daecore.scripts import mcp_launcher

    monkeypatch.setattr(spawn_guard, "daemon_spawn_refusal", lambda: None)
    monkeypatch.setattr(
        mcp_launcher,
        "_resolve_daemon_url",
        lambda: ("http://127.0.0.1:7424/mcp", "127.0.0.1", 7424, False),
    )
    monkeypatch.setattr(
        mcp_launcher, "_daemon_alive_and_trusted", lambda *_args, **_kwargs: False
    )
    monkeypatch.setattr(mcp_launcher, "_tcp_alive", lambda *_args, **_kwargs: False)
    monkeypatch.setattr(
        mcp_launcher, "_spawn_and_wait_with_backoff", lambda *_args: True
    )

    result = daemon_commands._start_daemon_for_lifecycle()

    assert result.status == "started"
