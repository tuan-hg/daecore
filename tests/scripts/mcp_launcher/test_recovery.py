"""Launcher recovery, spawn ownership, and packaged-entry behavior."""
from __future__ import annotations

import json
import os
import runpy
import subprocess
import sys
import urllib.request
from pathlib import Path
from urllib.error import HTTPError, URLError

import pytest

from daecore import relay as mcp_relay
from tests.scripts.mcp_launcher._support import (
    ROOT,
    assert_action_hint,
    load_launcher,
)
from tests.scripts.mcp_launcher._support import pidfile_record as _pidfile_record

SOURCE_ENTRYPOINT = ROOT / "scripts" / "mcp_launcher.py"


def test_repo_root_launcher_delegates_to_the_packaged_entry(monkeypatch):
    entrypoint = (ROOT / "scripts" / "mcp_launcher.py").resolve()
    calls = []
    monkeypatch.setattr(
        "daecore.scripts.mcp_launcher.run_source_entrypoint",
        calls.append,
    )

    runpy.run_path(str(entrypoint), run_name="__main__")

    assert calls == [entrypoint]


def test_pidfile_claim_rejects_stale_runtime_fingerprint(monkeypatch, tmp_path):
    launcher = load_launcher(monkeypatch, tmp_path)
    config = tmp_path / "daecore.toml"

    monkeypatch.setattr(launcher, "_current_runtime_fingerprint", lambda: "current")
    monkeypatch.setattr(
        launcher,
        "_read_pidfile",
        lambda: _pidfile_record(
            {
                "pid": 123,
                "host": "127.0.0.1",
                "port": 7424,
                "python_executable": sys.executable,
                "config": str(config),
                "runtime_fingerprint": "stale",
            }
        ),
    )
    monkeypatch.setattr(launcher, "_process_alive", lambda pid: True)

    assert not launcher._pidfile_claims_daemon("127.0.0.1", 7424)


def test_wait_for_daemon_waits_for_trusted_and_healthy_daemon(monkeypatch, tmp_path):
    launcher = load_launcher(monkeypatch, tmp_path)
    attempts = iter([False, False, True])

    monkeypatch.setattr(launcher, "_tcp_alive", lambda host, port, timeout=1.0: True)
    monkeypatch.setattr(
        launcher,
        "_daemon_alive_and_trusted",
        lambda host, port, explicit_url, adopt_compatible=False: next(attempts),
    )
    monkeypatch.setattr(launcher.time, "sleep", lambda seconds: None)

    assert launcher._wait_for_daemon("127.0.0.1", 7424, timeout_sec=1.0)


def test_wait_for_daemon_waits_for_startup_lease_release(monkeypatch, tmp_path):
    launcher = load_launcher(monkeypatch, tmp_path)
    startup_released = iter([False, True])

    monkeypatch.setattr(launcher, "_tcp_alive", lambda host, port, timeout=1.0: True)
    monkeypatch.setattr(
        launcher,
        "_daemon_alive_and_trusted",
        lambda host, port, explicit_url, adopt_compatible=False: True,
    )
    monkeypatch.setattr(
        launcher, "_startup_lease_released", lambda: next(startup_released),
    )
    monkeypatch.setattr(launcher.time, "sleep", lambda seconds: None)

    assert launcher._wait_for_daemon("127.0.0.1", 7424, timeout_sec=1.0)


def test_startup_readiness_waits_only_for_the_startup_lease(monkeypatch, tmp_path):
    launcher = load_launcher(monkeypatch, tmp_path)
    from daecore.daemon import lifecycle_gate

    for mode, expected in (
        (lifecycle_gate.LifecycleMode.STARTUP, False),
        (lifecycle_gate.LifecycleMode.MAINTENANCE, True),
        (lifecycle_gate.LifecycleMode.HOST_CONFIG, True),
        (None, False),
    ):
        monkeypatch.setattr(
            lifecycle_gate,
            "read_lifecycle_decision",
            lambda mode=mode: lifecycle_gate.MaintenanceDecision(
                active=True,
                mode=mode,
            ),
        )
        assert launcher._startup_lease_released() is expected


def test_startup_readiness_fails_closed_when_lifecycle_module_is_unavailable(
    monkeypatch, tmp_path,
):
    launcher = load_launcher(monkeypatch, tmp_path)
    monkeypatch.setitem(sys.modules, "daecore.daemon.lifecycle_gate", None)

    assert launcher._startup_lease_released() is False


def test_wait_for_daemon_trusts_explicit_url_after_tcp_bind(monkeypatch, tmp_path):
    launcher = load_launcher(monkeypatch, tmp_path)

    monkeypatch.setattr(launcher, "_tcp_alive", lambda host, port, timeout=1.0: True)
    monkeypatch.setattr(
        launcher,
        "_pidfile_claims_daemon",
        lambda host, port, adopt_compatible=False: pytest.fail(
            "explicit daemon URL should not require pidfile ownership"
        ),
    )
    monkeypatch.setattr(
        launcher,
        "_startup_lease_released",
        lambda: pytest.fail("an explicit URL has no local startup lease"),
    )

    assert launcher._wait_for_daemon(
        "127.0.0.1",
        7424,
        timeout_sec=1.0,
        explicit_url=True,
    )


def test_auto_mode_exits_when_untrusted_tcp_listener_cannot_be_replaced(
    monkeypatch, tmp_path, capsys
):
    launcher = load_launcher(monkeypatch, tmp_path)
    calls = []

    monkeypatch.delenv("DAECORE_DAEMON_URL", raising=False)
    monkeypatch.setenv("DAECORE_DAEMON_MODE", "auto")
    monkeypatch.setattr(
        launcher,
        "_resolve_daemon_url",
        lambda: ("http://127.0.0.1:7424/mcp", "127.0.0.1", 7424, False),
    )
    monkeypatch.setattr(launcher, "_tcp_alive", lambda host, port: True)
    monkeypatch.setattr(
        launcher,
        "_daemon_alive_and_trusted",
        lambda host, port, explicit_url: False,
    )
    monkeypatch.setattr(
        launcher, "_pidfile_claims_daemon", lambda host, port, adopt_compatible=False: False
    )
    monkeypatch.setattr(launcher, "_recover_untrusted_daemon", lambda host, port: False)
    monkeypatch.setattr(
        launcher,
        "_run_proxy_hard",
        lambda url, host, port: pytest.fail("untrusted daemon should not be proxied"),
    )
    monkeypatch.setattr(launcher, "_run_in_process_stdio", lambda: calls.append("stdio"))

    with pytest.raises(SystemExit) as exc:
        launcher._route_and_run()

    assert exc.value.code == 2
    assert calls == []
    assert_action_hint(capsys.readouterr().err)


def test_route_replaces_untrusted_daecore_daemon_then_spawns(monkeypatch, tmp_path):
    launcher = load_launcher(monkeypatch, tmp_path)
    calls = []
    tcp_results = iter([True, False])

    monkeypatch.delenv("DAECORE_DAEMON_URL", raising=False)
    monkeypatch.setenv("DAECORE_DAEMON_MODE", "auto")
    monkeypatch.setattr(
        launcher,
        "_resolve_daemon_url",
        lambda: ("http://127.0.0.1:7424/mcp", "127.0.0.1", 7424, False),
    )
    monkeypatch.setattr(launcher, "_tcp_alive", lambda host, port: next(tcp_results))
    monkeypatch.setattr(
        launcher,
        "_daemon_alive_and_trusted",
        lambda host, port, explicit_url: False,
    )
    monkeypatch.setattr(
        launcher, "_pidfile_claims_daemon", lambda host, port, adopt_compatible=False: False
    )
    monkeypatch.setattr(
        launcher,
        "_recover_untrusted_daemon",
        lambda host, port: calls.append(("recover", host, port)) or True,
    )
    monkeypatch.setattr(launcher, "_acquire_spawn_lock", lambda timeout_sec: 10)
    monkeypatch.setattr(launcher, "_release_spawn_lock", lambda fd: calls.append(("release", fd)))
    monkeypatch.setattr(
        launcher,
        "_spawn_and_wait_with_backoff",
        lambda host, port, explicit_url: calls.append(("spawn", host, port, explicit_url)) or True,
    )
    monkeypatch.setattr(
        launcher,
        "_run_proxy_hard",
        lambda url, host, port, **_kwargs: calls.append(("proxy", url)),
    )

    launcher._route_and_run()

    assert calls == [
        ("recover", "127.0.0.1", 7424),
        ("spawn", "127.0.0.1", 7424, False),
        ("release", 10),
        ("proxy", "http://127.0.0.1:7424/mcp"),
    ]


def test_route_replaces_trusted_but_unhealthy_daemon_then_spawns(monkeypatch, tmp_path):
    launcher = load_launcher(monkeypatch, tmp_path)
    calls = []
    tcp_results = iter([True, False])

    monkeypatch.delenv("DAECORE_DAEMON_URL", raising=False)
    monkeypatch.setenv("DAECORE_DAEMON_MODE", "auto")
    monkeypatch.setattr(
        launcher,
        "_resolve_daemon_url",
        lambda: ("http://127.0.0.1:7424/mcp", "127.0.0.1", 7424, False),
    )
    monkeypatch.setattr(launcher, "_tcp_alive", lambda host, port: next(tcp_results))
    monkeypatch.setattr(
        launcher,
        "_daemon_alive_and_trusted",
        lambda host, port, explicit_url: False,
    )
    monkeypatch.setattr(
        launcher,
        "_recover_untrusted_daemon",
        lambda host, port: calls.append(("recover", host, port)) or True,
    )
    monkeypatch.setattr(launcher, "_acquire_spawn_lock", lambda timeout_sec: 10)
    monkeypatch.setattr(launcher, "_release_spawn_lock", lambda fd: calls.append(("release", fd)))
    monkeypatch.setattr(
        launcher,
        "_spawn_and_wait_with_backoff",
        lambda host, port, explicit_url: calls.append(("spawn", host, port, explicit_url)) or True,
    )
    monkeypatch.setattr(
        launcher,
        "_run_proxy_hard",
        lambda url, host, port, **_kwargs: calls.append(("proxy", url)),
    )

    launcher._route_and_run()

    assert calls == [
        ("recover", "127.0.0.1", 7424),
        ("spawn", "127.0.0.1", 7424, False),
        ("release", 10),
        ("proxy", "http://127.0.0.1:7424/mcp"),
    ]


def test_auto_mode_exits_when_recovery_cannot_clear_daemon(monkeypatch, tmp_path, capsys):
    launcher = load_launcher(monkeypatch, tmp_path)
    calls = []

    monkeypatch.delenv("DAECORE_DAEMON_URL", raising=False)
    monkeypatch.setenv("DAECORE_DAEMON_MODE", "auto")
    monkeypatch.setattr(
        launcher,
        "_resolve_daemon_url",
        lambda: ("http://127.0.0.1:7424/mcp", "127.0.0.1", 7424, False),
    )
    monkeypatch.setattr(launcher, "_tcp_alive", lambda host, port: True)
    monkeypatch.setattr(
        launcher,
        "_daemon_alive_and_trusted",
        lambda host, port, explicit_url: False,
    )
    monkeypatch.setattr(launcher, "_recover_untrusted_daemon", lambda host, port: False)
    monkeypatch.setattr(
        launcher,
        "_run_proxy_hard",
        lambda url, host, port: pytest.fail("unhealthy daemon should not be proxied"),
    )
    monkeypatch.setattr(launcher, "_run_in_process_stdio", lambda: calls.append("stdio"))

    with pytest.raises(SystemExit) as exc:
        launcher._route_and_run()

    assert exc.value.code == 2
    assert calls == []
    assert_action_hint(capsys.readouterr().err)


def test_recover_untrusted_daemon_requires_daecore_health(monkeypatch, tmp_path):
    launcher = load_launcher(monkeypatch, tmp_path)

    monkeypatch.setattr(launcher, "_read_daemon_health", lambda host, port: {"ok": True})
    monkeypatch.setattr(
        launcher,
        "_terminate_pid",
        lambda pid: pytest.fail("non-Daecore listener must not be terminated"),
    )

    assert launcher._recover_untrusted_daemon("127.0.0.1", 7424) is False


def _write_recovery_pidfile(path):
    from daecore.daemon.pidfile import running_record, write_pidfile

    write_pidfile(path, running_record(
        pid=4321, host="127.0.0.1", port=7424, started_at=1.0,
        tool_timeout_sec=30.0, version="0.1.0", runtime_fingerprint="older-runtime",
        python_executable=sys.executable, config=None, attach_token="test-attachment",
    ))


def test_recover_untrusted_daemon_terminates_pidfile_daemon(monkeypatch, tmp_path):
    launcher = load_launcher(monkeypatch, tmp_path)
    home = tmp_path / "home"
    home.mkdir(parents=True)
    pidfile = home / "daemon.pid"
    _write_recovery_pidfile(pidfile)
    calls = []

    monkeypatch.setenv("DAECORE_HOME", str(home))
    monkeypatch.setattr(
        launcher,
        "_read_daemon_health",
        lambda host, port: {
            "pid": 4321,
            "version": "0.1.0",
            "drain": {"state": "active"},
        },
    )
    monkeypatch.setattr(launcher, "_process_alive", lambda pid: True)
    monkeypatch.setattr(launcher, "_launcher_package_version", lambda: "0.2.0")
    monkeypatch.setattr(
        launcher,
        "_request_daemon_replace",
        lambda host, port, **_kwargs: (
            calls.append(("replace", host, port)) or "unavailable"
        ),
    )
    monkeypatch.setattr(
        launcher,
        "_terminate_pid",
        lambda pid: calls.append(("terminate", pid)) or True,
    )
    monkeypatch.setattr(
        launcher,
        "_wait_for_tcp_down",
        lambda host, port: calls.append(("down", host, port)) or True,
    )

    # An undeliverable drain is not a refusal: the daemon never answered, so
    # the proven PID is still the one this launcher must clear.
    assert launcher._recover_untrusted_daemon("127.0.0.1", 7424) is True
    assert calls == [
        ("replace", "127.0.0.1", 7424),
        ("terminate", 4321),
        ("down", "127.0.0.1", 7424),
    ]
    assert not pidfile.exists()


def _recoverable_daemon(monkeypatch, tmp_path, launcher) -> Path:
    """Publish the pidfile + health pair that licenses a recovery signal."""
    home = tmp_path / "home"
    home.mkdir(parents=True, exist_ok=True)
    pidfile = home / "daemon.pid"
    _write_recovery_pidfile(pidfile)
    monkeypatch.setenv("DAECORE_HOME", str(home))
    monkeypatch.setattr(
        launcher,
        "_read_daemon_health",
        lambda host, port: {
            "pid": 4321,
            "version": "0.1.0",
            "drain": {"state": "active"},
        },
    )
    monkeypatch.setattr(launcher, "_process_alive", lambda pid: True)
    return pidfile


def test_recover_untrusted_daemon_claims_the_launcher_runtime_version(
    monkeypatch,
    tmp_path,
):
    """The replacement carries the version of the runtime it would spawn.

    Without that claim the daemon has nothing to compare against and can only
    accept every replacement, including one that installs an older runtime.
    """
    launcher = load_launcher(monkeypatch, tmp_path)
    _recoverable_daemon(monkeypatch, tmp_path, launcher)
    captured: dict = {}

    monkeypatch.setattr(launcher, "_launcher_package_version", lambda: "9.9.9")
    monkeypatch.setattr(
        launcher,
        "_request_daemon_replace",
        lambda host, port, **kwargs: captured.update(kwargs) or "accepted",
    )
    monkeypatch.setattr(launcher, "_terminate_pid", lambda pid: True)
    monkeypatch.setattr(launcher, "_wait_for_tcp_down", lambda host, port: True)

    assert launcher._recover_untrusted_daemon("127.0.0.1", 7424) is True
    assert captured == {"target_version": "9.9.9"}


def test_replacement_claim_names_runtime_current_not_the_importing_launcher(
    monkeypatch, tmp_path,
):
    launcher = load_launcher(monkeypatch, tmp_path)
    target = tmp_path / 'runtime' / 'daecore-2.0.0'
    python = target / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python')
    python.parent.mkdir(parents=True)
    python.touch()
    monkeypatch.setattr(launcher, '_current_target_python', lambda: str(python))
    monkeypatch.setattr(
        'daecore.daemon.identity.runtime_version_for_install',
        lambda root: '2.0.0' if root == target.resolve() else None,
    )

    assert launcher._launcher_package_version() == '2.0.0'


def test_replacement_claim_uses_the_exact_active_receipt_when_metadata_is_unreadable(
    monkeypatch, tmp_path,
):
    from daecore.daemon import update

    launcher = load_launcher(monkeypatch, tmp_path)
    target = tmp_path / 'runtime' / 'daecore-2.0.0'
    python = target / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python')
    python.parent.mkdir(parents=True)
    python.touch()
    monkeypatch.setattr(launcher, '_current_target_python', lambda: str(python))
    monkeypatch.setattr(
        'daecore.daemon.identity.runtime_version_for_install', lambda _root: None,
    )
    monkeypatch.setattr(
        update, 'read_update_state',
        lambda: update.UpdateState(
            source_kind='published', installed_version='2.0.0',
            runtime_target=str(target),
        ),
    )

    assert launcher._launcher_package_version() == '2.0.0'


def test_recover_untrusted_daemon_leaves_a_refusing_daemon_untouched(
    monkeypatch,
    tmp_path,
    capsys,
):
    """A refusal proves the running daemon is newer than this launcher's
    runtime. Replacing it would downgrade the service, so nothing is signalled
    and the operator is pointed at the verb that converges the two."""
    launcher = load_launcher(monkeypatch, tmp_path)
    pidfile = _recoverable_daemon(monkeypatch, tmp_path, launcher)

    monkeypatch.setattr(launcher, "_launcher_package_version", lambda: "0.1.0")
    monkeypatch.setattr(
        launcher, "_request_daemon_replace", lambda *_args, **_kwargs: "refused",
    )
    monkeypatch.setattr(
        launcher,
        "_terminate_pid",
        lambda pid: pytest.fail("a refused replacement must not signal the daemon"),
    )

    assert launcher._recover_untrusted_daemon("127.0.0.1", 7424) is False
    assert pidfile.exists()
    err = capsys.readouterr().err
    assert "newer than the active runtime" in err
    assert "daecore update" in err


def test_recover_untrusted_daemon_requires_a_candidate_version(
    monkeypatch, tmp_path, capsys,
):
    launcher = load_launcher(monkeypatch, tmp_path)
    _recoverable_daemon(monkeypatch, tmp_path, launcher)
    monkeypatch.setattr(launcher, "_launcher_package_version", lambda: None)
    monkeypatch.setattr(
        launcher, "_request_daemon_replace",
        lambda *a, **k: pytest.fail("an unversioned candidate reached drain"),
    )
    monkeypatch.setattr(
        launcher, "_terminate_pid",
        lambda pid: pytest.fail("an unversioned candidate was allowed to replace"),
    )

    assert launcher._recover_untrusted_daemon("127.0.0.1", 7424) is False
    assert "version could not be verified" in capsys.readouterr().err


def test_recover_untrusted_daemon_never_signals_a_pid_health_does_not_own(
    monkeypatch,
    tmp_path,
):
    launcher = load_launcher(monkeypatch, tmp_path)
    home = tmp_path / "home"
    home.mkdir(parents=True)
    pidfile = home / "daemon.pid"
    _write_recovery_pidfile(pidfile)
    monkeypatch.setenv("DAECORE_HOME", str(home))
    monkeypatch.setattr(
        launcher,
        "_read_daemon_health",
        lambda _host, _port: {
            "pid": 9876,
            "version": "0.1.0",
            "drain": {"state": "active"},
        },
    )
    monkeypatch.setattr(launcher, "_process_alive", lambda _pid: True)
    monkeypatch.setattr(
        launcher,
        "_terminate_pid",
        lambda _pid: pytest.fail("stale pidfile process was signalled"),
    )

    assert launcher._recover_untrusted_daemon("127.0.0.1", 7424) is False
    assert pidfile.exists()


def test_terminate_pid_uses_windows_fallback_when_sigterm_does_not_stop(monkeypatch, tmp_path):
    launcher = load_launcher(monkeypatch, tmp_path)
    wait_results = iter([False, True])
    calls = []

    monkeypatch.setattr(launcher.os, "name", "nt")
    monkeypatch.setattr(
        launcher.os,
        "kill",
        lambda pid, sig: (_ for _ in ()).throw(OSError("access denied")),
    )
    monkeypatch.setattr(
        launcher,
        "_wait_for_process_down",
        lambda pid, timeout_sec: next(wait_results),
    )
    monkeypatch.setattr(
        launcher,
        "_terminate_pid_windows",
        lambda pid: calls.append(("windows", pid)) or True,
    )

    assert launcher._terminate_pid(4321) is True
    assert calls == [("windows", 4321)]


def test_taskkill_fallback_never_opens_a_console_window(monkeypatch, tmp_path):
    launcher = load_launcher(monkeypatch, tmp_path)
    captured = {}

    monkeypatch.setattr(launcher.os, "name", "nt")
    monkeypatch.setattr(
        launcher.subprocess,
        "CREATE_NO_WINDOW",
        0x08000000,
        raising=False,
    )

    def fake_run(command, **kwargs):
        captured.update(command=command, kwargs=kwargs)
        return type("Completed", (), {"returncode": 0})()

    monkeypatch.setattr(launcher.subprocess, "run", fake_run)

    assert launcher._taskkill_pid_windows(4321) is True
    assert captured["command"] == ["taskkill", "/PID", "4321", "/T", "/F"]
    assert captured["kwargs"]["creationflags"] == 0x08000000


def test_acquire_spawn_lock_retries_transient_permission_error(monkeypatch, tmp_path):
    launcher = load_launcher(monkeypatch, tmp_path)
    attempts = iter([PermissionError("closing"), 99])

    def fake_open(path, flags):
        result = next(attempts)
        if isinstance(result, BaseException):
            raise result
        return result

    monkeypatch.setattr(launcher.os, "open", fake_open)
    monkeypatch.setattr(launcher.time, "sleep", lambda seconds: None)

    assert launcher._acquire_spawn_lock(timeout_sec=1.0) == 99


def test_spawn_lock_uses_one_external_user_control_namespace(
    monkeypatch,
    tmp_path,
):
    if os.name == "nt":
        monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "local-app-data"))
    else:
        monkeypatch.delenv("XDG_RUNTIME_DIR", raising=False)
        monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "xdg-state"))
    launcher = load_launcher(monkeypatch, tmp_path)
    first_home = Path(os.environ["DAECORE_HOME"])
    first = launcher._spawn_lock_path()

    second_home = tmp_path / "other-home"
    monkeypatch.setenv("DAECORE_HOME", str(second_home))
    second = launcher._spawn_lock_path()

    assert first == second
    assert first.name == "spawn.lock"
    assert first_home not in first.parents
    assert second_home not in first.parents


def test_spawn_lock_acquisition_does_not_recreate_a_removed_home(
    monkeypatch,
    tmp_path,
):
    if os.name == "nt":
        monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "local-app-data"))
    else:
        monkeypatch.delenv("XDG_RUNTIME_DIR", raising=False)
        monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "xdg-state"))
    launcher = load_launcher(monkeypatch, tmp_path)
    removed_home = Path(os.environ["DAECORE_HOME"])
    assert not removed_home.exists()

    fd = launcher._acquire_spawn_lock(timeout_sec=0.1)
    assert fd is not None
    launcher._release_spawn_lock(fd)

    assert not removed_home.exists()


def test_recover_untrusted_daemon_never_signals_from_a_pidfile_alone(
    monkeypatch,
    tmp_path,
):
    launcher = load_launcher(monkeypatch, tmp_path)

    monkeypatch.setattr(launcher, "_read_daemon_health", lambda host, port: None)
    monkeypatch.setattr(
        launcher,
        "_pidfile_daemon_pid",
        lambda host, port, **_kwargs: pytest.fail(
            "pidfile identity must not be consulted without live Daecore health"
        ),
    )
    monkeypatch.setattr(
        launcher,
        "_terminate_pid",
        lambda pid: pytest.fail("an unobserved process was signalled"),
    )

    assert launcher._recover_untrusted_daemon("127.0.0.1", 7424) is False


def test_route_trusts_explicit_daemon_url(monkeypatch, tmp_path):
    launcher = load_launcher(monkeypatch, tmp_path)
    calls = []

    monkeypatch.setenv("DAECORE_DAEMON_MODE", "auto")
    monkeypatch.setattr(
        launcher,
        "_resolve_daemon_url",
        lambda: ("http://127.0.0.1:7424/mcp", "127.0.0.1", 7424, True),
    )
    monkeypatch.setattr(launcher, "_tcp_alive", lambda host, port: True)
    monkeypatch.setattr(
        launcher, "_pidfile_claims_daemon", lambda host, port, adopt_compatible=False: False
    )
    monkeypatch.setattr(
        launcher, "_run_in_process_stdio", lambda: pytest.fail("explicit URL should proxy")
    )
    monkeypatch.setattr(
        launcher,
        "_run_proxy_hard",
        lambda url, host, port, **_kwargs: calls.append(url),
    )

    launcher._route_and_run()

    assert calls == ["http://127.0.0.1:7424/mcp"]


def test_route_never_spawns_for_an_unavailable_explicit_endpoint(
    monkeypatch,
    tmp_path,
    capsys,
):
    launcher = load_launcher(monkeypatch, tmp_path)
    monkeypatch.setenv("DAECORE_DAEMON_MODE", "auto")
    monkeypatch.setattr(
        launcher,
        "_resolve_daemon_url",
        lambda: ("http://remote.example:7424/mcp", "remote.example", 7424, True),
    )
    monkeypatch.setattr(launcher, "_tcp_alive", lambda *_args: False)
    monkeypatch.setattr(
        launcher,
        "_acquire_spawn_lock",
        lambda **_kwargs: pytest.fail("explicit endpoint must not enter local spawn"),
    )
    monkeypatch.setattr(
        launcher,
        "_spawn_and_wait_with_backoff",
        lambda *_args: pytest.fail("explicit endpoint must not spawn locally"),
    )

    with pytest.raises(SystemExit) as exc:
        launcher._route_and_run()

    assert exc.value.code == 2
    assert "explicit daemon endpoint" in capsys.readouterr().err


def test_auto_mode_waits_for_peer_spawn_when_spawn_lock_unavailable(monkeypatch, tmp_path):
    launcher = load_launcher(monkeypatch, tmp_path)
    calls = []

    monkeypatch.delenv("DAECORE_DAEMON_URL", raising=False)
    monkeypatch.setenv("DAECORE_DAEMON_MODE", "auto")
    monkeypatch.setattr(
        launcher,
        "_resolve_daemon_url",
        lambda: ("http://127.0.0.1:7424/mcp", "127.0.0.1", 7424, False),
    )
    monkeypatch.setattr(launcher, "_tcp_alive", lambda host, port: False)
    monkeypatch.setattr(launcher, "_acquire_spawn_lock", lambda timeout_sec: None)
    monkeypatch.setattr(
        launcher,
        "_wait_for_daemon",
        lambda host, port, timeout_sec, explicit_url: calls.append(
            ("wait", host, port, timeout_sec, explicit_url)
        )
        or True,
    )
    monkeypatch.setattr(
        launcher,
        "_spawn_daemon_detached",
        lambda host, port: pytest.fail("spawn should not run without a lock"),
    )
    monkeypatch.setattr(
        launcher,
        "_run_proxy_hard",
        lambda url, host, port, **_kwargs: calls.append(("proxy", url)),
    )
    monkeypatch.setattr(launcher, "_run_in_process_stdio", lambda: calls.append("stdio"))

    launcher._route_and_run()

    assert calls == [
        ("wait", "127.0.0.1", 7424, 60.0, False),
        ("proxy", "http://127.0.0.1:7424/mcp"),
    ]


def test_spawn_retry_waits_when_peer_startup_owns_lifecycle_lease(
    monkeypatch,
    tmp_path,
):
    from daecore.daemon.lifecycle_gate import LifecycleMode, MaintenanceDecision

    launcher = load_launcher(monkeypatch, tmp_path)
    monkeypatch.setenv("DAECORE_SPAWN_TIMEOUT", "1")
    monkeypatch.setenv("DAECORE_LAUNCHER_SPAWN_BUDGET_SEC", "10")
    calls = []
    spawn_results = iter(
        [
            None,
            MaintenanceDecision(
                active=True,
                mode=LifecycleMode.STARTUP,
                operation="serve",
                retryable=True,
                reason="peer daemon startup is in progress",
            ),
        ]
    )
    wait_results = iter([False, True])
    monkeypatch.setattr(launcher, "_tcp_alive", lambda *_args, **_kwargs: False)
    monkeypatch.setattr(
        launcher,
        "_spawn_daemon_detached",
        lambda *_args, **_kwargs: calls.append("spawn") or next(spawn_results),
    )
    monkeypatch.setattr(
        launcher,
        "_wait_for_daemon",
        lambda *_args, **_kwargs: calls.append("wait") or next(wait_results),
    )
    monkeypatch.setattr(
        launcher,
        "_daemon_alive_and_trusted",
        lambda *_args, **_kwargs: True,
    )

    assert launcher._spawn_and_wait_with_backoff("127.0.0.1", 7424, False)
    assert calls == ["spawn", "wait", "spawn", "wait"]


def test_auto_mode_exits_when_spawn_lock_unavailable_and_peer_never_binds(
    monkeypatch,
    tmp_path,
    capsys,
):
    launcher = load_launcher(monkeypatch, tmp_path)
    calls = []

    monkeypatch.delenv("DAECORE_DAEMON_URL", raising=False)
    monkeypatch.setenv("DAECORE_DAEMON_MODE", "auto")
    monkeypatch.setattr(
        launcher,
        "_resolve_daemon_url",
        lambda: ("http://127.0.0.1:7424/mcp", "127.0.0.1", 7424, False),
    )
    monkeypatch.setattr(launcher, "_tcp_alive", lambda host, port: False)
    monkeypatch.setattr(launcher, "_acquire_spawn_lock", lambda timeout_sec: None)
    monkeypatch.setattr(
        launcher,
        "_wait_for_daemon",
        lambda host, port, timeout_sec, explicit_url: calls.append(
            ("wait", host, port, timeout_sec, explicit_url)
        )
        and False,
    )
    monkeypatch.setattr(
        launcher,
        "_spawn_daemon_detached",
        lambda host, port: pytest.fail("spawn should not run without a lock"),
    )
    monkeypatch.setattr(launcher, "_run_in_process_stdio", lambda: calls.append("stdio"))

    with pytest.raises(SystemExit) as exc:
        launcher._route_and_run()

    assert exc.value.code == 2
    assert calls == [("wait", "127.0.0.1", 7424, 60.0, False)]
    assert_action_hint(capsys.readouterr().err)


def test_auto_mode_exits_with_action_hint_when_spawn_retries_fail(monkeypatch, tmp_path, capsys):
    launcher = load_launcher(monkeypatch, tmp_path)
    calls = []

    monkeypatch.delenv("DAECORE_DAEMON_URL", raising=False)
    monkeypatch.setenv("DAECORE_DAEMON_MODE", "auto")
    monkeypatch.setattr(
        launcher,
        "_resolve_daemon_url",
        lambda: ("http://127.0.0.1:7424/mcp", "127.0.0.1", 7424, False),
    )
    monkeypatch.setattr(launcher, "_tcp_alive", lambda host, port: False)
    monkeypatch.setattr(launcher, "_acquire_spawn_lock", lambda timeout_sec: 10)
    monkeypatch.setattr(launcher, "_release_spawn_lock", lambda fd: calls.append(("release", fd)))
    monkeypatch.setattr(
        launcher, "_spawn_and_wait_with_backoff", lambda host, port, explicit_url: False
    )
    monkeypatch.setattr(launcher, "_run_in_process_stdio", lambda: calls.append("stdio"))

    with pytest.raises(SystemExit) as exc:
        launcher._route_and_run()

    assert exc.value.code == 2
    assert calls == [("release", 10)]
    assert_action_hint(capsys.readouterr().err)


# --------------------------------------------------------------------------- #
# Daemon boot log: spawned-daemon stderr must leave a post-mortem artifact.
# --------------------------------------------------------------------------- #


def test_boot_log_writes_spawn_header(monkeypatch, tmp_path):
    launcher = load_launcher(monkeypatch, tmp_path)
    (tmp_path / "home").mkdir(parents=True, exist_ok=True)

    handle = launcher._open_daemon_boot_log(["py", "-m", "daecore.cli", "serve"])
    assert handle is not None
    handle.close()

    text = launcher._daemon_boot_log_path().read_text(encoding="utf-8")
    assert text.startswith("--- spawn ")
    assert "daecore.cli" in text
    assert f"spawner_pid={os.getpid()}" in text


def test_boot_log_rotates_past_cap_keeping_one_backup(monkeypatch, tmp_path):
    launcher = load_launcher(monkeypatch, tmp_path)
    home = tmp_path / "home"
    home.mkdir(parents=True, exist_ok=True)
    log = launcher._daemon_boot_log_path()
    log.write_bytes(b"x" * (mcp_relay._BOOT_LOG_ROTATE_BYTES + 1))

    handle = launcher._open_daemon_boot_log(["cmd"])
    assert handle is not None
    handle.close()

    backup = log.with_name(log.name + ".1")
    assert backup.stat().st_size == mcp_relay._BOOT_LOG_ROTATE_BYTES + 1
    assert log.stat().st_size < 1024  # fresh log holds only the header


def test_boot_log_unopenable_falls_back_to_none(monkeypatch, tmp_path):
    launcher = load_launcher(monkeypatch, tmp_path)
    home = tmp_path / "home"
    home.mkdir(parents=True, exist_ok=True)
    # A directory at the log path makes open() fail on every platform.
    launcher._daemon_boot_log_path().mkdir()

    assert launcher._open_daemon_boot_log(["cmd"]) is None


def test_spawn_daemon_detached_sends_stderr_to_boot_log(monkeypatch, tmp_path):
    launcher = load_launcher(monkeypatch, tmp_path)
    monkeypatch.setattr(
        "daecore.relay._windows_process_in_job", lambda: False,
    )
    (tmp_path / "home").mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(
        "daecore.daemon.spawn_guard.daemon_spawn_refusal",
        lambda **_kwargs: None,
    )

    captured: dict = {}

    def fake_popen(cmd, **kwargs):
        captured["cmd"] = cmd
        captured["stderr"] = kwargs["stderr"]
        captured["creationflags"] = kwargs.get("creationflags")
        # The child would inherit the descriptor here; the parent-side handle
        # must still be open at spawn time.
        assert not kwargs["stderr"].closed
        return captured

    monkeypatch.setattr(launcher.subprocess, "Popen", fake_popen)

    assert launcher._spawn_daemon_detached("127.0.0.1", 7424) is captured

    stderr = captured["stderr"]
    assert stderr is not launcher.subprocess.DEVNULL
    assert Path(stderr.name) == launcher._daemon_boot_log_path()
    assert stderr.closed, "parent must release its boot-log handle after spawn"
    if os.name == "nt":
        assert captured["creationflags"] & subprocess.CREATE_BREAKAWAY_FROM_JOB
    text = launcher._daemon_boot_log_path().read_text(encoding="utf-8")
    assert text.startswith("--- spawn ")
    assert "serve" in text


def test_spawn_daemon_detached_accepts_a_job_broker_without_a_popen_handle(
    monkeypatch, tmp_path,
):
    launcher = load_launcher(monkeypatch, tmp_path)
    (tmp_path / "home").mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(
        "daecore.daemon.spawn_guard.daemon_spawn_refusal",
        lambda **_kwargs: None,
    )
    captured: dict = {}

    def broker(cmd, *, env, cwd, boot_log):
        captured.update(cmd=cmd, env=env, cwd=cwd, boot_log=boot_log)
        boot_log.close()
        return True, None

    monkeypatch.setattr("daecore.relay._spawn_daemon_process", broker)

    assert launcher._spawn_daemon_detached("127.0.0.1", 7424) is None
    assert captured["cmd"][-5:] == ["serve", "--host", "127.0.0.1", "--port", "7424"]
    assert captured["boot_log"].closed


@pytest.mark.skipif(os.name != "nt", reason="Windows process-object semantics")
def test_process_alive_rejects_exited_process_whose_handle_is_still_open(
    monkeypatch,
    tmp_path,
):
    """An exited process whose handle is still held must read as dead.

    Windows keeps the process object -- and therefore the pid -- valid for as
    long as any handle to it stays open, so ``OpenProcess`` still succeeds
    after the process has exited. Handle-openability is therefore not
    liveness: a process that already ran to completion reads as alive under
    that test. ``Popen`` holds its process handle past ``wait()``, which
    reproduces the state exactly.
    """
    launcher = load_launcher(monkeypatch, tmp_path)
    proc = subprocess.Popen([sys.executable, "-c", "pass"])
    try:
        proc.wait(timeout=60)
        assert proc.returncode is not None
        # `proc` stays referenced, so the parent-side handle is still open.
        assert launcher._process_alive(proc.pid) is False
    finally:
        proc.kill()
        proc.wait(timeout=60)


@pytest.mark.skipif(os.name != "nt", reason="Windows process-object semantics")
def test_process_alive_accepts_running_process(monkeypatch, tmp_path):
    """The real Windows liveness path answers True for a live process."""
    launcher = load_launcher(monkeypatch, tmp_path)

    assert launcher._process_alive(os.getpid()) is True


@pytest.mark.skipif(os.name != "nt", reason="Windows process-object semantics")
def test_process_alive_rejects_pid_that_cannot_exist(monkeypatch, tmp_path):
    """A pid far outside the allocatable range never opens, so it reads dead."""
    launcher = load_launcher(monkeypatch, tmp_path)

    assert launcher._process_alive(0x7FFFFFFC) is False


# --------------------------------------------------------------------------- #
# Replacement request wire behavior: three outcomes and one request body.
# --------------------------------------------------------------------------- #


class _FakeResponse:
    """What `urlopen` yields: a context manager exposing status and read()."""

    def __init__(self, status: int) -> None:
        self.status = status

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        return False

    def read(self, _size=None):
        return b'{"state": "drained", "triggered": true}'


def _pin_replace_transport(monkeypatch, outcome):
    """Answer the replacement POST with ``outcome``; collect the sent requests.

    ``outcome`` is either an HTTP status the daemon returns or an exception the
    transport raises. `_request_daemon_replace` imports ``urlopen`` inside the
    call, so the seam is the urllib module rather than a launcher attribute.
    """
    sent: list = []

    def fake_urlopen(request, timeout=None):
        sent.append(request)
        if isinstance(outcome, BaseException):
            raise outcome
        return _FakeResponse(outcome)

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    # The route sits behind the authentication gate; the ticket plumbing has
    # its own tests, so the credential here is a pinned header and the proved
    # secret is pinned too.
    monkeypatch.setattr("daecore.relay.daemon_secret_for", lambda _host, _port: "secret")
    monkeypatch.setattr(
        "daecore.relay.credential_header_detail",
        lambda _host, _port, _secret, *, timeout: (
            {"Authorization": "Bearer v1.ticket"}, "ok",
        ),
    )
    return sent


def test_replacement_request_accepts_a_success_status(monkeypatch, tmp_path):
    launcher = load_launcher(monkeypatch, tmp_path)
    _pin_replace_transport(monkeypatch, 200)

    assert launcher._request_daemon_replace("127.0.0.1", 7424) == "accepted"


def test_replacement_request_reads_409_as_a_downgrade_refusal(monkeypatch, tmp_path):
    """409 is the daemon's own verdict on the candidate, not a delivery
    failure — the only status a caller must never answer by terminating."""
    launcher = load_launcher(monkeypatch, tmp_path)
    _pin_replace_transport(
        monkeypatch,
        HTTPError("http://127.0.0.1:7424/admin/replace", 409, "conflict", None, None),
    )

    assert launcher._request_daemon_replace(
        "127.0.0.1", 7424, target_version="0.0.1",
    ) == "refused"


def test_replacement_request_reads_other_http_errors_as_unavailable(
    monkeypatch,
    tmp_path,
):
    launcher = load_launcher(monkeypatch, tmp_path)
    _pin_replace_transport(
        monkeypatch,
        HTTPError("http://127.0.0.1:7424/admin/replace", 500, "boom", None, None),
    )

    assert launcher._request_daemon_replace("127.0.0.1", 7424) == "unavailable"


def test_replacement_request_carries_the_minted_ticket(monkeypatch, tmp_path):
    launcher = load_launcher(monkeypatch, tmp_path)
    sent = _pin_replace_transport(monkeypatch, 200)

    launcher._request_daemon_replace("127.0.0.1", 7424)

    assert [request.get_header("Authorization") for request in sent] == ["Bearer v1.ticket"]


def test_replacement_request_is_unavailable_without_a_proved_secret(monkeypatch, tmp_path):
    """No proved secret, no request: a squatter must never be asked to drain."""
    launcher = load_launcher(monkeypatch, tmp_path)
    sent = _pin_replace_transport(monkeypatch, 200)
    monkeypatch.setattr("daecore.relay.daemon_secret_for", lambda _host, _port: None)

    assert launcher._request_daemon_replace("127.0.0.1", 7424) == "unavailable"
    assert sent == []


def test_replacement_request_is_unavailable_when_the_challenge_fails(monkeypatch, tmp_path):
    launcher = load_launcher(monkeypatch, tmp_path)
    sent = _pin_replace_transport(monkeypatch, 200)
    monkeypatch.setattr(
        "daecore.relay.credential_header_detail",
        lambda _host, _port, _secret, *, timeout: (None, "unproven"),
    )

    assert launcher._request_daemon_replace("127.0.0.1", 7424) == "unavailable"
    assert sent == []


def test_replacement_request_reads_a_transport_failure_as_unavailable(
    monkeypatch,
    tmp_path,
):
    launcher = load_launcher(monkeypatch, tmp_path)
    _pin_replace_transport(monkeypatch, URLError("connection refused"))

    assert launcher._request_daemon_replace("127.0.0.1", 7424) == "unavailable"


def test_replacement_request_without_a_candidate_sends_a_plain_drain(
    monkeypatch,
    tmp_path,
):
    """Shutdowns and restorations replace the daemon with nothing, so they
    must not advertise a version the daemon would then compare against."""
    launcher = load_launcher(monkeypatch, tmp_path)
    sent = _pin_replace_transport(monkeypatch, 200)

    launcher._request_daemon_replace("127.0.0.1", 7424)

    request = sent[0]
    assert request.full_url == "http://127.0.0.1:7424/admin/replace"
    assert request.get_method() == "POST"
    assert json.loads(request.data.decode("utf-8")) == {"schema": 1}


def test_replacement_request_carries_the_supplied_candidate_version(
    monkeypatch,
    tmp_path,
):
    launcher = load_launcher(monkeypatch, tmp_path)
    sent = _pin_replace_transport(monkeypatch, 200)

    launcher._request_daemon_replace("127.0.0.1", 7424, target_version="1.2.3")

    assert json.loads(sent[0].data.decode("utf-8")) == {
        "schema": 1,
        "target_version": "1.2.3",
    }


def test_replacement_request_omits_an_empty_candidate_version(monkeypatch, tmp_path):
    """An unreadable distribution version resolves to a falsy value; sending it
    would be a claim the daemon cannot verify."""
    launcher = load_launcher(monkeypatch, tmp_path)
    sent = _pin_replace_transport(monkeypatch, 200)

    launcher._request_daemon_replace("127.0.0.1", 7424, target_version="")

    assert json.loads(sent[0].data.decode("utf-8")) == {"schema": 1}
