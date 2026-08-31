"""Launcher process, pidfile, runtime, and health-identity decisions."""
from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from tests.scripts.mcp_launcher._support import (
    LAUNCHER,
    ROOT,
    load_launcher,
)
from tests.scripts.mcp_launcher._support import pidfile_record as _pidfile_record

SOURCE_ENTRYPOINT = ROOT / "scripts" / "mcp_launcher.py"


def test_user_disabled_launcher_exits_before_proxy_or_spawn(
    monkeypatch,
    tmp_path,
    capsys,
):
    launcher = load_launcher(monkeypatch, tmp_path)
    home = tmp_path / "home"
    home.mkdir(parents=True, exist_ok=True)
    (home / "disabled").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(
        launcher,
        "_tcp_alive",
        lambda *_args, **_kwargs: pytest.fail("disabled launcher must not probe"),
    )

    with pytest.raises(SystemExit) as exc:
        launcher._route_and_run()

    assert exc.value.code == 0
    assert "disabled" in capsys.readouterr().err.lower()


def test_project_disabled_launcher_exits_without_stopping_shared_daemon(
    monkeypatch,
    tmp_path,
    capsys,
):
    launcher = load_launcher(monkeypatch, tmp_path)
    project = tmp_path / "project"
    (project / ".daecore").mkdir(parents=True)
    (project / ".daecore" / "disabled").write_text("{}", encoding="utf-8")
    monkeypatch.chdir(project)
    monkeypatch.setattr(
        launcher,
        "_tcp_alive",
        lambda *_args, **_kwargs: pytest.fail("disabled project must not proxy"),
    )

    with pytest.raises(SystemExit) as exc:
        launcher._route_and_run()

    assert exc.value.code == 0
    assert "disabled" in capsys.readouterr().err.lower()


def test_source_checkout_launcher_exports_src_root_to_child_env(monkeypatch, tmp_path):
    monkeypatch.setenv("PYTHONPATH", "existing-path")
    launcher = load_launcher(monkeypatch, tmp_path)
    old_cwd = Path.cwd()
    try:
        launcher._bootstrap_source_checkout(LAUNCHER)
    finally:
        os.chdir(old_cwd)

    parts = os.environ["PYTHONPATH"].split(os.pathsep)
    assert parts[0] == str(ROOT / "src")
    assert "existing-path" in parts


def test_source_checkout_launcher_imports_without_installed_daecore(tmp_path):
    """Repo-root launcher must bootstrap before importing daecore internals."""
    code = (
        "import importlib.util, pathlib; "
        f"p = pathlib.Path({str(LAUNCHER)!r}); "
        "spec = importlib.util.spec_from_file_location('probe_launcher', p); "
        "m = importlib.util.module_from_spec(spec); "
        "spec.loader.exec_module(m); "
        "print('loaded')"
    )
    env = {
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONNOUSERSITE": "1",
        "DAECORE_HOME": str(tmp_path / "home"),
    }
    result = subprocess.run(
        [sys.executable, "-S", "-c", code],
        cwd=str(ROOT),
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "loaded"


def test_module_execution_uses_installed_main_when_no_source_root(monkeypatch, tmp_path):
    launcher = load_launcher(monkeypatch, tmp_path)
    calls = []
    monkeypatch.setattr(launcher, "main", lambda: calls.append("main"))

    launcher._run_module_or_source_script(
        tmp_path / "site-packages" / "daecore" / "scripts" / "mcp_launcher.py"
    )

    assert calls == ["main"]


def test_repo_root_entrypoint_preserves_source_checkout_config_discovery(monkeypatch):
    """The thin root entry point must retain the packaged source dispatcher."""
    from daecore.scripts import mcp_launcher as packaged_launcher

    spec = importlib.util.spec_from_file_location(
        "mcp_source_entrypoint_under_test",
        SOURCE_ENTRYPOINT,
    )
    entrypoint = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(entrypoint)

    calls = []
    monkeypatch.setattr(
        packaged_launcher,
        "run_source_entrypoint",
        lambda path: calls.append(path),
    )

    entrypoint._main()

    assert calls == [SOURCE_ENTRYPOINT]


def test_pidfile_claim_accepts_same_python_environment(monkeypatch, tmp_path):
    launcher = load_launcher(monkeypatch, tmp_path)
    config = tmp_path / "home" / "daecore.toml"
    python_executable = Path(sys.executable)
    if os.name == "nt" and python_executable.name.lower() == "python.exe":
        python_executable = python_executable.with_name("pythonw.exe")

    monkeypatch.setattr(launcher, "_current_runtime_fingerprint", lambda: "current")
    monkeypatch.setattr(
        launcher,
        "_read_pidfile",
        lambda: _pidfile_record(
            {
                "pid": 123,
                "host": "127.0.0.1",
                "port": 7424,
                "python_executable": str(python_executable),
                "config": str(config),
                "runtime_fingerprint": "current",
            }
        ),
    )
    monkeypatch.setattr(launcher, "_process_alive", lambda pid: True)
    assert launcher._pidfile_claims_daemon("127.0.0.1", 7424)


def test_pidfile_claim_binds_a_live_health_observation_to_the_same_pid(
    monkeypatch,
    tmp_path,
):
    launcher = load_launcher(monkeypatch, tmp_path)
    config = tmp_path / "home" / "daecore.toml"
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
                "runtime_fingerprint": "current",
            }
        ),
    )
    monkeypatch.setattr(launcher, "_process_alive", lambda pid: True)

    assert launcher._pidfile_claims_daemon(
        "127.0.0.1",
        7424,
        health={"pid": 123},
    )
    assert not launcher._pidfile_claims_daemon(
        "127.0.0.1",
        7424,
        health={"pid": 456},
    )
    assert not launcher._pidfile_claims_daemon(
        "127.0.0.1",
        7424,
        health={},
    )


def test_pidfile_claim_rejects_wrong_python_environment(monkeypatch, tmp_path):
    launcher = load_launcher(monkeypatch, tmp_path)
    config = tmp_path / "daecore.toml"
    wrong_python = tmp_path / "other-env" / ("python.exe" if os.name == "nt" else "python")

    monkeypatch.setattr(
        launcher,
        "_read_pidfile",
        lambda: _pidfile_record(
            {
                "pid": 123,
                "host": "127.0.0.1",
                "port": 7424,
                "python_executable": str(wrong_python),
                "config": str(config),
            }
        ),
    )
    monkeypatch.setattr(launcher, "_process_alive", lambda pid: True)

    assert not launcher._pidfile_claims_daemon("127.0.0.1", 7424)


def test_pidfile_claim_adopts_across_workspaces_in_global_mode(monkeypatch, tmp_path):
    # A registered installation still adopts the singleton whose pidfile
    # stamps the stable authority-path identity. Registry creation must not
    # silently switch the launcher's side of that contract.
    launcher = load_launcher(monkeypatch, tmp_path)
    home = tmp_path / "home"  # _daecore_home() == tmp_path/home
    registry = home / "config.toml"
    registry.parent.mkdir(parents=True, exist_ok=True)
    registry.write_text("registry_version = 2\n", encoding="utf-8")
    authority = home / "daecore.toml"
    python_executable = Path(sys.executable)
    if os.name == "nt" and python_executable.name.lower() == "python.exe":
        python_executable = python_executable.with_name("pythonw.exe")

    monkeypatch.setattr(launcher, "_current_runtime_fingerprint", lambda: "current")
    monkeypatch.setattr(
        launcher,
        "_read_pidfile",
        lambda: _pidfile_record(
            {
                "pid": 123,
                "host": "127.0.0.1",
                "port": 7424,
                "python_executable": str(python_executable),
                "config": str(authority),
                "runtime_fingerprint": "current",
            }
        ),
    )
    monkeypatch.setattr(launcher, "_process_alive", lambda pid: True)

    assert launcher._pidfile_claims_daemon("127.0.0.1", 7424)


def test_pidfile_claim_rejects_old_daemon_after_runtime_current_flip(monkeypatch, tmp_path):
    launcher = load_launcher(monkeypatch, tmp_path)
    config = tmp_path / "daecore.toml"
    home = tmp_path / "home"
    target = home / "runtime" / "daecore-0.2.0"
    interp = target / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    interp.parent.mkdir(parents=True, exist_ok=True)
    interp.write_text("# fake python\n", encoding="utf-8")
    if os.name == "nt":
        package_dir = target / "Lib" / "site-packages" / "daecore"
    else:
        package_dir = target / "lib" / "python3.12" / "site-packages" / "daecore"
    package_dir.mkdir(parents=True, exist_ok=True)
    (package_dir / "__init__.py").write_text("# fake\n", encoding="utf-8")
    dist = package_dir.parent / "daecore-0.2.0.dist-info"
    dist.mkdir()
    (dist / "METADATA").write_text(
        "Name: daecore\nVersion: 0.2.0\n", encoding="utf-8"
    )
    (dist / "RECORD").write_text("daecore/__init__.py,,\n", encoding="utf-8")
    current = home / "runtime" / "current"
    current.write_text(str(target), encoding="utf-8")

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
            }
        ),
    )
    monkeypatch.setattr(launcher, "_process_alive", lambda pid: True)

    assert not launcher._pidfile_claims_daemon("127.0.0.1", 7424)


def test_process_alive_treats_windows_access_denied_as_alive(monkeypatch, tmp_path):
    launcher = load_launcher(monkeypatch, tmp_path)

    monkeypatch.setattr(launcher.os, "name", "nt")
    monkeypatch.setattr(
        launcher,
        "_windows_liveness_handle_with_error",
        lambda pid: (None, 5),
    )

    assert launcher._process_alive(123)


def test_process_alive_rejects_missing_windows_process(monkeypatch, tmp_path):
    launcher = load_launcher(monkeypatch, tmp_path)

    monkeypatch.setattr(launcher.os, "name", "nt")
    monkeypatch.setattr(
        launcher,
        "_windows_liveness_handle_with_error",
        lambda pid: (None, 87),
    )

    assert not launcher._process_alive(123)


def test_process_alive_keeps_undecidable_wait_on_the_alive_side(
    monkeypatch,
    tmp_path,
):
    # WAIT_FAILED (or any unrecognised wait result) proves nothing. Reporting
    # dead there would let a second daemon spawn past the pidfile ownership
    # check; reporting alive only costs another wait.
    launcher = load_launcher(monkeypatch, tmp_path)

    monkeypatch.setattr(launcher.os, "name", "nt")
    monkeypatch.setattr(
        launcher,
        "_windows_liveness_handle_with_error",
        lambda pid: (1234, 0),
    )
    monkeypatch.setattr(launcher, "_close_windows_handle", lambda _handle: None)
    monkeypatch.setattr(launcher, "_windows_process_object_exited", lambda _h: None)

    assert launcher._process_alive(123)


def test_process_executable_keeps_the_query_only_access_mask(monkeypatch, tmp_path):
    # The liveness path widened its mask to add SYNCHRONIZE. Every other
    # handle consumer must keep asking for only what it reads.
    launcher = load_launcher(monkeypatch, tmp_path)
    requested: list[int] = []

    monkeypatch.setattr(launcher.os, "name", "nt")
    monkeypatch.setattr(
        launcher,
        "_open_windows_process",
        lambda pid, access: (requested.append(access), (None, 87))[1],
    )

    assert launcher._process_executable(123) is None
    assert requested == [launcher._PROCESS_QUERY_LIMITED_INFORMATION]


def test_update_lock_pid_is_alive_true_for_self(monkeypatch, tmp_path):
    """Exercises the REAL Windows ctypes SYNCHRONIZE branch against this
    test process's own pid -- guaranteed alive, deterministic, no mocking."""
    launcher = load_launcher(monkeypatch, tmp_path)
    assert launcher._update_lock_pid_is_alive(os.getpid()) is True


def test_update_lock_pid_is_alive_false_for_nonpositive_pid(monkeypatch, tmp_path):
    launcher = load_launcher(monkeypatch, tmp_path)
    assert launcher._update_lock_pid_is_alive(0) is False
    assert launcher._update_lock_pid_is_alive(-1) is False


def test_update_lock_pid_is_alive_posix_branch(monkeypatch, tmp_path):
    """Forces the POSIX branch's three exception paths via a mocked
    `os.kill` -- never the real syscall. A real `os.kill(pid, 0)` on this
    Windows dev machine can terminate the target rather than probe it, so
    the branch is exercised through mocking, not a forced real call."""
    launcher = load_launcher(monkeypatch, tmp_path)
    monkeypatch.setattr(launcher.os, "name", "posix")

    def _lookup_error(pid, sig):
        raise ProcessLookupError()

    monkeypatch.setattr(launcher.os, "kill", _lookup_error)
    assert launcher._update_lock_pid_is_alive(4242) is False

    def _permission_error(pid, sig):
        raise PermissionError()

    monkeypatch.setattr(launcher.os, "kill", _permission_error)
    assert launcher._update_lock_pid_is_alive(4242) is True

    monkeypatch.setattr(launcher.os, "kill", lambda pid, sig: None)
    assert launcher._update_lock_pid_is_alive(4242) is True


def test_read_update_lock_state_absent_returns_none(monkeypatch, tmp_path):
    launcher = load_launcher(monkeypatch, tmp_path)
    assert launcher._read_update_lock_state() is None


def test_read_update_lock_state_corrupt_returns_none(monkeypatch, tmp_path):
    launcher = load_launcher(monkeypatch, tmp_path)
    lock = tmp_path / "home" / "update.lock"
    lock.parent.mkdir(parents=True, exist_ok=True)
    lock.write_text("{not-json", encoding="utf-8")
    assert launcher._read_update_lock_state() is None


def test_update_in_progress_true_when_active_state_pid_alive_even_with_stale_mtime(
    monkeypatch,
    tmp_path,
):
    launcher = load_launcher(monkeypatch, tmp_path)
    home = tmp_path / "home"
    home.mkdir(parents=True, exist_ok=True)
    lock = home / "update.lock"
    lock.write_text(
        json.dumps({"pid": os.getpid(), "state": "active"}),
        encoding="utf-8",
    )
    stale = time.time() - 700  # would have failed the old 600s mtime window
    os.utime(lock, (stale, stale))

    assert launcher._update_in_progress() is True
    assert lock.exists()


def test_update_in_progress_false_when_pid_dead_and_lock_not_unlinked(
    monkeypatch,
    tmp_path,
):
    launcher = load_launcher(monkeypatch, tmp_path)
    home = tmp_path / "home"
    home.mkdir(parents=True, exist_ok=True)
    lock = home / "update.lock"
    payload = {"pid": 999999, "state": "active"}
    lock.write_text(json.dumps(payload), encoding="utf-8")
    monkeypatch.setattr(launcher, "_update_lock_pid_is_alive", lambda pid: False)

    assert launcher._update_in_progress() is False
    assert lock.exists(), "a dead-pid lock must never be unlinked by this reader"
    assert json.loads(lock.read_text(encoding="utf-8")) == payload


def test_update_in_progress_false_when_idle(monkeypatch, tmp_path):
    launcher = load_launcher(monkeypatch, tmp_path)
    home = tmp_path / "home"
    home.mkdir(parents=True, exist_ok=True)
    (home / "update.lock").write_text(
        json.dumps({"pid": None, "state": "idle"}),
        encoding="utf-8",
    )

    assert launcher._update_in_progress() is False


def test_update_in_progress_false_when_absent(monkeypatch, tmp_path):
    launcher = load_launcher(monkeypatch, tmp_path)
    assert launcher._update_in_progress() is False


def test_update_in_progress_false_when_unparseable(monkeypatch, tmp_path):
    launcher = load_launcher(monkeypatch, tmp_path)
    home = tmp_path / "home"
    home.mkdir(parents=True, exist_ok=True)
    (home / "update.lock").write_text("{not-json", encoding="utf-8")

    assert launcher._update_in_progress() is False


def test_daemon_alive_and_trusted_requires_responsive_health(monkeypatch, tmp_path):
    launcher = load_launcher(monkeypatch, tmp_path)

    monkeypatch.setattr(launcher, "_tcp_alive", lambda host, port, timeout=1.0: True)
    monkeypatch.setattr(
        launcher,
        "_pidfile_claims_daemon",
        lambda host, port, **kwargs: True,
    )
    monkeypatch.setattr(launcher, "_read_daemon_health", lambda host, port: None)

    assert not launcher._daemon_alive_and_trusted("127.0.0.1", 7424, explicit_url=False)


def test_daemon_alive_and_trusted_accepts_healthy_pidfile_daemon(monkeypatch, tmp_path):
    launcher = load_launcher(monkeypatch, tmp_path)

    monkeypatch.setattr(launcher, "_tcp_alive", lambda host, port, timeout=1.0: True)
    monkeypatch.setattr(
        launcher,
        "_pidfile_claims_daemon",
        lambda host, port, **kwargs: True,
    )
    monkeypatch.setattr(launcher, "_current_runtime_fingerprint", lambda: "current")
    monkeypatch.setattr(
        launcher,
        "_read_daemon_health",
        lambda host, port: {
            "pid": 4321,
            "version": "0.1.0",
            "runtime_fingerprint": "current",
            "drain": {"state": "active"},
        },
    )

    assert launcher._daemon_alive_and_trusted("127.0.0.1", 7424, explicit_url=False)


def test_daemon_alive_and_trusted_rejects_stale_runtime_fingerprint(monkeypatch, tmp_path):
    launcher = load_launcher(monkeypatch, tmp_path)

    monkeypatch.setattr(launcher, "_tcp_alive", lambda host, port, timeout=1.0: True)
    monkeypatch.setattr(
        launcher,
        "_pidfile_claims_daemon",
        lambda host, port, **kwargs: True,
    )
    monkeypatch.setattr(launcher, "_current_runtime_fingerprint", lambda: "current")
    monkeypatch.setattr(
        launcher,
        "_read_daemon_health",
        lambda host, port: {
            "pid": 4321,
            "version": "0.1.0",
            "runtime_fingerprint": "stale",
            "drain": {"state": "active"},
        },
    )

    assert not launcher._daemon_alive_and_trusted("127.0.0.1", 7424, explicit_url=False)


def test_daemon_alive_and_trusted_rejects_missing_runtime_fingerprint(monkeypatch, tmp_path):
    launcher = load_launcher(monkeypatch, tmp_path)

    monkeypatch.setattr(launcher, "_tcp_alive", lambda host, port, timeout=1.0: True)
    monkeypatch.setattr(
        launcher,
        "_pidfile_claims_daemon",
        lambda host, port, **kwargs: True,
    )
    monkeypatch.setattr(launcher, "_current_runtime_fingerprint", lambda: "current")
    monkeypatch.setattr(
        launcher,
        "_read_daemon_health",
        lambda host, port: {
            "pid": 4321,
            "version": "0.1.0",
            "drain": {"state": "active"},
        },
    )

    assert not launcher._daemon_alive_and_trusted("127.0.0.1", 7424, explicit_url=False)


def test_adopt_accepts_compatible_protocol_across_fingerprint(monkeypatch, tmp_path):
    # Reconnect/adoption: a post-update daemon has a DIFFERENT install
    # fingerprint but the SAME wire protocol. adopt_compatible=True must accept
    # it (the relay is a transport proxy; a fingerprint mismatch must not block
    # the reconnect). The DEFAULT path still rejects it, so a fresh relay keeps
    # evicting a stale cross-version daemon.
    launcher = load_launcher(monkeypatch, tmp_path)
    monkeypatch.setattr(launcher, "_tcp_alive", lambda host, port, timeout=1.0: True)
    monkeypatch.setattr(
        launcher,
        "_pidfile_claims_daemon",
        lambda host, port, **kwargs: True,
    )
    monkeypatch.setattr(launcher, "_current_runtime_fingerprint", lambda: "relay-old")
    monkeypatch.setattr(launcher, "_current_protocol_version", lambda: 7)
    monkeypatch.setattr(
        launcher,
        "_read_daemon_health",
        lambda host, port: {
            "pid": 4321,
            "version": "0.1.0",
            "runtime_fingerprint": "daemon-new",  # different install
            "protocol_version": 7,  # same wire protocol
            "drain": {"state": "active"},
        },
    )

    assert launcher._daemon_alive_and_trusted(
        "127.0.0.1", 7424, explicit_url=False, adopt_compatible=True
    )
    # Default (initial route / replacement) stays exact-fingerprint → rejects.
    assert not launcher._daemon_alive_and_trusted("127.0.0.1", 7424, explicit_url=False)


def test_adopt_rejects_mismatched_protocol(monkeypatch, tmp_path):
    # A daemon on an INCOMPATIBLE wire protocol must not be adopted even on the
    # reconnect path — that is the one case that legitimately needs /mcp.
    launcher = load_launcher(monkeypatch, tmp_path)
    monkeypatch.setattr(launcher, "_tcp_alive", lambda host, port, timeout=1.0: True)
    monkeypatch.setattr(
        launcher,
        "_pidfile_claims_daemon",
        lambda host, port, **kwargs: True,
    )
    monkeypatch.setattr(launcher, "_current_runtime_fingerprint", lambda: "relay-old")
    monkeypatch.setattr(launcher, "_current_protocol_version", lambda: 7)
    monkeypatch.setattr(
        launcher,
        "_read_daemon_health",
        lambda host, port: {
            "pid": 4321,
            "version": "0.1.0",
            "runtime_fingerprint": "daemon-new",
            "protocol_version": 8,  # incompatible
            "drain": {"state": "active"},
        },
    )

    assert not launcher._daemon_alive_and_trusted(
        "127.0.0.1", 7424, explicit_url=False, adopt_compatible=True
    )


def test_adopt_falls_back_to_fingerprint_when_protocol_absent(monkeypatch, tmp_path):
    # A pre-enhancement daemon omits protocol_version: adoption must require the
    # EXACT fingerprint (never widen trust on an older daemon).
    launcher = load_launcher(monkeypatch, tmp_path)
    monkeypatch.setattr(launcher, "_tcp_alive", lambda host, port, timeout=1.0: True)
    monkeypatch.setattr(
        launcher,
        "_pidfile_claims_daemon",
        lambda host, port, **kwargs: True,
    )
    monkeypatch.setattr(launcher, "_current_runtime_fingerprint", lambda: "current")
    monkeypatch.setattr(launcher, "_current_protocol_version", lambda: 7)

    matching = {
        "pid": 4321,
        "version": "0.1.0",
        "runtime_fingerprint": "current",
        "drain": {"state": "active"},  # no protocol_version
    }
    monkeypatch.setattr(launcher, "_read_daemon_health", lambda host, port: matching)
    assert launcher._daemon_alive_and_trusted(
        "127.0.0.1", 7424, explicit_url=False, adopt_compatible=True
    )

    stale = {**matching, "runtime_fingerprint": "stale"}
    monkeypatch.setattr(launcher, "_read_daemon_health", lambda host, port: stale)
    assert not launcher._daemon_alive_and_trusted(
        "127.0.0.1", 7424, explicit_url=False, adopt_compatible=True
    )


def test_end_to_end_adoption_through_real_pidfile_gate(monkeypatch, tmp_path):
    # Exercises the FULL gate (real _pidfile_claims_daemon + health), NOT a
    # mocked pidfile. After `daecore update` the daemon's pidfile carries a NEW
    # install fingerprint, while _current_runtime_fingerprint is lru-frozen to
    # the OLD value in the long-lived relay. Adoption must still succeed —
    # ownership is proven by alive pid + host/port + same python env; protocol
    # compatibility by /health. Pre-fix the pidfile fingerprint clause rejected
    # this and the whole feature was dead, so this is the load-bearing test the
    # health-half unit tests above could not provide.
    launcher = load_launcher(monkeypatch, tmp_path)
    monkeypatch.setattr(launcher, "_tcp_alive", lambda host, port, timeout=1.0: True)
    monkeypatch.setattr(launcher, "_process_alive", lambda pid: True)
    monkeypatch.setattr(launcher, "_same_python_environment", lambda exe: True)
    monkeypatch.setattr(launcher, "_current_runtime_fingerprint", lambda: "relay-OLD")
    monkeypatch.setattr(launcher, "_current_protocol_version", lambda: 7)
    monkeypatch.setattr(
        launcher,
        "_read_pidfile",
        lambda: _pidfile_record(
            {
                "pid": 4321,
                "port": 7424,
                "host": "127.0.0.1",
                "python_executable": "/venv/bin/python",
                "config": str(tmp_path / "home" / "daecore.toml"),
                "runtime_fingerprint": "daemon-NEW",  # post-update install
            }
        ),
    )
    monkeypatch.setattr(
        launcher,
        "_read_daemon_health",
        lambda host, port: {
            "pid": 4321,
            "version": "0.1.0",
            "runtime_fingerprint": "daemon-NEW",
            "protocol_version": 7,  # same wire protocol
            "drain": {"state": "active"},
        },
    )

    # Adoption: the full gate accepts the post-update daemon end-to-end.
    assert launcher._daemon_alive_and_trusted(
        "127.0.0.1", 7424, explicit_url=False, adopt_compatible=True
    )
    # Default: the exact-fingerprint pidfile clause still rejects it, so a fresh
    # relay keeps evicting a stale cross-version daemon.
    assert not launcher._daemon_alive_and_trusted("127.0.0.1", 7424, explicit_url=False)
