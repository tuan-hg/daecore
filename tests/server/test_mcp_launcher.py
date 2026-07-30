import importlib.util
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
LAUNCHER = ROOT / "src" / "daecore" / "scripts" / "mcp_launcher.py"
SOURCE_ENTRYPOINT = ROOT / "scripts" / "mcp_launcher.py"


def assert_action_hint(stderr: str):
    assert "action_hint:" in stderr
    assert "daecore doctor --fix" in stderr


def load_launcher(monkeypatch, tmp_path):
    old_cwd = Path.cwd()
    monkeypatch.setenv("DAECORE_HOME", str(tmp_path / "home"))
    spec = importlib.util.spec_from_file_location("mcp_launcher_under_test", LAUNCHER)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    try:
        spec.loader.exec_module(module)
    finally:
        os.chdir(old_cwd)
    return module


def test_user_disabled_launcher_exits_before_proxy_or_spawn(
    monkeypatch, tmp_path, capsys,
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
    monkeypatch, tmp_path, capsys,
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


def test_disabled_launcher_reconnect_does_not_respawn_daemon(
    monkeypatch, tmp_path,
):
    launcher = load_launcher(monkeypatch, tmp_path)
    home = tmp_path / "home"
    home.mkdir(parents=True, exist_ok=True)
    (home / "disabled").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(
        launcher,
        "_tcp_alive",
        lambda *_args, **_kwargs: pytest.fail("disabled reconnect must not probe"),
    )

    assert launcher._ensure_daemon_for_reconnect(
        "127.0.0.1", 7424, False, 1.0
    ) is False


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

    launcher._run_module_or_source_script(tmp_path / "site-packages" / "daecore" / "scripts" / "mcp_launcher.py")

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
    config = tmp_path / "daecore.toml"
    python_executable = Path(sys.executable)
    if os.name == "nt" and python_executable.name.lower() == "python.exe":
        python_executable = python_executable.with_name("pythonw.exe")

    monkeypatch.setenv("DAECORE_CONFIG", str(config))
    monkeypatch.setattr(launcher, "_current_runtime_fingerprint", lambda: "current")
    monkeypatch.setattr(
        launcher,
        "_read_pidfile",
        lambda: {
            "pid": 123,
            "host": "127.0.0.1",
            "port": 7424,
            "python_executable": str(python_executable),
            "config": str(config),
            "runtime_fingerprint": "current",
        },
    )
    monkeypatch.setattr(launcher, "_process_alive", lambda pid: True)

    assert launcher._pidfile_claims_daemon("127.0.0.1", 7424)


def test_pidfile_claim_rejects_wrong_python_environment(monkeypatch, tmp_path):
    launcher = load_launcher(monkeypatch, tmp_path)
    config = tmp_path / "daecore.toml"
    wrong_python = tmp_path / "other-env" / ("python.exe" if os.name == "nt" else "python")

    monkeypatch.setenv("DAECORE_CONFIG", str(config))
    monkeypatch.setattr(
        launcher,
        "_read_pidfile",
        lambda: {
            "pid": 123,
            "host": "127.0.0.1",
            "port": 7424,
            "python_executable": str(wrong_python),
            "config": str(config),
        },
    )
    monkeypatch.setattr(launcher, "_process_alive", lambda pid: True)

    assert not launcher._pidfile_claims_daemon("127.0.0.1", 7424)


def test_pidfile_claim_adopts_across_workspaces_in_global_mode(monkeypatch, tmp_path):
    # Global mode: workspace B (DAECORE_CONFIG=B) must ADOPT the daemon workspace
    # A spawned — whose pidfile stamped the GLOBAL registry path — instead of
    # thrashing on the divergent DAECORE_CONFIG.
    launcher = load_launcher(monkeypatch, tmp_path)
    registry = tmp_path / "home" / "config.toml"  # _daecore_home() == tmp_path/home
    registry.parent.mkdir(parents=True, exist_ok=True)
    registry.write_text("registry_version = 1\n", encoding="utf-8")
    python_executable = Path(sys.executable)
    if os.name == "nt" and python_executable.name.lower() == "python.exe":
        python_executable = python_executable.with_name("pythonw.exe")

    monkeypatch.setenv("DAECORE_CONFIG", str(tmp_path / "workspace-b" / "daecore.toml"))
    monkeypatch.setattr(launcher, "_current_runtime_fingerprint", lambda: "current")
    monkeypatch.setattr(
        launcher,
        "_read_pidfile",
        lambda: {
            "pid": 123,
            "host": "127.0.0.1",
            "port": 7424,
            "python_executable": str(python_executable),
            "config": str(registry),  # daemon stamped the GLOBAL registry path
            "runtime_fingerprint": "current",
        },
    )
    monkeypatch.setattr(launcher, "_process_alive", lambda pid: True)

    assert launcher._pidfile_claims_daemon("127.0.0.1", 7424)


def test_pidfile_claim_single_repo_still_guards_divergent_config(monkeypatch, tmp_path):
    # No global registry (single-repo): the DAECORE_CONFIG guard is preserved —
    # a daemon stamped with a DIFFERENT launch config is still refused.
    launcher = load_launcher(monkeypatch, tmp_path)  # no config.toml under home
    python_executable = Path(sys.executable)
    if os.name == "nt" and python_executable.name.lower() == "python.exe":
        python_executable = python_executable.with_name("pythonw.exe")

    monkeypatch.setenv("DAECORE_CONFIG", str(tmp_path / "wsB" / "daecore.toml"))
    monkeypatch.setattr(
        launcher,
        "_read_pidfile",
        lambda: {
            "pid": 123,
            "host": "127.0.0.1",
            "port": 7424,
            "python_executable": str(python_executable),
            "config": str(tmp_path / "wsA" / "daecore.toml"),  # different config
        },
    )
    monkeypatch.setattr(launcher, "_process_alive", lambda pid: True)

    assert not launcher._pidfile_claims_daemon("127.0.0.1", 7424)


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
    current = home / "runtime" / "current"
    current.write_text(str(target), encoding="utf-8")

    monkeypatch.setenv("DAECORE_CONFIG", str(config))
    monkeypatch.setattr(
        launcher,
        "_read_pidfile",
        lambda: {
            "pid": 123,
            "host": "127.0.0.1",
            "port": 7424,
            "python_executable": sys.executable,
            "config": str(config),
        },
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
    monkeypatch, tmp_path,
):
    # WAIT_FAILED (or any unrecognised wait result) proves nothing. Reporting
    # dead there would let a second daemon spawn past the pidfile ownership
    # check; reporting alive only costs another wait.
    launcher = load_launcher(monkeypatch, tmp_path)

    monkeypatch.setattr(launcher.os, "name", "nt")
    monkeypatch.setattr(
        launcher, "_windows_liveness_handle_with_error", lambda pid: (1234, 0),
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
    monkeypatch, tmp_path,
):
    launcher = load_launcher(monkeypatch, tmp_path)
    home = tmp_path / "home"
    home.mkdir(parents=True, exist_ok=True)
    lock = home / "update.lock"
    lock.write_text(
        json.dumps({"pid": os.getpid(), "state": "active"}), encoding="utf-8",
    )
    stale = time.time() - 700  # would have failed the old 600s mtime window
    os.utime(lock, (stale, stale))

    assert launcher._update_in_progress() is True
    assert lock.exists()


def test_update_in_progress_false_when_pid_dead_and_lock_not_unlinked(
    monkeypatch, tmp_path,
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
        json.dumps({"pid": None, "state": "idle"}), encoding="utf-8",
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
    monkeypatch.setattr(launcher, "_pidfile_claims_daemon", lambda host, port, adopt_compatible=False: True)
    monkeypatch.setattr(launcher, "_read_daemon_health", lambda host, port: None)

    assert not launcher._daemon_alive_and_trusted("127.0.0.1", 7424, explicit_url=False)


def test_daemon_alive_and_trusted_accepts_healthy_pidfile_daemon(monkeypatch, tmp_path):
    launcher = load_launcher(monkeypatch, tmp_path)

    monkeypatch.setattr(launcher, "_tcp_alive", lambda host, port, timeout=1.0: True)
    monkeypatch.setattr(launcher, "_pidfile_claims_daemon", lambda host, port, adopt_compatible=False: True)
    monkeypatch.setattr(launcher, "_current_runtime_fingerprint", lambda: "current")
    monkeypatch.setattr(
        launcher,
        "_read_daemon_health",
        lambda host, port: {
            "version": "0.1.0",
            "runtime_fingerprint": "current",
            "drain": {"state": "active"},
        },
    )

    assert launcher._daemon_alive_and_trusted("127.0.0.1", 7424, explicit_url=False)


def test_daemon_alive_and_trusted_rejects_stale_runtime_fingerprint(monkeypatch, tmp_path):
    launcher = load_launcher(monkeypatch, tmp_path)

    monkeypatch.setattr(launcher, "_tcp_alive", lambda host, port, timeout=1.0: True)
    monkeypatch.setattr(launcher, "_pidfile_claims_daemon", lambda host, port, adopt_compatible=False: True)
    monkeypatch.setattr(launcher, "_current_runtime_fingerprint", lambda: "current")
    monkeypatch.setattr(
        launcher,
        "_read_daemon_health",
        lambda host, port: {
            "version": "0.1.0",
            "runtime_fingerprint": "stale",
            "drain": {"state": "active"},
        },
    )

    assert not launcher._daemon_alive_and_trusted("127.0.0.1", 7424, explicit_url=False)


def test_daemon_alive_and_trusted_rejects_missing_runtime_fingerprint(monkeypatch, tmp_path):
    launcher = load_launcher(monkeypatch, tmp_path)

    monkeypatch.setattr(launcher, "_tcp_alive", lambda host, port, timeout=1.0: True)
    monkeypatch.setattr(launcher, "_pidfile_claims_daemon", lambda host, port, adopt_compatible=False: True)
    monkeypatch.setattr(launcher, "_current_runtime_fingerprint", lambda: "current")
    monkeypatch.setattr(
        launcher,
        "_read_daemon_health",
        lambda host, port: {"version": "0.1.0", "drain": {"state": "active"}},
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
    monkeypatch.setattr(launcher, "_pidfile_claims_daemon", lambda host, port, adopt_compatible=False: True)
    monkeypatch.setattr(launcher, "_current_runtime_fingerprint", lambda: "relay-old")
    monkeypatch.setattr(launcher, "_current_protocol_version", lambda: 7)
    monkeypatch.setattr(
        launcher,
        "_read_daemon_health",
        lambda host, port: {
            "version": "0.1.0",
            "runtime_fingerprint": "daemon-new",   # different install
            "protocol_version": 7,                  # same wire protocol
            "drain": {"state": "active"},
        },
    )

    assert launcher._daemon_alive_and_trusted(
        "127.0.0.1", 7424, explicit_url=False, adopt_compatible=True)
    # Default (initial route / replacement) stays exact-fingerprint → rejects.
    assert not launcher._daemon_alive_and_trusted(
        "127.0.0.1", 7424, explicit_url=False)


def test_adopt_rejects_mismatched_protocol(monkeypatch, tmp_path):
    # A daemon on an INCOMPATIBLE wire protocol must not be adopted even on the
    # reconnect path — that is the one case that legitimately needs /mcp.
    launcher = load_launcher(monkeypatch, tmp_path)
    monkeypatch.setattr(launcher, "_tcp_alive", lambda host, port, timeout=1.0: True)
    monkeypatch.setattr(launcher, "_pidfile_claims_daemon", lambda host, port, adopt_compatible=False: True)
    monkeypatch.setattr(launcher, "_current_runtime_fingerprint", lambda: "relay-old")
    monkeypatch.setattr(launcher, "_current_protocol_version", lambda: 7)
    monkeypatch.setattr(
        launcher,
        "_read_daemon_health",
        lambda host, port: {
            "version": "0.1.0",
            "runtime_fingerprint": "daemon-new",
            "protocol_version": 8,                  # incompatible
            "drain": {"state": "active"},
        },
    )

    assert not launcher._daemon_alive_and_trusted(
        "127.0.0.1", 7424, explicit_url=False, adopt_compatible=True)


def test_adopt_falls_back_to_fingerprint_when_protocol_absent(monkeypatch, tmp_path):
    # A pre-enhancement daemon omits protocol_version: adoption must require the
    # EXACT fingerprint (never widen trust on an older daemon).
    launcher = load_launcher(monkeypatch, tmp_path)
    monkeypatch.setattr(launcher, "_tcp_alive", lambda host, port, timeout=1.0: True)
    monkeypatch.setattr(launcher, "_pidfile_claims_daemon", lambda host, port, adopt_compatible=False: True)
    monkeypatch.setattr(launcher, "_current_runtime_fingerprint", lambda: "current")
    monkeypatch.setattr(launcher, "_current_protocol_version", lambda: 7)

    matching = {
        "version": "0.1.0", "runtime_fingerprint": "current",
        "drain": {"state": "active"},  # no protocol_version
    }
    monkeypatch.setattr(launcher, "_read_daemon_health", lambda host, port: matching)
    assert launcher._daemon_alive_and_trusted(
        "127.0.0.1", 7424, explicit_url=False, adopt_compatible=True)

    stale = {**matching, "runtime_fingerprint": "stale"}
    monkeypatch.setattr(launcher, "_read_daemon_health", lambda host, port: stale)
    assert not launcher._daemon_alive_and_trusted(
        "127.0.0.1", 7424, explicit_url=False, adopt_compatible=True)


def test_end_to_end_adoption_through_real_pidfile_gate(monkeypatch, tmp_path):
    # Exercises the FULL gate (real _pidfile_claims_daemon + health), NOT a
    # mocked pidfile. After `daecore update` the daemon's pidfile carries a NEW
    # install fingerprint, while _current_runtime_fingerprint is lru-frozen to
    # the OLD value in the long-lived relay. Adoption must still succeed —
    # ownership is proven by alive pid + host/port + same python env; protocol
    # compatibility by /health. Pre-fix the pidfile fingerprint clause rejected
    # this and the whole feature was dead, so this is the load-bearing test the
    # health-half unit tests above could not provide.
    monkeypatch.delenv("DAECORE_CONFIG", raising=False)
    launcher = load_launcher(monkeypatch, tmp_path)
    monkeypatch.setattr(launcher, "_tcp_alive", lambda host, port, timeout=1.0: True)
    monkeypatch.setattr(launcher, "_process_alive", lambda pid: True)
    monkeypatch.setattr(launcher, "_same_python_environment", lambda exe: True)
    monkeypatch.setattr(launcher, "_current_runtime_fingerprint", lambda: "relay-OLD")
    monkeypatch.setattr(launcher, "_current_protocol_version", lambda: 7)
    monkeypatch.setattr(
        launcher,
        "_read_pidfile",
        lambda: {
            "pid": 4321, "port": 7424, "host": "127.0.0.1",
            "python_executable": "/venv/bin/python",
            "runtime_fingerprint": "daemon-NEW",   # post-update install
        },
    )
    monkeypatch.setattr(
        launcher,
        "_read_daemon_health",
        lambda host, port: {
            "version": "0.1.0",
            "runtime_fingerprint": "daemon-NEW",
            "protocol_version": 7,                  # same wire protocol
            "drain": {"state": "active"},
        },
    )

    # Adoption: the full gate accepts the post-update daemon end-to-end.
    assert launcher._daemon_alive_and_trusted(
        "127.0.0.1", 7424, explicit_url=False, adopt_compatible=True)
    # Default: the exact-fingerprint pidfile clause still rejects it, so a fresh
    # relay keeps evicting a stale cross-version daemon.
    assert not launcher._daemon_alive_and_trusted(
        "127.0.0.1", 7424, explicit_url=False)


def test_repo_root_launcher_is_a_thin_packaged_delegate():
    root = (ROOT / "scripts" / "mcp_launcher.py").read_text(encoding="utf-8")

    assert len(root.splitlines()) < 25
    assert 'from daecore.scripts.mcp_launcher import run_source_entrypoint' in root
    assert 'if __name__ == "__main__":' in root
    assert 'run_source_entrypoint(Path(__file__).resolve())' in root


def test_pidfile_claim_rejects_stale_runtime_fingerprint(monkeypatch, tmp_path):
    launcher = load_launcher(monkeypatch, tmp_path)
    config = tmp_path / "daecore.toml"

    monkeypatch.setenv("DAECORE_CONFIG", str(config))
    monkeypatch.setattr(launcher, "_current_runtime_fingerprint", lambda: "current")
    monkeypatch.setattr(
        launcher,
        "_read_pidfile",
        lambda: {
            "pid": 123,
            "host": "127.0.0.1",
            "port": 7424,
            "python_executable": sys.executable,
            "config": str(config),
            "runtime_fingerprint": "stale",
        },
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


def test_wait_for_daemon_trusts_explicit_url_after_tcp_bind(monkeypatch, tmp_path):
    launcher = load_launcher(monkeypatch, tmp_path)

    monkeypatch.setattr(launcher, "_tcp_alive", lambda host, port, timeout=1.0: True)
    monkeypatch.setattr(
        launcher,
        "_pidfile_claims_daemon",
        lambda host, port, adopt_compatible=False: pytest.fail(
            "explicit daemon URL should not require pidfile ownership"),
    )

    assert launcher._wait_for_daemon(
        "127.0.0.1",
        7424,
        timeout_sec=1.0,
        explicit_url=True,
    )


def test_auto_mode_exits_when_untrusted_tcp_listener_cannot_be_replaced(monkeypatch, tmp_path, capsys):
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
    monkeypatch.setattr(launcher, "_pidfile_claims_daemon", lambda host, port, adopt_compatible=False: False)
    monkeypatch.setattr(launcher, "_recover_untrusted_daemon", lambda host, port: False)
    monkeypatch.setattr(
        launcher,
        "_run_proxy_hard",
        lambda url, explicit_url=False: pytest.fail("untrusted daemon should not be proxied"),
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
    monkeypatch.setattr(launcher, "_pidfile_claims_daemon", lambda host, port, adopt_compatible=False: False)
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
    monkeypatch.setattr(launcher, "_run_proxy_hard", lambda url, explicit_url=False: calls.append(("proxy", url)))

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
    monkeypatch.setattr(launcher, "_run_proxy_hard", lambda url, explicit_url=False: calls.append(("proxy", url)))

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
        lambda url, explicit_url=False: pytest.fail("unhealthy daemon should not be proxied"),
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


def test_recover_untrusted_daemon_terminates_pidfile_daemon(monkeypatch, tmp_path):
    launcher = load_launcher(monkeypatch, tmp_path)
    home = tmp_path / "home"
    home.mkdir(parents=True)
    pidfile = home / "daemon.pid"
    pidfile.write_text(
        '{"pid": 4321, "host": "127.0.0.1", "port": 7424}',
        encoding="utf-8",
    )
    calls = []

    monkeypatch.setenv("DAECORE_HOME", str(home))
    monkeypatch.setattr(
        launcher,
        "_read_daemon_health",
        lambda host, port: {"version": "0.1.0", "drain": {"state": "active"}},
    )
    monkeypatch.setattr(launcher, "_process_alive", lambda pid: True)
    monkeypatch.setattr(
        launcher,
        "_request_daemon_replace",
        lambda host, port: calls.append(("replace", host, port)) or False,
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

    assert launcher._recover_untrusted_daemon("127.0.0.1", 7424) is True
    assert calls == [
        ("replace", "127.0.0.1", 7424),
        ("terminate", 4321),
        ("down", "127.0.0.1", 7424),
    ]
    assert not pidfile.exists()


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
    monkeypatch, tmp_path,
):
    if os.name == 'nt':
        monkeypatch.setenv('LOCALAPPDATA', str(tmp_path / 'local-app-data'))
    else:
        monkeypatch.delenv('XDG_RUNTIME_DIR', raising=False)
        monkeypatch.setenv('XDG_STATE_HOME', str(tmp_path / 'xdg-state'))
    launcher = load_launcher(monkeypatch, tmp_path)
    first_home = Path(os.environ['DAECORE_HOME'])
    first = launcher._spawn_lock_path()

    second_home = tmp_path / 'other-home'
    monkeypatch.setenv('DAECORE_HOME', str(second_home))
    second = launcher._spawn_lock_path()

    assert first == second
    assert first.name == 'spawn.lock'
    assert first_home not in first.parents
    assert second_home not in first.parents


def test_spawn_lock_acquisition_does_not_recreate_a_removed_home(
    monkeypatch, tmp_path,
):
    if os.name == 'nt':
        monkeypatch.setenv('LOCALAPPDATA', str(tmp_path / 'local-app-data'))
    else:
        monkeypatch.delenv('XDG_RUNTIME_DIR', raising=False)
        monkeypatch.setenv('XDG_STATE_HOME', str(tmp_path / 'xdg-state'))
    launcher = load_launcher(monkeypatch, tmp_path)
    removed_home = Path(os.environ['DAECORE_HOME'])
    assert not removed_home.exists()

    fd = launcher._acquire_spawn_lock(timeout_sec=0.1)
    assert fd is not None
    launcher._release_spawn_lock(fd)

    assert not removed_home.exists()


def test_recover_untrusted_daemon_terminates_trusted_unhealthy_daemon(monkeypatch, tmp_path):
    launcher = load_launcher(monkeypatch, tmp_path)
    calls = []

    monkeypatch.setattr(launcher, "_read_daemon_health", lambda host, port: None)
    monkeypatch.setattr(launcher, "_pidfile_claims_daemon", lambda host, port, adopt_compatible=False: True)
    monkeypatch.setattr(launcher, "_pidfile_daemon_pid", lambda host, port: 4321)
    monkeypatch.setattr(
        launcher,
        "_request_daemon_replace",
        lambda host, port: pytest.fail("unhealthy daemon cannot answer replace"),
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

    assert launcher._recover_untrusted_daemon("127.0.0.1", 7424) is True
    assert calls == [
        ("terminate", 4321),
        ("down", "127.0.0.1", 7424),
    ]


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
    monkeypatch.setattr(launcher, "_pidfile_claims_daemon", lambda host, port, adopt_compatible=False: False)
    monkeypatch.setattr(launcher, "_run_in_process_stdio", lambda: pytest.fail("explicit URL should proxy"))
    monkeypatch.setattr(launcher, "_run_proxy_hard", lambda url, explicit_url=False: calls.append(url))

    launcher._route_and_run()

    assert calls == ["http://127.0.0.1:7424/mcp"]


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
        ) or True,
    )
    monkeypatch.setattr(
        launcher,
        "_spawn_daemon_detached",
        lambda host, port: pytest.fail("spawn should not run without a lock"),
    )
    monkeypatch.setattr(launcher, "_run_proxy_hard", lambda url, explicit_url=False: calls.append(("proxy", url)))
    monkeypatch.setattr(launcher, "_run_in_process_stdio", lambda: calls.append("stdio"))

    launcher._route_and_run()

    assert calls == [
        ("wait", "127.0.0.1", 7424, 60.0, False),
        ("proxy", "http://127.0.0.1:7424/mcp"),
    ]


def test_spawn_retry_waits_when_peer_startup_owns_lifecycle_lease(
    monkeypatch, tmp_path,
):
    from daecore.daemon.lifecycle_gate import LifecycleMode, MaintenanceDecision

    launcher = load_launcher(monkeypatch, tmp_path)
    monkeypatch.setenv('DAECORE_SPAWN_TIMEOUT', '1')
    monkeypatch.setenv('DAECORE_LAUNCHER_SPAWN_BUDGET_SEC', '10')
    calls = []
    spawn_results = iter([
        None,
        MaintenanceDecision(
            active=True,
            mode=LifecycleMode.STARTUP,
            operation='serve',
            retryable=True,
            reason='peer daemon startup is in progress',
        ),
    ])
    wait_results = iter([False, True])
    monkeypatch.setattr(launcher, '_tcp_alive', lambda *_args, **_kwargs: False)
    monkeypatch.setattr(
        launcher,
        '_spawn_daemon_detached',
        lambda *_args, **_kwargs: calls.append('spawn') or next(spawn_results),
    )
    monkeypatch.setattr(
        launcher,
        '_wait_for_daemon',
        lambda *_args, **_kwargs: calls.append('wait') or next(wait_results),
    )
    monkeypatch.setattr(
        launcher,
        '_daemon_alive_and_trusted',
        lambda *_args, **_kwargs: True,
    )

    assert launcher._spawn_and_wait_with_backoff('127.0.0.1', 7424, False)
    assert calls == ['spawn', 'wait', 'spawn', 'wait']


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
        ) and False,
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
    monkeypatch.setattr(launcher, "_spawn_and_wait_with_backoff", lambda host, port, explicit_url: False)
    monkeypatch.setattr(launcher, "_run_in_process_stdio", lambda: calls.append("stdio"))

    with pytest.raises(SystemExit) as exc:
        launcher._route_and_run()

    assert exc.value.code == 2
    assert calls == [("release", 10)]
    assert_action_hint(capsys.readouterr().err)


def test_proxy_records_connection_failure(monkeypatch, tmp_path):
    launcher = load_launcher(monkeypatch, tmp_path)

    import sys
    import types

    import anyio

    opened = []
    closed = []

    def fake_streamable_http_client(url):
        class _Manager:
            async def __aenter__(self):
                raise RuntimeError("boom")

            async def __aexit__(self, exc_type, exc, tb):
                return False

        return _Manager()

    mcp_mod = sys.modules.get("mcp") or types.ModuleType("mcp")
    monkeypatch.setattr(mcp_mod, "__path__", [], raising=False)
    client_mod = types.ModuleType("mcp.client")
    client_mod.__path__ = []
    streamable_http_mod = types.ModuleType("mcp.client.streamable_http")
    streamable_http_mod.streamable_http_client = fake_streamable_http_client
    server_mod = sys.modules.get("mcp.server") or types.ModuleType("mcp.server")
    monkeypatch.setattr(server_mod, "__path__", [], raising=False)
    stdio_mod = types.ModuleType("mcp.server.stdio")
    stdio_mod.stdio_server = lambda: pytest.fail("stdio should not open")
    monkeypatch.setitem(sys.modules, "mcp", mcp_mod)
    monkeypatch.setitem(sys.modules, "mcp.client", client_mod)
    monkeypatch.setitem(sys.modules, "mcp.client.streamable_http", streamable_http_mod)
    monkeypatch.setitem(sys.modules, "mcp.server", server_mod)
    monkeypatch.setitem(sys.modules, "mcp.server.stdio", stdio_mod)
    monkeypatch.setattr(
        launcher,
        "_record_proxy_connection_opened",
        lambda connection_id, url: opened.append((connection_id, url)),
    )
    monkeypatch.setattr(
        launcher,
        "_record_proxy_connection_closed",
        lambda connection_id, **kwargs: closed.append((connection_id, kwargs)),
    )

    # The session swallows the connection failure and RETURNS the reason —
    # the resilient loop (not an escaping exception) decides what happens
    # next. This is the immediate-RST-at-open path that used to kill relays.
    async def _drive():
        return await launcher._run_proxy_session(
            "http://127.0.0.1:7424/mcp", None, None, launcher._RelayState(),
        )

    reason, pump_duration = anyio.run(_drive)

    assert reason == "proxy_failed"
    assert pump_duration == 0.0  # the pump never started
    assert opened
    assert closed
    assert closed[0][0] == opened[0][0]
    assert closed[0][1]["reason"] == "proxy_failed"
    assert closed[0][1]["level"] == "error"
    assert "RuntimeError: boom" in closed[0][1]["error"]


class _StopProbe(Exception):
    """Sentinel to end an otherwise-infinite watchdog loop in tests."""


def test_proxy_liveness_watchdog_fires_after_consecutive_failures(monkeypatch, tmp_path):
    # A dead daemon refuses the TCP probe; max_failures consecutive misses must
    # trip on_unreachable so the proxy tears down instead of hanging.
    launcher = load_launcher(monkeypatch, tmp_path)
    import anyio

    seq = iter([False, False])
    monkeypatch.setattr(launcher, "_tcp_alive", lambda h, p, timeout=2.0: next(seq))
    calls = []
    anyio.run(
        launcher._proxy_daemon_liveness_watchdog,
        "127.0.0.1", 7424, lambda: calls.append(1), 0.0, 2,
    )
    assert calls == [1]


def test_proxy_liveness_watchdog_resets_on_intervening_alive(monkeypatch, tmp_path):
    # One miss, then alive (counter resets), then two misses → trips ONCE at the
    # end. A single transient blip must not trip the teardown.
    launcher = load_launcher(monkeypatch, tmp_path)
    import anyio

    seq = iter([False, True, False, False])
    monkeypatch.setattr(launcher, "_tcp_alive", lambda h, p, timeout=2.0: next(seq))
    calls = []
    anyio.run(
        launcher._proxy_daemon_liveness_watchdog,
        "127.0.0.1", 7424, lambda: calls.append(1), 0.0, 2,
    )
    assert calls == [1]


def test_proxy_liveness_watchdog_never_fires_while_daemon_alive(monkeypatch, tmp_path):
    # A slow-but-alive daemon keeps accepting the probe — the watchdog must never
    # trip (only _StopProbe, raised artificially, ends the loop).
    launcher = load_launcher(monkeypatch, tmp_path)
    import anyio

    state = {"n": 0}

    def fake(h, p, timeout=2.0):
        state["n"] += 1
        if state["n"] > 4:
            raise _StopProbe
        return True

    monkeypatch.setattr(launcher, "_tcp_alive", fake)
    calls = []
    with pytest.raises(_StopProbe):
        anyio.run(
            launcher._proxy_daemon_liveness_watchdog,
            "127.0.0.1", 7424, lambda: calls.append(1), 0.0, 2,
        )
    assert calls == []


def test_proxy_liveness_config_defaults(monkeypatch, tmp_path):
    launcher = load_launcher(monkeypatch, tmp_path)
    monkeypatch.delenv("DAECORE_PROXY_LIVENESS_INTERVAL_SEC", raising=False)
    monkeypatch.delenv("DAECORE_PROXY_LIVENESS_MAX_FAILURES", raising=False)
    assert launcher._proxy_liveness_config() == (5.0, 2)


def test_proxy_liveness_config_env_override_and_disable(monkeypatch, tmp_path):
    launcher = load_launcher(monkeypatch, tmp_path)
    monkeypatch.setenv("DAECORE_PROXY_LIVENESS_INTERVAL_SEC", "0")
    monkeypatch.setenv("DAECORE_PROXY_LIVENESS_MAX_FAILURES", "3")
    interval, failures = launcher._proxy_liveness_config()
    assert interval == 0.0  # interval <= 0 disables the watchdog in _run_proxy
    assert failures == 3


def test_run_proxy_tears_down_cleanly_when_daemon_dies_mid_connection(monkeypatch, tmp_path):
    # End-to-end: the daemon goes unreachable while both pumps block on a
    # half-open connection (the 2026-05-31 hang). The watchdog must fire, the
    # session must return CLEANLY with reason `daemon_unreachable` (NOT
    # relabeled `proxy_failed`) so the resilient loop reconnects.
    launcher = load_launcher(monkeypatch, tmp_path)

    import sys
    import types

    import anyio

    monkeypatch.setattr(launcher, "_tcp_alive", lambda h, p, timeout=2.0: False)
    monkeypatch.setenv("DAECORE_PROXY_LIVENESS_INTERVAL_SEC", "0.01")
    monkeypatch.setenv("DAECORE_PROXY_LIVENESS_MAX_FAILURES", "1")

    closed = []
    monkeypatch.setattr(launcher, "_record_proxy_connection_opened", lambda cid, url: None)
    monkeypatch.setattr(
        launcher, "_record_proxy_connection_closed",
        lambda cid, **kw: closed.append(kw),
    )

    def fake_streamable_http_client(url):
        # up_read: daemon→proxy; never sent → `async for` blocks (half-open).
        up_send, up_read = anyio.create_memory_object_stream(0)
        up_write, _up_recv = anyio.create_memory_object_stream(8)  # send end (unused)

        class _CM:
            async def __aenter__(self):
                return (up_read, up_write)

            async def __aexit__(self, *exc):
                up_send.close()
                up_read.close()
                return False

        return _CM()

    mcp_mod = sys.modules.get("mcp") or types.ModuleType("mcp")
    monkeypatch.setattr(mcp_mod, "__path__", [], raising=False)
    client_mod = types.ModuleType("mcp.client")
    client_mod.__path__ = []
    streamable_http_mod = types.ModuleType("mcp.client.streamable_http")
    streamable_http_mod.streamable_http_client = fake_streamable_http_client
    monkeypatch.setitem(sys.modules, "mcp", mcp_mod)
    monkeypatch.setitem(sys.modules, "mcp.client", client_mod)
    monkeypatch.setitem(sys.modules, "mcp.client.streamable_http", streamable_http_mod)

    # Must return cleanly (no exception escaping) under a watchdog teardown;
    # move_on_after bounds the test so a broken watchdog fails fast, not hangs.
    async def _drive():
        # down_read: stdin; never sent → `async for` blocks.
        _in_send, down_read = anyio.create_memory_object_stream(0)
        down_write, _out_recv = anyio.create_memory_object_stream(8)
        with anyio.move_on_after(10) as scope:
            reason, _pump_duration = await launcher._run_proxy_session(
                "http://127.0.0.1:7424/mcp", down_read, down_write,
                launcher._RelayState(),
            )
            return scope.cancelled_caught, reason
        return scope.cancelled_caught, None

    hung, reason = anyio.run(_drive)
    assert not hung, "_run_proxy_session hung — watchdog did not tear it down"
    assert reason == "daemon_unreachable"
    assert closed, "no close telemetry recorded"
    assert closed[0]["reason"] == "daemon_unreachable"
    assert closed[0]["level"] == "warn"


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
    log.write_bytes(b"x" * (launcher._BOOT_LOG_ROTATE_BYTES + 1))

    handle = launcher._open_daemon_boot_log(["cmd"])
    assert handle is not None
    handle.close()

    backup = log.with_name(log.name + ".1")
    assert backup.stat().st_size == launcher._BOOT_LOG_ROTATE_BYTES + 1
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
    (tmp_path / "home").mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(
        "daecore.daemon.spawn_guard.daemon_spawn_refusal",
        lambda **_kwargs: None,
    )

    captured: dict = {}

    def fake_popen(cmd, **kwargs):
        captured["cmd"] = cmd
        captured["stderr"] = kwargs["stderr"]
        # The child would inherit the descriptor here; the parent-side handle
        # must still be open at spawn time.
        assert not kwargs["stderr"].closed
        return None

    monkeypatch.setattr(launcher.subprocess, "Popen", fake_popen)

    assert launcher._spawn_daemon_detached("127.0.0.1", 7424) is None

    stderr = captured["stderr"]
    assert stderr is not launcher.subprocess.DEVNULL
    assert Path(stderr.name) == launcher._daemon_boot_log_path()
    assert stderr.closed, "parent must release its boot-log handle after spawn"
    text = launcher._daemon_boot_log_path().read_text(encoding="utf-8")
    assert text.startswith("--- spawn ")
    assert "serve" in text


@pytest.mark.skipif(os.name != "nt", reason="Windows process-object semantics")
def test_process_alive_rejects_exited_process_whose_handle_is_still_open(
    monkeypatch, tmp_path,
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
