"""Spawning the daemon: interpreter selection, the spawn lock, readiness, backoff,
and the retrieval client's demand start, which converges on those primitives."""
from __future__ import annotations

import contextlib
import os
import subprocess
import sys
import time
from pathlib import Path
from unittest import mock

import pytest

from daecore import relay
from daecore.daemon import process_control as control
from daecore.daemon import retrieval_client
from daecore.paths import home as daecore_home

HOST, PORT = "127.0.0.1", 7424
ENDPOINT = ("http://127.0.0.1:7424/mcp", HOST, PORT, False)


@pytest.fixture
def home(monkeypatch, tmp_path) -> Path:
    home = tmp_path / "home"
    monkeypatch.setenv("DAECORE_HOME", str(home))
    monkeypatch.delenv("DAECORE_DAEMON_URL", raising=False)
    if os.name == "nt":
        monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "local-app-data"))
    else:
        monkeypatch.delenv("XDG_RUNTIME_DIR", raising=False)
        monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "xdg-state"))
    return home


@pytest.fixture
def no_sleep(monkeypatch):
    monkeypatch.setattr(time, "sleep", lambda _seconds: None)


def _managed_target(home: Path, label: str = "daecore-99.99.99", *, with_daecore: bool = True):
    """A fake runtime target with a placeholder interpreter and, by default,
    one complete installed-distribution shape."""
    target = home / "runtime" / label
    target.mkdir(parents=True)
    interp = target / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    interp.parent.mkdir(parents=True, exist_ok=True)
    interp.write_text("#!fake-python\n")
    if with_daecore:
        site = (
            target / "Lib" / "site-packages" if os.name == "nt"
            else target / "lib" / "python3.12" / "site-packages"
        )
        (site / "daecore").mkdir(parents=True)
        (site / "daecore" / "__init__.py").write_text("# fake daecore package\n")
        dist = site / "daecore-99.99.99.dist-info"
        dist.mkdir()
        (dist / "METADATA").write_text("Name: daecore\nVersion: 99.99.99\n")
        (dist / "RECORD").write_text("daecore/__init__.py,,\n")
    return target, interp


def _point_at(home: Path, target: Path) -> None:
    pointer = home / "runtime" / "current"
    pointer.parent.mkdir(parents=True, exist_ok=True)
    pointer.write_text(str(target) + "\n")


class DaemonInterpreterTests:
    """The next spawn serves ``runtime/current``; anything else falls back."""

    def test_returns_the_current_target_interpreter_when_the_pointer_is_valid(self, home):
        target, interp = _managed_target(home)
        _point_at(home, target)

        assert Path(control.daemon_python_executable()) == interp

    def test_falls_back_to_this_interpreter_without_a_pointer(self, home):
        assert Path(control.daemon_python_executable()).is_file()

    def test_falls_back_when_the_pointer_target_is_missing(self, home):
        _point_at(home, home / "does-not-exist")

        result = control.daemon_python_executable()

        assert "does-not-exist" not in result
        assert Path(result).is_file()

    def test_falls_back_when_the_target_has_no_interpreter(self, home):
        target = home / "runtime" / "daecore-99.99.99"
        target.mkdir(parents=True)
        _point_at(home, target)

        result = control.daemon_python_executable()

        assert str(target) not in result
        assert Path(result).is_file()

    def test_falls_back_when_the_target_lacks_daecore(self, home):
        """Spawning ``serve`` against a daecore-less target would crash with
        ModuleNotFoundError; the owner falls back instead."""
        target, interp = _managed_target(home, with_daecore=False)
        _point_at(home, target)

        result = control.daemon_python_executable()

        assert Path(result) != interp
        assert Path(result).is_file()

    def test_current_target_spawn_env_removes_the_importing_checkout(self, home, monkeypatch):
        """A managed daemon must not inherit the spawner's source package path."""
        target, interp = _managed_target(home)
        _point_at(home, target)
        import_root = Path(control.__file__).resolve().parents[2]
        unrelated = home / "unrelated-pythonpath"
        monkeypatch.setenv("PYTHONPATH", os.pathsep.join((str(import_root), str(unrelated))))

        spawn_env = control.daemon_spawn_env(control.daemon_interpreter())

        assert spawn_env.get("PYTHONPATH") == str(unrelated)


class SpawnDetachedTests:
    @pytest.fixture(autouse=True)
    def _unguarded(self, home, monkeypatch):
        home.mkdir(parents=True, exist_ok=True)
        monkeypatch.setattr("daecore.daemon.spawn_guard.daemon_spawn_refusal", lambda **_k: None)
        monkeypatch.setattr("daecore.relay._windows_process_in_job", lambda: False)

    def test_sends_daemon_stderr_to_the_boot_log(self, home, monkeypatch):
        captured: dict = {}

        def fake_popen(cmd, **kwargs):
            captured["cmd"] = cmd
            captured["stderr"] = kwargs["stderr"]
            captured["creationflags"] = kwargs.get("creationflags")
            # The child would inherit the descriptor here; the parent-side
            # handle must still be open at spawn time.
            assert not kwargs["stderr"].closed
            return captured

        monkeypatch.setattr(subprocess, "Popen", fake_popen)

        assert control.spawn_detached(HOST, PORT) is captured

        stderr = captured["stderr"]
        assert stderr is not subprocess.DEVNULL
        assert Path(stderr.name) == relay.boot_log_path(daecore_home())
        assert stderr.closed, "parent must release its boot-log handle after spawn"
        if os.name == "nt":
            assert captured["creationflags"] & subprocess.CREATE_BREAKAWAY_FROM_JOB
        text = relay.boot_log_path(daecore_home()).read_text(encoding="utf-8")
        assert text.startswith("--- spawn ")
        assert "serve" in text

    def test_accepts_a_job_broker_without_a_popen_handle(self, home, monkeypatch):
        captured: dict = {}

        def broker(cmd, *, env, cwd, boot_log):
            captured.update(cmd=cmd, env=env, cwd=cwd, boot_log=boot_log)
            boot_log.close()
            return True, None

        monkeypatch.setattr(relay, "spawn_daemon_process", broker)

        assert control.spawn_detached(HOST, PORT) is None
        assert captured["cmd"][-5:] == ["serve", "--host", HOST, "--port", "7424"]
        assert captured["boot_log"].closed

    @pytest.mark.parametrize("pointer_changes", [False, True])
    @pytest.mark.parametrize("windowless", [False, True])
    def test_selected_spawn_keeps_its_environment_isolated(
        self, home, monkeypatch, pointer_changes, windowless,
    ):
        if windowless and os.name != "nt":
            pytest.skip("Windows interpreter selection")
        target, python = _managed_target(home)
        successor, _ = _managed_target(home, "daecore-successor")
        if windowless:
            python = python.with_name("pythonw.exe")
            python.write_text("#!fake-windowless-python\n")
        _point_at(home, target)
        checkout = Path(control.__file__).resolve().parents[2]
        unrelated = home / "unrelated-pythonpath"
        monkeypatch.setenv("PYTHONPATH", os.pathsep.join((str(checkout), str(unrelated))))
        choose = control.daemon_interpreter

        def choose_then_flip():
            selected = choose()
            if pointer_changes:
                _point_at(home, successor)
            return selected

        captured = {}
        monkeypatch.setattr(control, "daemon_interpreter", choose_then_flip)
        monkeypatch.setattr(
            subprocess, "Popen",
            lambda cmd, **kwargs: captured.update(cmd=cmd, **kwargs) or captured,
        )

        control.spawn_detached(HOST, PORT)

        assert Path(captured["cmd"][0]) == python
        assert captured["env"].get("PYTHONPATH") == str(unrelated)

    def test_spawn_does_not_inherit_an_unselected_venv_launcher(self, home, monkeypatch):
        monkeypatch.setenv("__PYVENV_LAUNCHER__", str(home / "unrelated" / "python.exe"))
        monkeypatch.setattr(
            control, "daemon_interpreter", lambda: control.DaemonInterpreter(sys.executable),
        )
        captured = {}
        monkeypatch.setattr(
            subprocess, "Popen",
            lambda cmd, **kwargs: captured.update(cmd=cmd, **kwargs) or captured,
        )

        control.spawn_detached(HOST, PORT)

        assert captured["env"].get("__PYVENV_LAUNCHER__") is None


class SpawnLockTests:
    def test_a_slow_live_owner_keeps_the_spawn_lock(self, home):
        from daecore.lifecycle_gate import lifecycle_control_dir

        with control.spawn_lock(timeout_sec=0.1) as held:
            assert held
            lockfile = lifecycle_control_dir() / "spawn.lock"
            old = time.time() - 120
            os.utime(lockfile, (old, old))
            with control.spawn_lock(timeout_sec=0.1) as second:
                assert not second, "elapsed startup time cannot revoke a live owner's lock"

    def test_a_crashed_owner_leaves_no_lock_to_wait_out(self, home):
        from daecore.lifecycle_gate import lifecycle_control_dir

        lockfile = lifecycle_control_dir() / "spawn.lock"
        lockfile.parent.mkdir(parents=True, exist_ok=True)
        lockfile.write_text("abandoned diagnostic record\n", encoding="utf-8")

        with control.spawn_lock(timeout_sec=0.1) as held:
            assert held

    def test_lock_retries_a_transient_permission_error(self, home, monkeypatch, no_sleep, tmp_path):
        import builtins

        # The first open fails as Windows does while a previous holder is
        # still closing; the retry must hand back a real descriptor, because
        # the lock's release closes whatever it was given.
        real_open = builtins.open
        attempts = iter([PermissionError("closing"), None])

        def fake_open(path, *args, **kwargs):
            result = next(attempts)
            if isinstance(result, BaseException):
                raise result
            return real_open(path, *args, **kwargs)

        monkeypatch.setattr(builtins, "open", fake_open)

        with control.spawn_lock(timeout_sec=1.0) as held:
            assert held is True

    def test_lock_lives_in_one_user_wide_control_namespace(self, home, monkeypatch, tmp_path):
        from daecore.lifecycle_gate import lifecycle_control_dir

        with control.spawn_lock(timeout_sec=0.1) as held:
            assert held is True
            lockfile = lifecycle_control_dir() / "spawn.lock"
            assert lockfile.exists()
            assert home not in lockfile.parents
            # The same user-wide lock is contended from any other home.
            monkeypatch.setenv("DAECORE_HOME", str(tmp_path / "other-home"))
            with control.spawn_lock(timeout_sec=0.1) as held_again:
                assert held_again is False
        assert lockfile.is_file(), "keep one inode for concurrent lock users"
        with control.spawn_lock(timeout_sec=0.1) as released:
            assert released

    def test_lock_acquisition_does_not_recreate_a_removed_home(self, home):
        assert not home.exists()

        with control.spawn_lock(timeout_sec=0.1) as held:
            assert held is True

        assert not home.exists()


class WaitForDaemonTests:
    def test_exited_competing_child_does_not_bypass_the_live_startup_lease(
        self, home, monkeypatch,
    ):
        from daecore import lifecycle_gate

        process = mock.Mock(spec=subprocess.Popen)
        process.poll.return_value = 0
        monkeypatch.setattr(relay, "tcp_alive", lambda *_a, **_k: True)
        monkeypatch.setattr(control, "daemon_trusted", lambda *_a, **_k: True)
        monkeypatch.setattr(
            lifecycle_gate, "read_lifecycle_decision",
            lambda: lifecycle_gate.MaintenanceDecision(active=True, mode=lifecycle_gate.LifecycleMode.STARTUP),
        )

        assert not control.wait_for_daemon(
            HOST, PORT, timeout_sec=0.05, spawned_process=process,
        )

    def test_waits_for_a_trusted_and_healthy_daemon(self, home, monkeypatch, no_sleep):
        attempts = iter([False, False, True])
        monkeypatch.setattr(relay, "tcp_alive", lambda *_a, **_k: True)
        monkeypatch.setattr(control, "daemon_trusted", lambda *_a, **_k: next(attempts))

        assert control.wait_for_daemon(HOST, PORT, timeout_sec=1.0)

    def test_waits_for_the_startup_lease_release(self, home, monkeypatch, no_sleep):
        from daecore import lifecycle_gate

        decisions = iter([
            lifecycle_gate.MaintenanceDecision(active=True, mode=lifecycle_gate.LifecycleMode.STARTUP),
            lifecycle_gate.MaintenanceDecision(active=False, mode=None),
        ])
        monkeypatch.setattr(relay, "tcp_alive", lambda *_a, **_k: True)
        monkeypatch.setattr(control, "daemon_trusted", lambda *_a, **_k: True)
        monkeypatch.setattr(lifecycle_gate, "read_lifecycle_decision", lambda: next(decisions))

        assert control.wait_for_daemon(HOST, PORT, timeout_sec=1.0)

    @pytest.mark.parametrize("mode, ready", [
        ("STARTUP", False), ("MAINTENANCE", True), ("HOST_CONFIG", True), (None, False),
    ])
    def test_readiness_waits_only_for_the_startup_lease(self, home, monkeypatch, no_sleep, mode, ready):
        from daecore import lifecycle_gate

        lifecycle_mode = getattr(lifecycle_gate.LifecycleMode, mode) if mode else None
        monkeypatch.setattr(relay, "tcp_alive", lambda *_a, **_k: True)
        monkeypatch.setattr(control, "daemon_trusted", lambda *_a, **_k: True)
        monkeypatch.setattr(
            lifecycle_gate, "read_lifecycle_decision",
            lambda: lifecycle_gate.MaintenanceDecision(active=True, mode=lifecycle_mode),
        )

        assert control.wait_for_daemon(HOST, PORT, timeout_sec=0.05) is ready

    def test_readiness_fails_closed_when_the_lifecycle_module_is_unavailable(
        self, home, monkeypatch, no_sleep,
    ):
        monkeypatch.setattr(relay, "tcp_alive", lambda *_a, **_k: True)
        monkeypatch.setattr(control, "daemon_trusted", lambda *_a, **_k: True)
        monkeypatch.setitem(sys.modules, "daecore.lifecycle_gate", None)

        assert control.wait_for_daemon(HOST, PORT, timeout_sec=0.05) is False

    def test_trusts_an_explicit_url_after_tcp_bind(self, home, monkeypatch, no_sleep):
        from daecore import lifecycle_gate

        monkeypatch.setattr(relay, "tcp_alive", lambda *_a, **_k: True)
        monkeypatch.setattr(
            relay, "read_daemon_health",
            lambda *_a, **_k: pytest.fail("an explicit daemon URL needs no health proof"),
        )
        monkeypatch.setattr(
            lifecycle_gate, "read_lifecycle_decision",
            lambda: pytest.fail("an explicit URL has no local startup lease"),
        )

        assert control.wait_for_daemon(HOST, PORT, timeout_sec=1.0, explicit_url=True)

    def test_a_spawned_child_that_exits_stops_the_wait(self, home, monkeypatch):
        process = mock.Mock(spec=subprocess.Popen)
        process.poll.return_value = 9
        monkeypatch.setattr(relay, "tcp_alive", lambda *_a, **_k: False)
        monkeypatch.setattr(time, "monotonic", mock.Mock(side_effect=[0.0, 0.0, 11.0]))
        sleep = mock.Mock()
        monkeypatch.setattr(time, "sleep", sleep)

        assert control.wait_for_daemon(HOST, PORT, timeout_sec=10.0, spawned_process=process) is False
        sleep.assert_not_called()


class SpawnAndWaitBackoffTests:
    """All I/O behind the owner's own interface is stubbed."""

    @pytest.fixture(autouse=True)
    def _budget(self, home, monkeypatch, no_sleep):
        monkeypatch.setenv("DAECORE_LAUNCHER_SPAWN_BUDGET_SEC", "1000")

    def _run(self, monkeypatch, *, tcp_alive_values, wait_results, base_timeout="2"):
        spawn_calls = []
        tcp = iter(list(tcp_alive_values))
        waits = iter(list(wait_results))
        monkeypatch.setenv("DAECORE_SPAWN_TIMEOUT", base_timeout)
        monkeypatch.setattr(relay, "tcp_alive", lambda *_a, **_k: next(tcp))
        monkeypatch.setattr(control, "spawn_detached", lambda h, p, **_k: spawn_calls.append((h, p)))
        monkeypatch.setattr(control, "wait_for_daemon", lambda *_a, **_k: next(waits))
        return control.spawn_and_wait(HOST, PORT, False), spawn_calls

    def test_first_attempt_succeeds_without_retry(self, monkeypatch):
        result, spawn_calls = self._run(monkeypatch, tcp_alive_values=[False], wait_results=[True])

        assert result is True
        assert len(spawn_calls) == 1

    @pytest.mark.parametrize('already_listening', [False, True])
    def test_readiness_poll_owns_transient_probe_recovery(self, monkeypatch, already_listening):
        # Exercise the real wait: the first ownership/health probe is not yet
        # ready, then it succeeds. A separate post-wait probe could fail again
        # and must not replace the result of that bounded readiness decision.
        probes = mock.Mock(side_effect=[False, True, False])
        spawn = mock.Mock(return_value=None)
        listening = iter([already_listening])
        monkeypatch.setattr(relay, "tcp_alive", lambda *_a, **_k: next(listening, True))
        monkeypatch.setattr(control, "spawn_detached", spawn)
        monkeypatch.setattr(control, "daemon_trusted", probes)

        assert control.spawn_and_wait(HOST, PORT, False)
        assert probes.call_count == 2
        assert spawn.call_count == (0 if already_listening else 1)

    def test_timeout_doubles_on_each_attempt(self, monkeypatch):
        recorded = []
        monkeypatch.setenv("DAECORE_SPAWN_TIMEOUT", "2")
        monkeypatch.setattr(relay, "tcp_alive", lambda *_a, **_k: False)
        monkeypatch.setattr(control, "spawn_detached", lambda h, p, **_k: None)
        monkeypatch.setattr(
            control, "wait_for_daemon",
            lambda host, port, timeout_sec, **_k: recorded.append(timeout_sec) or False,
        )

        assert control.spawn_and_wait(HOST, PORT, False) is False
        assert recorded == pytest.approx([2.0, 4.0, 8.0])

    def test_three_attempts_then_give_up(self, monkeypatch):
        # Attempt 1 probes once; later attempts probe before and after spawning.
        result, spawn_calls = self._run(
            monkeypatch, tcp_alive_values=[False] * 5, wait_results=[False] * 3,
            base_timeout="1",
        )

        assert result is False
        assert len(spawn_calls) == 3

    def test_an_exited_spawn_is_not_retried_as_a_slow_start(self, monkeypatch):
        process = mock.Mock(spec=subprocess.Popen)
        process.poll.return_value = 9
        monkeypatch.setenv("DAECORE_SPAWN_TIMEOUT", "10")
        monkeypatch.setattr(relay, "tcp_alive", lambda *_a, **_k: False)
        spawn = mock.Mock(return_value=process)
        wait = mock.Mock(return_value=False)
        monkeypatch.setattr(control, "spawn_detached", spawn)
        monkeypatch.setattr(control, "wait_for_daemon", wait)

        assert control.spawn_and_wait(HOST, PORT, False) is False
        spawn.assert_called_once_with(HOST, PORT)
        wait.assert_called_once()

    def test_a_pid_monitor_from_the_windows_broker_waits_for_readiness(self, monkeypatch):
        class PidMonitor:
            pid = 41

            @staticmethod
            def poll():
                return None

        process = PidMonitor()
        monkeypatch.setenv("DAECORE_SPAWN_TIMEOUT", "10")
        monkeypatch.setattr(relay, "tcp_alive", lambda *_a, **_k: False)
        monkeypatch.setattr(control, "spawn_detached", lambda *_a, **_k: process)
        wait = mock.Mock(return_value=True)
        monkeypatch.setattr(control, "wait_for_daemon", wait)

        assert control.spawn_and_wait(HOST, PORT, False) is True
        assert wait.call_args.kwargs["spawned_process"] is process

    def test_an_existing_daemon_skips_the_spawn(self, monkeypatch):
        result, spawn_calls = self._run(monkeypatch, tcp_alive_values=[True], wait_results=[True])

        assert result is True
        assert spawn_calls == []

    def test_the_per_attempt_ceiling_caps_large_base_timeouts(self, monkeypatch):
        recorded = []
        monkeypatch.setenv("DAECORE_SPAWN_TIMEOUT", "200")
        monkeypatch.setattr(relay, "tcp_alive", lambda *_a, **_k: False)
        monkeypatch.setattr(control, "spawn_detached", lambda h, p, **_k: None)
        monkeypatch.setattr(
            control, "wait_for_daemon",
            lambda host, port, timeout_sec, **_k: recorded.append(timeout_sec) or False,
        )

        control.spawn_and_wait(HOST, PORT, False)

        assert recorded == pytest.approx([200.0, 300.0, 300.0])

    def test_the_second_attempt_skips_the_spawn_if_the_daemon_appeared(self, monkeypatch):
        result, spawn_calls = self._run(
            monkeypatch, tcp_alive_values=[False, True], wait_results=[False, True], base_timeout="1",
        )

        assert result is True
        assert len(spawn_calls) == 1

    def test_stops_retrying_when_the_overall_budget_is_exhausted(self, monkeypatch):
        wait_timeouts: list[float] = []
        monkeypatch.setenv("DAECORE_SPAWN_TIMEOUT", "10")
        monkeypatch.setenv("DAECORE_LAUNCHER_SPAWN_BUDGET_SEC", "3")
        monkeypatch.setattr(relay, "tcp_alive", lambda *_a, **_k: False)
        monkeypatch.setattr(control, "spawn_detached", lambda *_a, **_k: None)
        monkeypatch.setattr(
            control, "wait_for_daemon",
            lambda _host, _port, timeout_sec, **_k: wait_timeouts.append(timeout_sec) or False,
        )

        assert control.spawn_and_wait(HOST, PORT, False) is False
        assert wait_timeouts
        assert all(timeout <= 3.0 for timeout in wait_timeouts)

    def test_waits_when_a_peer_startup_owns_the_lifecycle_lease(self, monkeypatch):
        from daecore.lifecycle_gate import LifecycleMode, MaintenanceDecision

        monkeypatch.setenv("DAECORE_SPAWN_TIMEOUT", "1")
        monkeypatch.setenv("DAECORE_LAUNCHER_SPAWN_BUDGET_SEC", "10")
        calls = []
        spawn_results = iter([
            None,
            MaintenanceDecision(
                active=True, mode=LifecycleMode.STARTUP, operation="serve",
                retryable=True, reason="peer daemon startup is in progress",
            ),
        ])
        wait_results = iter([False, True])
        monkeypatch.setattr(relay, "tcp_alive", lambda *_a, **_k: False)
        monkeypatch.setattr(
            control, "spawn_detached", lambda *_a, **_k: calls.append("spawn") or next(spawn_results),
        )
        monkeypatch.setattr(
            control, "wait_for_daemon", lambda *_a, **_k: calls.append("wait") or next(wait_results),
        )

        assert control.spawn_and_wait(HOST, PORT, False)
        assert calls == ["spawn", "wait", "spawn", "wait"]


@contextlib.contextmanager
def _fake_lock(held: bool, released: list | None = None):
    try:
        yield held
    finally:
        if released is not None:
            released.append(held)


class DemandStartTests:
    @pytest.fixture(autouse=True)
    def _endpoint(self, home, monkeypatch):
        monkeypatch.setattr(control, "resolve_endpoint", lambda: ENDPOINT)

    def test_holds_the_spawn_lock_and_rechecks_under_it(self, monkeypatch):
        # Initial probe, post-recovery probe, then the lock-held convergence probe.
        trusted = iter((False, False, False))
        released: list = []
        spawned: list[float] = []
        monkeypatch.setattr(control, "daemon_trusted", lambda *_a, **_k: next(trusted))
        monkeypatch.setattr(control, "spawn_lock", lambda timeout_sec: _fake_lock(True, released))
        monkeypatch.setattr(relay, "tcp_alive", lambda *_a, **_k: False)
        monkeypatch.setattr(
            control, "spawn_and_wait",
            lambda *_a, **kwargs: spawned.append(kwargs["budget_sec"]) or True,
        )

        endpoint = retrieval_client.ensure_daemon_for_demand(budget_sec=10)

        assert endpoint == ENDPOINT
        assert len(spawned) == 1 and 0 < spawned[0] <= 10
        assert released == [True]

    def test_waits_for_the_peer_when_the_spawn_lock_is_owned(self, monkeypatch):
        monkeypatch.setattr(control, "daemon_trusted", lambda *_a, **_k: False)
        monkeypatch.setattr(control, "spawn_lock", lambda timeout_sec: _fake_lock(False))
        monkeypatch.setattr(control, "peer_spawn_wait_timeout", lambda: 30.0)
        monkeypatch.setattr(control, "wait_for_daemon", lambda *_a, **_k: True)
        monkeypatch.setattr(
            control, "spawn_and_wait",
            lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("the peer owns spawning")),
        )

        assert retrieval_client.ensure_daemon_for_demand(budget_sec=10)[-1] is False

    def test_never_spawns_for_an_explicit_remote_endpoint(self, monkeypatch):
        monkeypatch.setattr(
            control, "resolve_endpoint", lambda: ("https://example.test/mcp", "example.test", 443, True),
        )
        monkeypatch.setattr(control, "daemon_trusted", lambda *_a, **_k: False)
        monkeypatch.setattr(
            control, "spawn_lock",
            lambda **_k: (_ for _ in ()).throw(
                AssertionError("an explicit endpoint cannot authorize local spawn"),
            ),
        )

        with pytest.raises(RuntimeError, match="explicit daemon endpoint"):
            retrieval_client.ensure_daemon_for_demand(budget_sec=10)
