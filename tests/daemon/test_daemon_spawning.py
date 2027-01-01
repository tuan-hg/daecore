"""Spawning the daemon: interpreter selection, the spawn lock, readiness, backoff,
and the retrieval client's demand start, which converges on those primitives."""
from __future__ import annotations

import contextlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from unittest import mock

import pytest

from daecore.daemon import replacement, retrieval_client, spawning, trust
from daecore.paths import home as daecore_home
from daecore.relay_support import identity, runtime_selection, spawn_launch, startup_files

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
    """A complete runtime fixture, optionally missing its installed package."""
    from tests._helpers.runtime_targets import make_runtime_target

    target = make_runtime_target(home, label)
    if not with_daecore:
        package = runtime_selection.installed_package_root(target)
        assert package is not None
        (package / "__init__.py").unlink()
    interp = target / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    return target, interp


def _point_at(home: Path, target: Path) -> None:
    pointer = home / "runtime" / "current"
    pointer.parent.mkdir(parents=True, exist_ok=True)
    pointer.write_text(str(target) + "\n")


class DaemonInterpreterTests:
    """Spawn uses the shared selected runtime and refuses broken managed state."""

    def test_returns_the_current_target_interpreter_when_the_pointer_is_valid(self, home):
        target, interp = _managed_target(home)
        _point_at(home, target)

        expected = Path(sys._base_executable).resolve() if os.name == 'nt' else interp
        assert Path(spawning.daemon_interpreter().python) == expected

    def test_falls_back_to_this_interpreter_without_a_pointer(self, home):
        assert Path(spawning.daemon_interpreter().python).is_file()

    @pytest.mark.skipif(os.name != 'nt', reason='Windows GUI redirector failures')
    def test_unavailable_venv_base_uses_only_the_console_redirector(self, home, tmp_path, monkeypatch):
        scripts = tmp_path / 'seed' / 'Scripts'
        scripts.mkdir(parents=True)
        (scripts / 'python.exe').touch()
        (scripts / 'pythonw.exe').touch()
        monkeypatch.setattr(sys, 'executable', str(scripts / 'pythonw.exe'))
        assert spawning.daemon_interpreter().python == str(scripts / 'python.exe')

    @pytest.mark.parametrize("fault", ["missing", "partial", "no-package"])
    def test_refuses_when_no_managed_target_is_intact(self, home, fault):
        if fault == "missing":
            target = home / "runtime/daecore-missing"
        elif fault == "partial":
            target = home / "runtime/daecore-partial"
            target.mkdir(parents=True)
        else:
            target, _ = _managed_target(home, with_daecore=False)
        _point_at(home, target)
        with pytest.raises(runtime_selection.DaemonRuntimeError, match="No intact managed runtime"):
            spawning.daemon_interpreter()

    def test_current_target_spawn_env_removes_the_importing_checkout(self, home, monkeypatch):
        """A managed daemon must not inherit the spawner's source package path."""
        target, interp = _managed_target(home)
        _point_at(home, target)
        import_root = Path(trust.__file__).resolve().parents[2]
        unrelated = home / "unrelated-pythonpath"
        monkeypatch.setenv("PYTHONPATH", os.pathsep.join((str(import_root), str(unrelated))))

        spawn_env = spawning.daemon_spawn_env(spawning.daemon_interpreter())

        assert spawn_env.get("PYTHONPATH") == str(unrelated)


class SpawnDetachedTests:
    @pytest.fixture(autouse=True)
    def _unguarded(self, home, monkeypatch):
        home.mkdir(parents=True, exist_ok=True)
        monkeypatch.setattr("daecore.daemon.spawn_guard.daemon_spawn_refusal", lambda **_k: None)
        monkeypatch.setattr("daecore.relay_support.spawn_launch._windows_process_in_job", lambda: False)

    def test_sends_daemon_stderr_to_the_boot_log(self, home, monkeypatch):
        captured: dict = {}

        def fake_popen(cmd, **kwargs):
            captured["cmd"] = cmd
            captured["stderr"] = kwargs["stderr"]
            captured["creationflags"] = kwargs.get("creationflags")
            # The child would inherit the descriptor here; the parent-side
            # handle must still be open at spawn time.
            assert not kwargs["stderr"].closed
            assert kwargs.get("cwd") is None, "the service starts in the folder of the program that asks"
            return captured

        monkeypatch.setattr(subprocess, "Popen", fake_popen)

        attempt = spawning.spawn_detached(HOST, PORT)
        assert attempt.process is captured
        attempt.close()

        stderr = captured["stderr"]
        assert stderr is not subprocess.DEVNULL
        assert Path(stderr.name) == startup_files.boot_log_path(daecore_home())
        assert stderr.closed, "parent must release its boot-log handle after spawn"
        if os.name == "nt":
            assert captured["creationflags"] & subprocess.CREATE_BREAKAWAY_FROM_JOB
        text = startup_files.boot_log_path(daecore_home()).read_text(encoding="utf-8")
        assert text.startswith("--- spawn ")
        assert "serve" in text

    def test_accepts_a_job_broker_without_a_popen_handle(self, home, monkeypatch):
        captured: dict = {}

        def broker(cmd, *, env, boot_log, port, ready_within_sec):
            captured.update(cmd=cmd, env=env, boot_log=boot_log, waiting=(port, ready_within_sec))
            boot_log.close()
            return True, None

        monkeypatch.setattr(spawn_launch, "spawn_daemon_process", broker)

        assert spawning.spawn_detached(HOST, PORT, ready_within_sec=30.0) is None
        assert captured["cmd"][-5:] == ["serve", "--host", HOST, "--port", "7424"]
        assert captured["waiting"] == (PORT, 30.0)
        assert captured["boot_log"].closed

    @pytest.mark.parametrize("pointer_changes", [False, True])
    @pytest.mark.parametrize("source", ["current", "receipt", "scan"])
    def test_selected_spawn_keeps_its_environment_isolated(
        self, home, monkeypatch, pointer_changes, source,
    ):
        target, python = _managed_target(home)
        successor, _ = _managed_target(home, "daecore-successor")
        if os.name == "nt":
            python = Path(sys._base_executable).resolve()
        _point_at(home, target if source == "current" else home / "runtime/daecore-missing")
        if source == "receipt":
            (home / "update-state.json").write_text(json.dumps({"runtime_target": str(target)}))
        elif source == "scan":
            os.utime(successor, (10, 10))
        monkeypatch.delenv('DAECORE_SERVE_IGNORE_RUNTIME_MISMATCH', raising=False)
        checkout = Path(trust.__file__).resolve().parents[2]
        unrelated = home / "unrelated-pythonpath"
        monkeypatch.setenv("PYTHONPATH", os.pathsep.join((str(checkout), str(unrelated))))
        choose = spawning.daemon_interpreter

        def choose_then_flip():
            selected = choose()
            if pointer_changes:
                _point_at(home, successor)
            return selected

        captured = {}
        monkeypatch.setattr(spawning, "daemon_interpreter", choose_then_flip)
        monkeypatch.setattr(
            subprocess, "Popen",
            lambda cmd, **kwargs: captured.update(cmd=cmd, **kwargs) or captured,
        )

        attempt = spawning.spawn_detached(HOST, PORT)
        attempt.close()

        assert Path(captured["cmd"][0]) == python
        assert captured["env"].get("PYTHONPATH") == str(unrelated)
        assert captured["env"].get('DAECORE_SERVE_IGNORE_RUNTIME_MISMATCH') is None

    def test_spawn_does_not_inherit_an_unselected_venv_launcher(self, home, monkeypatch):
        monkeypatch.setenv("__PYVENV_LAUNCHER__", str(home / "unrelated" / "python.exe"))
        monkeypatch.setattr(
            spawning, "daemon_interpreter", lambda: spawning.DaemonInterpreter(sys.executable),
        )
        captured = {}
        monkeypatch.setattr(
            subprocess, "Popen",
            lambda cmd, **kwargs: captured.update(cmd=cmd, **kwargs) or captured,
        )

        spawning.spawn_detached(HOST, PORT)

        assert captured["env"].get("__PYVENV_LAUNCHER__") is None


class SpawnLockTests:
    def test_a_slow_live_owner_keeps_the_spawn_lock(self, home):
        from daecore.lifecycle_gate import spawn_lock_path

        with spawning.spawn_lock(timeout_sec=0.1) as held:
            assert held
            lockfile = spawn_lock_path()
            old = time.time() - 120
            os.utime(lockfile, (old, old))
            with spawning.spawn_lock(timeout_sec=0.1) as second:
                assert not second, "elapsed startup time cannot revoke a live owner's lock"

    def test_a_crashed_owner_leaves_no_lock_to_wait_out(self, home):
        from daecore.lifecycle_gate import spawn_lock_path

        lockfile = spawn_lock_path()
        lockfile.parent.mkdir(parents=True, exist_ok=True)
        lockfile.write_text("abandoned diagnostic record\n", encoding="utf-8")

        with spawning.spawn_lock(timeout_sec=0.1) as held:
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

        with spawning.spawn_lock(timeout_sec=1.0) as held:
            assert held is True

    def test_lock_lives_in_one_user_wide_control_namespace(self, home, monkeypatch, tmp_path):
        from daecore.lifecycle_gate import spawn_lock_path

        with spawning.spawn_lock(timeout_sec=0.1) as held:
            assert held is True
            lockfile = spawn_lock_path()
            assert lockfile.exists()
            assert home not in lockfile.parents
            # The same user-wide lock is contended from any other home.
            monkeypatch.setenv("DAECORE_HOME", str(tmp_path / "other-home"))
            with spawning.spawn_lock(timeout_sec=0.1) as held_again:
                assert held_again is False
        assert lockfile.is_file(), "keep one inode for concurrent lock users"
        with spawning.spawn_lock(timeout_sec=0.1) as released:
            assert released

    def test_lock_acquisition_does_not_recreate_a_removed_home(self, home):
        assert not home.exists()

        with spawning.spawn_lock(timeout_sec=0.1) as held:
            assert held is True

        assert not home.exists()


class WaitForDaemonTests:
    def test_exited_competing_child_does_not_bypass_the_live_startup_lease(
        self, home, monkeypatch,
    ):
        from daecore import lifecycle_gate

        process = mock.Mock(spec=subprocess.Popen)
        process.poll.return_value = 0
        process.outcome = lambda: "peer-startup"
        monkeypatch.setattr(identity, "tcp_alive", lambda *_a, **_k: True)
        monkeypatch.setattr(trust, "daemon_trusted", lambda *_a, **_k: True)
        monkeypatch.setattr(
            lifecycle_gate, "read_lifecycle_decision",
            lambda: lifecycle_gate.MaintenanceDecision(active=True, mode=lifecycle_gate.LifecycleMode.STARTUP),
        )

        assert not spawning.wait_for_daemon(
            HOST, PORT, timeout_sec=0.05, spawned_process=process,
        )

    def test_waits_for_a_trusted_and_healthy_daemon(self, home, monkeypatch, no_sleep):
        attempts = iter([False, False, True])
        monkeypatch.setattr(identity, "tcp_alive", lambda *_a, **_k: True)
        monkeypatch.setattr(trust, "daemon_trusted", lambda *_a, **_k: next(attempts))

        assert spawning.wait_for_daemon(HOST, PORT, timeout_sec=1.0)

    def test_waits_for_the_startup_lease_release(self, home, monkeypatch, no_sleep):
        from daecore import lifecycle_gate

        decisions = iter([
            lifecycle_gate.MaintenanceDecision(active=True, mode=lifecycle_gate.LifecycleMode.STARTUP),
            lifecycle_gate.MaintenanceDecision(active=False, mode=None),
        ])
        monkeypatch.setattr(identity, "tcp_alive", lambda *_a, **_k: True)
        monkeypatch.setattr(trust, "daemon_trusted", lambda *_a, **_k: True)
        monkeypatch.setattr(lifecycle_gate, "read_lifecycle_decision", lambda: next(decisions))

        assert spawning.wait_for_daemon(HOST, PORT, timeout_sec=1.0)

    @pytest.mark.parametrize("mode, ready", [
        ("STARTUP", False), ("MAINTENANCE", True), ("HOST_CONFIG", True), (None, False),
    ])
    def test_readiness_waits_only_for_the_startup_lease(self, home, monkeypatch, no_sleep, mode, ready):
        from daecore import lifecycle_gate

        lifecycle_mode = getattr(lifecycle_gate.LifecycleMode, mode) if mode else None
        monkeypatch.setattr(identity, "tcp_alive", lambda *_a, **_k: True)
        monkeypatch.setattr(trust, "daemon_trusted", lambda *_a, **_k: True)
        monkeypatch.setattr(
            lifecycle_gate, "read_lifecycle_decision",
            lambda: lifecycle_gate.MaintenanceDecision(active=True, mode=lifecycle_mode),
        )

        assert spawning.wait_for_daemon(HOST, PORT, timeout_sec=0.05) is ready

    def test_readiness_fails_closed_when_the_lifecycle_module_is_unavailable(
        self, home, monkeypatch, no_sleep,
    ):
        monkeypatch.setattr(identity, "tcp_alive", lambda *_a, **_k: True)
        monkeypatch.setattr(trust, "daemon_trusted", lambda *_a, **_k: True)
        monkeypatch.setitem(sys.modules, "daecore.lifecycle_gate", None)

        assert spawning.wait_for_daemon(HOST, PORT, timeout_sec=0.05) is False

    def test_trusts_an_explicit_url_after_tcp_bind(self, home, monkeypatch, no_sleep):
        from daecore import lifecycle_gate

        monkeypatch.setattr(identity, "tcp_alive", lambda *_a, **_k: True)
        monkeypatch.setattr(
            identity, "read_daemon_health",
            lambda *_a, **_k: pytest.fail("an explicit daemon URL needs no health proof"),
        )
        monkeypatch.setattr(
            lifecycle_gate, "read_lifecycle_decision",
            lambda: pytest.fail("an explicit URL has no local startup lease"),
        )

        assert spawning.wait_for_daemon(HOST, PORT, timeout_sec=1.0, explicit_url=True)

    def test_a_child_with_peer_outcome_waits_for_the_peer_daemon(
        self, home, monkeypatch, no_sleep,
    ):
        from daecore import lifecycle_gate

        process = mock.Mock(spec=subprocess.Popen)
        process.poll.return_value = 0
        process.outcome = lambda: 'peer-startup'
        bound = iter([False, False, False])
        monkeypatch.setattr(identity, "tcp_alive", lambda *_a, **_k: next(bound, True))
        monkeypatch.setattr(trust, "daemon_trusted", lambda *_a, **_k: True)
        monkeypatch.setattr(
            lifecycle_gate, "read_lifecycle_decision",
            lambda: lifecycle_gate.MaintenanceDecision(active=False, mode=None),
        )

        assert spawning.wait_for_daemon(
            HOST, PORT, timeout_sec=10.0, spawned_process=process,
        ) is True

    def test_a_spawned_child_that_exits_stops_the_wait(self, home, monkeypatch):
        process = mock.Mock(spec=subprocess.Popen)
        process.poll.return_value = 9
        monkeypatch.setattr(identity, "tcp_alive", lambda *_a, **_k: False)
        monkeypatch.setattr(time, "monotonic", mock.Mock(side_effect=[0.0, 0.0, 11.0]))
        sleep = mock.Mock()
        monkeypatch.setattr(time, "sleep", sleep)

        assert spawning.wait_for_daemon(HOST, PORT, timeout_sec=10.0, spawned_process=process) is False
        sleep.assert_not_called()

    @pytest.mark.parametrize('outcome', ['failed', 'maintenance', 'disabled', 'uninstalled'])
    def test_typed_refusal_fails_fast_even_with_zero_exit(self, home, monkeypatch, outcome):
        process = mock.Mock(spec=subprocess.Popen)
        process.poll.return_value = 0
        process.outcome = lambda: outcome
        monkeypatch.setattr(identity, 'tcp_alive', lambda *_a, **_k: False)
        monkeypatch.setattr(time, 'sleep', lambda _s: pytest.fail('terminal outcome waited'))

        assert not spawning.wait_for_daemon(HOST, PORT, timeout_sec=10, spawned_process=process)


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
        monkeypatch.setattr(identity, "tcp_alive", lambda *_a, **_k: next(tcp))
        monkeypatch.setattr(spawning, "spawn_detached", lambda h, p, **_k: spawn_calls.append((h, p)))
        monkeypatch.setattr(spawning, "wait_for_daemon", lambda *_a, **_k: next(waits))
        return spawning.spawn_and_wait(HOST, PORT, False), spawn_calls

    def test_first_attempt_succeeds_without_retry(self, monkeypatch):
        result, spawn_calls = self._run(monkeypatch, tcp_alive_values=[False], wait_results=[True])

        assert result is True
        assert len(spawn_calls) == 1

    def test_a_start_with_nothing_published_takes_the_short_wait(self, monkeypatch):
        probe = mock.Mock(return_value=False)
        monkeypatch.setattr(identity, 'tcp_alive', probe)
        monkeypatch.setattr(spawning, 'spawn_detached', lambda *_a, **_k: None)
        monkeypatch.setattr(spawning, 'wait_for_daemon', lambda *_a, **_k: True)

        assert spawning.spawn_and_wait(HOST, PORT, False) is True
        probe.assert_called_once_with(HOST, PORT, timeout=identity.UNPUBLISHED_PROBE_SEC)

    @pytest.mark.parametrize('caller_deadline', [False, True])
    def test_graceful_recovery_preserves_the_default_startup_allowance(self, monkeypatch, caller_deadline):
        monkeypatch.setenv('DAECORE_LAUNCHER_SPAWN_BUDGET_SEC', '30')
        clock = [100.0]
        listening = [True]
        monkeypatch.setattr(time, 'monotonic', lambda: clock[0])
        monkeypatch.setattr(identity, 'tcp_alive', lambda *_a, **_k: listening[0])
        monkeypatch.setattr(trust, 'daemon_trusted', lambda *_a, **_k: False)

        def recover(*_a):
            clock[0] += 35.0
            listening[0] = False
            return True

        monkeypatch.setattr(replacement, 'recover_untrusted_daemon', recover)
        spawn = mock.Mock(return_value=None)
        wait = mock.Mock(return_value=True)
        monkeypatch.setattr(spawning, 'spawn_detached', spawn)
        monkeypatch.setattr(spawning, 'wait_for_daemon', wait)

        assert spawning.spawn_and_wait(
            HOST, PORT, False, recover_untrusted=True,
            budget_sec=10 if caller_deadline else None,
        ) is (not caller_deadline)
        assert spawn.call_count == wait.call_count == (0 if caller_deadline else 1)
        if not caller_deadline:
            assert wait.call_args.kwargs['timeout_sec'] == 30.0

    @pytest.mark.parametrize('install_transaction_id', [None, 'approved-install'])
    def test_refused_runtime_is_rendered_once_without_wait_or_retry(
        self, home, monkeypatch, capsys, install_transaction_id,
    ):
        _point_at(home, home / 'runtime/daecore-missing')
        monkeypatch.setattr(identity, 'tcp_alive', lambda *_a, **_k: False)
        monkeypatch.setattr('daecore.daemon.spawn_guard.daemon_spawn_refusal', lambda **_k: None)
        monkeypatch.setattr(subprocess, 'Popen', lambda *_a, **_k: pytest.fail('refused runtime spawned'))
        monkeypatch.setattr(spawning, 'wait_for_daemon', lambda *_a, **_k: pytest.fail('refusal waited'))
        select = mock.Mock(wraps=runtime_selection.select_runtime)
        monkeypatch.setattr(runtime_selection, 'select_runtime', select)

        assert spawning.spawn_and_wait(
            HOST, PORT, False, install_transaction_id=install_transaction_id,
        ) is False

        select.assert_called_once_with(home)
        output = capsys.readouterr()
        assert output.out == ''
        assert output.err.count('No intact managed runtime') == 1
        assert '`daecore update`' in output.err
        assert 'timed out' not in output.err

    @pytest.mark.parametrize('already_listening', [False, True])
    def test_readiness_poll_owns_transient_probe_recovery(self, monkeypatch, already_listening):
        # Exercise the real wait: the first ownership/health probe is not yet
        # ready, then it succeeds. A separate post-wait probe could fail again
        # and must not replace the result of that bounded readiness decision.
        probes = mock.Mock(side_effect=[False, True, False])
        spawn = mock.Mock(return_value=None)
        listening = iter([already_listening])
        monkeypatch.setattr(identity, "tcp_alive", lambda *_a, **_k: next(listening, True))
        monkeypatch.setattr(spawning, "spawn_detached", spawn)
        monkeypatch.setattr(trust, "daemon_trusted", probes)

        assert spawning.spawn_and_wait(HOST, PORT, False)
        assert probes.call_count == 2
        assert spawn.call_count == (0 if already_listening else 1)

    def test_three_doubling_wait_intervals_then_give_up_without_respawning(self, monkeypatch):
        # A slow or unobservable child remains the sole accepted start.
        recorded, spawn_calls = [], []
        monkeypatch.setenv("DAECORE_SPAWN_TIMEOUT", "2")
        monkeypatch.setattr(identity, "tcp_alive", lambda *_a, **_k: False)
        monkeypatch.setattr(spawning, "spawn_detached", lambda h, p, **kwargs: spawn_calls.append(kwargs))
        monkeypatch.setattr(
            spawning, "wait_for_daemon",
            lambda host, port, timeout_sec, **_k: recorded.append(timeout_sec) or False,
        )

        assert spawning.spawn_and_wait(HOST, PORT, False) is False
        assert recorded == pytest.approx([2.0, 4.0, 8.0])
        [started] = spawn_calls
        # The record of the start names the whole time, in case this process dies first.
        assert started['ready_within_sec'] == pytest.approx(14.0)

    @pytest.mark.parametrize(('raw', 'seconds'), [('1.5', 1.5), ('soon', 60.0), ('nan', 60.0)])
    def test_the_spawn_timeout_reads_as_the_relay_reads_it(self, monkeypatch, raw, seconds):
        # A fraction counts; anything but a finite number means the 60 s default.
        recorded = []
        monkeypatch.setenv("DAECORE_SPAWN_TIMEOUT", raw)
        monkeypatch.setattr(identity, "tcp_alive", lambda *_a, **_k: False)
        monkeypatch.setattr(spawning, "spawn_detached", lambda *_a, **_k: None)
        monkeypatch.setattr(
            spawning, "wait_for_daemon",
            lambda host, port, timeout_sec, **_k: recorded.append(timeout_sec) or True,
        )

        assert spawning.spawn_and_wait(HOST, PORT, False) is True
        assert recorded == pytest.approx([seconds])
        assert spawning.peer_spawn_wait_timeout() == pytest.approx(seconds)

    def test_an_exited_spawn_is_not_retried_as_a_slow_start(self, monkeypatch):
        process = mock.Mock(spec=subprocess.Popen)
        process.poll.return_value = 9
        monkeypatch.setenv("DAECORE_SPAWN_TIMEOUT", "10")
        monkeypatch.setattr(identity, "tcp_alive", lambda *_a, **_k: False)
        spawn = mock.Mock(return_value=process)
        wait = mock.Mock(return_value=False)
        monkeypatch.setattr(spawning, "spawn_detached", spawn)
        monkeypatch.setattr(spawning, "wait_for_daemon", wait)

        assert spawning.spawn_and_wait(HOST, PORT, False) is False
        spawn.assert_called_once()
        assert spawn.call_args.args == (HOST, PORT)
        wait.assert_called_once()

    def test_a_peer_outcome_keeps_waiting_without_another_spawn(self, monkeypatch, capsys):
        process = mock.Mock(spec=subprocess.Popen)
        process.poll.return_value = 0
        process.outcome = lambda: "peer-startup"
        monkeypatch.setenv("DAECORE_SPAWN_TIMEOUT", "10")
        bound = iter([False, True])
        monkeypatch.setattr(identity, "tcp_alive", lambda *_a, **_k: next(bound))
        spawn = mock.Mock(return_value=process)
        wait = mock.Mock(side_effect=[False, True])
        monkeypatch.setattr(spawning, "spawn_detached", spawn)
        monkeypatch.setattr(spawning, "wait_for_daemon", wait)

        assert spawning.spawn_and_wait(HOST, PORT, False) is True
        spawn.assert_called_once()
        assert spawn.call_args.args == (HOST, PORT)
        assert "exited during startup" not in capsys.readouterr().err

    def test_a_pid_monitor_from_the_windows_broker_waits_for_readiness(self, monkeypatch):
        class PidMonitor:
            pid = 41

            @staticmethod
            def poll():
                return None

        process = PidMonitor()
        monkeypatch.setenv("DAECORE_SPAWN_TIMEOUT", "10")
        monkeypatch.setattr(identity, "tcp_alive", lambda *_a, **_k: False)
        monkeypatch.setattr(spawning, "spawn_detached", lambda *_a, **_k: process)
        wait = mock.Mock(return_value=True)
        monkeypatch.setattr(spawning, "wait_for_daemon", wait)

        assert spawning.spawn_and_wait(HOST, PORT, False) is True
        assert wait.call_args.kwargs["spawned_process"] is process

    def test_an_existing_daemon_skips_the_spawn(self, monkeypatch):
        result, spawn_calls = self._run(monkeypatch, tcp_alive_values=[True], wait_results=[True])

        assert result is True
        assert spawn_calls == []

    def test_the_per_attempt_ceiling_caps_large_base_timeouts(self, monkeypatch):
        recorded = []
        monkeypatch.setenv("DAECORE_SPAWN_TIMEOUT", "200")
        monkeypatch.setattr(identity, "tcp_alive", lambda *_a, **_k: False)
        monkeypatch.setattr(spawning, "spawn_detached", lambda h, p, **_k: None)
        monkeypatch.setattr(
            spawning, "wait_for_daemon",
            lambda host, port, timeout_sec, **_k: recorded.append(timeout_sec) or False,
        )

        spawning.spawn_and_wait(HOST, PORT, False)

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
        monkeypatch.setattr(identity, "tcp_alive", lambda *_a, **_k: False)
        monkeypatch.setattr(spawning, "spawn_detached", lambda *_a, **_k: None)
        monkeypatch.setattr(
            spawning, "wait_for_daemon",
            lambda _host, _port, timeout_sec, **_k: wait_timeouts.append(timeout_sec) or False,
        )

        assert spawning.spawn_and_wait(HOST, PORT, False) is False
        assert wait_timeouts
        assert all(timeout <= 3.0 for timeout in wait_timeouts)

    def test_waits_when_a_peer_startup_owns_the_lifecycle_lease(self, monkeypatch):
        from daecore.lifecycle_gate import LifecycleMode, MaintenanceDecision

        monkeypatch.setenv("DAECORE_SPAWN_TIMEOUT", "1")
        monkeypatch.setenv("DAECORE_LAUNCHER_SPAWN_BUDGET_SEC", "10")
        calls = []
        spawn_results = iter([
            MaintenanceDecision(
                active=True, mode=LifecycleMode.STARTUP, operation="serve",
                retryable=True, reason="peer daemon startup is in progress",
                owner_pid=1234, owner_start_identity='verified-start',
            ),
        ])
        wait_results = iter([True])
        monkeypatch.setattr(identity, "tcp_alive", lambda *_a, **_k: False)
        monkeypatch.setattr(
            spawning, "spawn_detached", lambda *_a, **_k: calls.append("spawn") or next(spawn_results),
        )
        monkeypatch.setattr(
            spawning, "wait_for_daemon", lambda *_a, **_k: calls.append("wait") or next(wait_results),
        )

        assert spawning.spawn_and_wait(HOST, PORT, False)
        assert calls == ["spawn", "wait"]


@contextlib.contextmanager
def _fake_lock(held: bool):
    yield held


class DemandStartTests:
    @pytest.fixture(autouse=True)
    def _endpoint(self, home, monkeypatch):
        monkeypatch.setattr(trust, "resolve_endpoint", lambda: ENDPOINT)

    def test_delegates_election_and_recovery_with_the_remaining_budget(self, monkeypatch):
        trusted = iter((False, False))
        spawned: list[float] = []
        monkeypatch.setattr(trust, "daemon_trusted", lambda *_a, **_k: next(trusted))
        monkeypatch.setattr(spawning, "spawn_lock", lambda **_k: pytest.fail('caller took the coordinator lock'))
        monkeypatch.setattr(identity, "tcp_alive", lambda *_a, **_k: False)
        def coordinator(*_a, **kwargs):
            assert kwargs['recover_untrusted'] is True
            spawned.append(kwargs['budget_sec'])
            return True

        monkeypatch.setattr(
            spawning, "spawn_and_wait", coordinator,
        )

        endpoint = retrieval_client.ensure_daemon_for_demand(budget_sec=10)

        assert endpoint == ENDPOINT
        assert len(spawned) == 1 and 0 < spawned[0] <= 10

    def test_waits_for_the_peer_when_the_spawn_lock_is_owned(self, monkeypatch):
        monkeypatch.setattr(trust, "daemon_trusted", lambda *_a, **_k: False)
        monkeypatch.setattr(spawning, "spawn_lock", lambda **_k: _fake_lock(False))
        monkeypatch.setattr(spawning, "peer_spawn_wait_timeout", lambda: 30.0)
        monkeypatch.setattr(spawning, "wait_for_daemon", lambda *_a, **_k: True)
        monkeypatch.setattr(spawning, "spawn_detached", lambda *_a, **_k: pytest.fail('the peer owns spawning'))

        assert retrieval_client.ensure_daemon_for_demand(budget_sec=10)[-1] is False

    def test_never_spawns_for_an_explicit_remote_endpoint(self, monkeypatch):
        monkeypatch.setattr(
            trust, "resolve_endpoint", lambda: ("https://example.test/mcp", "example.test", 443, True),
        )
        monkeypatch.setattr(trust, "daemon_trusted", lambda *_a, **_k: False)
        monkeypatch.setattr(
            spawning, "spawn_lock",
            lambda **_k: (_ for _ in ()).throw(
                AssertionError("an explicit endpoint cannot authorize local spawn"),
            ),
        )

        with pytest.raises(RuntimeError, match="explicit Daecore endpoint"):
            retrieval_client.ensure_daemon_for_demand(budget_sec=10)
