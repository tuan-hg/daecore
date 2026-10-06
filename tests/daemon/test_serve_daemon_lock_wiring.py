"""Verify cmd_serve wires daemon.lock acquisition into the serve lifecycle.

Without acquisition, runtime.health() reads the missing lock and
classifies every live daemon as ORPHAN — the state machine is wired
through `runtime.health()` to `read_lock_owner`, so the lock IS the
contention primitive, not just diagnostic surface.
"""
from __future__ import annotations

import contextlib
import threading
import types
from argparse import Namespace
from pathlib import Path

import pytest

from tests._helpers.runtime_targets import make_runtime_target


def _make_args(tmp_path: Path) -> Namespace:
    return Namespace(
        host='127.0.0.1',
        port=0,  # OS-picked free port → bind probe always succeeds
        pidfile=str(tmp_path / 'daemon.pid'),
        allow_remote=False,
    )


def _neutralise_cmd_serve_side_effects(monkeypatch, cli_daemon, srv_mod):
    """Patch out singleton check, heartbeat, and run_http."""
    monkeypatch.setattr(cli_daemon, '_check_singleton', lambda *_a, **_k: None)
    monkeypatch.setattr(cli_daemon, '_start_heartbeat', lambda *_a, **_k: None)
    # The assurance monitor is a daemon thread that outlives cmd_serve's return
    # when run_http is stubbed, so it would keep touching this test's stale home.
    # Leaked threads then fire inside LATER tests' mock windows — the
    # test_server_guards Path.replace flake in full-suite order. Never start it.
    monkeypatch.setattr(cli_daemon, '_start_assurance_monitor_loop', lambda *_a, **_k: None)
    monkeypatch.setattr(srv_mod, 'run_http', lambda host, port, *, listener_failed: None)


class CmdServeLockWiringTests:

    def test_cmd_serve_fails_closed_when_authority_cannot_load(
        self, monkeypatch, tmp_path, capsys,
    ):
        monkeypatch.setenv('DAECORE_HOME', str(tmp_path))

        from daecore.cli import daemon_commands as cli_daemon
        from daecore.cli import exit_codes
        from daecore.inference.model import assets
        from daecore.server import transport as srv_mod

        model_posture = []
        monkeypatch.setattr(assets, 'enforce_read_only_model_home',
                            lambda: model_posture.append('read-only'))

        def invalid_config():
            raise ValueError('invalid configuration authority')

        monkeypatch.setattr(cli_daemon, '_load_daemon_boot_state', invalid_config)
        monkeypatch.setattr(
            cli_daemon,
            'bootstrap_master',
            lambda _config: pytest.fail('startup must stop before key access'),
        )
        _neutralise_cmd_serve_side_effects(monkeypatch, cli_daemon, srv_mod)

        rc = cli_daemon.cmd_serve(_make_args(tmp_path))

        assert rc == exit_codes.FAILED
        assert model_posture == ['read-only']
        rendered = capsys.readouterr().err
        assert 'configuration authority' in rendered
        assert 'falling back' not in rendered

    def test_cmd_serve_refuses_an_unapplied_hard_configuration(
        self, monkeypatch, tmp_path, capsys,
    ):
        monkeypatch.setenv('DAECORE_HOME', str(tmp_path))

        from daecore.cli import daemon_commands as cli_daemon
        from daecore.cli import exit_codes
        from daecore.config import load_authority_document, write_runtime_config_stamp
        from daecore.server import transport as srv_mod
        from daecore.workspace.registry import WorkspaceEntry, register_workspace
        from tests._authority_fixtures import write_authority

        root = tmp_path / 'repo'
        root.mkdir()
        register_workspace(WorkspaceEntry(
            workspace_id='ws-a', display_name='a', root_path=str(root),
        ))
        write_authority(tmp_path, workspace_ids=('ws-a',))
        assert write_runtime_config_stamp(load_authority_document())
        stamp_path = tmp_path / 'runtime-config-stamp.json'
        accepted = stamp_path.read_bytes()
        write_authority(tmp_path, workspace_ids=('ws-a',),
                        top_level="[index]\npath = 'relocated/index.db'")
        from daecore.security.key_material import MasterKey, ProviderId

        monkeypatch.setattr(
            cli_daemon,
            'bootstrap_master',
            lambda **_kwargs: MasterKey(b'k' * 32, ProviderId.OS_KEYCHAIN),
        )
        _neutralise_cmd_serve_side_effects(monkeypatch, cli_daemon, srv_mod)

        rc = cli_daemon.cmd_serve(_make_args(tmp_path))

        assert rc == exit_codes.FAILED
        rendered = capsys.readouterr().err
        assert 'daecore refresh' in rendered
        assert stamp_path.read_bytes() == accepted

    def test_cmd_serve_acquires_daemon_lock(self, monkeypatch, tmp_path, capsys):
        """cmd_serve must call acquire_exclusive on $DAECORE_HOME/daemon.lock."""
        monkeypatch.setenv('DAECORE_HOME', str(tmp_path))

        from daecore import daemon_lock as _lock_mod
        from daecore.cli import daemon_commands as cli_daemon
        from daecore.server import transport as srv_mod

        acquired_paths: list[Path] = []

        @contextlib.contextmanager
        def tracking_acquire(p):
            acquired_paths.append(p)
            yield None

        monkeypatch.setattr(_lock_mod, 'acquire_exclusive', tracking_acquire)
        _neutralise_cmd_serve_side_effects(monkeypatch, cli_daemon, srv_mod)

        rc = cli_daemon.cmd_serve(_make_args(tmp_path))

        assert rc is None, f"expected normal exit, got rc={rc}"
        assert len(acquired_paths) == 1, (
            f"expected exactly one acquire_exclusive call, got {len(acquired_paths)}"
        )
        assert acquired_paths[0] == tmp_path / 'daemon.lock'
        assert (tmp_path / 'runtime-config-stamp.json').is_file()
        rendered = capsys.readouterr().err
        assert 'starting Daecore daemon' in rendered
        assert 'complete' not in rendered.lower()
        assert '0.0s' not in rendered

    def test_cmd_serve_exits_zero_on_lock_held(self, monkeypatch, tmp_path):
        """Concurrent second-daemon start must exit cleanly on LockHeldError."""
        monkeypatch.setenv('DAECORE_HOME', str(tmp_path))

        from daecore import daemon_lock as _lock_mod
        from daecore.cli import daemon_commands as cli_daemon
        from daecore.server import transport as srv_mod

        @contextlib.contextmanager
        def held_acquire(p):
            raise _lock_mod.LockHeldError("test: lock already held")
            yield  # pragma: no cover

        monkeypatch.setattr(_lock_mod, 'acquire_exclusive', held_acquire)
        _neutralise_cmd_serve_side_effects(monkeypatch, cli_daemon, srv_mod)

        rc = cli_daemon.cmd_serve(_make_args(tmp_path))

        # Exit code 0 — same singleton-hit semantics as _check_singleton's
        # pidfile-confirmed daemon path, so the launcher's wait-for-pidfile
        # retry resolves against the live daemon instead of treating a brief
        # startup race as a real failure.
        assert rc == 0, f"expected rc=0 on LockHeldError, got rc={rc}"

    def test_cmd_serve_refuses_unsafe_installation_home_before_key_bootstrap(
        self,
        monkeypatch,
        tmp_path,
        capsys,
    ):
        """The installation home is guarded before stores can open."""
        monkeypatch.setenv('DAECORE_HOME', str(tmp_path))

        from daecore.cli import daemon_commands as cli_daemon
        from daecore.server import transport as srv_mod
        from daecore.storage import database

        config = types.SimpleNamespace(memory_root=tmp_path / 'memory', daemon=types.SimpleNamespace(keep_running=False))
        monkeypatch.setattr(
            cli_daemon, '_load_daemon_boot_state', lambda: (config, None),
        )
        guarded: list[Path] = []

        def guard(candidate, *, ack_present=False):
            guarded.append(candidate)
            raise database.StoreFsUnsafeError(
                'rule=drive-remote; injected unsafe installation home'
            )

        monkeypatch.setattr(database, 'ensure_active_store_fs', guard)
        monkeypatch.setattr(cli_daemon, 'read_virtualization_ack', lambda: None)
        monkeypatch.setattr(
            cli_daemon,
            'bootstrap_master',
            lambda _config: pytest.fail('key bootstrap must run after filesystem guards'),
        )
        _neutralise_cmd_serve_side_effects(monkeypatch, cli_daemon, srv_mod)

        with pytest.raises(SystemExit) as exc_info:
            cli_daemon.cmd_serve(_make_args(tmp_path))

        assert exc_info.value.code == 2
        assert guarded == [tmp_path]
        assert 'injected unsafe installation home' in capsys.readouterr().err


class LockContractIntegrationTests:
    """Semantic contract test — uses REAL acquire_exclusive, not a tracker.

    A regression that replaces ``acquire_exclusive`` with
    ``contextlib.nullcontext`` would pass the call-tracking tests above
    but FAIL these — ``runtime.health()`` observes the absence of the OS
    lock and reports DOWN where STARTING is required.
    """

    def test_lost_listener_defers_exit_until_an_admitted_request_finishes(self, monkeypatch, tmp_path):
        from daecore.cli import daemon_commands as cli_daemon
        from daecore.daemon import drain
        from daecore.server import transport as srv_mod

        monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
        _neutralise_cmd_serve_side_effects(monkeypatch, cli_daemon, srv_mod)
        controller = drain.DrainController(force_close_timeout_sec=.01)
        monkeypatch.setattr(drain, 'get_controller', lambda: controller)
        deferred, exited = threading.Event(), threading.Event()
        reopen = controller.reopen_after_failed_maintenance
        exit_codes = []

        def defer():
            result = reopen()
            deferred.set()
            return result

        def exit_process(code):
            exit_codes.append(code)
            exited.set()

        def lose_listener(host, port, *, listener_failed):
            assert controller.try_admit_request()
            listener_failed.set()
            try:
                assert deferred.wait(5), 'the failed listener never started draining'
                assert not exited.is_set(), 'shutdown discarded an admitted request'
                assert controller.state is drain.DrainState.ACTIVE
                assert listener_failed.is_set(), 'a deferred drain cleared the failure'
            finally:
                controller.finish_request()
            assert exited.wait(5), 'shutdown did not retry after the request finished'

        monkeypatch.setattr(controller, 'reopen_after_failed_maintenance', defer)
        monkeypatch.setattr('os._exit', exit_process)
        monkeypatch.setattr(srv_mod, 'run_http', lose_listener)

        assert cli_daemon.cmd_serve(_make_args(tmp_path)) is None
        assert exit_codes == [0]
        assert controller.state is drain.DrainState.DRAINED

    def test_runtime_health_reports_starting_during_lock_window(self, monkeypatch, tmp_path):
        """While cmd_serve holds daemon.lock, runtime.health() == STARTING.

        Contract: lock held + no pidfile = STARTING. Pidfile isn't written
        because run_http blocks on a barrier (the pidfile writer's bind
        probe never connects), so STARTING is stable for the full
        observation window.

        The runtime state machine short-circuits to DOWN when
        ``current_target()`` is None and BROKEN for an incomplete target, so
        the test seeds a complete managed runtime before exercising the lock.
        """
        monkeypatch.setenv('DAECORE_HOME', str(tmp_path))

        fake_target = make_runtime_target(tmp_path, 'daecore-test')
        (tmp_path / 'runtime' / 'current').write_text(str(fake_target) + '\n')

        from daecore.cli import daemon_commands as cli_daemon
        from daecore.daemon import runtime
        from daecore.server import transport as srv_mod

        in_lock_window = threading.Event()
        release_signal = threading.Event()

        def blocking_run_http(host, port, *, listener_failed):
            assert isinstance(listener_failed, threading.Event)
            in_lock_window.set()
            # Main thread releases this once it has observed state.
            release_signal.wait(timeout=5.0)

        monkeypatch.setattr(cli_daemon, '_check_singleton', lambda *_a, **_k: None)
        monkeypatch.setattr(cli_daemon, '_start_heartbeat', lambda *_a, **_k: None)
        # See _neutralise_cmd_serve_side_effects: the assurance monitor thread
        # must never start, or it leaks past this test into later mock windows.
        monkeypatch.setattr(cli_daemon, '_start_assurance_monitor_loop', lambda *_a, **_k: None)
        monkeypatch.setattr(srv_mod, 'run_http', blocking_run_http)
        # IMPORTANT: do NOT monkeypatch acquire_exclusive — the real OS-level
        # lock is what runtime.health() probes. A regression that wraps with
        # `contextlib.nullcontext()` would fail this test.

        result_box: list = []

        def runner():
            result_box.append(cli_daemon.cmd_serve(_make_args(tmp_path)))

        t = threading.Thread(target=runner, daemon=True)
        t.start()
        try:
            assert in_lock_window.wait(timeout=10.0), (
                "cmd_serve never reached run_http within 10s"
            )
            health = runtime.health()
            assert health.state == runtime.RuntimeState.STARTING, (
                f"expected STARTING during lock window, got {health.state.value!r} "
                f"(current_target={health.current_target}, pid={health.pid})"
            )
        finally:
            release_signal.set()
            t.join(timeout=5.0)
            assert not t.is_alive(), "serve thread did not exit after release"

        # Lock released on `with` exit → no holder; no pidfile written → DOWN.
        post_health = runtime.health()
        assert post_health.state == runtime.RuntimeState.DOWN, (
            f"expected DOWN after lock release, got {post_health.state.value!r}"
        )

    def test_systemexit_inside_lock_window_still_releases_lock(self, monkeypatch, tmp_path):
        """SystemExit raised inside the lock window must release the lock.

        The original implementation used manual ``__enter__``/``__exit__``;
        SystemExit branches bypassed the explicit release call. After
        restructuring to ``with acquire_exclusive(...)``, every exit path
        (including SystemExit) runs ``__exit__``. This test fires the
        non-localhost SystemExit(2) branch and asserts a second daemon can
        immediately acquire the lock in the same process.
        """
        monkeypatch.setenv('DAECORE_HOME', str(tmp_path))

        from daecore.cli import daemon_commands as cli_daemon
        from daecore.daemon_lock import acquire_exclusive
        from daecore.paths import home
        from daecore.server import transport as srv_mod

        _neutralise_cmd_serve_side_effects(monkeypatch, cli_daemon, srv_mod)
        # Force the non-localhost SystemExit branch by passing a non-loopback host.
        args = Namespace(
            host='0.0.0.0',
            port=0,
            pidfile=str(tmp_path / 'daemon.pid'),
            allow_remote=False,
        )

        with pytest.raises(SystemExit) as exc:
            cli_daemon.cmd_serve(args)
        assert exc.value.code == 2

        # Lock must be released — re-acquire immediately in the same process.
        with acquire_exclusive(home() / 'daemon.lock'):
            pass
