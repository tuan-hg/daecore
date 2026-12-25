"""Verify cmd_serve wires daemon.lock acquisition into the serve lifecycle.

Without acquisition, runtime.health() reads the missing lock and
classifies every live daemon as ORPHAN — the state machine is wired
through `runtime.health()` to `read_lock_owner`, so the lock IS the
contention primitive, not just diagnostic surface.
"""
from __future__ import annotations

import contextlib
import json
import threading
import types
from argparse import Namespace
from pathlib import Path

import pytest

import daecore.cli.commands.serve as serve_command
import daecore.config as configuration
import daecore.daemon_process.serve as daemon_serve
import daecore.daemon_process.services as daemon_services
import daecore.daemon_process.watch as daemon_watch
import daecore.security.key_material as key_material
import daecore.storage.database as database
from tests._helpers.relay_install import bundled_runtime, publish_bundled
from tests._helpers.runtime_targets import make_runtime_target


def _make_args(tmp_path: Path) -> Namespace:
    return Namespace(
        host='127.0.0.1',
        port=0,  # OS-picked free port → bind probe always succeeds
        pidfile=str(tmp_path / 'daemon.pid'),
        allow_remote=False,
    )


def _neutralise_cmd_serve_side_effects(monkeypatch, srv_mod):
    """Patch out singleton check, heartbeat, and run_http."""
    monkeypatch.setattr(daemon_serve, '_check_singleton', lambda *_a, **_k: None)
    monkeypatch.setattr(daemon_watch, 'start_heartbeat', lambda *_a, **_k: None)
    # The assurance monitor is a daemon thread that outlives cmd_serve's return
    # when run_http is stubbed, so it would keep touching this test's stale home.
    # Leaked threads then fire inside LATER tests' mock windows — the
    # test_server_guards Path.replace flake in full-suite order. Never start it.
    monkeypatch.setattr(daemon_services, 'start_assurance_monitor', lambda *_a, **_k: None)
    monkeypatch.setattr(srv_mod, 'run_http', lambda host, port, *, listener_failed, certificate, private_key: None)


class CmdServeLockWiringTests:

    @pytest.mark.parametrize('failure', ['watcher', 'publisher'])
    def test_startup_failure_stops_workers_it_already_started(self, tmp_path, monkeypatch, failure):
        from daecore.daemon_process import serve
        from daecore.server import transport

        monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
        monkeypatch.setattr(serve, '_check_singleton', lambda *_: None)
        monkeypatch.setattr(transport, 'run_http', lambda **_: pytest.fail('startup failed'))
        stops = []
        workers = []
        real_thread = threading.Thread
        real_heartbeat = daemon_watch.start_heartbeat

        def heartbeat(path, *, stop_event):
            stops.append(stop_event)
            return real_heartbeat(path, stop_event=stop_event)

        def thread(*args, **kwargs):
            name = kwargs.get('name')
            failed_name = (
                'daecore-lifecycle-watcher' if failure == 'watcher'
                else 'daecore-pidfile-writer'
            )
            if name == failed_name:
                raise RuntimeError(f'{failure} unavailable')
            worker = real_thread(*args, **kwargs)
            if name in {'daecore-heartbeat', 'daecore-lifecycle-watcher'}:
                workers.append(worker)
            return worker

        monkeypatch.setattr(daemon_watch, 'start_heartbeat', heartbeat)
        monkeypatch.setattr(threading, 'Thread', thread)
        try:
            with pytest.raises(RuntimeError, match=f'{failure} unavailable'):
                serve_command.cmd_serve(_make_args(tmp_path))
            assert len(workers) == (1 if failure == 'watcher' else 2)
            assert len(stops) == 1 and stops[0].is_set()
            for worker in workers:
                worker.join(timeout=2)
                assert not worker.is_alive()
        finally:
            from daecore.server.lifecycle import close_serving

            for stop in stops:
                stop.set()
            close_serving()
            for worker in workers:
                worker.join(timeout=2)

    def test_cmd_serve_fails_closed_when_authority_cannot_load(
        self, monkeypatch, tmp_path, capsys,
    ):
        monkeypatch.setenv('DAECORE_HOME', str(tmp_path))

        from daecore import exit_codes
        from daecore.inference.model import assets
        from daecore.server import transport as srv_mod

        model_posture = []
        monkeypatch.setattr(assets, 'enforce_read_only_model_opens',
                            lambda: model_posture.append('read-only'))

        def invalid_config():
            raise ValueError('invalid configuration authority')

        monkeypatch.setattr(configuration, 'resolve_daemon_authority', invalid_config)
        monkeypatch.setattr(
            key_material,
            'bootstrap_master',
            lambda _config: pytest.fail('startup must stop before key access'),
        )
        _neutralise_cmd_serve_side_effects(monkeypatch, srv_mod)

        rc = serve_command.cmd_serve(_make_args(tmp_path))

        assert rc == exit_codes.FAILED
        assert model_posture == ['read-only']
        rendered = capsys.readouterr().err
        assert '✗ could not load the configuration authority' in rendered
        assert 'falling back' not in rendered

    def test_cmd_serve_refuses_an_unapplied_hard_configuration(
        self, monkeypatch, tmp_path, capsys,
    ):
        monkeypatch.setenv('DAECORE_HOME', str(tmp_path))

        from daecore import exit_codes
        from daecore.config import load_authority_document, write_runtime_config_stamp
        from daecore.server import transport as srv_mod
        from daecore.workspace.registry import WorkspaceEntry
        from tests._authority_fixtures import write_authority
        from tests._helpers.workspace_registry import register_workspace

        root = tmp_path / 'repo'
        root.mkdir()
        register_workspace(WorkspaceEntry(
            workspace_id='ws-a', display_name='a', root_path=str(root),
        ))
        write_authority(tmp_path, workspace_ids=('ws-a',))
        assert write_runtime_config_stamp(load_authority_document())
        stamp_path = tmp_path / 'runtime-config-stamp.json'
        # The daemon last accepted another geometry, as before an update
        # that changed a model.
        stamp = json.loads(stamp_path.read_text(encoding='utf-8'))
        stamp['geometry_hash'] = 'f' * 64
        stamp_path.write_text(json.dumps(stamp), encoding='utf-8')
        accepted = stamp_path.read_bytes()
        from daecore.security.key_material import MasterKey, ProviderId

        monkeypatch.setattr(
            key_material,
            'bootstrap_master',
            lambda **_kwargs: MasterKey(b'k' * 32, ProviderId.OS_KEYCHAIN),
        )
        _neutralise_cmd_serve_side_effects(monkeypatch, srv_mod)

        rc = serve_command.cmd_serve(_make_args(tmp_path))

        assert rc == exit_codes.FAILED
        rendered = capsys.readouterr().err
        assert 'daecore refresh' in rendered
        assert stamp_path.read_bytes() == accepted

    def test_cmd_serve_acquires_daemon_lock(self, monkeypatch, tmp_path, capsys):
        """cmd_serve must call acquire_exclusive on $DAECORE_HOME/daemon.lock."""
        monkeypatch.setenv('DAECORE_HOME', str(tmp_path))

        from daecore import daemon_lock as _lock_mod
        from daecore.server import transport as srv_mod

        acquired_paths: list[Path] = []

        @contextlib.contextmanager
        def tracking_acquire(p):
            acquired_paths.append(p)
            yield None

        monkeypatch.setattr(_lock_mod, 'acquire_exclusive', tracking_acquire)
        _neutralise_cmd_serve_side_effects(monkeypatch, srv_mod)

        rc = serve_command.cmd_serve(_make_args(tmp_path))

        assert rc is None, f"expected normal exit, got rc={rc}"
        assert len(acquired_paths) == 1, (
            f"expected exactly one acquire_exclusive call, got {len(acquired_paths)}"
        )
        assert acquired_paths[0] == tmp_path / 'daemon.lock'
        assert (tmp_path / 'runtime-config-stamp.json').is_file()
        rendered = capsys.readouterr().err
        assert '· starting Daecore daemon' in rendered
        assert 'complete' not in rendered.lower()
        assert '0.0s' not in rendered

    def test_cmd_serve_exits_zero_on_lock_held(self, monkeypatch, tmp_path):
        """Concurrent second-daemon start must exit cleanly on LockHeldError."""
        monkeypatch.setenv('DAECORE_HOME', str(tmp_path))

        from daecore import daemon_lock as _lock_mod
        from daecore.server import transport as srv_mod

        @contextlib.contextmanager
        def held_acquire(p):
            raise _lock_mod.LockHeldError("test: lock already held")
            yield  # pragma: no cover

        monkeypatch.setattr(_lock_mod, 'acquire_exclusive', held_acquire)
        _neutralise_cmd_serve_side_effects(monkeypatch, srv_mod)

        rc = serve_command.cmd_serve(_make_args(tmp_path))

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

        from daecore.server import transport as srv_mod

        config = types.SimpleNamespace(
            memory_root=tmp_path / 'memory',
            daemon=types.SimpleNamespace(keep_running=False),
            resources=configuration.ResourcesConfig(),
        )
        monkeypatch.setattr(
            configuration, 'resolve_daemon_authority', lambda: (config, None),
        )
        guarded: list[Path] = []

        def guard(candidate, *, ack_present=False):
            guarded.append(candidate)
            raise database.StoreFsUnsafeError(
                'rule=drive-remote; injected unsafe installation home'
            )

        monkeypatch.setattr(database, 'ensure_active_store_fs', guard)
        monkeypatch.setattr(database, 'read_virtualization_ack', lambda: None)
        monkeypatch.setattr(
            key_material,
            'bootstrap_master',
            lambda _config: pytest.fail('key bootstrap must run after filesystem guards'),
        )
        _neutralise_cmd_serve_side_effects(monkeypatch, srv_mod)

        with pytest.raises(SystemExit) as exc_info:
            serve_command.cmd_serve(_make_args(tmp_path))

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
        from daecore.daemon import drain
        from daecore.server import transport as srv_mod

        monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
        _neutralise_cmd_serve_side_effects(monkeypatch, srv_mod)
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

        def lose_listener(host, port, *, listener_failed, certificate, private_key):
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

        assert serve_command.cmd_serve(_make_args(tmp_path)) is None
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
        from daecore.relay_support.spawn_broker import relay_artifact_path

        publish_bundled(bundled_runtime(fake_target, helper=relay_artifact_path().read_bytes()))
        (tmp_path / 'runtime' / 'current').write_text(str(fake_target) + '\n')

        from daecore.daemon import runtime
        from daecore.server import transport as srv_mod

        in_lock_window = threading.Event()
        release_signal = threading.Event()

        def blocking_run_http(host, port, *, listener_failed, certificate, private_key):
            assert isinstance(listener_failed, threading.Event)
            in_lock_window.set()
            # Main thread releases this once it has observed state.
            release_signal.wait(timeout=5.0)

        monkeypatch.setattr(daemon_serve, '_check_singleton', lambda *_a, **_k: None)
        monkeypatch.setattr(daemon_watch, 'start_heartbeat', lambda *_a, **_k: None)
        # See _neutralise_cmd_serve_side_effects: the assurance monitor thread
        # must never start, or it leaks past this test into later mock windows.
        monkeypatch.setattr(daemon_services, 'start_assurance_monitor', lambda *_a, **_k: None)
        monkeypatch.setattr(srv_mod, 'run_http', blocking_run_http)
        # IMPORTANT: do NOT monkeypatch acquire_exclusive — the real OS-level
        # lock is what runtime.health() probes. A regression that wraps with
        # `contextlib.nullcontext()` would fail this test.

        result_box: list = []

        def runner():
            result_box.append(serve_command.cmd_serve(_make_args(tmp_path)))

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

        from daecore.daemon_lock import acquire_exclusive
        from daecore.paths import home
        from daecore.server import transport as srv_mod

        _neutralise_cmd_serve_side_effects(monkeypatch, srv_mod)
        # Force the non-localhost SystemExit branch by passing a non-loopback host.
        args = Namespace(
            host='0.0.0.0',
            port=0,
            pidfile=str(tmp_path / 'daemon.pid'),
            allow_remote=False,
        )

        with pytest.raises(SystemExit) as exc:
            serve_command.cmd_serve(args)
        assert exc.value.code == 2

        # Lock must be released — re-acquire immediately in the same process.
        with acquire_exclusive(home() / 'daemon.lock'):
            pass


def test_the_boot_log_keeps_status_marks_without_utf8(monkeypatch, tmp_path):
    import io
    import sys

    from daecore.inference.model import assets
    from daecore.server import transport as srv_mod

    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    monkeypatch.setattr(assets, 'enforce_read_only_model_opens', lambda: None)

    def invalid_config():
        raise ValueError('invalid configuration authority')

    monkeypatch.setattr(configuration, 'resolve_daemon_authority', invalid_config)
    _neutralise_cmd_serve_side_effects(monkeypatch, srv_mod)
    # The daemon's boot log is its stderr, which is rarely UTF-8 on Windows.
    log = io.TextIOWrapper(io.BytesIO(), encoding='cp1252', errors='backslashreplace')
    monkeypatch.setattr(sys, 'stderr', log)

    serve_command.cmd_serve(_make_args(tmp_path))

    log.flush()
    assert 'x could not load the configuration authority: ' in log.buffer.getvalue().decode('cp1252')

@pytest.mark.parametrize('transport_fails', [False, True])
def test_configuration_remains_pinned_until_the_daemon_lock_is_released(tmp_path, monkeypatch, transport_fails):
    """A normal exit and a transport failure both retain authority through unlock."""
    from daecore import daemon_lock
    from daecore.server import transport

    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    _neutralise_cmd_serve_side_effects(monkeypatch, transport)
    from daecore import decoder_activation
    from daecore.decoder_installation import Installation

    def before_ready(*args, **kwargs):
        pytest.fail('reader repair ran before the transport')
    monkeypatch.setattr(decoder_activation, 'activate_selected', before_ready)
    monkeypatch.setattr(Installation, 'select', before_ready)
    real_thread = threading.Thread
    monkeypatch.setattr(threading, 'Thread', lambda *args, **kwargs: (
        types.SimpleNamespace(start=lambda: None)
        if kwargs.get('name') in {'daecore-pidfile-writer', 'daecore-lifecycle-watcher'}
        else real_thread(*args, **kwargs)
    ))
    events = []
    real_pin = configuration.pin_daemon_config
    real_lock = daemon_lock.acquire_exclusive

    def pin(config):
        real_pin(config)
        events.append('unpin' if config is None else 'pin')

    @contextlib.contextmanager
    def locked(path):
        try:
            with real_lock(path):
                events.append('lock')
                yield
        finally:
            events.append('unlock')

    def run_http(**kwargs):
        events.append('transport')
        if transport_fails:
            raise RuntimeError('transport failed after admission')

    monkeypatch.setattr(configuration, 'pin_daemon_config', pin)
    monkeypatch.setattr(daemon_lock, 'acquire_exclusive', locked)
    monkeypatch.setattr(transport, 'run_http', run_http)
    expectation = pytest.raises(RuntimeError, match='transport failed') if transport_fails else contextlib.nullcontext()
    with expectation:
        serve_command.cmd_serve(_make_args(tmp_path))

    assert events == ['lock', 'pin', 'transport', 'unlock', 'unpin']
    with real_lock(tmp_path / 'daemon.lock'):
        pass


def test_lifecycle_observation_retries_failure_but_retains_a_disabled_result(tmp_path, monkeypatch):
    """Failed construction retries; a successful no-observer result stays settled."""
    from daecore.server import config_observer, transport
    from daecore.server.watch.service import WatcherService

    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    _neutralise_cmd_serve_side_effects(monkeypatch, transport)
    observed_four_ticks = threading.Event()
    factory_calls = []
    ticks = []
    workers = []
    real_thread = threading.Thread

    def thread(*args, **kwargs):
        if kwargs.get('name') == 'daecore-pidfile-writer':
            return types.SimpleNamespace(start=lambda: None)
        worker = real_thread(*args, **kwargs)
        if kwargs.get('name') == 'daecore-lifecycle-watcher':
            workers.append(worker)
        return worker

    def construct(**kwargs):
        factory_calls.append(kwargs['serving'])
        if len(factory_calls) == 1:
            raise RuntimeError('temporary observation setup failure')
        return None

    def reconcile(self, *, on_available):
        ticks.append(on_available)
        if len(ticks) >= 4:
            observed_four_ticks.set()

    def run_http(**kwargs):
        assert observed_four_ticks.wait(8), 'lifecycle polling did not recover'

    monkeypatch.setattr(threading, 'Thread', thread)
    monkeypatch.setattr(config_observer, 'start_config_observer', construct)
    monkeypatch.setattr(WatcherService, 'reconcile_corpus', reconcile)
    monkeypatch.setattr(WatcherService, 'reconcile_native_coverage', lambda self: None)
    monkeypatch.setattr(transport, 'run_http', run_http)
    try:
        serve_command.cmd_serve(_make_args(tmp_path))
    finally:
        for worker in workers:
            worker.join(timeout=2)
            assert not worker.is_alive()

    assert len(factory_calls) == 2
    assert factory_calls[0] is factory_calls[1]
    assert ticks == [None] * len(ticks)
