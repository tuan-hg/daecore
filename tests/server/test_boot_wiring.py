"""Transport and watcher startup through owned lifetimes and real SDK boundaries."""
from __future__ import annotations

import asyncio
import json
import os
import socket
import threading
import time
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from watchdog import observers
from watchdog.observers.polling import PollingObserver

from daecore import paths
from daecore.daemon import sync_policy
from daecore.observability.query_log import reindex_log_path
from daecore.retrieval.file_turns import Walked
from daecore.security import posture
from daecore.server import boot as server_boot
from daecore.server import health as server_health
from daecore.server import lifecycle, transport
from daecore.server.watch.corpus_mutation import CorpusMutation
from tests._helpers.boot import boot_stages, isolated_content_plane
from tests._helpers.serving_index import config_for_index


def _run_http(**kwargs):
    return transport.run_http(certificate='fixture certificate', private_key=b'fixture key', **kwargs)


def _mock_http_server(monkeypatch, run):
    import uvicorn

    from daecore.daemon import tls

    monkeypatch.setattr(tls, 'server_config', lambda app, **kwargs: SimpleNamespace(**kwargs))
    class Server:
        def __init__(self, config):
            self.config = config
        async def serve(self, sockets=None):
            await run(host=self.config.host, port=self.config.port)
    monkeypatch.setattr(uvicorn, 'Server', Server)


def _events():
    path = reindex_log_path()
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()] if path.exists() else []


def _event(kind):
    deadline = time.monotonic() + 6
    while time.monotonic() < deadline:
        matches = [item for item in _events() if item['kind'] == kind]
        if matches:
            return matches[-1]
        time.sleep(0.01)
    pytest.fail(f'no {kind} event was published: {_events()}')


def test_serving_times_the_application_build_before_listening(monkeypatch):
    async def run(**_kwargs):
        assert boot_stages() == ['application_build']

    monkeypatch.setattr(server_boot, 'common_boot', lambda **_kwargs: None)
    _mock_http_server(monkeypatch, run)
    try:
        _run_http(listener_failed=threading.Event())
    finally:
        lifecycle.close_serving()
    assert boot_stages() == ['application_build']


@pytest.mark.parametrize('primary_site,drain_fails,close_fails', [
    ('boot', True, False), ('transport', True, True),
    (None, True, False), (None, False, True),
])
def test_shutdown_keeps_the_original_failure_and_reports_cleanup_faults(
    monkeypatch, primary_site, drain_fails, close_fails,
):
    from daecore.daemon.drain import get_controller

    serving = lifecycle.get_context()
    primary = ValueError('original serving failure')
    drain_error = OSError('drain controller unavailable')

    def boot(**_kwargs):
        if primary_site == 'boot':
            raise primary

    async def run(**_kwargs):
        if primary_site == 'transport':
            raise primary

    def drain():
        if drain_fails:
            raise drain_error

    def close(**_kwargs):
        raise OSError('observer cleanup interrupted')

    with monkeypatch.context() as faults:
        faults.setattr(server_boot, 'common_boot', boot)
        _mock_http_server(faults, run)
        faults.setattr(get_controller(), 'request_drain', drain)
        if close_fails:
            faults.setattr(serving.watchers, 'close', close)
        expected = ValueError if primary_site else OSError if drain_fails else ExceptionGroup
        with pytest.raises(expected) as caught:
            _run_http(listener_failed=threading.Event())
        if primary_site:
            assert caught.value is primary
            notes = '\n'.join(primary.__notes__)
            assert 'drain controller unavailable' in notes
            if close_fails:
                assert 'observer cleanup interrupted' in notes
        elif drain_fails:
            assert caught.value is drain_error
    lifecycle.close_serving()


@pytest.mark.parametrize('lifecycle_services,corpus_fails,readiness_fails', [
    (True, False, False), (True, True, False), (True, False, True), (False, False, False),
])
def test_background_services_are_independent_of_readiness_and_each_other(monkeypatch, lifecycle_services, corpus_fails, readiness_fails):
    serving = lifecycle.get_context()
    calls = []
    if readiness_fails:
        serving.readiness.begin(locked_reason='keychain unavailable')

    def corpus():
        calls.append('corpus')
        if corpus_fails:
            raise RuntimeError('observer unavailable')

    def sandboxes(*, wait=False, **_kw):
        if wait:
            calls.append('sandboxes')
        return ()

    def judged(*_args, **_kwargs):
        calls.append('posture')
        return _posture_report()

    monkeypatch.setattr(serving, 'warm', lambda: pytest.fail('housekeeping performed model warm-up'))
    monkeypatch.setattr(serving.watchers, 'start_corpus', corpus)
    monkeypatch.setattr(serving.watchers, 'start_native', lambda: calls.append('native'))
    monkeypatch.setattr(server_health, 'accelerator_info_cached', lambda: calls.append('hardware'))
    monkeypatch.setattr(server_health, 'host_sandboxes_cached', sandboxes)
    monkeypatch.setattr(posture, 'inspect_posture', judged)
    from daecore.daemon import drift_state

    isolated_content_plane(monkeypatch)
    background = []
    monkeypatch.setattr(serving, 'run_background', lambda name, operation: background.append((name, operation)))
    monkeypatch.setattr(serving, 'activate_document_reader', lambda *, daemon: calls.append(('reader', daemon)))
    monkeypatch.setattr(drift_state, 'capture', lambda *_a, **_kw: calls.append('housekeeping'))
    server_boot.common_boot(start_lifecycle_services=lifecycle_services)
    assert calls == []  # Readiness returned while reader repair and measurement were still queued.
    [(name, operation)] = background
    assert name == 'daecore-boot'
    operation()
    assert calls.pop(0) == ('reader', lifecycle_services)
    # Windows posture is judged once host sandboxes are known; serve judges POSIX.
    windows_posture = ['posture'] if os.name == 'nt' else []
    assert calls == (
        ['hardware', 'sandboxes', *windows_posture, 'corpus', 'native', 'housekeeping']
        if lifecycle_services else ['housekeeping']
    )


def test_direct_stdio_boot_pins_settings_before_readiness(tmp_path, monkeypatch):
    from daecore.config import load_config, load_daemon_config
    from daecore.inference.memory_budget import gpu_reserve_mb

    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    settings = tmp_path / 'daecore.toml'
    settings.write_bytes(b'schema_version = 2\n[resources]\ngpu_reserve_mb = 12\n')
    serving = isolated_content_plane(monkeypatch)
    observed = []

    def ready(**_kwargs):
        observed.append(gpu_reserve_mb())
        settings.write_bytes(b'schema_version = 2\n[resources]\ngpu_reserve_mb = 99\n')
        assert load_config().resources.gpu_reserve_mb == 99
        assert load_daemon_config() is serving.config()
        assert load_daemon_config().resources.gpu_reserve_mb == 12

    monkeypatch.setattr(serving.readiness, 'begin', ready)
    server_boot.common_boot(start_lifecycle_services=False)
    server_boot.common_boot(start_lifecycle_services=False)

    assert observed == [12, 12]
    assert gpu_reserve_mb() == 12


def _posture_report(*exposed):
    return posture.PostureReport('nt', tuple(
        posture.PostureItem(label, posture.KIND_DIR, posture.STATE_EXPOSED, detail)
        for label, detail in exposed
    ))


def _boot_judging_posture(monkeypatch, judged):
    """Run the lifecycle boot with every other background step stubbed."""
    serving = lifecycle.get_context()
    monkeypatch.setattr(serving.watchers, 'start_corpus', lambda: None)
    monkeypatch.setattr(serving.watchers, 'start_native', lambda: None)
    monkeypatch.setattr(server_health, 'accelerator_info_cached', lambda: None)
    monkeypatch.setattr(server_health, 'host_sandboxes_cached', lambda **_kw: ())
    from daecore.daemon import drift_state

    isolated_content_plane(monkeypatch)
    monkeypatch.setattr(serving, 'run_background', lambda _name, operation: operation())
    monkeypatch.setattr(drift_state, 'capture', lambda *_a, **_kw: None)
    monkeypatch.setattr(posture, 'inspect_posture', judged)
    server_boot.common_boot(start_lifecycle_services=True)


def _posture_lines(capsys):
    return [line for line in capsys.readouterr().err.splitlines() if 'home posture' in line]


@pytest.mark.skipif(os.name != 'nt', reason='serve judges POSIX posture before the daemon boots')
def test_windows_posture_is_reported_with_the_health_reads_judgment(monkeypatch, capsys):
    exposed = _posture_report(('relay', 'access granted to OtherUsers'))
    _boot_judging_posture(monkeypatch, lambda *_args, **_kwargs: exposed)
    assert _posture_lines(capsys) == [
        'daecore: home posture not private (relay: access granted to OtherUsers)',
    ]

    _boot_judging_posture(monkeypatch, lambda *_args, **_kwargs: _posture_report())
    assert _posture_lines(capsys) == []


@pytest.mark.skipif(os.name != 'nt', reason='serve judges POSIX posture before the daemon boots')
def test_an_unreadable_windows_posture_is_reported_as_unverified(monkeypatch, capsys):
    def unreadable(*_args, **_kwargs):
        raise OSError('access denied')

    _boot_judging_posture(monkeypatch, unreadable)
    assert _posture_lines(capsys) == ['daecore: home posture unverified (access denied)']


@pytest.mark.skipif(os.name == 'nt', reason='Windows posture waits for host sandbox planning')
def test_posix_posture_is_left_to_serves_boot_repair(monkeypatch, capsys):
    _boot_judging_posture(
        monkeypatch, lambda *_args, **_kwargs: pytest.fail('POSIX posture was judged twice'),
    )
    assert _posture_lines(capsys) == []


@pytest.mark.parametrize('kind', ['http', 'stdio'])
@pytest.mark.parametrize('failed', [False, True])
@pytest.mark.parametrize('installed', [False, True])
def test_transport_owns_startup_and_cleanup(monkeypatch, kind, failed, configuration_authority, installed):
    from daecore.classifier.installation import publish_installation

    publish_installation(installed)
    serving = lifecycle.get_context()
    boot = []
    monkeypatch.setattr(server_boot, 'common_boot', lambda **kwargs: boot.append(kwargs))
    monkeypatch.setattr('daecore.daemon.spawn_guard.maintenance_artifact_spawn_refusal', lambda: None)
    monkeypatch.setattr('daecore.enablement.sentinel_state_any', lambda **_kwargs: 'enabled')
    network_calls = []

    async def run(**kwargs):
        assert boot == [{'start_lifecycle_services': True}], 'HTTP bound before boot completed'
        network_calls.append(kwargs)
        if failed:
            raise RuntimeError('transport stopped')

    stdio = AsyncMock(side_effect=RuntimeError('transport stopped') if failed else None)
    _mock_http_server(monkeypatch, run)
    monkeypatch.setattr('daecore.server.response_write.serve_stdio', stdio)
    operation = (lambda: _run_http(host='127.0.0.2', port=8123, listener_failed=threading.Event())) if kind == 'http' else transport.run_stdio
    if failed:
        with pytest.raises(RuntimeError, match='transport stopped'):
            operation()
    else:
        operation()
    assert boot == [{'start_lifecycle_services': kind == 'http'}]
    if kind == 'http':
        assert network_calls == [{'host': '127.0.0.2', 'port': 8123}]
    else:
        stdio.assert_awaited_once()
        assert stdio.await_args.args[0].agent_features.classifier_installed is installed
    assert serving.snapshot().stopping
    with pytest.raises(lifecycle.ServingClosed):
        serving.config()


@pytest.mark.parametrize('owned,accept_failure', [(True, True), (False, True), (True, False)])
@pytest.mark.parametrize('server_fails', [False, True])
def test_listener_failure_keeps_other_errors_and_restores_the_loop_handler(
    monkeypatch, owned, accept_failure, server_fails,
):
    import anyio

    failed = threading.Event()
    reports = []
    monkeypatch.setattr(server_boot, 'common_boot', lambda **_kwargs: None)
    run_async = anyio.run
    with socket.socket() as listener:
        listener.bind(('127.0.0.1', 0))
        port = listener.getsockname()[1]
        context = {'message': 'Accept failed on a socket' if accept_failure else 'Task exception was never retrieved',
                   'exception': OSError('connection reset'), 'socket': listener}

        async def run(**kwargs):
            asyncio.get_running_loop().call_exception_handler(context)
            if server_fails:
                raise RuntimeError('server stopped')

        async def exercise(operation, *args):
            loop = asyncio.get_running_loop()

            def original(_loop, context):
                reports.append(context)

            loop.set_exception_handler(original)
            try:
                await operation(*args)
            finally:
                assert loop.get_exception_handler() is original

        _mock_http_server(monkeypatch, run)
        monkeypatch.setattr(anyio, 'run', lambda operation, *args: run_async(exercise, operation, *args))
        if server_fails:
            with pytest.raises(RuntimeError, match='server stopped'):
                _run_http(port=port if owned else port + 1, listener_failed=failed)
        else:
            _run_http(port=port if owned else port + 1, listener_failed=failed)
    assert failed.is_set() is (owned and accept_failure)
    assert reports == [context]


@pytest.mark.skipif(os.name != 'nt', reason='Windows proactor listener failure')
def test_a_proactor_accept_failure_closes_the_socket_and_signals_its_owner(monkeypatch):
    failed = threading.Event()
    monkeypatch.setattr(server_boot, 'common_boot', lambda **_kwargs: None)
    with socket.socket() as listener:
        listener.bind(('127.0.0.1', 0))
        port = listener.getsockname()[1]

        async def run(**kwargs):
            loop = asyncio.get_running_loop()
            original = loop._proactor.accept

            def refuse(sock):
                if sock is listener:
                    future = loop.create_future()
                    future.set_exception(OSError(22, 'The specified network name is no longer available', None, 64))
                    return future
                return original(sock)

            # Only the native accept result is faulted. The real event loop
            # handles it and closes the real listening socket as in production.
            monkeypatch.setattr(loop._proactor, 'accept', refuse)
            server = await loop.create_server(asyncio.Protocol, sock=listener)
            try:
                for _ in range(100):
                    if failed.is_set():
                        break
                    await asyncio.sleep(.01)
                assert failed.is_set()
                assert listener.fileno() == -1
            finally:
                server.close()
                await server.wait_closed()

        _mock_http_server(monkeypatch, run)
        _run_http(port=port, listener_failed=failed)


@pytest.mark.parametrize('lane', ['corpus', 'native'])
def test_disabled_sync_starts_no_observer_or_discovery(monkeypatch, tmp_path, lane):
    from daecore.memory import native_import

    monkeypatch.setattr(sync_policy, 'read_sync_policy', lambda: SimpleNamespace(automatic=False))
    monkeypatch.setattr(observers, 'Observer', lambda: pytest.fail('disabled sync constructed an observer'))
    monkeypatch.setattr(native_import, 'refresh_consented_native_memory_sources', lambda: pytest.fail('disabled sync scanned native memory'))
    monkeypatch.setattr(threading.Thread, 'start', lambda _thread: pytest.fail('disabled sync started background work'))
    with lifecycle.ServingContext(config_for_index(tmp_path / 'index.db')) as serving:
        if lane == 'corpus':
            serving.watchers.start_corpus()
        else:
            serving.watchers.start_native()


@pytest.mark.parametrize('startup_fails,periodic_fails', [(False, False), (True, False), (False, True), (True, True)])
def test_native_observer_survives_independent_startup_failures(monkeypatch, tmp_path, startup_fails, periodic_fails):
    from daecore.memory import native_import
    from daecore.sync import discovery

    root = tmp_path / 'native'
    root.mkdir()
    route = native_import.NativeMemorySource('claude', root, (), 'test-consent')
    original_start = threading.Thread.start

    def refresh():
        if startup_fails:
            raise OSError('native source temporarily unreadable')
        return []

    def start(thread):
        if periodic_fails and thread.name == 'daecore-native-memory-sync':
            raise RuntimeError('periodic worker unavailable')
        original_start(thread)

    monkeypatch.setattr(observers, 'Observer', PollingObserver)
    monkeypatch.setattr(sync_policy, 'read_sync_policy', lambda: SimpleNamespace(automatic=True))
    monkeypatch.setattr(native_import, 'refresh_consented_native_memory_sources', refresh)
    monkeypatch.setattr(native_import, 'consented_native_memory_routes', lambda: [route])
    monkeypatch.setattr(discovery, 'seconds_until_native_discovery', lambda: 3600)
    monkeypatch.setattr(threading.Thread, 'start', start)
    with lifecycle.ServingContext(config_for_index(tmp_path / 'index.db')) as serving:
        serving.watchers.start_native()
        event = _event('native_watcher_started')
        assert event['watch_count'] == event['requested_watch_count'] == 1
        assert event['pid'] == os.getpid()


def _workspaces(tmp_path, names):
    from daecore.workspace.registry import WorkspaceEntry
    from tests._helpers.workspace_registry import register_workspace

    home = paths.home()
    home.mkdir(parents=True, exist_ok=True)
    stanzas = ['schema_version = 2']
    roots = []
    for name in names:
        root = tmp_path / name
        root.mkdir()
        roots.append(root)
        register_workspace(WorkspaceEntry(workspace_id=f'ws-{name}', display_name=name, root_path=str(root)))
        stanzas.extend([f'[[workspace."ws-{name}".sources]]', 'name = "docs"', 'path = "docs"',
                        'files = ["*"]', f'[workspace."ws-{name}".discovery]', 'enabled = false'])
    (home / 'daecore.toml').write_text('\n'.join(stanzas), encoding='utf-8')
    return roots


def test_partial_watch_scheduling_reports_actual_and_requested_coverage(monkeypatch, tmp_path):
    watched, missed = _workspaces(tmp_path, ['watched', 'missed'])
    schedule = PollingObserver.schedule

    def limited(observer, handler, path, **kwargs):
        if path == str(missed):
            raise OSError('watch handle limit')
        return schedule(observer, handler, path, **kwargs)

    monkeypatch.setattr(observers, 'Observer', PollingObserver)
    monkeypatch.setattr(PollingObserver, 'schedule', limited)
    monkeypatch.setattr(sync_policy, 'read_sync_policy', lambda: SimpleNamespace(automatic=True))
    with lifecycle.ServingContext(config_for_index(tmp_path / 'index.db')) as serving:
        serving.watchers.start_corpus()
        event = _event('watcher_started')
        assert event['watch_count'] == 1
        assert event['requested_watch_count'] == 2
        assert event['pid'] == os.getpid()


def test_watch_start_waits_for_root_proof_and_adds_each_verified_workspace(monkeypatch, tmp_path):
    from daecore.workspace.filesystem import inspect_root
    from daecore.workspace.probes import RootProbePool
    from tests._helpers.watching import wait_for

    _workspaces(tmp_path, ['checked', 'later'])
    ready = set()

    def poll(_pool, entries, **_kwargs):
        return [(entry, inspect_root(entry.root_path, entry.root_identity))
                for entry in entries if entry.workspace_id in ready]

    monkeypatch.setattr(RootProbePool, 'poll', poll)
    monkeypatch.setattr(observers, 'Observer', PollingObserver)
    monkeypatch.setattr(sync_policy, 'read_sync_policy', lambda: SimpleNamespace(automatic=True))
    config = replace(config_for_index(tmp_path / 'index.db'), is_global=True)
    with lifecycle.ServingContext(config) as serving:
        service = serving.watchers
        service.reconcile_corpus()
        service.start_corpus()
        assert _events() and not any(row['kind'] == 'watcher_failed' for row in _events())
        deferred = _event('watcher_deferred')
        assert deferred['reason'] == 'workspace_verification'
        assert deferred['workspace_count'] == 2 and deferred['pid'] == os.getpid()
        assert service.snapshot()['corpus']['state'] == 'not_running'

        ready.add('ws-checked')
        service.reconcile_corpus()
        wait_for(lambda: service.snapshot()['corpus']['watch_count'] == 1)
        assert _event('watcher_started')['watch_count'] == 1
        ready.add('ws-later')
        service.reconcile_corpus()
        wait_for(lambda: service.snapshot()['corpus']['watch_count'] == 2)
        assert service.snapshot()['corpus']['state'] == 'active'
        assert not any(row['kind'] == 'watcher_failed' for row in _events())


def test_a_pending_file_policy_does_not_delay_watching_its_registered_root(monkeypatch, tmp_path):
    from daecore import config as configuration

    _workspaces(tmp_path, ['docs'])
    monkeypatch.setattr(observers, 'Observer', PollingObserver)
    monkeypatch.setattr(sync_policy, 'read_sync_policy', lambda: SimpleNamespace(automatic=True))
    monkeypatch.setattr(configuration, 'corpus_revision_is_applied', lambda _config: False)
    config = replace(config_for_index(tmp_path / 'index.db'), is_global=True)
    with lifecycle.ServingContext(config) as serving:
        serving.watchers.start_corpus()
        assert serving.watchers.snapshot()['corpus']['watch_count'] == 1
        assert _event('watcher_started')['watch_count'] == 1
        assert not any(r['kind'] == 'watcher_deferred' and r.get('reason') == 'index_rebuild' for r in _events())


def test_a_rebuild_in_progress_reports_its_latest_stage_until_it_ends(monkeypatch, tmp_path):
    import io

    from daecore import term

    seen = []
    _workspaces(tmp_path, ['docs'])
    with lifecycle.ServingContext(config_for_index(tmp_path / 'index.db')) as serving:
        service = serving.watchers

        def walk(_mutation, _config, *, trigger, **_options):
            if trigger != 'policy':
                return Walked.COMPLETE  # The new watch compares the workspace too.
            with term.Progress('Embedding texts', 8, stream=io.StringIO()) as bar:
                bar.update(3)
                seen.append(service.snapshot()['corpus']['index_rebuild'])
            return Walked.COMPLETE

        monkeypatch.setattr(CorpusMutation, 'reconcile', walk)
        assert service.apply_all_workspace_policies() is True
        (running,) = seen
        assert (running['stage'], running['done'], running['total']) == ('Embedding texts', 3, 8)
        assert isinstance(running['started_at'], float)
        assert service.snapshot()['corpus']['index_rebuild'] is None


def test_a_single_workspace_catch_up_reports_its_workspace_phase_and_file(monkeypatch, tmp_path):
    import io

    from daecore import term

    seen = []
    _workspaces(tmp_path, ['handbook'])
    with lifecycle.ServingContext(config_for_index(tmp_path / 'index.db')) as serving:
        service = serving.watchers

        def walk(_mutation, _config, *, trigger, **_options):
            if trigger != 'policy':
                return Walked.COMPLETE  # The new watch compares the workspace too.
            with term.Progress('Indexing files', 8, heading=('Handbook', None), settle=False,
                               stream=io.StringIO()) as bar:
                bar.update(3)
                bar.set_place('docs/install.md')
                seen.append(service.snapshot()['corpus']['index_rebuild'])
            return Walked.COMPLETE

        monkeypatch.setattr(CorpusMutation, 'reconcile', walk)
        assert service.apply_workspace_policy('ws-handbook') is True
        (running,) = seen
        assert (running['stage'], running['done'], running['total']) == ('Indexing files', 3, 8)
        assert running['heading'] == ['Handbook', None] and running['place'] == 'docs/install.md'
        assert service.snapshot()['corpus']['index_rebuild'] is None


def test_empty_watch_set_still_reports_failure_without_pending_roots(monkeypatch, tmp_path):
    _workspaces(tmp_path, [])
    monkeypatch.setattr(observers, 'Observer', PollingObserver)
    monkeypatch.setattr(sync_policy, 'read_sync_policy', lambda: SimpleNamespace(automatic=True))
    config = replace(config_for_index(tmp_path / 'index.db'), is_global=True)
    with lifecycle.ServingContext(config) as serving:
        serving.watchers.start_corpus()
        assert _event('watcher_failed')['error'] == 'no source directories resolved to watch'
        assert not any(row['kind'] == 'watcher_deferred' for row in _events())


def test_root_verification_finishing_during_start_does_not_cache_an_empty_watch_set(monkeypatch, tmp_path):
    from daecore.server.workspace_lifecycle import WorkspaceLifecycle
    from daecore.workspace.filesystem import inspect_root
    from daecore.workspace.probes import RootProbePool

    _workspaces(tmp_path, ['checked'])
    automatic, ready = [False], [False]
    completed = threading.Event()
    verified = WorkspaceLifecycle.verified_for_watching

    def poll(_pool, entries, **_kwargs):
        return [(entry, inspect_root(entry.root_path, entry.root_identity)) for entry in entries] if ready[0] else []

    def finish_observation(owner, entry):
        result = verified(owner, entry)
        if not result and not completed.is_set():
            completed.set()
            ready[0] = True
            owner.wake()
        return result

    monkeypatch.setattr(RootProbePool, 'poll', poll)
    monkeypatch.setattr(WorkspaceLifecycle, 'verified_for_watching', finish_observation)
    monkeypatch.setattr(observers, 'Observer', PollingObserver)
    monkeypatch.setattr(sync_policy, 'read_sync_policy', lambda: SimpleNamespace(automatic=automatic[0]))
    config = replace(config_for_index(tmp_path / 'index.db'), is_global=True)
    with lifecycle.ServingContext(config) as serving:
        serving.watchers.reconcile_corpus()
        automatic[0] = True
        serving.watchers.start_corpus()
        assert completed.is_set()
        assert not any(row['kind'] == 'watcher_failed' for row in _events())
        assert _event('watcher_started')['watch_count'] == 1


@pytest.mark.usefixtures('generation_publication_authority')
def test_startup_applies_an_offline_edit_and_publishes_its_real_counts(watched_corpus):
    from hashlib import sha256

    from daecore.server.lifecycle import close_serving
    from tests._helpers.watching import wait_for

    harness = watched_corpus
    close_serving()
    path = harness.root / 'docs/anchor.md'
    path.write_bytes(b'# Offline edit\n\nSaved while the watcher was closed.')
    harness.restart()
    expected = sha256(path.read_bytes()).hexdigest()
    wait_for(lambda: harness.file('docs/anchor.md').stored_fingerprint == expected)
    sweep = harness.receipts('watcher_sweep')[-1]
    assert (sweep['workspace_count'], sweep['enumerated'], sweep['replay_count']) == (1, 1, 1)
    assert sweep['skipped'] == sweep['degraded'] == 0
    assert sweep['substages']['total_ms'] >= 0


def test_dead_dispatcher_reports_failure_and_retires_its_emitters(monkeypatch, tmp_path):
    from tests._helpers.watching import register_watch_root

    register_watch_root(tmp_path)
    created = []

    class DeadObserver(PollingObserver):
        def __init__(self):
            super().__init__()
            created.append(self)

        def run(self):
            return

    monkeypatch.setattr(observers, 'Observer', DeadObserver)
    monkeypatch.setattr(sync_policy, 'read_sync_policy', lambda: SimpleNamespace(automatic=True))
    with lifecycle.ServingContext(config_for_index(tmp_path / 'index.db')) as serving:
        serving.watchers.start_corpus()
        event = _event('watcher_failed')
        assert event['error'] == 'observer thread terminated'
        assert event['pid'] == os.getpid()
    assert len(created) == 1
    assert not created[0].is_alive()
    assert not any(emitter.is_alive() for emitter in created[0].emitters)
