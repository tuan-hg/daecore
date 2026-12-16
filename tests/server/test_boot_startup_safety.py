"""Daemon startup arms safety first and binds before noncritical work."""
from __future__ import annotations

import threading
from types import SimpleNamespace

import pytest

from daecore.daemon_process import start as daemon_start
from daecore.server import boot as server_boot
from daecore.server.lifecycle import get_context as serving_context
from tests._helpers.boot import boot_stages, isolated_content_plane
from tests._helpers.broken_stream import BrokenStream


def test_common_boot_dispatches_housekeeping_instead_of_waiting_for_it(monkeypatch):
    started = threading.Event()
    release = threading.Event()
    finished = threading.Event()

    class _LockState:
        locked = False

    class _Store:
        check_owed = False

        def list_records(self, **_kwargs):
            return []

    def _blocked_background(*_args, **_kwargs):
        started.set()
        release.wait(timeout=30.0)
        finished.set()

    monkeypatch.setattr(
        'daecore.inference.model.assets.enforce_read_only_model_opens', lambda: None,
    )
    monkeypatch.setattr('daecore.security.lock_state.snapshot', lambda: _LockState())
    from daecore.inference import profile

    monkeypatch.setattr(profile, 'active_profile', lambda: profile.ActiveProfile(
        profile.FLOOR_PROFILE, 'unconfigured', None, None,
    ))
    monkeypatch.setattr(serving_context(), 'memory_store', lambda **_kwargs: _Store())
    monkeypatch.setattr(
        'daecore.inference.model.assets.suppress_staging_progress', lambda: None,
    )
    monkeypatch.setattr(
        serving_context().readiness, 'begin', lambda **_kwargs: None,
    )
    from daecore.daemon import drift_state

    monkeypatch.setattr(drift_state, 'capture', _blocked_background)
    monkeypatch.setattr(serving_context().watchers, 'start_corpus', lambda: None)
    monkeypatch.setattr(serving_context().watchers, 'start_native', lambda: None)
    monkeypatch.setattr('daecore.server.health.accelerator_info_cached', lambda: None)
    monkeypatch.setattr('daecore.server.health.host_sandboxes_cached', lambda **_kw: ())

    server_boot.common_boot(start_lifecycle_services=True)

    try:
        # Boot came back while its housekeeping was still blocked.
        assert not finished.is_set()
        assert started.wait(timeout=30.0)
    finally:
        release.set()


def test_common_boot_survives_noncritical_background_thread_exhaustion(
    monkeypatch, capsys,
):
    class _LockState:
        locked = False

    class _Store:
        check_owed = False

        def list_records(self, **_kwargs):
            return []

    monkeypatch.setattr(
        'daecore.inference.model.assets.enforce_read_only_model_opens', lambda: None,
    )
    monkeypatch.setattr('daecore.security.lock_state.snapshot', lambda: _LockState())
    from daecore.inference import profile

    monkeypatch.setattr(profile, 'active_profile', lambda: profile.ActiveProfile(
        profile.FLOOR_PROFILE, 'unconfigured', None, None,
    ))
    monkeypatch.setattr(serving_context(), 'memory_store', lambda **_kwargs: _Store())
    monkeypatch.setattr(
        'daecore.inference.model.assets.suppress_staging_progress', lambda: None,
    )
    monkeypatch.setattr(
        serving_context().readiness, 'begin', lambda **_kwargs: None,
    )
    monkeypatch.setattr(
        threading.Thread,
        'start',
        lambda _thread: (_ for _ in ()).throw(RuntimeError('thread unavailable')),
    )

    server_boot.common_boot(start_lifecycle_services=True)

    assert 'background boot skipped (thread unavailable)' in capsys.readouterr().err


def test_post_bind_service_construction_never_blocks_the_listener(monkeypatch):
    started = threading.Event()
    release = threading.Event()
    finished = threading.Event()
    stop = threading.Event()

    def _blocked_services(**_kwargs):
        started.set()
        release.wait(timeout=30.0)
        finished.set()

    monkeypatch.setattr(daemon_start, '_start_noncritical_daemon_services', _blocked_services)

    thread = daemon_start._launch_noncritical_daemon_services(
        config=object(), master_key=b'key', stop_event=stop,
    )

    try:
        # The listener is free while service construction is still blocked.
        assert not finished.is_set()
        assert started.wait(timeout=30.0)
    finally:
        stop.set()
        release.set()
        thread.join(timeout=30.0)


@pytest.mark.parametrize('failed_service', ['scheduler', 'assurance', 'convergence'])
@pytest.mark.parametrize('stderr_state', ['open', 'closed', 'broken-pipe', 'missing'])
def test_post_bind_service_failures_do_not_skip_independent_services(
    tmp_path, monkeypatch, capsys, failed_service, stderr_state,
):
    import sys

    import daecore.daemon_process.services as daemon_services

    calls = []

    def service(name):
        def start(*_args, **_kwargs):
            calls.append(name)
            if name == failed_service:
                raise RuntimeError('service unavailable')
        return start

    monkeypatch.setattr(daemon_services, 'start_scheduler', service('scheduler'))
    monkeypatch.setattr(daemon_services, 'start_assurance_monitor', service('assurance'))
    monkeypatch.setattr(daemon_services, 'start_drift_monitor', service('convergence'))
    monkeypatch.setattr(
        'daecore.assurance.access.resolve_assurance_home', lambda **_kw: tmp_path,
    )
    with monkeypatch.context() as streams:
        if stderr_state != 'open':
            streams.setattr(sys, 'stderr', {
                'closed': BrokenStream(ValueError('closed stderr')),
                'broken-pipe': BrokenStream(BrokenPipeError('broken stderr')),
                'missing': None,
            }[stderr_state])
        daemon_start._start_noncritical_daemon_services(
            config=SimpleNamespace(), master_key=b'key',
            stop_event=threading.Event(),
        )
    assert calls == ['scheduler', 'assurance', 'convergence']
    captured = capsys.readouterr()
    assert captured.out == ''
    if stderr_state == 'open':
        assert 'startup skipped' in captured.err
        assert 'service unavailable' in captured.err
        assert failed_service in captured.err
    else:
        assert captured.err == ''


def test_boot_refuses_when_read_only_model_enforcement_cannot_arm(monkeypatch):
    monkeypatch.setattr(
        'daecore.inference.model.assets.enforce_read_only_model_opens',
        lambda: (_ for _ in ()).throw(RuntimeError('guard unavailable')),
    )
    monkeypatch.setattr(
        serving_context().readiness, 'begin',
        lambda **_kwargs: pytest.fail('readiness began without model write protection'),
    )

    with pytest.raises(RuntimeError, match='guard unavailable'):
        server_boot.common_boot(start_lifecycle_services=False)


def test_boot_refuses_when_readiness_cannot_begin(monkeypatch):
    class _LockState:
        locked = False

    monkeypatch.setattr(
        'daecore.inference.model.assets.enforce_read_only_model_opens', lambda: None,
    )
    monkeypatch.setattr('daecore.security.lock_state.snapshot', lambda: _LockState())
    from daecore.inference import profile

    monkeypatch.setattr(profile, 'active_profile', lambda: profile.ActiveProfile(
        profile.FLOOR_PROFILE, 'unconfigured', None, None,
    ))
    monkeypatch.setattr(
        serving_context(), 'memory_store',
        lambda: type('_Store', (), {'list_records': lambda self, **_k: []})(),
    )
    monkeypatch.setattr(
        serving_context().readiness, 'begin',
        lambda: (_ for _ in ()).throw(RuntimeError('warm gate unavailable')),
    )


    with pytest.raises(RuntimeError, match='warm gate unavailable'):
        server_boot.common_boot(start_lifecycle_services=False)


def test_model_open_never_retries_staging_after_read_only_refusal(monkeypatch):
    from daecore.inference.model.assets import ModelAssetsReadOnly
    from daecore.server import model_residency

    monkeypatch.setattr(
        serving_context(),
        'config',
        lambda: type('_Config', (), {'embedder_model': 'missing-model'})(),
    )
    monkeypatch.setattr(
        'daecore.inference.model.registry.register_embed_model',
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            ModelAssetsReadOnly('model bytes are absent')
        ),
    )
    monkeypatch.setattr(
        model_residency,
        'make_embedder',
        lambda **_kwargs: pytest.fail('read-only refusal re-entered model staging'),
    )

    with pytest.raises(ModelAssetsReadOnly, match='model bytes are absent'):
        serving_context().embed('query')


@pytest.mark.parametrize('disabled', [False, True])
def test_background_drift_capture_has_real_publication_authority(tmp_path, monkeypatch, capsys, disabled, configuration_authority):
    from types import SimpleNamespace

    from daecore import reconcile
    from daecore.daemon import drift_state
    from daecore.enablement import sentinel_path

    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    from daecore.config import ResourcesConfig

    monkeypatch.setattr(serving_context(), 'config', lambda: SimpleNamespace(
        repo_root=tmp_path, index_path=tmp_path / 'index.enc', memory_root=tmp_path / 'memory', resources=ResourcesConfig(),
    ))
    monkeypatch.setattr('daecore.daemon.runtime.detect_seed_drift', lambda _env: None)
    monkeypatch.setattr(reconcile, 'eligible_rules', lambda _config: reconcile.RECONCILE_RULES)
    monkeypatch.setattr(reconcile, 'index_fingerprints', lambda _config: ({'schema_version': '23', 'embedder_fingerprint': 'gemma'}, True))
    monkeypatch.setattr(reconcile, 'package_fingerprints', lambda *_args: {})
    monkeypatch.setattr(reconcile, 'plan_reconciliations', lambda *_args, **_kwargs: [])
    if disabled:
        sentinel_path(scope='user').write_text('disabled', encoding='utf-8')
    # An actual new worker has no operation context to inherit from pytest.
    serving = isolated_content_plane(monkeypatch)
    workers = []

    def launch(_name, operation):
        thread = threading.Thread(target=operation)
        workers.append(thread)
        thread.start()

    monkeypatch.setattr(serving, 'run_background', launch)
    server_boot.common_boot(start_lifecycle_services=False)
    assert len(workers) == 1
    workers[0].join(timeout=10)
    assert not workers[0].is_alive()
    snapshot = drift_state.read_snapshot()
    if disabled:
        assert snapshot is None
        assert 'deferred by maintenance' in capsys.readouterr().err
    else:
        assert snapshot is not None, capsys.readouterr().err
        assert snapshot.source == 'daemon'
        assert snapshot.axes == {'schema_version': '23', 'embedder_fingerprint': 'gemma'}



def test_interrupted_classifier_removal_refuses_disabled_content_startup(monkeypatch):
    from daecore.classifier.installation import publish_installation
    from daecore.enablement import sentinel_path
    from daecore.operations.contract import Initiator
    from daecore.operations.runtime import operation_scope

    with operation_scope('daecore.cli.update', initiator=Initiator.CLI):
        publish_installation(True)
        publish_installation(False, cleanup_pending=True)
    serving = isolated_content_plane(monkeypatch)
    sentinel_path(scope='user').parent.mkdir(parents=True, exist_ok=True)
    sentinel_path(scope='user').write_text('disabled', encoding='utf-8')
    monkeypatch.setattr(serving, 'run_background', lambda *_a: pytest.fail('blocked startup launched content work'))
    with pytest.raises(RuntimeError, match='classifier installation recovery'):
        server_boot.common_boot(start_lifecycle_services=False)


def test_model_cleanup_that_fails_does_not_stop_a_start(monkeypatch):
    from daecore.classifier.installation import publish_installation, read_installation
    from daecore.operations.contract import Initiator
    from daecore.operations.runtime import operation_scope

    def refuse(_family):
        raise RuntimeError('could not publish model runtime lease')

    with operation_scope('daecore.cli.update', initiator=Initiator.CLI):
        publish_installation(True)
        publish_installation(False, cleanup_pending=True)
    isolated_content_plane(monkeypatch)
    monkeypatch.setattr('daecore.inference.model.cache.release_runtime_bundle_family', refuse)
    notes = []
    monkeypatch.setattr(server_boot, 'stderr_note', notes.append)
    server_boot.common_boot(start_lifecycle_services=False)
    assert read_installation().cleanup_pending
    assert 'daecore: classifier model cleanup remains incomplete; run daecore update --models --classifier remove' in notes


def test_common_boot_times_each_step_before_the_listener(monkeypatch):
    """The memory store's admission wait, open and validation read are timed apart."""
    validated = []
    serving = isolated_content_plane(monkeypatch)
    store = SimpleNamespace(check_owed=False, list_records=lambda **kwargs: validated.append(kwargs) or [])
    monkeypatch.setattr(serving, 'memory_store', lambda **_kwargs: store)

    server_boot.common_boot(start_lifecycle_services=False)

    assert boot_stages() == [
        'execution_profile', 'memory_store_admission', 'memory_store_open', 'memory_store_validate',
    ]
    assert validated == [{'include_inactive': True}]


def test_a_start_with_no_removal_pending_does_no_classifier_work(monkeypatch):
    isolated_content_plane(monkeypatch)
    monkeypatch.setattr('daecore.daemon.classifier_setup.reconcile_absence',
                        lambda _config: pytest.fail('a default start opened the store for the classifier'))
    server_boot.common_boot(start_lifecycle_services=False)
