"""Daemon startup arms safety first and binds before noncritical work."""
from __future__ import annotations

import threading
import time

import pytest

from daecore.cli.daemon_commands import serve
from daecore.server import transport


def test_common_boot_dispatches_housekeeping_instead_of_waiting_for_it(monkeypatch):
    started = threading.Event()
    release = threading.Event()

    class _LockState:
        locked = False

    class _Store:
        def list_records(self, **_kwargs):
            return []

    class _Coordinator:
        def begin(self, **_kwargs):
            return None

    def _blocked_background(**_kwargs):
        started.set()
        release.wait(timeout=5.0)

    monkeypatch.setattr(
        'daecore.inference.model.assets.enforce_read_only_model_home', lambda: None,
    )
    monkeypatch.setattr('daecore.security.lock_state.snapshot', lambda: _LockState())
    monkeypatch.setattr(transport, '_reassert_execution_profile', lambda: None)
    monkeypatch.setattr('daecore.server._get_memory_store', lambda: _Store())
    monkeypatch.setattr(
        'daecore.server.tool_runtime.enable_warm_admission_gate', lambda: None,
    )
    monkeypatch.setattr(
        'daecore.inference.model.assets.suppress_staging_progress', lambda: None,
    )
    monkeypatch.setattr(
        'daecore.server.readiness.get_coordinator', lambda: _Coordinator(),
    )
    monkeypatch.setattr(transport, '_background_boot', _blocked_background)

    before = time.perf_counter()
    transport._common_boot(start_lifecycle_services=True)
    elapsed = time.perf_counter() - before

    try:
        assert started.wait(timeout=1.0)
        assert elapsed < 0.5
    finally:
        release.set()


def test_common_boot_survives_noncritical_background_thread_exhaustion(
    monkeypatch, capsys,
):
    class _LockState:
        locked = False

    class _Store:
        def list_records(self, **_kwargs):
            return []

    class _Coordinator:
        def begin(self, **_kwargs):
            return None

    monkeypatch.setattr(
        'daecore.inference.model.assets.enforce_read_only_model_home', lambda: None,
    )
    monkeypatch.setattr('daecore.security.lock_state.snapshot', lambda: _LockState())
    monkeypatch.setattr(transport, '_reassert_execution_profile', lambda: None)
    monkeypatch.setattr('daecore.server._get_memory_store', lambda: _Store())
    monkeypatch.setattr(
        'daecore.server.tool_runtime.enable_warm_admission_gate', lambda: None,
    )
    monkeypatch.setattr(
        'daecore.inference.model.assets.suppress_staging_progress', lambda: None,
    )
    monkeypatch.setattr(
        'daecore.server.readiness.get_coordinator', lambda: _Coordinator(),
    )
    monkeypatch.setattr(
        threading.Thread,
        'start',
        lambda _thread: (_ for _ in ()).throw(RuntimeError('thread unavailable')),
    )

    transport._common_boot(start_lifecycle_services=True)

    assert 'background boot skipped (thread unavailable)' in capsys.readouterr().err


def test_post_bind_service_construction_never_blocks_the_listener(monkeypatch):
    started = threading.Event()
    release = threading.Event()
    stop = threading.Event()

    def _blocked_services(**_kwargs):
        started.set()
        release.wait(timeout=5.0)

    monkeypatch.setattr(serve, '_start_noncritical_daemon_services', _blocked_services)

    before = time.perf_counter()
    thread = serve._launch_noncritical_daemon_services(
        args=object(), config=object(), master_key=b'key', stop_event=stop,
    )
    elapsed = time.perf_counter() - before

    try:
        assert started.wait(timeout=1.0)
        assert elapsed < 0.5
    finally:
        stop.set()
        release.set()
        thread.join(timeout=5.0)


def test_boot_refuses_when_read_only_model_enforcement_cannot_arm(monkeypatch):
    monkeypatch.setattr(
        'daecore.inference.model.assets.enforce_read_only_model_home',
        lambda: (_ for _ in ()).throw(RuntimeError('guard unavailable')),
    )
    monkeypatch.setattr(
        'daecore.server.readiness.get_coordinator',
        lambda: pytest.fail('readiness began without model write protection'),
    )

    with pytest.raises(RuntimeError, match='guard unavailable'):
        transport._common_boot(start_lifecycle_services=False)


def test_boot_refuses_when_warm_admission_cannot_arm(monkeypatch):
    class _LockState:
        locked = False

    monkeypatch.setattr(
        'daecore.inference.model.assets.enforce_read_only_model_home', lambda: None,
    )
    monkeypatch.setattr('daecore.security.lock_state.snapshot', lambda: _LockState())
    monkeypatch.setattr(transport, '_reassert_execution_profile', lambda: None)
    monkeypatch.setattr(
        'daecore.server._get_memory_store',
        lambda: type('_Store', (), {'list_records': lambda self, **_k: []})(),
    )
    monkeypatch.setattr(
        'daecore.server.tool_runtime.enable_warm_admission_gate',
        lambda: (_ for _ in ()).throw(RuntimeError('warm gate unavailable')),
    )
    monkeypatch.setattr(
        'daecore.server.readiness.get_coordinator',
        lambda: pytest.fail('readiness began without warm admission'),
    )

    with pytest.raises(RuntimeError, match='warm gate unavailable'):
        transport._common_boot(start_lifecycle_services=False)


def test_model_open_never_retries_staging_after_read_only_refusal(monkeypatch):
    from daecore.inference.model.assets import ModelAssetsReadOnly
    from daecore.server import _state, lifecycle

    monkeypatch.setattr(_state, '_model', None)
    monkeypatch.setattr(
        lifecycle,
        '_get_config',
        lambda: type('_Config', (), {'embedder_model': 'missing-model'})(),
    )
    monkeypatch.setattr(
        'daecore.inference.model.registry.register_embed_model',
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            ModelAssetsReadOnly('model bytes are absent')
        ),
    )
    monkeypatch.setattr(
        lifecycle,
        'make_embedder',
        lambda **_kwargs: pytest.fail('read-only refusal re-entered model staging'),
    )

    with pytest.raises(ModelAssetsReadOnly, match='model bytes are absent'):
        lifecycle._get_model()


def test_reassert_prints_the_boot_recovery_deferral(
    tmp_path, monkeypatch, capsys,
):
    """The boot wiring surfaces the activation owner's deferral verbatim.

    A journaled transition the daemon must not touch is the one state where
    silence would strand the operator; the exact reason and the converging
    command reach stderr.
    """
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    from daecore.daemon import activation

    (tmp_path / activation.JOURNAL_FILENAME).write_text('{}', encoding='utf-8')
    monkeypatch.setattr(
        activation, 'recover_at_daemon_boot',
        lambda: (None, 'an interrupted runtime transition awaits recovery; '
                       'run `daecore update` to resume it'),
    )

    transport._reassert_execution_profile()

    err = capsys.readouterr().err
    assert 'runtime transition recovery deferred' in err
    assert 'daecore update' in err


@pytest.mark.parametrize('disabled', [False, True])
def test_background_drift_capture_has_real_publication_authority(tmp_path, monkeypatch, capsys, disabled):
    from types import SimpleNamespace

    from daecore import reconcile
    from daecore.daemon import drift_state
    from daecore.sentinel.lifecycle import sentinel_path

    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    monkeypatch.setattr('daecore.server._get_config', lambda: SimpleNamespace(repo_root=tmp_path, index_path=tmp_path / 'index.enc'))
    monkeypatch.setattr('daecore.daemon.runtime.detect_seed_drift', lambda _env: None)
    monkeypatch.setattr(reconcile, 'eligible_rules', lambda _config: reconcile.RECONCILE_RULES)
    monkeypatch.setattr(reconcile, 'index_fingerprints', lambda _config: ({'schema_version': '23', 'embedder_model': 'gemma'}, 'classifier', True))
    monkeypatch.setattr(reconcile, 'store_classifier_state', lambda _config: ('classifier', True))
    monkeypatch.setattr(reconcile, 'package_fingerprints', lambda *_args: {})
    monkeypatch.setattr(reconcile, 'plan_reconciliations', lambda *_args, **_kwargs: [])
    if disabled:
        sentinel_path(scope='user').write_text('disabled', encoding='utf-8')
    # An actual new worker has no operation context to inherit from pytest.
    thread = threading.Thread(target=transport._run_boot_housekeeping, args=(lambda *_args: None,))
    thread.start()
    thread.join(timeout=10)
    assert not thread.is_alive()
    snapshot = drift_state.read_snapshot()
    if disabled:
        assert snapshot is None
        assert 'deferred by maintenance' in capsys.readouterr().err
    else:
        assert snapshot is not None, capsys.readouterr().err
        assert snapshot.source == 'daemon'
        assert snapshot.axes_probed == ('schema_version', 'embedder_model', 'classifier_version')
        assert snapshot.axes['classifier_version'] == 'classifier'
