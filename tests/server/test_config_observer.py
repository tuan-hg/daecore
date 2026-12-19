"""Daemon configuration observer — stable-save classification and response.

The observer answers each stable save of ``<home>/daecore.toml`` per the
save-response contract: scoped rebuild for one workspace's corpus policy,
one full build for global/multi-workspace changes, receipts-only for
no-ops and staged (refresh/restart/setup) groups, a wildcard corpus pause
for invalid saves that the NEXT valid save clears automatically, and
byte-exact restoration from the recovery copy when the active file is
stably deleted. Repository-local files never participate.
"""
from __future__ import annotations

import json

import pytest

from daecore.config import (
    load_authority_document,
)
from daecore.corpus_pause import read_corpus_pause
from daecore.paths import home
from daecore.server.config_observer import (
    ConfigObserver,
    start_config_observer,
)
from daecore.server.lifecycle import get_context as serving_context
from daecore.server.watch import events as watch_events
from daecore.server.watch import routing as watch_routing
from daecore.workspace.registry import WorkspaceEntry
from tests._authority_fixtures import write_authority
from tests._helpers.workspace_registry import register_workspace

pytestmark = pytest.mark.usefixtures('isolated_daecore_home')


def _register(*workspace_ids: str) -> None:
    for ws_id in workspace_ids:
        register_workspace(WorkspaceEntry(
            workspace_id=ws_id,
            display_name=ws_id,
            root_path=f'C:/p/{ws_id}',
        ))


def _authority_bytes(
    *,
    workspace_ids=('ws-a', 'ws-b'),
    global_ignore=(),
    stanza_bodies=None,
    top_level='',
) -> bytes:
    path = write_authority(
        home(),
        workspace_ids=tuple(workspace_ids),
        global_ignore=tuple(global_ignore),
        stanza_bodies=stanza_bodies,
        top_level=top_level,
    )
    return path.read_bytes()


class _Recorder:
    def __init__(self):
        self.scoped: list[str] = []
        self.global_builds = 0

    def apply_workspace_policy(self, scope: str) -> bool:
        self.scoped.append(scope)
        return True

    def apply_all_workspace_policies(self) -> bool:
        self.global_builds += 1
        return True


def _observer(recorder: _Recorder, *, hard_refresh_pending: bool = False) -> ConfigObserver:
    return ConfigObserver(
        serving=serving_context(),
        baseline_doc=load_authority_document(),
        apply_workspace_policy=recorder.apply_workspace_policy,
        apply_all_workspace_policies=recorder.apply_all_workspace_policies,
        synchronous=True,
        hard_refresh_pending=hard_refresh_pending,
    )


def _settle(observer: ConfigObserver, ticks: int = 3) -> None:
    for _ in range(ticks):
        observer.poll()


def test_watcher_retries_each_observation_and_reports_each_failure_once(monkeypatch, caplog, tmp_path):
    import threading
    from types import SimpleNamespace

    from daecore.daemon_process import stop, watch

    serving = serving_context()
    callbacks = []
    native = []
    config_polls = []
    starts = []
    baseline = object()
    dispatch = object()
    recovered = threading.Event()

    def corpus(*, on_available):
        callbacks.append(on_available)
        if len(callbacks) in (1, 2, 4):
            raise PermissionError('private source')

    def poll_config():
        config_polls.append(True)
        if len(config_polls) < 3:
            raise ValueError('private configuration')
        if len(config_polls) == 4:
            recovered.set()

    def construct(*, serving, baseline_doc):
        starts.append(baseline_doc)
        if len(starts) == 1:
            raise OSError('private load error')
        return SimpleNamespace(dispatch_scope=dispatch, poll=poll_config)

    monkeypatch.setattr(serving.watchers, 'reconcile_corpus', corpus)
    monkeypatch.setattr(serving.watchers, 'reconcile_native_coverage', lambda: native.append(True))
    monkeypatch.setattr('daecore.server.config_observer.start_config_observer', construct)
    monkeypatch.setattr(stop, 'shutdown_daemon_if_lifecycle_fenced', lambda _pidfile: False)
    stopped = watch.start_lifecycle_watcher(tmp_path / 'daemon.pid', listener_failed=threading.Event(),
                                            baseline_doc=baseline)
    try:
        assert recovered.wait(30)
    finally:
        stopped.set()
    assert starts == [baseline, baseline]
    assert callbacks == [None, None, dispatch, dispatch, dispatch]
    assert len(native) == 5 and len(config_polls) == 4
    warnings = [r.getMessage() for r in caplog.records if r.name == 'daecore.daemon_process.watch']
    assert sum('observe corpus' in row for row in warnings) == 2
    assert sum('observe configuration' in row for row in warnings) == 1
    assert all('private' not in row for row in warnings)


def test_a_running_configuration_rebuild_holds_its_serving_lifetime(monkeypatch):
    import threading
    from types import SimpleNamespace

    from daecore.server.lifecycle import close_serving

    _register('ws-a')
    _authority_bytes(workspace_ids=('ws-a',))
    monkeypatch.setattr('daecore.daemon.sync_policy.read_sync_policy', lambda: SimpleNamespace(automatic=True))
    serving = serving_context()
    entered, release, finished = threading.Event(), threading.Event(), threading.Event()

    def rebuild(_scope):
        entered.set()
        assert release.wait(5)
        # Shutdown cannot close this configuration while the accepted worker
        # still uses it and completes its bookkeeping.
        assert serving.config().authority_geometry_hash
        finished.set()
        return True

    observer = ConfigObserver(
        serving=serving, baseline_doc=load_authority_document(),
        apply_workspace_policy=rebuild, apply_all_workspace_policies=lambda: True,
    )
    observer.dispatch_scope('ws-a')
    try:
        assert entered.wait(5)
        with pytest.raises(ExceptionGroup, match='shutdown is incomplete'):
            serving.close(timeout=0.01)
        assert not finished.is_set()
    finally:
        release.set()
        observer.wait_idle(5)
        close_serving()
    assert finished.is_set()


def _receipts() -> list[dict]:
    log = home() / 'reindex_events.jsonl'
    if not log.exists():
        return []
    rows = []
    for line in log.read_text(encoding='utf-8').splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def _kinds() -> list[str]:
    return [row['kind'] for row in _receipts()]


def test_locked_diagnostic_mode_parks_rebuild_until_content_unlocks():
    from daecore.security import lock_state

    _register('ws-a')
    _authority_bytes(workspace_ids=('ws-a',))
    recorder = _Recorder()
    observer = _observer(recorder)
    lock_state.set_locked('test key unavailable')
    try:
        observer.dispatch_scope('ws-a')
        assert recorder.scoped == []

        lock_state.clear_locked()
        observer.poll()
        assert recorder.scoped == ['ws-a']
    finally:
        lock_state.clear_locked()


def test_single_workspace_stanza_edit_rebuilds_only_that_workspace():
    _register('ws-a', 'ws-b')
    _authority_bytes()
    recorder = _Recorder()
    observer = _observer(recorder)

    _authority_bytes(stanza_bodies={
        'ws-a': '[workspace."ws-a".ignore]\npatterns = ["*.log"]',
    })
    _settle(observer)

    assert recorder.scoped == ['ws-a']
    assert recorder.global_builds == 0
    kinds = _kinds()
    assert 'config_semantic_change' in kinds
    assert 'config_rebuild_queued' in kinds
    queued = [r for r in _receipts() if r['kind'] == 'config_rebuild_queued']
    assert queued[0]['scope'] == 'ws-a'
    # The recovery copy tracks the exact bytes of the validated save.
    active = (home() / 'daecore.toml').read_bytes()
    assert (home() / 'daecore.toml.last-valid').read_bytes() == active


def test_boot_baseline_does_not_consume_a_file_that_advanced_before_observer_start(
):
    _register('ws-a')
    _authority_bytes(workspace_ids=('ws-a',))
    boot_doc = load_authority_document()
    _authority_bytes(
        workspace_ids=('ws-a',),
        stanza_bodies={
            'ws-a': '[workspace."ws-a".ignore]\npatterns = ["*.log"]',
        },
    )
    recorder = _Recorder()
    observer = ConfigObserver(
        serving=serving_context(),
        baseline_doc=boot_doc,
        apply_workspace_policy=recorder.apply_workspace_policy,
        apply_all_workspace_policies=recorder.apply_all_workspace_policies,
        synchronous=True,
    )

    _settle(observer)

    assert recorder.scoped == ['ws-a']


def test_daemon_start_queues_offline_policy_drift_for_cached_rebuild(
    monkeypatch,
):
    """The current authority is the observer baseline at daemon start, so
    cold-start convergence must compare it with the served generation rather
    than wait for another editor save that may never come."""
    _register('ws-a')
    _authority_bytes(workspace_ids=('ws-a',))
    recorder = _Recorder()
    monkeypatch.setattr('daecore.config.hard_refresh_required', lambda _cfg: False)
    monkeypatch.setattr(
        'daecore.config.corpus_revision_is_applied',
        lambda _cfg: False,
    )
    monkeypatch.setattr(
        serving_context().watchers,
        'apply_workspace_policy',
        recorder.apply_workspace_policy,
    )
    monkeypatch.setattr(
        serving_context().watchers,
        'apply_all_workspace_policies',
        recorder.apply_all_workspace_policies,
    )

    observer = start_config_observer(serving=serving_context())
    assert observer is not None
    observer.wait_idle()

    assert recorder.scoped == []
    assert recorder.global_builds == 1
    queued = [r for r in _receipts() if r['kind'] == 'config_rebuild_queued']
    assert queued[-1]['scope'] == '*'
    assert queued[-1]['trigger'] == 'daemon-start'


def test_daemon_config_rebuild_owns_registered_watcher_authority(
    monkeypatch,
) -> None:
    from daecore.operations.context import require_operation_authority
    from daecore.operations.contract import Authority, Effect
    from daecore.operations.registry import BACKGROUND_ENTRYPOINT_OPERATION_TYPES

    _register('ws-a')
    _authority_bytes(workspace_ids=('ws-a',))
    monkeypatch.setattr('daecore.config.hard_refresh_required', lambda _cfg: False)
    monkeypatch.setattr(
        'daecore.config.corpus_revision_is_applied',
        lambda _cfg: False,
    )
    admitted: list[str] = []

    def _apply_all_workspace_policies() -> bool:
        context = require_operation_authority(
            Authority.INDEX_GENERATION,
            Effect.REPLACE,
        )
        admitted.append(context.descriptor.operation_type)
        return True

    monkeypatch.setattr(
        serving_context().watchers,
        'apply_workspace_policy',
        lambda _scope: pytest.fail('boot drift must use one global build'),
    )
    monkeypatch.setattr(serving_context().watchers, 'apply_all_workspace_policies', _apply_all_workspace_policies)

    observer = start_config_observer(serving=serving_context())
    assert observer is not None
    observer.wait_idle()

    assert admitted == [
        BACKGROUND_ENTRYPOINT_OPERATION_TYPES['live-reindex-watcher'],
    ]
    assert read_corpus_pause(scope='*') is None


def test_expected_rebuild_admission_refusal_defers_without_latching(
    monkeypatch,
) -> None:
    from contextlib import contextmanager

    from daecore.daemon import quiescence

    _register('ws-a')
    _authority_bytes(workspace_ids=('ws-a',))
    calls: list[str] = []

    @contextmanager
    def _refused(_name, **_kwargs):
        yield False

    monkeypatch.setattr(quiescence, 'background_mutation_unit', _refused)
    observer = ConfigObserver(
        serving=serving_context(),
        baseline_doc=load_authority_document(),
        apply_workspace_policy=lambda scope: calls.append(scope) or True,
        apply_all_workspace_policies=lambda: calls.append('*') or True,
        synchronous=True,
    )

    observer.dispatch_scope('*')

    assert calls == []
    assert observer._pending_scopes == {'*'}
    assert observer._retry_attempts == 0
    assert read_corpus_pause(scope='*') is None


def test_daemon_start_custodies_the_exact_valid_offline_edit(
    monkeypatch,
):
    _register('ws-a')
    payload = _authority_bytes(
        workspace_ids=('ws-a',),
        top_level='# offline operator note',
    )
    monkeypatch.setattr(
        'daecore.config.corpus_revision_is_applied',
        lambda _cfg: True,
    )

    observer = start_config_observer(serving=serving_context())

    assert observer is not None
    assert (home() / 'daecore.toml.last-valid').read_bytes() == payload


@pytest.mark.parametrize(
    ('hard_pending', 'corpus_applied', 'expected_builds'),
    ((False, True, 0), (True, False, 0)),
)
def test_daemon_start_does_not_auto_build_current_or_hard_staged_config(
    monkeypatch, hard_pending, corpus_applied, expected_builds,
):
    _register('ws-a')
    _authority_bytes(workspace_ids=('ws-a',))
    recorder = _Recorder()
    monkeypatch.setattr(
        'daecore.config.hard_refresh_required', lambda _cfg: hard_pending,
    )
    monkeypatch.setattr(
        'daecore.config.corpus_revision_is_applied',
        lambda _cfg: corpus_applied,
    )
    monkeypatch.setattr(
        serving_context().watchers,
        'apply_workspace_policy',
        recorder.apply_workspace_policy,
    )
    monkeypatch.setattr(
        serving_context().watchers,
        'apply_all_workspace_policies',
        recorder.apply_all_workspace_policies,
    )

    observer = start_config_observer(serving=serving_context())
    assert observer is not None
    observer.wait_idle()

    assert recorder.global_builds == expected_builds
    assert recorder.scoped == []


def test_payload_that_advanced_after_confirmation_is_not_marked_as_applied():
    _register('ws-a')
    baseline = _authority_bytes(workspace_ids=('ws-a',))
    recorder = _Recorder()
    observer = _observer(recorder)
    stale = _authority_bytes(
        workspace_ids=('ws-a',),
        stanza_bodies={
            'ws-a': '[workspace."ws-a".ignore]\npatterns = ["*.log"]',
        },
    )
    current = _authority_bytes(
        workspace_ids=('ws-a',),
        stanza_bodies={
            'ws-a': '[workspace."ws-a".ignore]\npatterns = ["*.tmp"]',
        },
    )
    assert stale != current != baseline

    observer._handle_stable_payload(stale)
    _settle(observer)

    assert observer._baseline.stanzas['ws-a'].ignore_patterns == ('*.tmp',)
    assert (home() / 'daecore.toml.last-valid').read_bytes() == current


def test_global_ignore_edit_runs_one_full_build():
    _register('ws-a', 'ws-b')
    _authority_bytes()
    recorder = _Recorder()
    observer = _observer(recorder)

    _authority_bytes(global_ignore=('node_modules/',))
    _settle(observer)

    assert recorder.scoped == []
    assert recorder.global_builds == 1
    queued = [r for r in _receipts() if r['kind'] == 'config_rebuild_queued']
    assert [r['scope'] for r in queued] == ['*']


def test_multi_workspace_change_coalesces_into_one_full_build():
    _register('ws-a', 'ws-b')
    _authority_bytes()
    recorder = _Recorder()
    observer = _observer(recorder)

    _authority_bytes(stanza_bodies={
        'ws-a': '[workspace."ws-a".ignore]\npatterns = ["*.log"]',
        'ws-b': '[workspace."ws-b".ignore]\npatterns = ["*.tmp"]',
    })
    _settle(observer)

    assert recorder.scoped == []
    assert recorder.global_builds == 1


def test_comment_only_save_is_a_semantic_noop_receipt():
    _register('ws-a', 'ws-b')
    payload = _authority_bytes()
    recorder = _Recorder()
    observer = _observer(recorder)

    (home() / 'daecore.toml').write_bytes(
        payload + b'# operator note: reviewed today\n'
    )
    _settle(observer)

    assert recorder.scoped == []
    assert recorder.global_builds == 0
    assert _kinds() == ['config_noop']
    assert (home() / 'daecore.toml.last-valid').read_bytes().endswith(
        b'# operator note: reviewed today\n'
    )


def test_byte_identical_rewrite_is_silent():
    _register('ws-a', 'ws-b')
    payload = _authority_bytes()
    recorder = _Recorder()
    observer = _observer(recorder)

    # Same bytes, new stat identity (mtime bump).
    (home() / 'daecore.toml').write_bytes(payload)
    _settle(observer)

    assert recorder.scoped == []
    assert recorder.global_builds == 0
    assert _kinds() == []


def test_invalid_save_reports_its_repair_and_a_valid_save_applies():
    """Replacement pin for the retired repo-ignore pause: an invalid save of
    ``~/.daecore/daecore.toml`` pauses ALL corpus convergence with a
    required action naming the authority file, and the next valid save
    clears the pause without any operator queue action."""
    _register('ws-a', 'ws-b')
    _authority_bytes()
    recorder = _Recorder()
    observer = _observer(recorder)

    (home() / 'daecore.toml').write_bytes(b'schema_version = 2\nthis is [not toml')
    _settle(observer)

    assert read_corpus_pause(scope='*') is None
    invalid = [r for r in _receipts() if r['kind'] == 'config_invalid']
    assert len(invalid) == 1
    assert invalid[0]['error_class'] == 'AuthorityConfigError'
    assert invalid[0]['level'] == 'error'
    assert 'daecore.toml' in invalid[0]['action_hint']
    assert 'resumes automatically' in invalid[0]['action_hint']
    assert recorder.scoped == [] and recorder.global_builds == 0

    # Only the later, valid save can reconcile the changed policy.
    _authority_bytes(stanza_bodies={
        'ws-b': '[workspace."ws-b".ignore]\npatterns = ["*.bak"]',
    })
    _settle(observer)

    assert read_corpus_pause(scope='*') is None
    assert recorder.scoped == ['ws-b']






def test_missing_stanza_save_is_invalid_not_applied():
    _register('ws-a', 'ws-b')
    _authority_bytes()
    recorder = _Recorder()
    observer = _observer(recorder)

    _authority_bytes(workspace_ids=('ws-a',))  # drops ws-b's stanza
    _settle(observer)

    assert read_corpus_pause(scope='*') is None
    assert 'config_invalid' in _kinds()
    assert recorder.scoped == [] and recorder.global_builds == 0


def test_stanza_registry_transaction_window_revalidates_without_another_save():
    _register('ws-a')
    _authority_bytes(workspace_ids=('ws-a',))
    recorder = _Recorder()
    observer = _observer(recorder)

    # This is the durable order used by intake: stanza, then registry row.
    _authority_bytes(workspace_ids=('ws-a', 'ws-b'))
    _settle(observer, ticks=2)
    assert read_corpus_pause(scope='*') is None
    assert 'config_invalid' in _kinds()

    register_workspace(WorkspaceEntry(
        workspace_id='ws-b',
        display_name='ws-b',
        root_path='C:/p/ws-b',
    ))
    observer.poll()

    assert read_corpus_pause(scope='*') is None
    assert recorder.scoped == ['ws-b']


def test_classification_failure_leaves_valid_save_unconsumed(
    monkeypatch,
):
    from daecore.server import config_observer

    _register('ws-a')
    _authority_bytes(workspace_ids=('ws-a',))
    recorder = _Recorder()
    observer = _observer(recorder)
    real_classify = config_observer.classify_change
    attempts = 0

    def flaky_classify(*args, **kwargs):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise RuntimeError('classification unavailable')
        return real_classify(*args, **kwargs)

    monkeypatch.setattr(config_observer, 'classify_change', flaky_classify)
    _authority_bytes(
        workspace_ids=('ws-a',),
        stanza_bodies={
            'ws-a': '[workspace."ws-a".ignore]\npatterns = ["*.log"]',
        },
    )

    observer.poll()
    with pytest.raises(RuntimeError, match='classification unavailable'):
        observer.poll()

    assert observer._baseline.stanzas['ws-a'].ignore_patterns == ()
    assert recorder.scoped == []

    observer.poll()

    assert attempts == 2
    assert observer._baseline.stanzas['ws-a'].ignore_patterns == ('*.log',)
    assert recorder.scoped == ['ws-a']


def test_loader_invalid_save_is_not_backed_up_or_applied():
    _register('ws-a', 'ws-b')
    original = _authority_bytes()
    recorder = _Recorder()
    observer = _observer(recorder)

    # A misspelt setting is invalid, never ignored.
    (home() / 'daecore.toml').write_bytes(
        original + b'\n[daemon]\nkeep_runing = true\n'
    )
    _settle(observer)

    assert read_corpus_pause(scope='*') is None
    assert 'config_invalid' in _kinds()
    assert not (home() / 'daecore.toml.last-valid').exists()
    assert recorder.scoped == [] and recorder.global_builds == 0


def test_invalid_file_at_startup_is_observed_from_empty_baseline():
    _register('ws-a')
    active = home() / 'daecore.toml'
    active.write_text('schema_version = 2\nthis is [not toml', encoding='utf-8')
    recorder = _Recorder()
    observer = ConfigObserver(
        serving=serving_context(),
        baseline_doc=None,
        apply_workspace_policy=recorder.apply_workspace_policy,
        apply_all_workspace_policies=recorder.apply_all_workspace_policies,
        synchronous=True,
    )

    _settle(observer)

    assert read_corpus_pause(scope='*') is None
    assert 'config_invalid' in _kinds()


def test_daemon_start_on_an_invalid_file_keeps_the_copy_and_pauses_corpus_work(
    monkeypatch,
):
    from daecore.config import resolve_daemon_authority

    _register('ws-a')
    accepted = _authority_bytes(workspace_ids=('ws-a',), top_level='[daemon]\nkeep_running = true')
    (home() / 'daecore.toml.last-valid').write_bytes(accepted)
    _authority_bytes(workspace_ids=('ws-a',), top_level='[daemon]\nkeep_runing = true')
    for rebuild in ('apply_workspace_policy', 'apply_all_workspace_policies'):
        monkeypatch.setattr(
            serving_context().watchers, rebuild,
            lambda *_: pytest.fail('corpus work ran from the recovery copy'),
        )

    config, doc = resolve_daemon_authority()
    observer = start_config_observer(serving=serving_context(), baseline_doc=doc)
    assert observer is not None
    observer.wait_idle()

    assert config.daemon.keep_running is True
    assert read_corpus_pause(scope='*') is None
    assert 'config_invalid' in _kinds()


def test_failed_rebuild_remains_pending_and_retries():
    _register('ws-a')
    _authority_bytes(workspace_ids=('ws-a',))
    attempts: list[str] = []

    def rebuild(scope: str) -> bool:
        attempts.append(scope)
        return len(attempts) > 1

    observer = ConfigObserver(
        serving=serving_context(),
        baseline_doc=load_authority_document(),
        apply_workspace_policy=rebuild,
        apply_all_workspace_policies=lambda: True,
        synchronous=True,
        retry_base_seconds=0,
    )
    _authority_bytes(
        workspace_ids=('ws-a',),
        stanza_bodies={
            'ws-a': '[workspace."ws-a".ignore]\npatterns = ["*.log"]',
        },
    )

    _settle(observer, ticks=2)
    assert attempts == ['ws-a']

    # An unchanged lifecycle tick retries the still-pending scope. The first
    # failed attempt is never mistaken for an applied config revision.
    observer.poll()
    assert attempts == ['ws-a', 'ws-a']


def test_failed_policy_work_retries_without_requiring_a_manual_build():
    _register('ws-a')
    _authority_bytes(workspace_ids=('ws-a',))
    attempts: list[str] = []

    observer = ConfigObserver(
        serving=serving_context(),
        baseline_doc=load_authority_document(),
        apply_workspace_policy=lambda scope: attempts.append(scope) or False,
        apply_all_workspace_policies=lambda: False,
        synchronous=True,
        retry_base_seconds=0,
        max_rebuild_attempts=3,
    )
    _authority_bytes(
        workspace_ids=('ws-a',),
        stanza_bodies={
            'ws-a': '[workspace."ws-a".ignore]\npatterns = ["*.log"]',
        },
    )

    _settle(observer, ticks=2)
    observer.poll()
    observer.poll()
    observer.poll()

    assert attempts == ['ws-a'] * 4
    assert read_corpus_pause(scope='*') is None
    assert 'config_rebuild_paused' not in _kinds()


def test_sync_off_parks_a_failed_retry_until_automatic_sync_resumes():
    from daecore.daemon.sync_policy import replace_sync_policy

    _register('ws-a')
    _authority_bytes(workspace_ids=('ws-a',))
    attempts: list[str] = []

    def rebuild(scope: str) -> bool:
        attempts.append(scope)
        return len(attempts) > 1

    observer = ConfigObserver(
        serving=serving_context(),
        baseline_doc=load_authority_document(),
        apply_workspace_policy=rebuild,
        apply_all_workspace_policies=lambda: True,
        synchronous=True,
        retry_base_seconds=0,
    )
    _authority_bytes(
        workspace_ids=('ws-a',),
        stanza_bodies={
            'ws-a': '[workspace."ws-a".ignore]\npatterns = ["*.log"]',
        },
    )
    _settle(observer, ticks=2)
    assert attempts == ['ws-a']

    replace_sync_policy(automatic=False)
    observer.poll()
    assert attempts == ['ws-a']

    replace_sync_policy(automatic=True)
    observer.poll()
    assert attempts == ['ws-a', 'ws-a']


def test_stable_absence_restores_the_recovery_copy_byte_exact():
    _register('ws-a', 'ws-b')
    _authority_bytes()
    recorder = _Recorder()
    observer = _observer(recorder)

    # One applied save establishes the recovery copy (with a comment to
    # prove byte-exactness of the later restore).
    payload = _authority_bytes(top_level='# authored by the operator')
    _settle(observer)
    assert (home() / 'daecore.toml.last-valid').read_bytes() == payload

    (home() / 'daecore.toml').unlink()
    _settle(observer)

    assert (home() / 'daecore.toml').read_bytes() == payload
    assert 'config_restored' in _kinds()
    assert read_corpus_pause(scope='*') is None
    # Restoration reinstates the applied revision — no rebuild follows.
    restored_index = _kinds().index('config_restored')
    assert 'config_rebuild_queued' not in _kinds()[restored_index:]


def test_observer_custody_uses_the_shared_configuration_writer_boundary(
    monkeypatch,
):
    from contextlib import contextmanager

    from daecore.workspace import config_transaction

    _register('ws-a', 'ws-b')
    _authority_bytes()
    recorder = _Recorder()
    observer = _observer(recorder)
    real_locks = config_transaction.configuration_writer_locks
    entries = 0

    @contextmanager
    def counted_locks():
        nonlocal entries
        entries += 1
        with real_locks():
            yield

    monkeypatch.setattr(
        config_transaction, 'configuration_writer_locks', counted_locks,
    )
    _authority_bytes(stanza_bodies={
        'ws-a': '[workspace."ws-a".ignore]\npatterns = ["*.log"]',
    })

    _settle(observer)

    assert entries == 1
    assert recorder.scoped == ['ws-a']


@pytest.mark.parametrize('race', ['backup-changed', 'active-recreated'])
def test_restore_uses_validated_bytes_and_preserves_a_concurrent_save(monkeypatch, race):
    from daecore.server import config_observer

    _register('ws-a', 'ws-b')
    payload = _authority_bytes(top_level='# validated backup')
    observer = _observer(_Recorder())
    _settle(observer)
    active = home() / 'daecore.toml'
    recovery = home() / 'daecore.toml.last-valid'
    assert recovery.read_bytes() == payload
    active.unlink()
    concurrent = payload + b'# concurrent edit\n'
    validate = config_observer.validate_authority_document
    edited = False

    def edit_after_validation(doc, registry):
        nonlocal edited
        validate(doc, registry)
        if edited:
            return
        edited = True
        if race == 'backup-changed':
            recovery.write_bytes(b'not valid TOML')
        else:
            active.write_bytes(concurrent)

    with monkeypatch.context() as patch:
        patch.setattr(config_observer, 'validate_authority_document', edit_after_validation)
        observer._handle_absent()
    assert active.read_bytes() == (payload if race == 'backup-changed' else concurrent)
    assert read_corpus_pause(scope='*') is None
    if race == 'active-recreated':
        assert 'config_restored' not in _kinds()
        _settle(observer)
        assert recovery.read_bytes() == concurrent


def test_restore_write_failure_latches_custody_instead_of_escaping(
    monkeypatch,
):
    from daecore.server import config_observer

    _register('ws-a', 'ws-b')
    _authority_bytes()
    recorder = _Recorder()
    observer = _observer(recorder)
    payload = _authority_bytes(top_level='# last valid')
    _settle(observer)
    assert (home() / 'daecore.toml.last-valid').read_bytes() == payload

    (home() / 'daecore.toml').unlink()

    def fail_restore(*_args, **_kwargs):
        raise OSError('read only')

    monkeypatch.setattr(
        config_observer,
        'restore_validated_authority',
        fail_restore,
    )

    _settle(observer)

    assert read_corpus_pause(scope='*') is None
    assert 'config_invalid' in _kinds()
    assert not (home() / 'daecore.toml').exists()


def test_both_missing_fails_closed_without_recreating_defaults():
    _register('ws-a', 'ws-b')
    _authority_bytes()
    recorder = _Recorder()
    observer = _observer(recorder)

    (home() / 'daecore.toml').unlink()
    _settle(observer)

    assert read_corpus_pause(scope='*') is None
    assert 'config_invalid' in _kinds()
    assert not (home() / 'daecore.toml').exists()
    assert recorder.scoped == [] and recorder.global_builds == 0


def test_unreadable_authority_pauses_without_restoring_over_it():
    _register('ws-a', 'ws-b')
    payload = _authority_bytes()
    recorder = _Recorder()
    observer = _observer(recorder)
    active = home() / 'daecore.toml'
    active.unlink()
    active.mkdir()

    _settle(observer)

    assert read_corpus_pause(scope='*') is None
    assert 'config_invalid' in _kinds()
    assert active.is_dir()
    assert recorder.scoped == [] and recorder.global_builds == 0

    active.rmdir()
    active.write_bytes(payload)
    _settle(observer)
    assert read_corpus_pause(scope='*') is None


def test_sync_off_validates_and_backs_up_without_rebuilding():
    from daecore.daemon.sync_policy import replace_sync_policy

    _register('ws-a', 'ws-b')
    _authority_bytes()
    replace_sync_policy(automatic=False)
    recorder = _Recorder()
    observer = _observer(recorder)

    _authority_bytes(stanza_bodies={
        'ws-a': '[workspace."ws-a".ignore]\npatterns = ["*.log"]',
    })
    _settle(observer)

    assert recorder.scoped == [] and recorder.global_builds == 0
    kinds = _kinds()
    assert 'config_semantic_change' in kinds
    assert 'config_rebuild_queued' not in kinds
    active = (home() / 'daecore.toml').read_bytes()
    assert (home() / 'daecore.toml.last-valid').read_bytes() == active


def test_disabled_workspace_policy_edit_waits_for_enable_recovery():
    register_workspace(WorkspaceEntry(
        workspace_id='ws-a', display_name='ws-a', root_path='C:/p/ws-a',
        disabled=True,
    ))
    _authority_bytes(workspace_ids=('ws-a',))
    recorder = _Recorder()
    observer = _observer(recorder)

    _authority_bytes(
        workspace_ids=('ws-a',),
        stanza_bodies={
            'ws-a': '[workspace."ws-a".ignore]\npatterns = ["*.log"]',
        },
    )
    _settle(observer)

    assert recorder.scoped == [] and recorder.global_builds == 0
    assert 'config_semantic_change' in _kinds()
    assert 'config_rebuild_queued' not in _kinds()


def test_global_corpus_edit_does_not_build_when_every_workspace_is_disabled():
    register_workspace(WorkspaceEntry(
        workspace_id='ws-a', display_name='ws-a', root_path='C:/p/ws-a',
        disabled=True,
    ))
    _authority_bytes(workspace_ids=('ws-a',))
    recorder = _Recorder()
    observer = _observer(recorder)

    _authority_bytes(workspace_ids=('ws-a',), global_ignore=('*.log',))
    _settle(observer)

    assert recorder.scoped == [] and recorder.global_builds == 0
    assert 'config_semantic_change' in _kinds()
    assert 'config_rebuild_queued' not in _kinds()


def test_a_corpus_change_waits_while_a_refresh_is_owed():
    _register('ws-a', 'ws-b')
    _authority_bytes()
    recorder = _Recorder()
    # The daemon booted with a refresh owed, as after an update that
    # changed a model.
    observer = _observer(recorder, hard_refresh_pending=True)
    observer._hard_refresh_pending_for_document = lambda _doc, _registry: True

    _authority_bytes(
        stanza_bodies={
            'ws-a': '[workspace."ws-a".ignore]\npatterns = ["*.log"]',
        },
    )
    _settle(observer)

    assert recorder.scoped == [] and recorder.global_builds == 0
    change = [r for r in _receipts() if r['kind'] == 'config_semantic_change']
    assert change[-1]['changed_workspaces'] == 1
    assert 'config_rebuild_queued' not in _kinds()


def test_automatic_build_refuses_new_geometry_until_daemon_restart(
    monkeypatch,
):
    from types import SimpleNamespace


    pinned = SimpleNamespace(authority_geometry_hash='boot-geometry')
    requested = SimpleNamespace(authority_geometry_hash='served-geometry')
    monkeypatch.setattr('daecore.config.load_authority_document', lambda: object())
    monkeypatch.setattr(
        'daecore.config.validate_authority_document', lambda _doc, _registry: None,
    )
    monkeypatch.setattr(
        'daecore.config.config_from_authority', lambda _doc, registry: requested,
    )
    monkeypatch.setattr('daecore.config.hard_refresh_required', lambda _cfg: False)
    events = []
    monkeypatch.setattr(watch_events, 'append_reindex_event', events.append)

    assert watch_routing.automatic_corpus_config(pinned, object()) is None
    assert events[-1]['required_action'] == 'daecore restart'


def test_a_parked_corpus_scope_resumes_once_no_refresh_is_owed():
    _register('ws-a')
    _authority_bytes(workspace_ids=('ws-a',))
    recorder = _Recorder()
    observer = _observer(recorder, hard_refresh_pending=True)
    hard = {'pending': True}
    observer._hard_refresh_pending_for_document = (
        lambda _doc, _registry: hard['pending']
    )

    _authority_bytes(
        workspace_ids=('ws-a',),
        stanza_bodies={
            'ws-a': '[workspace."ws-a".ignore]\npatterns = ["*.log"]',
        },
    )
    _settle(observer)
    assert recorder.scoped == []

    # The owed refresh stops applying while the corpus edit is still
    # unapplied; the parked revision must not be lost.
    hard['pending'] = False
    observer.poll()

    assert recorder.scoped == ['ws-a']


def test_completed_manual_refresh_clears_parked_scope_without_rebuild(monkeypatch):
    _register('ws-a')
    _authority_bytes(workspace_ids=('ws-a',))
    recorder = _Recorder()
    observer = _observer(recorder, hard_refresh_pending=True)
    hard = {'pending': True}
    observer._hard_refresh_pending_for_document = (
        lambda _doc, _registry: hard['pending']
    )
    monkeypatch.setattr('daecore.config.corpus_revision_is_applied', lambda _cfg: True)

    _authority_bytes(
        workspace_ids=('ws-a',),
        stanza_bodies={
            'ws-a': '[workspace."ws-a".ignore]\npatterns = ["*.log"]',
        },
    )
    _settle(observer)
    assert recorder.scoped == []

    hard['pending'] = False
    observer.poll()

    assert recorder.scoped == [] and recorder.global_builds == 0
    assert observer._pending_scopes == set()


def test_repo_local_files_never_reach_the_observer(tmp_path):
    """The observer watches exactly one path; repository-local daecore.toml
    and .daecoreignore files are permanently inert."""
    _register('ws-a', 'ws-b')
    _authority_bytes()
    recorder = _Recorder()
    observer = _observer(recorder)

    repo = tmp_path / 'repo'
    repo.mkdir()
    (repo / 'daecore.toml').write_text('schema_version = 1\n', encoding='utf-8')
    (repo / '.daecoreignore').write_text('*.md\n', encoding='utf-8')
    _settle(observer)

    assert recorder.scoped == [] and recorder.global_builds == 0
    assert _kinds() == []


def test_a_paused_rebuild_names_its_workspace_and_never_waits_on_the_name(monkeypatch):
    # The pause message names the workspace a person knows; a registry that
    # cannot be read leaves the name unknown and still reports the pause.
    from daecore.server import scoping
    from daecore.workspace.registry import RegistryRenameRequiredError

    register_workspace(WorkspaceEntry(workspace_id='ws-a', display_name='Atlas', root_path='C:/p/ws-a'))
    def refuse_store(*_args, **_kwargs):
        pytest.fail('a watcher label opened canonical memory')

    monkeypatch.setattr('daecore.memory.store.MemoryStore', refuse_store)
    assert scoping.workspace_label('ws-a') == 'Atlas'

    def refuse():
        raise RegistryRenameRequiredError('rename config.toml to daecore.toml')

    monkeypatch.setattr(scoping, 'load_registry_or_none', refuse)
    assert scoping.workspace_label('ws-a') == 'Unknown project'
