"""Durable corpus-watcher pause and shutdown contracts."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from daecore import storage


def test_corpus_pause_is_durable_idempotent_and_clearable(monkeypatch, tmp_path):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    from daecore.server.watcher_state import (
        clear_corpus_pause,
        latch_corpus_pause,
        read_corpus_pause,
    )

    assert latch_corpus_pause(
        scope='ws-a',
        reason='passage_geometry_drift',
        detail='old geometry',
        required_action='daecore refresh --all',
    ) is True
    first = read_corpus_pause(scope='ws-a')
    assert first is not None
    assert first.scope == 'ws-a'
    assert first.reason == 'passage_geometry_drift'
    assert first.required_action == 'daecore refresh --all'

    assert latch_corpus_pause(
        scope='ws-a',
        reason='passage_geometry_drift',
        detail='new duplicate detail',
        required_action='daecore refresh --all',
    ) is False
    assert read_corpus_pause(scope='ws-a') == first
    assert json.loads((tmp_path / 'watcher-state.json').read_text())['schema_version'] == 2

    assert clear_corpus_pause(scope='ws-a') is True
    assert read_corpus_pause(scope='ws-a') is None
    assert clear_corpus_pause(scope='ws-a') is False


def test_corpus_pauses_are_isolated_by_workspace_scope(monkeypatch, tmp_path):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    from daecore.server.watcher_state import (
        clear_corpus_pause,
        latch_corpus_pause,
        read_corpus_pause,
        read_corpus_pauses,
    )

    for scope in ('ws-a', 'ws-b'):
        assert latch_corpus_pause(
            scope=scope,
            reason='workspace_policy_changed',
            detail=f'{scope} ignore policy changed',
            required_action='daecore refresh --all',
        )

    assert read_corpus_pause(scope='ws-a').scope == 'ws-a'
    assert read_corpus_pause(scope='ws-b').scope == 'ws-b'
    assert tuple(pause.scope for pause in read_corpus_pauses()) == ('ws-a', 'ws-b')

    assert clear_corpus_pause(scope='ws-a') is True
    assert read_corpus_pause(scope='ws-a') is None
    assert read_corpus_pause(scope='ws-b') is not None
    assert clear_corpus_pause() is True
    assert read_corpus_pauses() == ()


def test_stop_file_watchers_stops_both_observers_and_closes_queues(monkeypatch):
    from daecore.server import watcher

    corpus = SimpleNamespace(stop=Mock(), join=Mock())
    native = SimpleNamespace(stop=Mock(), join=Mock())
    monkeypatch.setattr(watcher._state, '_watcher_observer', corpus)
    monkeypatch.setattr(watcher._state, '_native_watcher_observer', native)
    monkeypatch.setattr(watcher._state, '_watcher_started', True)
    monkeypatch.setattr(watcher._state, '_native_watcher_started', True)
    close = Mock()
    monkeypatch.setattr(watcher, '_close_change_queues', close)

    watcher._stop_file_watchers()

    corpus.stop.assert_called_once_with()
    corpus.join.assert_called_once()
    native.stop.assert_called_once_with()
    native.join.assert_called_once()
    close.assert_called_once_with(drain=True)
    assert watcher._state._watcher_observer is None
    assert watcher._state._native_watcher_observer is None
    assert watcher._state._watcher_started is False
    assert watcher._state._native_watcher_started is False


def test_queue_exhaustion_receipts_name_the_exact_manual_recovery(monkeypatch):
    from daecore.server import watcher

    events = []
    monkeypatch.setattr(watcher, '_append_reindex_event', events.append)

    watcher._corpus_queue_exhausted('ws-a', 3, 'permanent parse failure')
    watcher._native_queue_exhausted('C:/native', 3, 'source unavailable')

    assert 'daecore refresh' in events[0]['error']
    assert 'refresh --all' not in events[0]['error']
    # Only a restart can re-arm a blocked native scope: the queue is
    # in-process state, and fence refusals defer rather than exhaust, so
    # reaching this receipt means the sync itself failed repeatedly.
    assert 'daecore restart' in events[1]['error']


def test_geometry_drift_latches_once_and_future_events_do_not_retry(
    monkeypatch, tmp_path,
):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    from daecore.server import watcher
    from daecore.server.watcher_state import read_corpus_pause

    config = SimpleNamespace(repo_root=tmp_path, workspace_id='ws-a')
    events = []
    with (
        patch.object(watcher, '_config_for_event_path', return_value=config),
        patch.object(watcher, '_corpus_event_route', return_value='declared'),
        patch(
            'daecore.retrieval.indexer.delta_update_for_file',
            side_effect=storage.PassageGeometryMismatchError('geometry changed'),
        ) as delta,
        patch.object(watcher, '_append_reindex_event', side_effect=events.append),
    ):
        from daecore.server.change_queue import QueueOutcome

        assert watcher._apply_delta_event(tmp_path / 'docs.md') is True
        assert watcher._apply_corpus_queued_event(
            str(tmp_path / 'other.md'), 'ws-a', config,
        ) is QueueOutcome.DROP

    assert delta.call_count == 1
    assert [event['kind'] for event in events] == ['watcher_paused']
    pause = read_corpus_pause()
    assert pause is not None
    assert pause.reason == 'passage_geometry_drift'
    assert pause.required_action == 'daecore refresh --all'


def test_overflow_recovery_consumes_but_does_not_claim_success_after_delta_pause(
    monkeypatch, tmp_path,
):
    """A geometry latch consumes the event but does not complete a rescan."""
    from daecore.server import watcher

    config = SimpleNamespace()
    events = []
    with (
        patch.object(watcher, '_workspace_inventory_paths', return_value=[tmp_path / 'a.md']),
        patch.object(watcher, '_apply_delta_event', return_value=True),
        patch(
            'daecore.server.watcher_state.read_corpus_pause',
            return_value=SimpleNamespace(reason='passage_geometry_drift'),
        ),
        patch.object(watcher, '_append_reindex_event', side_effect=events.append),
        patch(
            'daecore.daemon.maintenance.quiescence.background_mutation_unit'
        ) as admission,
    ):
        admission.return_value.__enter__.return_value = True
        admission.return_value.__exit__.return_value = False
        from daecore.server.change_queue import QueueOutcome

        assert watcher._recover_corpus_scope('ws-a', config) is QueueOutcome.DROP

    assert not any(event['kind'] == 'watcher_recovered' for event in events)


def test_overflow_recovery_requeues_only_transient_delta_failures(tmp_path):
    from daecore.server import watcher

    config = SimpleNamespace()
    with (
        patch.object(watcher, '_workspace_inventory_paths', return_value=[tmp_path / 'a.md']),
        patch.object(watcher, '_apply_delta_event', return_value=False),
        patch(
            'daecore.daemon.maintenance.quiescence.background_mutation_unit'
        ) as admission,
    ):
        admission.return_value.__enter__.return_value = True
        admission.return_value.__exit__.return_value = False
        from daecore.server.change_queue import QueueRetry

        outcome = watcher._recover_corpus_scope('ws-a', config)
    assert isinstance(outcome, QueueRetry)
    assert outcome.payload.paths == (tmp_path / 'a.md',)


def test_overflow_recovery_continues_after_one_bad_file(tmp_path):
    from daecore.server import watcher
    from daecore.server.change_queue import QueueOutcome, QueueRetry

    config = SimpleNamespace()
    paths = [tmp_path / 'bad.md', tmp_path / 'good.md']
    with (
        patch.object(watcher, '_workspace_inventory_paths', return_value=paths),
        patch.object(
            watcher, '_apply_delta_event', side_effect=[False, True, True],
        ) as apply,
        patch(
            'daecore.server.watcher_state.read_corpus_pause', return_value=None,
        ),
        patch(
            'daecore.daemon.maintenance.quiescence.background_mutation_unit'
        ) as admission,
    ):
        admission.return_value.__enter__.return_value = True
        admission.return_value.__exit__.return_value = False
        first = watcher._recover_corpus_scope('ws-a', config)
        assert isinstance(first, QueueRetry)
        assert first.payload.paths == (paths[0],)
        assert watcher._recover_corpus_scope('ws-a', first.payload) is QueueOutcome.APPLIED

    assert [call.args[0] for call in apply.call_args_list] == [
        paths[0], paths[1], paths[0],
    ]


def test_native_overflow_recovery_is_scoped_and_never_claims_failed_sync(tmp_path):
    from daecore.server import watcher
    from daecore.server.change_queue import QueueOutcome

    source = object()
    events = []
    with (
        patch.object(watcher, '_apply_native_memory_event', return_value=False) as sync,
        patch.object(watcher, '_append_reindex_event', side_effect=events.append),
        patch(
            'daecore.daemon.maintenance.quiescence.background_mutation_unit'
        ) as admission,
    ):
        admission.return_value.__enter__.return_value = True
        admission.return_value.__exit__.return_value = False
        outcome = watcher._recover_native_scope(str(tmp_path), source)

    assert outcome is QueueOutcome.RETRY
    sync.assert_called_once_with(Path(tmp_path), source)
    assert not any(event['kind'] == 'native_watcher_recovered' for event in events)


def test_deliberate_disable_drops_buffered_change_instead_of_retrying(monkeypatch):
    from daecore.server import watcher
    from daecore.server.change_queue import QueueOutcome

    monkeypatch.setattr(
        'daecore.sentinel.lifecycle.sentinel_state',
        lambda **_kwargs: 'disabled',
    )
    with patch(
        'daecore.daemon.maintenance.quiescence.background_mutation_unit'
    ) as admission:
        admission.return_value.__enter__.return_value = False
        admission.return_value.__exit__.return_value = False
        outcome = watcher._apply_native_queued_event(
            'native.md', 'native-source', object(),
        )

    assert outcome is QueueOutcome.DROP


def test_dead_observer_clears_reported_watch_coverage(monkeypatch):
    from daecore.server import watcher

    observer = SimpleNamespace(is_alive=lambda: False)
    monkeypatch.setattr(watcher._state, '_watcher_started', True)
    monkeypatch.setattr(watcher._state, '_watcher_observer', observer)
    monkeypatch.setattr(watcher._state, '_watcher_watch_count', 3)
    monkeypatch.setattr(watcher._state._lifecycle_stopping, 'is_set', lambda: False)
    monkeypatch.setattr(watcher, '_append_watcher_failed', Mock())

    watcher._watcher_supervisor(observer)

    assert watcher._state._watcher_started is False
    assert watcher._state._watcher_observer is None
    assert watcher._state._watcher_watch_count == 0


def test_successful_full_build_clears_a_prior_corpus_pause(monkeypatch, tmp_path):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    from daecore.retrieval import indexer
    from daecore.server.watcher_state import latch_corpus_pause, read_corpus_pause

    latch_corpus_pause(
        scope='ws-a',
        reason='passage_geometry_drift',
        detail='old geometry',
        required_action='daecore refresh --all',
    )
    registry = SimpleNamespace(workspaces=[object()])
    config = SimpleNamespace(index_path=tmp_path / 'index.db')
    with (
        patch(
            'daecore.storage.index_generations.generation_lease'
        ) as generation_lease,
        patch.object(
            indexer, '_build_global_index_leased', return_value={'ok': True},
        ),
        patch.object(indexer, '_record_last_index_duration'),
    ):
        generation_lease.return_value.__enter__.return_value = None
        generation_lease.return_value.__exit__.return_value = False
        result = indexer.build_global_index(config, registry)

    assert result['ok'] is True
    assert read_corpus_pause() is None


def test_incomplete_full_publication_keeps_corpus_pause(monkeypatch, tmp_path):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    from daecore.retrieval import indexer
    from daecore.server.watcher_state import latch_corpus_pause, read_corpus_pause

    latch_corpus_pause(
        scope='ws-a',
        reason='passage_geometry_drift',
        detail='old geometry',
        required_action='daecore refresh --all',
    )
    config = SimpleNamespace(index_path=tmp_path / 'index.db')
    with (
        patch('daecore.storage.index_generations.generation_lease') as lease,
        patch.object(
            indexer,
            '_build_global_index_leased',
            return_value={'publication_incomplete': 'sources did not settle'},
        ),
    ):
        lease.return_value.__enter__.return_value = None
        lease.return_value.__exit__.return_value = False
        indexer.build_global_index(config, SimpleNamespace(workspaces=[object()]))

    assert read_corpus_pause(scope='ws-a') is not None


def test_persistently_failing_subset_is_dropped_with_a_give_up_receipt(tmp_path):
    """One unparseable file must never block live updates for its workspace.

    A narrowed recovery that makes NO progress on a proper subset of the
    inventory gives up on exactly those paths — visible error receipt,
    QueueOutcome.DROP — instead of marching the scope into blocked.
    """
    from daecore.server import watcher
    from daecore.server.change_queue import QueueOutcome, QueueRetry

    config = SimpleNamespace()
    paths = [tmp_path / 'bad.md', tmp_path / 'good.md']
    events = []
    with (
        patch.object(watcher, '_workspace_inventory_paths', return_value=paths),
        patch.object(
            watcher, '_apply_delta_event', side_effect=[False, True, False],
        ),
        patch('daecore.server.watcher_state.read_corpus_pause', return_value=None),
        patch.object(watcher, '_append_reindex_event', side_effect=events.append),
        patch(
            'daecore.daemon.maintenance.quiescence.background_mutation_unit'
        ) as admission,
    ):
        admission.return_value.__enter__.return_value = True
        admission.return_value.__exit__.return_value = False
        first = watcher._recover_corpus_scope('ws-a', config)
        assert isinstance(first, QueueRetry)
        assert first.payload.paths == (paths[0],)

        second = watcher._recover_corpus_scope('ws-a', first.payload)

    assert second is QueueOutcome.DROP
    give_up = [e for e in events if 'gave up' in str(e.get('error', ''))]
    assert len(give_up) == 1
    assert 'bad.md' in give_up[0]['error']
    assert 'stays live' in give_up[0]['error']


def test_whole_inventory_failure_keeps_retrying_toward_blocked(tmp_path):
    """Every path failing is a scope-level cause, not a bad-file cause.

    The narrowed set equals the inventory, so recovery must keep returning
    RETRY (the queue escalates to the visible blocked state) rather than
    silently dropping the whole workspace's backlog.
    """
    from daecore.server import watcher
    from daecore.server.change_queue import QueueRetry

    config = SimpleNamespace()
    paths = [tmp_path / 'a.md', tmp_path / 'b.md']
    with (
        patch.object(watcher, '_workspace_inventory_paths', return_value=paths),
        patch.object(watcher, '_apply_delta_event', return_value=False),
        patch('daecore.server.watcher_state.read_corpus_pause', return_value=None),
        patch.object(watcher, '_append_reindex_event'),
        patch(
            'daecore.daemon.maintenance.quiescence.background_mutation_unit'
        ) as admission,
    ):
        admission.return_value.__enter__.return_value = True
        admission.return_value.__exit__.return_value = False
        first = watcher._recover_corpus_scope('ws-a', config)
        assert isinstance(first, QueueRetry)
        second = watcher._recover_corpus_scope('ws-a', first.payload)

    assert isinstance(second, QueueRetry)
    assert second.payload.paths == tuple(paths)


def test_refused_admission_defers_unless_positively_disabled(monkeypatch):
    """Fences and unreadable sentinels defer; only a real disable drops."""
    import daecore.sentinel.lifecycle as lifecycle
    from daecore.server import watcher
    from daecore.server.change_queue import QueueOutcome

    monkeypatch.setattr(lifecycle, 'sentinel_state', lambda scope: 'disabled')
    assert watcher._refused_queue_outcome() is QueueOutcome.DROP

    monkeypatch.setattr(lifecycle, 'sentinel_state', lambda scope: 'enabled')
    assert watcher._refused_queue_outcome() is QueueOutcome.DEFER

    def _raise(scope):
        raise OSError('sentinel unreadable')

    monkeypatch.setattr(lifecycle, 'sentinel_state', _raise)
    assert watcher._refused_queue_outcome() is QueueOutcome.DEFER


def test_unblock_probe_reacts_only_to_a_published_generation(monkeypatch):
    """The re-arm signal is the pointer generation NUMBER.

    An in-place delta write (changed database stat, same generation) must not
    unblock; an unreadable identity recorded at block time arms a baseline on
    the first readable probe and unblocks only on a LATER publish.
    """
    from daecore.server import _state, watcher

    unblocks = []
    queue = SimpleNamespace(unblock_scope=lambda scope: (unblocks.append(scope), True)[1])
    events = []
    monkeypatch.setattr(watcher, '_append_reindex_event', events.append)

    generation = {'value': 7}
    monkeypatch.setattr(
        watcher, '_corpus_index_identity', lambda: generation['value'],
    )
    with _state._change_queues_lock:
        _state._corpus_blocked_identities.clear()
        _state._corpus_blocked_identities['ws-a'] = 7
    try:
        # Same generation (any number of in-place deltas): no unblock.
        watcher._maybe_unblock_corpus_scope(queue, 'ws-a')
        assert unblocks == []

        # A published generation: unblock with a visible receipt.
        generation['value'] = 8
        watcher._maybe_unblock_corpus_scope(queue, 'ws-a')
        assert unblocks == ['ws-a']
        assert [e['kind'] for e in events] == ['watcher_unblocked']

        # Unreadable at block time: first readable probe only ARMS.
        with _state._change_queues_lock:
            _state._corpus_blocked_identities['ws-b'] = None
        watcher._maybe_unblock_corpus_scope(queue, 'ws-b')
        assert unblocks == ['ws-a']
        with _state._change_queues_lock:
            assert _state._corpus_blocked_identities['ws-b'] == 8
        generation['value'] = 9
        watcher._maybe_unblock_corpus_scope(queue, 'ws-b')
        assert unblocks == ['ws-a', 'ws-b']
    finally:
        with _state._change_queues_lock:
            _state._corpus_blocked_identities.clear()


def test_merged_concurrent_path_survives_its_first_failure(tmp_path):
    """A path merged into a narrowed retry mid-recovery has failed at most
    once — only paths failing TWO consecutive authoritative passes are given
    up, so the merged path keeps its retry while the twice-failed one is
    dropped with the receipt."""
    from daecore.server import watcher
    from daecore.server.change_queue import QueueRetry

    bad = tmp_path / 'bad.md'
    fresh = tmp_path / 'fresh.md'
    payload = watcher._CorpusRecoveryRequest(
        config=SimpleNamespace(),
        paths=(bad, fresh),
        inventory_count=5,
        retried=(bad,),
    )
    events = []
    with (
        patch.object(watcher, '_apply_delta_event', return_value=False),
        patch('daecore.server.watcher_state.read_corpus_pause', return_value=None),
        patch.object(watcher, '_append_reindex_event', side_effect=events.append),
        patch(
            'daecore.daemon.maintenance.quiescence.background_mutation_unit'
        ) as admission,
    ):
        admission.return_value.__enter__.return_value = True
        admission.return_value.__exit__.return_value = False
        outcome = watcher._recover_corpus_scope('ws-a', payload)

    assert isinstance(outcome, QueueRetry)
    assert outcome.payload.paths == (fresh,)
    assert outcome.payload.retried == (fresh,)
    give_up = [e for e in events if 'gave up' in str(e.get('error', ''))]
    assert len(give_up) == 1
    assert 'bad.md' in give_up[0]['error']
    assert 'fresh.md' not in give_up[0]['error']


def test_replay_failures_are_durable_and_cleared_by_scoped_publication(
    monkeypatch, tmp_path,
):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    from daecore.server.watcher_state import (
        clear_corpus_pause,
        latch_corpus_pause,
        read_corpus_pause,
        read_policy_replay_failures,
        record_policy_replay_failure,
    )

    assert latch_corpus_pause(
        scope='ws-a',
        reason='workspace_policy_changed',
        detail='policy changed',
        required_action='daecore refresh',
    )
    assert record_policy_replay_failure('ws-a', 'RuntimeException: OOM') == 1
    assert record_policy_replay_failure('ws-a', 'RuntimeException: OOM') == 2
    record = read_policy_replay_failures()['ws-a']
    assert record.count == 2
    assert 'OOM' in record.detail
    assert record.last_at

    # A pause write must PRESERVE the failure records riding the same file.
    assert latch_corpus_pause(
        scope='ws-b',
        reason='workspace_policy_changed',
        detail='other workspace',
        required_action='daecore refresh',
    )
    assert read_policy_replay_failures()['ws-a'].count == 2

    # The completed scoped publication clears BOTH the pause and the count.
    assert clear_corpus_pause(scope='ws-a') is True
    assert read_corpus_pause(scope='ws-a') is None
    assert 'ws-a' not in read_policy_replay_failures()
    assert read_corpus_pause(scope='ws-b') is not None

    # The unscoped clear (full refresh) removes everything.
    assert record_policy_replay_failure('ws-b', 'withheld: empty') == 1
    assert clear_corpus_pause() is True
    assert read_policy_replay_failures() == {}


def test_replay_failure_read_tolerates_junk_and_missing_key(
    monkeypatch, tmp_path,
):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    from daecore.server.watcher_state import (
        read_policy_replay_failures,
        watcher_state_path,
    )

    # Absent file and legacy files without the key both read as empty.
    assert read_policy_replay_failures() == {}
    watcher_state_path().write_text(
        json.dumps({'schema_version': 2, 'corpus_pauses': {}}),
        encoding='utf-8',
    )
    assert read_policy_replay_failures() == {}

    # Junk throttle state degrades to empty — it must never block the
    # strict pause writers sharing the file.
    watcher_state_path().write_text(
        json.dumps({
            'schema_version': 2,
            'corpus_pauses': {},
            'policy_replay_failures': {'ws-a': 'not-a-dict', 'ws-b': {'count': 'x'}},
        }),
        encoding='utf-8',
    )
    failures = read_policy_replay_failures()
    assert 'ws-a' not in failures
    assert failures['ws-b'].count == 0


def test_startup_replay_blocks_scope_after_repeated_failures(
    monkeypatch, tmp_path,
):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    from daecore.server import watcher
    from daecore.server.watcher_state import (
        latch_corpus_pause,
        record_policy_replay_failure,
    )

    repo = tmp_path / 'repo'
    repo.mkdir()
    config = SimpleNamespace(repo_root=str(repo), workspace_id='ws-a')
    monkeypatch.setattr(watcher, '_workspace_config_map', lambda: {'ws-a': config})
    monkeypatch.setattr(
        'daecore.retrieval.indexer.files_changed_since_indexed',
        lambda _config: [],
    )
    events = []
    monkeypatch.setattr(watcher, '_append_reindex_event', events.append)

    assert latch_corpus_pause(
        scope='ws-a',
        reason='workspace_policy_changed',
        detail='policy changed',
        required_action='daecore refresh',
    )

    # Below the cap: the replay still injects the policy path.
    record_policy_replay_failure('ws-a', 'RuntimeException: OOM')
    paths = watcher._startup_changed_paths(config)
    assert any(path.name == '.daecoreignore' for path in paths)
    assert events == []

    # At the cap: the scope blocks with a durable event instead of another
    # full rebuild per daemon boot.
    record_policy_replay_failure('ws-a', 'RuntimeException: OOM')
    record_policy_replay_failure('ws-a', 'RuntimeException: OOM')
    paths = watcher._startup_changed_paths(config)
    assert paths == []
    blocked = [e for e in events if e.get('kind') == 'watcher_replay_blocked']
    assert len(blocked) == 1
    assert blocked[0]['scope'] == 'ws-a'
    assert blocked[0]['attempts'] == 3


def test_policy_rebuild_preemption_is_not_a_replay_failure(monkeypatch, tmp_path):
    import dataclasses

    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    from daecore.retrieval import indexer
    from daecore.retrieval.build.vectors import BuildCancelled
    from daecore.server import watcher
    from daecore.server.watcher_state import read_policy_replay_failures

    @dataclasses.dataclass(frozen=True)
    class _Cfg:
        workspace_id: str
        index_path: str
        is_global: bool
        repo_root: str
        embedder_model: str

    entry = SimpleNamespace(workspace_id='ws-a')
    registry = SimpleNamespace(get=lambda scope: entry)
    global_config = _Cfg(
        workspace_id='',
        index_path=str(tmp_path / 'index.db'),
        is_global=True,
        repo_root=str(tmp_path),
        embedder_model='m',
    )
    fresh = _Cfg(
        workspace_id='ws-a',
        index_path=str(tmp_path / 'ws.db'),
        is_global=False,
        repo_root=str(tmp_path),
        embedder_model='m',
    )
    monkeypatch.setattr(watcher, '_cached_registry', lambda: registry)
    monkeypatch.setattr(watcher, '_get_config', lambda: global_config)
    monkeypatch.setattr(
        indexer, '_resolve_workspace_config',
        lambda _entry, **_kwargs: fresh,
    )

    def _yielding_build(*_args, **_kwargs):
        raise BuildCancelled('build cancelled; candidate remains resumable')

    monkeypatch.setattr(indexer, 'build_workspace_index', _yielding_build)
    events = []
    monkeypatch.setattr(watcher, '_append_reindex_event', events.append)

    assert watcher._rebuild_workspace_for_policy_change('ws-a', fresh) is False

    # Preemption is deliberate yielding, never a failure: the boot-replay
    # throttle must not count it, and the durable event names what happened.
    assert read_policy_replay_failures() == {}
    kinds = [event.get('kind') for event in events]
    assert kinds == ['watcher_rebuild_preempted']
