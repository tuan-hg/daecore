"""Durable pause storage and the full-build publication boundary."""
import json
from types import SimpleNamespace
from unittest.mock import patch

from daecore.server import watch_routing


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
            reason='passage_geometry_drift',
            detail=f'{scope} geometry changed',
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


def test_successful_full_build_clears_a_prior_corpus_pause(monkeypatch, tmp_path):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    from daecore.retrieval.build import global_build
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
            'daecore.storage.index.generations.generation_lease'
        ) as generation_lease,
        patch.object(
            global_build, '_build_global_index_leased', return_value={'ok': True},
        ),
        patch.object(global_build, '_record_last_index_duration'),
    ):
        generation_lease.return_value.__enter__.return_value = None
        generation_lease.return_value.__exit__.return_value = False
        result = global_build.build_global_index(config, registry)

    assert result['ok'] is True
    assert read_corpus_pause() is None


def test_incomplete_full_publication_keeps_corpus_pause(monkeypatch, tmp_path):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    from daecore.retrieval.build import global_build
    from daecore.server.watcher_state import latch_corpus_pause, read_corpus_pause

    latch_corpus_pause(
        scope='ws-a',
        reason='passage_geometry_drift',
        detail='old geometry',
        required_action='daecore refresh --all',
    )
    config = SimpleNamespace(index_path=tmp_path / 'index.db')
    with (
        patch('daecore.storage.index.generations.generation_lease') as lease,
        patch.object(
            global_build,
            '_build_global_index_leased',
            return_value={'publication_incomplete': 'sources did not settle'},
        ),
    ):
        lease.return_value.__enter__.return_value = None
        lease.return_value.__exit__.return_value = False
        global_build.build_global_index(config, SimpleNamespace(workspaces=[object()]))

    assert read_corpus_pause(scope='ws-a') is not None


def test_refused_admission_defers_unless_positively_disabled(monkeypatch):
    """Fences and unreadable sentinels defer; only a real disable drops."""
    import daecore.enablement as lifecycle
    from daecore.server.change_queue import QueueOutcome

    monkeypatch.setattr(lifecycle, 'sentinel_state', lambda scope: 'disabled')
    assert watch_routing._refused_queue_outcome() is QueueOutcome.DROP

    monkeypatch.setattr(lifecycle, 'sentinel_state', lambda scope: 'enabled')
    assert watch_routing._refused_queue_outcome() is QueueOutcome.DEFER

    def _raise(scope):
        raise OSError('sentinel unreadable')

    monkeypatch.setattr(lifecycle, 'sentinel_state', _raise)
    assert watch_routing._refused_queue_outcome() is QueueOutcome.DEFER
