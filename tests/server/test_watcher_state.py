"""Corpus pause publication and watcher admission."""
from types import SimpleNamespace
from unittest.mock import patch

from daecore.server import watch_routing


def test_an_edit_waits_out_a_retired_registry_file_and_then_applies(watched_corpus, monkeypatch):
    from watchdog.events import FileModifiedEvent

    from daecore.paths import home
    from daecore.retrieval import delta as delta_module
    from tests._helpers.watching import wait_for

    applied = []

    def delta(_config, path, **_kwargs):
        applied.append(path.read_text(encoding='utf-8'))
        return {'action': 'modified', 'source_path': f'docs/{path.name}', 'inserted': 1, 'deleted': 0,
                'unchanged': 0, 'chunk_count': 1}

    monkeypatch.setattr(delta_module, 'delta_update_for_file', delta)
    note = watched_corpus.root / 'docs' / 'note.md'
    note.write_text('first', encoding='utf-8')
    # Routing this edit remembers the registry it read.
    watched_corpus.emit(FileModifiedEvent(str(note)))
    wait_for(lambda: applied == ['first'])
    retired = home() / 'config.toml'
    retired.write_bytes(b'registry_version = 3\n')
    try:
        note.write_text('second', encoding='utf-8')
        watched_corpus.emit(FileModifiedEvent(str(note)))
        # The remembered registry must not hide the refusal: nothing is queued or applied.
        queue = watched_corpus.serving.watchers.snapshot()['corpus']
        assert (queue['queue_depth'], queue['inflight'], applied) == (0, 0, ['first'])
    finally:
        retired.unlink()
    # With the file gone, the daemon's maintenance ticks deliver the edit it kept; nothing is emitted again.
    wait_for(lambda: watched_corpus.serving.watchers.reconcile_corpus() or applied == ['first', 'second'])


def test_successful_full_build_clears_a_prior_corpus_pause(monkeypatch, tmp_path):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    from daecore.corpus_pause import latch_corpus_pause, read_corpus_pause
    from daecore.retrieval import rebuild
    from daecore.retrieval.build import global_build
    from daecore.storage.index import connections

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
            global_build, 'build_global_index_leased', return_value={'ok': True},
        ),
        patch.object(connections, 'open_db', side_effect=OSError('metadata unavailable')),
    ):
        generation_lease.return_value.__enter__.return_value = None
        generation_lease.return_value.__exit__.return_value = False
        result = rebuild.build_global_index(config, registry)

    assert result['ok'] is True
    assert read_corpus_pause() is None


def test_incomplete_full_publication_keeps_corpus_pause(monkeypatch, tmp_path):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    from daecore.corpus_pause import latch_corpus_pause, read_corpus_pause
    from daecore.retrieval import rebuild
    from daecore.retrieval.build import global_build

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
            'build_global_index_leased',
            return_value={'publication_incomplete': 'sources did not settle'},
        ),
    ):
        lease.return_value.__enter__.return_value = None
        lease.return_value.__exit__.return_value = False
        rebuild.build_global_index(config, SimpleNamespace(workspaces=[object()]))

    assert read_corpus_pause(scope='ws-a') is not None


def test_refused_admission_defers_unless_positively_disabled(monkeypatch):
    """Fences and unreadable sentinels defer; only a real disable drops."""
    import daecore.enablement as lifecycle
    from daecore.server.change_queue import QueueOutcome

    monkeypatch.setattr(lifecycle, 'sentinel_state', lambda scope: 'disabled')
    assert watch_routing.refused_queue_outcome() is QueueOutcome.DROP

    monkeypatch.setattr(lifecycle, 'sentinel_state', lambda scope: 'enabled')
    assert watch_routing.refused_queue_outcome() is QueueOutcome.DEFER

    def _raise(scope):
        raise OSError('sentinel unreadable')

    monkeypatch.setattr(lifecycle, 'sentinel_state', _raise)
    assert watch_routing.refused_queue_outcome() is QueueOutcome.DEFER
