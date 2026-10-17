"""Corpus pause publication and watcher admission."""
from types import SimpleNamespace
from unittest.mock import patch

from daecore.server import watch_routing


def test_registry_routing_memo_refuses_a_retired_file_that_appears(tmp_path, monkeypatch):
    from daecore.server.watcher import WatcherService

    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    (tmp_path / 'workspaces.toml').write_bytes(b'registry_version = 3\n')
    watcher = WatcherService(SimpleNamespace())
    # An absent workspace needs no readmission; this also primes routing's memo.
    assert watcher.readmission_failed('ws-absent', 1) is True
    (tmp_path / 'config.toml').write_bytes(b'registry_version = 3\n')

    assert watcher.readmission_failed('ws-absent', 1) is False


def test_successful_full_build_clears_a_prior_corpus_pause(monkeypatch, tmp_path):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    from daecore.corpus_pause import latch_corpus_pause, read_corpus_pause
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
        result = global_build.build_global_index(config, registry)

    assert result['ok'] is True
    assert read_corpus_pause() is None


def test_incomplete_full_publication_keeps_corpus_pause(monkeypatch, tmp_path):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    from daecore.corpus_pause import latch_corpus_pause, read_corpus_pause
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
        global_build.build_global_index(config, SimpleNamespace(workspaces=[object()]))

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
