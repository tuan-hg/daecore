"""Corpus pause publication and watcher admission."""
import pytest

from daecore.server.watch import routing as watch_routing


def test_an_edit_waits_out_a_retired_registry_file_and_then_applies(watched_corpus, monkeypatch):
    from hashlib import sha256

    from watchdog.events import FileModifiedEvent

    from daecore.paths import home
    from tests._helpers.watching import wait_for

    def stored():
        row = watched_corpus.file('docs/note.md')
        return row and row.verdict_fingerprint

    note = watched_corpus.root / 'docs' / 'note.md'
    note.write_bytes(b'first')
    watched_corpus.emit(FileModifiedEvent(str(note)))
    wait_for(lambda: stored() == sha256(b'first').hexdigest())
    wait_for(lambda: watched_corpus.serving.watchers.snapshot()['corpus']['inflight'] == 0)
    retired = home() / 'config.toml'
    retired.write_bytes(b'registry_version = 3\n')
    try:
        note.write_text('second', encoding='utf-8')
        watched_corpus.emit(FileModifiedEvent(str(note)))
        # The remembered registry must not hide the refusal: nothing is queued or applied.
        queue = watched_corpus.serving.watchers.snapshot()['corpus']
        assert (queue['queue_depth'], queue['inflight']) == (0, 0)
        assert stored() == sha256(b'first').hexdigest()
    finally:
        retired.unlink()
    # With the file gone, the daemon's maintenance ticks deliver the edit it kept; nothing is emitted again.
    wait_for(lambda: watched_corpus.serving.watchers.reconcile_corpus() or stored() == sha256(b'second').hexdigest())


@pytest.mark.parametrize('completed', [True, False], ids=['complete', 'withheld'])
@pytest.mark.usefixtures('index_and_store_write_authority', 'model_free_release')
def test_only_a_completed_full_refresh_clears_a_corpus_contract_pause(tmp_path, completed):
    from daecore.corpus_pause import latch_corpus_pause, read_corpus_pause
    from daecore.retrieval import rebuild
    from daecore.workspace.registry import load_registry
    from tests.indexing.test_ledger_candidate import _note, _Workspaces

    work = _Workspaces(tmp_path, {'ws-a': {'doc.md': _note('Before')}})
    latch_corpus_pause(scope='*', reason='passage_geometry_drift', detail='old geometry',
                       required_action='daecore refresh --all')
    work.write('ws-a', 'doc.md', _note('After'))
    def validate(_candidate):
        if not completed:
            raise ValueError('do not publish')
    if completed:
        result = rebuild.rebuild_index(work.config, load_registry(), precommit_validator=validate)
        assert result['generation'] == 2
    else:
        with pytest.raises(ValueError, match='do not publish'):
            rebuild.rebuild_index(work.config, load_registry(), precommit_validator=validate)
    assert (read_corpus_pause(scope='*') is None) == completed


def test_refused_admission_defers_unless_positively_disabled(monkeypatch):
    """Fences and unreadable sentinels defer; only a real disable drops."""
    import daecore.enablement as lifecycle
    from daecore.server.watch.change_queue import QueueOutcome

    monkeypatch.setattr(lifecycle, 'sentinel_state', lambda scope: 'disabled')
    assert watch_routing.refused_queue_outcome() is QueueOutcome.DROP

    monkeypatch.setattr(lifecycle, 'sentinel_state', lambda scope: 'enabled')
    assert watch_routing.refused_queue_outcome() is QueueOutcome.DEFER

    def _raise(scope):
        raise OSError('sentinel unreadable')

    monkeypatch.setattr(lifecycle, 'sentinel_state', _raise)
    assert watch_routing.refused_queue_outcome() is QueueOutcome.DEFER
