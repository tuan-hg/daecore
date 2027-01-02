"""A rename that changes only the case of a name moves the searchable file and keeps its text."""
from __future__ import annotations

from argparse import Namespace
from dataclasses import replace

import pytest

from daecore.server.lifecycle import ServingContext
from daecore.storage.index import file_ledger
from tests.indexing.test_sweep import (
    _DECLARED,
    _DISCOVERY,
    _NOTE,
    _T0,
    _Embedder,
    _Workspace,
)

pytestmark = pytest.mark.usefixtures('index_and_store_write_authority', 'isolated_daecore_home', 'model_free_release')

_STANZAS = {'declared': _DECLARED.format(name='docs') + _DISCOVERY, 'discovered': _DISCOVERY}


class _CountingEmbedder(_Embedder):
    def __init__(self):
        self.embedded = []

    def embed(self, texts, **kwargs):
        self.embedded.extend(texts)
        return super().embed(texts, **kwargs)


def _searchable(workspace) -> list[tuple]:
    """Each passage's file with the place of its vector, in the order of the texts."""
    with workspace.connect() as conn:
        return [tuple(row) for row in conn.execute(
            'SELECT c.source_path, v.embedding_ref FROM chunks c LEFT JOIN chunk_search_atoms a ON a.chunk_id = c.id '
            'LEFT JOIN vec_chunks v ON v.rowid = a.atom_id WHERE c.workspace_id = ? ORDER BY c.content_ref', ('ws-a',))]


def _rename_while_watched(workspace, monkeypatch, old, new, *, events) -> None:
    """Rename under the watcher, which hears ``events``. Closing it answers any survey they requested."""
    import watchdog.observers
    from watchdog.observers.polling import PollingObserver

    from daecore.config import LiveReindexConfig
    from tests._helpers.watching import CorpusHarness

    observers = []

    def observer():
        observers.append(PollingObserver(timeout=60))
        return observers[-1]

    monkeypatch.setattr(watchdog.observers, 'Observer', observer)
    config = replace(workspace.config, live_reindex=LiveReindexConfig(quiet_window_ms=60000, max_wait_ms=60000))
    with ServingContext(config) as serving:
        serving.watchers.start_corpus()
        old.rename(new)
        CorpusHarness(serving, workspace.root, observers).emit(*events)


def _sync(monkeypatch) -> None:
    from daecore.cli.commands.sync import cmd_sync
    from daecore.memory import native_import

    monkeypatch.setattr(native_import, 'discover_native_memory_sources', lambda **kwargs: [])
    assert cmd_sync(Namespace(sync_mode='manual')) == 0


def _moved_event(workspace, monkeypatch, old, new, model) -> None:
    from watchdog.events import FileMovedEvent

    _rename_while_watched(workspace, monkeypatch, old, new, events=(FileMovedEvent(str(old), str(new)),))


def _deleted_and_created_events(workspace, monkeypatch, old, new, model) -> None:
    from watchdog.events import FileCreatedEvent, FileDeletedEvent

    _rename_while_watched(workspace, monkeypatch, old, new, events=(
        FileDeletedEvent(str(old)), FileCreatedEvent(str(new))))


def _unreported_before_sync(workspace, monkeypatch, old, new, model) -> None:
    old.rename(new)
    _sync(monkeypatch)


def _unreported_after_a_marked_edit(workspace, monkeypatch, old, new, model) -> None:
    """A delivered edit can already be marked when the case-only move goes unreported."""
    key = old.relative_to(workspace.root).as_posix()
    with ServingContext(workspace.config) as serving:
        marked = serving.file_turns.mark_edit(workspace.config, key)
        old.rename(new)
        serving.file_turns.observe(workspace.config, key, marked=marked, embed=model.embed)
    _sync(monkeypatch)


@pytest.mark.parametrize('rename', [
    pytest.param(_moved_event, id='watcher'), pytest.param(_deleted_and_created_events, id='delete-create'),
    pytest.param(_unreported_before_sync, id='sync'), pytest.param(_unreported_after_a_marked_edit, id='marked-then-sync'),
])
@pytest.mark.parametrize('lane', ['declared', 'discovered'])
@pytest.mark.parametrize(('old_name', 'new_name'), [('guide.md', 'Guide.md'), ('Guide.md', 'guide.md')])
def test_a_case_only_rename_moves_the_searchable_file_and_reuses_its_text(
        tmp_path, monkeypatch, rename, lane, old_name, new_name):
    from daecore.retrieval import embedders

    old_key, new_key = f'docs/{old_name}', f'docs/{new_name}'
    workspace = _Workspace(tmp_path, {old_key: _NOTE}, stanza=_STANZAS[lane])
    owner = 'docs' if lane == 'declared' else None
    assert (workspace.row(old_key).verdict, workspace.row(old_key).source_name) == ('indexed', owner)
    before = _searchable(workspace)
    assert before and all(key == old_key and vector is not None for key, vector in before)
    model = _CountingEmbedder()
    monkeypatch.setattr(embedders, 'make_embedder', lambda **kwargs: model)
    monkeypatch.setattr(ServingContext, 'delta_embedder', model)
    new = workspace.root / new_key

    rename(workspace, monkeypatch, workspace.root / old_key, new, model)

    assert [path.name for path in new.parent.iterdir()] == [new_name]
    with workspace.connect() as conn:
        assert set(file_ledger.read_files(conn, 'ws-a')) == {new_key}
    row = workspace.row(new_key)
    assert (row.lane, row.source_name, row.pending) == (lane, owner, None)
    assert _searchable(workspace) == [(new_key, vector) for _, vector in before]
    assert model.embedded == []
    look = workspace.sweep(_T0)
    assert look.complete and not look.due and not look.held
