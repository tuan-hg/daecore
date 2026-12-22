"""Canonical citation pages agree with forward readings and bound the work they perform."""

from __future__ import annotations

import hashlib
from contextlib import closing
from types import SimpleNamespace

import numpy as np
import pytest

from daecore.documents.identity import document_id
from daecore.documents.outline import outline_document
from daecore.memory import index_projection
from daecore.memory.citation_lookup import incoming_citations as _incoming_citations
from daecore.memory.correction import supersede_record
from daecore.memory.correction_request import CorrectionRequest, Replacement
from daecore.memory.records.citations import (
    CitationInput,
    record_citations,
)
from daecore.memory.store import MemoryStore
from daecore.retrieval.build.memory import project_memory_records
from daecore.storage.index import connections, model_policy
from daecore.storage.index.citation_reading import NOT_AVAILABLE, IndexCitationView
from daecore.storage.index.document_writers import IndexedDocument, delete_document, write_document
from tests._helpers.document_targets import document_target
from tests._helpers.memory_revisions import reviewed_revisions
from tests._helpers.memory_store import store_config
from tests._helpers.serving_index import create_index


def incoming_citations(store, conn, target, **kwargs):
    path = next(row[2] for row in conn.execute('PRAGMA database_list') if row[1] == 'main')
    with closing(connections.open_db_readonly(path, allow_wal=True)) as index, store.database.query_snapshot() as reader:
        index.execute('BEGIN')
        try:
            reader.attach_query_snapshot(index, link_scopes=kwargs['visible_scopes'])
            return _incoming_citations(SimpleNamespace(database=reader, get=reader.get_record), index, target, **kwargs)
        finally:
            index.rollback()

pytestmark = pytest.mark.usefixtures('canonical_store_authority')

WS = 'ws-a'
DEPLOY = '# Deploys\n\nRebuild the index before every deploy.\n\n## Install\n\nRun the installer twice.\n'
ROLLBACK = '# Rollback\n\nRestore the last generation.\n'
OPS = '# Operations\n\nPage the owner of a failing check.\n'
CORPUS = {'docs/deploy.md': DEPLOY, 'docs/rollback.md': ROLLBACK, 'notes/ops.md': OPS}
DIMENSIONS = model_policy.infer_embed_dim(model_policy.EMBED_MODEL)


def _doc(path):
    return document_id(WS, path)


def _resolve(reference):
    """The served workspace files, cited by their ``doc_`` handles."""
    for path, text in CORPUS.items():
        if reference == _doc(path):
            return document_target(reference, text, scope=WS, path=path, entry=0)
    return None


# The words a citation of each file rests on when a test names none: its title, distinct from the quoted sentences.
TITLES = {'docs/deploy.md': 'Deploys', 'docs/rollback.md': 'Rollback', 'notes/ops.md': 'Operations'}


def _cite(path, quote=None):
    return CitationInput(_doc(path), target_quote=quote or TITLES[path])


@pytest.fixture
def store(tmp_path):
    value = MemoryStore(store_config(tmp_path / 'store'))
    try:
        yield value
    finally:
        value.close()


def _remember(store, content, *cited):
    return store.remember(content, citations=cited, corpus_resolver=_resolve).record


def _memories(store):
    """Body citations of current memories, and a retired memory's; returns the memory it retired."""
    _remember(
        store, 'Deploys rebuild the index first.',
        _cite('docs/deploy.md', 'Rebuild the index before every deploy.'), _cite('docs/rollback.md'),
    )
    _remember(store, 'The installer runs twice.', _cite('docs/deploy.md', 'Run the installer twice.'))
    # Three citations of one file, so a page can end inside one memory's.
    _remember(
        store, 'Deploys and installs are both written down.',
        _cite('docs/deploy.md', 'Rebuild the index before every deploy.'),
        _cite('docs/deploy.md', 'Run the installer twice.'), _cite('docs/deploy.md'),
    )
    _remember(store, 'Failing checks page someone.', _cite('notes/ops.md', 'Page the owner of a failing check.'))
    winner = _remember(store, 'Rollback restores a generation.')
    _remember(store, 'The rollback memory says so.', CitationInput(winner.id))
    replaced = _remember(store, 'Rollback restores a snapshot.')
    supersede_record(
        store, replaced.id, CorrectionRequest(
            reason='The rollback notes say generation.',
            expected_revisions=reviewed_revisions(store, replaced.id, winner=winner),
        ), replacement=Replacement(winner),
    )
    retired = _remember(store, 'An old claim about deploys.', _cite('docs/deploy.md'))
    supersede_record(
        store, retired.id, CorrectionRequest(
            reason='No longer true.', expected_revisions=reviewed_revisions(store, retired.id),
        ),
    )
    return retired


def _write(conn, path, text):
    write_document(conn, IndexedDocument(
        workspace_id=WS, source_path=path, corpus_state='live',
        input_sha256=hashlib.sha256(text.encode()).hexdigest(), outline=outline_document(text, markdown=True),
    ))
    conn.commit()


def _index(path, store, corpus, *, rebuild=False):
    create_index(path)
    conn = connections.open_db(path)
    for source, text in reversed(list(corpus.items())) if rebuild else corpus.items():
        _write(conn, source, text)
    records = store.list_records()
    if rebuild:
        project_memory_records(
            conn, serving=None, record_batches=[records], embedder=None, embed_batch_size=8, now_epoch=1,
            embedder_factory=lambda: _Embedder(),
        )
    else:
        for record in records:
            index_projection.project_record(conn, record, [0.25] * DIMENSIONS)
        conn.commit()
    return conn


class _Embedder:
    def embed(self, texts, *, batch_size, parallel):
        return [np.full(DIMENSIONS, 0.25, dtype=np.float32) for _ in texts]


def _outgoing(store, conn):
    """Every current memory's citations, grouped by the document their readings land on."""
    view = IndexCitationView(conn, (WS,))
    landed = {}
    for record in store.list_records(include_inactive=True):
        if not record.is_current:
            continue
        for _owner, entry in index_projection.document_citations(record):
            reading = view.read(entry['target_binding'], quote=entry['target_quote'])
            if reading.document_id is not None:
                landed.setdefault(reading.document_id, set()).add((record.id, entry['edge_id']))
    return landed


def _incoming(store, conn, target, *, visible=(WS,), consent=None, limit=2):
    """Every page of one document's or memory's incoming citations, ``limit`` at a time."""
    found, after = [], None
    for _page in range(256):
        page, after, _examined = incoming_citations(
            store, conn, target, visible_scopes=visible, consent=consent or {}, after=after, limit=limit,
        )
        found.extend((citation.memory_id, citation.entry['edge_id']) for citation in page)
        if target.startswith('doc_'):
            assert all(citation.reading.document_id == target for citation in page)
        else:
            assert all(citation.reading is None and citation.entry['target_id'] == target for citation in page)
        if after is None:
            break
    else:
        pytest.fail('paging never finished')
    assert found == sorted(found) and len(found) == len(set(found))
    return set(found)


def _agrees(store, conn, corpus):
    landed = _outgoing(store, conn)
    incoming = {_doc(path): _incoming(store, conn, _doc(path)) for path in corpus}
    for doc, found in incoming.items():
        assert found == landed.get(doc, set()), doc
    assert set(landed) <= set(incoming)
    return incoming


def test_incoming_citations_are_the_outgoing_readings_that_land_there(tmp_path, store):
    _memories(store)
    with closing(_index(tmp_path / 'index.db', store, CORPUS)) as conn:
        incoming = _agrees(store, conn, CORPUS)
    # Current bodies land; the retired memory's does not.
    assert [len(incoming[_doc(path)]) for path in CORPUS] == [5, 1, 1]


def test_moved_files_and_a_cold_rebuild_keep_both_directions_in_agreement(tmp_path, store):
    _memories(store)
    moved = {
        'docs/archive/deploy.md' if path == 'docs/deploy.md' else
        'docs/archive/rollback.md' if path == 'docs/rollback.md' else path: text
        for path, text in CORPUS.items()
    }
    conn = _index(tmp_path / 'index.db', store, CORPUS)
    with closing(conn):
        for old, new in (('docs/deploy.md', 'docs/archive/deploy.md'), ('docs/rollback.md', 'docs/archive/rollback.md')):
            delete_document(conn, WS, old)
            conn.commit()
            _write(conn, new, CORPUS[old])
        live = _agrees(store, conn, moved)
    assert live[_doc('docs/archive/deploy.md')] and live[_doc('docs/archive/rollback.md')]
    with closing(_index(tmp_path / 'cold.db', store, moved, rebuild=True)) as cold:
        assert _agrees(store, cold, moved) == live


def test_a_moved_citation_is_found_without_a_projected_memory_and_still_requires_unique_resolution(tmp_path, store):
    moved = 'docs/moved.md'
    with closing(_index(tmp_path / 'index.db', store, {moved: DEPLOY})) as conn:
        # Saved after the index was built, so nothing projected it there.
        late = _remember(store, 'A claim citing the deploy file.', _cite('docs/deploy.md', 'Run the installer twice.'))
        assert conn.execute('SELECT COUNT(*) FROM citation_statuses').fetchone()[0] == 0
        found = _incoming(store, conn, _doc(moved))
        assert {memory for memory, _edge in found} == {late.id}
        assert _incoming(store, conn, _doc(moved), visible=()) == set()
        _write(conn, 'docs/duplicate.md', DEPLOY)
        assert _incoming(store, conn, _doc(moved)) == set()
        delete_document(conn, WS, 'docs/duplicate.md')
        _write(conn, 'docs/deploy.md', DEPLOY)
        assert _incoming(store, conn, _doc(moved)) == set()
        assert _incoming(store, conn, _doc('docs/deploy.md')) == found


def test_a_hidden_scope_contributes_nothing(tmp_path, store):
    _memories(store)
    deploy = _doc('docs/deploy.md')
    with closing(_index(tmp_path / 'index.db', store, CORPUS)) as conn:
        assert _incoming(store, conn, deploy)
        assert _incoming(store, conn, deploy, visible=('ws-b',)) == set()


def test_retired_relocated_citers_are_filtered_before_the_examination_limit(tmp_path, store):
    records = [_remember(store, f'Obsolete deploy note {number}.', _cite('docs/deploy.md')) for number in range(12)]
    with closing(_index(tmp_path / 'index.db', store, CORPUS)) as conn:
        delete_document(conn, WS, 'docs/deploy.md')
        conn.commit()
        _write(conn, 'docs/moved.md', DEPLOY)
        for record in records:
            supersede_record(store, record.id, CorrectionRequest(
                reason='No longer applies.', expected_revisions=reviewed_revisions(store, record.id),
            ),
            )
        page, after, examined = incoming_citations(
            store, conn, _doc('docs/moved.md'), visible_scopes=(WS,), consent={}, limit=100, examine=8,
        )
        assert (page, after, examined) == ((), None, 0)


def test_a_memory_not_yet_projected_is_found_at_both_its_original_and_moved_file(tmp_path, store):
    _memories(store)
    with closing(_index(tmp_path / 'index.db', store, CORPUS)) as conn:
        late = _remember(store, 'Deploys start with an index rebuild.', _cite('docs/deploy.md'))
        assert late.id in {memory for memory, _edge in _incoming(store, conn, _doc('docs/deploy.md'))}
        delete_document(conn, WS, 'docs/deploy.md')
        conn.commit()
        _write(conn, 'docs/archive/deploy.md', DEPLOY)
        archived = _doc('docs/archive/deploy.md')
        assert late.id in {memory for memory, _edge in _incoming(store, conn, archived)}
        index_projection.project_record(conn, store.get(late.id), [0.25] * DIMENSIONS)
        conn.commit()
        assert late.id in {memory for memory, _edge in _incoming(store, conn, archived)}


def test_many_citing_memories_page_in_order_where_named_and_where_moved(tmp_path, store):
    """More citing memories than one batch of either source holds."""
    expected = {
        _remember(store, f'Deploy note number {number}.', _cite('docs/deploy.md')).id for number in range(70)
    }
    with closing(_index(tmp_path / 'index.db', store, CORPUS)) as conn:
        for path in ('docs/deploy.md', 'docs/archive/deploy.md'):
            if path != 'docs/deploy.md':
                delete_document(conn, WS, 'docs/deploy.md')
                conn.commit()
                _write(conn, path, DEPLOY)
            # Pages of 16, and one page wider than a batch.
            for limit in (16, 100):
                assert {memory for memory, _edge in _incoming(store, conn, _doc(path), limit=limit)} == expected


def test_a_page_stops_after_examining_its_share_and_resumes_after_it(tmp_path, store):
    ids = sorted(
        _remember(store, f'Deploy note number {number}.', _cite('docs/deploy.md')).id for number in range(20)
    )
    with closing(_index(tmp_path / 'index.db', store, CORPUS)) as conn:
        pages, spent, after = [], [], None
        for _page in range(64):
            page, after, examined = incoming_citations(
                store, conn, _doc('docs/deploy.md'), visible_scopes=(WS,), consent={},
                after=after, limit=100, examine=8,
            )
            pages.append((page, after))
            spent.append(examined)
            if after is None:
                break
    # Eight citations a page, resuming after the exact last edge.
    assert [len(page) for page, _after in pages] == [8, 8, 4] == spent
    assert [after for _page, after in pages[:-1]] == [pages[0][0][-1].key, pages[1][0][-1].key]
    assert [citation.memory_id for page, _after in pages for citation in page] == ids


def test_incoming_examination_budget_bounds_citation_readings_not_just_memories(tmp_path, store, monkeypatch):
    quotes = [f'[support {number}]' for number in range(32)]
    store.remember(' '.join(quotes), corpus_resolver=_resolve, citations=tuple(
        CitationInput(_doc('docs/deploy.md'), source_quote=quote, target_quote='Run the installer twice.')
        for quote in quotes
    ))
    with closing(_index(tmp_path / 'index.db', store, CORPUS)) as conn:
        reads = []
        read = IndexCitationView.read

        def counted(view, binding, **kwargs):
            reads.append(kwargs['edge_id'])
            return read(view, binding, **kwargs)

        monkeypatch.setattr(IndexCitationView, 'read', counted)
        found, after, examined = incoming_citations(
            store, conn, _doc('docs/deploy.md'), visible_scopes=(WS,), consent={}, limit=8, examine=8,
        )
    assert len(found) == 8 and after is not None
    assert len(reads) <= 8, f'{len(reads)} citation readings for an 8-link examination budget'
    assert examined == len(reads)


def test_incoming_citations_of_a_memory_are_the_citations_naming_it(tmp_path, store):
    _memories(store)
    named = {}
    for record in store.list_records():
        for _owner, entry in record_citations(record):
            if not entry['target_id'].startswith('doc_'):
                named.setdefault(entry['target_id'], set()).add((record.id, entry['edge_id']))
    # A body citing a memory.
    assert sorted(len(citing) for citing in named.values()) == [1]
    with closing(_index(tmp_path / 'index.db', store, CORPUS)) as conn:
        for target, citing in named.items():
            assert _incoming(store, conn, target) == citing


def test_erasure_scrubs_citation_selectors_and_cleans_deleted_owners(store):
    support = _remember(store, 'Evidence to be erased.')
    survivor = _remember(store, 'A surviving conclusion.', CitationInput(support.id))
    conn = store.database._connection()
    assert conn.execute('SELECT COUNT(*) FROM canonical_citations WHERE target_id=?', (support.id,)).fetchone()[0] == 1
    with store._locked():
        store.database.commit_erasure({support.id: support.incarnation_id})
    assert store.get(survivor.id).citations == []
    assert conn.execute('SELECT COUNT(*) FROM canonical_citations').fetchone()[0] == 0
    # Erasing a retired citer deletes its rows through the record delete trigger.
    survivor = store.get(survivor.id)
    store.update_citations(survivor.id,
                           add=(_cite('docs/deploy.md'),), corpus_resolver=_resolve,
        memory_revision=store.observe(survivor.id).memory_revision,
    )
    supersede_record(store, survivor.id, CorrectionRequest(
        reason='Retired using the guide.', expected_revisions=reviewed_revisions(store, survivor.id),
    ),
    )
    assert conn.execute('SELECT COUNT(*) FROM canonical_citations').fetchone()[0] == 1
    with store._locked():
        store.database.commit_erasure({survivor.id: survivor.incarnation_id})
    assert conn.execute('SELECT COUNT(*) FROM canonical_citations').fetchone()[0] == 0


@pytest.mark.parametrize('visibility', ['disabled', 'missing', 'removed', 'unlinked'])
def test_cached_citation_outside_project_access_is_unavailable(tmp_path, store, visibility):
    from dataclasses import replace

    from daecore.memory.citation_upkeep import read_citation
    from daecore.workspace.project_links import ProjectDescriptor
    from daecore.workspace.registry import Registry, WorkspaceEntry

    old = WorkspaceEntry(WS, 'Library', str(tmp_path / 'old'))
    new = WorkspaceEntry('ws-new', 'Library', str(tmp_path / 'new'))
    registry = Registry((old,))
    store.update_project(registry, ProjectDescriptor.local(old, None))
    record = _remember(store, 'Read the instructions.', _cite('docs/deploy.md'))
    (_, entry), = record_citations(record)
    binding, edge = entry['target_binding'], entry['edge_id']
    if visibility == 'unlinked':
        store.update_project(Registry(), ProjectDescriptor.local(old, None), removed=True)
        registry = Registry((new,))
        target = ProjectDescriptor.local(new, None)
        store.update_project(registry, target, accepted=store.database.project_view(registry).offers(new, None))
    active = registry.workspaces[0]
    roots = store.database.project_view(registry).roots()
    path = tmp_path / 'index.db'
    create_index(path)
    with closing(connections.open_db(path)) as conn:
        write_document(conn, IndexedDocument(workspace_id=active.workspace_id, source_path='docs/deploy.md', corpus_state='live',
                       input_sha256=hashlib.sha256(DEPLOY.encode()).hexdigest(), outline=outline_document(DEPLOY, markdown=True)))
        index_projection.project_record(conn, record, [0.25] * DIMENSIONS, citation_roots=roots)
        before = IndexCitationView(conn, (active.workspace_id,), roots=roots)
        assert before.cached(binding, quote=entry['target_quote'], edge_id=edge).status == 'current'
        # A project the request only left out judges its evidence, which no walk of that request may open.
        unselected = read_citation(entry, IndexCitationView(conn, (), roots=roots), lambda _: None, lambda _: True)
        assert (unselected.status, unselected.followable) == ('current', False)
        if visibility == 'disabled':
            registry = Registry((replace(active, disabled=True),))
        elif visibility == 'missing':
            registry = Registry((replace(active, availability='missing'),))
        else:
            registry = Registry()
            store.update_project(registry, ProjectDescriptor.local(active, None), removed=True)
        hidden = IndexCitationView(conn, (active.workspace_id,), roots=store.database.project_view(registry).roots())
        assert hidden.cached(binding, quote=entry['target_quote'], edge_id=edge) == NOT_AVAILABLE
        assert read_citation(entry, hidden, lambda _: None, lambda _: True).status == 'unresolved'


@pytest.mark.parametrize(('paths', 'text', 'status', 'moved'), [
    (('docs/deploy.md',), DEPLOY, 'current', False),
    # The heading above the quote changed, so the file still holds the words but the citation reads modified.
    (('docs/deploy.md',), DEPLOY.replace('## Install', '## Setup'), 'modified', False),
    ((), DEPLOY, 'stale', False),
    (('docs/moved.md',), DEPLOY, 'current', True),
    (('one.md', 'two.md'), DEPLOY, 'stale', False),
])
def test_a_linked_locator_uses_the_new_scope_for_forward_and_reverse_readings(tmp_path, store, paths, text, status, moved):
    from dataclasses import replace

    from daecore.memory.citation_upkeep import citation_support, read_citation
    from daecore.workspace.project_links import ProjectDescriptor
    from daecore.workspace.registry import Registry, WorkspaceEntry

    old = WorkspaceEntry(WS, 'Atlas', str(tmp_path / 'old'))
    new = WorkspaceEntry('ws-b', 'Atlas', str(tmp_path / 'new'))
    store.update_project(Registry((old,)), ProjectDescriptor.local(old, None))
    memory = _remember(store, 'Retain this decision.', _cite('docs/deploy.md', 'Run the installer twice.'))
    (_, entry), = record_citations(memory)
    binding, edge = entry['target_binding'], entry['edge_id']
    empty = Registry()
    store.update_project(empty, ProjectDescriptor.local(old, None), removed=True)
    registry = Registry((new,))
    target = ProjectDescriptor.local(new, None)
    (initial,) = store.database.pending_projection()
    store.update_project(registry, target, accepted=store.database.project_view(registry).offers(new, None))
    (linked,) = store.database.pending_projection()
    assert linked.record_id == memory.id and linked.seq > initial.seq
    roots = store.database.project_view(registry).roots()
    path = tmp_path / 'scope-index.db'
    create_index(path)
    with closing(connections.open_db(path)) as conn:
        for name in paths:
            write_document(conn, IndexedDocument(workspace_id=new.workspace_id, source_path=name, corpus_state='live',
                           input_sha256=hashlib.sha256(text.encode()).hexdigest(), outline=outline_document(text, markdown=True)))
        index_projection.project_record(conn, memory, [0.25] * DIMENSIONS, citation_roots=roots)
        conn.commit()
        store.database.complete_projection(linked.seq)
        view = IndexCitationView(conn, (new.workspace_id,), roots=roots)
        direct = view.read(binding, quote=entry['target_quote'])
        assert (direct.status, direct.moved) == (status, moved)
        assert view.cached(binding, quote=entry['target_quote'], edge_id=edge) == direct
        judgment = read_citation(entry, view, lambda key: None, lambda item: True)
        assert judgment.status == ('moved' if moved else {'stale': 'gone', 'modified': 'changed'}.get(status, status))
        support = citation_support(store.observe(memory.id), [judgment])
        assert (support['status'] if support is not None else 'current') == judgment.status
        if direct.document_id is not None:
            hits, _, _ = incoming_citations(store, conn, direct.document_id, visible_scopes=(new.workspace_id,),
                                            consent={}, limit=4, citations=view)
            assert [hit.memory_id for hit in hits] == [memory.id]
        for state in ('missing', 'removing', 'inaccessible'):
            unavailable = Registry((replace(new, availability=state),))
            hidden = IndexCitationView(conn, (new.workspace_id,), roots=store.database.project_view(unavailable).roots())
            assert hidden.read(binding, quote=entry['target_quote']).document_id is None
        disabled = Registry((replace(new, disabled=True),))
        hidden = IndexCitationView(conn, (new.workspace_id,), roots=store.database.project_view(disabled).roots())
        assert hidden.read(binding, quote=entry['target_quote']).document_id is None
        store.update_project(empty, target, removed=True)
        (unlinked,) = store.database.pending_projection()
        assert (unlinked.record_id, unlinked.op) == (memory.id, 'links')
        after = IndexCitationView(conn, (new.workspace_id,), roots=store.database.project_view(empty).roots())
        assert after.cached(binding, quote=entry['target_quote'], edge_id=edge) == NOT_AVAILABLE
        assert after.read(binding, quote=entry['target_quote']).document_id is None
