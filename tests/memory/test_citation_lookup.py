"""Canonical citation pages agree with forward readings and bound the work they perform."""

from __future__ import annotations

import dataclasses
import hashlib
from contextlib import closing
from types import SimpleNamespace

import numpy as np
import pytest

from daecore.documents.identity import document_id
from daecore.documents.outline import outline_document
from daecore.memory import index_projection
from daecore.memory.citation_lookup import incoming_citations as _incoming_citations
from daecore.memory.citation_lookup import reason_citation_page
from daecore.memory.correction import annotate_record, revert_correction, supersede_record
from daecore.memory.records.citations import (
    CitationInput,
    CitationTarget,
    DocumentTarget,
    build_citation_entry,
    record_citations,
)
from daecore.memory.records.contracts import MemoryEventType
from daecore.memory.records.coordinates import Origin
from daecore.memory.store import MemoryStore
from daecore.retrieval.build.memory import project_memory_records
from daecore.storage.index import connections, model_policy
from daecore.storage.index.citation_reading import IndexCitationView
from daecore.storage.index.document_writers import IndexedDocument, delete_document, write_document
from daecore.time_utils import utc_now
from tests._helpers.annotations import make_annotation
from tests._helpers.document_targets import document_target
from tests._helpers.memory_revisions import reviewed_revisions
from tests._helpers.memory_state import set_exact_record_state
from tests._helpers.memory_store import store_config
from tests._helpers.records import make_record, source_id_fixture
from tests._helpers.serving_index import create_index


def incoming_citations(store, conn, target, **kwargs):
    path = next(row[2] for row in conn.execute('PRAGMA database_list') if row[1] == 'main')
    with closing(connections.open_db_readonly(path, allow_wal=True)) as index, store.backend.query_snapshot() as reader:
        index.execute('BEGIN')
        try:
            reader.attach_query_snapshot(index, link_scopes=kwargs['visible_scopes'])
            return _incoming_citations(SimpleNamespace(backend=reader, get=reader.get_record), index, target, **kwargs)
        finally:
            index.rollback()

pytestmark = pytest.mark.usefixtures('canonical_store_authority')

WS = 'ws-a'
DEPLOY = '# Deploys\n\nRebuild the index before every deploy.\n\n## Install\n\nRun the installer twice.\n'
ROLLBACK = '# Rollback\n\nRestore the last generation.\n'
OPS = '# Operations\n\nPage the owner of a failing check.\n'
CORPUS = {'docs/deploy.md': DEPLOY, 'docs/rollback.md': ROLLBACK, 'notes/ops.md': OPS}
DIMENSIONS = model_policy.infer_embed_dim(model_policy.EMBED_MODEL)
# The import source of the imported memories these tests hide or show.
SOURCE = 'imported:codex'
ADMITTED = {SOURCE: {'enabled': True, 'source_id': source_id_fixture(SOURCE)}}


def _doc(path):
    return document_id(WS, path)


def _resolve(reference):
    """The served workspace files, cited by their ``doc_`` handles."""
    for path, text in CORPUS.items():
        if reference == _doc(path):
            return document_target(reference, text, scope=WS, path=path, entry=0)
    return None


def _cite(path, quote=None):
    return CitationInput(_doc(path), target_quote=quote)


@pytest.fixture
def store(tmp_path):
    value = MemoryStore(store_config(tmp_path / 'store'))
    try:
        yield value
    finally:
        value.close()


def _remember(store, content, *cited):
    return store.remember(content, citations=cited, corpus_resolver=_resolve).record


def _imported_citer(store, content, path, quote=None):
    """An imported memory whose note cites ``path``: visible only to a reader
    whose consent admits its source."""
    record = make_record(content, origin=Origin.IMPORTED)
    text = CORPUS[path]
    cited = DocumentTarget(
        scope=WS, path=path, outline=outline_document(text, markdown=True),
        input_digest=hashlib.sha256(text.encode()).hexdigest(),
    )
    entry = build_citation_entry(
        source_record=record, target=CitationTarget(id=_doc(path), content='', document=cited),
        source_quote=None, target_quote=quote, now=utc_now(),
    )
    noted = dataclasses.replace(
        record, metadata={**record.metadata, 'annotations': [make_annotation('Agreed.', citations=[entry])]},
    )
    set_exact_record_state(store, [noted])
    return store.get(noted.id)


def _memories(store):
    """Body, note and correction-reason citations, and a retired memory's, whose
    retirement gives its own reason; returns the memory it retired."""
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
    noted = _remember(store, 'Failing checks page someone.')
    annotate_record(
        store, noted.id, content='The ops notes say who.',
        citations=(_cite('notes/ops.md', 'Page the owner of a failing check.'),), corpus_resolver=_resolve,
        expected_revisions=reviewed_revisions(store, noted.id),
    )
    winner = _remember(store, 'Rollback restores a generation.')
    _remember(store, 'The rollback memory says so.', CitationInput(winner.id))
    replaced = _remember(store, 'Rollback restores a snapshot.')
    # One reason cites a file and a memory at once.
    supersede_record(
        store, replaced.id, reason='The rollback notes say generation.', winner=winner,
        reason_citations=(_cite('docs/rollback.md', 'Restore the last generation.'), CitationInput(noted.id)),
        corpus_resolver=_resolve,
        expected_revisions=reviewed_revisions(store, replaced.id, winner=winner),
    )
    retired = _remember(store, 'An old claim about deploys.', _cite('docs/deploy.md'))
    supersede_record(
        store, retired.id, reason='No longer true.',
        reason_citations=(_cite('docs/deploy.md', 'Run the installer twice.'),), corpus_resolver=_resolve,
        expected_revisions=reviewed_revisions(store, retired.id),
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


def _supersessions(store, *, replaced=True):
    """Correction events that named a replacement, or that retired only."""
    return [
        event for event in store.list_events()
        if event.event_type is MemoryEventType.SUPERSEDED
        and (event.metadata.get('winner_id') is not None) == replaced
    ]


def _reasons(store):
    """The reason citations of every standing correction: a replacement's, or
    a pure retirement's on the record it retired."""
    attached = {}
    for event in _supersessions(store) + _supersessions(store, replaced=False):
        target, winner = store.get(event.record_id), event.metadata.get('winner_id')
        if target.superseded_by == winner and not target.is_current:
            for entry in event.metadata.get('reason_citations') or ():
                attached.setdefault(winner or target.id, {})[entry['edge_id']] = entry
    return {holder: list(entries.values()) for holder, entries in attached.items()}


def _outgoing(store, conn, history=False):
    """Every current memory's citations -- with history, every memory's --
    grouped by the document their readings land on, and the reason citations
    that land there only through a move."""
    view = IndexCitationView(conn, (WS,))
    landed, moved_reasons = {}, set()
    reasons = _reasons(store)
    for record in store.list_records(include_inactive=True):
        if not (record.is_current or history):
            continue
        cited = [entry for _owner, entry in index_projection.document_citations(record)]
        given = [entry for entry in reasons.get(record.id, ()) if 'scope' in entry['target_binding']]
        for entry in [*cited, *given]:
            reading = view.read(entry['target_binding'], quote=entry['target_quote'])
            if reading.document_id is None:
                continue
            if reading.moved and entry not in cited:
                moved_reasons.add((reading.document_id, record.id, entry['edge_id']))
            landed.setdefault(reading.document_id, set()).add((record.id, entry['edge_id']))
    return landed, moved_reasons


def _incoming(store, conn, target, *, visible=(WS,), consent=None, history=False, limit=2):
    """Every page of one document's or memory's incoming citations, ``limit`` at a time."""
    found, after = [], None
    for _page in range(256):
        page, after, _examined = incoming_citations(
            store, conn, target, visible_scopes=visible, consent=consent or {}, history=history,
            after=after, limit=limit,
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


def _agrees(store, conn, corpus, history=False):
    landed, moved_reasons = _outgoing(store, conn, history)
    incoming = {_doc(path): _incoming(store, conn, _doc(path), history=history) for path in corpus}
    for doc, found in incoming.items():
        assert found == landed.get(doc, set()), doc
    assert set(landed) <= set(incoming)
    return incoming, moved_reasons


def test_incoming_citations_are_the_outgoing_readings_that_land_there(tmp_path, store):
    _memories(store)
    with closing(_index(tmp_path / 'index.db', store, CORPUS)) as conn:
        incoming, moved_reasons = _agrees(store, conn, CORPUS)
    # Bodies, a note and a correction's reason each land; the retired memory's does not.
    assert [len(incoming[_doc(path)]) for path in CORPUS] == [5, 2, 1]
    assert not moved_reasons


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
        live, moved_reasons = _agrees(store, conn, moved)
    assert live[_doc('docs/archive/deploy.md')] and live[_doc('docs/archive/rollback.md')]
    # Correction reasons reach the moved file in both directions too.
    assert [doc for doc, _memory, _edge in moved_reasons] == [_doc('docs/archive/rollback.md')]
    with closing(_index(tmp_path / 'cold.db', store, moved, rebuild=True)) as cold:
        assert _agrees(store, cold, moved)[0] == live


@pytest.mark.parametrize('moved', [False, True])
def test_a_reverted_correction_s_reason_no_longer_supports_its_replacement(tmp_path, store, moved):
    _memories(store)
    (event,) = _supersessions(store)
    rollback = _doc('docs/rollback.md')
    with closing(_index(tmp_path / 'index.db', store, CORPUS)) as conn:
        if moved:
            delete_document(conn, WS, 'docs/rollback.md')
            _write(conn, 'docs/moved.md', CORPUS['docs/rollback.md'])
            rollback = _doc('docs/moved.md')
        before = _incoming(store, conn, rollback)
        revert_correction(store, event.metadata['correction_id'])
        _agrees(store, conn, {
            'docs/moved.md' if moved and path == 'docs/rollback.md' else path: text for path, text in CORPUS.items()
        })
        after = _incoming(store, conn, rollback)
    (reason,) = [entry for entry in event.metadata['reason_citations'] if 'scope' in entry['target_binding']]
    assert before - after == {(event.metadata['winner_id'], reason['edge_id'])}


def test_moved_reason_is_found_without_a_projected_memory_and_still_requires_unique_resolution(tmp_path, store):
    retired = _remember(store, 'A claim retired using the deploy file.')
    supersede_record(
        store, retired.id, reason='Wrong.', corpus_resolver=_resolve,
        reason_citations=(_cite('docs/deploy.md', 'Run the installer twice.'),),
        expected_revisions=reviewed_revisions(store, retired.id),
    )
    moved = 'docs/moved.md'
    with closing(_index(tmp_path / 'index.db', store, {moved: DEPLOY})) as conn:
        assert conn.execute('SELECT COUNT(*) FROM citation_statuses').fetchone()[0] == 0
        found = _incoming(store, conn, _doc(moved), history=True)
        assert {memory for memory, _edge in found} == {retired.id}
        assert _incoming(store, conn, _doc(moved), history=False) == set()
        assert _incoming(store, conn, _doc(moved), history=True, visible=()) == set()
        _write(conn, 'docs/duplicate.md', DEPLOY)
        assert _incoming(store, conn, _doc(moved), history=True) == set()
        delete_document(conn, WS, 'docs/duplicate.md')
        _write(conn, 'docs/deploy.md', DEPLOY)
        assert _incoming(store, conn, _doc(moved), history=True) == set()
        assert _incoming(store, conn, _doc('docs/deploy.md'), history=True) == found


def test_a_hidden_scope_or_memory_contributes_nothing(tmp_path, store):
    _memories(store)
    deploy = _doc('docs/deploy.md')
    hidden = _imported_citer(store, 'An imported note on deploys.', 'docs/deploy.md', 'Run the installer twice.')
    with closing(_index(tmp_path / 'index.db', store, CORPUS)) as conn:
        shown = _incoming(store, conn, deploy)
        assert hidden.id not in {memory for memory, _edge in shown}
        admitted = _incoming(store, conn, deploy, consent=ADMITTED)
        assert {memory for memory, _edge in admitted - shown} == {hidden.id}
        assert _incoming(store, conn, deploy, visible=('ws-b',)) == set()


def test_hidden_citers_are_never_examined(tmp_path, store):
    """More hidden citers than a page may examine leave the visible ones on the first page."""
    visible = {_remember(store, f'Visible deploy note {number}.', _cite('docs/deploy.md')).id for number in range(2)}
    for number in range(20):
        _imported_citer(store, f'Hidden deploy note {number}.', 'docs/deploy.md')
    with closing(_index(tmp_path / 'index.db', store, CORPUS)) as conn:
        page, after, examined = incoming_citations(
            store, conn, _doc('docs/deploy.md'), visible_scopes=(WS,), consent={}, limit=100, examine=8,
        )
    assert {citation.memory_id for citation in page} == visible and after is None
    assert examined == len(visible)


def test_retired_relocated_citers_are_filtered_before_the_examination_limit(tmp_path, store):
    records = [_remember(store, f'Obsolete deploy note {number}.', _cite('docs/deploy.md')) for number in range(12)]
    with closing(_index(tmp_path / 'index.db', store, CORPUS)) as conn:
        delete_document(conn, WS, 'docs/deploy.md')
        conn.commit()
        _write(conn, 'docs/moved.md', DEPLOY)
        for record in records:
            supersede_record(store, record.id, reason='No longer applies.',
                expected_revisions=reviewed_revisions(store, record.id),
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


def test_a_pure_retirement_s_reason_stays_with_the_record_it_retired(tmp_path, store):
    retired = _memories(store)
    (event,) = _supersessions(store, replaced=False)
    with closing(_index(tmp_path / 'index.db', store, CORPUS)) as conn:
        _agrees(store, conn, CORPUS, history=True)
        found = _incoming(store, conn, _doc('docs/deploy.md'), history=True)
    (reason,) = event.metadata['reason_citations']
    (body,) = retired.citations
    assert {edge for memory, edge in found if memory == retired.id} == {body['edge_id'], reason['edge_id']}


def test_only_the_correction_that_stands_gives_its_reason(tmp_path, store):
    record = _remember(store, 'A claim retired twice.')
    first = supersede_record(
        store, record.id, reason='Wrong.', corpus_resolver=_resolve,
        reason_citations=(_cite('docs/deploy.md', 'Rebuild the index before every deploy.'),),
        expected_revisions=reviewed_revisions(store, record.id),
    )
    first_reason = store.backend.correction_events(first['correction_id'])[0].metadata['reason_citations'][0]['edge_id']
    revert_correction(store, first['correction_id'])
    second = supersede_record(
        store, record.id, reason='Wrong again.', corpus_resolver=_resolve,
        reason_citations=(_cite('docs/deploy.md', 'Run the installer twice.'),),
        expected_revisions=reviewed_revisions(store, record.id),
    )
    reasons = {
        event.metadata['correction_id']: event.metadata['reason_citations'][0]['edge_id']
        for event in _supersessions(store, replaced=False)
    }
    with closing(_index(tmp_path / 'index.db', store, CORPUS)) as conn:
        page, after, examined = incoming_citations(
            store, conn, _doc('docs/deploy.md'), visible_scopes=(WS,), consent={}, history=True,
            limit=2, examine=2,
        )
    found = {(item.memory_id, item.entry['edge_id']) for item in page}
    assert found == {(record.id, reasons[second['correction_id']])}
    assert after is None and examined == 1, 'a reverted reason must not consume the page budget'
    assert first['correction_id'] not in reasons
    assert first_reason != reasons[second['correction_id']]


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


def test_a_page_reads_the_reasons_of_the_memories_it_examines_only(tmp_path, store, monkeypatch):
    for number in range(12):
        retired = _remember(store, f'Old deploy claim {number}.')
        supersede_record(
            store, retired.id, reason='Wrong.', corpus_resolver=_resolve,
            reason_citations=(_cite('docs/deploy.md', 'Run the installer twice.'),),
            expected_revisions=reviewed_revisions(store, retired.id),
        )
    read = []
    from daecore.memory.canonical.backend import SqlcipherBackend

    get_event = SqlcipherBackend.get_event

    def counted(reader, event_id):
        event = get_event(reader, event_id)
        read.append(event.record_id)
        return event

    monkeypatch.setattr(SqlcipherBackend, 'get_event', counted)
    with closing(_index(tmp_path / 'index.db', store, CORPUS)) as conn:
        page, after, examined = incoming_citations(
            store, conn, _doc('docs/deploy.md'), visible_scopes=(WS,), consent={}, history=True,
            limit=100, examine=4,
        )
    assert len(page) == 4 == examined and after is not None
    assert read == [citation.memory_id for citation in page]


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
    reasons = _reasons(store)
    named = {}
    for record in store.list_records():
        made = [entry for _owner, entry in record_citations(record)] + list(reasons.get(record.id, ()))
        for entry in made:
            if not entry['target_id'].startswith('doc_'):
                named.setdefault(entry['target_id'], set()).add((record.id, entry['edge_id']))
    # A body citing a memory, and a reason that cites a file and a memory at once.
    assert sorted(len(citing) for citing in named.values()) == [1, 1]
    with closing(_index(tmp_path / 'index.db', store, CORPUS)) as conn:
        for target, citing in named.items():
            assert _incoming(store, conn, target) == citing


def test_reason_citations_are_those_of_the_corrections_standing_for_a_memory(store):
    _memories(store)
    expected = _reasons(store)
    assert len(expected) == 2
    for record in store.list_records(include_inactive=True):
        found, after = [], None
        for _page in range(4):
            page, after, examined = reason_citation_page(
                store, record.id, consent={}, history=True, after=after, examine=1,
            )
            assert examined <= 1
            found.extend(citation.entry['edge_id'] for citation in page)
            if after is None:
                break
        else:
            pytest.fail('reason pagination failed to finish')
        assert sorted(found) == sorted(entry['edge_id'] for entry in expected.get(record.id, ())), record.id


def test_reason_pages_read_only_selected_events_and_deduplicate_merge_evidence(store, monkeypatch):
    from daecore.memory.canonical.backend import SqlcipherBackend
    from daecore.memory.correction import merge_records

    winner = _remember(store, 'The corrected account of installation.')
    targets = [_remember(store, f'Old account {number}.') for number in range(10)]
    for target in targets[:8]:
        supersede_record(store, target.id, winner=winner, reason='The guide corrects this.',
                         reason_citations=(_cite('docs/deploy.md'),), corpus_resolver=_resolve,
            expected_revisions=reviewed_revisions(store, target.id, winner=winner),
        )
    merge_records(store, [target.id for target in targets[8:]], winner=winner, reason='The guide combines these.',
                  reason_citations=(_cite('docs/deploy.md'),), corpus_resolver=_resolve,
        expected_revisions=reviewed_revisions(store, [target.id for target in targets[8:]], winner=winner),
    )
    expected = {entry['edge_id'] for event in _supersessions(store) for entry in event.metadata['reason_citations']}
    assert len(expected) == 9
    read, seen, after = [], [], None
    get_event = SqlcipherBackend.get_event

    def counted(backend, event_id):
        read.append(event_id)
        return get_event(backend, event_id)

    monkeypatch.setattr(SqlcipherBackend, 'get_event', counted)
    for _page in range(8):
        read.clear()
        with store.backend.query_snapshot() as reader:
            # The same canonical read boundary used by the paired graph snapshot.
            from types import SimpleNamespace

            page, after, examined = reason_citation_page(
                SimpleNamespace(backend=reader, get=reader.get_record), winner.id,
                consent={}, history=False, after=after, examine=2,
            )
        assert len(read) == examined == len(page) <= 2
        seen.extend(item.entry['edge_id'] for item in page)
        if after is None:
            break
    else:
        pytest.fail('reason pagination never finished')
    assert seen == sorted(expected)


def test_holds_hide_reason_evidence_before_paging_and_release_restores_the_lookup(tmp_path, store):
    from daecore.memory.canonical.record_holds import PayloadFailure, create_hold
    from daecore.memory.correction import merge_records

    winner = _remember(store, 'Combined conclusion.')
    targets = [_remember(store, f'Obsolete conclusion {number}.') for number in range(2)]
    merge_records(store, [target.id for target in targets], winner=winner, reason='Combined from evidence.',
                  reason_citations=(_cite('docs/deploy.md'),), corpus_resolver=_resolve,
        expected_revisions=reviewed_revisions(store, [target.id for target in targets], winner=winner),
    )
    conn = store.backend._connection()

    def reasons():
        return reason_citation_page(store, winner.id, consent={}, history=False, after=None, examine=1)

    first, _, examined = reasons()
    assert len(first) == examined == 1
    for index, target in enumerate(targets):
        payload = conn.execute('SELECT payload FROM records WHERE id=?', (target.id,)).fetchone()[0]
        create_hold(conn, record_id=target.id, raw_payload=payload,
                    failure=PayloadFailure('payload_schema_invalid', target.schema_version),
                    current_runtime_identity='older-validator')
        conn.commit()
        page, after, examined = reasons()
        assert after is None
        if index == 0:
            assert page == first and examined == 1, 'the other standing merge subject still supplies the reason'
        else:
            assert page == () and examined == 0, 'held sources must not consume even a one-entry page'
    store.close()
    with closing(MemoryStore(store_config(tmp_path / 'store'))) as reopened:
        page, after, examined = reason_citation_page(
            reopened, winner.id, consent={}, history=False, after=None, examine=1,
        )
        assert page == first and after is None and examined == 1


def test_erasure_scrubs_citation_selectors_and_cleans_deleted_record_and_event_owners(store):
    support = _remember(store, 'Evidence to be erased.')
    survivor = _remember(store, 'A surviving conclusion.', CitationInput(support.id))
    retired = _remember(store, 'An obsolete conclusion.')
    supersede_record(store, retired.id, winner=survivor, reason='Evidence corrected it.',
                     reason_citations=(CitationInput(support.id),),
        expected_revisions=reviewed_revisions(store, retired.id, winner=survivor),
    )
    conn = store.backend._connection()
    assert conn.execute('SELECT COUNT(*) FROM canonical_citations WHERE target_id=?', (support.id,)).fetchone()[0] == 2
    with store._locked():
        store.backend.commit_erasure({support.id: support.incarnation_id})
    assert store.get(survivor.id).citations == []
    assert conn.execute('SELECT COUNT(*) FROM canonical_citations').fetchone()[0] == 0
    # Deleting citation owners uses the record/event delete triggers, including
    # historical reason entries that no longer stand.
    survivor = store.get(survivor.id)
    store.update_citations(survivor.id, citations_revision=survivor.citations_revision,
                           add=(_cite('docs/deploy.md'),), corpus_resolver=_resolve,
        memory_revision=store.observe(survivor.id).memory_revision,
    )
    supersede_record(store, survivor.id, reason='Retired using the guide.',
                     reason_citations=(_cite('docs/deploy.md'),), corpus_resolver=_resolve,
        expected_revisions=reviewed_revisions(store, survivor.id),
    )
    assert conn.execute('SELECT COUNT(*) FROM canonical_citations').fetchone()[0] == 2
    with store._locked():
        store.backend.commit_erasure({survivor.id: survivor.incarnation_id})
    assert conn.execute('SELECT COUNT(*) FROM canonical_citations').fetchone()[0] == 0
