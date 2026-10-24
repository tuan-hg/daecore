"""Citing mirrored memory: a citation is a locator into the host note file.

A mirrored record reflects one passage of a note file somebody else owns, so a
citation of it names that file and the words in it, read from the file itself
when the agent cites. Every fixture imports a real note file through the
native importer, so the content hash a citation is checked against is the one
a sync really stores.
"""
from __future__ import annotations

from contextlib import closing

import pytest

from daecore.documents.identity import document_id
from daecore.documents.locators import locator_from_binding
from daecore.documents.text import normalize_document_text
from daecore.memory.correction import annotate_record, supersede_record
from daecore.memory.native_import import (
    discover_native_memory_sources,
    import_native_memory_sources,
)
from daecore.memory.records.citations import CitationError, CitationInput
from daecore.memory.store import MemoryStore
from tests._helpers.memory_revisions import reviewed_revisions
from tests._helpers.native_import import _config, _grant_consent, _wire_home

pytestmark = pytest.mark.usefixtures('canonical_store_authority')

NOTE = (
    '# Native Memory\r\n\r\n## First\r\nAlpha context for the first section.\r\n\r\n'
    '## Second\r\nBeta context for the second section.\r\n'
)
BETA = 'Beta context for the second section.'


def _import(tmp_path, monkeypatch, text=NOTE):
    home = _wire_home(monkeypatch, tmp_path)
    folder = home / '.codex' / 'memories'
    folder.mkdir(parents=True)
    note = folder / 'raw_memories.md'
    note.write_bytes(text.encode('utf-8'))
    source = discover_native_memory_sources(home)[0]
    _grant_consent(source)
    cfg = _config(tmp_path)
    import_native_memory_sources(cfg, [source])
    return home, cfg, note


def _mirror_holding(store, words):
    (record,) = [record for record in store.list_records() if not record.is_owned and words in record.content]
    return record


def _reference_rows(cfg) -> set[tuple[str, ...]]:
    with closing(MemoryStore(cfg)) as store:
        return {
            tuple(str(value) for value in row)
            for row in store.backend._connection().execute(
                'SELECT owner_kind, owner_id, owner, target_id FROM durable_reference_index'
            )
        }


def test_a_citation_of_mirrored_memory_is_a_locator_into_its_note_file(tmp_path, monkeypatch):
    _home, cfg, _note = _import(tmp_path, monkeypatch)
    with closing(MemoryStore(cfg)) as store:
        mirror = _mirror_holding(store, BETA)
        record = store.remember(
            'the second section explains beta', citations=(CitationInput(mirror.id, target_quote=BETA),),
        ).record

    (entry,) = record.citations
    scope = mirror.metadata['_daecore_source_id']
    locator = locator_from_binding(entry['target_binding'], quote=BETA, span=entry['target_span'])
    assert (locator.scope, locator.path, locator.cited) == (scope, 'raw_memories.md', 'section')
    assert locator.heading.path == ('Native Memory', 'Second')
    # The span is in the file's normalized text, not in the mirrored passage.
    start, end = entry['target_span']
    assert normalize_document_text(NOTE).encode('utf-8')[start:end] == BETA.encode('utf-8')
    # Cleanup follows the memory; the citation lookup independently names its file.
    assert {row for row in _reference_rows(cfg) if row[1] == record.id} == {
        ('record', record.id, 'body', mirror.id),
    }
    with closing(MemoryStore(cfg)) as store:
        row = store.backend._connection().execute(
            "SELECT document_id FROM canonical_citations WHERE owner_kind = 'record' AND owner_id = ?", (record.id,),
        ).fetchone()
        assert row[0] == document_id(scope, 'raw_memories.md')


def test_a_note_file_changed_since_its_sync_refuses_citations_until_the_next_sync(tmp_path, monkeypatch):
    home, cfg, note = _import(tmp_path, monkeypatch)
    note.write_bytes(NOTE.replace('Alpha', 'Gamma').encode('utf-8'))
    with closing(MemoryStore(cfg)) as store:
        mirror = _mirror_holding(store, BETA)
        with pytest.raises(CitationError) as refused:
            store.remember('beta is cited too early', citations=(CitationInput(mirror.id, target_quote=BETA),))
    assert (refused.value.code, refused.value.retryable) == ('citation_lookup_failed', True)

    import_native_memory_sources(cfg, [discover_native_memory_sources(home)[0]])
    with closing(MemoryStore(cfg)) as store:
        assert _mirror_holding(store, BETA).id == mirror.id
        record = store.remember(
            'beta is cited after the sync', citations=(CitationInput(mirror.id, target_quote=BETA),),
        ).record
    assert [entry['target_id'] for entry in record.citations] == [mirror.id]


def test_one_citation_batch_reads_a_mirrored_file_once_and_rechecks_the_next_batch(tmp_path, monkeypatch):
    from daecore.memory import mirrored_documents

    _home, cfg, note = _import(tmp_path, monkeypatch)
    reads = []
    open_file = mirrored_documents.read_bounded_regular

    def counted(path, **kwargs):
        if path == note:
            reads.append(path)
        return open_file(path, **kwargs)

    monkeypatch.setattr(mirrored_documents, 'read_bounded_regular', counted)
    with closing(MemoryStore(cfg)) as store:
        mirror = _mirror_holding(store, BETA)
        quotes = [f'[reason {number}]' for number in range(32)]
        record = store.remember(' '.join(quotes), citations=tuple(
            CitationInput(mirror.id, source_quote=quote, target_quote=BETA) for quote in quotes
        )).record
        assert len(record.citations) == 32
        assert reads == [note]
        note.write_bytes(NOTE.replace('Alpha', 'Gamma').encode('utf-8'))
        with pytest.raises(CitationError, match='changed since its last sync'):
            store.remember('another observation', citations=(CitationInput(mirror.id, target_quote=BETA),))
        assert reads == [note, note]


def test_a_quote_holding_the_title_line_recall_shows_is_refused_with_its_reason(tmp_path, monkeypatch):
    words = 'The staging cluster uses port 3001.'
    _home, cfg, _note = _import(tmp_path, monkeypatch, text=f'{words}\n')
    with closing(MemoryStore(cfg)) as store:
        mirror = _mirror_holding(store, words)
        assert mirror.content != words, 'the parser shows a title line before the words'
        with pytest.raises(CitationError, match='title and heading lines') as refused:
            store.remember('staging listens on 3001', citations=(CitationInput(mirror.id, target_quote=mirror.content),))
        assert refused.value.code == 'quote_not_found'
        record = store.remember(
            'staging listens on 3001', citations=(CitationInput(mirror.id, target_quote=words),),
        ).record
    assert [entry['target_quote'] for entry in record.citations] == [words]


def test_a_rebuilt_reference_index_holds_exactly_the_rows_its_writers_recorded(tmp_path, monkeypatch):
    """Cleanup and document lookup indexes rebuild the same distinct projections
    of body, note and correction citations from their canonical payloads."""
    _home, cfg, _note = _import(tmp_path, monkeypatch)
    with closing(MemoryStore(cfg)) as store:
        mirror = _mirror_holding(store, BETA)
        cited = CitationInput(mirror.id, target_quote=BETA)
        record = store.remember('beta is documented', citations=(cited,)).record
        annotate_record(store, record.id, content='Checked against the note.', citations=(cited,),
            expected_revisions=reviewed_revisions(store, record.id),
        )
        stale = store.remember('beta was never documented').record
        supersede_record(
            store, stale.id, reason='corrected against the note',
            reason_citations=(CitationInput(mirror.id, source_quote='corrected'),),
            expected_revisions=reviewed_revisions(store, stale.id),
        )
        citations_sql = 'SELECT * FROM canonical_citations ORDER BY edge_id'
        citation_rows = [tuple(row) for row in store.backend._connection().execute(citations_sql)]
        assert len(citation_rows) == 3
    written = _reference_rows(cfg)
    assert not any(row[3].startswith('doc_') for row in written)
    assert {row[2] for row in written if row[3] == mirror.id} == {'body', 'note', 'correction'}

    with closing(MemoryStore(cfg)) as store:
        conn = store.backend._connection()
        conn.execute('DELETE FROM durable_reference_index')
        conn.execute('DELETE FROM canonical_citations')
        conn.execute("DELETE FROM runtime_state WHERE key = 'durable_reference_index_revision'")
        conn.commit()
    assert _reference_rows(cfg) == written
    with closing(MemoryStore(cfg)) as store:
        assert [tuple(row) for row in store.backend._connection().execute(citations_sql)] == citation_rows
