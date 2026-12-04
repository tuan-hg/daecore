"""Citing mirrored memory: a citation is a locator into the host note file.

A mirrored record reflects one passage of a note file somebody else owns, so a
citation of it names that file and the words in it, read from the file itself
when the agent cites, inside the passage the file's accepted version places it
at. Every fixture imports a real note file through the native importer, so the
digest a citation is checked against is the one a sync really stores.
"""
from __future__ import annotations

from contextlib import closing

import pytest

from daecore.documents.identity import document_id
from daecore.documents.locators import locator_from_binding
from daecore.documents.text import normalize_document_text
from daecore.memory.correction import supersede_record
from daecore.memory.correction_request import CorrectionRequest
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
    note = folder / 'MEMORY.md'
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
            for row in store.database._connection().execute(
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
    assert (locator.scope, locator.path, locator.cited) == (scope, 'MEMORY.md', 'section')
    assert locator.heading.path == ('Native Memory', 'Second')
    # The span is in the file's normalized text, not in the mirrored passage.
    start, end = entry['target_span']
    assert normalize_document_text(NOTE).encode('utf-8')[start:end] == BETA.encode('utf-8')
    # Cleanup follows the memory; the citation lookup independently names its file.
    assert {row for row in _reference_rows(cfg) if row[1] == record.id} == {
        ('record', record.id, 'body', mirror.id),
    }
    with closing(MemoryStore(cfg)) as store:
        row = store.database._connection().execute(
            'SELECT document_id FROM canonical_citations WHERE holder_id = ?', (record.id,),
        ).fetchone()
        assert row[0] == document_id(scope, 'MEMORY.md')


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


def test_a_quote_holding_the_heading_lines_recall_shows_is_refused_with_its_reason(tmp_path, monkeypatch):
    words = 'The staging cluster uses port 3001.'
    # The headings above these words are not next to them in the file, so the passage as shown is not its text.
    _home, cfg, _note = _import(tmp_path, monkeypatch, text=f'# Staging\n\nThree nodes.\n\n## Ports\n\n{words}\n')
    with closing(MemoryStore(cfg)) as store:
        mirror = _mirror_holding(store, words)
        assert mirror.content == f'# Staging\n\n## Ports\n\n{words}', 'the parser shows the headings above the words'
        with pytest.raises(CitationError, match='title and heading lines') as refused:
            store.remember('staging listens on 3001', citations=(CitationInput(mirror.id, target_quote=mirror.content),))
        assert refused.value.code == 'quote_not_found'
        record = store.remember(
            'staging listens on 3001', citations=(CitationInput(mirror.id, target_quote=words),),
        ).record
    assert [entry['target_quote'] for entry in record.citations] == [words]


def test_a_quote_must_lie_in_the_cited_memorys_own_passage(tmp_path, monkeypatch):
    _home, cfg, _note = _import(tmp_path, monkeypatch)
    with closing(MemoryStore(cfg)) as store:
        beta = _mirror_holding(store, BETA)
        # These words occur once in the file, but in the first section's passage, not the cited memory's.
        with pytest.raises(CitationError, match='does not occur in the cited passage') as refused:
            store.remember('alpha is cited through beta',
                           citations=(CitationInput(beta.id, target_quote='Alpha context'),))
    assert refused.value.code == 'quote_not_found'


def test_an_imported_memory_cited_without_a_quote_is_refused_and_nothing_is_saved(tmp_path, monkeypatch):
    _home, cfg, _note = _import(tmp_path, monkeypatch)
    with closing(MemoryStore(cfg)) as store:
        mirror = _mirror_holding(store, BETA)
        before = (len(store.list_records()), len(store.list_events()))
        with pytest.raises(CitationError) as refused:
            store.remember('the second section explains beta', citations=(CitationInput(mirror.id),))
        assert (refused.value.code, refused.value.field) == ('quote_required', 'target_quote')
        assert (len(store.list_records()), len(store.list_events())) == before


def test_words_the_file_repeats_are_cited_where_the_cited_memory_holds_them(tmp_path, monkeypatch):
    words = 'Run the checks first.'
    _home, cfg, _note = _import(tmp_path, monkeypatch,
                                text=f'# Notes\n\n## Deploys\n\n{words}\n\n## Releases\n\n{words}\n')
    with closing(MemoryStore(cfg)) as store:
        releases = _mirror_holding(store, '## Releases')
        full = store.remember('releases run the checks first',
                              citations=(CitationInput(releases.id, target_quote=words),)).record
        quoted = store.remember(
            'releases check first', citations=(CitationInput(releases.id, target_quote='the checks'),),
        ).record

    for record in (full, quoted):
        (entry,) = record.citations
        locator = locator_from_binding(entry['target_binding'], quote=entry['target_quote'], span=entry['target_span'])
        assert locator.heading.path == ('Notes', 'Releases')


def test_a_quote_that_left_the_cited_memory_is_not_current_where_a_neighbour_holds_it(tmp_path, monkeypatch):
    """Two memories of one long section say the same sentence; the cited one loses the quoted word and the
    citation stops being current, though the same word with the same words around it remains in its neighbour."""
    from daecore.memory import index_projection
    from daecore.memory.citation_upkeep import judge_document_entries
    from daecore.memory.consent import consent_state
    from daecore.memory.mirrored_documents import publish_imported_files
    from daecore.storage.index import connections, model_policy
    from tests._helpers.serving_index import create_index

    filler = 'These words fill out one paragraph of the notes. ' * 30
    sentence = 'The needle sits in the middle of this sentence. '
    text = f'# Notes\n\n## Long\n\nAlpha opens. {filler}{sentence}{filler}\n\nBeta follows. {filler}{sentence}{filler}\n'
    home, cfg, note = _import(tmp_path, monkeypatch, text=text)
    with closing(MemoryStore(cfg)) as store:
        beta = _mirror_holding(store, 'Beta follows.')
        (entry,) = store.remember('beta holds the needle',
                                  citations=(CitationInput(beta.id, target_quote='needle'),)).record.citations
    note.write_bytes(text.replace(f'Beta follows. {filler}The needle', f'Beta follows. {filler}The pin').encode())
    import_native_memory_sources(cfg, [discover_native_memory_sources(home)[0]])
    path = tmp_path / 'index.db'
    create_index(path)
    dimensions = model_policy.infer_embed_dim(model_policy.EMBED_MODEL)
    with closing(MemoryStore(cfg)) as store, closing(connections.open_db(path)) as conn:
        assert _mirror_holding(store, 'Beta follows.').id == beta.id
        mirrors = [record for record in store.list_records() if not record.is_owned]
        for record in mirrors:
            index_projection.project_record(conn, record, [0.25] * dimensions, consent=consent_state())
        publish_imported_files(conn, store.database)
        conn.commit()
        assert judge_document_entries(conn, [entry], roots={}) == ['stale']


def test_two_memories_of_one_section_cited_by_the_same_words_are_two_citations(tmp_path, monkeypatch):
    """A long section is two memories; citing each with the same quote keeps both citations, while citing one
    memory again by the same words stays one citation."""
    filler = 'These words fill out one paragraph of the notes. ' * 30
    sentence = 'The needle sits in the middle of this sentence. '
    text = f'# Notes\n\n## Long\n\nAlpha opens. {filler}{sentence}{filler}\n\nBeta follows. {filler}{sentence}{filler}\n'
    _home, cfg, _note = _import(tmp_path, monkeypatch, text=text)
    with closing(MemoryStore(cfg)) as store:
        alpha, beta = _mirror_holding(store, 'Alpha opens.'), _mirror_holding(store, 'Beta follows.')
        cited = store.remember('both memories hold the needle', citations=(
            CitationInput(alpha.id, target_quote='needle'), CitationInput(beta.id, target_quote='needle'),
            CitationInput(beta.id, target_quote='needle'),
        )).record.citations
        assert [entry['target_id'] for entry in cited] == [alpha.id, beta.id]
        assert len({entry['edge_id'] for entry in cited}) == 2


def test_a_memory_that_left_its_file_is_refused_until_the_next_sync(tmp_path, monkeypatch):
    home, cfg, note = _import(tmp_path, monkeypatch)
    note.write_bytes(NOTE.replace('## Second\r\nBeta context for the second section.\r\n', '').encode('utf-8'))
    import_native_memory_sources(cfg, [discover_native_memory_sources(home)[0]])
    with closing(MemoryStore(cfg)) as store:
        # The memory waits to be withdrawn; the file no longer holds its words.
        beta = _mirror_holding(store, BETA)
        with pytest.raises(CitationError, match='has no place in its note file') as refused:
            store.remember('beta is cited after it left', citations=(CitationInput(beta.id, target_quote=BETA),))
    assert (refused.value.code, refused.value.retryable) == ('citation_lookup_failed', True)


def test_a_rebuilt_reference_index_holds_exactly_the_rows_its_writers_recorded(tmp_path, monkeypatch):
    """Cleanup and document lookup indexes rebuild the same distinct projections
    of body citations from their canonical payloads."""
    _home, cfg, _note = _import(tmp_path, monkeypatch)
    with closing(MemoryStore(cfg)) as store:
        mirror = _mirror_holding(store, BETA)
        cited = CitationInput(mirror.id, target_quote=BETA)
        store.remember('beta is documented', citations=(cited,))
        store.remember('beta is documented twice', citations=(cited,))
        stale = store.remember('beta was never documented').record
        supersede_record(
            store, stale.id, CorrectionRequest(
                reason='corrected against the note', expected_revisions=reviewed_revisions(store, stale.id),
            ),
        )
        citations_sql = 'SELECT * FROM canonical_citations ORDER BY edge_id'
        citation_rows = [tuple(row) for row in store.database._connection().execute(citations_sql)]
        assert len(citation_rows) == 2
    written = _reference_rows(cfg)
    assert not any(row[3].startswith('doc_') for row in written)
    assert {row[2] for row in written if row[3] == mirror.id} == {'body'}

    with closing(MemoryStore(cfg)) as store:
        conn = store.database._connection()
        conn.execute('DELETE FROM durable_reference_index')
        conn.execute('DELETE FROM canonical_citations')
        conn.execute("DELETE FROM runtime_state WHERE key = 'durable_reference_index_revision'")
        conn.commit()
    assert _reference_rows(cfg) == written
    with closing(MemoryStore(cfg)) as store:
        assert [tuple(row) for row in store.database._connection().execute(citations_sql)] == citation_rows
