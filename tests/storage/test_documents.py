"""Indexed documents: rows, outlines, anchors, shared text and its retention."""

from __future__ import annotations

import hashlib
from dataclasses import replace

import pytest

from daecore.documents import identity
from daecore.documents.outline import outline_document
from daecore.evidence_identity import EvidenceKind, parse_canonical
from daecore.storage.database import DB_ERRORS
from daecore.storage.index import (
    chunk_projection,
    connections,
    document_schema,
    document_writers,
    errors,
    profiles,
)
from daecore.storage.index import document_reads as documents
from daecore.storage.index.payloads import reference_batches, unreferenced_payloads, verify_payloads
from tests._helpers.chunks import make_chunk, project_chunks
from tests._helpers.earlier_words import earlier_word_rule

MARKDOWN = (
    '# Guide\n\nIntro é.\n\n<a id="top-anchor"></a>\n\n'
    '## Setup {#setup}\n\nSteps to follow.\n\n## Setup\n\nAgain.\n'
)


@pytest.fixture
def conn(tmp_path):
    connection = connections.open_db(tmp_path / 'index.db', encryption_key=b'x' * 32)
    chunk_projection.init_schema(connection)
    try:
        yield connection
    finally:
        connection.close()


def _document(
    text: str | None = MARKDOWN,
    *,
    path: str = 'docs/guide.md',
    workspace: str = 'ws-a',
    state: str = 'live',
    markdown: bool = True,
) -> document_writers.IndexedDocument:
    raw = (text or 'record bytes').encode('utf-8')
    return document_writers.IndexedDocument(
        workspace_id=workspace,
        source_path=path,
        corpus_state=state,
        input_sha256=hashlib.sha256(raw).hexdigest(),
        outline=outline_document(text, markdown=markdown) if text is not None else None,
        record_units=('record bytes',) if text is None else None,
    )


def _write(conn, document) -> bool:
    conn.execute('BEGIN')
    changed = document_writers.write_document(conn, document)
    conn.commit()
    return changed


def _rows(conn, table: str, doc_id: str) -> int:
    return conn.execute(
        f'SELECT COUNT(*) FROM {table} WHERE document_id = ?', (doc_id,),
    ).fetchone()[0]


@pytest.mark.parametrize(('maximum', 'expected'), [(5, 'First'), (10, 'First\n\nSec'), (40, 'First\n\nSecond é🙂')])
def test_record_opening_uses_retained_parser_order_without_search_passages(conn, maximum, expected):
    document = replace(_document(None, path='events.jsonl'), record_units=('First', 'Second é🙂'))
    _write(conn, document)
    doc_id = identity.document_id('ws-a', 'events.jsonl')
    assert documents.read_record_opening(conn, doc_id, maximum=maximum) == expected


def test_the_files_that_spell_a_memory_are_found_without_reading_the_others(conn):
    from daecore.documents.spelled_ids import decoded_text, shortest_spelling

    target, other = 'mem_' + '0123456789abcdef' * 4, 'mem_' + 'f' * 64
    short = target[:20]
    texts = [f'Use {short} here.\n', f'[a]({short.replace("_", "%5F")})\n', f'[a]({short.replace("_", "&#95;")})\n',
             f'[a]({short.replace("_", chr(92) + "_")})\n', f'See {target} and {other}.\n', f'Only {other[:16]}.\n',
             'mem_0123456 is too short.\n', 'No memory is named.\n']
    for number, text in enumerate(texts):
        _write(conn, _document(text, path=f'{number}.md'))
    _write(conn, replace(_document(None, path='rows.jsonl'), record_units=('First', f'uses {short}')))

    def spelling(memory):
        found = list(documents.document_texts_spelling(conn, shortest_spelling(memory)))
        every = [unit for unit in documents.retained_document_texts(conn)
                 if any(shortest_spelling(memory) in decoded_text(text) for *_rest, text in [unit])]
        named = {unit[1] for unit in every}
        assert {unit[1] for unit in found} == named and set(every) <= set(found)
        return named

    assert (len(spelling(target)), len(spelling(other)), spelling('mem_' + 'e' * 64)) == (6, 2, set())
    # The names follow the file: an edit that drops the memory, and a removal.
    _write(conn, _document('Nothing now.\n', path='0.md'))
    document_writers.delete_document(conn, 'ws-a', '1.md')
    assert len(spelling(target)) == 4


@pytest.mark.parametrize('at_once', [4, 1 << 18])
def test_words_no_passage_holds_are_kept_with_the_file(conn, monkeypatch, at_once):
    monkeypatch.setattr(document_writers, '_CUT_CHARACTERS', at_once)

    def loose(path):
        return [row[0] for row in conn.execute(
            'SELECT word FROM document_loose_words WHERE document_id = ? ORDER BY word', (identity.document_id('ws-a', path),))]

    document = _document('# Title\n\nalpha averylongword beta\n', path='cut.md')
    whole = ['# Title\n\nalpha averylongword beta']
    document_writers.write_document(conn, document, whole)
    assert loose('cut.md') == []
    # A cut inside a word leaves that word in no passage, even when nothing else about the file changed.
    assert not document_writers.write_document(conn, document, ['# Title\n\nalpha averylong', 'word beta'])
    assert loose('cut.md') == ['averylongword']
    document_writers.write_document(conn, document, whole)
    assert loose('cut.md') == []
    # A file written without its passages is still found by any of its words.
    document_writers.write_document(conn, document)
    assert loose('cut.md') == ['alpha', 'averylongword', 'beta', 'title']
    document_writers.delete_document(conn, 'ws-a', 'cut.md')
    assert not conn.execute('SELECT 1 FROM document_loose_words').fetchall()


def test_words_no_passage_holds_are_cut_again_by_a_new_word_rule(conn):
    run = '升级之前请先备份数据库'
    document, halves = _document(f'{run}\n', path='run.md'), [run[:5], run[5:]]

    def loose():
        return [row[0] for row in conn.execute('SELECT word FROM document_loose_words ORDER BY word')]

    with earlier_word_rule():
        for section, half in enumerate(halves):
            chunk, = project_chunks([make_chunk(half, source_path='run.md', section_path=str(section), workspace_id='ws-a')])
            chunk_projection.insert_chunk(conn, chunk=chunk, embedding=[1.0] + [0.0] * 767, now_epoch=0)
        document_writers.write_document(conn, document, halves)
    assert loose() == [run]
    document_writers.recut_loose_words(conn)
    assert loose() == [run[4:6]]


def test_a_file_s_whole_length_is_the_length_of_the_text_it_reads_back(conn):
    records = replace(_document(None, path='events.jsonl'), record_units=('First', 'Second é🙂'))
    for document in (_document(), records):
        _write(conn, document)
        stored = conn.execute('SELECT whole_length FROM documents WHERE id = ?', (document.id,)).fetchone()[0]
        assert stored == len(documents.read_whole_text(conn, document.id)) == len(document.whole_text)


def test_document_date_stays_bound_to_the_input_revision(conn, set_clock):
    from datetime import UTC, datetime

    from daecore.time_utils import parse_time

    document = replace(_document(), recorded_at='2026-09-03', time_basis='dated_in_document')
    assert _write(conn, document)
    stored = documents.read_document_by_id(conn, document.id)
    assert (stored.recorded_at, stored.time_basis) == ('2026-09-03', 'dated_in_document')
    # A caller without better provenance must not renew the date on an unchanged write.
    assert not _write(conn, replace(document, recorded_at=None, time_basis='first_indexed'))
    assert documents.read_document_by_id(conn, document.id).recorded_at == '2026-09-03'
    observed = datetime(2026, 10, 31, 12, tzinfo=UTC)
    set_clock(observed)
    changed = _document(MARKDOWN + '\nA new revision.\n')
    assert _write(conn, changed)
    after = documents.read_document_by_id(conn, changed.id)
    assert after.id == stored.id and after.input_sha256 != stored.input_sha256
    assert parse_time(after.recorded_at) == observed and after.time_basis == 'first_indexed'


@pytest.mark.parametrize('dates', [
    {'recorded_at': 'not a date'},
    {'first_indexed_at': 'not a date'},
    {'first_indexed_at': '2026-01-02'},
    {'recorded_at': '2026-01-02T03:04:05Z', 'time_basis': 'guessed'},
], ids=['recorded', 'indexed', 'a day where an instant belongs', 'basis'])
def test_a_document_date_must_be_one_the_index_can_read_back(conn, dates) -> None:
    with pytest.raises(ValueError, match='a document date must identify'):
        _write(conn, replace(_document(), **dates))
    conn.rollback()
    assert documents.read_document(conn, 'ws-a', 'docs/guide.md') is None


def test_a_document_round_trips_with_its_outline_anchors_and_text(conn) -> None:
    document = _document()
    assert _write(conn, document) is True

    stored = documents.read_document(conn, 'ws-a', 'docs/guide.md', include_text=True)
    assert stored is not None
    assert (stored.format, stored.corpus_state) == ('markdown', 'live')
    assert stored.entries == document.outline.entries
    assert stored.anchors == document.outline.anchors
    assert stored.text_length == len(MARKDOWN.encode('utf-8'))
    assert stored.text_sha256 == hashlib.sha256(MARKDOWN.encode('utf-8')).hexdigest()
    assert stored.text == MARKDOWN
    assert documents.read_document(conn, 'ws-a', 'docs/guide.md').text is None


def test_a_nested_heading_without_anchor_text_is_stored_without_failing(conn) -> None:
    assert _write(conn, _document('# Top\n\n> ## !!!\n\nBody.\n')) is True
    assert documents.read_document(conn, 'ws-a', 'docs/guide.md').anchors == ()


class _WriteBetweenReads:
    """A reader whose first document-row read lets another writer commit an edit."""

    def __init__(self, reader, on_first_row) -> None:
        self._reader = reader
        self._on_first_row = on_first_row
        self.payloads = reader.payloads

    @property
    def in_transaction(self) -> bool:
        return self._reader.in_transaction

    def execute(self, sql, parameters=()):
        cursor = self._reader.execute(sql, parameters)
        if self._on_first_row is not None and 'FROM documents WHERE id' in sql:
            row = cursor.fetchone()
            self._on_first_row()
            self._on_first_row = None
            return _OneRow(row)
        return cursor

    def rollback(self) -> None:
        self._reader.rollback()


class _OneRow:
    def __init__(self, row) -> None:
        self._row = row

    def fetchone(self):
        return self._row


def test_a_document_read_is_one_snapshot_while_an_edit_commits(tmp_path) -> None:
    path = tmp_path / 'shared.db'
    writer = connections.open_db(path, encryption_key=b'x' * 32)
    chunk_projection.init_schema(writer)
    reader = connections.open_db_readonly(path, encryption_key=b'x' * 32, allow_wal=True)
    reader.payloads.pause()
    try:
        _write(writer, _document())
        edited = '# Replaced\n\nEntirely different words.\n\n## Only\n\nOne section.\n'

        def _commit_edit() -> None:
            _write(writer, _document(edited))

        stored = documents.read_document(
            _WriteBetweenReads(reader, _commit_edit), 'ws-a', 'docs/guide.md', include_text=True,
        )
        # The read saw one revision whole: the text it names is the text whose
        # outline it returned, never the old text beside the new headings.
        assert stored.text == MARKDOWN
        assert stored.entries == outline_document(MARKDOWN, markdown=True).entries
        assert documents.read_document(reader, 'ws-a', 'docs/guide.md', include_text=True).text == edited
    finally:
        reader.close()
        writer.close()


def test_ids_are_typed_deterministic_and_the_root_entry_shares_the_file_id(conn) -> None:
    _write(conn, _document())
    stored = documents.read_document(conn, 'ws-a', 'docs/guide.md')

    assert parse_canonical(stored.id).kind is EvidenceKind.DOCUMENT
    assert stored.entry_ids[0] == stored.id == identity.document_id('ws-a', './docs//guide.md')
    assert len(set(stored.entry_ids)) == len(stored.entry_ids)
    first, second = (entry for entry in stored.entries if entry.title == 'Setup')
    assert first.path == second.path
    assert identity.heading_id('ws-a', 'docs/guide.md', first.path, 0) != identity.heading_id(
        'ws-a', 'docs/guide.md', second.path, 1,
    )
    assert identity.document_id('ws-b', 'docs/guide.md') != stored.id
    # Real filename whitespace must not collapse into another file's identity.
    assert identity.document_id('ws-a', ' docs/guide.md') != stored.id
    assert identity.document_id('ws-a', 'docs/guide.md ') != stored.id


def test_an_unchanged_document_is_left_alone_and_a_changed_one_replaced(conn) -> None:
    _write(conn, _document())
    assert _write(conn, _document()) is False

    edited = '# Other\n\nNew words.\n'
    assert _write(conn, _document(edited)) is True
    stored = documents.read_document(conn, 'ws-a', 'docs/guide.md', include_text=True)
    assert [entry.title for entry in stored.entries[1:]] == ['Other']
    assert stored.anchors == ()
    assert stored.text == edited


def test_a_record_file_is_a_document_without_text_or_outline(conn) -> None:
    _write(conn, _document(None, path='data/rows.csv'))
    stored = documents.read_document(conn, 'ws-a', 'data/rows.csv', include_text=True)

    assert stored.format == 'records'
    assert (stored.text_sha256, stored.text_length, stored.entries, stored.text) == (
        None, None, (), None,
    )


def test_failed_document_replacement_rolls_back_structure_text_and_withdrawals(conn) -> None:
    _write(conn, _document(LINKED))
    before = documents.read_document(conn, 'ws-a', 'docs/guide.md', include_text=True)
    withdrawals = [tuple(row) for row in conn.execute('SELECT reference FROM payload_withdrawals ORDER BY reference')]
    conn.execute('BEGIN')
    with pytest.raises(DB_ERRORS, match='CHECK constraint'):
        document_writers.write_document(conn, _document('# Replacement\n', state='invalid'))
    conn.rollback()
    assert documents.read_document(conn, 'ws-a', 'docs/guide.md', include_text=True) == before
    assert [tuple(row) for row in conn.execute('SELECT reference FROM payload_withdrawals ORDER BY reference')] == withdrawals
    assert _write(conn, _document('# Replacement\n')) is True
    assert documents.read_document(conn, 'ws-a', 'docs/guide.md', include_text=True).text == '# Replacement\n'


def test_deleting_a_document_removes_its_outline_and_anchors(conn) -> None:
    _write(conn, _document())
    doc_id = identity.document_id('ws-a', 'docs/guide.md')
    assert _rows(conn, 'document_outline', doc_id) and _rows(conn, 'document_anchors', doc_id)

    conn.execute('BEGIN')
    assert document_writers.delete_document(conn, 'ws-a', 'docs/guide.md') is True
    conn.commit()

    assert documents.read_document(conn, 'ws-a', 'docs/guide.md') is None
    assert _rows(conn, 'document_outline', doc_id) == 0
    assert _rows(conn, 'document_anchors', doc_id) == 0


def test_replacing_a_workspace_keeps_other_workspaces(conn) -> None:
    _write(conn, _document(workspace='ws-a'))
    _write(conn, _document(workspace='ws-b'))
    keep = _document('# Kept\n', path='docs/kept.md', workspace='ws-a')

    conn.execute('BEGIN')
    document_writers.replace_workspace_documents(conn, 'ws-a', [keep])
    conn.commit()

    assert documents.read_document(conn, 'ws-a', 'docs/guide.md') is None
    assert documents.read_document(conn, 'ws-a', 'docs/kept.md') is not None
    assert documents.read_document(conn, 'ws-b', 'docs/guide.md') is not None


def test_document_text_is_retained_while_any_row_references_it(conn) -> None:
    from tests._helpers.chunks import make_chunk, project_chunks

    digest = hashlib.sha256(MARKDOWN.encode('utf-8')).digest()
    _write(conn, _document())
    assert unreferenced_payloads(conn, [digest]) == set()

    # The same bytes as a searchable passage: one catalog object, two owners.
    chunk = project_chunks([make_chunk(MARKDOWN, source='docs')], source_name='docs')[0]
    chunk_projection.insert_chunk(conn, chunk=chunk, embedding=[1.0] + [0.0] * 767, now_epoch=0)
    conn.commit()

    conn.execute('BEGIN')
    document_writers.delete_document(conn, 'ws-a', 'docs/guide.md')
    conn.commit()
    withdrawn = {row[0] for row in conn.execute('SELECT reference FROM payload_withdrawals')}
    assert digest.hex() in withdrawn
    assert unreferenced_payloads(conn, [digest]) == set()

    conn.execute('DELETE FROM chunks')
    conn.commit()
    assert unreferenced_payloads(conn, [digest]) == {digest}


def test_a_file_edited_undone_and_edited_again_before_reclamation_is_indexed(conn) -> None:
    first = '# Guide\n\nFirst words.\n'
    _write(conn, _document(first))
    _write(conn, _document('# Guide\n\nSecond words.\n'))
    _write(conn, _document(first))
    # Its first words leave a second time while their first withdrawal still waits.
    assert _write(conn, _document('# Guide\n\nThird words.\n'))
    withdrawn = [row[0] for row in conn.execute('SELECT reference FROM payload_withdrawals')]
    assert withdrawn.count(hashlib.sha256(first.encode('utf-8')).hexdigest()) == 1


def test_root_membership_walks_every_document_text(conn) -> None:
    _write(conn, _document())
    _write(conn, _document(None, path='data/rows.csv'))
    references = {key for batch in reference_batches(conn) for key in batch}

    assert hashlib.sha256(MARKDOWN.encode('utf-8')).digest() in references


def test_publication_verification_reads_document_texts_within_a_byte_budget(conn, monkeypatch) -> None:
    from daecore.storage.index.payloads import READ_BYTES, IndexPayloads

    # Large texts, each under the budget and together over it, as whole documents can be.
    size = READ_BYTES // 2
    for index in range(3):
        _write(conn, _document(f'# Note {index}\n\n' + 'w' * size + '\n', path=f'docs/n{index}.md'))
    real, reads = IndexPayloads.read, []

    def read(self, references):
        values = real(self, references)
        reads.append((len(values), sum(len(value) for value in values)))
        return values

    monkeypatch.setattr(IndexPayloads, 'read', read)
    verify_payloads(conn)

    assert max(total for _count, total in reads) > size
    assert all(count == 1 or total <= READ_BYTES for count, total in reads)


def test_publication_verification_rejects_a_mismatched_document_text(conn) -> None:
    _write(conn, _document())
    verify_payloads(conn)

    conn.execute('UPDATE documents SET text_length = text_length + 1')
    conn.commit()
    with pytest.raises(errors.SchemaMismatchError, match='document text length'):
        verify_payloads(conn)


def test_document_tables_are_part_of_the_checked_layout(conn) -> None:
    assert document_schema.document_schema_faults(conn) == []

    conn.execute('DROP INDEX document_anchor_name')
    conn.commit()
    assert document_schema.document_schema_faults(conn) == ['document_anchor_name']
    with pytest.raises(errors.SchemaMismatchError, match='document_anchor_name'):
        profiles.verify_schema(conn)
    with pytest.raises(errors.SchemaMismatchError, match='cold'):
        chunk_projection.init_schema(conn)


LINKED = (
    '---\nname: linked-note\n---\n# Linked\n\nSee [guide](guide.md#setup) and `specs/storage.md`.\n\n'
    '## Later\n\n[[other]]\n'
)


def test_written_links_and_the_declared_name_round_trip(conn) -> None:
    document = _document(LINKED, path='docs/linked.md')
    _write(conn, document)
    stored = documents.read_document(conn, 'ws-a', 'docs/linked.md')

    assert stored.links == document.outline.links
    assert [(link.kind, link.entry) for link in stored.links] == [
        ('markdown', 1), ('code', 1), ('wiki', 2),
    ]
    assert stored.declared_name == 'linked-note'


def test_rewriting_or_deleting_a_document_replaces_its_links(conn) -> None:
    doc_id = identity.document_id('ws-a', 'docs/linked.md')
    _write(conn, _document(LINKED, path='docs/linked.md'))
    assert _rows(conn, 'document_links', doc_id) == 3
    assert conn.execute('SELECT COUNT(*) FROM link_keys WHERE source_id=?', (doc_id,)).fetchone()[0] == 4
    before = list(documents.document_payload_membership(conn))

    _write(conn, _document(LINKED.replace('[[other]]', 'No link.'), path='docs/linked.md'))
    assert _rows(conn, 'document_links', doc_id) == 2
    assert conn.execute('SELECT COUNT(*) FROM link_keys WHERE source_id=?', (doc_id,)).fetchone()[0] == 3
    assert list(documents.document_payload_membership(conn)) != before

    conn.execute('BEGIN')
    document_writers.delete_document(conn, 'ws-a', 'docs/linked.md')
    conn.commit()
    assert _rows(conn, 'document_links', doc_id) == 0
    assert conn.execute('SELECT COUNT(*) FROM link_keys WHERE source_id=?', (doc_id,)).fetchone()[0] == 0


def test_integrity_checks_find_misplaced_links(conn) -> None:
    def link_faults() -> set[str]:
        return {fault for fault in document_schema.document_integrity_faults(conn) if 'link' in fault}

    _write(conn, _document(LINKED, path='docs/linked.md'))
    assert link_faults() == set()

    conn.execute('UPDATE document_links SET entry = 9 WHERE ordinal = 0')
    conn.execute('UPDATE document_links SET end_byte = 100000 WHERE ordinal = 1')
    conn.commit()
    assert link_faults() == {'link outside its outline', 'link beyond its text'}

    conn.execute('DELETE FROM documents')
    conn.commit()
    assert 'link without its text document' in link_faults()


def test_integrity_checks_find_orphans_and_passage_mismatches(conn) -> None:
    assert document_schema.document_integrity_faults(conn) == []
    _write(conn, _document())

    assert document_schema.document_integrity_faults(conn) == ['document without projected passages']
    conn.execute('DELETE FROM documents')
    conn.commit()
    assert set(document_schema.document_integrity_faults(conn)) == {
        'outline entry without its document',
        'anchor without its document',
        'loose word without its document',
    }
