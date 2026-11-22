"""Document citations read against the index: found, probably moved, stale, or not available."""

from __future__ import annotations

import hashlib
from contextlib import closing

import pytest

from daecore.documents.locators import locate_citation, locate_records_file
from daecore.documents.outline import outline_document
from daecore.storage.index import connections
from daecore.storage.index.citation_reading import NOT_AVAILABLE, IndexCitationView
from daecore.storage.index.document_writers import IndexedDocument, delete_document, write_document
from daecore.storage.index.link_view import IndexLinkView
from tests._helpers.serving_index import create_index

NOTES = '# Deploys\n\nRebuild the index before every deploy.\n'
QUOTE = 'Rebuild the index before every deploy.'
RECORDS = b'{"id": 1}\n'


@pytest.fixture
def conn(tmp_path):
    path = tmp_path / 'index.db'
    create_index(path)
    with closing(connections.open_db(path)) as connection:
        yield connection


def _write(conn, path, text=NOTES, *, scope='ws-a'):
    write_document(conn, IndexedDocument(
        workspace_id=scope, source_path=path, corpus_state='live',
        input_sha256=hashlib.sha256(text.encode()).hexdigest(),
        outline=outline_document(text, markdown=path.endswith('.md')),
    ))


def _write_records(conn, path, data=RECORDS):
    write_document(conn, IndexedDocument(
        workspace_id='ws-a', source_path=path, corpus_state='live',
        input_sha256=hashlib.sha256(data).hexdigest(), outline=None, record_units=(data.decode('utf-8'),),
    ))


def _cited(path='docs/deploy.md', text=NOTES, **kwargs):
    kwargs.setdefault('quote', QUOTE)
    locator = locate_citation(outline_document(text, markdown=True), scope='ws-a', path=path, **kwargs)
    return locator.to_binding(), locator.quote


def _read(conn, cited, *, visible=('ws-a',), roots=None):
    binding, quote = cited
    return IndexCitationView(conn, visible, roots=roots).read(binding, quote=quote)


def test_a_cited_file_at_its_path_is_read_there(conn) -> None:
    _write(conn, 'docs/deploy.md')
    reading = _read(conn, _cited())
    assert (reading.status, reading.path, reading.moved, reading.heading) == (
        'current', 'docs/deploy.md', False, ('Deploys',),
    )
    assert NOTES.encode()[reading.span[0]:reading.span[1]] == QUOTE.encode()


def test_a_file_moved_unchanged_is_read_where_it_probably_went(conn) -> None:
    _write(conn, 'docs/archive/deploy.md')
    reading = _read(conn, _cited())
    assert (reading.status, reading.path, reading.moved) == ('current', 'docs/archive/deploy.md', True)


@pytest.mark.parametrize('elsewhere', [
    [('docs/a.md', NOTES), ('docs/b.md', NOTES)],
    [('docs/moved.md', NOTES + '\nAnd a new line.\n')],
    [],
])
def test_two_candidates_a_moved_and_edited_file_or_none_leave_it_stale(conn, elsewhere) -> None:
    for path, text in elsewhere:
        _write(conn, path, text)
    reading = _read(conn, _cited())
    assert (reading.status, reading.path, reading.moved, reading.document_id) == (
        'stale', 'docs/deploy.md', False, None,
    )


def test_a_file_still_at_its_path_is_read_there_never_at_an_unchanged_copy(conn) -> None:
    _write(conn, 'docs/deploy.md', NOTES.replace('before', 'ahead of'))
    _write(conn, 'docs/copy.md')
    reading = _read(conn, _cited())
    assert (reading.status, reading.path, reading.moved) == ('stale', 'docs/deploy.md', False)


def test_a_file_that_leaves_and_returns_recovers_its_citations(conn) -> None:
    cited = _cited()
    _write(conn, 'docs/deploy.md')
    assert _read(conn, cited).status == 'current'
    delete_document(conn, 'ws-a', 'docs/deploy.md')
    assert _read(conn, cited).status == 'stale'
    _write(conn, 'docs/deploy.md')
    assert _read(conn, cited).status == 'current'


def test_a_reader_who_may_not_see_the_scope_learns_nothing(conn) -> None:
    _write(conn, 'docs/deploy.md')
    assert _read(conn, _cited(), visible=('ws-b',)) is NOT_AVAILABLE
    # A copy in a scope the reader sees never stands in for the hidden one.
    _write(conn, 'docs/deploy.md', scope='ws-b')
    assert _read(conn, _cited(), visible=('ws-b',)) is NOT_AVAILABLE


def test_a_records_file_moved_unchanged_is_found_by_its_bytes(conn) -> None:
    whole = locate_records_file(
        scope='ws-a', path='data/r.jsonl', input_digest=hashlib.sha256(RECORDS).digest(), quote=None,
    )
    _write_records(conn, 'data/moved.jsonl')
    reading = _read(conn, (whole.to_binding(), None))
    assert (reading.status, reading.path, reading.moved) == ('current', 'data/moved.jsonl', True)


def test_judging_a_citation_does_not_hydrate_the_files_written_links(conn):
    text = NOTES + '\n'.join(f'[Link {number}](other.md)' for number in range(1_000))
    _write(conn, 'docs/deploy.md', text)
    assert conn.execute('SELECT COUNT(*) FROM document_links').fetchone()[0] == 1_000
    reads = []
    conn.set_trace_callback(reads.append)
    try:
        assert _read(conn, _cited(text=text)).status == 'current'
    finally:
        conn.set_trace_callback(None)
    assert not any('from document_links' in sql.lower() for sql in reads)


@pytest.mark.parametrize('records', [False, True], ids=['text', 'records'])
def test_a_probable_move_stops_after_two_matching_files(conn, records):
    if records:
        locator = locate_records_file(
            scope='ws-a', path='data/missing.jsonl', input_digest=hashlib.sha256(RECORDS).digest(), quote=None,
        )
        cited = locator.to_binding(), None
    else:
        cited = _cited()
    work = []
    for count in (20, 200):
        for number in range(count):
            if records:
                _write_records(conn, f'data/copy{number}.jsonl')
            else:
                _write(conn, f'docs/copy{number}.md')
        instructions = 0

        def progress():
            nonlocal instructions
            instructions += 1
            return 0

        conn.set_progress_handler(progress, 1)
        try:
            reading = _read(conn, cited)
        finally:
            conn.set_progress_handler(None, 0)
        assert (reading.status, reading.document_id, reading.moved) == ('stale', None, False)
        work.append(instructions)
    # More identical copies must not make an already ambiguous lookup scan
    # the whole matching population. Leave room for B-tree depth differences.
    assert work[1] <= work[0] * 2, work


@pytest.mark.parametrize('records', [False, True], ids=['text', 'records'])
def test_hidden_move_candidates_do_not_change_results(conn, records):
    if records:
        locator = locate_records_file(scope='ws-a', path='gone.jsonl', input_digest=hashlib.sha256(RECORDS).digest(), quote=None)
        cited = locator.to_binding(), None
        write = _write_records
    else:
        cited, write = _cited(), _write
    write(conn, 'live.jsonl' if records else 'live.md')
    # Copies under a workspace registered inside this one belong to it: they
    # neither make the move ambiguous nor use up the two files a lookup compares.
    for number in range(3):
        write(conn, f'inner/copy{number}.jsonl' if records else f'inner/copy{number}.md')
    normal = _read(conn, cited, roots={'ws-a': '/work', 'ws-inner': '/work/inner'})
    assert normal.status == 'current' and normal.moved
    assert _read(conn, cited).status == 'stale'


@pytest.mark.parametrize('folded', [False, True])
def test_document_eligibility_agrees_in_queries_cache_reads_and_integrity_checks(conn, folded):
    # A workspace registered at `private` keeps that folder out of the enclosing scope.
    view = IndexLinkView(conn, ['workspace'], fold_case=folded,
                         roots={'workspace': '/work', 'nested': '/work/private'})
    policy = view.visibility('workspace')
    assert type(policy).from_key(policy.key) == policy
    for origin, path, expected in (
        ('corpus', 'guide.md', True),
        ('corpus', 'archive/guide.md', True),
        ('imported', 'guide.md', False),
        ('corpus', 'private', False),
        ('corpus', 'private/guide.md', False),
        ('corpus', 'Private/guide.md', not folded),
        ('corpus', 'private0/guide.md', True),
        ('corpus', 'private.md', True),
    ):
        columns = origin, path, path.casefold()
        query, parameters = policy.sql(alias='d')
        admitted, checked = conn.execute(
            'WITH d(origin, source_path, source_path_key, visibility) AS (VALUES (?, ?, ?, ?)) '
            f'SELECT ({query}), ({policy.row_sql("d.visibility", alias="d")}) FROM d',
            (*columns, policy.key, *parameters),
        ).fetchone()
        assert (bool(admitted), bool(checked), policy.admits(*columns)) == (expected,) * 3


def test_a_citation_of_an_imported_memory_is_judged_only_where_the_file_it_names_places_the_memory(conn) -> None:
    """Placed nowhere yet: not judged. Placed in the named file: judged in its own words. Placed in another file, as
    another device's same memory is: the named file does not hold it."""
    from daecore.storage.index.document_writers import write_mirrored_document
    from tests._helpers.evidence_ids import imp_ref
    from tests._helpers.records import source_id_fixture

    scope, other = source_id_fixture('imported:codex'), source_id_fixture('imported:claude-code')
    memory = imp_ref('deploy note')
    start = NOTES.encode().index(QUOTE.encode())
    words = (start, start + len(QUOTE.encode()))
    locator = locate_citation(outline_document(NOTES, markdown=True), scope=scope, path='MEMORY.md', quote=QUOTE,
                              passage=words)

    def place(source, path):
        write_mirrored_document(conn, IndexedDocument(
            workspace_id=source, source_path=path, corpus_state='live', origin='imported',
            input_sha256=hashlib.sha256(NOTES.encode()).hexdigest(), outline=outline_document(NOTES, markdown=True),
        ), [(memory, *words)])

    def read():
        return IndexCitationView(conn, None).read(locator.to_binding(), quote=locator.quote, target_id=memory)

    assert read() is None
    place(scope, 'MEMORY.md')
    assert (read().status, read().moved) == ('current', False)
    place(scope, 'memory_summary.md')
    assert read().status == 'stale'
    place(other, 'MEMORY.md')
    assert read().status == 'stale'
    with pytest.raises(ValueError, match='judged with the memory it names'):
        IndexCitationView(conn, None).read(locator.to_binding(), quote=locator.quote)


def test_a_cached_judgement_of_an_imported_citation_follows_where_search_places_its_memory(conn) -> None:
    """A citation carried from another device names that device's file. Its cached judgement follows the memory in
    and out of this device's files: stale while another source's file holds it, not judged while none does."""
    from daecore.evidence_identity import EvidenceKind, derive
    from daecore.storage.index.citation_reading import read_judged_statuses, write_citation_statuses
    from daecore.storage.index.document_writers import (
        delete_document,
        remove_document_member,
        write_mirrored_document,
    )
    from tests._helpers.evidence_ids import imp_ref, mem_ref
    from tests._helpers.records import source_id_fixture

    named, here = source_id_fixture('imported:codex'), source_id_fixture('imported:claude-code')
    memory, citing = imp_ref('carried note'), mem_ref('carrier')
    start = NOTES.encode().index(QUOTE.encode())
    words = (start, start + len(QUOTE.encode()))
    locator = locate_citation(outline_document(NOTES, markdown=True), scope=named, path='MEMORY.md', quote=QUOTE,
                              passage=words)
    entry = {'edge_id': derive(EvidenceKind.EDGE, 'carried citation'), 'target_id': memory,
             'target_binding': locator.to_binding(), 'target_quote': locator.quote}

    def place():
        write_mirrored_document(conn, IndexedDocument(
            workspace_id=here, source_path='MEMORY.md', corpus_state='live', origin='imported',
            input_sha256=hashlib.sha256(NOTES.encode()).hexdigest(), outline=outline_document(NOTES, markdown=True),
        ), [(memory, *words)])

    def judged():
        (row,) = read_judged_statuses(conn, [citing])
        read = IndexCitationView(conn, None).read(entry['target_binding'], quote=entry['target_quote'],
                                                  edge_id=entry['edge_id'], target_id=memory)
        return row[10], read.status if read is not None else None

    write_citation_statuses(conn, citing, [('body', entry)], citing_scope=None)
    assert judged() == (None, None)
    place()
    assert judged() == ('stale', 'stale')
    remove_document_member(conn, memory)
    assert judged() == (None, None)
    place()
    delete_document(conn, here, 'MEMORY.md')
    assert judged() == (None, None)
    # The named file present with another memory: the citation still reads stale, as the index's rules accept.
    from daecore.storage.index.document_schema import document_integrity_faults

    place()
    write_mirrored_document(conn, IndexedDocument(
        workspace_id=named, source_path='MEMORY.md', corpus_state='live', origin='imported',
        input_sha256=hashlib.sha256(NOTES.encode()).hexdigest(), outline=outline_document(NOTES, markdown=True),
    ), [(imp_ref('another memory'), *words)])
    assert judged() == ('stale', 'stale')
    assert 'present cited document judged elsewhere' not in document_integrity_faults(conn)
