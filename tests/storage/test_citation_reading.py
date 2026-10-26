"""Document citations read against the index: found, probably moved, stale, or not available."""

from __future__ import annotations

import hashlib
from contextlib import closing

import pytest

from daecore.documents.locators import locate_citation, locate_records_file
from daecore.documents.outline import outline_document
from daecore.storage.index import connections
from daecore.storage.index.citation_reading import NOT_AVAILABLE, IndexCitationView
from daecore.storage.index.document_state import IndexLinkView
from daecore.storage.index.document_writers import IndexedDocument, delete_document, write_document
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


def _write(conn, path, text=NOTES, *, scope='ws-a', state='live'):
    write_document(conn, IndexedDocument(
        workspace_id=scope, source_path=path, corpus_state=state,
        input_sha256=hashlib.sha256(text.encode()).hexdigest(),
        outline=outline_document(text, markdown=path.endswith('.md')),
    ))


def _write_records(conn, path, data=RECORDS, *, state='live'):
    write_document(conn, IndexedDocument(
        workspace_id='ws-a', source_path=path, corpus_state=state,
        input_sha256=hashlib.sha256(data).hexdigest(), outline=None, record_units=(data.decode('utf-8'),),
    ))


def _cited(path='docs/deploy.md', text=NOTES, **kwargs):
    kwargs.setdefault('quote', QUOTE)
    locator = locate_citation(outline_document(text, markdown=True), scope='ws-a', path=path, **kwargs)
    return locator.to_binding(), locator.quote


def _read(conn, cited, *, visible=('ws-a',), history=False):
    binding, quote = cited
    return IndexCitationView(conn, visible, history=history).read(binding, quote=quote)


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


def test_an_archived_file_is_read_and_marked_only_with_history(conn) -> None:
    _write(conn, 'docs/deploy.md', state='sealed')
    assert (_read(conn, _cited()).status, _read(conn, _cited()).archived) == ('stale', False)
    reading = _read(conn, _cited(), history=True)
    assert (reading.status, reading.archived) == ('current', True)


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
def test_hidden_move_candidates_do_not_change_results_or_make_lookup_scan_them(conn, records):
    if records:
        locator = locate_records_file(scope='ws-a', path='gone.jsonl', input_digest=hashlib.sha256(RECORDS).digest(), quote=None)
        cited = locator.to_binding(), None
        write = _write_records
    else:
        cited, write = _cited(), _write
    write(conn, 'live.jsonl' if records else 'live.md')
    work = []
    for count in (1, 200):
        for number in range(count):
            write(conn, f'archive/copy{number}.jsonl' if records else f'archive/copy{number}.md', state='sealed')
        steps = 0

        def progress():
            nonlocal steps
            steps += 1
            return 0

        conn.set_progress_handler(progress, 1)
        try:
            normal = _read(conn, cited)
        finally:
            conn.set_progress_handler(None, 0)
        work.append(steps)
        assert normal.status == 'current' and normal.moved and not normal.archived
        assert _read(conn, cited, history=True).status == 'stale'
    assert work[1] <= work[0] * 2, work


@pytest.mark.parametrize('history', [False, True])
@pytest.mark.parametrize('folded', [False, True])
def test_document_eligibility_agrees_in_queries_cache_reads_and_integrity_checks(conn, history, folded):
    # A workspace registered at `private` keeps that folder out of the enclosing scope.
    view = IndexLinkView(conn, ['workspace'], history=history, fold_case=folded,
                         roots={'workspace': '/work', 'nested': '/work/private'})
    policy = view.visibility('workspace')
    assert type(policy).from_key(policy.key) == policy
    for origin, state, path, expected in (
        ('corpus', 'live', 'guide.md', True),
        ('corpus', 'sealed', 'guide.md', history),
        ('imported', 'live', 'guide.md', False),
        ('corpus', 'live', 'private', False),
        ('corpus', 'live', 'private/guide.md', False),
        ('corpus', 'live', 'Private/guide.md', not folded),
        ('corpus', 'live', 'private0/guide.md', True),
        ('corpus', 'live', 'private.md', True),
    ):
        columns = origin, state, path, path.casefold()
        query, parameters = policy.sql(alias='d')
        admitted, checked = conn.execute(
            'WITH d(origin, corpus_state, source_path, source_path_key, visibility) AS (VALUES (?, ?, ?, ?, ?)) '
            f'SELECT ({query}), ({policy.row_sql("d.visibility", alias="d")}) FROM d',
            (*columns, policy.key, *parameters),
        ).fetchone()
        assert (bool(admitted), bool(checked), policy.admits(*columns)) == (expected,) * 3
