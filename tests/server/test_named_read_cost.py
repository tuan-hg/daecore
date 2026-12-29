"""A call that names one item reads that item, however much the workspace and the memory store hold."""
from __future__ import annotations

from contextlib import closing
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from daecore.documents.identity import document_id
from daecore.memory import index_projection
from daecore.server.lifecycle import get_context
from daecore.server.reads.links import link_snapshot, reader_access
from daecore.server.tool_inventory import write_audit_tools
from daecore.storage.index import chunk_projection, connections
from tests._helpers.chunks import make_chunk, project_chunks
from tests._helpers.records import commit_test_records, make_record
from tests.server._link_fixture import WS, _call, _remember, _write
from tests.server._link_fixture import served as served

pytestmark = pytest.mark.usefixtures('canonical_store_authority')

# Unrelated files, passages and memories. Reading all of any one kind takes several steps for each.
OTHERS = 600


@pytest.fixture
def statements(monkeypatch):
    """Every statement run on a database opened from here on, with the file it ran on."""
    from daecore.memory.canonical import connections as canonical_connections
    from daecore.storage import database

    seen, original = [], database.open_encrypted_db

    def opened(path, *args, **kwargs):
        conn = original(path, *args, **kwargs)
        conn.set_trace_callback(lambda sql, name=str(path): seen.append((name, sql)))
        return conn

    monkeypatch.setattr(database, 'open_encrypted_db', opened)
    monkeypatch.setattr(canonical_connections, 'open_encrypted_db', opened)
    return seen


def _fill(served):
    """Many files of one passage each and many memories, none of which names another."""
    at = datetime(2026, 9, 1, tzinfo=UTC)
    with closing(connections.open_db(served.base)) as conn:
        for number in range(OTHERS):
            path, text = f'filler/file-{number}.md', f'# Filler {number}\n\nUnrelated words {number}.\n'
            _write(conn, WS, path, text)
            chunk, = project_chunks([make_chunk(text, source_path=path, section_path=f'# Filler {number}', workspace_id=WS)])
            chunk_projection.insert_chunk(conn, chunk=chunk, embedding=[.25] * 3, now_epoch=0)
        conn.commit()
    records = [make_record(f'Unrelated memory {number}.', created_at=at + timedelta(minutes=number)) for number in range(OTHERS)]
    commit_test_records(served.store.database, records)
    with closing(connections.open_db(served.base)) as conn:
        for record in records:
            index_projection.project_record(conn, record, [.25] * 3)
        conn.commit()


def _steps(conn, sql) -> int:
    count = 0

    def tick():
        nonlocal count
        count += 1

    conn.set_progress_handler(tick, 1)
    try:
        conn.execute(sql).fetchall()
    finally:
        conn.set_progress_handler(None, 0)
    return count


def test_a_call_that_names_one_item_does_not_read_the_rest(statements, served):
    """With one workspace visible, as is usual, SQLite has no statistics to tell that almost every row is in
    it: it may find an id, a path or a file by reading them all. Each statement is run again here alone."""
    guide = document_id(WS, 'docs/guide.md')
    with closing(connections.open_db_readonly(served.base, allow_wal=True)) as conn:
        passage, = (str(row[0]) for row in conn.execute("SELECT id FROM chunks WHERE source_path='docs/guide.md'"))
    plain = _remember(served, 'The plain note stands.')
    citer = _remember(served, 'The guide holds.', (WS, 'docs/guide.md'), plain)
    naming = _remember(served, f'See {passage} and {guide} beside {plain}.')
    _fill(served)
    one = ['test']  # The fixture registers a second workspace, which no call names.
    where = {
        'browse passages of a file': ('browse', {'id_prefix': ['corp_'], 'source_path': 'docs/guide.md'}),
        'browse a file': ('browse', {'id_prefix': ['doc_'], 'source_path': 'docs/guide.md'}),
        'browse a word in a file': ('browse', {'id_prefix': ['corp_'], 'source_path': 'docs/guide.md', 'contains': 'installer'}),
        'count passages of a file': ('fetch_stats', {'id_prefix': ['corp_'], 'source_path': 'docs/guide.md'}),
        'count a file': ('fetch_stats', {'id_prefix': ['doc_'], 'source_path': 'docs/guide.md'}),
    }
    calls = {
        'inspect a passage': ('inspect', {'id': passage, 'include': ['context', 'occurrence']}),
        'inspect a passage by a short id': ('inspect', {'id': passage[:20]}),
        'inspect a file': ('inspect', {'id': guide}),
        'inspect a memory': ('inspect', {'id': citer, 'include': ['lineage', 'bodies', 'events', 'provenance']}),
        'inspect the links of a memory': ('inspect', {'id': naming, 'links': True, 'workspaces': one}),
        'inspect the links of a passage': ('inspect', {'id': passage, 'links': True, 'workspaces': one}),
        'walk from a memory that names ids': ('explore_link', {'root': naming, 'workspaces': one}),
        'walk into a file': ('explore_link', {'root': 'docs/guide.md', 'direction': 'in', 'workspaces': one}),
        'walk into a memory': ('explore_link', {'root': plain, 'direction': 'in', 'workspaces': one}),
        'save a memory that names ids': ('remember', {
            'content': f'Again {passage} and {guide} beside {plain}.', 'model': None}),
        **{label: (tool, {'query': {'where': asked}, 'workspaces': one}) for label, (tool, asked) in where.items()},
    }
    wide, access = [], reader_access(one, cwd=None)[0]
    for label, (tool, arguments) in calls.items():
        statements.clear()
        packet = _call(served.tools[tool], **arguments)
        assert packet['ok'], (label, packet)
        ran = [(path, sql) for path, sql in dict.fromkeys(statements) if sql.lstrip().startswith(('SELECT', 'WITH')) and ' FROM ' in sql]
        assert ran, label
        with link_snapshot(get_context().searcher(allow_build=False), served.store, access) as (index, snapshot):
            again = {served.base.resolve(): index, served.store.database.store_path.resolve(): snapshot.database._connection()}
            for path, sql in ran:
                if (conn := again.get(Path(path).resolve())) is None:
                    continue  # The erasure ledger and shared texts hold nothing a call could read by workspace.
                steps = _steps(conn, sql)
                if steps > OTHERS * 3:
                    wide.append(f'{label}: {steps} steps for {" ".join(sql.split())[:200]}')
    assert not wide, '\n'.join(wide)
    # A tool added later needs its own named call above, or a reason here why it has none.
    without_one = {'recall': 'ranks the whole index', 'recent_context': 'lists by time', 'health': 'counts everything'}
    assert {tool for tool, _ in calls.values()} | without_one.keys() >= set(served.tools) - set(write_audit_tools())


def test_an_undo_reads_only_the_files_that_spell_the_memory(served):
    """Undo must know every file that names the replacement, and most files name no memory at all."""
    from daecore.documents.spelled_ids import shortest_spelling
    from daecore.storage.index.document_reads import document_texts_spelling

    plain = _remember(served, 'The plain note stands.')
    _fill(served)
    with closing(connections.open_db(served.base)) as conn:
        _write(conn, WS, 'names.md', f'# Names\n\nSee {plain[:20]} for the note.\n')
        conn.commit()
        statements = []
        conn.set_trace_callback(statements.append)
        found = [text for *_, text in document_texts_spelling(conn, shortest_spelling(plain))]
        conn.set_trace_callback(None)
        assert len(found) == 1 and plain[:20] in found[0]
        assert statements and all(_steps(conn, sql) < OTHERS for sql in statements if ' FROM ' in sql)
