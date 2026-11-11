"""All source read shapes date their captured evidence, including file pages."""
from __future__ import annotations

import hashlib
from contextlib import closing

import pytest

from daecore.documents.identity import document_id, heading_id
from daecore.documents.outline import outline_document
from daecore.storage.index import chunk_projection, connections
from daecore.storage.index.document_writers import IndexedDocument, write_document
from daecore.workspace.registry import load_registry
from tests._helpers.chunks import make_chunk, project_chunks
from tests._helpers.evidence_ids import shown
from tests._helpers.mcp_context import request_context
from tests._helpers.replies import rendered
from tests.server.test_recall_support import served as served

pytestmark = pytest.mark.usefixtures('canonical_store_authority')


@pytest.mark.parametrize(('own_date', 'file_date', 'basis'), [
    ('2026-01-02', '2025-12-01', 'dated_in_document'),
    (None, '2025-12-01', 'last_committed'),
    (None, None, 'first_indexed'),
])
def test_all_source_reads_use_their_own_date_scope(served, own_date, file_date, basis):
    tools, base, _store = served
    path = 'docs/date-evidence.md'
    text = '# Dates\nUse the date evidence policy.\n'
    chunks = project_chunks([make_chunk(text, source_path=path, section_path='Dates',
                                        date=own_date, corpus_date=file_date, corpus_date_basis=basis)])
    for chunk in chunks:
        chunk['updated_at'] = '2026-09-03T00:00:00Z'
    with closing(connections.open_db(base)) as conn:
        for chunk in chunks:
            chunk_projection.insert_chunk(conn, chunk=chunk, embedding=[1., 0., 0.], now_epoch=0)
        write_document(conn, IndexedDocument(workspace_id='ws-test', source_path=path, corpus_state='live',
                                             input_sha256=hashlib.sha256(text.encode()).hexdigest(),
                                             outline=outline_document(text, markdown=True),
                                             recorded_at=file_date or '2026-09-03T00:00:00Z', time_basis=basis,
                                             first_indexed_at='2026-09-03T00:00:00Z'))
        conn.commit()
        passage = conn.execute('SELECT id FROM chunks WHERE source_path=?', (path,)).fetchone()[0]

    passage_date = own_date or file_date or '2026-09-03T00:00:00+00:00'
    document_date = file_date or '2026-09-03T00:00:00+00:00'
    passage_basis = 'dated_in_document' if own_date else basis
    reads = [rendered(tools['inspect'](id=passage))]
    for tool, packet in (('recall', rendered(tools['recall']('date evidence policy', workspaces='all'))),
                         ('browse', rendered(tools['browse'](query={'where': {'id_prefix': ['corp_']}}, workspaces='all'))),
                         ('explore', rendered(tools['explore_link'](root=passage, workspaces='all')))):
        # A walk with no outgoing evidence still returns its root, as empty.
        assert packet['outcome'] == ('empty' if tool == 'explore' else 'served'), packet
        reads.append(next(item for item in packet['items'] if item['id'] == shown(passage)))
    for item in reads:
        assert (item['recorded_at'], item['time_basis']) == (passage_date, passage_basis)

    for identity in (document_id('ws-test', path), heading_id('ws-test', path, ('Dates',), 0)):
        page = rendered(tools['inspect'](id=identity))
        assert page['outcome'] == 'served', page
        assert (page['recorded_at'], page['time_basis']) == (document_date, basis)
        links = rendered(tools['inspect'](id=identity, links=True, workspaces='all'))
        root = links['inspection']['links']['root']
        assert (root['recorded_at'], root['time_basis']) == (document_date, basis)
    ctx, _ = request_context(meta={'cwd': load_registry().workspaces[0].root_path})
    activity = rendered(tools['recent_context'](ctx=ctx))
    assert activity['outcome'] == 'served', activity
    item = next(item for item in activity['items'] if item.get('source_path') == path)
    assert (item['recorded_at'], item['time_basis']) == (document_date, basis)
    assert item['activity_at'] == '2026-09-03T00:00:00+00:00'
