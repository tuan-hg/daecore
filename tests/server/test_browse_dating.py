"""How browse dates source passages: each date names its basis, and a passage
known only by when it was first indexed sorts last and falls outside date
filters."""
import json

import pytest

from daecore.memory.filtering import compile_filters
from daecore.server.reads.exact import fetch_stats
from daecore.server.scoping import CorpusWorkspaceSelection
from tests._helpers.chunks import make_chunk, project_chunks
from tests.server.test_exact_search import read_browse

POLICY = {'consent': {}, 'registry': {'workspaces': []}, 'workspaces': ['a']}


@pytest.fixture
def dated(native_text_searcher):
    from daecore.storage.index import chunk_projection

    # (path, document date, stored basis, first indexed)
    passages = [
        ('authored.md', '2026-09-03', 'dated_in_document', '2026-10-01T00:00:00Z'),
        ('committed.md', '2026-09-02T08:00:00Z', 'last_committed', '2026-10-01T00:00:00Z'),
        ('legacy.md', '2026-09-01', None, '2026-10-01T00:00:00Z'),
        ('undated.md', None, None, '2026-09-02T12:00:00Z'),
    ]
    for path, corpus_date, basis, first_indexed in passages:
        chunk = project_chunks([make_chunk(f'Dated passage from {path}.', source_path=path, workspace_id='a')])[0]
        chunk['corpus_date'] = corpus_date
        chunk['updated_at'] = first_indexed
        if basis is not None:
            chunk['metadata'] = {**(chunk.get('metadata') or {}), 'corpus_date_basis': basis}
        chunk_projection.insert_chunk(native_text_searcher.conn, chunk=chunk, embedding=[1., 0., 0.], now_epoch=1)
    native_text_searcher.conn.commit()
    return native_text_searcher


def _page(searcher, filters=None, order='recorded_desc'):
    return read_browse(compile_filters({'id_prefix': ['corp_'], **(filters or {})}, resolve_workspace=lambda v: v),
                       searcher=searcher, memory_backend=None, selection=CorpusWorkspaceSelection.pinned('a'),
                       policy_snapshot=lambda: json.loads(json.dumps(POLICY)), order=order)


@pytest.mark.parametrize('order', ['recorded_desc', 'recorded_asc'])
def test_an_undated_passage_sorts_after_every_dated_one(dated, order):
    items = _page(dated, order=order)['items']
    paths = [item['source_path'] for item in items]
    dated_paths = ['authored.md', 'committed.md', 'legacy.md']
    assert paths == (dated_paths if order == 'recorded_desc' else dated_paths[::-1]) + ['undated.md']


def test_each_passage_names_where_its_date_came_from(dated):
    bases = {item['source_path']: item['time_basis'] for item in _page(dated)['items']}
    assert bases == {'authored.md': 'dated_in_document', 'committed.md': 'last_committed',
                     'legacy.md': 'unknown', 'undated.md': 'first_indexed'}


def test_date_filters_admit_only_dated_passages(dated):
    # The undated passage was first indexed inside the window, yet has no date.
    window = {'recorded_from': '2026-09-02', 'recorded_to': '2026-09-02'}
    assert [item['source_path'] for item in _page(dated, window)['items']] == ['committed.md']
    counted = fetch_stats(compile_filters({'id_prefix': ['corp_'], **window}, resolve_workspace=lambda v: v),
                          searcher=dated, memory_backend=None, selection=CorpusWorkspaceSelection.pinned('a'),
                          policy_snapshot=lambda: json.loads(json.dumps(POLICY)), group_by=None)
    assert counted['totals']['corpus'] == 1


def test_an_undated_passage_continues_across_pages(dated, monkeypatch):
    from daecore.server.reads.exact import PageLimits

    seen, cursor = [], None
    while True:
        page = read_browse(compile_filters({'id_prefix': ['corp_']}, resolve_workspace=lambda v: v),
                           searcher=dated, memory_backend=None, selection=CorpusWorkspaceSelection.pinned('a'),
                           policy_snapshot=lambda: json.loads(json.dumps(POLICY)), cursor=cursor, limits=PageLimits(2))
        seen.extend(item['source_path'] for item in page['items'])
        cursor = page['cursor']
        if cursor is None:
            break
    assert seen == ['authored.md', 'committed.md', 'legacy.md', 'undated.md']
