"""Corpus metadata reads preserve actual eligible occurrence values."""
from itertools import combinations

import pytest

from daecore.memory.canonical.database import CanonicalDatabase
from daecore.memory.filter_request import compile_filters
from daecore.server.reads.exact import Request, fetch_stats
from daecore.server.scoping import CorpusWorkspaceSelection
from tests._helpers.chunks import make_chunk, project_chunks

pytestmark = pytest.mark.usefixtures('canonical_store_authority')

_POLICY = {'consent': {}, 'registry': {'workspaces': []}, 'workspaces': ['a', 'b']}


@pytest.fixture
def corpus(native_text_searcher, tmp_path):
    from daecore.storage.index import chunk_projection

    database = CanonicalDatabase(tmp_path / 'memory', b'g' * 32)
    database._connection()
    facts = [('a', '2026-08'), ('b', '2026-08'), ('a', '2026-09'), ('b', '2026-08')]
    for number, (workspace, month) in enumerate(facts):
        path = f'{number}.md'
        chunk = project_chunks([make_chunk(f'Corpus grouping evidence {number}.', source='docs', source_path=path,
                                           workspace_id=workspace)], source_name='docs')[0]
        chunk_projection.insert_chunk(native_text_searcher.conn, chunk=chunk, embedding=[1., 0., 0.], now_epoch=1)
        native_text_searcher.conn.execute('UPDATE chunks SET corpus_date=? WHERE source_path=?', (f'{month}-15', path))
    native_text_searcher.conn.commit()
    yield native_text_searcher, database, facts
    database.close()


def _deps(searcher, database):
    return dict(searcher=searcher, memory_database=database, selection=CorpusWorkspaceSelection.pinned('a', 'b'),
                policy_snapshot=lambda: _POLICY)


@pytest.mark.parametrize('dimensions', list(combinations(
    ('id_prefix', 'source_provider', 'origin_workspace', 'month', 'creator_model'), 2)))
def test_corpus_pairs_count_real_values_and_preserve_their_correlation(corpus, dimensions):
    searcher, database, facts = corpus
    expected = {}
    for workspace, month in facts:
        # A passage names no tool it came from and has no author: both read inapplicable.
        values = {'id_prefix': 'corp_', 'source_provider': 'inapplicable', 'origin_workspace': workspace,
                  'month': month, 'creator_model': 'inapplicable'}
        key = tuple(values[dimension] for dimension in dimensions)
        expected[key] = expected.get(key, 0) + 1
    result = fetch_stats(Request(compile_filters({'id_prefix': ['corp_']}, resolve_workspace=lambda value: value),
                                 group=dimensions), **_deps(searcher, database))
    assert result['complete'] and result['totals']['corp_'] == len(facts)
    assert {tuple(bucket['key'][dimension] for dimension in dimensions): bucket['records']
            for bucket in result['groups']['buckets']} == expected
