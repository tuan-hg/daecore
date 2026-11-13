"""Corpus metadata reads preserve actual eligible occurrence values."""
import json
from itertools import combinations, product

import pytest

from daecore.inference.roles.classifier_artifacts import CLASSIFIER_BUNDLE
from daecore.memory.canonical.database import CanonicalDatabase
from daecore.memory.filter_request import compile_filters
from daecore.server.reads.exact import Request, fetch_stats
from daecore.server.scoping import CorpusWorkspaceSelection
from tests._helpers.chunks import make_chunk, project_chunks
from tests._helpers.labels import CONTRACT, label, put_label
from tests.server.test_exact_search import read_browse

pytestmark = pytest.mark.usefixtures('canonical_store_authority')

_POLICY = {'consent': {}, 'registry': {'workspaces': []}, 'workspaces': ['a', 'b']}


def _digest(searcher, path):
    return bytes(searcher.conn.execute(
        'SELECT classifier_input_digest FROM chunks WHERE source_path=?', (path,),
    ).fetchone()[0])


@pytest.fixture
def corpus(native_text_searcher, tmp_path, monkeypatch):
    from daecore.storage.index import chunk_projection

    database = CanonicalDatabase(tmp_path / 'memory', b'g' * 32)
    database._connection()
    monkeypatch.setattr('daecore.inference.roles.classifier.current_contract', lambda: CONTRACT)
    # Source, workspace, the label's facets and the facets that clear the
    # contract cut; a passage without facets is not labeled yet.
    facts = [
        ('docs', 'a', ['decision', 'mechanism'], ['decision']),
        ('docs', 'b', ['mechanism'], ['mechanism']),
        ('notes', 'a', ['decision'], ['observation']),
        ('notes', 'b', None, None),
    ]
    for number, (source, workspace, loose, strict) in enumerate(facts):
        chunk = project_chunks([make_chunk(f'Corpus grouping evidence {number}.', source=source,
                                           source_path=f'{number}.md', workspace_id=workspace)], source_name=source)[0]
        chunk_projection.insert_chunk(native_text_searcher.conn, chunk=chunk, embedding=[1., 0., 0.], now_epoch=1)
        if loose is not None:
            put_label(database, _digest(native_text_searcher, f'{number}.md'), label(
                *loose, posteriors={role: .99 if role in strict else .01 for role in CLASSIFIER_BUNDLE.contract_tau},
            ))
    native_text_searcher.conn.commit()
    yield native_text_searcher, database, facts
    database.close()


def _deps(searcher, database):
    return dict(searcher=searcher, memory_database=database, selection=CorpusWorkspaceSelection.pinned('a', 'b'),
                policy_snapshot=lambda: _POLICY)


@pytest.mark.parametrize('dimensions', list(combinations(
    ('id_prefix', 'source_provider', 'origin_workspace', 'label', 'strict_label', 'creator_model'), 2)))
def test_corpus_pairs_count_real_values_and_preserve_their_correlation(corpus, dimensions):
    searcher, database, facts = corpus
    expected = {}
    for _source, workspace, loose, strict in facts:
        # A passage names no tool it came from and has no author: both read inapplicable.
        values = {'id_prefix': ['corp_'], 'source_provider': ['inapplicable'], 'origin_workspace': [workspace],
                  'label': loose if loose is not None else [None],
                  'strict_label': strict if strict is not None else [None],
                  'creator_model': ['inapplicable']}
        for key in product(*(values[dimension] for dimension in dimensions)):
            expected[key] = expected.get(key, 0) + 1
    result = fetch_stats(Request(compile_filters({'id_prefix': ['corp_']}, resolve_workspace=lambda value: value),
                                 group=dimensions), **_deps(searcher, database))
    assert result['complete'] and result['totals']['corp_'] == len(facts)
    assert {tuple(bucket['key'][dimension] for dimension in dimensions): bucket['records']
            for bucket in result['groups']['buckets']} == expected


def test_browse_refuses_malformed_passage_labels_instead_of_inventing_empty_ones(corpus):
    searcher, database, _ = corpus
    conn = database._connection()
    conn.execute('UPDATE facet_labels SET content_types=? WHERE input_digest=?', ('[', _digest(searcher, '0.md')))
    conn.commit()
    with pytest.raises(json.JSONDecodeError):
        read_browse(compile_filters({'id_prefix': ['corp_']}, resolve_workspace=lambda value: value),
                    **_deps(searcher, database))
