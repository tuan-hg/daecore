"""Corpus metadata reads preserve actual eligible occurrence values."""
import json
from itertools import combinations, product

import pytest

from daecore.inference.roles.classifier_artifacts import CLASSIFIER_BUNDLE
from daecore.memory.filtering import compile_filters
from daecore.server.reads.exact import fetch_stats
from daecore.server.scoping import CorpusWorkspaceSelection
from tests._helpers.chunks import make_chunk, project_chunks
from tests.server.test_exact_search import read_browse


@pytest.fixture
def corpus(native_text_searcher):
    from daecore.storage.index import chunk_projection

    facts = [
        ('docs', 'a', ['decision', 'mechanism'], ['decision']),
        ('docs', 'b', ['mechanism'], ['mechanism']),
        ('notes', 'a', ['decision'], ['observation']),
        ('notes', 'b', ['observation'], None),
    ]
    for number, (source, workspace, loose, strict) in enumerate(facts):
        chunk = project_chunks([make_chunk(f'Corpus grouping evidence {number}.', source=source,
                                           source_path=f'{number}.md', workspace_id=workspace)], source_name=source)[0]
        chunk.update(content_types=loose, content_type=loose[0],
                     classifier_version=CLASSIFIER_BUNDLE.classifier_version if strict is not None else None,
                     tau_version='qualified' if strict is not None else None,
                     facet_posteriors={role: .99 if role in (strict or []) else .01
                                       for role in CLASSIFIER_BUNDLE.contract_tau} if strict is not None else None)
        chunk_projection.insert_chunk(native_text_searcher.conn, chunk=chunk, embedding=[1., 0., 0.], now_epoch=1)
    native_text_searcher.conn.commit()
    return native_text_searcher, facts


@pytest.mark.parametrize('dimensions', list(combinations(
    ('record_type', 'source_provider', 'origin_workspace', 'facet', 'strict_facet', 'creator_model'), 2)))
def test_corpus_pairs_count_real_values_and_preserve_their_correlation(corpus, dimensions):
    searcher, facts = corpus
    expected = {}
    for source, workspace, loose, strict in facts:
        values = {'record_type': ['corpus'], 'source_provider': [source], 'origin_workspace': [workspace],
                  'facet': loose, 'strict_facet': strict if strict is not None else [None],
                  'creator_model': ['inapplicable']}
        for key in product(*(values[dimension] for dimension in dimensions)):
            expected[key] = expected.get(key, 0) + 1
    result = fetch_stats(compile_filters({'id_prefix': ['corp_']}, resolve_workspace=lambda value: value), searcher=searcher,
                         memory_backend=None, selection=CorpusWorkspaceSelection.pinned('a', 'b'),
                         policy_snapshot=lambda: {'consent': {}, 'registry': {'workspaces': []}, 'workspaces': ['a', 'b']}, group_by=dimensions)
    assert result['complete'] and result['totals']['corpus'] == len(facts)
    assert {tuple(bucket['key'][dimension] for dimension in dimensions): bucket['records']
            for bucket in result['groups']['buckets']} == expected


def test_browse_refuses_malformed_source_facets_instead_of_inventing_empty_labels(corpus):
    searcher, _ = corpus
    searcher.conn.execute("UPDATE chunks SET content_types='[' WHERE source_path='0.md'")
    searcher.conn.commit()
    with pytest.raises(json.JSONDecodeError):
        read_browse(compile_filters({'id_prefix': ['corp_']}, resolve_workspace=lambda value: value),
                    searcher=searcher, memory_backend=None, selection=CorpusWorkspaceSelection.pinned('a', 'b'),
                    policy_snapshot=lambda: {'consent': {}, 'registry': {'workspaces': []}, 'workspaces': ['a', 'b']})
