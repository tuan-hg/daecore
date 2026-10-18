"""Stored-score eligibility agrees across metadata filters and presentation."""
from __future__ import annotations

import json

import pytest

from daecore.inference.roles.classifier_artifacts import CLASSIFIER_BUNDLE
from daecore.memory.canonical.backend import SqlcipherBackend
from daecore.memory.filtering import compile_filters
from daecore.retrieval.presentation import strong_facets
from daecore.server.reads.exact import fetch_stats
from daecore.server.scoping import CorpusWorkspaceSelection
from tests._helpers.records import commit_test_records, make_record
from tests.retrieval.test_unique_text_ranking import _put
from tests.server.test_exact_search import read_browse

pytestmark = pytest.mark.usefixtures('canonical_store_authority')


@pytest.mark.parametrize('lane', ['mem_', 'corp_'])
def test_score_filters_require_complete_numeric_probabilities(native_text_searcher, tmp_path, lane):
    low = {role: 0 for role in CLASSIFIER_BUNDLE.contract_tau}
    base = {'classifier_version': CLASSIFIER_BUNDLE.classifier_version, 'tau_version': 'tau-test',
            'facet_posteriors': low}
    cases = [('zero', base, True), ('one', {**base, 'facet_posteriors': {**low, 'decision': 1}}, True)]
    for name, value in [('boolean', True), ('string', '0.9'), ('null', None), ('negative', -0.1),
                        ('over-one', 1.1), ('nonfinite', float('inf'))]:
        cases.append((name, {**base, 'facet_posteriors': {**low, 'decision': value}}, False))
    cases.extend([
        ('missing-score', {**base, 'facet_posteriors': {k: v for k, v in low.items() if k != 'decision'}}, False),
        ('absent-scores', {**base, 'facet_posteriors': None}, False),
        ('no-threshold', {**base, 'tau_version': None}, False),
        ('empty-threshold', {**base, 'tau_version': ''}, False),
        ('nontext-threshold', {**base, 'tau_version': 1}, False),
        ('other-model', {**base, 'classifier_version': 'other-model'}, False),
    ])
    backend = SqlcipherBackend(tmp_path / 'memory', b's' * 32)
    ids = {}
    try:
        for name, stamp, qualified in cases:
            assert (strong_facets(stamp) is not None) is qualified, name
            if lane == 'mem_':
                record = make_record(f'Score fixture {name}', content_types=['decision'], **base)
                commit_test_records(backend, [record])
                # Corrupt or incomplete stored stamps must not qualify merely
                # because their JSON fields are present. Unreadable bodies
                # still follow browse's separate omission contract.
                raw = json.dumps({**record.to_dict(), **stamp}).replace('Infinity', '1e999')
                backend._connection().execute('UPDATE records SET payload=? WHERE id=?', (raw, record.id))
                backend._connection().commit()
                ids[name] = record.id
            else:
                rowid = _put(native_text_searcher, f'{name}.md', f'Score fixture {name}')
                conn = native_text_searcher.conn
                conn.execute('UPDATE chunks SET facet_posteriors=?, classifier_version=?, tau_version=? WHERE rowid=?',
                             (json.dumps(stamp['facet_posteriors']).replace('Infinity', '1e999'),
                              stamp['classifier_version'], stamp['tau_version'], rowid))
                conn.commit()
                ids[name] = conn.execute('SELECT id FROM chunks WHERE rowid=?', (rowid,)).fetchone()[0]

        args = dict(searcher=native_text_searcher, memory_backend=backend,
                    selection=CorpusWorkspaceSelection.pinned('a'), policy_snapshot=lambda: {'consent': {}, 'registry': {'workspaces': []}})

        def filters(**extra):
            return compile_filters({'id_prefix': [lane], **extra}, resolve_workspace=lambda value: value)

        # SQLite's TEXT affinity makes a numeric tau in the corpus column a
        # stored string. It is qualified there, as the Python reader also sees.
        qualified_ids = {ids['zero'], ids['one']}
        if lane == 'corp_':
            qualified_ids.add(ids['nontext-threshold'])
        scored = read_browse(filters(scored=True), **args)
        assert {item['id'] for item in scored['items']} == qualified_ids
        assert {item['id'] for item in read_browse(filters(facet='decision'), **args)['items']} == {ids['one']}
        report = fetch_stats(filters(), **args, include=frozenset(['facets']))
        assert report['complete'] and report['totals']['records'] == len(cases)
        assert report['facets']['unscored'] == len(cases) - len(qualified_ids)
        unscored = fetch_stats(filters(scored=False), **args, include=frozenset(['facets']))
        assert unscored['complete']
        assert unscored['totals']['records'] == unscored['facets']['unscored'] == report['facets']['unscored']
        assert unscored['facets']['strict'] == {}
        assert fetch_stats(filters(scored=True), **args, include=frozenset(['facets']))['facets']['unscored'] == 0
        if lane == 'corp_':
            assert {item['id'] for item in read_browse(filters(scored=False), **args)['items']} == set(ids.values()) - qualified_ids
    finally:
        backend.close()
