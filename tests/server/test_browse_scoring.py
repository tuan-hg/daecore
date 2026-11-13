"""Stored-score eligibility agrees across metadata filters and presentation."""
from __future__ import annotations

import json

import pytest

from daecore.classifier.inputs import input_digest
from daecore.classifier.labels import strong_facets
from daecore.inference.roles.classifier_artifacts import CLASSIFIER_BUNDLE
from daecore.memory.canonical.database import CanonicalDatabase
from daecore.memory.filter_request import compile_filters
from daecore.server.reads.exact import Request, fetch_stats
from daecore.server.scoping import CorpusWorkspaceSelection
from tests._helpers.labels import CONTRACT
from tests._helpers.records import commit_test_records, make_record
from tests.retrieval.test_unique_text_ranking import _put
from tests.server.test_exact_search import read_browse

pytestmark = pytest.mark.usefixtures('canonical_store_authority')


@pytest.mark.parametrize('lane', ['mem_', 'corp_'])
def test_score_filters_require_complete_numeric_probabilities(native_text_searcher, tmp_path, lane, monkeypatch):
    monkeypatch.setattr('daecore.inference.roles.classifier.current_contract', lambda: CONTRACT)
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
        ('empty-threshold', {**base, 'tau_version': ''}, False),
        ('other-model', {**base, 'classifier_version': 'other-model'}, False),
    ])
    database = CanonicalDatabase(tmp_path / 'memory', b's' * 32)
    ids = {}
    try:
        for name, stamp, qualified in cases:
            assert (strong_facets(stamp) is not None) is qualified, name
            text = f'Score fixture {name}'
            if lane == 'mem_':
                record = make_record(text)
                commit_test_records(database, [record])
                ids[name], digest = record.id, input_digest(text)
            else:
                rowid = _put(native_text_searcher, f'{name}.md', text)
                row = native_text_searcher.conn.execute(
                    'SELECT id, classifier_input_digest FROM chunks WHERE rowid=?', (rowid,),
                ).fetchone()
                ids[name], digest = row['id'], bytes(row['classifier_input_digest'])
            # Deliberately damage the derived label, never its record or passage.
            # The raw insert exercises SQL numeric qualification independently of the labeler.
            conn = database._connection()
            conn.execute('INSERT INTO facet_labels VALUES (?,?,?,?,?,?,?)', (
                digest, CONTRACT, '["decision"]', json.dumps(stamp['facet_posteriors']).replace('Infinity', '1e999'),
                stamp['classifier_version'], stamp['tau_version'], '2026-10-23T00:00:00Z',
            ))
            conn.commit()

        args = dict(searcher=native_text_searcher, memory_database=database,
                    selection=CorpusWorkspaceSelection.pinned('a'), policy_snapshot=lambda: {'consent': {}, 'registry': {'workspaces': []}})

        def filters(**extra):
            return compile_filters({'id_prefix': [lane], **extra}, resolve_workspace=lambda value: value)

        qualified_ids = {ids['zero'], ids['one']}
        scored = read_browse(filters(scored=True), **args)
        assert {item['id'] for item in scored['items']} == qualified_ids
        assert {item['id'] for item in read_browse(filters(label='decision'), **args)['items']} == {ids['one']}
        report = fetch_stats(Request(filters(), reports=frozenset(['labels'])), **args)
        assert report['complete'] and report['totals']['records'] == len(cases)
        assert report['labels']['unscored'] == len(cases) - len(qualified_ids)
        unscored = fetch_stats(Request(filters(scored=False), reports=frozenset(['labels'])), **args)
        assert unscored['complete']
        assert unscored['totals']['records'] == unscored['labels']['unscored'] == report['labels']['unscored']
        assert unscored['labels']['strict'] == {}
        assert fetch_stats(Request(filters(scored=True), reports=frozenset(['labels'])), **args)['labels']['unscored'] == 0
        assert {item['id'] for item in read_browse(filters(scored=False), **args)['items']} == set(ids.values()) - qualified_ids
    finally:
        database.close()
