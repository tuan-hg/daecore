"""Stored roles agree across the recall, browse and exact-inspection adapters."""
from __future__ import annotations

import copy
import json

import pytest

from daecore.inference.roles.classifier import CLASSIFIER_BUNDLE
from daecore.retrieval.presentation import evidence_roles
from daecore.server.reply_views import inspection_roles


def stamp(**scores):
    return {'classifier_version': CLASSIFIER_BUNDLE.classifier_version, 'tau_version': 'stored-thresholds',
            'facet_posteriors': {role: scores.get(role, 0.0) for role in CLASSIFIER_BUNDLE.contract_tau}}


def test_roles_use_scores_and_ties_not_broad_or_declared_labels():
    item = {**stamp(decision=.99, mechanism=.99, constraint=1.0),
            'content_types': ['trap'], 'declared_types': ['procedure']}
    before = copy.deepcopy(item)
    assert evidence_roles(item) == ['constraint', 'decision', 'mechanism']
    assert item == before
    assert evidence_roles(stamp()) == ['observation']
    for role, threshold in CLASSIFIER_BUNDLE.contract_tau.items():
        assert evidence_roles(stamp(**{role: threshold})) == [role]


@pytest.mark.parametrize('damage', [None, {}, True, '0.9', -1, 2, float('nan'), float('inf')])
def test_invalid_score_is_unknown(damage):
    item = stamp(decision=1)
    item['facet_posteriors']['decision'] = damage
    assert evidence_roles(item) is None


@pytest.mark.parametrize('change', [
    {'classifier_version': 'other'}, {'tau_version': None}, {'tau_version': ''},
    {'tau_version': 1}, {'facet_posteriors': {}}, {'facet_posteriors': None},
])
def test_missing_or_foreign_classifier_evidence_is_unknown(change):
    assert evidence_roles({**stamp(decision=1), **change, 'content_types': ['decision']}) is None


def test_recall_carries_roles_for_each_historical_revision_and_no_head_label():
    from tests._helpers.recall_packet import packaged
    from tests.retrieval.test_focus_presentation import atom, compose

    current = atom(1, 'procedure')
    old = atom(2, 'constraint')
    current['historical_versions'] = [old]
    packet = packaged(compose([current]))
    assert packet['items'][0]['roles'] is None
    assert packet['items'][0]['versions'][0]['roles'] == ['constraint']
    assert packet['focus_map'] == {'constraint': [1]}
    present = packaged(compose([old]))
    assert present['items'][0]['roles'] == ['constraint']


@pytest.mark.parametrize('field', ['record', 'occurrence'])
def test_inspection_reads_only_payload_scores_without_mutation(field):
    payload = {field: {**stamp(trap=1), 'content_types': ['procedure']}}
    before = copy.deepcopy(payload)
    assert inspection_roles(payload) == ['trap']
    assert payload == before
    assert inspection_roles({field: {'content_types': ['trap']}}) is None


@pytest.mark.usefixtures('canonical_store_authority')
@pytest.mark.parametrize('lane', ['mem_', 'corp_'])
def test_browse_public_read_carries_stored_roles_in_both_lanes(native_text_searcher, tmp_path, lane):
    from daecore.memory.canonical.backend import SqlcipherBackend
    from daecore.server.reads.exact import compile_filters
    from daecore.server.scoping import CorpusWorkspaceSelection
    from tests._helpers.records import commit_test_records, make_record
    from tests.retrieval.test_unique_text_ranking import _put
    from tests.server.test_exact_search import read_browse

    scores = stamp(trap=1, decision=.99)
    backend = SqlcipherBackend(tmp_path / 'memory', b's' * 32)
    try:
        if lane == 'mem_':
            commit_test_records(backend, [make_record('Stored score evidence', **scores)])
        else:
            rowid = _put(native_text_searcher, 'scored.md', 'Stored score evidence')
            conn = native_text_searcher.conn
            conn.execute('UPDATE chunks SET facet_posteriors=?, classifier_version=?, tau_version=? WHERE rowid=?',
                         (json.dumps(scores['facet_posteriors']), scores['classifier_version'], scores['tau_version'], rowid))
            conn.commit()
        page = read_browse(compile_filters({'id_prefix': [lane]}, resolve_workspace=lambda value: value),
                           searcher=native_text_searcher, memory_backend=backend,
                           selection=CorpusWorkspaceSelection.pinned('a'),
                           policy_snapshot=lambda: {'consent': {}, 'registry': {'workspaces': []}})
        assert len(page['items']) == 1
        assert page['items'][0]['roles'] == ['trap', 'decision']
    finally:
        backend.close()
