"""The replies of writes that cite: what each reports, and what an unusable source makes of it."""
from __future__ import annotations

from contextlib import nullcontext

import pytest

from daecore.server.lifecycle import get_context
from tests._helpers.evidence_ids import corp_ref, mem_ref, stored
from tests.server.test_tool_packets import _checked
from tests.server.test_tool_packets import harness as harness

MODEL = 'claude-test'


def _call(harness, tool, **arguments):
    return _checked(harness[tool], harness[tool](**{'model': MODEL, 'ctx': None, **arguments}), tool=tool)


def _save(harness, content, *citations):
    return _call(harness, 'remember', content=content, **({'citations': list(citations)} if citations else {}))


@pytest.fixture
def cited(harness):
    """A memory that cites one of two others: the reply that saved it, and the two."""
    evidence = _save(harness, 'the index rebuild takes eight minutes')
    other = _save(harness, 'the rebuild runs nightly')
    saved = _save(harness, 'deploys must rebuild the index first', {'target_id': evidence['id'], 'target_quote': 'eight minutes'})
    return saved, evidence, other


def _citations(harness, memory):
    packet = _checked(harness['inspect'], harness['inspect'](id=memory), tool='inspect')
    return packet['inspection']['record']


def test_a_cited_memory_reads_back_with_its_citations_and_the_token_its_next_edit_needs(harness, cited):
    saved, evidence, _other = cited
    store = get_context().memory_store()
    assert saved['outcome'] == 'created' and saved['memory_revision'] and evidence['memory_revision']
    # Storage keeps the canonical reference the shortened one named.
    assert [entry['target_id'] for entry in store.get(stored(store, saved['id'])).citations] == [stored(store, evidence['id'])]
    record = _citations(harness, saved['id'])
    assert record['memory_revision'] == saved['memory_revision']
    assert [entry['target_id'] for entry in record['citations']] == [evidence['id']]


@pytest.mark.parametrize(('citation', 'code'), [
    ({'target_id': mem_ref('phantom')}, 'not_found'),
    ({'target_quote': 'not in the evidence'}, 'quote_not_found'),
], ids=['no-such-memory', 'other-words'])
def test_a_save_leaves_out_unusable_evidence_and_says_why(harness, cited, citation, code):
    _saved, evidence, other = cited
    packet = _save(harness, 'a claim on some evidence', {'target_id': other['id']}, {'target_id': evidence['id'], **citation})
    assert packet['outcome'] == 'created'
    assert [(item['citation'], item['code']) for item in packet['citations_refused']] == [('citations[1]', code)]
    assert [entry['target_id'] for entry in _citations(harness, packet['id'])['citations']] == [other['id']]


def test_a_malformed_citation_still_refuses_the_save(harness, cited):
    """It is the request that cannot be read, so nothing says which of its parts were meant."""
    population = len(get_context().memory_store().list_records())
    refused = _save(harness, 'a claim that must not land', {'target_id': cited[1]['id'], 'extra': True})
    assert (refused['outcome'], refused['code'], 'id' in refused) == ('refused', 'invalid_request', False)
    assert len(get_context().memory_store().list_records()) == population


def _change(harness, cited):
    """Swap the memory's one citation for the other memory: the arguments, and the reply."""
    saved, _evidence, other = cited
    (edge,) = [entry['edge_id'] for entry in _citations(harness, saved['id'])['citations']]
    change = {'id': saved['id'], 'memory_revision': saved['memory_revision'], 'add': [{'target_id': other['id']}], 'remove': [edge]}
    return change, _call(harness, 'update_citations', **change)


def test_a_citation_change_reports_what_it_did_and_replays(harness, cited):
    change, updated = _change(harness, cited)
    assert (updated['outcome'], updated['id'], updated['removed'], updated['reasserted']) == (
        'updated', change['id'], change['remove'], [])
    assert len(updated['added']) == 1 and updated['memory_revision'] != change['memory_revision']
    assert [entry['target_id'] for entry in _citations(harness, change['id'])['citations']] == [cited[2]['id']]
    replay = _call(harness, 'update_citations', **change)
    assert replay['retry']['replayed']
    for field in ('outcome', 'memory_revision', 'added', 'removed'):
        assert replay[field] == updated[field]
    # Another agent repeating the change on a fresh read finds it in force: the citation it removes is gone, so the
    # request is refused unwritten.
    repeated = _call(harness, 'update_citations', **{
        **change, 'model': 'claude-other', 'memory_revision': updated['memory_revision']})
    assert (repeated['outcome'], repeated['code']) == ('refused', 'citation_edge_unknown'), repeated


@pytest.mark.parametrize(('changed', 'code'), [
    ({'remove': None}, 'memory_changed'),
    ({'add': None, 'remove': None}, 'empty_request'),
    ({'add': None, 'remove': ['not-an-edge']}, 'invalid_id'),
    ({'model': '   '}, 'invalid_model'),
    ({'id': ''}, 'invalid_request'),
    ({'id': mem_ref('phantom')}, 'not_found'),
])
def test_a_refused_citation_change_names_neither_the_memory_nor_a_token(harness, cited, changed, code):
    """Each holds the token the first change consumed."""
    change, updated = _change(harness, cited)
    packet = _call(harness, 'update_citations', **{**change, **changed})
    assert (packet['outcome'], packet['code']) == ('refused', code), packet
    assert not {'memory_revision', 'id'} & packet.keys()
    if code == 'empty_request':
        # The next step names every kind of change the call accepts.
        assert all(kind in packet['action'] for kind in ('add', 'remove', 'edit', 'renew')), packet
    assert _citations(harness, change['id'])['memory_revision'] == updated['memory_revision']


class _Served:
    """An index that opens, with whatever connection a test gives it."""

    conn = None

    def read_snapshot(self, **_kwargs):
        return nullcontext()


def _serve(monkeypatch, resolved, conn=None):
    served = _Served()
    served.conn = conn
    monkeypatch.setattr(get_context(), 'searcher', lambda *, allow_build: served)
    monkeypatch.setattr('daecore.memory.reference.resolve_evidence_reference', resolved)


def test_a_failed_source_lookup_is_retryable_and_never_a_missing_passage(harness, monkeypatch):
    def locked(*, allow_build):
        raise OSError('index is locked')

    monkeypatch.setattr(get_context(), 'searcher', locked)
    packet = _save(harness, 'a claim citing a passage', {'target_id': corp_ref('locked')})
    assert (packet['outcome'], packet['code'], packet['retryable']) == ('error', 'citation_lookup_failed', True)


def test_an_ambiguous_passage_id_is_told_apart_from_an_unreadable_index(harness, monkeypatch):
    from daecore.evidence_identity import resolve

    first, second = 'corp_' + 'a' * 64, 'corp_' + 'a' * 63 + 'b'
    _serve(monkeypatch, lambda ref, **_kwargs: resolve(ref, (first, second)))
    (left_out,) = _save(harness, 'a claim citing a passage', {'target_id': 'corp_aaaaaaaa'})['citations_refused']
    assert left_out == {'citation': 'citations[0]', 'code': 'ambiguous_id', 'message': (
        f'corp_aaaaaaaa names several sources ({first}, {second}); cite one exact id')}


def test_a_retired_passage_is_not_a_citable_occurrence(harness, monkeypatch):
    """A retired passage is in no read; a citation must not bind what recall never returns."""
    from tests._helpers.search_membership import membership_connection

    retired = corp_ref('retired')
    conn = membership_connection(retired={7})
    conn.execute('UPDATE chunks SET id = ? WHERE rowid = 7', (retired,))
    _serve(monkeypatch, lambda ref, **_kwargs: ref, conn)
    (left_out,) = _save(harness, 'a claim citing a retired passage', {'target_id': retired})['citations_refused']
    assert left_out['code'] == 'stale_id'
