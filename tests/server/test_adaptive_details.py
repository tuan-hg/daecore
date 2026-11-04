"""Useful additions fit around evidence and explicit requests without changing either."""
from __future__ import annotations

import json
from copy import deepcopy
from types import SimpleNamespace

import pytest

from daecore.memory.correction_request import CorrectionRequest, Replacement
from daecore.server import packets
from daecore.server.rendering import ReplyView
from tests._helpers.evidence_ids import shown
from tests._helpers.replies import rendered
from tests.retrieval.test_annotation_disclosure import _bundle, _item
from tests.server.test_recall_support import served as served
from tests.server.test_reply_views import passage_packet


def _read(packet, view=None, *, automatic=True):
    return json.loads(packets.reply_body(packet, view, automatic=automatic))


@pytest.mark.parametrize('text', ['ordinary evidence ', 'quoted "words" \\ 日本語 😀\n', '\x00\t"\\'])
def test_automatic_notes_never_displace_evidence_or_change_tokens(text):
    items = [{**_item(index, ['qualification ' * 25] * 4), 'text': text * 1600,
              'memory_revision': 'mrv1_' + f'{index:064x}'} for index in range(5)]
    bundle = _bundle(items)
    before = deepcopy(bundle)
    packet = packets.recall_packet(response=SimpleNamespace(notices=[]), bundle=bundle, duration_ms=0)
    baseline, adaptive = _read(packet, automatic=False), _read(packet)
    fields = ('id', 'content', 'memory_revision', 'shortened', 'original_chars')
    assert [{key: row[key] for key in fields if key in row} for row in adaptive['items']] == [
        {key: row[key] for key in fields if key in row} for row in baseline['items']]
    assert packets.recall_delivery_size(packet) <= 40_000
    assert bundle == before
    selected = deepcopy(adaptive)
    selected.pop('duration_ms')
    for duration in (0.1, 99999.9):
        packet['duration_ms'] = duration
        repeated = _read(packet)
        repeated.pop('duration_ms')
        assert repeated == selected


def test_small_source_context_is_automatic_but_diagnostics_stay_requested():
    packet = passage_packet()
    before = deepcopy(packet)
    adaptive = _read(packet)
    assert adaptive['context']
    assert 'context' not in adaptive.get('more', [])
    assert not {'hashes', 'scores', 'occurrence'} & adaptive.keys()
    explicit = _read(packet, ReplyView(include=frozenset({'hashes'})))
    assert explicit['hashes'] and explicit['context'] == adaptive['context']
    packet['inspection']['occurrence']['content'] = 'Required exact source. ' * 2000
    crowded = _read(packet)
    assert crowded['content'] == packet['inspection']['occurrence']['content']
    assert 'context' not in crowded and 'context' in crowded['more']
    requested = _read(packet, ReplyView(include=frozenset({'context'})))
    assert requested['context'] == adaptive['context']
    packet['inspection']['occurrence']['content'] = before['inspection']['occurrence']['content']
    assert packet == before


def test_saturated_recall_preserves_existing_note_previews_before_extra_body_text():
    notes = [f'Qualification {number}: require review. ' * 9 for number in range(4)]
    bundle = _bundle([{**_item(index, notes), 'text': 'Exact evidence. ' * 2000} for index in range(5)])
    packet = packets.recall_packet(response=SimpleNamespace(notices=[]), bundle=bundle, duration_ms=0)
    baseline, adaptive = _read(packet, automatic=False), _read(packet)
    assert [len(row['annotations']['items']) for row in baseline['items']] == [1] * 5
    for before, after in zip(baseline['items'], adaptive['items'], strict=True):
        assert before['annotations']['items'] == after['annotations']['items'][:len(before['annotations']['items'])]
        assert before['annotations']['items'][0]['content'] == notes[-1]
        assert after['content'] == before['content']
    assert packets.recall_delivery_size(packet) <= 40_000


def test_additional_references_recompute_collisions_without_rewriting_text_or_tokens():
    from tests._helpers.evidence_ids import mem_ref
    from tests._helpers.read_facts import correction_facts

    identity, collision = 'mem_' + 'a' * 64, 'mem_' + 'a' * 63 + 'b'
    predecessors = [mem_ref(f'prior-{index}') for index in range(4)]
    full = correction_facts(identity, [*predecessors, collision], 'A retained decision.')
    core = correction_facts(identity, predecessors, 'A retained decision.')
    core.update(relationships_total=5, complete=False)
    token = 'mrv1_' + 'b' * 64
    bundle = _bundle([{**_item(1, []), 'memory_id': identity, 'text': f'Quoted identifier: {identity}',
                       'memory_revision': token, 'corrected': True, 'correction': core,
                       'details': {'correction': full}}])
    packet = packets.recall_packet(response=SimpleNamespace(notices=[]), bundle=bundle, duration_ms=0)
    (before,) = _read(packet, automatic=False)['items']
    (after,) = _read(packet)['items']
    extra = after['correction']['events'][0]['replaces'][-1]
    assert identity.startswith(before['id']) and identity.startswith(after['id'])
    assert collision.startswith(extra) and extra != after['id']
    assert len(after['id']) > len(before['id'])
    assert after['content'] == before['content'] == f'Quoted identifier: {identity}'
    assert after['memory_revision'] == before['memory_revision'] == token


@pytest.mark.usefixtures('canonical_store_authority')
def test_publication_metadata_is_charged_before_fitting_evidence_and_detail(tmp_path):
    import time
    from contextlib import closing

    from daecore.memory.publication import current_stamp, preparation_scope
    from daecore.memory.store import MemoryStore
    from tests._helpers.memory_store import store_config

    with closing(MemoryStore(store_config(tmp_path))) as store:
        store.remember('A publication authority exists.')
        with preparation_scope(store.authority_config, store):
            bundle = _bundle([{**_item(i, ['qualification'] * 4), 'text': 'Exact evidence. ' * 2000}
                              for i in range(5)])
            pending = packets.PendingToolResult(packets.recall_packet(
                response=SimpleNamespace(notices=[]), bundle=bundle, duration_ms=0))
            pending.publication_stamp = current_stamp()
        # Production serialization runs after the preparation context closes.
        result = pending.serialize(time.perf_counter())
        actual = len(result.model_dump_json(by_alias=True, exclude_none=True).encode('utf-8'))
        assert result.meta
        assert actual == packets.recall_delivery_size(pending.packet, pending.view) <= 40_000


@pytest.mark.usefixtures('canonical_store_authority')
def test_small_correction_context_expands_without_fetching_component_history(served):
    from tests.server.test_inspect_pages import _family

    tools, _base, store = served
    winner, predecessors = _family(store, [f'Earlier installer decision {number}.' for number in range(8)])
    reply = rendered(tools['inspect'](id=winner.id))
    correction = reply['correction']
    assert correction['scope'] == 'direct' and correction['complete'] is True
    assert correction['relationships_shown'] == correction['relationships_total'] == 8
    assert set(correction['events'][0]['replaces']) == {shown(prior.id) for prior in predecessors}
    assert 'lineage' not in reply and 'lineage' in reply['more']
    assert 'details' not in reply and 'bodies' not in reply


@pytest.mark.usefixtures('canonical_store_authority')
def test_browse_completes_selected_short_bodies_without_duplicate_full_text(served):
    tools, _base, store = served
    content = 'A precise installer requirement. ' * 30
    record = store.remember(content).record
    reply = rendered(tools['browse'](filters={'id_prefix': ['mem_']}, workspaces='all'))
    (item,) = reply['items']
    assert item['id'] == shown(record.id) and item['content'] == record.content
    assert 'shortened' not in item and 'full_text' not in reply
    assert 'full_text' not in reply.get('more', [])
    assert 'details' not in item


@pytest.mark.usefixtures('canonical_store_authority')
def test_reason_citations_keep_their_event_owner_and_known_problem_when_references_are_omitted(served):
    from daecore.memory.correction import revert_correction, supersede_record
    from daecore.memory.records.citations import CitationInput
    from tests._helpers.memory_revisions import reviewed_revisions
    from tests._helpers.replies import serialized

    tools, _base, store = served
    evidence, prior, winner = [store.remember(text).record for text in (
        'The measured evidence contains detailed source wording.', 'An earlier installer choice.', 'A later installer choice.')]
    operation = supersede_record(store, prior.id, CorrectionRequest(
        reason='Measured requirement.', reason_citations=(CitationInput(evidence.id),),
        expected_revisions=reviewed_revisions(store, prior.id, winner=winner),
    ), replacement=Replacement(winner))
    supersede_record(store, evidence.id, CorrectionRequest(
        reason='The evidence no longer applies.',
        expected_revisions=reviewed_revisions(store, evidence.id),
    ))
    result = tools['inspect'](id=winner.id)
    packet, view = serialized(result)
    baseline, adaptive = _read(packet, view, automatic=False), rendered(result)
    minimal, expanded = baseline['correction']['events'][0], adaptive['correction']['events'][0]
    assert minimal['reason_citations_total'] == 1 and 'reason_citations' not in minimal
    assert minimal['reason_evidence'] == {'tool': 'inspect', 'id': shown(prior.id), 'include': ['events']}
    assert minimal['reason_support'] == expanded['reason_support'] == {
        'status': 'gone', 'target_id': shown(evidence.id), 'more': False}
    assert expanded['reason_citations'] == [{'target_id': shown(evidence.id), 'status': 'gone'}]
    assert evidence.content not in result.content[0].text and 'target_binding' not in result.content[0].text
    revert_correction(store, operation['correction_id'])
    canceled = tools['inspect'](id=winner.id)
    assert 'correction' not in rendered(canceled)
    assert 'Measured requirement.' not in canceled.content[0].text
