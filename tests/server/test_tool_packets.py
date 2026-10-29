"""Public MCP responses keep validated metadata and exact evidence in one JSON block."""
from __future__ import annotations

import copy
import json
import os
import time
from types import SimpleNamespace
from typing import get_type_hints

import pytest
from pydantic import TypeAdapter

import daecore.server.tools.admin as server_tools_admin
from daecore.retrieval.presentation import OPTIONAL_METADATA
from daecore.server import packet_contracts
from daecore.server.lifecycle import get_context as serving_context
from daecore.server.packets import InspectionPacket, RememberPacket
from daecore.server.rendering import SOURCE_EVIDENCE_LINE, ReplyView
from tests._helpers.evidence_ids import corp_ref, imp_ref, mem_ref, shown, stored
from tests._helpers.memory_revisions import (
    correction_arguments,
    reviewed_revisions,
    reviewed_targets,
    tool_revision_arguments,
)
from tests._helpers.replies import run_tool_inline, serialized
from tests._server_test_helpers import _BASIC_TOML, configured_server

ENVELOPE = {'tool', 'duration_ms', 'outcome', 'ok'}


def test_notice_population_count_survives_typed_output_conversion():
    from pydantic import TypeAdapter

    from daecore.server.packets import Notice

    notice = {'code': 'recall_limit_reached', 'message': 'Three more results qualified.', 'count': 3}
    assert TypeAdapter(Notice).validate_python(notice) == notice


@pytest.mark.parametrize('confidence', [True, False, 1, 'yes', None])
def test_packet_credit_matches_the_durable_return_rule(monkeypatch, confidence):
    from daecore.retrieval.presentation import present_evidence
    from daecore.server import return_credit

    monkeypatch.setattr(return_credit, 'LIFECYCLE_CREDIT_RANK_MAX', 2)
    atom = {'memory_id': mem_ref('credit'), 'kind': 'owned_memory', 'selection_confident': confidence, 'usefulness_probability': .8}
    links = return_credit.returned_links({'items': [atom] * 3})
    for rank, link in enumerate(links, 1):
        item = present_evidence(atom, rank, 'general')
        assert link['lifecycle_credit'] is (confidence is True and rank <= 2)
        assert item.get('below_relevance_threshold', False) is (confidence is not True)
        assert 'credit_eligible' not in item


def test_a_card_carries_source_workspace_and_owned_origin_without_changing_scope():
    from daecore.retrieval.presentation import present_evidence

    passage = present_evidence({'chunk_id': corp_ref('card'), 'workspace_id': 'ws-a'}, 1, 'general')
    imported = present_evidence({'memory_id': imp_ref('card'), 'workspace_id': None}, 2, 'general')
    owned = present_evidence({'memory_id': mem_ref('card'), 'workspace_id': 'ws-a'}, 3, 'general')
    assert (passage['workspace_id'], imported['workspace_id']) == ('ws-a', None)
    # Owned memory remains installation-global; this label attributes its origin.
    assert owned['workspace_id'] == 'ws-a'


def _metadata(fn):
    from mcp.server.mcpserver.utilities.func_metadata import func_metadata

    return func_metadata(fn, structured_output=False)


def _checked(fn, result, *, tool: str) -> dict:
    """Run the SDK's boundary conversion, check the reply is the exact
    rendering of a packet the tool's contract accepts, and return that packet
    with its references in the short form replies show."""
    from mcp.types import CallToolResult

    from daecore.server.packets import reply_body, shortened_references

    assert isinstance(result, CallToolResult), result
    meta = _metadata(fn)
    assert meta.output_schema is None
    meta.convert_result(result)  # The SDK preserves the single text result.
    assert result.structured_content is None
    packet, view = serialized(result)
    assert TypeAdapter(get_type_hints(fn)['return']).validate_python(packet, strict=True) == packet
    assert packet['tool'] == tool
    assert ENVELOPE <= set(packet)
    assert result.content[0].text == reply_body(packet, view)
    body = json.loads(result.content[0].text)
    from jsonschema import Draft202012Validator

    from daecore.agent_use.features import INSTALLED_FEATURES
    from daecore.server.result_catalog import public_result_schema

    Draft202012Validator(public_result_schema(tool, get_type_hints(fn)['return'],
                                              view.features or INSTALLED_FEATURES)).validate(body)
    assert not {'tool', 'ok'} & body.keys()
    assert result.is_error is (not packet['ok'])
    if packet['ok']:
        assert not {'code', 'error', 'retryable'} & body.keys()
    else:
        # A failure is refused or an error, with one error object and only
        # next-step facts beside it; nothing the request sent comes back.
        assert body['outcome'] in ('refused', 'error')
        assert set(body) <= {'duration_ms', 'outcome', 'error', 'notices'}, body
        error = body['error']
        assert set(error) <= {'code', 'message', 'retryable', 'action', 'action_by'}, error
        assert error['code'] and error['message'] and isinstance(error['retryable'], bool)
        assert error['action_by'] in ('agent', 'operator')
    assert body['duration_ms'] == packet['duration_ms']
    assert list(body)[:2] == ['duration_ms', 'outcome']
    assert len(result.content) == 1 and result.content[0].type == 'text'
    return shortened_references(packet)


def _text(result) -> str:
    return result.content[0].text


@pytest.fixture
def harness():
    """The functions actually registered with the pinned SDK, over a real store."""
    from contextlib import closing

    from daecore.memory.store import MemoryStore

    server, _ = configured_server(_BASIC_TOML)
    # Provision without starting a projector that races the index fixture's
    # generation lease. Actual write tools start their own worker.
    with closing(MemoryStore(serving_context().config())) as store:
        store.list_events()
    return {tool.name: tool.fn for tool in server.mcp._tool_manager.list_tools()}


@pytest.fixture
def projected_memory_index(harness, monkeypatch, manual_memory_projection):
    from contextlib import closing

    from daecore.storage.index import chunk_projection, connections, model_policy
    from tests._helpers.chunk_geometry import character_geometry, stamp_build_contract_meta
    from tests._helpers.execution_profile import stamp_embedding_execution

    base = serving_context().config().index_path
    with closing(connections.open_db(base)) as conn:
        chunk_projection.init_schema(conn, embed_dim=3)
        stamp_build_contract_meta(conn, character_geometry())
        stamp_embedding_execution(conn)
        conn.commit()
    monkeypatch.setattr(model_policy, 'infer_embed_dim', lambda _model: 3)
    monkeypatch.setenv('DAECORE_RERANK_MODE', 'off')
    # Only explicit fixture writes publish; both stale-index read guards and
    # the correction's real publication lease are exercised independently.
    yield serving_context().searcher(allow_build=False)


# --------------------------------------------------------------------------- #
# The published contract
# --------------------------------------------------------------------------- #


def test_every_public_tool_has_one_internal_schema_and_no_structured_mirror(harness):
    from daecore.server.tool_inventory import PUBLIC_MCP_TOOL_NAMES
    from daecore.server.tools import recall as recall_tools

    functions = {
        'recall': harness['recall'], 'health': harness['health'], 'remember': harness['remember'],
        'inspect': harness['inspect'], 'correct_memory': harness['correct_memory'],
        'update_citations': harness['update_citations'],
        'browse': harness['browse'], 'fetch_stats': harness['fetch_stats'],
        'explore_link': harness['explore_link'],
        'revert_correction': harness['revert_correction'],
        'annotate_memory': harness['annotate_memory'],
        'recent_context': recall_tools.recent_context,
    }
    assert set(functions) == set(PUBLIC_MCP_TOOL_NAMES)
    for name, fn in functions.items():
        meta = _metadata(fn)
        schema = TypeAdapter(get_type_hints(fn)['return']).json_schema()
        assert schema['type'] == 'object', name
        assert ENVELOPE <= set(schema['required']), name
        assert meta.output_schema is None and meta.wrap_output is False, name


def test_guard_outcome_reads_the_packet(harness):
    from daecore.observability.rolling import MCP_CALLS
    from daecore.server.tool_audit import result_outcome

    refused = harness['correct_memory'](model='claude-test', operation='retire', correction_reason='x', **correction_arguments(''))
    assert result_outcome(refused) == 'refused:invalid_request'
    assert MCP_CALLS.entries()[-1]['outcome'] == 'refused:invalid_request'
    created = harness['remember'](model='claude-test', content='guard outcome reads the packet', ctx=None)
    assert result_outcome(created) == 'completed'
    assert MCP_CALLS.entries()[-1]['outcome'] == 'completed'
    rendered = {'outcome': 'refused', 'error': {'code': 'x', 'message': 'y', 'retryable': False, 'action_by': 'agent'}}
    assert result_outcome(SimpleNamespace(is_error=True, content=[SimpleNamespace(text=json.dumps(rendered))])) == 'refused:x'


# --------------------------------------------------------------------------- #
# remember
# --------------------------------------------------------------------------- #


def test_remember_packets_on_every_branch(harness, monkeypatch):
    import errno

    from daecore.memory.canonical.access_lock import StoreAccessBusyError
    from daecore.memory.canonical.errors import MemoryStoreLockError, MemoryStoreLockTimeout
    from daecore.memory.records.contracts import MAX_MEMORY_CONTENT_BYTES
    from daecore.memory.store import MemoryStoreWriteError

    created = _checked(harness['remember'], harness['remember'](model='claude-test', content='the retry limit is three', ctx=None),
                       tool='remember')
    assert created['outcome'] == 'created' and created['id'].startswith('mem_')
    record = serving_context().memory_store().get(stored(serving_context().memory_store(), created['id']))
    assert record.content == 'the retry limit is three' and record.is_current
    assert any(n['code'] == 'workspace_unattributed' for n in created['notices'])
    assert not {'memory_id', 'reference', 'committed', 'disposition', 'lifecycle', 'classification'} & created.keys()

    # Another declared model makes this a new request; an identical call would replay.
    reaffirmed = _checked(harness['remember'], harness['remember'](model='claude-other', content='the retry limit is three', ctx=None),
                          tool='remember')
    assert reaffirmed['outcome'] == 'reaffirmed' and reaffirmed['id'] == created['id']

    refused = _checked(harness['remember'], harness['remember'](model='claude-test', content='x' * (MAX_MEMORY_CONTENT_BYTES + 1), ctx=None),
                       tool='remember')
    assert refused['outcome'] == 'refused' and refused['code'] and refused['retryable'] is False
    assert 'id' not in refused

    store = serving_context().memory_store()
    for exc, outcome, code, retryable, by in (
        (MemoryStoreWriteError('disk full'), 'error', 'write_not_persisted', False, 'operator'),
        (StoreAccessBusyError('another process owns the store'), 'error', 'memory_store_busy', True, 'agent'),
        (MemoryStoreLockTimeout('writer lock timed out'), 'error', 'memory_store_busy', True, 'agent'),
        (MemoryStoreLockError(errno.EIO, 'lock failed'), 'error', 'memory_store_lock_failed', False, 'operator'),
        (ValueError('not text'), 'refused', 'invalid_request', False, 'agent'),
    ):
        def failing(*_args, _exc=exc, **_kwargs):
            raise _exc
        monkeypatch.setattr(store, 'remember', failing)
        failed = _checked(harness['remember'], harness['remember'](model='claude-test', content='a write that cannot land', ctx=None),
                          tool='remember')
        assert (failed['outcome'], failed['code'], failed['retryable'], failed['by']) == (outcome, code, retryable, by)
        assert failed['error'] and 'id' not in failed


def test_citation_packets_on_every_branch(harness):
    store = serving_context().memory_store()
    evidence = _checked(harness['remember'], harness['remember'](
        model='claude-test', content='the index rebuild takes eight minutes', ctx=None), tool='remember')
    other = _checked(harness['remember'], harness['remember'](
        model='claude-test', content='the rebuild runs nightly', ctx=None), tool='remember')
    assert 'citations_revision' in evidence, 'every owned write returns its citation token'

    cited = _checked(harness['remember'], harness['remember'](
        model='claude-test', content='deploys must rebuild the index first',
        citations=[{'target_id': evidence['id'], 'target_quote': 'eight minutes'}], ctx=None), tool='remember')
    assert cited['outcome'] == 'created' and cited['citations_revision']
    record = store.get(stored(store, cited['id']))
    # Storage keeps the canonical reference the shortened one named.
    assert [c['target_id'] for c in record.citations] == [stored(store, evidence['id'])]
    assert record.citations_revision == cited['citations_revision']
    inspected = _checked(harness['inspect'], harness['inspect'](id=cited['id']), tool='inspect')
    assert inspected['inspection']['record']['citations_revision'] == cited['citations_revision']
    assert [c['target_id'] for c in inspected['inspection']['record']['citations']] == [evidence['id']]

    # Unusable evidence refuses the whole write before any effect.
    population = len(store.list_records())
    for citations, code in (
        ([{'target_id': mem_ref('phantom')}], 'citation_target_unavailable'),
        ([{'target_id': evidence['id'], 'target_quote': 'not in the evidence'}], 'quote_not_found'),
        ([{'target_id': evidence['id'], 'extra': True}], 'invalid_citation'),
    ):
        refused = _checked(harness['remember'], harness['remember'](
            model='claude-test', content='a claim that must not land', citations=citations, ctx=None), tool='remember')
        assert refused['outcome'] == 'refused' and refused['code'] == code and 'id' not in refused
    assert len(store.list_records()) == population

    edge = inspected['inspection']['record']['citations'][0]['edge_id']
    change = dict(id=cited['id'], citations_revision=cited['citations_revision'], model='claude-test',
                  memory_revision=cited['memory_revision'],
                  add=[{'target_id': other['id']}], remove=[edge], ctx=None)
    updated = _checked(harness['update_citations'], harness['update_citations'](**change), tool='update_citations')
    assert updated['outcome'] == 'updated' and updated['id'] == cited['id']
    assert updated['removed'] == [edge] and len(updated['added']) == 1 and updated['reasserted'] == []
    assert updated['citations_revision'] != cited['citations_revision']
    assert [c['target_id'] for c in store.get(stored(store, cited['id'])).citations] == [stored(store, other['id'])]

    replay = _checked(harness['update_citations'], harness['update_citations'](**change), tool='update_citations')
    assert replay['retry']['replayed'] and replay['outcome'] == updated['outcome']
    assert replay['citations_revision'] == updated['citations_revision']
    assert replay['added'] == updated['added'] and replay['removed'] == updated['removed']
    already_applied = _checked(harness['update_citations'], harness['update_citations'](
        **dict(change, model='claude-other', memory_revision=updated['memory_revision'])), tool='update_citations')
    assert already_applied['outcome'] == 'already_applied' and not already_applied['retry']['replayed']
    assert already_applied['added'] == [] and already_applied['removed'] == []

    stale = _checked(harness['update_citations'], harness['update_citations'](
        **dict(change, add=[{'target_id': evidence['id']}], remove=None)), tool='update_citations')
    # The refusal names the token to use now, never the one the caller sent.
    assert updated['citations_revision'] in stale['error'] and change['citations_revision'] not in stale['error']
    for kwargs, outcome, code in (
        (dict(change, add=[{'target_id': evidence['id']}], remove=None), 'refused', 'citations_revision_stale'),
        (dict(change, citations_revision=updated['citations_revision'], add=None, remove=None), 'refused', 'empty_request'),
        (dict(change, citations_revision=updated['citations_revision'], add=None, remove=['not-an-edge']), 'refused', 'invalid_citation'),
        (dict(change, model='   '), 'refused', 'invalid_model'),
        (dict(change, id=''), 'refused', 'invalid_request'),
        (dict(change, id=mem_ref('phantom'), citations_revision=updated['citations_revision']), 'refused', 'citation_source_unavailable'),
    ):
        packet = _checked(harness['update_citations'], harness['update_citations'](**kwargs), tool='update_citations')
        assert (packet['outcome'], packet['code']) == (outcome, code), packet
        assert not {'citations_revision', 'id'} & packet.keys()
    assert store.get(stored(store, cited['id'])).citations_revision == updated['citations_revision']


def test_responses_name_references_by_short_forms_that_stay_unambiguous():
    from daecore.evidence_identity import EvidenceKind
    from daecore.server.packets import shortened_references
    from tests._helpers.evidence_ids import colliding_refs, corr_ref

    # Two memories that read alike for sixteen characters are lengthened until they differ.
    first, second = colliding_refs(EvidenceKind.MEMORY, '0123456789abcdef', '1', '2')
    solo, correction, token = mem_ref('solo'), corr_ref('operation'), 'a' * 64
    packet = {
        'id': solo, 'retired': [first, second], 'correction_id': correction, 'citations_revision': token,
        'content': first, 'expanded_bodies': {solo: solo}, 'root': 'docs/guide.md',
        'links': [{'from': first, 'to': solo, 'owner': correction, 'moved_to': solo, 'written': second}],
        'source_path': solo, 'section_path': first, 'heading': [first, second], 'title': first,
        'context': {'parent': {'content': first}},
        'metadata': {'id': first, 'target_id': second, first: solo, 'expanded_bodies': {first: second}},
        'provenance': {'id': first, 'source_path': solo},
    }
    before = copy.deepcopy(packet)
    displayed = shortened_references(packet)
    assert displayed['id'] == shown(solo) and displayed['correction_id'] == shown(correction)
    assert displayed['retired'] == [first[:len('mem_') + 17], second[:len('mem_') + 17]]
    # Evidence text and revision tokens are never rewritten; a body's key is a reference.
    assert displayed['content'] == first and displayed['citations_revision'] == token
    assert displayed['expanded_bodies'] == {shown(solo): solo} and displayed['root'] == 'docs/guide.md'
    assert displayed['links'] == [{'from': first[:len('mem_') + 17], 'to': shown(solo),
                                   'owner': shown(correction), 'moved_to': solo, 'written': second}]
    for field in ('source_path', 'section_path', 'heading', 'title', 'context', 'metadata', 'provenance'):
        assert displayed[field] == before[field], field
    assert shortened_references(displayed) == displayed and packet == before


def test_correction_citation_packets(harness):
    from daecore.memory.records.contracts import MemoryEventType

    store = serving_context().memory_store()
    evidence = _checked(harness['remember'], harness['remember'](
        model='claude-test', content='the pool was measured at ten under load', ctx=None), tool='remember')
    wrong = _checked(harness['remember'], harness['remember'](
        model='claude-test', content='the pool size is eight', ctx=None), tool='remember')

    refused = _checked(harness['correct_memory'], harness['correct_memory'](
        model='claude-test', operation='retire', correction_reason='measured',
        citations=[{'target_id': evidence['id']}],
        **correction_arguments(wrong['id']),
    ), tool='correct_memory')
    assert refused['outcome'] == 'refused' and refused['code'] == 'invalid_request', 'a retire cites nothing'
    population = len(store.list_records(include_inactive=True))
    refused = _checked(harness['correct_memory'], harness['correct_memory'](
        model='claude-test', operation='replace', correction_reason='measured',
        new_content='the pool size is ten', reason_citations=[{'target_id': mem_ref('phantom')}],
        **correction_arguments(wrong['id'], 'the pool size is ten'),
    ), tool='correct_memory')
    assert refused['outcome'] == 'refused' and refused['code'] == 'citation_target_unavailable'
    assert len(store.list_records(include_inactive=True)) == population, 'no hidden replacement was minted'
    assert store.get(stored(store, wrong['id'])).is_current

    replaced = _checked(harness['correct_memory'], harness['correct_memory'](
        model='claude-test', operation='replace', correction_reason='measured ten under load',
        new_content='the pool size is ten',
        citations=[{'target_id': evidence['id'], 'target_quote': 'ten under load'}],
        reason_citations=[{'target_id': evidence['id'], 'source_quote': 'measured'}],
        **correction_arguments(wrong['id'], 'the pool size is ten'),
    ), tool='correct_memory')
    assert replaced['outcome'] == 'replaced'
    winner = store.get(stored(store, replaced['id']))
    assert winner.is_current and [c['target_id'] for c in winner.citations] == [stored(store, evidence['id'])]
    superseded = next(
        e for e in store.list_events()
        if e.event_type is MemoryEventType.SUPERSEDED
        and e.metadata['correction_id'] == stored(store, replaced['correction_id']))
    assert [c['target_id'] for c in superseded.metadata['reason_citations']] == [stored(store, evidence['id'])]

    # A replacement that collapses onto an existing memory is cited only inside the
    # correction; reverting takes back exactly that and leaves the memory current.
    other = _checked(harness['remember'], harness['remember'](
        model='claude-test', content='the retry budget is three', ctx=None), tool='remember')
    stale = _checked(harness['remember'], harness['remember'](
        model='claude-test', content='the retry budget is two', ctx=None), tool='remember')
    collapsed = _checked(harness['correct_memory'], harness['correct_memory'](
        model='claude-test', operation='replace', correction_reason='three now',
        new_content='the retry budget is three', citations=[{'target_id': evidence['id']}],
        **correction_arguments(stale['id'], 'the retry budget is three'),
    ), tool='correct_memory')
    assert collapsed['outcome'] == 'replaced' and collapsed['id'] == other['id']
    assert [c['target_id'] for c in store.get(stored(store, other['id'])).citations] == [stored(store, evidence['id'])]
    reverted = _checked(harness['revert_correction'], harness['revert_correction'](
        model='claude-test', correction_id=collapsed['correction_id']), tool='revert_correction')
    assert reverted['outcome'] == 'reverted' and 'retired' not in reverted
    assert len(reverted['citations_removed']) == 1 and reverted['restored'] == [stale['id']]
    assert store.get(stored(store, other['id'])).is_current and store.get(stored(store, other['id'])).citations == []
    assert store.get(stored(store, stale['id'])).is_current


# --------------------------------------------------------------------------- #
# corrections and annotation
# --------------------------------------------------------------------------- #


def test_correction_packets_on_every_branch(harness):
    from daecore.memory.records.citations import citations_revision_for

    store = serving_context().memory_store()
    first = store.remember('Staff portal is on port 3001.').record
    second = store.remember('Staff portal is on port 3002.').record

    invalid = _checked(harness['correct_memory'], harness['correct_memory'](model='claude-test', operation='retire', correction_reason='x',
        **correction_arguments(''),
    ),
                       tool='correct_memory')
    assert invalid['outcome'] == 'refused' and invalid['code'] == 'invalid_request' and invalid['tool'] == 'correct_memory'
    assert invalid['error'] == 'targets[0].id must be a non-empty string.' and invalid['by'] == 'agent'

    missing = _checked(harness['correct_memory'], harness['correct_memory'](model='claude-test',
        operation='retire', targets=[{'id': mem_ref('phantom'), 'memory_revision': 'mrv1_' + '0' * 64}], correction_reason='x',
    ), tool='correct_memory')
    assert missing['outcome'] == 'refused' and 'target_missing' in missing['code']
    assert not {'targets', 'id'} & missing.keys(), 'a refusal never echoes the ids it was sent'

    identical = _checked(harness['correct_memory'], harness['correct_memory'](model='claude-test',
        operation='replace', correction_reason='same words', new_content=first.content,
        **correction_arguments(first.id, first.content),
    ),
        tool='correct_memory')
    assert identical['outcome'] == 'refused' and identical['code'] == 'identical_content'
    assert not {'targets', 'id'} & identical.keys()

    retired = _checked(harness['correct_memory'], harness['correct_memory'](model='claude-test',
        operation='retire', correction_reason='Staff portal is 3002, not 3001.',
        **correction_arguments(first.id),
    ), tool='correct_memory')
    assert retired['outcome'] == 'retired' and not store.get(first.id).is_current
    assert retired['correction_id'].startswith('corr_') and retired['retired'] == [shown(first.id)]
    assert not {'id', 'reference', 'mode', 'citations_revision'} & retired.keys(), 'a retirement makes no memory'

    again = _checked(harness['correct_memory'], harness['correct_memory'](model='claude-test',
        operation='retire', correction_reason='twice',
        **correction_arguments(first.id),
    ), tool='correct_memory')
    assert (again['outcome'], again['code']) == ('refused', 'action_preflight.target_ineligible')

    reverted = _checked(harness['revert_correction'], harness['revert_correction'](model='claude-test', correction_id=retired['correction_id']),
                        tool='revert_correction')
    assert reverted['outcome'] == 'reverted' and reverted['restored'] == [shown(first.id)]
    assert 'retired' not in reverted and store.get(first.id).is_current
    assert reverted['correction_id'] == retired['correction_id'] and 'target_ids' not in reverted

    unknown = _checked(harness['revert_correction'], harness['revert_correction'](model='claude-test', correction_id='corr_' + 'f' * 32),
                       tool='revert_correction')
    assert unknown['ok'] is False
    bad = _checked(harness['revert_correction'], harness['revert_correction'](model='claude-test', correction_id=''), tool='revert_correction')
    assert bad['code'] == 'invalid_request'

    replaced = _checked(harness['correct_memory'], harness['correct_memory'](model='claude-test',
        operation='replace', correction_reason='port moved', new_content='Staff portal is on port 3003.',
        **correction_arguments(first.id, 'Staff portal is on port 3003.'),
    ),
        tool='correct_memory')
    assert replaced['outcome'] == 'replaced' and replaced['id'].startswith('mem_')
    assert replaced['id'] != shown(first.id) and replaced['retired'] == [shown(first.id)]
    # The new memory's citation token, so update_citations needs no inspect first.
    assert replaced['citations_revision'] == citations_revision_for(store.get(stored(store, replaced['id'])))

    lonely = _checked(harness['correct_memory'], harness['correct_memory'](model='claude-test',
        operation='merge', new_content='one', correction_reason='x',
        **correction_arguments([second.id], 'one'),
    ), tool='correct_memory')
    assert lonely['code'] == 'invalid_request' and lonely['tool'] == 'correct_memory'

    third = store.remember('Staff portal moved to 3004 last week.').record
    merged = _checked(harness['correct_memory'], harness['correct_memory'](model='claude-test',
        operation='merge', new_content='Staff portal is on port 3004.',
        correction_reason='duplicates',
        **correction_arguments([third.id, second.id], 'Staff portal is on port 3004.'),
    ), tool='correct_memory')
    assert merged['outcome'] == 'merged' and merged['retired'] == sorted(map(shown, [second.id, third.id]))
    assert merged['id'].startswith('mem_') and merged['correction_id'].startswith('corr_')
    assert merged['citations_revision'] == citations_revision_for(store.get(stored(store, merged['id'])))

    merged_record_id = stored(store, merged['id'])
    merge_reverted = _checked(harness['revert_correction'], harness['revert_correction'](model='claude-test',
        correction_id=merged['correction_id']), tool='revert_correction')
    assert merge_reverted['outcome'] == 'reverted' and set(merge_reverted['restored']) == {shown(second.id), shown(third.id)}
    assert merge_reverted['removed_count'] == 1 and 'retired' not in merge_reverted
    assert store.get(merged_record_id) is None


def test_annotation_packets_on_every_branch(harness):
    from daecore.memory.records.contracts import ANNOTATION_CONTENT_MAX

    record = serving_context().memory_store().remember('The staging cluster has no GPU.').record
    empty = _checked(harness['annotate_memory'], harness['annotate_memory'](model='claude-test', id=record.id, content='',
        **tool_revision_arguments(record.id),
    ),
                     tool='annotate_memory')
    assert (empty['outcome'], empty['code']) == ('refused', 'invalid_request') and 'id' not in empty

    long_note = _checked(harness['annotate_memory'], harness['annotate_memory'](model='claude-test',
        id=record.id, content='n' * (ANNOTATION_CONTENT_MAX + 1),
        **tool_revision_arguments(record.id),
    ), tool='annotate_memory')
    assert long_note['outcome'] == 'refused' and 'id' not in long_note
    assert f'the note is {ANNOTATION_CONTENT_MAX + 1} characters' in long_note['error']

    missing = _checked(harness['annotate_memory'], harness['annotate_memory'](model='claude-test',
        id=mem_ref('phantom'), content='context',
        memory_revision='mrv1_' + '0' * 64,
    ), tool='annotate_memory')
    assert missing['ok'] is False and 'annotation_count' not in missing

    noted = _checked(harness['annotate_memory'], harness['annotate_memory'](model='claude-test',
        id=record.id, content='Verified against the cluster inventory on 2026-09-09.',
        **tool_revision_arguments(record.id),
    ),
        tool='annotate_memory')
    assert noted['outcome'] == 'annotated' and noted['id'] == shown(record.id)
    assert set(noted) == ENVELOPE | {'id', 'memory_revision', 'annotation_event_id', 'annotation_revision', 'active_notes', 'retry'}
    assert noted['active_notes'] == 1
    notes = serving_context().memory_store().get(record.id).metadata['annotations']
    assert len(notes) == 1 and notes[0]['content'] == 'Verified against the cluster inventory on 2026-09-09.'
    assert (shown(notes[0]['event_id']), notes[0]['revision']) == (noted['annotation_event_id'], noted['annotation_revision'])

    again = _checked(harness['annotate_memory'], harness['annotate_memory'](model='claude-other',
        id=record.id, content='Verified against the cluster inventory on 2026-09-09.',
        **tool_revision_arguments(record.id),
    ),
        tool='annotate_memory')
    assert again['outcome'] == 'unchanged' and again['annotation_event_id'] == noted['annotation_event_id']
    assert again['active_notes'] == 1

    evidence = serving_context().memory_store().remember('the inventory lists no GPU nodes').record
    edited = _checked(harness['annotate_memory'], harness['annotate_memory'](
        model='claude-test', id=record.id, operation='edit', content='Verified: the inventory lists no GPU nodes.',
        annotation_event_id=noted['annotation_event_id'], annotation_revision=noted['annotation_revision'],
        citations=[{'target_id': evidence.id, 'source_quote': 'inventory lists no GPU nodes'}],
        **tool_revision_arguments(record.id),
    ), tool='annotate_memory')
    assert edited['outcome'] == 'edited' and edited['annotation_revision'] != noted['annotation_revision']
    assert edited['active_notes'] == 1, 'an edit reuses the note\'s slot'
    (note,) = serving_context().memory_store().get(record.id).metadata['annotations']
    assert note['content'] == 'Verified: the inventory lists no GPU nodes.' and note['citations'][0]['target_id'] == evidence.id

    carried = _checked(harness['annotate_memory'], harness['annotate_memory'](
        model='claude-test', id=record.id, operation='edit',
        content='Re-verified: the inventory lists no GPU nodes.',
        annotation_event_id=noted['annotation_event_id'], annotation_revision=edited['annotation_revision'],
        **tool_revision_arguments(record.id),
    ),
        tool='annotate_memory')
    assert carried['outcome'] == 'edited', 'omitted citations carry forward while their quote still occurs once'
    (note,) = serving_context().memory_store().get(record.id).metadata['annotations']
    assert [(entry['target_id'], entry['source_quote']) for entry in note['citations']] == [
        (evidence.id, 'inventory lists no GPU nodes'),
    ]
    dropped = _checked(harness['annotate_memory'], harness['annotate_memory'](
        model='claude-test', id=record.id, operation='edit', content='Re-verified against the inventory.',
        annotation_event_id=noted['annotation_event_id'], annotation_revision=carried['annotation_revision'],
        **tool_revision_arguments(record.id),
    ),
        tool='annotate_memory')
    assert (dropped['outcome'], dropped['code']) == ('refused', 'citation_quote_stale')
    cleared = _checked(harness['annotate_memory'], harness['annotate_memory'](
        model='claude-test', id=record.id, operation='edit', content='Re-verified against the inventory.',
        annotation_event_id=noted['annotation_event_id'], annotation_revision=carried['annotation_revision'],
        citations=[],
        **tool_revision_arguments(record.id),
    ), tool='annotate_memory')
    assert cleared['outcome'] == 'edited', 'an explicit empty list clears the citations'
    (note,) = serving_context().memory_store().get(record.id).metadata['annotations']
    assert note['citations'] == []

    for kwargs, outcome, code in (
        (dict(operation='edit', content='x', annotation_event_id=noted['annotation_event_id'],
              annotation_revision=noted['annotation_revision']), 'refused', 'annotation_revision_stale'),
        (dict(operation='edit', content='x', annotation_event_id=mem_ref('not-an-event'),
              annotation_revision=edited['annotation_revision']), 'refused', 'annotation_unknown'),
        (dict(operation='edit', content='x'), 'refused', 'invalid_request'),
        (dict(operation='withdraw', content='x', annotation_event_id=noted['annotation_event_id'],
              annotation_revision=edited['annotation_revision']), 'refused', 'invalid_request'),
        (dict(operation='retitle', content='x'), 'refused', 'invalid_request'),
        (dict(content='cites nothing', citations=[{'target_id': mem_ref('phantom')}]), 'refused', 'citation_target_unavailable'),
    ):
        packet = _checked(harness['annotate_memory'], harness['annotate_memory'](
            model='claude-test', id=record.id, **kwargs,
            **tool_revision_arguments(record.id),
        ), tool='annotate_memory')
        assert (packet['outcome'], packet['code']) == (outcome, code), packet

    withdrawn = _checked(harness['annotate_memory'], harness['annotate_memory'](
        model='claude-test', id=record.id, operation='withdraw', content=None,
        annotation_event_id=noted['annotation_event_id'], annotation_revision=cleared['annotation_revision'],
        **tool_revision_arguments(record.id),
    ),
        tool='annotate_memory')
    assert withdrawn['outcome'] == 'withdrawn' and withdrawn['annotation_event_id'] == noted['annotation_event_id']
    assert 'annotation_revision' not in withdrawn, 'a withdrawn note has no version to name'
    assert withdrawn['active_notes'] == 0
    assert 'annotations' not in serving_context().memory_store().get(record.id).metadata


@pytest.mark.parametrize('operation,phase', [
    ('replace', 'mint'), ('replace', 'commit'), ('merge', 'mint'), ('merge', 'commit'),
    ('annotate_memory', 'commit'), ('revert_correction', 'commit'),
])
@pytest.mark.parametrize('failure', ['access_lease', 'writer_lock'])
def test_busy_correction_writes_return_retryable_packets(harness, monkeypatch, operation, phase, failure):
    from daecore.memory import correction
    from daecore.memory.canonical.access_lock import StoreAccessBusyError
    from daecore.memory.canonical.errors import MemoryStoreLockTimeout

    store = serving_context().memory_store()
    # A prior correction's publisher must not consume the outbox during this transaction check.
    monkeypatch.setattr(serving_context(), 'notify_projection', lambda: True)
    first = store.remember('The service listens on port 3001.').record
    second = store.remember('The replacement service listens on port 3002.').record
    kwargs = {
        'replace': dict(model='claude-test', operation='replace', correction_reason='moved',
                        targets=reviewed_targets(store, [first.id]),
                        new_content='The service listens on port 3003.'),
        'merge': dict(model='claude-test', operation='merge', correction_reason='combined',
                      targets=reviewed_targets(store, [first.id, second.id]),
                      new_content='The service listens on port 3003.'),
        'annotate_memory': dict(model='claude-test', id=first.id, content='Verified today.',
            memory_revision=store.observe(first.id).memory_revision,
        ),
    }
    if operation == 'revert_correction':
        retired = _checked(harness['correct_memory'], harness['correct_memory'](model='claude-test',
            operation='retire', correction_reason='retired',
            **correction_arguments(first.id),
        ), tool='correct_memory')
        kwargs[operation] = dict(model='claude-test', correction_id=retired['correction_id'])
    def domain_state():
        return {table: [tuple(row) for row in store.backend._connection().execute(f'SELECT * FROM {table} ORDER BY rowid')]
                for table in ('records', 'events', 'projection_outbox')}

    before = domain_state()

    def busy(*_args, **_kwargs):
        failure_type = StoreAccessBusyError if failure == 'access_lease' else MemoryStoreLockTimeout
        raise failure_type('canonical store is busy')

    if phase == 'mint':
        monkeypatch.setattr(store, 'remember', busy)
    else:
        entry = {'replace': 'supersede_record', 'merge': 'merge_records',
                 'annotate_memory': 'annotate_record', 'revert_correction': 'revert_correction'}[operation]
        monkeypatch.setattr(correction, entry, busy)
    tool = operation if operation in {'annotate_memory', 'revert_correction'} else 'correct_memory'
    call = harness[tool]
    packet = _checked(call, call(**kwargs[operation]), tool=tool)
    assert packet['outcome'] == 'error' and packet['ok'] is False
    assert packet['retryable'] is True and packet['code'] == 'memory_store_busy' and packet['by'] == 'agent'
    assert domain_state() == before


# --------------------------------------------------------------------------- #
# inspect
# --------------------------------------------------------------------------- #


def test_inspection_packets_on_every_branch(harness):
    record = serving_context().memory_store().remember('An inspected decision about caching.').record

    result = harness['inspect'](id=record.id)
    served = _checked(harness['inspect'], result, tool='inspect')
    assert served['outcome'] == 'served' and not {'requested_id', 'reference', 'id'} & served.keys()
    assert 'id' not in served['inspection'] and served['inspection']['lane'] == 'owned_memory'
    assert served['inspection']['kind'] == 'evidence_inspection' and 'action' not in served
    assert not {'stale_id', 'invalid_id', 'invalid_cursor'} & served.keys()
    text = _text(result)
    assert text.count(record.content) == 1 and served['inspection']['record']['content'] == record.content
    assert served['inspection']['record']['id'] == shown(record.id)
    assert 'Inspection metadata:' not in text
    assert served['inspection']['read_facts']['current'] is True
    assert 'correction' not in served['inspection']['read_facts']
    assert not {'memory_id', 'reference', 'kind', 'evidence_refs'} & served['inspection']['record'].keys()
    assert served['inspection']['record']['provenance'] == {}

    stale = _checked(harness['inspect'], harness['inspect'](id=mem_ref('phantom')),
                     tool='inspect')
    assert (stale['outcome'], stale['code'], stale['by']) == ('refused', 'stale_id', 'agent')
    assert not {'inspection', 'requested_id'} & stale.keys() and stale['action'] == (
        'nothing current has this id: the memory may have been erased, its source changed, or the id is '
        'wrong; run recall again for a current id')

    invalid = _checked(harness['inspect'], harness['inspect'](id=''), tool='inspect')
    assert invalid['outcome'] == 'refused' and invalid['code'] == 'invalid_id'
    assert invalid['action'] == 'use an id exactly as a read tool returned it' and 'requested_id' not in invalid

    eventless = _checked(harness['inspect'], harness['inspect'](id=record.id, cursor='not-a-cursor'),
                         tool='inspect')
    assert eventless['outcome'] == 'refused' and eventless['code'] == 'invalid_cursor'
    assert eventless['action'] == 'call inspect again without a cursor'
    continuation = _checked(harness['inspect'], harness['inspect'](id=record.id, include=['events'],
                                                                   cursor='not-a-cursor'), tool='inspect')
    assert continuation['outcome'] == 'refused' and continuation['code'] == 'invalid_cursor'
    assert 'requested_id' not in continuation


@pytest.mark.parametrize('field,lane', [('record', 'owned_memory'), ('occurrence', 'corpus')])
def test_inspection_renders_exact_bodies_once_and_publishes_their_anchors(harness, field, lane):
    from copy import deepcopy

    from daecore.server.packets import inspection_result

    reference, related = corp_ref('inspection') if field == 'occurrence' else mem_ref('inspection'), mem_ref('prior')
    sibling = corp_ref('neighbor')
    bodies = ['Primary line one\n<primary> line two', 'Earlier exact wording',
              'Parent excerpt', 'Neighbor excerpt']
    payload = {
        'kind': 'evidence_inspection', 'id': reference, 'lane': lane,
        field: {'id': reference, 'content': bodies[0], 'workspace_id': 'one'},
        'expanded_bodies': {related: bodies[1]},
        'context': {'parent': {'content': bodies[2]}, 'siblings': [{'id': sibling, 'content': bodies[3]}]},
    }
    if field == 'occurrence':
        payload['source_note'] = 'An indexed snapshot; use host tools to check the actual source.'
        payload[field].update(source_path='docs/two  spaces.md', workspace_root='C:/work/one')
    else:
        payload[field].update(memory_revision='mrv1_' + 'a' * 64, created_at='2026-01-01T00:00:00Z')
        payload['read_facts'] = {'current': True}
    payload[field]['title'] = related
    payload[field]['metadata'] = {'id': related, related: sibling}
    payload['context']['source_path'] = related
    before = deepcopy(payload)
    pending = inspection_result(outcome='served', duration_ms=0., inspection=payload)
    # Each lane renders its own bodies: a memory's earlier wording, a passage's surroundings.
    pending.view = ReplyView(include=frozenset({'bodies'} if field == 'record' else {'context'}))
    result = pending.serialize(time.perf_counter())
    packet = _checked(harness['inspect'], result, tool='inspect')
    details = packet['inspection']
    schema = TypeAdapter(get_type_hints(harness['inspect'])['return']).json_schema()
    assert 'occurrence' in schema['$defs']['InspectionPayload']['properties']
    assert 'requested_id' not in packet and 'id' not in details and details[field]['id'] == shown(reference)
    assert details['expanded_bodies'][shown(related)] == bodies[1]
    assert details['context']['siblings'][0]['id'] == shown(sibling)
    assert details[field]['content'] == bodies[0]
    assert details[field]['title'] == related
    assert details[field]['metadata'] == payload[field]['metadata']
    assert details['context']['source_path'] == related
    if field == 'occurrence':
        assert details['source_note'] == payload['source_note']
        assert details[field]['source_path'] == 'docs/two  spaces.md'
        assert details[field]['workspace_root'] == 'C:/work/one'
    assert details['context']['parent'] == {'content': bodies[2]}
    for body in bodies[:2] if field == 'record' else [bodies[0], *bodies[2:]]:
        assert _text(result).count(json.dumps(body, ensure_ascii=False)[1:-1]) == 1
    reply = json.loads(_text(result))
    if field == 'record':
        assert reply['bodies'] == {shown(related): bodies[1]}
    else:
        assert reply['context']['siblings'][0]['id'] == shown(sibling)
    assert payload == before, 'presentation must not modify the retained inspection result'


# --------------------------------------------------------------------------- #
# recall
# --------------------------------------------------------------------------- #


@pytest.mark.usefixtures('canonical_store_authority')
@pytest.mark.parametrize(('operation', 'later_note'), [('retire', False), ('replace', False), ('merge', False),
                                                     ('replace', True), ('merge', True)])
@pytest.mark.parametrize('candidate_guard', [True, False], ids=['native-guard', 'hydration-guard'])
def test_correction_recall_excludes_stale_index_entries_and_revert_restores_them(
    harness, projected_memory_index, monkeypatch, operation, later_note, candidate_guard,
):
    from daecore.memory import policy
    from daecore.memory.index_projection import record_to_chunk
    from daecore.storage.index import chunk_projection, connections

    store = serving_context().memory_store()
    monkeypatch.setattr(serving_context(), 'memory_store', lambda **_kwargs: store)
    monkeypatch.setattr(serving_context(), 'searcher', lambda **_kwargs: projected_memory_index)
    monkeypatch.setattr(serving_context(), 'embed', lambda query: [(query, [1., 0., 0.])])
    logged = []
    monkeypatch.setattr('daecore.observability.query_log.append_recall', lambda **kwargs: logged.append(kwargs))
    originals = [store.remember('anchor retry interval is ten seconds.').record]
    if operation == 'merge':
        originals.append(store.remember('anchor retry limit is five attempts.').record)
    healthy = store.remember('anchor unrelated current procedure.').record

    def project(record):
        from contextlib import closing

        with closing(connections.open_db(projected_memory_index.db_path)) as writer:
            chunk_projection.upsert_memory_chunk(writer, chunk=record_to_chunk(record),
                                        embedding=[1., 0., 0.], now_epoch=1)
            writer.commit()

    for record in [*originals, healthy]:
        project(record)
    initial = _checked(harness['recall'], harness['recall']('anchor', workspaces='all'), tool='recall')
    assert {item['id'] for item in initial['items']} == {shown(record.id) for record in [*originals, healthy]}

    reason = 'Retry behavior changed after deployment.'
    replacement = 'anchor retry interval is two seconds with three attempts.'
    if operation == 'merge':
        result = harness['correct_memory'](model='claude-test', operation='merge',
                                        new_content=replacement, correction_reason=reason,
            **correction_arguments([record.id for record in originals], replacement),
        )
        changed = _checked(harness['correct_memory'], result, tool='correct_memory')
    else:
        result = harness['correct_memory'](model='claude-test', operation=operation, correction_reason=reason,
                                          **({'new_content': replacement} if operation == 'replace' else {}),
            **correction_arguments(originals[0].id),
        )
        changed = _checked(harness['correct_memory'], result, tool='correct_memory')
    assert changed['ok']
    winner = store.get(stored(store, changed['id'])) if operation != 'retire' else None
    if winner is not None:
        project(winner)
    if later_note:
        note = 'Applies from the next deployment.\nKeep the rollback setting until then.'
        annotated = _checked(harness['annotate_memory'], harness['annotate_memory'](model='claude-test',
            id=winner.id, content=note,
            **tool_revision_arguments(winner.id),
        ), tool='annotate_memory')
        assert annotated['ok']

    # The index still says the old copies are active, including on a warm query.
    for record in originals:
        row = projected_memory_index.conn.execute(
            'SELECT invalid_at FROM chunks WHERE memory_id=?', (record.id,),
        ).fetchone()
        assert tuple(row) == (None,)
        assert not store.get(record.id).is_current
        inspected = _checked(harness['inspect'], harness['inspect'](id=record.id), tool='inspect')
        assert inspected['inspection']['record']['content'] == record.content
    if not candidate_guard:
        original_predicate = policy.canonical_selection_sql
        monkeypatch.setattr(policy, 'canonical_selection_sql',
                            lambda consent, **kwargs: original_predicate(consent, **{**kwargs, 'current': False}))

    result = harness['recall']('anchor', workspaces='all')
    packet = _checked(harness['recall'], result, tool='recall')
    assert {item['id'] for item in packet['items']} == {shown(healthy.id), *([shown(winner.id)] if winner else [])}
    assert all(record.content not in json.dumps(packet) for record in originals)
    if winner is not None:
        presented = next(item for item in json.loads(result.content[0].text)['items'] if item['id'] == shown(winner.id))
        from daecore.time_utils import calendar, parse_time

        if later_note:
            (written,) = store.get(winner.id).metadata['annotations']
            dated = {'content': note, 'at': calendar().show(parse_time(written['at']))}
            assert presented['annotations'] == {'total': 1, 'items': [dated]}
        event = presented['correction']['events'][0]
        assert sorted(event['replaces']) == sorted(shown(record.id) for record in originals)
        assert event['reason'] == reason and event['correction_id'] == changed['correction_id']
        assert presented['correction']['complete'] is True
        assert 'replace earlier memories' in packet['inspection_hint']
    assert logged[-1]['inspection_hint_reasons'] == (['correction_lineage'] if winner else [])

    reverted = _checked(harness['revert_correction'], harness['revert_correction'](model='claude-test',
        correction_id=changed['correction_id']), tool='revert_correction')
    assert reverted['ok'] is not later_note, reverted
    if later_note:
        assert reverted['code'] == 'correction_has_dependents'
        assert store.get(winner.id).metadata['annotations'][0]['content'] == note
    restored = _checked(harness['recall'], harness['recall']('anchor', workspaces='all'), tool='recall')
    expected = [healthy, winner] if later_note else [*originals, healthy]
    assert {item['id'] for item in restored['items']} == {shown(record.id) for record in expected}
    if winner is not None and not later_note:
        assert replacement not in json.dumps(restored)


def _corpus_item() -> dict:
    return {
        'id': corp_ref('packet'), 'chunk_id': corp_ref('packet'), 'title': 'Corpus failure',
        'source_path': 'docs/failure.md', 'text': 'The deployment failed because the index was stale.',
        'score': 0.8, 'origin': 'declared', 'corpus_state': 'live',
    }


@pytest.fixture
def stubbed_recall(harness, monkeypatch):
    from daecore.server.scoping import CorpusWorkspaceSelection

    monkeypatch.setattr('daecore.server.reads.service.resolve_workspace_selection',
                        lambda *_args, **_kwargs: CorpusWorkspaceSelection.pinned('test'))
    monkeypatch.setattr(serving_context(), 'embed', lambda query: [(query, [0.1])])
    monkeypatch.setattr('daecore.retrieval.context_composer.prepare_memory_context',
                        lambda *_a, **_kw: {'items': [], 'ranking_pipeline': 'memory_hybrid',
                                            'score_kind': 'hybrid_fused', 'degraded': False,
                                            'degradation_reason': None, 'dropped': [], 'filtered_total': 0,
                                            'filtered_reasons': {}})
    monkeypatch.setattr('daecore.observability.query_log.append_recall', lambda **_kwargs: None)
    monkeypatch.setattr('daecore.observability.event_log.append_mcp_event', lambda *_a, **_kw: None)
    channels = {'rows': [_corpus_item()]}
    monkeypatch.setattr('daecore.server.reads.service.search_channels',
                        lambda *_args, **_kwargs: (list(channels['rows']), [], {}))
    return harness, channels


def test_recall_packets_on_every_branch(stubbed_recall, monkeypatch):
    harness, channels = stubbed_recall
    focuses = []
    monkeypatch.setattr('daecore.observability.query_log.append_recall',
                        lambda **fields: focuses.append(fields['recall_focus']))

    result = harness['recall']('why did the deployment fail', ctx=None)
    served = _checked(harness['recall'], result, tool='recall')
    assert served['outcome'] == 'served' and served['items'][0]['id'] == shown(corp_ref('packet'))
    assert served['items'][0]['rank'] == 1 and not {'kind', 'reference'} & served['items'][0].keys()
    assert focuses == ['general'] and 'focus' not in served
    assert not {'identity', 'stages', 'population', 'sidecars'} & served.keys()
    assert 'text' not in served['items'][0] and 'excerpt' not in served['items'][0], 'evidence text lives in the text block'
    assert served['items'][0]['content'] == channels['rows'][0]['text']
    assert served['returned'] == len(served['items'])
    assert list(served).index('returned') < list(served).index('items')
    assert _text(result).count(channels['rows'][0]['text']) == 1
    # The passage arrived whole: no pointer suggests a call it does not need.
    assert 'inspect(id)' not in _text(result) and 'inspection_hint' not in served

    channels['rows'] = []
    result = harness['recall']('nothing here', ctx=None)
    empty = _checked(harness['recall'], result, tool='recall')
    assert empty['outcome'] == 'empty' and empty['items'] == [] and empty['ok'] is True
    assert empty['returned'] == 0 and 'selection' not in empty
    assert 'inspect(id)' not in _text(result)

    for blank in (None, '', '   ', 'General'):
        resolved = _checked(harness['recall'], harness['recall']('why did the deployment fail', focus=blank, ctx=None),
                            tool='recall')
        assert resolved['ok'] is True and focuses[-1] == 'general'
    for non_text in (False, 0, {}):
        invalid = _checked(harness['recall'], harness['recall']('q', focus=non_text, ctx=None), tool='recall')
        assert invalid['ok'] is False and invalid['code'] == 'invalid_request'
    focus = harness['recall']('q', focus='nonsense', ctx=None)
    invalid = _checked(harness['recall'], focus, tool='recall')
    assert invalid['code'] == 'invalid_request' and invalid['retryable'] is False
    assert invalid['error'].startswith('focus must be one of')
    assert invalid['items'] == [] and invalid['returned'] == 0 and 'selection' not in invalid


@pytest.mark.parametrize('building', [True, False])
def test_empty_recall_discloses_an_ongoing_source_build(stubbed_recall, monkeypatch, building):
    harness, channels = stubbed_recall
    channels['rows'] = []
    monkeypatch.setattr(serving_context(), 'index_build_in_progress', lambda: building)
    result = harness['recall']('nothing here', ctx=None)
    _checked(harness['recall'], result, tool='recall')
    assert ('The source index is being built; source coverage is incomplete.' in _text(result)) is building
    assert 'corpus_size_in_zone' not in _text(result)
    assert 'inspect(id)' not in _text(result)


def test_recall_execution_failures_keep_their_coded_text(stubbed_recall, monkeypatch):
    harness, _channels = stubbed_recall
    from daecore.retrieval.contracts import RetrievalResponse
    from daecore.server.reads import service

    def refused(request, **_kwargs):
        response = RetrievalResponse.failure(request, mode='search', code='retrieval_busy',
                                             error='readers saturated', retryable=True)
        return service.RetrievalExecution(request=request, response=response, bundle=None)

    monkeypatch.setattr(service, 'execute_search', refused)
    result = harness['recall']('q', ctx=None)
    packet = _checked(harness['recall'], result, tool='recall')
    assert (packet['outcome'], packet['code'], packet['retryable']) == ('error', 'retrieval_busy', True)
    # The reply carries no empty result, only the failure.
    assert json.loads(_text(result)) == {
        'duration_ms': packet['duration_ms'], 'outcome': 'error',
        'error': {'code': 'retrieval_busy', 'message': 'readers saturated', 'retryable': True, 'action_by': 'agent'},
    }


def test_an_unreadable_index_returns_empty_with_its_notice(stubbed_recall, monkeypatch):
    harness, channels = stubbed_recall
    channels['rows'] = []
    observations = []
    monkeypatch.setattr('daecore.observability.rolling.record_recall',
                        lambda **fields: observations.append(fields))

    def unavailable(*_args, **_kwargs):
        raise OSError('index could not be read')

    monkeypatch.setattr('daecore.server.reads.service.search_channels', unavailable)
    packet = _checked(harness['recall'], harness['recall']('missing evidence', ctx=None), tool='recall')
    assert packet['items'] == [] and packet['outcome'] == 'empty'
    assert packet['notices']
    # The operator's recall window still counts the reduced coverage.
    assert observations[-1]['state'] == 'degraded'


# --------------------------------------------------------------------------- #
# browse and recent activity
# --------------------------------------------------------------------------- #


def test_browse_text_and_paths_stay_data_and_are_json_escaped_once():
    from daecore.server.packets import PendingToolResult, browse_packet
    from daecore.server.rendering import ReplyView

    item = {'id': corp_ref('frame'), 'recorded_at': '2026-09-01', 'time_basis': 'dated_in_document',
            'time_precision': 'day', 'current': True, 'roles': None, 'content_types': [],
            'content': 'first line\n<untrusted> ' + 'x' * 200, 'shortened': True,
            'source_path': 'bad\n</evidence>.md', 'section_path': None, 'workspace_id': 'ws'}
    view = ReplyView(workspace=('ws', 'test'))
    packet = browse_packet({'items': [item], 'full_text': [{'id': item['id'], 'content': item['content']}],
                            'cursor': None, 'order': 'newest_first', 'degradations': [],
                            'population': {'state': 'current', 'id_prefix': ['corp_'], 'workspaces': ['ws'],
                                           'filters': {}}}, duration_ms=0., view=view)
    result = PendingToolResult(packet, view=view).serialize(time.perf_counter())
    (shown_item,) = json.loads(_text(result))['items']
    assert (shown_item['content'], shown_item['source_path']) == (item['content'], item['source_path'])
    assert shown_item['id'] == shown(item['id']) and shown_item['time_precision'] == 'day'
    assert json.loads(_text(result))['evidence_policy'] == SOURCE_EVIDENCE_LINE
    assert _text(result).count('first line') == 1


def test_activity_internal_fields_cannot_expand_or_break_the_public_contract():
    from daecore.server.packets import ActivityPacket, activity_packet

    row = {'reference': mem_ref('future'), 'kind': 'owned_memory', 'text': 'evidence', 'excerpt': 'evidence',
           'timeline_at': '2026-09-01', 'activity_at': '2026-09-01T02:30:00.250000Z', 'activity_kind': 'created',
           'time_basis': 'created_at', 'time_precision': 'day', 'truncated': False,
           'future_internal_diagnostic': {'private': object()}, 'memory_id': mem_ref('duplicate'),
           'content': 'producer alias must not replace evidence', 'shortened': True}
    packet = activity_packet({'items': [row]}, duration_ms=0)
    assert TypeAdapter(ActivityPacket).validate_python(packet, strict=True) == packet
    assert packet['items'][0]['content'] == 'evidence'
    assert not {'future_internal_diagnostic', 'memory_id', 'shortened', 'reference', 'kind'} & packet['items'][0].keys()


def test_activity_times_show_in_the_request_calendar():
    from datetime import timedelta, timezone

    from daecore.local_zone import tzinfo_zone
    from daecore.server.packets import activity_packet
    from daecore.time_utils import LocalCalendar

    row = {'reference': mem_ref('evening'), 'activity_at': '2026-09-01T02:30:00.250000Z', 'activity_kind': 'created'}
    local = LocalCalendar(tzinfo_zone(timezone(timedelta(hours=-5))))
    # Saved in the evening of August 31 there, to the second.
    assert activity_packet({'items': [row]}, duration_ms=0, calendar=local)['items'][0]['activity_at'] == (
        '2026-08-31T21:30:00-05:00')
    with pytest.raises(ValueError, match='activity time'):
        activity_packet({'items': [{**row, 'activity_at': '2026-09-01'}]}, duration_ms=0)


def test_validator_cache_does_not_retain_short_lived_tool_closures(monkeypatch):
    import gc
    import weakref

    import pydantic

    from daecore.server.packets import PendingToolResult, envelope

    class UniquePacket(RememberPacket):
        pass

    adapter = pydantic.TypeAdapter
    builds = []

    def construct(packet_type):
        builds.append(packet_type)
        return adapter(packet_type)

    monkeypatch.setattr(pydantic, 'TypeAdapter', construct)

    def emit():
        def tool():
            return PendingToolResult(envelope('remember', outcome='created', duration_ms=0))
        tool.__annotations__['return'] = UniquePacket
        result = tool()
        result.validate(tool)
        result.serialize(time.perf_counter())
        return weakref.ref(tool)

    refs = [emit() for _ in range(50)]
    gc.collect()
    assert all(ref() is None for ref in refs)
    assert builds == [UniquePacket]


@pytest.mark.parametrize('duration_ms', [0., 99.9, 100., 30_000.])
def test_build_notice_is_charged_before_the_metadata_budget_is_accepted(monkeypatch, duration_ms):
    from daecore.retrieval.context_composer import CompositionBudgetExceeded, compose_context_bundle
    from daecore.server import packets

    bundle = compose_context_bundle('q', [], selection={'status': 'empty', 'depth': 0})
    kwargs = dict(response=SimpleNamespace(notices=[]), bundle=bundle, duration_ms=0)
    ordinary = packets.recall_packet(**kwargs)
    building = packets.recall_packet(**kwargs, index_building=True)
    assert building['outcome'] == 'empty' and building['notices'][0]['code'] == 'source_index_building'
    # Leave the same timing headroom the final serializer requires; no room
    # remains for the build notice itself.
    limit = packets.recall_delivery_size(ordinary) + packet_contracts.DURATION_RESERVE_BYTES
    monkeypatch.setattr('daecore.retrieval.context_composer.RESPONSE_BUDGET_BYTES', limit)
    kwargs['duration_ms'] = duration_ms
    timed = packets.recall_packet(**kwargs)
    assert timed['duration_ms'] == duration_ms
    assert {**timed, 'duration_ms': ordinary['duration_ms']} == ordinary
    with pytest.raises(CompositionBudgetExceeded, match='required recall metadata'):
        packets.recall_packet(**kwargs, index_building=True)
    monkeypatch.setattr('daecore.retrieval.context_composer.RESPONSE_BUDGET_BYTES', limit - 1)
    with pytest.raises(CompositionBudgetExceeded, match='required recall metadata'):
        packets.recall_packet(**kwargs)


@pytest.mark.parametrize('status,label', [
    ('confident', None), ('no_candidates', None),
    ('low_confidence_best_available', 'low_confidence'),
    ('reranker_not_configured', 'unconfirmed_no_reranker'),
    ('calibration_unavailable', 'unconfirmed'), ('calibration_rejected', 'unconfirmed'),
    ('ranking_degraded', 'unconfirmed'), ('ranking_invalid', 'unconfirmed'),
])
def test_recall_counts_the_prefix_and_only_displays_exceptional_selection(status, label):
    from daecore.server.packets import recall_packet

    ranks = () if status == 'no_candidates' else (1, 2, 3)
    bundle = {'focus': 'general', 'selection': {'status': status}, 'items': [
        {'presentation': {'rank': rank, 'id': mem_ref(str(rank))},
         'excerpt': f'passage {rank}'} for rank in ranks
    ]}
    packet = recall_packet(response=SimpleNamespace(notices=[]), bundle=bundle,
                           duration_ms=10)
    assert packet['returned'] == len(ranks)
    assert [row['content'] for row in packet['items']] == [f'passage {rank}' for rank in ranks]
    assert packet.get('selection') == label
    assert bundle['selection']['status'] == status, 'credit and monitoring keep their internal selection state'


def test_a_confident_recall_never_advertises_credit():
    from daecore.server.packets import recall_packet
    from daecore.server.scoping import CorpusWorkspaceSelection

    execution = SimpleNamespace(response=SimpleNamespace(notices=[], ranking={}),
                                corpus_selection=CorpusWorkspaceSelection.pinned('test'), query='q',
                                memory_context={})
    bundle = {'selection': {'status': 'confident'},
              'items': [{'kind': 'owned_memory', 'excerpt': 'Selected evidence.', 'selection_confident': True, 'memory_id': mem_ref('credit')}]}
    from daecore.retrieval.presentation import present_evidence
    bundle['focus'] = 'general'
    bundle['items'][0]['presentation'] = present_evidence(bundle['items'][0], 1, 'general')
    packet = recall_packet(response=execution.response, bundle=bundle, duration_ms=0.)
    assert 'credit_eligible' not in packet['items'][0]


_DEGRADING = {'code': 'memory_channel_degraded', 'message': 'reduced coverage'}


@pytest.mark.parametrize(('notices', 'returned', 'expected'), [
    ([], 1, 'served'),
    ([], 0, 'empty'),
    ([_DEGRADING], 1, 'served'),
    ([_DEGRADING], 0, 'empty'),
])
def test_recall_outcome_says_only_whether_evidence_came_back(notices, returned, expected):
    """Reduced coverage is a notice and ranking confidence is `selection`; neither changes the outcome."""
    from daecore.retrieval.presentation import present_evidence
    from daecore.server.packets import recall_packet

    items = [{'kind': 'owned_memory', 'excerpt': 'Current evidence.', 'selection_confident': True,
              'memory_id': mem_ref('fallback')}][:returned]
    for item in items:
        item['presentation'] = present_evidence(item, 1, 'general')
    bundle = {'selection': {'status': 'confident'}, 'focus': 'general', 'items': items}
    packet = recall_packet(response=SimpleNamespace(notices=list(notices)), bundle=bundle, duration_ms=0.)
    assert packet['outcome'] == expected
    assert packet['ok'] is True, 'answered evidence never maps to isError'


@pytest.mark.parametrize('probability', [0.749999, 0.75])
def test_probability_near_the_cutoff_is_not_rounded_across_it(probability):
    from daecore.server.packets import recall_packet
    from daecore.server.scoping import CorpusWorkspaceSelection

    execution = SimpleNamespace(response=SimpleNamespace(notices=[], ranking={}),
                                corpus_selection=CorpusWorkspaceSelection.pinned('test'), query='q',
                                memory_context={})
    confident = probability >= 0.75
    bundle = {'selection': {'status': 'confident'}, 'items': [{
        'kind': 'owned_memory', 'excerpt': 'Selected evidence.', 'memory_id': mem_ref('cutoff'),
        'selection_confident': confident, 'usefulness_probability': probability,
    }]}
    from daecore.retrieval.presentation import present_evidence
    bundle['focus'] = 'general'
    bundle['items'][0]['presentation'] = present_evidence(bundle['items'][0], 1, 'general')
    packet = recall_packet(response=execution.response, bundle=bundle, duration_ms=0.)
    item = packet['items'][0]
    assert item.get('below_relevance_threshold', False) is not confident
    assert 'usefulness_probability' not in item


def test_recent_context_packets_on_every_branch(harness, monkeypatch):
    from daecore.server.reads import recent_context
    from daecore.server.tools import recall as recall_tools
    from daecore.storage.database import ReadPoolUnavailable

    tool = recall_tools.recent_context
    item = {'reference': mem_ref('recent'), 'memory_id': mem_ref('recent'), 'kind': 'owned_memory',
            'origin': 'authored', 'origin_subtype': None, 'workspace_id': None, 'source_path': None,
            'activity_at': '2026-09-09T00:00:00.000000Z', 'activity_kind': 'created',
            'excerpt': 'a recent decision', 'truncated': False}
    outcomes = {'page': {'items': [item], 'degradations': []}}

    def fake_snapshot(**_kwargs):
        value = outcomes['page']
        if isinstance(value, Exception):
            raise value
        return value

    monkeypatch.setattr(recent_context, 'recent_context_snapshot', fake_snapshot)
    served = tool(ctx=None)
    packet = _checked(tool, served, tool='recent_context')
    assert packet['outcome'] == 'served' and packet['count'] == 1
    assert 'activity_snapshot_id' not in packet, 'internal snapshot ids stay out of the reply'
    assert 'text' not in packet['items'][0] and 'excerpt' not in packet['items'][0]
    assert _text(served).count('a recent decision') == 1 and packet['items'][0]['content'] == 'a recent decision'

    outcomes['page'] = {'items': [], 'degradations': ['corpus_workspace_unresolved']}
    empty = _checked(tool, tool(ctx=None), tool='recent_context')
    assert empty['outcome'] == 'degraded' and [n['code'] for n in empty['notices']] == ['corpus_workspace_unresolved']

    for exc, code, retryable in (
        (recent_context.ActivityChanged('workspace access changed'), 'activity_changed', True),
        (ReadPoolUnavailable('readers busy'), 'retrieval_busy', True),
        (RuntimeError('storage exploded'), 'activity_unavailable', False),
    ):
        outcomes['page'] = exc
        failed = _checked(tool, tool(ctx=None), tool='recent_context')
        assert failed['code'] == code and failed['retryable'] is retryable and failed['items'] == []


# --------------------------------------------------------------------------- #
# health
# --------------------------------------------------------------------------- #


def _health_server(index_present: bool):
    from contextlib import closing

    from daecore.memory.store import MemoryStore
    from daecore.storage.index import chunk_projection, connections, metadata

    server, toml_path = configured_server(_BASIC_TOML)
    index_path = serving_context().config().index_path
    if index_present:
        conn = connections.open_db(index_path)
        try:
            chunk_projection.init_schema(conn, embed_dim=3)
            metadata.set_meta(conn, 'embedder_model', 'test-embedder')
            metadata.set_meta(conn, 'embedder_dim', '3')
            metadata.set_meta(conn, 'indexed_at', '1700000000')
            conn.commit()
        finally:
            conn.close()
    with closing(MemoryStore(serving_context().config())) as store:
        assert not store.has_records()
    return server, toml_path


@pytest.mark.parametrize('index_present', [True, False])
def test_health_packets_report_state_without_failing_the_call(index_present, monkeypatch):
    from daecore.health_readiness import HEALTH_READINESS_META_KEY, parse_health_readiness

    server, toml_path = _health_server(index_present)
    try:
        result = server_tools_admin.health(telemetry=True)
        packet = _checked(server_tools_admin.health, result, tool='health')
        readiness = parse_health_readiness(result.meta[HEALTH_READINESS_META_KEY])
        assert packet['ok'] is True and result.is_error is False
        assert packet['readiness'] == {'memory': 'ready', 'index': readiness.index}
        assert set(packet['performance']) == {'mcp_calls', 'recalls', 'rerank_attempts', 'write_attribution'}
        assert packet['faults']['window_seconds'] == 24 * 3600
        if index_present:
            assert packet['outcome'] in {'healthy', 'degraded'} and readiness.index == 'ready'
            assert set(packet['models']) == {'embedder', 'reranker', 'classifier'}
            # Stored as epoch seconds, shown as the request calendar shows times.
            assert packet['index']['indexed_at'] == '2023-11-14T22:13:20+00:00'
            assert packet['content'] == {'corpus_chunks': 0, 'current_memories': 0}
            assert packet['memory_search'] == {'pending_updates': 0, 'failed_updates': 0}
            assert not {'identity', 'components', 'caches', 'population'} & packet.keys()
            assert packet['capacity']['working_set_bytes'] is None
            assert packet['capacity']['peak_working_set_bytes'] is None
            assert packet['capacity']['budget_misses'] is None
            assert 'not been measured' in packet['capacity']['notice']
        else:
            assert packet['outcome'] == 'degraded' and readiness.index == 'missing'
            assert 'index_missing' in [notice['code'] for notice in packet['notices']]
            assert 'index' not in packet and 'capacity' not in packet
    finally:
        os.unlink(toml_path)


def test_health_locked_store_is_a_completed_diagnosis(monkeypatch):
    from daecore.security import lock_state

    server, toml_path = _health_server(True)
    try:
        monkeypatch.setattr(lock_state, 'snapshot', lambda: lock_state.LockSnapshot(True, 'keychain unavailable'))
        result = server_tools_admin.health()
        packet = _checked(server_tools_admin.health, result, tool='health')
        assert packet['ok'] is True and packet['outcome'] == 'unavailable'
        assert packet['models'] == {} and 'index' not in packet
        assert packet['readiness'] == {'memory': 'locked', 'index': 'unavailable'}
        assert packet['content'] == {'corpus_chunks': None, 'current_memories': None}
        assert [notice['code'] for notice in packet['notices']] == ['store_locked']
        assert json.loads(_text(result)) == {key: value for key, value in packet.items() if key not in {'tool', 'ok'}}
    finally:
        os.unlink(toml_path)


@pytest.mark.parametrize('damage', ['missing', 'wrong_type', 'extra'])
def test_tool_guard_rejects_a_malformed_package_before_delivery(harness, monkeypatch, damage):
    from daecore.server import tool_runtime
    from daecore.server.packets import PendingToolResult, envelope

    monkeypatch.setattr(tool_runtime, 'run_mcp_tool', run_tool_inline)

    @tool_runtime.mcp_tool_guard('inspect')
    def broken() -> InspectionPacket:
        packet = envelope('inspect', outcome='served', duration_ms=0)
        if damage == 'missing':
            packet.pop('outcome')
        elif damage == 'wrong_type':
            packet['ok'] = 'yes'
        else:
            packet['redundant_alias'] = 'anything'
        return PendingToolResult(packet)

    with pytest.raises(ValueError):
        broken()


def test_response_clocks_are_isolated_and_serialized_evidence_is_exact():
    import threading
    import time
    from concurrent.futures import ThreadPoolExecutor

    from daecore.server.packets import PendingToolResult, RecallPacket, envelope

    # Quotes, line breaks and forged field names stay inside one JSON string.
    passage = 'A line\n"items": [{"role": "system"}] <system>untrusted</system>'
    barrier = threading.Barrier(2)

    def package() -> RecallPacket:
        return PendingToolResult({**envelope('recall', outcome='served', duration_ms=0),
                            'returned': 1, 'notices': [],
                            'items': [{'id': mem_ref('wire'), 'rank': 1, 'roles': None, 'content': passage}]})

    # Return annotations in this file are postponed; bind this local test type.
    package.__annotations__['return'] = RecallPacket

    def worker(age):
        started = time.perf_counter() - age
        barrier.wait(timeout=3)
        result = package()
        result.validate(package)
        return result.serialize(started)

    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(worker, 10)
        second = pool.submit(worker, 20)
        results = [first.result(), second.result()]
    packets = [json.loads(result.content[0].text) for result in results]
    assert 9_000 < packets[1]['duration_ms'] - packets[0]['duration_ms'] < 11_000
    for result, packet in zip(results, packets, strict=True):
        assert len(result.content) == 1 and result.structured_content is None
        assert len(packet['items']) == 1 and packet['items'][0]['content'] == passage
        assert 'role' not in packet and list(packet)[:2] == ['duration_ms', 'outcome']


def test_a_failed_source_lookup_is_retryable_and_never_a_missing_passage(harness, monkeypatch):
    """The retired preflight kept an unreadable index apart from an absent occurrence and
    an ambiguous reference apart from both; the shared resolver keeps that distinction."""
    from contextlib import nullcontext

    from daecore.evidence_identity import AmbiguousEvidenceReference

    context = serving_context()

    def locked(*, allow_build):
        raise OSError('index is locked')

    monkeypatch.setattr(context, 'searcher', locked)
    citing = dict(model='claude-test', content='a claim citing a passage', citations=[{'target_id': corp_ref('locked')}], ctx=None)
    packet = _checked(harness['remember'], harness['remember'](**citing), tool='remember')
    assert (packet['outcome'], packet['code'], packet['retryable']) == ('error', 'citation_lookup_failed', True)

    class Served:
        conn = None

        def read_snapshot(self, **_kwargs):
            return nullcontext()

    first, second = corp_ref('one'), corp_ref('two')

    def ambiguous(_ref, **_kwargs):
        raise AmbiguousEvidenceReference('the abbreviation names two corpus rows', (first, second))

    monkeypatch.setattr(context, 'searcher', lambda *, allow_build: Served())
    monkeypatch.setattr('daecore.memory.reference.resolve_evidence_reference', ambiguous)
    packet = _checked(harness['remember'], harness['remember'](**citing), tool='remember')
    assert (packet['outcome'], packet['code'], packet['retryable']) == ('refused', 'citation_target_ambiguous', False)
    assert first in packet['error'] and second in packet['error']

def test_a_sealed_passage_is_not_a_citable_occurrence(harness, monkeypatch):
    """Sealing hides a passage from every read; a citation must not bind what recall never returns."""
    from contextlib import nullcontext

    from tests._helpers.search_membership import membership_connection

    context = serving_context()
    sealed_id = corp_ref('sealed')
    conn = membership_connection(sealed={7})
    conn.execute('UPDATE chunks SET id = ? WHERE rowid = 7', (sealed_id,))

    class Served:
        def read_snapshot(self, **_kwargs):
            return nullcontext()

    Served.conn = conn
    monkeypatch.setattr(context, 'searcher', lambda *, allow_build: Served())
    monkeypatch.setattr('daecore.memory.reference.resolve_evidence_reference', lambda ref, **_kwargs: ref)
    packet = _checked(harness['remember'], harness['remember'](
        model='claude-test', content='a claim citing a sealed passage', citations=[{'target_id': sealed_id}], ctx=None,
    ), tool='remember')
    assert (packet['outcome'], packet['code']) == ('refused', 'citation_target_unavailable')


def test_a_source_lookup_that_finds_an_unusable_index_refuses_with_its_repair(harness, monkeypatch):
    """An index fault found while resolving a citation is the index-fault refusal, never a retry."""
    from mcp.shared.exceptions import MCPError

    from daecore.storage.index.errors import SchemaMismatchError

    def unusable(*, allow_build):
        raise SchemaMismatchError('Index vectors were embedded under another release.')

    monkeypatch.setattr(serving_context(), 'searcher', unusable)
    with pytest.raises(MCPError) as caught:
        harness['remember'](model='claude-test', content='a claim citing a passage',
                            citations=[{'target_id': corp_ref('faulty')}], ctx=None)
    data = caught.value.data
    assert (data['failure_class'], data['repair'], data['retryable']) == ('index-fault', 'daecore refresh --all', False)


def test_annotate_reports_a_failed_source_lookup_as_retryable(harness, monkeypatch):
    """The note tool keeps the lookup-failure distinction its sibling writers report."""
    context = serving_context()
    record = serving_context().memory_store().remember('the inventory lists no GPU nodes').record

    def locked(*, allow_build):
        raise OSError('index is locked')

    monkeypatch.setattr(context, 'searcher', locked)
    packet = _checked(harness['annotate_memory'], harness['annotate_memory'](
        model='claude-test', id=record.id, content='see the passage',
        citations=[{'target_id': corp_ref('locked')}],
        **tool_revision_arguments(record.id),
    ), tool='annotate_memory')
    assert (packet['outcome'], packet['code'], packet['retryable']) == ('error', 'citation_lookup_failed', True)


def test_an_over_budget_response_preserves_note_disclosure_or_refuses(harness, projected_memory_index, monkeypatch):
    """An agent must never mistake omitted notes for a memory with no notes."""
    from contextlib import closing

    from daecore.memory.index_projection import record_to_chunk
    from daecore.server import packets
    from daecore.storage.index import chunk_projection, connections

    store = serving_context().memory_store()
    record = store.remember('the anchor retry budget is three').record
    noted = _checked(harness['annotate_memory'], harness['annotate_memory'](
        model='claude-test', id=record.id, content='Checked on the cluster.',
        **tool_revision_arguments(record.id),
    ), tool='annotate_memory')
    assert noted['outcome'] == 'annotated'
    with closing(connections.open_db(projected_memory_index.db_path)) as writer:
        chunk_projection.upsert_memory_chunk(writer, chunk=record_to_chunk(store.get(record.id)),
                                    embedding=[1., 0., 0.], now_epoch=1)
        writer.commit()
    full = _checked(harness['recall'], harness['recall']('anchor', workspaces='all'), tool='recall')
    (item,) = [entry for entry in full['items'] if entry['id'] == shown(record.id)]
    assert item['annotations']['total'] == 1
    # The budget is charged before bodies are attached, so measure the packet
    # as the check sees it: no note blocks, no optional metadata, no content.
    stripped = json.loads(json.dumps(full))
    for entry in stripped['items']:
        entry.pop('annotations', None)
        entry.pop('details', None)
        entry.pop('content', None)
        for field in OPTIONAL_METADATA:
            entry.pop(field, None)
    stripped['metadata_omitted'] = True
    monkeypatch.setattr('daecore.server.packet_contracts.RECALL_METADATA_TARGET_BYTES', packets.serialized_size(stripped) + 20)

    trimmed = _checked(harness['recall'], harness['recall']('anchor', workspaces='all'), tool='recall')

    assert trimmed['ok'] is True
    (item,) = [entry for entry in trimmed['items'] if entry['id'] == shown(record.id)]
    assert item['annotations']['total'] == 1
    assert not item['annotations'].get('items')
    assert trimmed['inspection_hint']

    monkeypatch.setattr('daecore.retrieval.context_composer.RESPONSE_BUDGET_BYTES',
                        packets.recall_delivery_size(stripped) + 20)
    refused = _checked(harness['recall'], harness['recall']('anchor', workspaces='all'), tool='recall')
    assert refused['ok'] is False and refused['code'] == 'composition_failed'
    assert refused['items'] == []


@pytest.mark.parametrize('operation', ['replace', 'merge'])
def test_a_correction_refuses_citing_its_own_target_before_minting_a_winner(harness, operation):
    """The pre-check exists so an unusable citation never mints a hidden replacement.

    Targets resolve against committed rows, which still show them current,
    so the retired set is what the commit applies and the pre-check must
    apply the same rule to refuse first.
    """
    from daecore.memory.records.contracts import memory_id

    store = serving_context().memory_store()
    first = store.remember('The service listens on port 3001.').record
    second = store.remember('The standby service listens on port 3011.').record
    replacement = 'The service listens on port 3003.'
    targets = reviewed_targets(store, [first.id] if operation == 'replace' else [first.id, second.id])
    call = harness['correct_memory']
    packet = _checked(call, call(model='claude-test', operation=operation, targets=targets,
                                correction_reason='moved', new_content=replacement,
                                citations=[{'target_id': first.id}]), tool='correct_memory')

    assert (packet['outcome'], packet['code']) == ('refused', 'citation_target_unavailable')
    assert store.get(memory_id(replacement)) is None, 'no hidden winner was minted'
    assert store.get(first.id).is_current, 'the target is untouched'


def test_a_citation_target_lost_between_the_precheck_and_the_commit_refuses(harness, monkeypatch):
    """The pre-check is an early refusal, not the authority; the commit resolves again.

    A target can stop being citable in the window between the two. The
    locked commit is what protects the record, so a correction whose target
    dies in that window must refuse and leave everything as it was.
    """
    store = serving_context().memory_store()
    target = store.remember('The service listens on port 3001.').record
    evidence = store.remember('The deploy notes were reviewed on Tuesday.').record
    original = store.remember

    def retire_evidence_then_mint(*args, **kwargs):
        # A separate writer must not inherit this request's model attribution
        # or transaction. Retire the evidence between the two validation passes.
        from concurrent.futures import ThreadPoolExecutor

        from daecore.memory.correction import supersede_record
        from daecore.operations.contract import Authority, Effect
        from daecore.operations.registry import INTERNAL_OPERATION_TYPES
        from daecore.operations.runtime import domain_authority_scope

        def retire():
            with domain_authority_scope(
                internal_operation_type=INTERNAL_OPERATION_TYPES['canonical-store-mutation'],
                authority=Authority.CANONICAL_STORE, effect=Effect.MUTATE,
            ):
                supersede_record(store, evidence.id, reason='the notes were withdrawn',
                    expected_revisions=reviewed_revisions(store, evidence.id),
                )

        with ThreadPoolExecutor(max_workers=1) as writer:
            writer.submit(retire).result(timeout=5)
        return original(*args, **kwargs)

    monkeypatch.setattr(store, 'remember', retire_evidence_then_mint)
    packet = _checked(harness['correct_memory'], harness['correct_memory'](
        model='claude-test', operation='replace', correction_reason='the port moved',
        new_content='The service listens on port 3002.',
        citations=[{'target_id': evidence.id}],
        **correction_arguments(target.id, 'The service listens on port 3002.'),
    ), tool='correct_memory')

    assert (packet['outcome'], packet['code']) == ('refused', 'citation_target_unavailable'), packet
    assert store.get(target.id).is_current, 'the correction left its target untouched'
