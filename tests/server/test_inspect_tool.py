from __future__ import annotations

import time
from types import SimpleNamespace

import pytest

from daecore.server.refusals import next_step
from tests._helpers.evidence_ids import mem_ref, shown
from tests._helpers.recall_packet import with_recording_date
from tests._helpers.replies import rendered, shown_packet
from tests.server.test_recall_support import served as served


@pytest.mark.usefixtures('canonical_store_authority')
def test_unreadable_event_history_returns_a_safe_operator_error(served):
    tools, _base, store = served
    record = store.remember('A record whose history cannot be read.').record
    conn = store.database._connection()
    conn.execute("UPDATE events SET payload='{}' WHERE record_id=?", (record.id,))
    conn.commit()

    reply = rendered(tools['inspect'](id=record.id))

    assert reply['outcome'] == 'error'
    assert reply['error'] == {
        'code': 'memory_store_integrity', 'message': 'Stored memory history could not be read.',
        'retryable': False, 'action': next_step('memory_store_integrity').action, 'action_by': 'operator',
    }
    assert set(reply) == {'outcome', 'duration_ms', 'error'}


def test_inspect_reports_its_read_count_for_the_audit(monkeypatch) -> None:
    from daecore.server.reads import execution as read_execution
    from daecore.server.tools import inspect as inspect_tools

    identity = mem_ref('inspection audit')
    events = []
    ctx = SimpleNamespace(session=SimpleNamespace(
        client_params=SimpleNamespace(client_info=SimpleNamespace(name='Codex')),
        _connection=SimpleNamespace(protocol_version='2025-06-18', state={}),
    ))
    monkeypatch.setattr(
        read_execution,
        'execute_inspection',
        lambda _request, **_options: SimpleNamespace(
            response=SimpleNamespace(inspection={'id': identity, 'kind': 'evidence_inspection',
                                                 'lane': 'owned_memory',
                                                 'record': with_recording_date({'id': identity, 'content': 'A memory.'})}),
        ),
    )
    monkeypatch.setattr(
        'daecore.observability.event_log.append_mcp_event',
        lambda *args, **kwargs: events.append((args, kwargs)),
    )

    pending = inspect_tools.inspect.__wrapped__(identity, ctx=ctx)
    result = pending.serialize(time.perf_counter())

    packet = shown_packet(result)
    # The served record carries its own id; the envelope does not repeat it.
    assert packet['ok'] is True and 'requested_id' not in packet and 'id' not in packet
    assert packet['inspection'] == {'kind': 'evidence_inspection', 'lane': 'owned_memory',
                                    'record': with_recording_date({'id': shown(identity), 'content': 'A memory.'})}
    assert len(result.content) == 1 and result.structured_content is None
    # The request middleware writes the call's one row; the body only reports
    # what it read.
    assert pending.audit == {'records_read': 1}
    assert events == []


def test_an_inspection_that_breaks_its_own_contract_is_daecores_error(monkeypatch) -> None:
    from daecore.retrieval.contracts import RetrievalContractError
    from daecore.server.reads import execution as read_execution
    from daecore.server.tools import inspect as inspect_tools

    def broken(_request, **_options):
        raise RetrievalContractError('inspection payload lacks its record')

    monkeypatch.setattr(read_execution, 'execute_inspection', broken)
    monkeypatch.setattr('daecore.observability.event_log.append_mcp_event', lambda *_args, **_kwargs: True)

    result = inspect_tools.inspect.__wrapped__('mem_' + 'a' * 64, ctx=None).serialize(time.perf_counter())

    # A well-formed id the agent cannot improve on: the read itself failed.
    payload = shown_packet(result)
    assert (payload['outcome'], payload['code'], payload['by']) == ('error', 'inspection_invalid', 'operator')
    assert payload['action'] == next_step('inspection_invalid').action


def test_inspect_returns_a_bounded_invalid_id_result(monkeypatch) -> None:
    from daecore.server.reads import execution as read_execution
    from daecore.server.tools import inspect as inspect_tools

    monkeypatch.setattr(
        read_execution,
        'execute_inspection',
        lambda _request, **_options: (_ for _ in ()).throw(
            AssertionError('invalid input must not execute inspection'),
        ),
    )
    monkeypatch.setattr(
        'daecore.observability.event_log.append_mcp_event',
        lambda *_args, **_kwargs: True,
    )

    result = inspect_tools.inspect.__wrapped__('', ctx=None).serialize(time.perf_counter())

    payload = shown_packet(result)
    assert payload['code'] == 'invalid_id'
    assert payload['action'] == next_step('invalid_id').action
    # A failure never echoes what was asked.
    assert 'requested_id' not in payload
    assert result.is_error is True
    assert payload['outcome'] == 'refused' and payload['error']


@pytest.mark.parametrize(('arguments', 'field'), [
    ({'id': 'corp_' + 'a' * 16, 'memory_revision': 'mrv1_' + 'b' * 32}, 'memory_revision'),
    ({'id': 'doc_' + 'a' * 16, 'memory_revision': 'mrv1_' + 'b' * 32, 'links': True}, 'memory_revision'),
    ({'id': 'mem_' + 'a' * 16, 'workspaces': 'all'}, 'workspaces'),
    ({'id': 'mem_' + 'a' * 16, 'links': True, 'body': False}, 'body'),
], ids=['revision-for-a-passage', 'revision-for-a-document-link-view', 'workspaces-without-links',
        'body-for-the-link-view'])
def test_an_argument_its_view_does_not_take_is_refused_before_any_read(monkeypatch, arguments, field) -> None:
    from daecore.server.reads import execution as read_execution
    from daecore.server.reads import links as link_reads
    from daecore.server.tools import inspect as inspect_tools

    monkeypatch.setattr(read_execution, 'execute_inspection', lambda *_args, **_kwargs: pytest.fail('read'))
    monkeypatch.setattr(link_reads, 'inspect_links', lambda *_args, **_kwargs: pytest.fail('read'))
    monkeypatch.setattr('daecore.observability.event_log.append_mcp_event', lambda *_args, **_kwargs: True)
    payload = shown_packet(inspect_tools.inspect.__wrapped__(**arguments, ctx=None).serialize(time.perf_counter()))
    assert (payload['outcome'], payload['code'], payload['field']) == ('refused', 'invalid_request', field)


@pytest.mark.usefixtures('canonical_store_authority')
def test_unreadable_delivery_history_is_reported_not_shown_as_empty(served, monkeypatch):  # noqa: F811
    """The default view leaves delivery history out and reads only how many
    there were, so a failed count must say so: an unread history is unknown,
    not empty. The deliveries themselves are read only when asked for."""
    tools, _base, store = served
    memory = store.remember('A memory whose delivery history is read on inspection.').record

    empty = rendered(tools['inspect'](id=memory.id))
    assert 'notices' not in empty and 'delivered_queries' not in empty.get('more', {})

    def unreadable(*_args, **_kwargs):
        raise OSError('delivery history is unreadable')

    def without_timing(reply):
        return {key: value for key, value in reply.items() if key not in {'notices', 'duration_ms'}}

    database = type(store.database)
    monkeypatch.setattr(database, 'query_occurrences_for_record', unreadable)
    unaffected = rendered(tools['inspect'](id=memory.id))
    assert 'notices' not in unaffected and without_timing(unaffected) == without_timing(empty)
    included = rendered(tools['inspect'](id=memory.id, include=['delivered_queries']))
    assert included['delivered_queries']['unavailable'] is True
    assert [notice['code'] for notice in included['notices']] == ['delivered_queries_unavailable']

    monkeypatch.setattr(database, 'query_occurrence_count_for_record', unreadable)
    failed = rendered(tools['inspect'](id=memory.id))
    assert [notice['code'] for notice in failed['notices']] == ['delivered_queries_unavailable']
    assert without_timing(failed) == without_timing(empty)


@pytest.mark.usefixtures('canonical_store_authority')
def test_asking_an_imported_memory_for_owned_history_says_why_it_is_absent(served, tmp_path):  # noqa: F811
    from daecore.memory.consent import consent_state
    from daecore.memory.evidence_inspection import OWNED_ONLY_NOTE
    from daecore.memory.records.coordinates import Origin
    from daecore.sync.consent import grant_install_sources
    from tests._helpers.memory_state import set_exact_record_state
    from tests._helpers.records import make_record

    tools, _base, store = served
    path = tmp_path / 'native'
    path.mkdir()
    grant_install_sources([SimpleNamespace(kind='codex', consent_key='imported:codex', workspace_id=None,
                                          path=path, files=(), segment_key='')])
    record = make_record('An imported observation.', origin=Origin.IMPORTED, origin_subtype='codex',
                         metadata={'_daecore_source_id': consent_state()['imported:codex']['source_id']})
    set_exact_record_state(store, [record])

    asked = rendered(tools['inspect'](id=record.id, include=['lifecycle_details', 'events']))

    assert asked['outcome'] == 'served' and 'lifecycle_details' not in asked and 'events' in asked
    assert asked['notices'] == [{'code': 'sections_not_applicable', 'message': OWNED_ONLY_NOTE}]
    # Only a request for such a section gets the notice.
    assert 'notices' not in rendered(tools['inspect'](id=record.id, include=['events']))
    owned = store.remember('An owned memory with no corrections.').record
    assert 'notices' not in rendered(tools['inspect'](id=owned.id, include=['lineage', 'lifecycle_details']))


@pytest.mark.usefixtures('canonical_store_authority')
def test_a_delivered_memory_offers_its_delivery_history_from_the_count_alone(served):  # noqa: F811
    from daecore.time_utils import format_time, utc_now

    tools, _base, store = served
    memory = store.remember('A memory one recall reply delivered.').record
    at = utc_now()
    store.record_return(
        response_id='resp_delivered', now=at,
        occurrence={'schema_version': 1, 'occurrence_id': 'occ_delivered', 'created_at': format_time(at)},
        links=[{'memory_id': memory.id, 'revision_identity': memory.correction_revision_identity,
                'incarnation_id': memory.incarnation_id, 'kind': 'owned_memory', 'final_rank': 1,
                'score_kind': 'hybrid_fused', 'lifecycle_credit': True}],
    )
    assert 'delivered_queries' in rendered(tools['inspect'](id=memory.id))['more']
    history = rendered(tools['inspect'](id=memory.id, include=['delivered_queries']))['delivered_queries']
    assert (history['total'], len(history['rows'])) == (1, 1)


@pytest.mark.usefixtures('canonical_store_authority')
@pytest.mark.parametrize('access', ['disabled', 'unregistered', 'unreadable'])
def test_workspace_access_applies_to_both_id_forms_and_recovers(served, access):  # noqa: F811 - imported pytest fixture
    from contextlib import closing
    from dataclasses import replace

    from daecore.evidence_identity import abbreviate
    from daecore.storage.index import chunk_projection, connections
    from daecore.workspace.registry import load_registry, registry_path, save_registry
    from tests._helpers.chunks import make_chunk, project_chunks

    tools, base, store = served
    content = 'An indexed source passage must obey current workspace access.'
    memory = store.remember('Owned memory stays inspectable without the workspace registry.').record
    with closing(connections.open_db(base)) as conn:
        chunk, = project_chunks([make_chunk(content, source_path='docs/item.md')])
        rowid = chunk_projection.insert_chunk(conn, chunk=chunk, embedding=[.25] * 3, now_epoch=0)
        reference = conn.execute('SELECT id FROM chunks WHERE rowid=?', (rowid,)).fetchone()[0]
        conn.commit()

    def inspect(value):
        return shown_packet(tools['inspect'](id=value))

    forms = reference, abbreviate(reference)
    for value in forms:
        assert inspect(value)['ok']
    path = registry_path()
    original = path.read_bytes()
    registry = load_registry()
    if access == 'unreadable':
        path.write_text('not valid TOML [', encoding='utf-8')
    else:
        entries = () if access == 'unregistered' else tuple(
            replace(entry, disabled=True) for entry in registry.workspaces
        )
        save_registry(replace(registry, workspaces=entries))
    for value in forms:
        packet = inspect(value)
        assert packet['ok'] is False and content not in repr(packet)
        # An unreadable registry is the operator's to repair; access that excludes the passage hides it.
        assert packet['code'] == ('workspace_registry_unavailable' if access == 'unreadable' else 'not_found')
        assert (packet['by'], bool(packet.get('retryable'))) == (
            'operator' if access == 'unreadable' else 'agent', False)
    for value in (memory.id, abbreviate(memory.id)):
        packet = inspect(value)
        assert packet['ok'] and packet['inspection']['record']['content'] == memory.content
    path.write_bytes(original)
    for value in forms:
        packet = inspect(value)
        assert packet['ok'] and content in repr(packet)


@pytest.mark.usefixtures('canonical_store_authority')
@pytest.mark.parametrize('links', [False, True])
def test_ambiguous_inspection_names_full_candidates_for_an_exact_retry(served, links):  # noqa: F811
    tools, _base, store = served
    # These real record identities share eight characters after the namespace.
    records = [store.remember(f'Memory prefix collision case {n}.').record for n in (28475, 32810)]
    first, second = (record.id for record in records)
    assert first[:12] == second[:12] and first != second
    scope = {'workspaces': 'all'} if links else {}
    result = tools['inspect'](id=first[:12], links=links, **scope)
    packet = shown_packet(result)
    assert result.is_error and packet['code'] == 'ambiguous_id'
    assert first in packet['error'] and second in packet['error']
    assert packet['action'] == next_step('ambiguous_id').action
    for record in records:
        reference = record.id
        result = tools['inspect'](id=reference, links=links, **scope)
        packet = shown_packet(result)
        assert not result.is_error and packet['ok']
        if links:
            assert packet['inspection']['links']['of']['id'] == shown(reference)
        else:
            assert packet['inspection']['record']['content'] == record.content
