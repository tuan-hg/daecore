"""Doctor pauses writes while real memory reads keep using the current store and index."""
from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import httpx
import pytest
from starlette.applications import Starlette

from daecore.operations.context import current_operation_context
from daecore.operations.contract import Initiator
from daecore.operations.runtime import operation_scope
from tests._helpers.records import commit_test_records, make_record
from tests._helpers.replies import internal_packet
from tests.server.test_frozen_reads import frozen_world as frozen_world


@pytest.mark.usefixtures('canonical_store_authority')
def test_live_doctor_reads_preserve_content_and_suppress_durable_read_effects(frozen_world, monkeypatch):  # noqa: F811 - pytest imports this real storage fixture
    from daecore import paths, read_posture
    from daecore.daemon.attachments import AttachmentRegistry, install_registry
    from daecore.observability.event_log import append_mcp_event
    from daecore.operations.errors import OperationRefusedError
    from daecore.retrieval.contracts import RetrievalRequest
    from daecore.server.http.builder import wrap_http_app
    from daecore.server.response_write import RESPONSE_WRITE_SCOPE_KEY, ResponseWrite
    from daecore.server.tools.inspect import inspect
    from daecore.server.tools.recall import recall
    from tests.server._auth_support import ticket_header

    world = frozen_world
    # Reuse the real encrypted store/index and resident models, not the update
    # view. Doctor has its own admission policy and never binds that facade.
    world.view.close()
    current_operation_context().release_admission_lease()
    assert read_posture.current() is None
    monkeypatch.setenv('DAECORE_PROFILE_RECALL', '1')
    registry = install_registry(AttachmentRegistry())
    registry.install_attach_token('doctor-test')
    app = wrap_http_app(Starlette())
    initial_revision = world.store.database.activity_revision()

    async def search():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='http://test') as client:
            response = await client.post('/retrieval', json=RetrievalRequest.search('cache', workspaces='all').to_payload(),
                                         headers=ticket_header(registry, 'doctor-test'))
        assert response.status_code == 200, response.text
        payload = response.json()
        assert payload['ok'], payload
        assert 'Rebuild the cache nightly.' in response.text

    with operation_scope('daecore.cli.doctor', initiator=Initiator.CLI):
        asyncio.run(search())
        write = ResponseWrite()
        ctx = SimpleNamespace(request_context=SimpleNamespace(
            request=SimpleNamespace(scope={RESPONSE_WRITE_SCOPE_KEY: write}), request_id=7))
        reply = recall(query='cache', workspaces='all', ctx=ctx)
        assert internal_packet(reply)['ok']
        assert 'Rebuild the cache nightly.' in reply.content[0].text
        write.append(json.dumps({'jsonrpc': '2.0', 'id': 7, 'result': {
            'content': [{'type': 'text', 'text': reply.content[0].text}]}}).encode())
        inspected = inspect(id=world.record.id)
        assert internal_packet(inspected)['ok']
        assert world.record.content in inspected.content[0].text
        with pytest.raises(OperationRefusedError):
            with operation_scope('daecore.mcp.remember', initiator=Initiator.MCP):
                pytest.fail('a writer entered the diagnostic window')
        assert world.store.database.activity_revision() == initial_revision
        assert not (paths.home() / 'queries.jsonl').exists()

    # A reply serialized after Doctor still carries its original no-credit decision.
    asyncio.run(write.finish())
    assert world.store.database.activity_revision() == initial_revision
    with operation_scope('daecore.mcp.remember', initiator=Initiator.MCP):
        commit_test_records(world.store.database, [make_record('Writes resume after Doctor.')])
    assert world.store.database.activity_revision() != initial_revision
    assert append_mcp_event('recall_return', 'info', outcome='unavailable', credited=0)


@pytest.mark.parametrize('deadline', [0.08, 2.0])
def test_writer_waits_for_doctor_but_never_runs_after_its_wait_expires(tmp_path, monkeypatch, deadline):
    import threading

    from daecore.operations.errors import OperationRefusedError

    monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'home'))
    waiting = threading.Event()
    finished = threading.Event()
    outcomes = []
    def writer():
        try:
            with operation_scope('daecore.cli.remember', initiator=Initiator.CLI,
                                 timeout_sec=deadline, on_wait=waiting.set):
                outcomes.append('applied')
        except OperationRefusedError as exc:
            outcomes.append(exc.refusal.code)
        finally:
            finished.set()
    with operation_scope('daecore.cli.doctor', initiator=Initiator.CLI):
        thread = threading.Thread(target=writer)
        thread.start()
        assert waiting.wait(1)
        if deadline < 1:
            assert finished.wait(1)
            assert outcomes == ['operation.admission_busy']
        else:
            assert not finished.is_set() and outcomes == []
    thread.join(3)
    assert not thread.is_alive()
    assert outcomes == (['operation.admission_busy'] if deadline < 1 else ['applied'])


def test_agent_sessions_attach_while_doctor_pauses_installation_writes(tmp_path, monkeypatch):
    """Attaching changes only the daemon's session list, which Doctor never checks."""
    from daecore.operations.errors import OperationRefusedError
    from daecore.operations.registry import HTTP_ENTRYPOINT_OPERATION_TYPES
    from daecore.relay_support.protocol import (
        ATTACH_ROUTE_ACQUIRE,
        ATTACH_ROUTE_RELEASE,
        ATTACH_ROUTE_RENEW,
    )

    monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'home'))
    with operation_scope('daecore.cli.doctor', initiator=Initiator.CLI):
        for route in (ATTACH_ROUTE_ACQUIRE, ATTACH_ROUTE_RENEW, ATTACH_ROUTE_RELEASE):
            with operation_scope(HTTP_ENTRYPOINT_OPERATION_TYPES[route], initiator=Initiator.HTTP):
                pass
        with pytest.raises(OperationRefusedError) as refused:
            with operation_scope(HTTP_ENTRYPOINT_OPERATION_TYPES['/admin/replace'], initiator=Initiator.HTTP):
                pytest.fail('a daemon replacement entered the diagnostic window')
    refusal = refused.value.refusal
    assert refusal.code == 'operation.admission_busy'
    # Nothing records which task holds the pause, so the refusal names none.
    assert refusal.blocked_by == 'another active Daecore task'
    assert refusal.retry_after_class == 'after-active-operation'


def test_late_transport_telemetry_obeys_doctor_and_offline_exclusion(tmp_path, monkeypatch):
    import threading

    from daecore.observability.event_log import append_mcp_event
    from daecore.operations.lease import acquire_operation_admission_lease

    monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'home'))
    for observation in (True, False):
        lease = acquire_operation_admission_lease(exclusive=True, observation=observation)
        assert lease is not None
        outcome = []
        try:
            thread = threading.Thread(target=lambda outcome=outcome: outcome.append(
                append_mcp_event('recall_return', 'info', outcome='unavailable', credited=0)))
            thread.start()
            thread.join(2)
            assert not thread.is_alive() and outcome == [False]
        finally:
            lease.release()
    assert append_mcp_event('recall_return', 'info', outcome='unavailable', credited=0)


@pytest.mark.usefixtures('canonical_store_authority')
@pytest.mark.parametrize('maintenance', ['reference-index', 'held-record'])
def test_cold_recall_defers_optional_maintenance_then_converges_on_reuse(frozen_world, monkeypatch, maintenance):  # noqa: F811
    from daecore.memory.canonical.record_holds import payload_sha256
    from daecore.memory.canonical.reference_index import DURABLE_REFERENCE_INDEX_REVISION
    from daecore.server import lifecycle
    from daecore.server.tools.recall import recall

    world = frozen_world
    world.view.close()
    held = make_record('Another cache memory, held for revalidation.')
    commit_test_records(world.store.database, [held])
    conn = world.store.database._connection()
    if maintenance == 'reference-index':
        conn.execute("UPDATE runtime_state SET value='5' WHERE key='durable_reference_index_revision'")
    else:
        payload = conn.execute('SELECT payload FROM records WHERE id=?', (held.id,)).fetchone()[0]
        conn.execute(
            "INSERT INTO record_holds (record_id,payload_sha256,hold_type,reason_code,"
            "runtime_identity,record_schema_version,created_at,last_checked_at) "
            "VALUES (?,?,'quarantined','prior_validator','prior-runtime',5,"
            "'2026-01-01T00:00:00Z','2026-01-01T00:00:00Z')", (held.id, payload_sha256(payload)))
    conn.commit()
    revision = world.store.database.activity_revision()
    world.store.close()
    context = lifecycle.get_context()
    monkeypatch.setattr(context, '_memory_store', None)
    current_operation_context().release_admission_lease()
    try:
        with operation_scope('daecore.cli.doctor', initiator=Initiator.CLI):
            reply = recall(query='cache', workspaces='all')
            assert internal_packet(reply)['ok']
            assert world.record.content in reply.content[0].text
            assert 'memory_store_unavailable' not in reply.content[0].text
            with operation_scope('daecore.mcp.fetch_stats', initiator=Initiator.MCP):
                store = context.memory_store(prepare=False)
                database = store.database
                assert database.activity_revision() == revision
                assert database.health_counts()['current_memories'] == 2
                if maintenance == 'reference-index':
                    assert database._connection().execute(
                        "SELECT value FROM runtime_state WHERE key='durable_reference_index_revision'").fetchone()[0] == '5'
                else:
                    assert database.get_record(held.id) is None
                    assert database.health_counts()['held_records'] == 1
        with operation_scope('daecore.mcp.remember', initiator=Initiator.MCP):
            assert context.memory_store(prepare=False) is store
            assert database.get_record(held.id).content == held.content
            assert database._connection().execute(
                "SELECT value FROM runtime_state WHERE key='durable_reference_index_revision'").fetchone()[0] == str(DURABLE_REFERENCE_INDEX_REVISION)
            assert database.health_counts()['held_records'] == 0
            commit_test_records(database, [make_record('Writing after a cold diagnostic read works.')])
            assert database.health_counts()['current_memories'] == 3
    finally:
        if context._memory_store is not None:
            context._memory_store.close()
