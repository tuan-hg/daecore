"""Frozen tools retain evidence and time without earning or persisting effects."""
from __future__ import annotations

import asyncio
import json
from contextlib import closing
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest
from mcp.shared.exceptions import MCPError

from daecore import read_posture
from daecore.operations.frozen_read import FrozenReadCapability, FrozenReadRefused
from daecore.server import frozen_reads, lifecycle
from daecore.server.frozen_reads import FrozenReads
from tests._helpers.query_log import channel_status
from tests._helpers.records import commit_test_records, make_record
from tests._helpers.replies import internal_packet, rendered
from tests._helpers.reranking import RerankerSession
from tests._server_test_helpers import _BASIC_TOML, configured_server

pytestmark = pytest.mark.usefixtures('canonical_store_authority')


@pytest.fixture
def frozen_world(monkeypatch):
    from daecore.inference import execution
    from daecore.inference.model import registry
    from daecore.inference.roles import lora_reranker
    from daecore.memory.index_projection import record_to_chunk
    from daecore.memory.projection_outbox import OutboxDrainer
    from daecore.memory.store import MemoryStore
    from daecore.operations.contract import Initiator
    from daecore.operations.runtime import operation_scope
    from daecore.server import model_residency
    from daecore.storage.index import chunk_projection, connections, model_policy
    from daecore.storage.index.generations import candidates, publication
    from tests._helpers.chunk_geometry import character_geometry, stamp_build_contract_meta
    from tests._helpers.chunks import make_chunk, project_chunks
    from tests._helpers.execution_profile import (
        stamp_active_embedding_execution,
        write_execution_profile,
    )

    at = datetime(2026, 10, 9, 10, tzinfo=UTC)
    clock = [at]
    monkeypatch.setattr(frozen_reads, 'utc_now', lambda: clock[0])
    monkeypatch.setenv('DAECORE_RERANK_MODE', 'replace')
    monkeypatch.setattr(OutboxDrainer, 'start', lambda _self: None)
    configured_server(_BASIC_TOML)
    write_execution_profile('cuda')
    serving = lifecycle.get_context()
    with closing(MemoryStore(serving.config())) as store:
        store.list_events()
    store = serving.memory_store(prepare=False)
    record = make_record('Keep the cache coherent nightly.', created_at=at - timedelta(days=1))
    commit_test_records(store.database, [record])
    # Published as a build publishes it: one generation its pointer names.
    with operation_scope('daecore.cli.refresh', initiator=Initiator.INTERNAL):
        target = candidates.begin_generation(serving.config().index_path)
        with closing(connections.open_db(target)) as connection:
            chunk_projection.init_schema(connection, embed_dim=3)
            stamp_build_contract_meta(connection, character_geometry())
            stamp_active_embedding_execution(connection)
            chunk_projection.upsert_memory_chunk(connection, chunk=record_to_chunk(record),
                                                 embedding=[1., 0., 0.], now_epoch=0)
            (chunk,) = project_chunks([make_chunk('Rebuild the cache nightly.', source_path='docs/lessons.md')])
            rowid = chunk_projection.insert_chunk(connection, chunk=chunk, embedding=[1., 0., 0.], now_epoch=0)
            chunk_id = connection.execute("SELECT id FROM chunks WHERE rowid=?", (rowid,)).fetchone()[0]
            connection.commit()
        publication.commit_generation(serving.config().index_path, target)
    monkeypatch.setattr(model_policy, 'infer_embed_dim', lambda _model: 3)
    class QueryModel:
        def __init__(self):
            self.calls = []
            self.budgets = []

        def embed(self, texts, **_kwargs):
            batch = list(texts)
            self.calls.append(batch)
            budget = execution.request_budget()
            self.budgets.append(budget.deadline if budget is not None else None)
            with execution.MODEL_SCHEDULER.hold(provider='CPUExecutionProvider', operation='query embedding'):
                return [[1., 0., 0.] for _text in batch]

        def close(self):
            pass

    class Reranker(RerankerSession):
        failure = None
        model_manifest_sha256 = 'a' * 64
        serving_realization_sha256 = 'b' * 64
        ranking_contract_sha256 = 'c' * 64

        def __init__(self):
            self.calls = []

        def query_window(self, _query):
            return None  # No registered query envelope to count against.

        def rerank(self, query, passages, **_kwargs):
            texts = list(passages)
            self.calls.append((query, texts))
            with execution.MODEL_SCHEDULER.hold(provider='CUDAExecutionProvider', operation='reranking'):
                if self.failure is not None:
                    raise self.failure
                return [2.0 for _text in texts]

    model, reranker = QueryModel(), Reranker()
    monkeypatch.setattr(registry, 'register_embed_model', lambda *_a, **_kw: None)
    monkeypatch.setattr(model_residency, 'make_embedder', lambda **_kw: model)
    monkeypatch.setattr(lora_reranker, 'make_reranker', lambda **_kw: reranker)
    serving.embed('prime the resident model')
    searcher = serving.searcher(allow_build=False)
    assert searcher.reranker.warm()
    from daecore.retrieval import prefix_selection

    calibration_reader = prefix_selection.registered_calibration
    monkeypatch.setattr(prefix_selection, 'registered_calibration', lambda binding: (
        prefix_selection.Calibration(binding=binding, data_sha256='d' * 64, coefficients=(20., -10.))
        if binding is not None else None))
    model.calls.clear()
    reranker.calls.clear()

    monkeypatch.setattr(model_residency, 'make_embedder',
                        lambda **_kw: pytest.fail('frozen reads constructed a model'))
    monkeypatch.setattr(lora_reranker, 'make_reranker',
                        lambda **_kw: pytest.fail('frozen reads constructed a reranker'))
    from daecore.memory import citation_upkeep

    health_reads = []
    count_support = citation_upkeep.citation_backlog

    def observed(store_conn, index_conn, **kwargs):
        health_reads.append(index_conn)
        return count_support(store_conn, index_conn, **kwargs)

    monkeypatch.setattr(citation_upkeep, 'citation_backlog', observed)
    capability = FrozenReadCapability('update-test', 'a' * 64, at, at + timedelta(hours=1), 20)
    with FrozenReads.open(serving, capability) as view:
        yield SimpleNamespace(view=view, serving=serving, store=store, searcher=searcher, record=record,
                              chunk_id=chunk_id, health_reads=health_reads, at=at, clock=clock, capability=capability,
                              model=model, reranker=reranker, calibration_reader=calibration_reader)


def arguments(world, case):
    return {
        'recall': {'query': 'cache', 'workspaces': 'all'},
        'browse': {'query': {'where': {'id_prefix': ['mem_']},
                             'include': ['record_facts', 'full_text']}},
        # Exact words read the pinned index as well as the memory snapshot.
        'browse_words': {'query': {'where': {'contains': 'cache'}, 'order': 'oldest_first'}, 'workspaces': 'all'},
        'inspect': {'id': world.record.id, 'include': ['events', 'delivered_queries']},
        'health': {},
    }[case]


def _tool(case):
    return 'browse' if case == 'browse_words' else case


@pytest.mark.parametrize('late_stage', ['serialization', 'final_proof', 'health'])
def test_completed_frozen_reads_include_the_final_worker_steps_in_the_deadline(frozen_world, monkeypatch, late_stage):
    import os
    import time

    from daecore.relay_support import protocol
    from daecore.server import tool_audit, tool_runtime
    from daecore.server.packets import PendingToolResult
    from daecore.server.tool_codes import MCP_TOOL_TIMEOUT_ERROR_CODE

    world = frozen_world
    offset = [0.0]
    late = [True]
    exits, timeouts = [], []
    monkeypatch.setattr(protocol, 'TOOL_TIMEOUT_SEC', 30.0)
    monkeypatch.setattr(tool_runtime, 'time', SimpleNamespace(perf_counter=lambda: time.perf_counter() + offset[0]))
    from daecore import request_deadline as deadlines
    monkeypatch.setattr(deadlines, 'time', tool_runtime.time)
    monkeypatch.setattr(os, '_exit', exits.append)
    monkeypatch.setattr(tool_audit, 'emit_timeout', lambda *args, **kwargs: timeouts.append(args))
    submit = world.view.submit

    def completed(*args, **kwargs):
        future = submit(*args, **kwargs)
        try:
            future.result(timeout=5)
        except tool_runtime.RequestDeadlineExceeded:
            pass
        return future

    monkeypatch.setattr(world.view, 'submit', completed)
    if late_stage == 'serialization':
        serialize = PendingToolResult.serialize

        def delayed(self, started):
            result = serialize(self, started)
            if late[0]:
                offset[0] += 60
            return result

        monkeypatch.setattr(PendingToolResult, 'serialize', delayed)
    elif late_stage == 'final_proof':
        check = world.view.check
        checks = []

        def delayed(tool):
            check(tool)
            checks.append(tool)
            if late[0] and len(checks) == 2:
                offset[0] += 60

        monkeypatch.setattr(world.view, 'check', delayed)
    else:
        from daecore.server.tools import health

        # The health tool copies its window's report, inside the worker.
        copy = health.deepcopy

        def delayed(value):
            result = copy(value)
            if late[0]:
                offset[0] += 60
            return result

        monkeypatch.setattr(health, 'deepcopy', delayed)
    tool = 'health' if late_stage == 'health' else 'recall'
    with pytest.raises(MCPError) as caught:
        world.view.call(tool, **arguments(world, tool))
    assert caught.value.code == MCP_TOOL_TIMEOUT_ERROR_CODE
    assert len(timeouts) == 1 and exits == []
    assert tool_runtime._active_worker_count() == 0
    late[0] = False
    assert internal_packet(world.view.call('health'))['ok']


def test_interrupted_forget_watcher_bootstrap_preserves_the_error_and_releases_the_view(frozen_world, monkeypatch):
    import threading

    world = frozen_world
    world.view.close()
    thread = threading.Thread
    entered, release = threading.Event(), threading.Event()
    workers = []
    failure = KeyboardInterrupt('interrupted before forget watcher became joinable')

    class InterruptedThread(thread):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            if self.name == 'daecore-frozen-forget':
                workers.append(self)
                self._started.wait = self.interrupted_wait

        def interrupted_wait(self, *_args, **_kwargs):
            assert entered.wait(5)
            raise failure

        def _set_ident(self):
            super()._set_ident()
            if self.name == 'daecore-frozen-forget':
                entered.set()
                assert release.wait(5)

    capability = FrozenReadCapability('retry-test', 'b' * 64, world.at, world.at + timedelta(hours=1), 20)
    try:
        with monkeypatch.context() as fault:
            fault.setattr(threading, 'Thread', InterruptedThread)
            with pytest.raises(KeyboardInterrupt) as caught:
                FrozenReads.open(world.serving, capability)
        assert caught.value is failure
        with pytest.raises(FrozenReadRefused):
            capability.read_time('health', now=world.at)
    finally:
        release.set()
        for worker in workers:
            assert threading.Event.wait(worker._started, 5)
            thread.join(worker, 5)
            assert not worker.is_alive()
    recovered = FrozenReadCapability('retry-test', 'b' * 64, world.at, world.at + timedelta(hours=1), 20)
    with FrozenReads.open(world.serving, recovered) as view:
        assert internal_packet(view.call('health'))['ok'] is True


@pytest.mark.parametrize('tool', ['recall', 'browse', 'browse_words', 'inspect', 'health'])
def test_frozen_reads_have_no_telemetry_history_recording_or_persistent_effects(frozen_world, monkeypatch, tool):
    from daecore.observability import event_log, profile_io, query_log, rolling
    from daecore.server import recall_returns
    from daecore.server.response_write import RESPONSE_WRITE_SCOPE_KEY, ResponseWrite

    world = frozen_world
    monkeypatch.setenv('DAECORE_DISABLE_PROFILE_FILE', '0')
    monkeypatch.setenv('DAECORE_PROFILE_RECALL', '1')
    writes = []
    monkeypatch.setattr(event_log, 'append_with_rotation', lambda *_a, **_k: writes.append('event'))
    monkeypatch.setattr(profile_io, 'append_with_rotation', lambda *_a, **_k: writes.append('profile'))
    monkeypatch.setattr(query_log, 'telemetry_key', lambda: writes.append('query-key'))
    monkeypatch.setattr(recall_returns, 'record_written', lambda *_a: writes.append('return'))
    before = (world.store.database.activity_revision(), rolling.MCP_CALLS.entries(), rolling.RECALLS.entries())
    write = ResponseWrite()
    ctx = SimpleNamespace(request_context=SimpleNamespace(
        request=SimpleNamespace(scope={RESPONSE_WRITE_SCOPE_KEY: write}), request_id=7))
    reply = world.view.call(_tool(tool), **arguments(world, tool), ctx=ctx)
    packet = internal_packet(reply)
    assert packet['ok'], packet
    write.append(json.dumps({'jsonrpc': '2.0', 'id': 7,
                             'result': {'content': [{'type': 'text', 'text': reply.content[0].text}]}}).encode())
    asyncio.run(write.finish())
    if tool == 'recall':
        assert world.model.calls and world.reranker.calls
        assert 'Rebuild the cache nightly.' in reply.content[0].text
        assert 'selection' not in packet  # Confident is the default packet shape.
    assert writes == []
    assert before == (world.store.database.activity_revision(), rolling.MCP_CALLS.entries(), rolling.RECALLS.entries())


@pytest.mark.parametrize('tool', ['recall', 'browse', 'browse_words', 'inspect', 'health'])
def test_due_forget_closes_each_read_before_execution(frozen_world, tool):
    world = frozen_world
    world.clock[0] = world.at + timedelta(hours=1)
    with pytest.raises(MCPError, match='updating'):
        world.view.call(_tool(tool), **arguments(world, tool))
    world.clock[0] = world.at
    with pytest.raises(MCPError, match='updating'):
        world.view.call(_tool(tool), **arguments(world, tool))


@pytest.mark.parametrize('tool', ['recall', 'browse', 'browse_words', 'inspect', 'health'])
def test_forget_at_publication_discards_each_completed_read(frozen_world, monkeypatch, tool):
    from daecore.server.packets import PendingToolResult

    world = frozen_world
    serialize = PendingToolResult.serialize

    def late(result, started):
        reply = serialize(result, started)
        world.clock[0] = world.at + timedelta(hours=1)
        return reply

    monkeypatch.setattr(PendingToolResult, 'serialize', late)
    with pytest.raises(MCPError, match='updating'):
        world.view.call(_tool(tool), **arguments(world, tool))


@pytest.mark.parametrize('tool', ['recall', 'browse', 'browse_words', 'inspect', 'health'])
def test_a_view_that_expires_as_the_reply_returns_discards_it(frozen_world, monkeypatch, tool):
    """The request thread admits a finished reply once more, so a view that expires while the worker hands the
    reply back never publishes it."""
    from daecore.server import tool_runtime

    world = frozen_world
    run = tool_runtime.run_mcp_tool

    def expiring_on_return(*args, **kwargs):
        result = run(*args, **kwargs)
        world.clock[0] = world.at + timedelta(hours=1)
        return result

    monkeypatch.setattr(tool_runtime, 'run_mcp_tool', expiring_on_return)
    with pytest.raises(MCPError, match='updating'):
        world.view.call(_tool(tool), **arguments(world, tool))


@pytest.mark.parametrize('tool', ['recall', 'browse', 'browse_words', 'inspect', 'health'])
def test_privacy_loss_during_serialization_discards_each_reply(frozen_world, monkeypatch, tool):
    from daecore.security.lock_state import clear_locked, set_locked
    from daecore.server.packets import PendingToolResult

    serialize = PendingToolResult.serialize

    def locked(result, started):
        reply = serialize(result, started)
        set_locked('locked during rendering')
        return reply

    monkeypatch.setattr(PendingToolResult, 'serialize', locked)
    try:
        with pytest.raises(MCPError, match='locked during rendering'):
            frozen_world.view.call(_tool(tool), **arguments(frozen_world, tool))
    finally:
        clear_locked()


def test_transport_rechecks_forget_time_after_its_live_security_checks(frozen_world, monkeypatch):
    from daecore.operations.frozen_read import FrozenReadRefused
    from daecore.server import content_access

    check = content_access.check_frozen_content_access

    def delayed(*args, **kwargs):
        check(*args, **kwargs)
        frozen_world.clock[0] = frozen_world.at + timedelta(hours=1)

    monkeypatch.setattr(content_access, 'check_frozen_content_access', delayed)
    with pytest.raises(FrozenReadRefused, match='updating'):
        frozen_world.view.check_response()


def test_disallowed_tools_are_refused_without_a_mutation_or_queue(frozen_world, monkeypatch):
    world = frozen_world
    monkeypatch.setattr(world.view, 'submit', lambda *_a, **_kw: pytest.fail('a refused tool was queued'))
    for tool in ('remember', 'fetch_stats', 'recent_context', 'explore_link', 'correct_memory', 'unknown'):
        with pytest.raises(MCPError, match='updating'):
            world.view.call(tool)


def test_a_recall_cursor_gets_the_update_refusal_and_is_left_as_it_was(frozen_world):
    """Reading on would advance what a cursor holds, and a read during an update changes nothing."""
    from daecore.retrieval.contracts import RetrievalRequest
    from daecore.server.reads import recall_pages

    world = frozen_world
    held = world.serving.continuations
    question = RetrievalRequest.search('cache', workspaces='all')
    # Before the update began, a recall held one qualifying passage past its first twenty.
    page = recall_pages.first_page(question, [{'channel': 'corpus', 'chunk_id': world.chunk_id}],
                                   selection={'status': 'confident'}, ranking=None, cache=held)
    page.keep()
    with pytest.raises(MCPError, match='updating'):
        world.view.call('recall', **arguments(world, 'recall'), cursor=page.cursor)
    # Nothing was advanced or dropped: the same cursor still reads the page it named.
    assert recall_pages.next_page(question, page.cursor, scope=None, cache=held).first_rank == 21


def test_snapshot_keeps_memory_body_and_index_passage_after_live_changes(frozen_world):
    from dataclasses import replace

    from daecore.storage.index import connections

    world = frozen_world
    first = rendered(world.view.call('inspect', id=world.record.id, include=['provenance']))
    reviewed = world.store.observe(world.record.id).memory_revision
    assert first['memory_revision'] == reviewed
    commit_test_records(world.store.database, [replace(world.record, metadata={'later': 'replacement'})])
    assert world.store.observe(world.record.id).memory_revision != reviewed
    assert _without_durations(rendered(world.view.call('inspect', id=world.record.id, include=['provenance']))) == _without_durations(first)
    with closing(connections.open_db(world.serving.config().index_path)) as connection:
        connection.execute("UPDATE chunks SET corpus_date='2026-01-02' WHERE id=?", (world.chunk_id,))
        connection.commit()
    reply = world.view.call('inspect', id=world.chunk_id)
    assert rendered(reply).get('corpus_date') != '2026-01-02'
    assert 'Rebuild the cache nightly.' in reply.content[0].text
    world.view.close()
    from daecore.server.tools.inspect import inspect

    assert rendered(inspect(id=world.chunk_id))['corpus_date'] == '2026-01-02'


@pytest.mark.parametrize('prepared', ['before', 'during'])
def test_a_prepared_reply_record_never_revives_after_the_frozen_view_closes(monkeypatch, frozen_world, prepared):
    from daecore.server import recall_returns
    from daecore.server.response_write import ResponseWrite

    world = frozen_world
    if prepared == 'before':
        world.view.close()
    # A delayed delivery from before or during the window cannot revive at thaw.
    write = ResponseWrite()
    write.prepare(7, 'evidence', 'recorded reply')
    write.append(json.dumps({'jsonrpc': '2.0', 'id': 7,
                             'result': {'content': [{'type': 'text', 'text': 'evidence'}]}}).encode())
    recorded = []
    monkeypatch.setattr(recall_returns, 'record_written', lambda *_a: recorded.append('return'))
    if prepared == 'before':
        capability = FrozenReadCapability('return-window', 'f' * 64, world.at, None, 20)
        with FrozenReads.open(world.serving, capability):
            pass
    else:
        world.view.close()
    asyncio.run(write.finish())
    assert recorded == []


def _without_durations(value):
    if isinstance(value, dict):
        return {key: _without_durations(item) for key, item in value.items()
                if key not in {'duration_ms', 'processing_ms', 'elapsed_ms'}}
    if isinstance(value, list):
        return [_without_durations(item) for item in value]
    return value


@pytest.mark.parametrize('tool', ['browse', 'browse_words', 'health'])
def test_content_clock_is_frozen_while_safety_time_stays_live(frozen_world, monkeypatch, set_clock, tool):
    from daecore.memory.records import schema
    from daecore.server.reads import execution as read_execution

    world = frozen_world
    query = arguments(world, tool)
    if _tool(tool) == 'browse':
        query['query']['where']['recorded_within'] = 'past_week'
    reply = world.view.call(_tool(tool), **query)
    before = rendered(reply)
    assert before
    if _tool(tool) == 'browse':
        assert any(item['id'] == world.record.id for item in internal_packet(reply)['items'])
    later = world.at + timedelta(days=400)
    set_clock(later)
    monkeypatch.setattr(schema, 'utc_now', lambda: later)
    monkeypatch.setattr(read_execution, 'utc_now', lambda: later)
    after = rendered(world.view.call(_tool(tool), **query))
    assert _without_durations(after) == _without_durations(before)


def test_a_deferred_call_audit_keeps_its_frozen_posture(frozen_world, monkeypatch):
    from daecore.observability import event_log
    from daecore.server.tool_audit import call_audit, emit_call_audit

    writes = []
    monkeypatch.setattr(event_log, 'append_mcp_event', lambda *_a, **_kw: writes.append('audit'))
    with call_audit('health', {}) as audit:
        reply = frozen_world.view.call('health')
    assert not read_posture.active()
    emit_call_audit(audit, None, result=reply, failure=None, duration_ms=1, registered=True)
    assert writes == []


def test_a_call_admitted_for_observation_only_writes_no_audit_row(monkeypatch):
    """Admission can grant a call only an observation read, as an update's read window does. The worker marks
    the call's audit then, so its row stays unwritten after the window closes."""
    from contextlib import contextmanager

    from daecore.observability import event_log
    from daecore.operations import runtime as operations
    from daecore.server.tool_audit import call_audit, emit_call_audit
    from daecore.server.tool_runtime import mcp_tool_guard

    scope = operations.operation_scope
    writes = []

    @contextmanager
    def observation_only(operation_type, **options):
        with scope(operation_type, **options) as granted, read_posture.observation_read(True):
            yield granted

    monkeypatch.setattr(event_log, 'append_mcp_event', lambda *_a, **_kw: writes.append('audit'))
    monkeypatch.setattr(operations, 'operation_scope', observation_only)
    with call_audit('health', {}) as audit:
        assert mcp_tool_guard('health')(lambda: 'healthy')() == 'healthy'
    assert not read_posture.active()
    emit_call_audit(audit, None, result=None, failure=None, duration_ms=1, registered=True)
    assert writes == []


def test_shutdown_closes_the_pinned_view_before_draining_serving(frozen_world):
    frozen_world.serving.close()
    with pytest.raises(MCPError, match='updating'):
        frozen_world.view.call('health')


@pytest.mark.parametrize('tool', ['recall', 'browse', 'browse_words', 'inspect', 'health'])
def test_lock_revokes_the_frozen_view_including_cached_health(frozen_world, tool):
    from daecore.security.lock_state import clear_locked, set_locked

    set_locked('test lock')
    try:
        with pytest.raises(MCPError, match='test lock'):
            frozen_world.view.call(_tool(tool), **arguments(frozen_world, tool))
    finally:
        clear_locked()
    with pytest.raises(MCPError, match='updating'):
        frozen_world.view.call('health')


def test_an_idle_forget_releases_the_view_without_a_request(frozen_world, monkeypatch):
    import time

    world = frozen_world
    world.view.close()
    started = time.monotonic()
    monkeypatch.setattr(frozen_reads, 'utc_now', lambda: world.at + timedelta(seconds=time.monotonic() - started))
    cap = FrozenReadCapability('short-window', 'b' * 64, world.at, world.at + timedelta(seconds=1), 20)
    with FrozenReads.open(world.serving, cap):
        deadline = time.monotonic() + 5
        while True:
            # Only ownership release can let this new view open. Reading the
            # old capability would itself close it, hiding a missing timer.
            next_cap = FrozenReadCapability('next-window', 'c' * 64, world.at, None, 20)
            try:
                following = FrozenReads.open(world.serving, next_cap)
            except RuntimeError as exc:
                assert 'already owned' in str(exc)
                assert time.monotonic() < deadline, 'the idle forget kept the old snapshot owned'
                time.sleep(0.02)
            else:
                with following:
                    assert internal_packet(following.call('health'))['ok']
                break


def test_reads_during_the_window_leave_the_store_exactly_as_the_pause_read_it(frozen_world):
    world = frozen_world
    # An update's backup reuses the read taken at the pause, so one write here would refuse it.
    read_at_the_pause = world.store.read_identity_snapshot()
    for case in ('recall', 'browse', 'browse_words', 'inspect', 'health'):
        assert internal_packet(world.view.call(_tool(case), **arguments(world, case)))['ok']
    assert world.store.read_identity_snapshot() == read_at_the_pause


def test_health_upkeep_is_read_once_when_the_window_is_first_asked(frozen_world):
    world = frozen_world
    # Opening the window builds no report: an update would wait for one nobody may read.
    assert world.health_reads == []
    # The first request for the citation queue reads it through the shared reader, its erasure check included.
    assert 'citations' in internal_packet(world.view.call('health', include=['citations']))
    pinned = world.health_reads.copy()
    assert len(pinned) == 1
    assert 'citations' in internal_packet(world.view.call('health', include=['citations']))
    assert world.health_reads == pinned, 'health reopened live evidence instead of using the window report'
    # The service diagnosis alone reads no queue.
    assert 'citations' not in internal_packet(world.view.call('health'))
    assert world.health_reads == pinned
    assert 'citations' in internal_packet(world.view.call('health', queue='citations'))
    assert world.health_reads == pinned * 2, 'the ordered list must use the very same pinned index snapshot'


def test_a_frozen_health_report_adds_the_operator_figures_only_on_request(frozen_world):
    from daecore.server.tools.health import TELEMETRY

    world = frozen_world
    default = internal_packet(world.view.call('health'))
    full = internal_packet(world.view.call('health', include=['telemetry']))
    # Storage always shows; a window, the faults and the index figures only when they hold something.
    assert not set(TELEMETRY) & default.keys() and 'storage' in full and full.keys() - default.keys() <= {
        *TELEMETRY, 'code_references'}
    # The names figures are the operator's too, each shown only when it is not zero.
    assert 'code_references' not in default
    assert set(full.pop('code_references', {})) <= {'awaiting_check', 'inconclusive', 'published_at'}
    # Only the figures and the timing differ, and neither report reads a review queue.
    assert ({key: value for key, value in full.items() if key not in (*TELEMETRY, 'duration_ms')}
            == {key: value for key, value in default.items() if key != 'duration_ms'})
    assert world.health_reads == []


def test_frozen_health_keeps_the_agent_memory_failure_count_at_capture(frozen_world, monkeypatch):
    world = frozen_world
    world.view.close()
    count = 3
    monkeypatch.setattr(world.serving.watchers, 'native_sync_failure_count', lambda: count)
    capability = FrozenReadCapability('sync-test', 'b' * 64, world.at, world.at + timedelta(hours=1), 20)
    with FrozenReads.open(world.serving, capability) as view:
        count = 0
        packet = internal_packet(view.call('health'))
        notice = next(item for item in packet['notices'] if item['code'] == 'native_memory_sync_failed')
        assert notice['count'] == 3 and packet['outcome'] == 'degraded'


def test_health_counts_at_the_updates_grant_in_its_pinned_store(frozen_world, set_clock):
    from daecore.time_utils import format_time
    from tests._helpers.recall_returns import deliver

    world = frozen_world
    world.view.close()
    deliver(world.store, [world.record.id], name='before', at=format_time(world.at - timedelta(hours=1)))
    capability = FrozenReadCapability('return-test', 'b' * 64, world.at, world.at + timedelta(hours=1), 20)
    with FrozenReads.open(world.serving, capability) as view:
        # The live clock has moved past the window; delivery evidence belongs to the grant.
        set_clock(world.at + timedelta(days=31))
        packet = internal_packet(view.call('health', include=['telemetry']))
        assert packet['recall_returns']['returned_in_last_30_days'] == 1


def test_a_search_during_an_update_waits_when_the_unloaded_model_did_not_load(frozen_world):
    from daecore.server.lifecycle import ServingWarming

    frozen_world.model.unloaded = True
    with pytest.raises(ServingWarming, match='embedder'):
        frozen_world.view.embed('Rebuild the cache')
    assert frozen_world.model.calls == []


def test_a_search_during_an_update_waits_when_the_unloaded_reranker_did_not_load(frozen_world):
    from daecore.server.lifecycle import ServingWarming

    assert frozen_world.view.query_searcher() is not None
    frozen_world.reranker.session = SimpleNamespace(unloaded=True)
    with pytest.raises(ServingWarming, match='reranker'):
        frozen_world.view.query_searcher()
    assert frozen_world.searcher.reranker.status == 'warm', 'an unload is no fault'


@pytest.mark.parametrize('tool', ['browse', 'health'])
def test_serialization_and_publication_share_the_tool_deadline(frozen_world, monkeypatch, tool):
    import threading
    import time
    from concurrent.futures import ThreadPoolExecutor

    from daecore.server.packets import PendingToolResult
    from daecore.server.tool_runtime import request_deadline

    entered, release, clock = threading.Event(), threading.Event(), [0.]
    serialize = PendingToolResult.serialize

    def delayed(result, started):
        clock[0] = 1.  # Only a reply that is being written meets the deadline, however slow the read was.
        entered.set()
        assert release.wait(20)
        return serialize(result, started)

    def call():
        with request_deadline(clock[0], 0.3):
            return frozen_world.view.call(tool, **arguments(frozen_world, tool))

    monkeypatch.setattr('daecore.request_deadline.time', SimpleNamespace(
        monotonic=time.monotonic, perf_counter=lambda: clock[0]))
    monkeypatch.setattr(PendingToolResult, 'serialize', delayed)
    monkeypatch.setenv('DAECORE_MCP_TIMEOUT_HARD_EXIT_SEC', '30')
    with ThreadPoolExecutor(1) as callers:
        result = callers.submit(call)
        try:
            assert entered.wait(30)
            with pytest.raises(MCPError, match='timed out'):
                result.result(timeout=10)
        finally:
            release.set()


def test_a_frozen_read_that_expires_in_the_queue_never_runs(frozen_world, monkeypatch):
    import threading
    import time
    from concurrent.futures import ThreadPoolExecutor

    from daecore.server import tool_runtime

    entered, release = threading.Event(), threading.Event()
    late_bodies, watchdogs = [], []
    start = threading.Thread.start

    def observe_watchdog(worker):
        if worker.name.startswith('daecore-timeout-hard-exit-'):
            watchdogs.append(worker.name)
        return start(worker)

    def held_read():
        entered.set()
        assert release.wait(5)

    def call(body, timeout):
        with read_posture.bind(frozen_world.view), tool_runtime.request_deadline(time.perf_counter(), timeout):
            return tool_runtime.run_mcp_tool('browse', None, body)

    monkeypatch.setenv('DAECORE_MCP_TIMEOUT_HARD_EXIT_SEC', '30')
    monkeypatch.setattr(threading.Thread, 'start', observe_watchdog)
    with ThreadPoolExecutor(1) as callers:
        first = callers.submit(call, held_read, 5)
        try:
            assert entered.wait(2)
            with pytest.raises(MCPError, match='timed out'):
                call(lambda: late_bodies.append(True), .1)
            held_slots = tool_runtime._active_worker_count()
        finally:
            release.set()
        first.result(timeout=3)
    # A later real read also proves the serial worker has passed the expired
    # call. An empty body list before releasing the first read proves nothing.
    frozen_world.view.call('health')
    assert late_bodies == []
    assert watchdogs == []
    assert held_slots == 1
    assert tool_runtime._active_worker_count() == 0


@pytest.mark.parametrize('stage', ['construct', 'start'])
def test_failed_timeout_watchdog_keeps_frozen_reads_free_of_audit_writes(frozen_world, monkeypatch, stage):
    import os
    import threading
    import time
    from concurrent.futures import ThreadPoolExecutor

    from daecore.server import tool_audit, tool_runtime

    entered, release = threading.Event(), threading.Event()
    exits, writes = [], []
    real_thread, real_start = threading.Thread, threading.Thread.start

    def construct(*args, **kwargs):
        if kwargs.get('name', '').startswith('daecore-timeout-hard-exit-'):
            raise MemoryError('watchdog allocation failed')
        return real_thread(*args, **kwargs)

    def start(worker):
        if worker.name.startswith('daecore-timeout-hard-exit-'):
            raise RuntimeError('watchdog startup failed')
        return real_start(worker)

    def body():
        entered.set()
        assert release.wait(5)

    def call():
        with read_posture.bind(frozen_world.view), tool_runtime.request_deadline(time.perf_counter(), 1):
            tool_runtime.run_mcp_tool('browse', None, body)

    monkeypatch.setattr(os, '_exit', exits.append)
    monkeypatch.setattr(tool_audit, 'emit_timeout_hard_exit', lambda *_args: writes.append('audit'))
    if stage == 'construct':
        monkeypatch.setattr(threading, 'Thread', construct)
    else:
        monkeypatch.setattr(threading.Thread, 'start', start)
    with ThreadPoolExecutor(1) as callers:
        future = callers.submit(call)
        try:
            assert entered.wait(2)
            with pytest.raises(MCPError, match='timed out'):
                future.result(timeout=3)
            assert exits == [tool_runtime.MCP_TOOL_TIMEOUT_HARD_EXIT_CODE]
            assert writes == []
        finally:
            release.set()
    frozen_world.view.call('health')


def test_a_frozen_read_expiring_during_admission_never_starts_its_body(frozen_world, monkeypatch):
    import threading
    import time
    from concurrent.futures import ThreadPoolExecutor

    from daecore.server import tool_runtime

    entered, release = threading.Event(), threading.Event()
    bodies = []
    check = frozen_world.view.check

    def held_admission(tool):
        check(tool)
        if tool == 'browse':
            entered.set()
            assert release.wait(5)

    def call():
        with read_posture.bind(frozen_world.view), tool_runtime.request_deadline(time.perf_counter(), .2):
            return tool_runtime.run_mcp_tool('browse', None, lambda: bodies.append(True))

    monkeypatch.setattr(frozen_world.view, 'check', held_admission)
    monkeypatch.setenv('DAECORE_MCP_TIMEOUT_HARD_EXIT_SEC', '30')
    with ThreadPoolExecutor(1) as callers:
        result = callers.submit(call)
        try:
            assert entered.wait(2)
            with pytest.raises(MCPError, match='timed out'):
                result.result(timeout=2)
            assert tool_runtime._active_worker_count() == 1
        finally:
            release.set()
    frozen_world.view.call('health')
    assert bodies == []
    assert tool_runtime._active_worker_count() == 0


def test_a_frozen_cursor_cannot_cross_a_source_revision(frozen_world):
    from daecore.storage.index import chunk_projection, connections
    from tests._helpers.chunks import make_chunk, project_chunks

    world = frozen_world
    world.view.close()
    with closing(connections.open_db(world.serving.config().index_path)) as connection:
        chunks = [project_chunks([make_chunk(f'Extra cache evidence {index}',
                                             source_path=f'docs/item{index}.md')])[0] for index in range(21)]
        for chunk in chunks:
            chunk_projection.insert_chunk(connection, chunk=chunk, embedding=[1., 0., 0.], now_epoch=0)
        connection.commit()
    args = {'query': {'where': {'id_prefix': ['corp_']}}, 'workspaces': 'all'}
    cap = FrozenReadCapability('first-page', 'd' * 64, world.at, None, 20)
    with FrozenReads.open(world.serving, cap) as first:
        page = internal_packet(first.call('browse', **args))
        assert page['ok'] and page['cursor'], page
        with closing(connections.open_db(world.serving.config().index_path)) as connection:
            connection.execute("UPDATE chunks SET corpus_date='2026-01-02' WHERE id=?", (world.chunk_id,))
            connection.commit()
        assert internal_packet(first.call('browse', **args, cursor=page['cursor']))['ok']
    cap = FrozenReadCapability('second-page', 'e' * 64, world.at, None, 20)
    with FrozenReads.open(world.serving, cap) as second:
        stale = internal_packet(second.call('browse', **args, cursor=page['cursor']))
        assert (stale['ok'], stale['code']) == (False, 'cursor_stale')


def test_response_construction_never_waits_for_a_return_write(frozen_world):
    import threading
    from concurrent.futures import ThreadPoolExecutor

    from daecore.server.response_write import ResponseWrite

    world = frozen_world
    world.view.close()
    entered, release = threading.Event(), threading.Event()
    epoch = world.serving.capture_read_effect()

    def hold_write():
        with world.serving.read_effect(epoch) as allowed:
            assert allowed
            entered.set()
            assert release.wait(5)

    with ThreadPoolExecutor(2) as workers:
        holder = workers.submit(hold_write)
        try:
            assert entered.wait(3)
            observer = workers.submit(ResponseWrite).result(timeout=1)
            observer.close()
        finally:
            release.set()
        holder.result(2)


@pytest.mark.parametrize('change', ['consent', 'registry', 'erasure', 'due_forget', 'executing_forget'])
def test_live_privacy_changes_revoke_the_whole_view(frozen_world, monkeypatch, change):
    from dataclasses import replace

    from daecore.workspace.registry import load_registry
    from tests._helpers.workspace_registry import save_registry

    world = frozen_world
    if change == 'registry':
        registry = load_registry()
        save_registry(replace(registry, workspaces=tuple(
            replace(row, root_path=row.root_path + '-moved') for row in registry.workspaces)))
    elif change == 'consent':
        monkeypatch.setattr(frozen_reads, 'consent_state',
                            lambda: {'new-consent': {'source_id': 'new', 'enabled': True}})
    elif change == 'erasure':
        monkeypatch.setattr(frozen_reads, 'erasure_admission', lambda *_a, **_kw: SimpleNamespace(generation=1))
    else:
        row = SimpleNamespace(status='executing' if change == 'executing_forget' else 'pending',
                              execute_after=world.at if change == 'due_forget' else world.at + timedelta(days=1))
        monkeypatch.setattr(frozen_reads, 'unresolved_forget_requests', lambda _config: [row])
    with pytest.raises(MCPError, match='updating'):
        world.view.call('health')
    # Revocation remains after the read that detected it; no cached healthy
    # answer can reopen the lost privacy proof.
    with pytest.raises(MCPError, match='updating'):
        world.view.call('health')


def test_frozen_posture_suppresses_event_and_fault_writers_but_not_normal_writes(frozen_world, tmp_path):
    from daecore.observability import event_log, rolling

    path = tmp_path / 'diagnostic.jsonl'
    faults = rolling.FaultWindow()
    with read_posture.bind(frozen_world.view):
        assert event_log.append_event(path, 'test_note', 'warn') is False
        faults.record('test_fault')
    assert not path.exists()
    assert faults.snapshot()['count'] == 0
    assert event_log.append_event(path, 'test_note', 'warn') is True
    faults.record('test_fault')
    assert path.exists() and faults.snapshot()['count'] == 1


def test_inspection_link_facts_use_the_captured_instant(frozen_world, monkeypatch):
    from daecore.memory.records import schema
    from daecore.server.reads.link_walks import read_instant

    monkeypatch.setattr(schema, 'utc_now', lambda: frozen_world.at + timedelta(days=400))
    with read_posture.bind(frozen_world.view):
        assert read_instant().startswith('2026-10-09T10:00:00')


def test_an_owned_memory_stays_inspectable_in_a_frozen_read_without_a_registry(frozen_world, monkeypatch):
    # A frozen read captures no registry when none could be read; its access check compares the live one.
    monkeypatch.setattr(frozen_world.view, 'registry', None)
    monkeypatch.setattr(frozen_reads, 'load_registry_or_none', lambda: None)
    packet = internal_packet(frozen_world.view.call('inspect', id=frozen_world.record.id))
    assert packet['ok'] and packet['inspection']['record']['content'] == frozen_world.record.content, packet


def test_a_failed_frozen_browse_does_not_write_a_log(frozen_world, monkeypatch):
    import logging

    from daecore.server.reads import exact

    logs = []

    def unavailable(*_args, **_kwargs):
        raise OSError('test unreadable snapshot')

    monkeypatch.setattr(exact, 'read_exact_page', unavailable)
    monkeypatch.setattr(logging.Logger, 'handle', lambda _self, record: logs.append(record))
    packet = internal_packet(frozen_world.view.call('browse', **arguments(frozen_world, 'browse')))
    assert not packet['ok'] and packet['code'] == 'metadata_unavailable'
    assert logs == []


def test_inspection_links_share_the_pinned_canonical_attachment(frozen_world):
    packet = internal_packet(frozen_world.view.call('inspect', id=frozen_world.record.id,
                                                  links=True, workspaces='all'))
    assert packet['ok'], packet


def test_frozen_recall_uses_the_captured_instant_and_history(frozen_world, monkeypatch, set_clock):
    from daecore.retrieval.contracts import RetrievalRequest
    from daecore.server.reads import execution as read_execution
    from daecore.storage.index import connections

    world = frozen_world
    later = world.at + timedelta(days=400)
    set_clock(later)
    monkeypatch.setattr(read_execution, 'utc_now', lambda: later)
    execution = world.view.submit('recall', lambda: read_execution.execute_search(
        RetrievalRequest.search('cache', workspaces='all'))).result()
    assert execution.operation_now == world.at
    assert any(row['memory_id'] == world.record.id for row in execution.memory_context['items'])
    first = rendered(world.view.call('recall', query='cache', workspaces='all'))
    assert 'Keep the cache coherent nightly.' in json.dumps(first)
    with closing(connections.open_db(world.serving.config().index_path)) as connection:
        connection.execute("UPDATE chunks SET corpus_date='2026-01-02' WHERE id=?", (world.chunk_id,))
        connection.commit()
    after = rendered(world.view.call('recall', query='cache', workspaces='all'))
    assert _without_durations(first) == _without_durations(after)


def test_a_frozen_recall_drops_a_failing_hint_without_logging(frozen_world, monkeypatch, caplog):
    from daecore.server import recall_handoff
    from daecore.server.tools import recall as recall_tool

    calls = []

    def broken(*_args, **_kwargs):
        calls.append(True)
        raise RuntimeError('tokenizer unavailable')

    monkeypatch.setattr(recall_handoff, 'recall_next', broken)
    # Nothing is dated after this day, so the empty result offers the hint.
    packet = internal_packet(frozen_world.view.call('recall', query='cache', workspaces='all',
                                                    recorded_from='2999-01-01'))
    assert calls == [True], 'the hint was built and failed'
    assert packet['ok'] and 'next' not in packet
    assert [record for record in caplog.records if record.name == recall_tool.__name__] == []


def test_frozen_recall_does_not_emit_stderr_profiles(frozen_world, monkeypatch, capsys):
    monkeypatch.setenv('DAECORE_PROFILE_RECALL', '1')
    capsys.readouterr()
    assert internal_packet(frozen_world.view.call('recall', **arguments(frozen_world, 'recall')))['ok']
    assert 'daecore recall profile:' not in capsys.readouterr().err


def test_frozen_trace_writers_do_not_even_create_their_destinations(frozen_world, monkeypatch, tmp_path):
    from daecore.observability import profile_io, query_log

    profile = tmp_path / 'profiles' / 'profile.log'
    queries = tmp_path / 'queries' / 'queries.jsonl'
    monkeypatch.setenv('DAECORE_PROFILE_LOG_PATH', str(profile))
    monkeypatch.setenv('DAECORE_QUERY_LOG_PATH', str(queries))
    monkeypatch.setenv('DAECORE_DISABLE_PROFILE_FILE', '0')
    monkeypatch.setattr(query_log, 'telemetry_key', lambda: b'k' * 32)
    entry = {'tool': 'recall', 'query': 'cache', 'results': [], 'duration_ms': 1,
             'channel_status': channel_status()}
    with read_posture.bind(frozen_world.view):
        profile_io.profile_write('frozen profile')
        assert query_log.append_recall(**entry) is None
    assert not profile.parent.exists() and not queries.parent.exists()
    profile_io.profile_write('ordinary profile')
    assert query_log.append_recall(**entry)
    assert profile.is_file() and queries.is_file()


def test_frozen_recall_support_failure_has_a_notice_without_logging(frozen_world, monkeypatch):
    import logging

    from daecore.server.reads import links

    def unavailable(*_args, **_kwargs):
        raise OSError('unreadable support')

    logs = []
    monkeypatch.setattr(links, 'recall_support', unavailable)
    monkeypatch.setattr(logging.Logger, 'handle', lambda _self, record: logs.append(record))
    packet = internal_packet(frozen_world.view.call('recall', **arguments(frozen_world, 'recall')))
    assert packet['ok'] and 'link_support_unavailable' in json.dumps(packet)
    assert logs == []


def test_frozen_recall_preserves_the_inference_deadline_on_its_worker(frozen_world):
    import time

    from daecore.server.tool_runtime import request_deadline

    started = time.perf_counter()
    with request_deadline(started, 10):
        packet = internal_packet(frozen_world.view.call('recall', **arguments(frozen_world, 'recall')))
    assert packet['ok'], packet
    assert frozen_world.model.budgets[-1] == started + 10


def test_frozen_recall_writes_only_inference_safety_records(frozen_world, monkeypatch):
    import hashlib

    from daecore.inference import profile
    from daecore.inference.execution import MODEL_SCHEDULER
    from daecore.inference.memory_budget import MEMORY_BUDGET
    from daecore.inference.profile import ModelRole
    from daecore.lifecycle_gate import lifecycle_control_dir
    from daecore.paths import home
    from tests._helpers.memory_capacity import capacity

    world = frozen_world
    roots = (home(), lifecycle_control_dir())

    def files():
        return {path: hashlib.sha256(path.read_bytes()).hexdigest()
                for root in roots for path in root.rglob('*') if path.is_file()}

    before = files()
    infer = world.reranker.rerank

    def failed(query, passages, **kwargs):
        # Real queue and admission owners, with only native inference faked.
        infer(query, passages, **kwargs)
        with MODEL_SCHEDULER.hold():
            capacity().admit(1, operation='frozen recall test')
        for _ in range(profile.LATCH_AFTER_CONSECUTIVE_FAILURES - 1):
            profile.note_failure(ModelRole.RERANKING, ValueError('test native failure'))
        raise ValueError('test native failure')

    monkeypatch.setattr(world.reranker, 'rerank', failed)
    packet = internal_packet(world.view.call('recall', **arguments(world, 'recall')))
    assert packet['ok'], packet  # Fusion still serves the pinned evidence.
    changed = {path for path, digest in files().items() if before.get(path) != digest}
    expected = {lifecycle_control_dir() / 'model-execution.state',
                lifecycle_control_dir() / 'model-memory.state',
                profile.state_path(), profile.state_path().with_name('execution-profile.json.lock')}
    assert changed <= expected, changed - expected
    assert expected - {profile.state_path().with_name('execution-profile.json.lock')} <= changed
    assert MEMORY_BUDGET.admissions()[-1]['operation'] == 'frozen recall test'
    assert profile.load_state().record.suspect[ModelRole.RERANKING.value]


def test_frozen_fault_notes_cannot_write_to_redirected_stderr(frozen_world, capsys):
    from daecore.relay_support.diagnostics import stderr_note

    capsys.readouterr()
    with read_posture.bind(frozen_world.view):
        stderr_note('suppressed request diagnostic')
        # Live security checks still belong to the frozen call.
        with read_posture.bind(None):
            stderr_note('suppressed admission diagnostic')
    assert capsys.readouterr() == ('', '')
    stderr_note('ordinary diagnostic')
    assert capsys.readouterr().err == 'ordinary diagnostic\n'


def test_frozen_recall_keeps_calibration_refusals_without_logging(frozen_world, monkeypatch, caplog):
    from daecore.retrieval import prefix_selection

    monkeypatch.setattr(prefix_selection, 'registered_calibration', frozen_world.calibration_reader)
    prefix_selection._registered_calibrations.cache_clear()
    asset = SimpleNamespace(joinpath=lambda _name: SimpleNamespace(read_text=lambda **_kw: '{broken'))
    monkeypatch.setattr(prefix_selection, 'files', lambda _package: asset)
    try:
        packet = internal_packet(frozen_world.view.call('recall', **arguments(frozen_world, 'recall')))
        assert packet['ok'] and 'calibration_rejected' in json.dumps(packet)
        assert caplog.records == []
        with pytest.raises(prefix_selection.CalibrationRejectedError):
            prefix_selection.registered_calibration(prefix_selection.CalibrationBinding('a' * 64, 'b' * 64, 'c' * 64))
        assert 'Packaged relevance calibration rejected' in caplog.text
    finally:
        prefix_selection._registered_calibrations.cache_clear()


def test_revocation_wakes_a_frozen_call_waiting_for_a_tool_slot(frozen_world, monkeypatch):
    import threading
    from concurrent.futures import ThreadPoolExecutor

    from daecore.relay_support import protocol
    from daecore.server.packets import PendingToolResult

    entered, release = threading.Event(), threading.Event()
    serialize = PendingToolResult.serialize

    def held_serialization(result, started):
        entered.set()
        assert release.wait(5)
        return serialize(result, started)

    monkeypatch.setattr(protocol, 'MAX_INFLIGHT_REQUESTS', 1)
    monkeypatch.setattr(PendingToolResult, 'serialize', held_serialization)
    with ThreadPoolExecutor(2) as callers:
        first = callers.submit(frozen_world.view.call, 'health')
        try:
            assert entered.wait(2)
            queued = callers.submit(frozen_world.view.call, 'browse', **arguments(frozen_world, 'browse'))
            assert not queued.done()
            frozen_world.capability.close()
            with pytest.raises(MCPError):
                queued.result(2)
        finally:
            release.set()
        with pytest.raises(MCPError):
            first.result(3)


def test_a_frozen_admission_read_stops_waiting_at_the_tool_deadline(frozen_world, monkeypatch):
    import time

    from daecore.relay_support import protocol
    from daecore.server import tool_runtime
    from daecore.storage.database import ReadPool

    pool = ReadPool(lambda: type('Reader', (), {'close': lambda self: None})(), capacity=1)
    check = frozen_world.view.check

    def waiting_check(tool):
        check(tool)
        if tool == 'browse':
            with pool.acquire():
                pass

    monkeypatch.setattr(frozen_world.view, 'check', waiting_check)
    with pool.acquire():
        with monkeypatch.context() as short_deadline:
            short_deadline.setattr(protocol, 'TOOL_TIMEOUT_SEC', .1)
            with pytest.raises(MCPError, match='timed out'):
                frozen_world.view.call('browse', **arguments(frozen_world, 'browse'))
        limit = time.monotonic() + 2
        while tool_runtime._active_worker_count() and time.monotonic() < limit:
            time.sleep(.01)
        assert tool_runtime._active_worker_count() == 0, 'the expired proof still holds its worker'
    pool.close()
    frozen_world.view.call('health')
