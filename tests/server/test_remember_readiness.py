"""Remember parks for optional query embedding before reserving execution."""
from __future__ import annotations

import asyncio
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from types import SimpleNamespace

import pytest
from mcp import Client
from mcp.shared.exceptions import MCPError

from daecore.relay_support import protocol
from daecore.relay_support.protocol import MCP_TOOL_MAINTENANCE_ERROR_CODE
from daecore.server import (
    content_access,
    lifecycle,
    model_residency,
    mutations,
    tool_requests,
    tool_runtime,
)
from daecore.server.tool_codes import MCP_TOOL_TIMEOUT_ERROR_CODE
from daecore.server.tools.memory import remember
from tests._helpers.serving_index import create_index
from tests._server_test_helpers import _BASIC_TOML, configured_server, text_of


@pytest.fixture
def warming(monkeypatch):
    from daecore.inference import profile
    from daecore.inference.model import registry
    from daecore.memory.projection_outbox import OutboxDrainer
    from daecore.memory.store import MemoryStore

    application, _ = configured_server(_BASIC_TOML)
    serving = lifecycle.get_context()
    with closing(MemoryStore(serving.config())) as store:
        store.has_records()
    create_index(serving.config().index_path)
    entered, release, finish = (threading.Event() for _ in range(3))
    invoked = threading.Event()
    state = SimpleNamespace(application=application, serving=serving, entered=entered,
                            release=release, finish=finish, invoked=invoked, failure=False)

    def embed(texts, **_kwargs):
        if texts == ['warmup']:
            entered.set()
            assert release.wait(10)
            if state.failure:
                raise RuntimeError('query embedding warm-up failed')
        return [[1.0] + [0.0] * 767 for _ in texts]

    def warm():
        serving.searcher(allow_build=False)
        serving.embed('warmup')
        # Query embedding can finish before the other boot tasks do.
        assert finish.wait(10)

    original = mutations.MutationInvocation

    class ObservedInvocation(original):
        def __enter__(self):
            invoked.set()
            return super().__enter__()

    monkeypatch.setattr(mutations, 'MutationInvocation', ObservedInvocation)
    monkeypatch.setattr(serving, 'warm', warm)
    monkeypatch.setattr(model_residency, 'make_embedder', lambda **_kw: SimpleNamespace(embed=embed))
    monkeypatch.setattr(model_residency, 'query_path_providers', lambda: ['CPUExecutionProvider'])
    monkeypatch.setattr(registry, 'register_embed_model', lambda *_a, **_kw: None)
    monkeypatch.setattr(registry, 'embed_bundle', lambda _model: None)
    monkeypatch.setattr(profile, 'active_profile', lambda *_a, **_kw:
                        profile.ActiveProfile(profile.FLOOR_PROFILE, 'record', None, None))
    monkeypatch.setattr(OutboxDrainer, 'start', lambda _self: None)
    monkeypatch.setenv('DAECORE_RERANK_MODE', 'off')
    monkeypatch.setattr(protocol, 'TOOL_TIMEOUT_SEC', 30.0)
    monkeypatch.setenv('DAECORE_MCP_TIMEOUT_HARD_EXIT_SEC', '30')
    serving.readiness.begin()
    assert entered.wait(5)
    try:
        yield state
    finally:
        release.set()
        finish.set()
        serving.close()


def _assert_saved_without_unavailable(result):
    packet = json.loads(text_of(result))
    assert packet['outcome'] == 'created'
    assert all(note['code'] != 'similar_memory_probe_unavailable'
               for note in packet.get('notices', []))


def test_direct_remember_waits_before_mutation_but_not_for_other_models(warming):
    with ThreadPoolExecutor(1) as callers:
        call = callers.submit(remember, 'a durable direct observation', model='fixture-model')
        try:
            assert not warming.invoked.wait(0.2), 'the mutation ran while query embedding was cold'
            assert tool_runtime.run_mcp_tool('health', None, lambda: 'available') == 'available'
            warming.release.set()
            _assert_saved_without_unavailable(call.result(5))
            assert not warming.serving.readiness.snapshot().terminal
        finally:
            warming.release.set()
            warming.finish.set()


def test_the_duplicate_check_waits_its_turn_on_a_busy_model_queue(warming, monkeypatch):
    """The check needs milliseconds of model time, so it takes its turn on the
    shared queue instead of giving up once the request's allowance is spent."""
    from daecore.inference.execution import inference_wait_policy
    from daecore.retrieval.searcher import SemanticSearcher

    policies = []
    original = SemanticSearcher.probe_memory_neighbors

    def probe(self, *args, **kwargs):
        policies.append(inference_wait_policy())
        return original(self, *args, **kwargs)

    monkeypatch.setattr(SemanticSearcher, 'probe_memory_neighbors', probe)
    warming.release.set()
    _assert_saved_without_unavailable(remember('a check that waits its turn', model='fixture-model'))
    assert policies == ['required']


def test_mcp_remember_waits_without_taking_the_sdk_pool_or_mutation(warming):
    async def scenario():
        async with Client(warming.application.mcp) as client:
            call = asyncio.create_task(client.call_tool('remember', {
                'content': 'a durable MCP observation', 'model': 'fixture-model',
            }))
            try:
                await asyncio.sleep(0.2)
                assert not warming.invoked.is_set(), 'MCP dispatched the cold mutation'
                assert not call.done()
                warming.release.set()
                _assert_saved_without_unavailable(await asyncio.wait_for(call, 5))
                assert not warming.serving.readiness.snapshot().terminal
            finally:
                warming.release.set()
                warming.finish.set()
                await call

    asyncio.run(scenario())


@pytest.mark.parametrize('mode', ['direct', 'async'])
def test_query_wait_releases_on_shutdown_before_mutation(warming, mode):
    # Stop the coordinator while its real warm worker remains parked. Neither
    # the whole warm-up nor its successful completion may be required to wake.
    with ThreadPoolExecutor(1) as callers:
        if mode == 'async':
            call = callers.submit(asyncio.run, content_access.wait_similarity_ready_async(30))
        else:
            call = callers.submit(content_access.wait_similarity_ready, 30)
        try:
            time.sleep(0.15)
            assert not call.done()
            with pytest.raises(ExceptionGroup, match='shutdown is incomplete'):
                warming.serving.close(timeout=0)
            call.result(1)
            assert not warming.invoked.is_set()
            with pytest.raises(MCPError) as exc:
                tool_runtime.run_mcp_tool('remember', None, lambda: pytest.fail('stopping write ran'))
            assert exc.value.code == MCP_TOOL_MAINTENANCE_ERROR_CODE
        finally:
            warming.release.set()
            warming.finish.set()


@pytest.mark.parametrize('mode', ['direct', 'async'])
def test_failed_query_warmup_keeps_the_existing_optional_notice(warming, mode):
    warming.failure = True

    async def through_middleware():
        import anyio

        ctx = SimpleNamespace(method='tools/call', params={'name': 'remember', 'arguments': {
            'content': 'after failed warm-up', 'model': 'fixture-model'}})

        async def dispatch(_ctx):
            return await anyio.to_thread.run_sync(lambda: remember('after failed warm-up', model='fixture-model'))

        return await tool_requests.ToolRequestMiddleware()(ctx, dispatch)

    with ThreadPoolExecutor(1) as callers:
        call = (callers.submit(asyncio.run, through_middleware()) if mode == 'async' else
                callers.submit(remember, 'after failed warm-up', model='fixture-model'))
        try:
            assert not warming.invoked.wait(0.15)
            warming.release.set()
            packet = json.loads(text_of(call.result(5)))
            assert packet['outcome'] == 'created'
            assert any(note['code'] == 'similar_memory_probe_unavailable' for note in packet['notices'])
            assert warming.serving.readiness.snapshot().failure_class is not None
        finally:
            warming.release.set()
            warming.finish.set()


@pytest.mark.parametrize('remaining,expected', [(30.0, 10.0), (13.0, 3.0), (3.0, 0.0)])
@pytest.mark.parametrize('mode', ['direct', 'async'])
def test_optional_wait_is_bounded_and_reserves_the_write_budget(warming, monkeypatch, remaining, expected, mode):
    clock, waits = [0.0], []

    def advance(step):
        waits.append(step)
        clock[0] += step

    if mode == 'direct':
        monkeypatch.setattr(content_access, 'time', SimpleNamespace(monotonic=lambda: clock[0]))
        monkeypatch.setattr(warming.serving.readiness, 'wait', advance)
        content_access.wait_similarity_ready(remaining)
    else:
        async def scenario():
            async def tick(step):
                advance(step)

            with monkeypatch.context() as patch:
                patch.setattr(asyncio.get_running_loop(), 'time', lambda: clock[0])
                patch.setattr(content_access.asyncio, 'sleep', tick)
                await content_access.wait_similarity_ready_async(remaining)

        asyncio.run(scenario())
    assert sum(waits) == pytest.approx(expected)
    assert all(0 < step <= 0.1 for step in waits)
    assert not warming.invoked.is_set()


def test_a_wait_limit_keeps_the_unavailable_notice(warming, monkeypatch):
    clock = [0.0]
    monkeypatch.setattr(content_access, 'time', SimpleNamespace(monotonic=lambda: clock[0]))
    monkeypatch.setattr(warming.serving.readiness, 'wait', lambda step: clock.__setitem__(0, clock[0] + step))
    packet = json.loads(text_of(remember('the optional wait expired', model='fixture-model')))
    assert clock[0] == pytest.approx(10)
    assert packet['outcome'] == 'created'
    assert any(note['code'] == 'similar_memory_probe_unavailable' for note in packet['notices'])


@pytest.mark.parametrize('mode', ['direct', 'async'])
def test_parked_remembers_do_not_occupy_execution_slots(warming, mode):
    count = 4  # Enough parked calls to occupy every timed worker if misplaced.

    def remember_body():
        assert not warming.serving.similarity_warmup_pending()
        return 'saved'

    def dispatch():
        return tool_runtime.run_mcp_tool('remember', None, remember_body)

    if mode == 'direct':
        with ThreadPoolExecutor(count) as callers:
            calls = [callers.submit(dispatch) for _ in range(count)]
            try:
                time.sleep(0.2)
                assert all(not call.done() for call in calls)
                assert tool_runtime.run_mcp_tool('health', None, lambda: 'available') == 'available'
            finally:
                warming.release.set()
            assert [call.result(5) for call in calls] == ['saved'] * count
    else:
        import anyio

        async def scenario():
            limiter = anyio.to_thread.current_default_thread_limiter()
            before = limiter.borrowed_tokens
            ctx = SimpleNamespace(method='tools/call', params={'name': 'remember', 'arguments': {
                'content': 'parked', 'model': None}})

            async def execute(_ctx):
                return await anyio.to_thread.run_sync(dispatch)

            middleware = tool_requests.ToolRequestMiddleware()
            calls = [asyncio.create_task(middleware(ctx, execute)) for _ in range(count)]
            try:
                await asyncio.sleep(0.2)
                assert all(not call.done() for call in calls)
                assert limiter.borrowed_tokens == before
                assert await anyio.to_thread.run_sync(
                    lambda: tool_runtime.run_mcp_tool('health', None, lambda: 'available')) == 'available'
            finally:
                warming.release.set()
            assert await asyncio.gather(*calls) == ['saved'] * count

        asyncio.run(scenario())


@pytest.mark.parametrize('mode', ['direct', 'async'])
def test_similarity_wait_and_body_share_the_original_deadline(warming, monkeypatch, mode):
    from tests._helpers.deadlines import wait_with_clock

    clock, budgets, waits = [100.0], [], []
    release = threading.Event()

    def wait_ready(remaining):
        waits.append(remaining)
        clock[0] += 0.07

    async def wait_ready_async(remaining):
        wait_ready(remaining)

    def observe_budget(futures, timeout):
        budgets.append(timeout)
        return wait_with_clock(futures, clock=clock, timeout=timeout)

    monkeypatch.setattr(protocol, 'TOOL_TIMEOUT_SEC', 0.1)
    monkeypatch.setattr(tool_runtime.time, 'perf_counter', lambda: clock[0])
    monkeypatch.setattr(tool_runtime, 'wait', observe_budget)
    monkeypatch.setattr(content_access, 'wait_similarity_ready', wait_ready)
    monkeypatch.setattr(content_access, 'wait_similarity_ready_async', wait_ready_async)

    def dispatch():
        return tool_runtime.run_mcp_tool('remember', None, lambda: release.wait(3))

    async def scenario():
        import anyio

        async def execute(_ctx):
            return await anyio.to_thread.run_sync(dispatch)

        return await tool_requests.ToolRequestMiddleware()(
            SimpleNamespace(method='tools/call', params={'name': 'remember', 'arguments': {
                'content': 'waits', 'model': None}}), execute)

    try:
        with pytest.raises(MCPError) as exc:
            asyncio.run(scenario()) if mode == 'async' else dispatch()
        assert exc.value.code == MCP_TOOL_TIMEOUT_ERROR_CODE
        assert waits == pytest.approx([0.1]), 'middleware and guard must not wait twice'
        assert budgets == pytest.approx([0.03])
    finally:
        release.set()


def test_the_similarity_wait_gets_only_what_is_left_of_the_deadline(monkeypatch):
    """The wait spends the call's one deadline: it is given what is left of it, never a fresh full budget."""
    clock, waits = [100.0], []

    class Waited(Exception):
        pass

    def tick():
        # Each reading of the clock is a millisecond later than the one before.
        clock[0] += .001
        return clock[0]

    def wait_ready(remaining):
        waits.append(remaining)
        raise Waited

    monkeypatch.setattr(protocol, 'TOOL_TIMEOUT_SEC', 0.1)
    monkeypatch.setattr(tool_runtime, 'time', SimpleNamespace(perf_counter=tick))
    monkeypatch.setattr(content_access, 'wait_similarity_ready', wait_ready)
    with pytest.raises(Waited):
        tool_runtime.run_mcp_tool('remember', None, lambda: pytest.fail('the body ran before the wait'))
    assert len(waits) == 1
    assert 0 < waits[0] < 0.1


@pytest.mark.parametrize('mode', ['direct', 'async'])
def test_disabled_hints_never_wait_for_a_query_encoder(warming, monkeypatch, mode):
    from dataclasses import replace

    config = warming.serving.config()
    config = replace(config, memory=replace(config.memory, similar_memory_hints=False))
    monkeypatch.setattr(warming.serving, 'config', lambda: config)
    monkeypatch.setattr(warming.serving.readiness, 'wait', lambda _step: pytest.fail('disabled hints waited'))
    assert not warming.serving.similarity_warmup_pending()
    if mode == 'direct':
        content_access.wait_similarity_ready(30)
    else:
        with monkeypatch.context() as patch:
            patch.setattr(content_access.asyncio, 'sleep', lambda _step: pytest.fail('disabled hints waited'))
            asyncio.run(content_access.wait_similarity_ready_async(30))
    assert not warming.invoked.is_set()


def test_optional_wait_never_starts_an_unstarted_coordinator(monkeypatch):
    configured_server(_BASIC_TOML)
    serving = lifecycle.get_context()
    monkeypatch.setattr(serving.readiness, 'begin', lambda: pytest.fail('request began warm-up'))
    monkeypatch.setattr(serving.readiness, 'wait', lambda _step: pytest.fail('unstarted coordinator waited'))
    monkeypatch.setattr(model_residency, 'make_embedder', lambda **_kw: pytest.fail('request loaded a model'))
    assert not serving.similarity_warmup_pending()
    content_access.wait_similarity_ready(30)
    asyncio.run(content_access.wait_similarity_ready_async(30))
