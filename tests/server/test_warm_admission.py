"""Cold model work stays outside tool deadlines and preserves its refusals."""
from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest
from mcp.shared.exceptions import MCPError

from daecore.relay_support import protocol
from daecore.server import content_access, lifecycle, model_residency, tool_runtime
from daecore.server.tool_codes import MCP_TOOL_WARMING_ERROR_CODE
from tests._helpers.reranking import RerankerSession
from tests._helpers.serving_index import create_index
from tests._server_test_helpers import _BASIC_TOML, configured_server


@pytest.mark.parametrize('blocked_component', ['embedder', 'embedder-prime', 'reranker', 'completion'])
def test_recall_admission_uses_completed_model_execution_and_health_stays_available(
    monkeypatch, tmp_path, blocked_component,
):
    from daecore.inference import profile, providers
    from daecore.inference.model import assets, registry
    from daecore.inference.roles import lora_reranker

    configured_server(_BASIC_TOML)
    base = lifecycle.get_context().config().index_path
    create_index(base)
    serving = lifecycle.get_context()
    entered, release = threading.Event(), threading.Event()
    native_threads = []

    def block(component):
        native_threads.append(threading.current_thread().name)
        if component == blocked_component:
            entered.set()
            assert release.wait(5)

    class Embedder:
        def embed(self, texts, **_kwargs):
            block('embedder-prime')
            return [[0.0] * 768 for _ in texts]

    def construct(**_kwargs):
        block('embedder')
        return Embedder()

    class Reranker(RerankerSession):
        def rerank(self, _query, passages, **_kwargs):
            block('reranker')
            return [0.5] * len(passages)

    monkeypatch.setenv('DAECORE_RERANK_MODE', 'replace')
    monkeypatch.setattr(protocol, 'TOOL_TIMEOUT_SEC', 3.0)
    monkeypatch.delenv('DAECORE_AUTO_REFRESH_ON_STALE', raising=False)
    monkeypatch.setattr(profile, 'active_profile', lambda *_a, **_k: profile.ActiveProfile(profile.FLOOR_PROFILE, 'record', None, None))
    monkeypatch.setattr(assets, 'bundle_ready', lambda _bundle: True)
    monkeypatch.setattr(registry, 'register_embed_model', lambda *_args, **_kwargs: None)
    monkeypatch.setattr(model_residency, 'make_embedder', construct)
    monkeypatch.setattr(model_residency, 'query_path_providers', lambda: ['CPUExecutionProvider'])
    monkeypatch.setattr(profile, 'placement', lambda _role: SimpleNamespace(served=True, detail='test profile', realization='fixture'))
    monkeypatch.setattr(providers, 'rerank_providers', lambda: ['CPUExecutionProvider'])
    monkeypatch.setattr(lora_reranker, 'make_reranker', lambda **_kwargs: Reranker())
    if blocked_component == 'completion':
        warm = serving.warm

        def finish_later():
            warm()
            entered.set()
            assert release.wait(5)

        monkeypatch.setattr(serving, 'warm', finish_later)
    serving.readiness.begin()
    executions = []

    def recall():
        return tool_runtime.run_mcp_tool(
            'recall', None, lambda: executions.append(threading.current_thread().name),
            content_readiness=True,
        )

    with ThreadPoolExecutor(1) as clients:
        try:
            assert entered.wait(5)
            if blocked_component == 'completion':
                assert serving.is_warm()
                monkeypatch.setattr(protocol, 'TOOL_TIMEOUT_SEC', 60.0)
                clients.submit(recall).result(1)
                import asyncio

                asyncio.run(asyncio.wait_for(
                    content_access.wait_content_path_ready_async(60), timeout=1,
                ))
            else:
                with pytest.raises(MCPError) as caught:
                    clients.submit(recall).result(1)
                assert caught.value.data['models_warming'] is True
                assert caught.value.data['retryable'] is True
                assert caught.value.data['cold_component'] == (
                    'reranker' if blocked_component == 'reranker' else 'recall-path'
                )
                assert not executions
            health = clients.submit(
                tool_runtime.run_mcp_tool, 'health', None, serving.snapshot,
            ).result(1)
            assert not health.stopping
            assert not serving.readiness.snapshot().terminal
        finally:
            release.set()
    assert serving.readiness.wait(5).ready
    recall()
    assert len(executions) == (2 if blocked_component == 'completion' else 1)
    assert executions[0] not in native_threads


def test_preparation_refusal_after_admission_keeps_its_structured_retry(monkeypatch):
    from daecore.inference.model.registry import ModelStagingInProgress

    monkeypatch.setattr(protocol, 'TOOL_TIMEOUT_SEC', 3.0)

    def body():
        raise ModelStagingInProgress('model preparation is busy')

    with pytest.raises(MCPError) as caught:
        tool_runtime.run_mcp_tool('recall', None, body, content_readiness=True)
    error = caught.value
    assert error.code == MCP_TOOL_WARMING_ERROR_CODE
    assert error.data['models_staging'] is True
    assert error.data['retryable'] is True
    assert error.data['retry_after_sec'] > 5
    assert error.data['detail'] == 'model preparation is busy'


def test_missing_bundle_refuses_direct_embedding_without_construction_or_download(monkeypatch):
    from daecore import paths
    from daecore.inference.model import assets

    configured_server(_BASIC_TOML)
    serving = lifecycle.get_context()
    monkeypatch.setattr(model_residency, 'make_embedder', lambda **_kwargs: pytest.fail('construction after refusal'))
    with pytest.raises(assets.ModelAssetsReadOnly):
        serving.embed('unprepared query')
    assert not serving.snapshot().embedder_resident
    assert not paths.models_home().exists()


def _gpu_dead_cpu_served(monkeypatch, *, cpu_entered=None, cpu_gate=None, cpu_runs_on='CPUExecutionProvider'):
    """A CUDA profile whose GPU query model cannot be built, beside fake CPU and rerank models."""
    from daecore.inference import providers
    from daecore.inference.failures import AcceleratorError, FailureEvidence
    from daecore.inference.model import assets, registry
    from daecore.inference.roles import lora_reranker
    from daecore.model_ids import EMBEDDER_MODEL_ID
    from tests._helpers.execution_profile import write_execution_profile

    configured_server(_BASIC_TOML)
    write_execution_profile('cuda')
    create_index(lifecycle.get_context().config().index_path)
    built = []

    class CpuEmbedder:
        input_spec = SimpleNamespace(model_id=EMBEDDER_MODEL_ID)
        execution_identity = ('cpu-session', 1)
        closed = False

        def __init__(self):
            self.seen = []
            self.realized_provider = cpu_runs_on

        def embed(self, texts, **_kwargs):
            self.seen.extend(texts)
            return [[0.0] * 768 for _ in texts]

        def close(self):
            self.closed = True

    def construct(*, providers, **_kwargs):
        if providers[0] != 'CPUExecutionProvider':
            raise AcceleratorError('gpu_worker_failed', provider='CUDAExecutionProvider', operation='create_session',
                                   evidence=FailureEvidence(scope='worker', worker_generation=1, attempt_id='a-1'))
        if cpu_entered is not None:
            cpu_entered.set()
        if cpu_gate is not None:
            assert cpu_gate.wait(10)
        view = CpuEmbedder()
        built.append(view)
        return view

    class Reranker(RerankerSession):
        def rerank(self, _query, passages, **_kwargs):
            return [0.5] * len(passages)

    monkeypatch.delenv('DAECORE_AUTO_REFRESH_ON_STALE', raising=False)
    monkeypatch.setattr(assets, 'bundle_ready', lambda _bundle: True)
    monkeypatch.setattr(registry, 'register_embed_model', lambda *_args, **_kwargs: None)
    monkeypatch.setattr(model_residency, 'make_embedder', construct)
    monkeypatch.setattr('daecore.retrieval.embedders.make_embedder', construct)
    monkeypatch.setattr(providers, 'rerank_providers', lambda: ['CUDAExecutionProvider', 'CPUExecutionProvider'])
    monkeypatch.setattr(lora_reranker, 'make_reranker', lambda **_kwargs: Reranker())
    return built


def test_a_service_starting_with_its_gpu_query_route_dead_warms_on_cpu_and_recalls_whole(monkeypatch):
    from daecore.inference.profile import ModelRole
    from daecore.inference.role_health import ROLE_HEALTH
    from daecore.server.tools import recall as recall_tools
    from tests._server_test_helpers import text_of

    built = _gpu_dead_cpu_served(monkeypatch)
    serving = lifecycle.get_context()
    serving.readiness.begin()
    assert serving.readiness.wait(10).ready
    assert serving.cold_component() is None, 'the CPU query model serving counts as warm'
    assert serving.model_serving().query_fallback == ('fp32-cpu', 'CPUExecutionProvider')
    body = text_of(recall_tools.recall('rollback runbook', ctx=None))
    assert 'corpus_embedder_unavailable' not in body and 'lexical relevance only' not in body
    assert len(built) == 1 and any('rollback runbook' in text for text in built[0].seen), 'the CPU view embedded it'
    evidence = ROLE_HEALTH.evidence(ModelRole.QUERY_EMBEDDING)
    assert evidence.failure_on('CUDAExecutionProvider').code == 'gpu_worker_failed'


def test_shutdown_waits_for_a_fallback_build_and_closes_the_view_it_built(monkeypatch):
    entered, gate = threading.Event(), threading.Event()
    built = _gpu_dead_cpu_served(monkeypatch, cpu_entered=entered, cpu_gate=gate)
    serving = lifecycle.get_context()
    # A query is judged against the generation served, as recall opens it first.
    assert serving.searcher() is not None
    outcome = []

    def query():
        with serving.request():
            outcome.append(serving.embed('a query'))

    attempt = threading.Thread(target=query, daemon=True)
    attempt.start()
    assert entered.wait(10), 'the fallback build started'
    threading.Timer(0.3, gate.set).start()
    serving.close(timeout=10)
    attempt.join(10)
    assert outcome and outcome[0][0][0] == 'a query', 'the query waiting on the build was served first'
    assert len(built) == 1 and built[0].closed, 'shutdown closes the view the build published'


def test_a_fallback_that_fails_keeps_the_gpu_routes_own_cause_in_health(monkeypatch):
    from daecore.inference.profile import ModelRole
    from daecore.inference.role_health import ROLE_HEALTH
    from daecore.server.reads.degradation import CORPUS_EMBEDDER_UNAVAILABLE, embed_query_or_degrade

    _gpu_dead_cpu_served(monkeypatch, cpu_runs_on='AnotherExecutionProvider')
    assert lifecycle.get_context().searcher() is not None
    assert embed_query_or_degrade('rollback runbook')[1] == CORPUS_EMBEDDER_UNAVAILABLE
    evidence = ROLE_HEALTH.evidence(ModelRole.QUERY_EMBEDDING)
    assert evidence.failure_on('CUDAExecutionProvider').code == 'gpu_worker_failed'
    assert evidence.failure_on('CPUExecutionProvider').code == 'gpu_provider_failed'
