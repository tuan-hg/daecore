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
from tests._helpers.serving_index import create_index
from tests._server_test_helpers import _BASIC_TOML, configured_server


@pytest.mark.parametrize('blocked_component', ['embedder', 'embedder-prime', 'reranker', 'completion'])
def test_recall_admission_uses_completed_model_execution_and_health_stays_available(
    monkeypatch, tmp_path, blocked_component,
):
    from daecore.inference import profile, providers
    from daecore.inference.model import assets, registry
    from daecore.inference.roles import lora_reranker
    from daecore.memory import write_classifier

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

    class Reranker:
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
    monkeypatch.setattr(write_classifier, 'warm_write_classifier', lambda: None)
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
