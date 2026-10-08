"""A new index must never move cold native model work into a timed request."""
import threading

import pytest
from mcp.shared.exceptions import MCPError

from daecore.server import lifecycle, model_residency, tool_runtime
from daecore.server.reads.recall import search_channels
from daecore.server.scoping import CorpusWorkspaceSelection
from daecore.server.tool_codes import MCP_TOOL_WARMING_ERROR_CODE
from daecore.storage.index import chunk_projection, connections
from daecore.storage.index import generations as gens
from tests._helpers.chunks import make_chunk, project_chunks
from tests._helpers.serving_index import create_index
from tests._server_test_helpers import _BASIC_TOML, configured_server


@pytest.mark.usefixtures('generation_publication_authority')
def test_generation_replacement_warms_off_the_request_thread(monkeypatch, tmp_path):
    from types import SimpleNamespace

    from daecore.inference import profile, providers
    from daecore.inference.model import registry
    from daecore.inference.roles import lora_reranker
    from daecore.memory import write_classifier

    base = tmp_path / 'index.db'
    configured_server(_BASIC_TOML + f'\n[index]\npath = "{base.as_posix()}"\n')
    serving = lifecycle.get_context()
    construction_threads = []
    reopened = threading.Event()

    class Embedder:
        def embed(self, texts, **_kwargs):
            return [[0.0] * 768 for _ in texts]

    class Reranker:
        def rerank(self, _query, passages, **_kwargs):
            return [0.5] * len(passages)

    def construct(**_kwargs):
        construction_threads.append(threading.current_thread().name)
        if len(construction_threads) == 2:
            reopened.set()
        return Reranker()

    def publish():
        path = gens.begin_generation(base)
        create_index(path)
        conn = connections.open_db(path)
        try:
            chunk = project_chunks([make_chunk(
                'anchor evidence', source='docs', source_path='doc.md',
                section_path='anchor', workspace_id='ws-test',
            )], source_name='docs')[0]
            chunk_projection.insert_chunk(conn, chunk=chunk, embedding=[0.0] * 768, now_epoch=1)
            conn.commit()
        finally:
            conn.close()
        gens.commit_generation(base, path)

    monkeypatch.setenv('DAECORE_RERANK_MODE', 'replace')
    monkeypatch.setenv('DAECORE_MCP_TOOL_TIMEOUT_SEC', '3')
    monkeypatch.setenv('DAECORE_MCP_TIMEOUT_HARD_EXIT_SEC', '30')
    monkeypatch.delenv('DAECORE_AUTO_REFRESH_ON_STALE', raising=False)
    monkeypatch.setattr(profile, 'active_profile', lambda *_a, **_k: profile.ActiveProfile(profile.FLOOR_PROFILE, 'record', None, None))
    monkeypatch.setattr(registry, 'embed_bundle', lambda _model: None)
    monkeypatch.setattr(registry, 'register_embed_model', lambda *_args, **_kwargs: None)
    monkeypatch.setattr(model_residency, 'make_embedder', lambda **_kwargs: Embedder())
    monkeypatch.setattr(model_residency, 'query_path_providers', lambda: ['CPUExecutionProvider'])
    monkeypatch.setattr(profile, 'placement', lambda _role: SimpleNamespace(served=True, detail='test profile', realization='fixture'))
    monkeypatch.setattr(providers, 'rerank_providers', lambda: ['CPUExecutionProvider'])
    monkeypatch.setattr(lora_reranker, 'make_reranker', construct)
    monkeypatch.setattr(write_classifier, 'warm_write_classifier', lambda: None)
    publish()
    serving.readiness.begin()
    assert serving.readiness.wait(5).ready
    assert len(construction_threads) == 1
    publish()
    # Admission still sees the old reader as warm. The request itself notices
    # the external generation flip when it acquires its reader.
    assert serving.cold_component() is None

    def query():
        result = search_channels(
            'anchor', [('anchor', [0.0] * 768)], result_type='corpus',
            resolved_scoping=CorpusWorkspaceSelection.pinned('ws-test'),
        )
        assert threading.current_thread().name not in construction_threads, (
            f'a cold reranker opened inside the request: {construction_threads}'
        )
        return result

    with pytest.raises(MCPError) as caught:
        tool_runtime.run_mcp_tool('recall', None, query, content_readiness=True)
    assert caught.value.code == MCP_TOOL_WARMING_ERROR_CODE
    assert caught.value.data['models_warming'] is True
    assert reopened.wait(5)
    assert construction_threads[1] == 'daecore-reranker-warmup'
