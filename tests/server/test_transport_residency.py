"""HTTP health reports actual model readiness, including failed preparation."""
from types import SimpleNamespace

import pytest

from daecore.server import lifecycle, model_residency
from tests._helpers.serving_index import create_index


@pytest.mark.parametrize('outcome', ['unavailable', 'failed', 'ready'])
def test_classifier_residency_requires_a_successful_warmup(health, outcome):
    import json
    import subprocess
    import sys

    # The classifier is intentionally process-wide, also serving direct store
    # callers. Exercise a fresh process instead of resetting private model flags.
    result = subprocess.run(
        [sys.executable, '-c',
         'from tests.server.test_transport_residency import classifier_probe; '
         f'classifier_probe({outcome!r})'],
        capture_output=True, text=True, timeout=20,
    )
    assert result.returncode == 0, result.stderr
    evidence = json.loads(result.stdout)
    assert evidence['before']['model_residency']['write_classifier'] is False
    assert evidence['after']['model_residency'] == {
        'embedder': False, 'reranker': False, 'searcher': False,
        'write_classifier': outcome == 'ready',
    }
    assert evidence['after']['models_warm'] is False
    assert evidence['attempts'] == ([] if outcome == 'unavailable' else ['warmup'])


def classifier_probe(outcome):
    import asyncio
    import json

    import httpx

    from daecore.daemon.attachments import AttachmentRegistry, install_registry
    from daecore.inference import providers
    from daecore.inference.roles import classifier
    from daecore.memory import write_classifier
    from daecore.server import application
    from tests.server._auth_support import ticket_header

    registry = install_registry(AttachmentRegistry())
    registry.install_attach_token('classifier-test')
    app = application.mcp.streamable_http_app()
    attempts = []

    class Classifier:
        def classify(self, text):
            attempts.append(text)
            if outcome == 'failed':
                raise RuntimeError('classifier execution failed')

    async def read():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='http://localhost') as client:
            response = await client.get('/health', headers=ticket_header(registry, 'classifier-test'))
            assert response.status_code == 200
            return response.json()

    classifier.load_default = lambda **_kwargs: None if outcome == 'unavailable' else Classifier()
    providers.write_classifier_providers = lambda: ['CPUExecutionProvider']
    before = asyncio.run(read())
    write_classifier.warm_write_classifier()
    after = asyncio.run(read())
    lifecycle.close_serving()
    print(json.dumps({'before': before, 'after': after, 'attempts': attempts}))


def test_health_distinguishes_open_resources_from_completed_recall_warmup(health, monkeypatch):
    from daecore.inference import profile, providers
    from daecore.inference.model import assets, registry
    from daecore.inference.roles import classifier, lora_reranker

    base, read = health
    create_index(base)
    serving = lifecycle.get_context()

    class Embedder:
        def embed(self, texts, **_kwargs):
            return [[0.0] * 768 for _ in texts]

    class Reranker:
        def rerank(self, _query, passages, **_kwargs):
            return [0.5] * len(passages)

    monkeypatch.setenv('DAECORE_RERANK_MODE', 'replace')
    monkeypatch.delenv('DAECORE_AUTO_REFRESH_ON_STALE', raising=False)
    monkeypatch.setattr(profile, 'active_profile', lambda *_a, **_k: profile.ActiveProfile(profile.FLOOR_PROFILE, 'record', None, None))
    monkeypatch.setattr(assets, 'bundle_ready', lambda _bundle: True)
    monkeypatch.setattr(registry, 'register_embed_model', lambda *_args, **_kwargs: None)
    monkeypatch.setattr(model_residency, 'make_embedder', lambda **_kwargs: Embedder())
    monkeypatch.setattr(model_residency, 'query_path_providers', lambda: ['CPUExecutionProvider'])
    monkeypatch.setattr(profile, 'placement', lambda _role: SimpleNamespace(served=True, detail='test profile', realization='fixture'))
    monkeypatch.setattr(providers, 'rerank_providers', lambda: ['CPUExecutionProvider'])
    monkeypatch.setattr(classifier, 'load_default', lambda **_kwargs: None)
    monkeypatch.setattr(lora_reranker, 'make_reranker', lambda **_kwargs: Reranker())
    def query_residency(snapshot):
        return {name: snapshot['model_residency'][name] for name in ('embedder', 'reranker', 'searcher')}

    assert query_residency(read()) == {'embedder': False, 'reranker': False, 'searcher': False}
    serving.searcher(allow_build=False)
    opened = read()
    assert query_residency(opened) == {
        'embedder': False, 'reranker': False, 'searcher': True,
    }
    serving.embed('opened model')
    opened = read()
    assert opened['model_residency']['embedder'] is True
    assert opened['model_residency']['reranker'] is False
    assert opened['models_warm'] is False
    serving.readiness.begin()
    assert serving.readiness.wait(5).ready
    warmed = read()
    assert warmed['models_warm'] is True
    assert query_residency(warmed) == {
        'embedder': True, 'reranker': True, 'searcher': True,
    }
