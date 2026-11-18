"""Serving owns compatible embedding views; builds own independent sessions."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from types import SimpleNamespace

import pytest

from daecore.inference import profile, providers
from daecore.inference.model import registry
from daecore.inference.roles import embedding
from daecore.retrieval.embedders import make_embedder
from daecore.server import lifecycle
from tests._helpers.memory_capacity import capacity
from tests._helpers.serving_index import config_for_index


@pytest.fixture
def serving(tmp_path, monkeypatch):
    encoders = []
    active = [profile.profile_for_mode('cpu')]
    monkeypatch.setattr(profile, 'placement', lambda role: active[0].placement(role))
    monkeypatch.setattr(providers, 'placement', lambda role: active[0].placement(role))
    monkeypatch.setattr(registry, 'register_embed_model', lambda *_a, **_kw: str(tmp_path))

    class Encoder:
        def __init__(self, spec, **kwargs):
            self.model = self
            self.providers = list(kwargs['providers'])
            self.closed = 0
            encoders.append(self)

        def get_providers(self):
            return self.providers

        def tokenize(self, texts, **kwargs):
            return [SimpleNamespace(attention_mask=[1] * len(text)) for text in texts]

        def device_memory(self):
            return capacity(16 << 30)

        def embed(self, texts, **kwargs):
            return iter(texts)

        def close(self):
            self.closed += 1

    monkeypatch.setattr(embedding, '_RoleEncoder', Encoder)
    context = lifecycle.ServingContext(config_for_index(tmp_path / 'index.db'))
    yield context, active, encoders
    context.close()


@pytest.mark.parametrize('mode, count', [('cpu', 1), ('cuda', 1), ('vulkan', 2)])
@pytest.mark.parametrize('order', ['query', 'watcher', 'concurrent'])
def test_serving_routes_share_only_matching_placements(serving, mode, count, order):
    context, active, encoders = serving
    active[0] = profile.profile_for_mode(mode)
    if order == 'concurrent':
        with ThreadPoolExecutor(max_workers=2) as pool:
            query_future = pool.submit(context._get_model)
            watcher_future = pool.submit(context._resident_delta_embedder)
            query, watcher = query_future.result(timeout=5), watcher_future.result(timeout=5)
    else:
        methods = [context._get_model, context._resident_delta_embedder]
        if order == 'watcher':
            methods.reverse()
        for method in methods:
            method()
        query, watcher = context._get_model(), context._resident_delta_embedder()
    assert len(encoders) == count
    assert (query.execution_identity == watcher.execution_identity) is (count == 1)
    assert query._geometry is not watcher._geometry
    assert list(query.embed(['question'], input_role='query')) == ['question']
    assert list(watcher.embed(['passage'])) == ['passage']
    context.close()
    assert [encoder.closed for encoder in encoders] == [1] * count


def test_build_session_does_not_borrow_from_serving(serving):
    context, _active, encoders = serving
    query = context._get_model()
    build = make_embedder(providers=['CPUExecutionProvider'])
    assert len(encoders) == 2
    assert query.execution_identity != build.execution_identity
    build.close()
    assert encoders[0].closed == 0 and encoders[1].closed == 1
    assert list(query.embed(['still live'])) == ['still live']


def test_realization_name_is_part_of_the_sharing_contract(serving):
    context, active, encoders = serving
    context._get_model()
    active[0] = replace(active[0], placements=tuple(
        replace(p, realization='another-qualified-realization')
        if p.role is profile.ModelRole.CORPUS_EMBEDDING else p
        for p in active[0].placements
    ))
    context._resident_delta_embedder()
    assert len(encoders) == 2


def test_refused_corpus_role_detaches_only_its_view(serving, monkeypatch):
    context, _active, encoders = serving
    query, watcher = context._get_model(), context._resident_delta_embedder()
    identity = query.execution_identity
    monkeypatch.setattr(profile, 'should_attempt', lambda _role: False)
    with pytest.raises(profile.ResidencyRefused):
        context._resident_delta_embedder()
    assert watcher.execution_identity is None
    assert query.execution_identity == identity
    assert encoders[0].closed == 0
    monkeypatch.setattr(profile, 'should_attempt', lambda _role: True)
    assert context._resident_delta_embedder().execution_identity == identity
    assert len(encoders) == 1


def test_failed_placement_retirement_stays_owned_until_shutdown(serving, monkeypatch):
    context, active, encoders = serving
    previous = context._resident_delta_embedder()
    close = previous.close
    attempts = []

    def close_once_available():
        attempts.append(True)
        if len(attempts) == 1:
            raise RuntimeError('release unavailable')
        close()

    monkeypatch.setattr(previous, 'close', close_once_available)
    active[0] = profile.profile_for_mode('cuda')
    with pytest.raises(RuntimeError, match='release unavailable'):
        context._resident_delta_embedder()
    context.close()
    assert [encoder.closed for encoder in encoders] == [1, 1]
