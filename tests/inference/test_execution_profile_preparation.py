"""Preparation proves each distinct route in an accelerated profile."""
from types import SimpleNamespace

import pytest

from daecore.inference import model_preparation as prepare_mod


@pytest.fixture
def model_home(monkeypatch, tmp_path):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'home'))
    monkeypatch.delenv('DAECORE_MODELS_HOME', raising=False)
    monkeypatch.delenv('DAECORE_CLASSIFIER_DIR', raising=False)
    monkeypatch.delenv('DAECORE_MODELS_READ_ONLY', raising=False)
    return tmp_path / 'home'


def test_accelerated_classifier_also_probes_the_cpu_write_path(
    tmp_path, monkeypatch,
):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'home'))
    staged = tmp_path / 'managed-classifier'
    staged.mkdir()
    probed = []
    monkeypatch.setattr(
        'daecore.inference.roles.classifier._ensure_classifier_staged', lambda: staged,
    )
    monkeypatch.setattr(
        'daecore.inference.providers.bulk_classifier_providers',
        lambda: ['WebGpuExecutionProvider', 'CPUExecutionProvider'],
    )
    monkeypatch.setattr(
        'daecore.inference.assurance_provider.placement_failure',
        lambda path, providers=None: probed.append(tuple(providers or ())),
    )

    prepare_mod.prepare_classifier()

    assert probed == [
        ('WebGpuExecutionProvider', 'CPUExecutionProvider'),
        ('CPUExecutionProvider',),
    ]


def test_prepare_embedder_probes_cpu_floor(model_home, monkeypatch):
    from daecore.inference.model import registry
    from daecore.inference.roles import embedding

    calls = []

    class _Embedder:
        def embed(self, texts):
            calls.append(tuple(texts))
            return iter(([0.25, -0.5],))

    def create(model_id, *, providers, threads, specific_model_path):
        assert threads > 0
        calls.append((model_id, tuple(providers), specific_model_path))
        return _Embedder()

    monkeypatch.setattr(embedding, 'create_embedder', create)
    monkeypatch.setattr(registry, 'register_embed_model', lambda _model: 'managed')
    monkeypatch.setattr(
        registry, 'get_embed_spec',
        lambda _model: SimpleNamespace(dim=2, unsupported_providers=()),
    )
    prepare_mod.prepare_embedder('release/embedder')
    assert calls == [
        ('release/embedder', ('CPUExecutionProvider',), 'managed'),
        ('Daecore model readiness probe.',),
    ]


def test_prepare_embedder_probes_both_contract_realizations(
    model_home, monkeypatch,
):
    from daecore.inference import providers
    from daecore.inference.model import registry
    from daecore.inference.roles import embedding

    constructed = []

    class _Embedder:
        def embed(self, _texts):
            return iter(([0.25, -0.5],))

    def create(_model_id, *, providers, threads, specific_model_path):
        assert threads > 0
        assert specific_model_path == 'managed'
        constructed.append(tuple(providers))
        return _Embedder()

    monkeypatch.setattr(embedding, 'create_embedder', create)
    monkeypatch.setattr(registry, 'register_embed_model', lambda _model: 'managed')
    monkeypatch.setattr(
        registry, 'get_embed_spec',
        lambda _model: SimpleNamespace(
            dim=2, unsupported_providers=(), onnx_file='model.onnx',
        ),
    )
    monkeypatch.setattr(
        providers, 'embedder_providers',
        lambda: ['WebGpuExecutionProvider', 'CPUExecutionProvider'],
    )
    probed = []
    monkeypatch.setattr(
        'daecore.inference.assurance_provider.placement_failure',
        lambda path, providers=None: probed.append(tuple(providers or ())),
    )
    prepare_mod.prepare_embedder('release/embedder')
    # The accelerated corpus chain is proved by the same placement probe the
    # reranker uses, whichever accelerator leads it.
    assert probed == [('WebGpuExecutionProvider', 'CPUExecutionProvider')]
    assert constructed == [
        ('WebGpuExecutionProvider', 'CPUExecutionProvider'),
        ('CPUExecutionProvider',),
    ]


def test_prepare_embedder_rejects_a_wrong_dimension(model_home, monkeypatch):
    from daecore.inference.model import registry
    from daecore.inference.roles import embedding

    class _Embedder:
        def embed(self, _texts):
            return iter(([0.25],))

    def create(_model_id, *, providers, threads, specific_model_path):
        assert providers == ['CPUExecutionProvider']
        assert threads > 0
        assert specific_model_path == 'managed'
        return _Embedder()

    monkeypatch.setattr(embedding, 'create_embedder', create)
    monkeypatch.setattr(registry, 'register_embed_model', lambda _model: 'managed')
    monkeypatch.setattr(
        registry, 'get_embed_spec',
        lambda _model: SimpleNamespace(dim=2, unsupported_providers=()),
    )
    with pytest.raises(RuntimeError, match='dimension 1, expected 2'):
        prepare_mod.prepare_embedder('release/embedder')
