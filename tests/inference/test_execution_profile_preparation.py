"""Preparation proves each distinct route in an accelerated profile."""
from types import SimpleNamespace

import pytest

from daecore.inference import model_preparation as prepare_mod


def test_accelerated_classifier_probes_both_placements_then_classifies_once(
    tmp_path, monkeypatch,
):
    from daecore.inference.roles.classifier import FACETS

    monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'home'))
    staged = tmp_path / 'managed-classifier'
    staged.mkdir()
    events = []

    class _Classifier:
        def classify(self, text):
            events.append(('classify', text))
            return SimpleNamespace(posteriors=dict.fromkeys(FACETS, 0.25))

        def release(self):
            events.append('release')

    monkeypatch.setattr(
        'daecore.inference.roles.classifier_artifacts.stage_classifier_bundle', lambda: staged,
    )
    monkeypatch.setattr(
        'daecore.inference.providers.bulk_classifier_providers',
        lambda: ['WebGpuExecutionProvider', 'CPUExecutionProvider'],
    )
    monkeypatch.setattr(
        'daecore.inference.placement.placement_failure',
        lambda path, providers=None: events.append(tuple(providers or ())),
    )
    def load(providers=None):
        events.append(('load', providers))
        return _Classifier()

    monkeypatch.setattr('daecore.inference.roles.classifier.load_for_preparation', load)

    prepare_mod.prepare_classifier()

    # Both placements are proved in their own processes before the daemon's
    # loader serves one classification here and releases its session. It
    # serves on CPU explicitly: an accelerated serving instance could fall
    # back unnoticed and would answer to the accelerator's incident circuits.
    assert events == [
        ('WebGpuExecutionProvider', 'CPUExecutionProvider'),
        ('CPUExecutionProvider',),
        ('load', ['CPUExecutionProvider']),
        ('classify', 'Daecore model readiness probe.'),
        'release',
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
        'daecore.inference.placement.placement_failure',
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
