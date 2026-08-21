"""Shared preparation operation: honest outcomes and functional probes."""
from __future__ import annotations

import contextlib
from pathlib import Path
from types import SimpleNamespace

import pytest

from daecore.inference.model import prepare as prepare_mod
from daecore.inference.model.prepare import (
    PREPARE_DEGRADED,
    PREPARE_FAILED,
    PREPARE_READY,
    prepare_models,
)


@pytest.fixture
def model_home(monkeypatch, tmp_path):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'home'))
    monkeypatch.delenv('DAECORE_MODELS_HOME', raising=False)
    monkeypatch.delenv('DAECORE_CLASSIFIER_DIR', raising=False)
    monkeypatch.delenv('DAECORE_MODELS_READ_ONLY', raising=False)
    return tmp_path / 'home'


@pytest.fixture
def config():
    return SimpleNamespace(
        embedder_model='Alibaba-NLP/gte-modernbert-base',
        reranker_model='daecore/gte-reranker-modernbert',
    )


def test_prepare_models_reports_full_readiness(model_home, config, monkeypatch):
    monkeypatch.setattr(prepare_mod, 'prepare_embedder', lambda model_id: None)
    monkeypatch.setattr(prepare_mod, 'prepare_reranker', lambda model_id: None)
    monkeypatch.setattr(prepare_mod, 'prepare_classifier', lambda: None)
    result = prepare_models(config)
    assert result.state == PREPARE_READY
    assert [outcome.state for outcome in result.roles] == [PREPARE_READY] * 3


def test_embedder_failure_fails_the_run_and_stops(model_home, config, monkeypatch):
    def boom(model_id):
        raise RuntimeError('download refused')

    touched = []
    monkeypatch.setattr(prepare_mod, 'prepare_embedder', boom)
    monkeypatch.setattr(
        prepare_mod, 'prepare_reranker', lambda model_id: touched.append('reranker'),
    )
    result = prepare_models(config)
    assert result.state == PREPARE_FAILED
    assert [outcome.role for outcome in result.roles] == ['embedder']
    assert 'download refused' in result.roles[0].detail
    assert touched == [], 'a failed required embedder must stop the run'


def test_provider_unavailable_reranker_is_supported_degradation(
    model_home, config, monkeypatch,
):
    from daecore.inference.lora_reranker import RerankerProviderUnavailable

    def unavailable(model_id):
        raise RerankerProviderUnavailable('CUDAExecutionProvider is unavailable')

    monkeypatch.setattr(prepare_mod, 'prepare_embedder', lambda model_id: None)
    monkeypatch.setattr(prepare_mod, 'prepare_reranker', unavailable)
    monkeypatch.setattr(prepare_mod, 'prepare_classifier', lambda: None)
    result = prepare_models(config)
    assert result.state == PREPARE_DEGRADED
    by_role = {outcome.role: outcome for outcome in result.roles}
    assert by_role['reranker'].state == PREPARE_DEGRADED
    assert 'fusion-only' in by_role['reranker'].detail
    assert by_role['classifier'].state == PREPARE_READY


def test_other_reranker_failure_is_a_failure_not_a_degradation(
    model_home, config, monkeypatch,
):
    def boom(model_id):
        raise RuntimeError('scores were non-finite')

    monkeypatch.setattr(prepare_mod, 'prepare_embedder', lambda model_id: None)
    monkeypatch.setattr(prepare_mod, 'prepare_reranker', boom)
    monkeypatch.setattr(prepare_mod, 'prepare_classifier', lambda: None)
    result = prepare_models(config)
    assert result.state == PREPARE_FAILED
    by_role = {outcome.role: outcome for outcome in result.roles}
    assert by_role['reranker'].state == PREPARE_FAILED
    assert by_role['classifier'].state == PREPARE_READY


def test_classifier_failure_degrades_but_names_its_cause(
    model_home, config, monkeypatch,
):
    def boom():
        raise RuntimeError('checksum mismatch on model.onnx')

    monkeypatch.setattr(prepare_mod, 'prepare_embedder', lambda model_id: None)
    monkeypatch.setattr(prepare_mod, 'prepare_reranker', lambda model_id: None)
    monkeypatch.setattr(prepare_mod, 'prepare_classifier', boom)
    result = prepare_models(config)
    assert result.state == PREPARE_DEGRADED
    classifier = result.roles[-1]
    assert classifier.state == PREPARE_DEGRADED
    assert 'checksum mismatch' in classifier.detail


def test_a_broken_failure_classifier_reports_the_original_fault(
    model_home, config, monkeypatch,
):
    # `classify_failure` raising must neither mask the role's real failure
    # nor leave the outcome unbound (an UnboundLocalError escaping the run).
    # Breaking the exception type the reranker classifier isinstance-checks
    # makes that classifier itself raise on entry.
    from daecore.inference import lora_reranker

    def boom(model_id):
        raise RuntimeError('the real fault')

    monkeypatch.setattr(prepare_mod, 'prepare_embedder', lambda model_id: None)
    monkeypatch.setattr(prepare_mod, 'prepare_reranker', boom)
    monkeypatch.setattr(prepare_mod, 'prepare_classifier', lambda: None)
    monkeypatch.setattr(
        lora_reranker, 'RerankerProviderUnavailable', object(),  # not a type
    )
    result = prepare_models(config)
    by_role = {outcome.role: outcome for outcome in result.roles}
    assert by_role['reranker'].state == PREPARE_FAILED
    assert 'the real fault' in by_role['reranker'].detail
    assert by_role['classifier'].state == PREPARE_READY, 'the run continues'


def test_prepare_models_refuses_disallowed_ids_before_any_work(
    model_home, monkeypatch,
):
    config = SimpleNamespace(
        embedder_model='evil/typosquat',
        reranker_model='daecore/gte-reranker-modernbert',
    )
    monkeypatch.setattr(
        prepare_mod, 'prepare_embedder',
        lambda model_id: (_ for _ in ()).throw(AssertionError('must not run')),
    )
    with pytest.raises(ValueError):
        prepare_models(config)


def test_prepare_models_reports_every_outcome_through_the_observer(
    model_home, config, monkeypatch,
):
    # The observer is presentation only: it wraps each role and receives the
    # classified outcome — no exception may escape into it, so a renderer can
    # end its row with the glyph the outcome earned.
    def boom(model_id):
        raise RuntimeError('digest mismatch')

    monkeypatch.setattr(prepare_mod, 'prepare_embedder', lambda model_id: None)
    monkeypatch.setattr(prepare_mod, 'prepare_reranker', boom)
    monkeypatch.setattr(prepare_mod, 'prepare_classifier', lambda: None)
    seen: list[tuple[str, str]] = []

    @contextlib.contextmanager
    def observe(role, detail):
        received = []
        yield received.append
        seen.append((role, received[0].state))

    result = prepare_models(config, observe=observe)
    assert result.state == PREPARE_FAILED
    assert seen == [
        ('embedder', PREPARE_READY),
        ('reranker', PREPARE_FAILED),
        ('classifier', PREPARE_READY),
    ]


def test_custom_classifier_dir_is_probed_when_onnx_shaped(
    model_home, monkeypatch, tmp_path,
):
    # A bring-your-own ONNX bundle gets the same functional probe the managed
    # bundle gets; resolution alone must not read as a completed probe.
    override = tmp_path / 'byo-classifier'
    override.mkdir()
    (override / 'model.onnx').write_bytes(b'graph')
    monkeypatch.setenv('DAECORE_CLASSIFIER_DIR', str(override))
    monkeypatch.setattr('daecore.inference.classifier.available', lambda: True)
    monkeypatch.setattr(
        'daecore.inference.assurance_provider._probe_onnx_graph',
        lambda path: False,
    )
    with pytest.raises(RuntimeError, match='functional probe'):
        prepare_mod.prepare_classifier()


def test_managed_classifier_bundle_gets_the_functional_probe(
    model_home, monkeypatch, tmp_path,
):
    # Byte identity cannot prove a session still constructs after a runtime
    # change: the managed bundle's staged graph gets the same functional
    # probe as the bring-your-own path, and a probe failure must surface.
    staged = tmp_path / 'managed-classifier'
    staged.mkdir()
    probed: list[Path] = []
    monkeypatch.setattr(
        'daecore.inference.classifier._ensure_classifier_staged', lambda: staged,
    )
    monkeypatch.setattr(
        'daecore.inference.assurance_provider._probe_onnx_graph',
        lambda path: probed.append(path) or False,
    )
    with pytest.raises(RuntimeError, match='classifier functional probe failed'):
        prepare_mod.prepare_classifier()
    assert probed == [staged / 'model.onnx']


def test_prepare_reranker_probes_the_exact_serving_session(model_home, monkeypatch):
    # The probe must construct the session shape the searcher serves from —
    # the resolved provider chain, never the CPU default (which would leave
    # the GPU-first session to pay its cold start on the first live query) —
    # and execute a real full-envelope rerank at the serving batch size.
    from daecore.inference import lora_reranker, providers

    calls: dict[str, object] = {}

    class _Instance:
        batch_size = 4

        def warmup_inputs(self, *, batch_size):
            calls['warmup_batch'] = batch_size
            return 'q', [f'p{i}' for i in range(batch_size)]

        def rerank(self, query, passages, *, batch_size):
            calls['rerank'] = (query, len(passages), batch_size)
            return [0.5] * len(passages)

    def construct(*, model_id, providers):
        calls['constructed'] = (model_id, tuple(providers))
        return _Instance()

    monkeypatch.setattr(
        providers, 'rerank_providers',
        lambda: ['DmlExecutionProvider', 'CPUExecutionProvider'],
    )
    monkeypatch.setattr(lora_reranker, 'make_reranker', construct)
    prepare_mod.prepare_reranker('daecore/gte-reranker-modernbert')
    assert calls['constructed'] == (
        'daecore/gte-reranker-modernbert',
        ('DmlExecutionProvider', 'CPUExecutionProvider'),
    )
    assert calls['warmup_batch'] == 4
    assert calls['rerank'] == ('q', 4, 4)


def test_prepare_reranker_rejects_non_finite_probe_scores(model_home, monkeypatch):
    from daecore.inference import lora_reranker, providers

    class _Instance:
        batch_size = 2

        def rerank(self, query, passages, *, batch_size):
            return [float('nan')] * len(passages)

    monkeypatch.setattr(providers, 'rerank_providers', lambda: ['CPUExecutionProvider'])
    monkeypatch.setattr(lora_reranker, 'make_reranker', lambda **_kw: _Instance())
    with pytest.raises(RuntimeError, match='invalid scores'):
        prepare_mod.prepare_reranker('daecore/gte-reranker-modernbert')


def test_prepare_embedder_executes_one_finite_dimension_checked_probe(
    model_home, monkeypatch,
):
    from daecore.inference import lora_embedder

    calls = []

    class _Embedder:
        def embed(self, texts):
            calls.append(tuple(texts))
            return iter(([0.25, -0.5],))

    monkeypatch.setattr(lora_embedder, 'LORA_EMBED_DIM', 2)
    monkeypatch.setattr(lora_embedder, 'LoraOnnxEmbedder', _Embedder)
    prepare_mod.prepare_embedder('daecore/probe-test')
    assert calls == [('Daecore model readiness probe.',)]


def test_prepare_embedder_rejects_a_wrong_dimension(model_home, monkeypatch):
    from daecore.inference import lora_embedder

    class _Embedder:
        def embed(self, _texts):
            return iter(([0.25],))

    monkeypatch.setattr(lora_embedder, 'LORA_EMBED_DIM', 2)
    monkeypatch.setattr(lora_embedder, 'LoraOnnxEmbedder', _Embedder)
    with pytest.raises(RuntimeError, match='dimension 1, expected 2'):
        prepare_mod.prepare_embedder('daecore/probe-test')


def test_prepare_native_reranker_executes_the_public_probe(model_home, monkeypatch):
    from fastembed.rerank import cross_encoder

    calls = []

    class _Reranker:
        def __init__(self, model_id):
            calls.append(('construct', model_id))

        def rerank(self, query, passages, *, batch_size):
            calls.append(('rerank', query, len(passages), batch_size))
            return [0.5] * len(passages)

    monkeypatch.setattr(cross_encoder, 'TextCrossEncoder', _Reranker)
    prepare_mod.prepare_reranker('BAAI/bge-reranker-base')
    assert calls[0] == ('construct', 'BAAI/bge-reranker-base')
    assert calls[1][0] == 'rerank'


def test_prepare_models_preserves_legacy_assets_for_offline_rollback(
    model_home, config, monkeypatch,
):
    legacy = model_home / 'models' / 'staged' / 'legacy-model'
    legacy.mkdir(parents=True)
    graph = legacy / 'model.onnx'
    graph.write_bytes(b'rollback bytes')
    marker = model_home / 'warm-state.json'
    marker.write_text('{}', encoding='utf-8')
    monkeypatch.setattr(prepare_mod, 'prepare_embedder', lambda _model_id: None)
    monkeypatch.setattr(prepare_mod, 'prepare_reranker', lambda _model_id: None)
    monkeypatch.setattr(prepare_mod, 'prepare_classifier', lambda: None)

    assert prepare_models(config).state == PREPARE_READY
    assert graph.read_bytes() == b'rollback bytes'
    assert marker.is_file()
