"""Read-only status authority: postures, exact readiness, offline purity."""
from __future__ import annotations

import hashlib
from pathlib import Path
from types import SimpleNamespace

import pytest

from daecore.inference.model.assets import ArtifactFile, stage_managed_bundle
from daecore.inference.model_status import (
    POSTURE_MANAGED,
    classifier_status,
    embedder_status,
    model_role_statuses,
    reranker_applicable,
    reranker_status,
)

_DEFAULT_EMBEDDER = 'daecore/embeddinggemma-300m-memory-ft-v2'
_DEFAULT_RERANKER = 'daecore/ettin-150m-memory-reranker-ft-v1'


@pytest.fixture
def model_home(monkeypatch, tmp_path):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'home'))
    monkeypatch.delenv('DAECORE_MODELS_HOME', raising=False)
    monkeypatch.delenv('DAECORE_MODELS_READ_ONLY', raising=False)
    monkeypatch.delenv('HF_HOME', raising=False)
    monkeypatch.delenv('HF_HUB_CACHE', raising=False)
    monkeypatch.delenv('HUGGINGFACE_HUB_CACHE', raising=False)
    monkeypatch.delenv('XDG_CACHE_HOME', raising=False)
    monkeypatch.delenv('FASTEMBED_CACHE_PATH', raising=False)
    return tmp_path / 'home'


@pytest.fixture
def config():
    return SimpleNamespace(
        embedder_model=_DEFAULT_EMBEDDER,
        reranker_model=_DEFAULT_RERANKER,
    )


def _providers(monkeypatch, providers: tuple[str, ...]):
    status = SimpleNamespace(import_error=None, providers=providers)
    monkeypatch.setattr(
        'daecore.inference.accelerator.detect_accelerator_status', lambda: status,
    )
    monkeypatch.setattr(
        'daecore.inference.providers.rerank_providers', lambda: list(providers),
    )


def _artifact(source: str, content: bytes, *, local: str | None = None) -> ArtifactFile:
    return ArtifactFile(
        source_path=source,
        local_path=local or source,
        source_sha256=hashlib.sha256(content).hexdigest(),
        download_bytes=len(content),
    )


def _fake_download(contents: dict[str, bytes]):
    def download(repo_id, filename, *, revision=None, local_dir=None, **_kw):
        target = Path(local_dir) / Path(filename)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(contents[filename])
        return str(target)

    return download


@pytest.mark.parametrize('installed', [False, True])
def test_status_is_offline_and_mutation_free(model_home, config, monkeypatch, configuration_authority, installed) -> None:
    from daecore.classifier_installation import publish_installation

    publish_installation(installed)
    _providers(monkeypatch, ('CPUExecutionProvider',))
    monkeypatch.setattr(
        'huggingface_hub.hf_hub_download',
        lambda *a, **k: (_ for _ in ()).throw(AssertionError('status must not download')),
    )
    records = model_role_statuses(config)
    assert [record.role for record in records] == ['embedder', 'reranker'] + (['classifier'] if installed else [])
    assert not (model_home / 'models').exists(), 'status must not create directories'


def test_managed_embedder_reports_exact_states(model_home, config, monkeypatch) -> None:
    from daecore.inference.model import registry

    contents = {'onnx/model.onnx': b'tiny-graph', 'tokenizer.json': b'tok'}
    spec = registry.EmbedModelSpec(
        model_id=_DEFAULT_EMBEDDER,
        dim=8,
        hf_repo='example/embedder',
        onnx_file='onnx/model.onnx',
        revision='c' * 40,
        content_tokenizer_sha256='d' * 64,
        artifacts=(
            _artifact('onnx/model.onnx', b'tiny-graph'),
            _artifact('tokenizer.json', b'tok'),
        ),
    )
    monkeypatch.setitem(registry.EMBED_MODEL_SPECS, _DEFAULT_EMBEDDER, spec)
    record = embedder_status(config)
    assert record.posture == POSTURE_MANAGED
    assert record.state == 'missing' and not record.ready
    assert record.revision == 'c' * 40
    assert record.expected_download_bytes == len(b'tiny-graph') + len(b'tok')

    monkeypatch.setattr('huggingface_hub.hf_hub_download', _fake_download(contents))
    bundle = registry.embed_bundle(_DEFAULT_EMBEDDER)
    stage_managed_bundle(bundle, quiet=True)
    record = embedder_status(config)
    assert record.ready and record.state == 'verified'
    assert record.location == str(bundle.dir())

    # Same-sized corruption after readiness is exact evidence, not a guess.
    (bundle.dir() / 'tokenizer.json').write_bytes(b'toX')
    record = embedder_status(config)
    assert record.state == 'corrupt' and record.corrupt == ('tokenizer.json',)


def test_reranker_without_a_supported_accelerator_is_not_applicable(
    model_home, config, monkeypatch,
) -> None:
    _providers(monkeypatch, ('CPUExecutionProvider',))
    record = reranker_status(config)
    assert record.posture == POSTURE_MANAGED
    assert record.state == 'not-applicable'
    assert not record.applicable and not record.ready
    assert 'fusion' in record.detail


def test_reranker_reports_the_selected_realization(model_home, config, monkeypatch) -> None:
    _providers(monkeypatch, ('CUDAExecutionProvider', 'CPUExecutionProvider'))
    record = reranker_status(config)
    assert record.applicable
    assert record.realization == 'cuda-fp16'
    assert record.state == 'missing' and not record.ready
    assert record.expected_download_bytes == 307_333_355


def test_reranker_applicability_fails_closed_when_the_chain_breaks(
    model_home, monkeypatch,
) -> None:
    monkeypatch.setattr(
        'daecore.inference.providers.rerank_providers',
        lambda: (_ for _ in ()).throw(RuntimeError('probe broke')),
    )
    assert reranker_applicable(_DEFAULT_RERANKER) is True


def test_reranker_applicability_matches_serving_realizations(monkeypatch) -> None:
    # Applicability follows the serving chain (`rerank_providers`, honoring
    # operator provider intent), so it can never disagree with the
    # realization selection the searcher actually serves from.
    def _with(*providers: str) -> bool:
        monkeypatch.setattr(
            'daecore.inference.providers.rerank_providers',
            lambda: list(providers),
        )
        return reranker_applicable(_DEFAULT_RERANKER)

    assert not _with('CPUExecutionProvider')
    assert _with('WebGpuExecutionProvider', 'CPUExecutionProvider')
    assert _with('CUDAExecutionProvider', 'CPUExecutionProvider')
    # Unregistered ids stay applicable: applicability can never excuse a
    # bundle the registry does not describe.
    monkeypatch.setattr(
        'daecore.inference.providers.rerank_providers',
        lambda: ['CPUExecutionProvider'],
    )
    assert reranker_applicable('custom/cpu-reranker')


def test_an_uninspectable_provider_chain_reports_unknown_not_excused(
    model_home, config, monkeypatch,
) -> None:
    # The chain raising must neither crash the status surface (it feeds the
    # assurance provider's observe) nor read as the documented fusion-only
    # degradation: the role is still required, its provider state unknown.
    monkeypatch.setattr(
        'daecore.inference.providers.rerank_providers',
        lambda: (_ for _ in ()).throw(RuntimeError('probe broke')),
    )
    record = reranker_status(config)
    assert record.state == 'unknown'
    assert record.applicable and not record.ready
    assert 'still required' in record.detail


def test_a_registered_realization_without_a_manifest_reports_not_raises(
    model_home, config, monkeypatch,
) -> None:
    # The RerankBundleSpec dataclass defaults artifacts to (); registering a
    # second spec that keeps the default must degrade to an honest record,
    # never raise out of Doctor's exact model inventory.
    import dataclasses

    from daecore.inference.roles.lora_reranker import RERANK_BUNDLE_SPECS

    _providers(monkeypatch, ('CUDAExecutionProvider', 'CPUExecutionProvider'))
    spec = RERANK_BUNDLE_SPECS[_DEFAULT_RERANKER]
    bare = dataclasses.replace(
        spec,
        artifacts=(),
    )
    monkeypatch.setitem(RERANK_BUNDLE_SPECS, _DEFAULT_RERANKER, bare)
    record = reranker_status(config)
    assert record.state == 'unknown' and not record.ready
    assert 'unusable' in record.detail


def test_missing_download_bytes_cover_only_the_needed_artifacts(
    model_home, config, monkeypatch,
) -> None:
    from daecore.inference.model import registry

    contents = {'onnx/model.onnx': b'graph-of-many-bytes', 'config.json': b'{}'}
    spec = registry.EmbedModelSpec(
        model_id=_DEFAULT_EMBEDDER,
        dim=8,
        hf_repo='example/embedder',
        onnx_file='onnx/model.onnx',
        revision='c' * 40,
        content_tokenizer_sha256='d' * 64,
        artifacts=(
            _artifact('onnx/model.onnx', contents['onnx/model.onnx']),
            _artifact('config.json', contents['config.json']),
        ),
    )
    monkeypatch.setitem(registry.EMBED_MODEL_SPECS, _DEFAULT_EMBEDDER, spec)
    monkeypatch.setattr('huggingface_hub.hf_hub_download', _fake_download(contents))
    bundle = registry.embed_bundle(_DEFAULT_EMBEDDER)
    stage_managed_bundle(bundle, quiet=True)
    # Only config.json goes missing: the honest transfer estimate is its two
    # bytes, not the whole manifest's total.
    (bundle.dir() / 'config.json').unlink()
    record = embedder_status(config)
    assert record.state == 'incomplete'
    assert record.missing == ('config.json',)
    assert record.missing_download_bytes == len(contents['config.json'])
    assert record.expected_download_bytes == sum(map(len, contents.values()))


def test_reranker_applicability_follows_the_serving_chain(
    model_home, config, monkeypatch,
) -> None:
    # Hardware advertises CUDA, but the recorded execution profile (e.g. an
    # explicit CPU choice) drives the serving chain — a record reporting a
    # role both "not applicable" and "still required" is a contradiction the
    # assurance ledger could never repair.
    status = SimpleNamespace(
        import_error=None,
        providers=('CUDAExecutionProvider', 'CPUExecutionProvider'),
    )
    monkeypatch.setattr(
        'daecore.inference.accelerator.detect_accelerator_status', lambda: status,
    )
    monkeypatch.setattr(
        'daecore.inference.providers.rerank_providers',
        lambda: ['CPUExecutionProvider'],
    )
    record = reranker_status(config)
    assert not record.applicable
    assert record.state == 'not-applicable'


def test_classifier_defaults_to_the_managed_bundle(model_home) -> None:
    record = classifier_status()
    assert record.posture == POSTURE_MANAGED
    assert record.state == 'missing' and not record.ready
    assert record.revision and len(record.revision) == 40
