"""Read-only status authority: postures, exact readiness, offline purity."""
from __future__ import annotations

import hashlib
from pathlib import Path
from types import SimpleNamespace

import pytest

from daecore.inference.model.assets import ArtifactFile, stage_managed_bundle
from daecore.inference.model.status import (
    POSTURE_CUSTOM,
    POSTURE_MANAGED,
    POSTURE_NATIVE,
    classifier_status,
    embedder_status,
    model_role_statuses,
    reranker_applicable,
    reranker_status,
)

_DEFAULT_EMBEDDER = 'Alibaba-NLP/gte-modernbert-base'
_DEFAULT_RERANKER = 'daecore/gte-reranker-modernbert'


@pytest.fixture
def model_home(monkeypatch, tmp_path):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'home'))
    monkeypatch.delenv('DAECORE_MODELS_HOME', raising=False)
    monkeypatch.delenv('DAECORE_CLASSIFIER_DIR', raising=False)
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


def test_status_is_offline_and_mutation_free(model_home, config, monkeypatch) -> None:
    _providers(monkeypatch, ('CPUExecutionProvider',))
    monkeypatch.setattr(
        'huggingface_hub.hf_hub_download',
        lambda *a, **k: (_ for _ in ()).throw(AssertionError('status must not download')),
    )
    records = model_role_statuses(config)
    assert [record.role for record in records] == ['embedder', 'reranker', 'classifier']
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


def test_custom_embedder_reports_presence_never_verification(
    model_home, config, monkeypatch, tmp_path,
) -> None:
    config.embedder_model = 'daecore/bge-base-lora'
    custom = tmp_path / 'byo'
    monkeypatch.setattr(
        'daecore.config.loader.installation_lora_dir',
        lambda kind: str(custom) if kind == 'embedder' else None,
    )
    record = embedder_status(config)
    assert record.posture == POSTURE_CUSTOM and not record.ready
    custom.mkdir()
    (custom / 'tokenizer.json').write_text('{}', encoding='utf-8')
    assert not embedder_status(config).ready, 'a tokenizer alone cannot load'
    (custom / 'model.onnx').write_bytes(b'graph')
    record = embedder_status(config)
    assert record.ready and record.state == 'present'
    assert record.state != 'verified'


def test_native_embedder_uses_the_cache_heuristic(model_home, config, monkeypatch, tmp_path) -> None:
    config.embedder_model = 'BAAI/bge-base-en-v1.5'
    cache = tmp_path / 'fe-cache'
    monkeypatch.setenv('FASTEMBED_CACHE_PATH', str(cache))
    # Hermetic against the developer's real HF cache: the heuristic probes
    # the hub root first, and a machine that happens to hold this model
    # there would otherwise flip the not-ready assertion.
    monkeypatch.setenv('HF_HOME', str(tmp_path / 'hf-home'))
    record = embedder_status(config)
    assert record.posture == POSTURE_NATIVE and not record.ready
    (cache / 'models--BAAI--bge-base-en-v1.5').mkdir(parents=True)
    record = embedder_status(config)
    assert record.ready and record.state == 'present'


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
    _providers(monkeypatch, ('DmlExecutionProvider', 'CPUExecutionProvider'))
    record = reranker_status(config)
    assert record.applicable
    assert record.realization == 'dml-fp32'
    assert record.state == 'missing' and not record.ready
    assert record.expected_download_bytes and record.expected_download_bytes > 500_000_000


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
    assert _with('DmlExecutionProvider', 'CPUExecutionProvider')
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
    # never raise out of `models status` or `inspect_model_inventory`.
    import dataclasses

    from daecore.inference.lora_reranker import RERANK_BUNDLE_SPECS

    _providers(monkeypatch, ('DmlExecutionProvider', 'CPUExecutionProvider'))
    spec = RERANK_BUNDLE_SPECS[_DEFAULT_RERANKER]
    bare = dataclasses.replace(
        spec,
        artifacts=(),
        serving_realizations=tuple(
            dataclasses.replace(r, artifacts=())
            for r in spec.serving_realizations
        ),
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
    # Hardware advertises CUDA, but the operator's provider intent (e.g.
    # DAECORE_USE_GPU=cpu) drives the serving chain — a record reporting a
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


def test_custom_reranker_dir_wins_over_the_managed_spec(
    model_home, config, monkeypatch, tmp_path,
) -> None:
    custom = tmp_path / 'byo-reranker'
    custom.mkdir()
    (custom / 'tokenizer.json').write_text('{}', encoding='utf-8')
    assert not reranker_status(config).ready, 'a tokenizer alone cannot load'
    (custom / 'model_int8.onnx').write_bytes(b'graph')
    monkeypatch.setattr(
        'daecore.config.loader.installation_lora_dir',
        lambda kind: str(custom) if kind == 'reranker' else None,
    )
    record = reranker_status(config)
    assert record.posture == POSTURE_CUSTOM and record.ready
    assert record.realization is None


def test_classifier_env_override_is_custom_posture(model_home, monkeypatch, tmp_path) -> None:
    override = tmp_path / 'clf'
    monkeypatch.setenv('DAECORE_CLASSIFIER_DIR', str(override))
    record = classifier_status()
    assert record.posture == POSTURE_CUSTOM and not record.ready
    assert record.state == 'missing'
    # An existing-but-unloadable dir is INCOMPLETE, never present/ready:
    # bare directory existence would report ready while every stamp silently
    # degraded to deterministic mode.
    override.mkdir()
    monkeypatch.setattr('daecore.inference.classifier.available', lambda: False)
    record = classifier_status()
    assert not record.ready and record.state == 'incomplete'
    assert 'servable' in record.detail
    # Ready only when the loader itself would serve from the override.
    monkeypatch.setattr('daecore.inference.classifier.available', lambda: True)
    record = classifier_status()
    assert record.ready and record.state == 'present'


def test_classifier_defaults_to_the_managed_bundle(model_home) -> None:
    record = classifier_status()
    assert record.posture == POSTURE_MANAGED
    assert record.state == 'missing' and not record.ready
    assert record.revision and len(record.revision) == 40
