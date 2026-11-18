"""One production model per role, bound to the published bytes and providers."""
import json
from pathlib import Path

import pytest

from daecore.inference import profile as execution_profile
from daecore.inference.hardware import CPU_PROVIDER, CUDA_PROVIDER, WEBGPU_PROVIDER
from daecore.inference.model.registry import EMBED_MODEL_SPECS, embed_bundle
from daecore.inference.profile import ModelRole
from daecore.inference.roles.classifier_artifacts import CLASSIFIER_BUNDLE
from daecore.inference.roles.lora_reranker import RERANK_BUNDLE_SPECS
from daecore.model_ids import EMBEDDER_MODEL_ID, RERANKER_MODEL_ID
from daecore.storage.index.model_policy import ALLOWED_EMBEDDER_MODELS, ALLOWED_RERANKER_MODELS

REGISTRY = Path(__file__).resolve().parents[1] / 'fixtures/model_records'
# Release records name each other by where publication keeps them.
PUBLISHED_REGISTRY = 'eval/retrieval/model_registry/'
CPU_PROFILE, CUDA_PROFILE, VULKAN_PROFILE = (
    execution_profile.profile_for_mode(mode) for mode in ('cpu', 'cuda', 'vulkan')
)
# The published classifier bundle's one CPU realization, every classifier role's fallback.
CLASSIFY_CPU = next(entry.key for entry in CLASSIFIER_BUNDLE.realizations if entry.provider == CPU_PROVIDER)


@pytest.mark.parametrize('model_id', [EMBEDDER_MODEL_ID, RERANKER_MODEL_ID])
def test_production_manifests_match_the_published_artifacts(model_id):
    name = model_id.split('/')[-1]
    bundle = embed_bundle(model_id) if model_id == EMBEDDER_MODEL_ID else RERANK_BUNDLE_SPECS[model_id].managed_bundle()
    record = json.loads((REGISTRY / f'{name}.json').read_text())
    publication, upload = (
        json.loads((REGISTRY / record['publication'][kind].removeprefix(PUBLISHED_REGISTRY)).read_text())
        for kind in ('manifest', 'upload')
    )
    assert bundle.hf_repo == publication['public_repo'] == upload['public_repo']
    assert bundle.revision == upload['revision'] == record['published_revision']
    assert model_id == record['published_id'].lower()
    for artifact in bundle.artifacts:
        expected = publication['files'][artifact.local_path]
        assert (artifact.source_sha256, artifact.download_bytes) == (expected['sha256'], expected['size'])
    exported = {name for name, entry in publication['files'].items() if entry['binding'].startswith('export receipt')}
    assert {artifact.local_path for artifact in bundle.artifacts} == exported


def test_every_production_entry_and_allowlist_names_only_the_release_models():
    assert set(EMBED_MODEL_SPECS) == ALLOWED_EMBEDDER_MODELS == {EMBEDDER_MODEL_ID}
    assert set(RERANK_BUNDLE_SPECS) == ALLOWED_RERANKER_MODELS == {RERANKER_MODEL_ID}
    bundle = json.loads((REGISTRY / 'memory-retrieval-bundle-v2.json').read_text())
    assert bundle['retriever']['published_id'].lower() == EMBEDDER_MODEL_ID
    assert bundle['reranker']['published_id'].lower() == RERANKER_MODEL_ID
    assert sorted(p.mode for p in execution_profile.PROFILES.values()) == ['cpu', 'cuda', 'metal', 'vulkan']
    contracts = {p.embedding_compatibility.contract_id for p in execution_profile.PROFILES.values()}
    assert set(execution_profile.COMPATIBILITY_CONTRACTS) == contracts and len(contracts) == 2


@pytest.mark.parametrize('profile', execution_profile.PROFILES.values(), ids=lambda p: p.mode)
def test_profile_roles_bind_the_registered_graphs_and_qualified_providers(profile):
    embedder = EMBED_MODEL_SPECS[EMBEDDER_MODEL_ID]
    contract = profile.embedding_compatibility
    assert (contract.model_id, contract.revision, contract.onnx_file) == (embedder.model_id, embedder.revision, embedder.onnx_file)
    assert set(contract.approved_corpus_realizations) == (
        {'fp32-metal'} if profile.mode == 'metal' else {'fp32-cpu', 'fp32-cuda', 'fp32-vulkan'})
    assert set(contract.approved_query_realizations) == (
        {'fp32-cpu'} if profile.mode == 'metal' else {'fp32-cpu', 'fp32-cuda'})
    for role in (ModelRole.CORPUS_EMBEDDING, ModelRole.QUERY_EMBEDDING):
        placement = profile.placement(role)
        assert placement.model_id == EMBEDDER_MODEL_ID
        assert placement.provider not in embedder.unsupported_providers
        assert placement.provider_chain[0] == placement.provider
        assert placement.provider_chain[-1] == CPU_PROVIDER
    assert profile.placement(ModelRole.RERANKING).model_id == RERANKER_MODEL_ID
    assert execution_profile.profile_for_mode(profile.mode) is execution_profile.get_profile(profile.profile_id)


def test_cuda_accelerates_all_four_roles_without_a_second_runtime():
    for placement in CUDA_PROFILE.placements:
        assert placement.provider == CUDA_PROVIDER
        assert placement.provider_chain == (CUDA_PROVIDER, CPU_PROVIDER)
    bundle = RERANK_BUNDLE_SPECS[RERANKER_MODEL_ID]
    assert CUDA_PROFILE.placement(ModelRole.RERANKING).realization == bundle.realizations[0].realization
    assert CUDA_PROFILE.placement(ModelRole.BULK_CLASSIFICATION).fallback_realizations == (CLASSIFY_CPU,)


def test_each_query_fallback_is_approved_by_its_profiles_contract_and_builds_on_a_known_chain():
    """A query fallback must produce vectors comparable with the stored corpus,
    so its profile's own contract approves it; only CUDA, whose query route is
    an accelerator, declares one, on the CPU chain the CPU profile qualifies."""
    for spec in execution_profile.PROFILES.values():
        query = spec.placement(ModelRole.QUERY_EMBEDDING)
        for realization in query.fallback_realizations:
            assert realization in spec.embedding_compatibility.approved_query_realizations, (spec.profile_id, realization)
            assert execution_profile.realization_chain(ModelRole.QUERY_EMBEDDING, realization), realization
    assert CUDA_PROFILE.placement(ModelRole.QUERY_EMBEDDING).fallback_realizations == ('fp32-cpu',)
    assert execution_profile.realization_chain(ModelRole.QUERY_EMBEDDING, 'fp32-cpu') == (CPU_PROVIDER,)
    assert [spec.mode for spec in execution_profile.PROFILES.values()
            if spec.placement(ModelRole.QUERY_EMBEDDING).fallback_realizations] == ['cuda']


@pytest.mark.parametrize('profile', [CPU_PROFILE, VULKAN_PROFILE], ids=lambda p: p.mode)
def test_cpu_and_vulkan_profiles_use_cpu_queries(profile):
    placement = profile.placement(ModelRole.QUERY_EMBEDDING)
    assert (placement.provider, placement.realization, placement.provider_chain) == (CPU_PROVIDER, 'fp32-cpu', (CPU_PROVIDER,))

def test_cpu_profile_reranks_with_its_qualified_cpu_realization():
    rerank = CPU_PROFILE.placement(ModelRole.RERANKING)
    assert (rerank.provider, rerank.realization, rerank.provider_chain) == (CPU_PROVIDER, 'cpu-fp32', (CPU_PROVIDER,))
    bundle = RERANK_BUNDLE_SPECS[RERANKER_MODEL_ID]
    assert any(r.realization == rerank.realization and r.required_provider == rerank.provider for r in bundle.realizations)


def test_vulkan_accelerates_bulk_embedding_classification_and_reranking():
    embed = VULKAN_PROFILE.placement(ModelRole.CORPUS_EMBEDDING)
    assert (embed.provider, embed.realization, embed.provider_chain) == (WEBGPU_PROVIDER, 'fp32-vulkan', (WEBGPU_PROVIDER, CPU_PROVIDER))
    bulk = VULKAN_PROFILE.placement(ModelRole.BULK_CLASSIFICATION)
    assert bulk.provider == WEBGPU_PROVIDER and bulk.fallback_realizations == (CLASSIFY_CPU,)
    rerank = VULKAN_PROFILE.placement(ModelRole.RERANKING)
    assert (rerank.provider, rerank.realization, rerank.provider_chain) == (WEBGPU_PROVIDER, 'vulkan-fp32', (WEBGPU_PROVIDER, CPU_PROVIDER))
    bundle = RERANK_BUNDLE_SPECS[RERANKER_MODEL_ID]
    assert any(r.realization == rerank.realization and r.required_provider == rerank.provider for r in bundle.realizations)
