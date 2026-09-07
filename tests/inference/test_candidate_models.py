"""The retrieval candidates are registered as pins and identities, bound to
what was published, and reachable by no serving, configuration, resolution,
or update path."""
import json
from pathlib import Path

import pytest

from daecore.inference.model import candidates
from daecore.inference.model.registry import EMBED_MODEL_SPECS, get_embed_spec
from daecore.inference.profile import registry as profiles
from daecore.storage.model_policy import (
    ALLOWED_EMBEDDER_MODELS,
    ALLOWED_RERANKER_MODELS,
    _check_model_allowed,
)

ROOT = Path(__file__).resolve().parents[2]
REGISTRY = ROOT / 'eval/retrieval/model_registry'
PACKAGING = REGISTRY / 'packaging'
RECORDS = {
    candidates.CANDIDATE_DENSE_RETRIEVER: 'embeddinggemma-300m-memory-ft-v1',
    candidates.CANDIDATE_RERANKER: 'ettin-150m-memory-reranker-ft-v1',
}


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding='utf-8'))


@pytest.mark.parametrize('candidate', candidates.CANDIDATES, ids=['gemma', 'ettin'])
def test_a_candidate_pins_exactly_what_was_published(candidate):
    record = RECORDS[candidate]
    manifest = _load(PACKAGING / record / 'publication-manifest.json')
    upload = _load(PACKAGING / record / 'publication-upload.json')
    registry_record = _load(REGISTRY / f'{record}.json')
    assert candidate.bundle.hf_repo == manifest['public_repo'] == upload['public_repo']
    assert candidate.bundle.revision == upload['revision'] == registry_record['published_revision']
    assert candidate.model_id.lower() == registry_record['published_id'].lower()
    assert candidate.bundle.bundle == registry_record['model_id']
    published = manifest['files']
    for artifact in candidate.bundle.artifacts:
        entry = published[artifact.local_path]
        assert (artifact.source_sha256, artifact.download_bytes) == (entry['sha256'], entry['size']), artifact.local_path
    # The pin covers every artifact the qualified export produced and nothing
    # else; the card, licenses, and notices are distribution records.
    exported = {name for name, entry in published.items() if entry['binding'].startswith('export receipt')}
    assert {artifact.local_path for artifact in candidate.bundle.artifacts} == exported
    assert candidate.provider_chain == ('CUDAExecutionProvider', 'CPUExecutionProvider')


def test_a_candidate_must_register_its_graph_and_external_data():
    with pytest.raises(ValueError, match='external data'):
        candidates.CandidateModel(
            model_id='daecore/x', bundle=candidates.CANDIDATE_RERANKER.bundle,
            graph='other.onnx', provider='CUDAExecutionProvider', realization='cuda-fp16',
        )


def test_the_ranking_profile_is_the_tracked_bundle_manifest():
    bundle = _load(REGISTRY / f'{candidates.CANDIDATE_RANKING_PROFILE}.json')
    assert bundle['bundle_id'] == candidates.CANDIDATE_RANKING_PROFILE
    assert bundle['retriever']['published_id'].lower() == candidates.CANDIDATE_DENSE_RETRIEVER.model_id.lower()
    assert bundle['reranker']['published_id'].lower() == candidates.CANDIDATE_RERANKER.model_id.lower()


def test_candidates_are_reachable_by_no_serving_or_configuration_path():
    from daecore.inference.lora_reranker import RERANK_BUNDLE_SPECS

    for candidate in candidates.CANDIDATES:
        assert candidate.model_id not in EMBED_MODEL_SPECS
        assert get_embed_spec(candidate.model_id) is None
        assert candidate.model_id not in ALLOWED_EMBEDDER_MODELS
        assert candidate.model_id not in ALLOWED_RERANKER_MODELS
        assert candidate.model_id not in RERANK_BUNDLE_SPECS
    with pytest.raises(ValueError):
        _check_model_allowed(candidates.CANDIDATE_DENSE_RETRIEVER.model_id, ALLOWED_EMBEDDER_MODELS, 'embedder')
    with pytest.raises(ValueError):
        _check_model_allowed(candidates.CANDIDATE_RERANKER.model_id, ALLOWED_RERANKER_MODELS, 'reranker')


def test_no_registered_profile_or_contract_names_a_candidate():
    """Realization keys are scoped by model id, as every placement is, so the
    inert proof is that no registered placement names a candidate model."""
    candidate_models = {candidate.model_id for candidate in candidates.CANDIDATES}
    contract = candidates.CANDIDATE_EMBEDDING_COMPATIBILITY
    for profile in profiles.REGISTERED_PROFILES.values():
        for placement in profile.placements:
            assert placement.model_id not in candidate_models, (profile.profile_id, placement.role)
        assert profile.embedding_compatibility.contract_id != contract.contract_id
    assert contract.contract_id not in profiles.COMPATIBILITY_CONTRACTS
    assert profiles.get_compatibility_contract(contract.contract_id) is None


def test_the_candidate_contract_approves_only_the_qualified_cuda_realization():
    contract = candidates.CANDIDATE_EMBEDDING_COMPATIBILITY
    retriever = candidates.CANDIDATE_DENSE_RETRIEVER
    assert contract.approves_corpus(retriever.realization)
    assert contract.approves_query(retriever.realization)
    assert not contract.approves_query(profiles.EMBED_INT8_CPU)
    assert (contract.model_id, contract.revision, contract.onnx_file) == (
        retriever.model_id, retriever.bundle.revision, retriever.graph,
    )


def test_candidate_bundles_live_beside_the_serving_bundles_not_inside_them(tmp_path, monkeypatch):
    from daecore.config.schema import DEFAULT_EMBED_MODEL, DEFAULT_RERANKER_MODEL
    from daecore.inference.lora_reranker import RERANK_BUNDLE_SPECS
    from daecore.inference.model.registry import embed_bundle

    monkeypatch.setenv('DAECORE_MODELS_HOME', str(tmp_path))
    serving = {
        embed_bundle(DEFAULT_EMBED_MODEL).dir(),
        RERANK_BUNDLE_SPECS[DEFAULT_RERANKER_MODEL].managed_bundle().dir(),
    }
    candidate_dirs = {candidate.bundle.dir() for candidate in candidates.CANDIDATES}
    assert len(candidate_dirs) == 2
    assert not (candidate_dirs & serving)
    assert all(path.parent.parent == tmp_path / 'managed' for path in candidate_dirs)
