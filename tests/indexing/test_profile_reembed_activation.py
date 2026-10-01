"""Profile re-embedding stamps execution identity and delegates activation."""
from __future__ import annotations

import tempfile
from pathlib import Path
from unittest.mock import patch

import pytest

from daecore import storage
from daecore.retrieval import embedders, freshness
from daecore.retrieval.build import reembed
from daecore.storage import index_generations as generations
from tests.indexing import test_indexer as _indexer_tests

pytestmark = pytest.mark.usefixtures('generation_publication_authority')


def test_corpus_realization_changes_vector_reuse_identity():
    from tests._helpers.build_contract import make_build_semantic_contract

    cpu = make_build_semantic_contract()
    cuda = make_build_semantic_contract(
        corpus_embed_provider='CUDAExecutionProvider',
        corpus_embed_realization='fp32-cuda',
        execution_profile='cuda-hybrid.r3',
    )

    assert cpu.embed_compat_contract == cuda.embed_compat_contract
    assert cpu.embedding_sha256 != cuda.embedding_sha256


def test_reembed_uses_pair_activator_and_stamps_corpus_execution():
    case = _indexer_tests.ReembedOnlyTests()
    case.setUp()
    try:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / 'index.db'
            case._seed_real_index(
                base, dim=4, n=2, embedder_model='old/model-sentinel',
            )
            config = case._build_minimal_config(Path(tmp), base)
            activations = []

            def activate(
                index_base, target, encryption_key, *,
                expected_source_rebuild_nonce=None,
                source_drift_validator=None,
            ):
                source_drift = (
                    source_drift_validator()
                    if source_drift_validator is not None
                    else None
                )
                activations.append((
                    index_base,
                    target,
                    encryption_key,
                    expected_source_rebuild_nonce,
                    source_drift,
                ))
                return generations.commit_generation(index_base, target)

            with (
                patch.object(
                    embedders, 'make_embedder',
                    return_value=_indexer_tests._RecordingEmbedder(dim=768),
                ),
                patch.object(freshness, '_reembed_content_drift', return_value=None),
            ):
                reembed.reembed_index(
                    config, generation_activator=activate,
                )

            assert len(activations) == 1
            assert activations[0][3] == 'test-seed'
            assert activations[0][4] is None
            connection = storage.open_db(str(base))
            try:
                assert storage.get_meta(
                    connection, 'corpus_embed_provider',
                ) == 'CPUExecutionProvider'
                assert storage.get_meta(
                    connection, 'corpus_embed_realization',
                ) == 'fp32-cpu'
            finally:
                connection.close()
    finally:
        case.doCleanups()
