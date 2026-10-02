"""Profile re-embedding stamps the corpus execution identity."""
from __future__ import annotations

import tempfile
from pathlib import Path
from unittest.mock import patch

import pytest

from daecore.retrieval import embedders, freshness
from daecore.retrieval.build import reembed
from daecore.storage.index import connections, metadata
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


def test_reembed_stamps_corpus_execution():
    case = _indexer_tests.ReembedOnlyTests()
    with case.controlled_identity():
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / 'index.db'
            case._seed_real_index(
                base, dim=4, n=2, embedder_model='old/model-sentinel',
            )
            config = case._build_minimal_config(Path(tmp), base)

            with (
                patch.object(
                    embedders, 'make_embedder',
                    return_value=_indexer_tests._RecordingEmbedder(dim=768),
                ),
                patch.object(freshness, '_reembed_content_drift', return_value=None),
            ):
                reembed.reembed_index(config)

            connection = connections.open_db(str(base))
            try:
                assert metadata.get_meta(
                    connection, 'corpus_embed_provider',
                ) == 'CPUExecutionProvider'
                assert metadata.get_meta(
                    connection, 'corpus_embed_realization',
                ) == 'fp32-cpu'
            finally:
                connection.close()
