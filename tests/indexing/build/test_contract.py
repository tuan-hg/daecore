from __future__ import annotations

import hashlib
import json
from dataclasses import fields, replace

from daecore.chunking.contract import CHUNKING_CONTRACT_VERSION
from daecore.documents.text import RESOLVER_CONTRACT_VERSION
from daecore.retrieval.build.contract import (
    ArtifactDigest,
    BuildSemanticContract,
    SourceRevision,
    SourceSnapshotItem,
)
from daecore.retrieval.freshness import build_contract_meta_values
from daecore.storage.index import schema
from tests._helpers.build_contract import make_build_semantic_contract
from tests._helpers.chunk_geometry import character_geometry


def _semantic_contract() -> BuildSemanticContract:
    return make_build_semantic_contract(
        embedder_model="daecore/embeddinggemma-300m-memory-ft-v2",
        embedder_dim=768,
        embedder_max_seq=1024,
        embedder_artifacts=(ArtifactDigest("model.onnx", "2" * 64),),
        tokenizer_artifacts=(ArtifactDigest("tokenizer.json", "3" * 64),),
        encrypted_index=True,
    )


def test_semantic_contract_digest_is_canonical_and_execution_bound() -> None:
    contract = _semantic_contract()
    decoded = json.loads(contract.canonical_json)
    expected_json = json.dumps(
        decoded,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )

    assert contract.canonical_json == expected_json
    assert contract.sha256 == hashlib.sha256(
        expected_json.encode("utf-8")
    ).hexdigest()
    assert decoded["corpus_embed_provider"] == "CPUExecutionProvider"
    assert decoded["corpus_embed_realization"] == "int8-cpu"


def test_serving_stamps_match_what_a_per_file_update_compares() -> None:
    """A per-file update reads these against its geometry, and a mismatch forces a whole rebuild."""
    geometry = character_geometry()
    expected = build_contract_meta_values(geometry)
    contract = make_build_semantic_contract(
        chunking_contract_version=CHUNKING_CONTRACT_VERSION,
        resolver_contract_version=RESOLVER_CONTRACT_VERSION,
        passage_counter_sha256=geometry.counter.identity,
        passage_total_tokens=geometry.max_total_tokens,
    )

    stamps = contract.serving_meta()

    assert {key: stamps[key] for key in expected} == expected


def test_nonsemantic_batch_tuning_is_not_a_build_contract_field() -> None:
    field_names = {field.name for field in fields(BuildSemanticContract)}

    assert all("batch" not in name for name in field_names)


def test_each_semantic_field_changes_the_contract_digest() -> None:
    contract = _semantic_contract()
    changed = (
        replace(contract, index_schema_version=str(schema.SCHEMA_VERSION + 1)),
        replace(contract, parser_contract_version=2),
        replace(contract, chunking_contract_version=2),
        replace(contract, resolver_contract_version=2),
        replace(contract, resolved_config_sha256="6" * 64),
        replace(contract, embedding_contract_version=2),
        replace(contract, projection_contract_version=2),
        replace(contract, passage_counter_sha256="5" * 64),
        replace(contract, passage_total_tokens=1234),
        replace(contract, embedder_model="other/model"),
        replace(contract, embedder_dim=384),
        replace(contract, embedder_max_seq=512),
        replace(
            contract,
            embedder_artifacts=(ArtifactDigest("model.onnx", "7" * 64),),
        ),
        replace(
            contract,
            tokenizer_artifacts=(ArtifactDigest("tokenizer.json", "8" * 64),),
        ),
        replace(contract, precision="float16-le"),
        replace(contract, encrypted_index=False),
        replace(contract, embed_compat_contract="other-contract.v1"),
        replace(contract, corpus_embed_provider="WebGpuExecutionProvider"),
        replace(contract, corpus_embed_realization="int8-vulkan"),
        replace(contract, query_embed_realization="fp32-cpu"),
        replace(contract, execution_profile="vulkan.r1"),
    )

    assert all(candidate.sha256 != contract.sha256 for candidate in changed)


def test_source_revision_is_order_independent_but_content_sensitive() -> None:
    first = SourceSnapshotItem(
        workspace_id="ws-a",
        source_name="docs",
        normalized_path="c:/repo/a.md",
        content_sha256="b" * 64,
    )
    second = SourceSnapshotItem(
        workspace_id="ws-a",
        source_name="docs",
        normalized_path="c:/repo/b.md",
        content_sha256="c" * 64,
    )

    left = SourceRevision.from_items([first, second])
    right = SourceRevision.from_items([second, first])
    edited = SourceRevision.from_items(
        [first, replace(second, content_sha256="d" * 64)]
    )

    assert left.items == right.items
    assert left.sha256 == right.sha256
    assert edited.sha256 != left.sha256


def test_duplicate_source_identity_with_conflicting_hash_is_rejected() -> None:
    item = SourceSnapshotItem(
        workspace_id="ws-a",
        source_name="docs",
        normalized_path="c:/repo/a.md",
        content_sha256="e" * 64,
    )

    try:
        SourceRevision.from_items(
            [item, replace(item, content_sha256="f" * 64)]
        )
    except ValueError as exc:
        assert "conflicting content hashes" in str(exc)
    else:  # pragma: no cover - the assertion above is the contract
        raise AssertionError("conflicting source identities must be rejected")


def test_corpus_realization_changes_vector_reuse_identity() -> None:
    cpu = make_build_semantic_contract()
    cuda = make_build_semantic_contract(
        corpus_embed_provider='CUDAExecutionProvider',
        corpus_embed_realization='fp32-cuda',
        execution_profile='cuda-hybrid.r3',
    )

    assert cpu.embed_compat_contract == cuda.embed_compat_contract
    assert cpu.embedding_sha256 != cuda.embedding_sha256


def test_classifier_outputs_are_not_build_identity_axes():
    names = {field.name for field in fields(BuildSemanticContract)}
    assert not names & {'facet_contract_version', 'classifier_version', 'classifier_artifacts', 'tau_version'}
    assert not hasattr(_semantic_contract(), 'facet_sha256')
