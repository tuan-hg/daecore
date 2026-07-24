from __future__ import annotations

from dataclasses import replace

from daecore import storage
from daecore.retrieval.build.contract import (
    ArtifactDigest,
    BuildSemanticContract,
    SourceRevision,
    SourceSnapshotItem,
    WorkspaceSourcePosture,
)


def _semantic_contract() -> BuildSemanticContract:
    return BuildSemanticContract(
        build_state_version=2,
        index_schema_version=str(storage.SCHEMA_VERSION),
        resolved_config_sha256="0" * 64,
        parser_contract_version=1,
        facet_contract_version=1,
        embedding_contract_version=1,
        projection_contract_version=1,
        parser_artifacts=(ArtifactDigest("induced-rules.json", "1" * 64),),
        embedder_model="Alibaba-NLP/gte-modernbert-base",
        embedder_dim=768,
        embedder_max_seq=1024,
        embedder_artifacts=(ArtifactDigest("model.onnx", "2" * 64),),
        tokenizer_artifacts=(ArtifactDigest("tokenizer.json", "3" * 64),),
        classifier_version="mb5-v0-interim",
        classifier_artifacts=(ArtifactDigest("classifier.onnx", "4" * 64),),
        tau_version="mb5-tau-v1",
        precision="float32-le",
        encrypted_index=True,
    )


def test_semantic_contract_digest_is_canonical_and_provider_independent() -> None:
    contract = _semantic_contract()

    assert contract.sha256 == contract.sha256
    assert "provider" not in contract.canonical_json
    assert "batch" not in contract.canonical_json


def test_each_semantic_field_changes_the_contract_digest() -> None:
    contract = _semantic_contract()
    changed = (
        replace(contract, index_schema_version=str(storage.SCHEMA_VERSION + 1)),
        replace(contract, parser_contract_version=2),
        replace(contract, resolved_config_sha256="6" * 64),
        replace(contract, facet_contract_version=2),
        replace(contract, embedding_contract_version=2),
        replace(contract, projection_contract_version=2),
        replace(
            contract,
            parser_artifacts=(ArtifactDigest("induced-rules.json", "6" * 64),),
        ),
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
        replace(contract, classifier_version="mb5-v1"),
        replace(
            contract,
            classifier_artifacts=(ArtifactDigest("classifier.onnx", "9" * 64),),
        ),
        replace(contract, tau_version="mb5-tau-v2"),
        replace(contract, precision="float16-le"),
        replace(contract, encrypted_index=False),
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
    assert _semantic_contract().sha256 == _semantic_contract().sha256


def test_source_revision_binds_effective_scanner_posture() -> None:
    item = SourceSnapshotItem(
        workspace_id="ws-a",
        source_name="docs",
        normalized_path="docs/a.md",
        content_sha256="b" * 64,
    )
    excluded = SourceRevision.from_items(
        [item],
        workspace_postures=[WorkspaceSourcePosture("ws-a", False)],
    )
    included = SourceRevision.from_items(
        [item],
        workspace_postures=[WorkspaceSourcePosture("ws-a", True)],
    )

    assert excluded.sha256 != included.sha256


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
