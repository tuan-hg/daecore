"""Stable identities for durable index-build work.

Inference compatibility and source currency are intentionally separate. A
candidate may retain content-addressed artifacts when source membership changes,
but it may never reuse them after the parser, model, schema, or projection
semantics change.
"""
from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from dataclasses import asdict, dataclass

BUILD_STATE_VERSION = 2


def _is_sha256(value: str) -> bool:
    return (
        len(value) == 64
        and value == value.lower()
        and all(ch in "0123456789abcdef" for ch in value)
    )


def _canonical_json(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def embedding_semantic_sha256(
    *,
    contract_version: int,
    model: str,
    dimension: int,
    max_sequence: int,
    artifacts: Iterable[ArtifactDigest],
    tokenizer_artifacts: Iterable[ArtifactDigest],
    precision: str,
) -> str:
    """Return the exact compatibility key for stored dense vectors."""
    return _sha256_text(
        _canonical_json(
            {
                "artifacts": [asdict(item) for item in artifacts],
                "contract_version": contract_version,
                "dimension": dimension,
                "max_sequence": max_sequence,
                "model": model,
                "precision": precision,
                "tokenizer_artifacts": [
                    asdict(item) for item in tokenizer_artifacts
                ],
            }
        )
    )


@dataclass(frozen=True, order=True)
class ArtifactDigest:
    """One logical artifact name bound to its exact bytes."""

    name: str
    sha256: str

    def __post_init__(self) -> None:
        if not self.name or not self.name.strip():
            raise ValueError("artifact name must not be empty")
        if not _is_sha256(self.sha256):
            raise ValueError("artifact sha256 must be 64 lowercase hexadecimal characters")


@dataclass(frozen=True)
class BuildSemanticContract:
    """Inference and projection semantics required for artifact reuse."""

    build_state_version: int
    index_schema_version: str
    resolved_config_sha256: str
    parser_contract_version: int
    chunking_contract_version: int
    facet_contract_version: int
    embedding_contract_version: int
    projection_contract_version: int
    parser_artifacts: tuple[ArtifactDigest, ...]
    passage_counter_sha256: str
    passage_total_tokens: int
    embedder_model: str
    embedder_dim: int
    embedder_max_seq: int
    embedder_artifacts: tuple[ArtifactDigest, ...]
    tokenizer_artifacts: tuple[ArtifactDigest, ...]
    classifier_version: str | None
    classifier_artifacts: tuple[ArtifactDigest, ...]
    tau_version: str | None
    precision: str
    encrypted_index: bool

    def __post_init__(self) -> None:
        if self.build_state_version != BUILD_STATE_VERSION:
            raise ValueError(f"unsupported build state version: {self.build_state_version}")
        if (
            min(
                self.parser_contract_version,
                self.chunking_contract_version,
                self.facet_contract_version,
                self.embedding_contract_version,
                self.projection_contract_version,
            )
            < 1
        ):
            raise ValueError("semantic contract versions must be positive")
        if (
            min(
                self.embedder_dim,
                self.embedder_max_seq,
                self.passage_total_tokens,
            )
            < 1
        ):
            raise ValueError("embedder geometry must be positive")
        if not _is_sha256(self.resolved_config_sha256):
            raise ValueError("resolved config sha256 must be 64 lowercase hexadecimal characters")
        if not _is_sha256(self.passage_counter_sha256):
            raise ValueError("passage counter sha256 must be a SHA-256 digest")
        if not self.index_schema_version or not self.embedder_model or not self.precision:
            raise ValueError("schema, embedder model, and precision must not be empty")

    @property
    def canonical_json(self) -> str:
        return _canonical_json(asdict(self))

    @property
    def sha256(self) -> str:
        return _sha256_text(self.canonical_json)

    @property
    def embedding_sha256(self) -> str:
        """Exact dense-vector semantics safe for byte-for-byte cache reuse."""
        return embedding_semantic_sha256(
            contract_version=self.embedding_contract_version,
            model=self.embedder_model,
            dimension=self.embedder_dim,
            max_sequence=self.embedder_max_seq,
            artifacts=self.embedder_artifacts,
            tokenizer_artifacts=self.tokenizer_artifacts,
            precision=self.precision,
        )

    @property
    def facet_sha256(self) -> str:
        """Exact classifier and deterministic-stamping semantics."""
        return _sha256_text(
            _canonical_json(
                {
                    "contract_version": self.facet_contract_version,
                    "classifier_version": self.classifier_version,
                    "classifier_artifacts": [
                        asdict(item) for item in self.classifier_artifacts
                    ],
                    "tau_version": self.tau_version,
                }
            )
        )


@dataclass(frozen=True, order=True)
class SourceSnapshotItem:
    """Current bytes for one stable source identity."""

    workspace_id: str
    source_name: str
    normalized_path: str
    content_sha256: str

    def __post_init__(self) -> None:
        if not self.workspace_id or not self.source_name or not self.normalized_path:
            raise ValueError("source identity fields must not be empty")
        if not _is_sha256(self.content_sha256):
            raise ValueError(
                "source content sha256 must be 64 lowercase hexadecimal characters"
            )

    @property
    def identity(self) -> tuple[str, str, str]:
        return self.workspace_id, self.source_name, self.normalized_path


@dataclass(frozen=True, order=True)
class WorkspaceSourcePosture:
    """Effective source-admission posture for one workspace snapshot."""

    workspace_id: str
    include_auto: bool

    def __post_init__(self) -> None:
        if not self.workspace_id:
            raise ValueError("workspace source posture requires a workspace id")


@dataclass(frozen=True)
class SourceRevision:
    """Canonical complete source inventory for one build revision."""

    items: tuple[SourceSnapshotItem, ...]
    workspace_postures: tuple[WorkspaceSourcePosture, ...] = ()

    @classmethod
    def from_items(
        cls,
        items: Iterable[SourceSnapshotItem],
        *,
        workspace_postures: Iterable[WorkspaceSourcePosture] = (),
    ) -> SourceRevision:
        by_identity: dict[tuple[str, str, str], SourceSnapshotItem] = {}
        for item in items:
            previous = by_identity.get(item.identity)
            if previous is not None and previous.content_sha256 != item.content_sha256:
                raise ValueError(
                    "conflicting content hashes for source identity "
                    f"{item.identity!r}"
                )
            by_identity[item.identity] = item
        by_workspace: dict[str, WorkspaceSourcePosture] = {}
        for posture in workspace_postures:
            previous = by_workspace.get(posture.workspace_id)
            if previous is not None and previous != posture:
                raise ValueError(
                    "conflicting source posture for workspace "
                    f"{posture.workspace_id!r}"
                )
            by_workspace[posture.workspace_id] = posture
        return cls(
            items=tuple(sorted(by_identity.values())),
            workspace_postures=tuple(sorted(by_workspace.values())),
        )

    @property
    def canonical_json(self) -> str:
        return _canonical_json(
            {
                "items": [asdict(item) for item in self.items],
                "workspace_postures": [
                    asdict(posture) for posture in self.workspace_postures
                ],
            }
        )

    @property
    def sha256(self) -> str:
        return _sha256_text(self.canonical_json)


__all__ = [
    "ArtifactDigest",
    "BUILD_STATE_VERSION",
    "BuildSemanticContract",
    "SourceRevision",
    "SourceSnapshotItem",
    "WorkspaceSourcePosture",
    "embedding_semantic_sha256",
]
