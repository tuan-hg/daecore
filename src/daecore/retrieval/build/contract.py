"""Stable identities for durable index-build work.

Inference compatibility and source currency are intentionally separate. A
candidate may retain content-addressed artifacts when source membership changes,
but it may never reuse them after the parser, model, schema, or projection
semantics change.
"""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import asdict, dataclass

from daecore.chunk_identity import canonical_json, sha256_text

BUILD_STATE_VERSION = 8


def _is_sha256(value: str) -> bool:
    return (
        len(value) == 64
        and value == value.lower()
        and all(ch in "0123456789abcdef" for ch in value)
    )


def embedding_semantic_sha256(
    *,
    contract_version: int,
    model: str,
    dimension: int,
    max_sequence: int,
    artifacts: Iterable[ArtifactDigest],
    tokenizer_artifacts: Iterable[ArtifactDigest],
    precision: str,
    corpus_provider: str,
    corpus_realization: str,
) -> str:
    """Return the exact cache-reuse key for stored dense vectors.

    Compatibility permits a recorded corpus/query pairing to be searched. It
    does not prove that vectors produced by two execution realizations are
    byte-for-byte interchangeable. Provider and realization therefore belong
    in the reuse identity: a profile switch rebuilds corpus vectors instead of
    mixing old and new realizations in one generation.
    """
    return sha256_text(
        canonical_json(
            {
                "artifacts": [asdict(item) for item in artifacts],
                "contract_version": contract_version,
                "dimension": dimension,
                "max_sequence": max_sequence,
                "model": model,
                "precision": precision,
                "corpus_provider": corpus_provider,
                "corpus_realization": corpus_realization,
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
    resolver_contract_version: int
    embedding_contract_version: int
    projection_contract_version: int
    passage_counter_sha256: str
    passage_total_tokens: int
    embedder_model: str
    embedder_dim: int
    embedder_max_seq: int
    embedder_artifacts: tuple[ArtifactDigest, ...]
    tokenizer_artifacts: tuple[ArtifactDigest, ...]
    # Byte encoding of the STORED vectors (little-endian float32), not model
    # execution precision — that lives in the realization identity below.
    precision: str
    encrypted_index: bool
    # Execution identity of the vectors this build produces: the release
    # compatibility contract joining corpus and query realizations, the exact
    # corpus realization/provider that embedded the stored vectors, the
    # approved query realization, and the profile responsible. Corpus provider
    # and realization also enter ``embedding_sha256``: compatibility permits
    # querying a pairing, but only identical corpus execution may reuse stored
    # vector bytes during a rebuild.
    embed_compat_contract: str
    corpus_embed_provider: str
    corpus_embed_realization: str
    query_embed_realization: str
    execution_profile: str

    def __post_init__(self) -> None:
        if self.build_state_version != BUILD_STATE_VERSION:
            raise ValueError(f"unsupported build state version: {self.build_state_version}")
        if (
            min(
                self.parser_contract_version,
                self.chunking_contract_version,
                self.resolver_contract_version,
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
        if not all((
            self.embed_compat_contract,
            self.corpus_embed_provider,
            self.corpus_embed_realization,
            self.query_embed_realization,
            self.execution_profile,
        )):
            raise ValueError("embedding execution identity fields must not be empty")

    @property
    def canonical_json(self) -> str:
        return canonical_json(asdict(self))

    @property
    def sha256(self) -> str:
        return sha256_text(self.canonical_json)

    def serving_meta(self) -> dict[str, str]:
        """The stamps a published generation carries for this contract.

        Only a whole build stamps the parser rules. Scoped builds and per-file
        updates leave other files as they were, so the stamp names the rules
        every file not parsed since still carries.
        """
        from daecore.chunking.contract import GEOMETRY_VERSION

        return {
            "embedding_semantic_sha256": self.embedding_sha256,
            "embed_compat_contract": self.embed_compat_contract,
            "corpus_embed_provider": self.corpus_embed_provider,
            "corpus_embed_realization": self.corpus_embed_realization,
            "query_embed_realization": self.query_embed_realization,
            "execution_profile": self.execution_profile,
            "chunking_contract_version": str(self.chunking_contract_version),
            "parser_contract_version": str(self.parser_contract_version),
            "geometry_version": GEOMETRY_VERSION,
            "passage_counter_sha256": self.passage_counter_sha256,
            "passage_total_tokens": str(self.passage_total_tokens),
            "resolver_contract_version": str(self.resolver_contract_version),
        }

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
            corpus_provider=self.corpus_embed_provider,
            corpus_realization=self.corpus_embed_realization,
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


@dataclass(frozen=True)
class SourceRevision:
    """Canonical complete source inventory for one build revision."""

    items: tuple[SourceSnapshotItem, ...]

    @classmethod
    def from_items(
        cls,
        items: Iterable[SourceSnapshotItem],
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
        return cls(items=tuple(sorted(by_identity.values())))

    @property
    def canonical_json(self) -> str:
        return canonical_json({"items": [asdict(item) for item in self.items]})

    @property
    def sha256(self) -> str:
        return sha256_text(self.canonical_json)


__all__ = [
    "ArtifactDigest",
    "BUILD_STATE_VERSION",
    "BuildSemanticContract",
    "SourceRevision",
    "SourceSnapshotItem",
    "embedding_semantic_sha256",
]
