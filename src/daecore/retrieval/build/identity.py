"""Build identity derivation from frozen workspace inputs."""
from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from pathlib import Path

from daecore import file_probe
from daecore.file_hash import sha256_file
from daecore.inference import passage_geometry
from daecore.retrieval.build.contract import (
    BUILD_STATE_VERSION,
    ArtifactDigest,
    BuildSemanticContract,
    embedding_semantic_sha256,
)
from daecore.storage.index import metadata, model_policy, schema


class BuildIdentityError(ValueError):
    """Raised when one candidate would mix incompatible build identities."""


def resolved_config_sha256_from_configs(configs: Iterable[object]) -> str:
    """Hash stable, resolved workspace configuration used by this build."""
    rows = sorted(
        (
            str(getattr(config, "workspace_id", "") or ""),
            str(config.index_signature(full=True)),
        )
        for config in configs
    )
    if any(not workspace_id for workspace_id, _signature in rows):
        raise ValueError("resolved build config has no workspace id")
    payload = json.dumps(rows, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _bundle_artifacts(root: Path) -> tuple[ArtifactDigest, ...]:
    """Digest the MODEL files under a bundle directory.

    Daecore's own delivery metadata (`.daecore-bundle.json`, the
    `.daecore-verified.json` stamp) is lifecycle state, not model identity:
    the verification stamp is written by the first readiness probe AFTER
    staging publishes the bundle, so including it would flip the embedding
    semantic identity between a build and the next scoped-rebuild gate over
    byte-identical model artifacts — collapsing every scoped update into a
    full rebuild."""
    if not file_probe.path_is_dir(root):
        raise ValueError(f"model bundle is not a directory: {root}")
    return tuple(
        ArtifactDigest(path.relative_to(root).as_posix(), sha256_file(path))
        for path in sorted(file_probe.path_rglob(root, "*"))
        if file_probe.path_is_file(path)
        and ".tmp." not in path.name
        and not path.name.startswith(".daecore-")
    )


def _embedder_artifact_sets(
    model_id: str,
    bundle: Path | None,
) -> tuple[tuple[ArtifactDigest, ...], tuple[ArtifactDigest, ...]]:
    if bundle is None:
        native_digest = ArtifactDigest(
            name=f"native:{model_id}",
            sha256=hashlib.sha256(model_id.encode("utf-8")).hexdigest(),
        )
        return (native_digest,), ()
    artifacts = _bundle_artifacts(bundle)
    tokenizer_artifacts = tuple(
        item
        for item in artifacts
        if "tokenizer" in item.name or "special_tokens" in item.name
    )
    return (
        tuple(item for item in artifacts if item not in tokenizer_artifacts),
        tokenizer_artifacts,
    )


def embedding_semantic_sha256_for_config(
    config,
    *,
    embedder_bundle_path: str | Path | None = None,
) -> str:
    """Compute the cache key used by every generation producer."""
    from daecore.config import effective_embedder_max_seq
    from daecore.inference.model.registry import EMBEDDING_CONTRACT_VERSION
    from daecore.inference.profile import ModelRole, active_profile

    model_id = str(config.embedder_model)
    bundle = (
        Path(embedder_bundle_path)
        if embedder_bundle_path is not None
        else passage_geometry.resolve_staged_embedder_bundle(model_id)
    )
    artifacts, tokenizer_artifacts = _embedder_artifact_sets(model_id, bundle)
    corpus = active_profile().profile.placement(ModelRole.CORPUS_EMBEDDING)
    return embedding_semantic_sha256(
        contract_version=EMBEDDING_CONTRACT_VERSION,
        model=model_id,
        dimension=model_policy.infer_embed_dim(model_id),
        max_sequence=effective_embedder_max_seq(model_id),
        artifacts=artifacts,
        tokenizer_artifacts=tokenizer_artifacts,
        precision="float32-le",
        corpus_provider=str(corpus.provider),
        corpus_realization=str(corpus.realization),
    )


def semantic_contract_for_build(
    config,
    *,
    resolved_config_sha256: str,
    encrypted_index: bool,
    embedder_bundle_path: str | Path | None = None,
    passage_counter_sha256: str,
    passage_total_tokens: int,
) -> BuildSemanticContract:
    """Bind every semantic input that permits durable inference reuse."""
    from daecore.chunking.contract import CHUNKING_CONTRACT_VERSION
    from daecore.config import effective_embedder_max_seq
    from daecore.documents.readers import READER_CONTRACT_VERSION
    from daecore.documents.text import RESOLVER_CONTRACT_VERSION
    from daecore.inference.model.registry import EMBEDDING_CONTRACT_VERSION
    from daecore.inference.profile import ModelRole, active_profile
    from daecore.memory.index_projection import PROJECTION_CONTRACT_VERSION

    model_id = str(config.embedder_model)
    bundle = (
        Path(embedder_bundle_path)
        if embedder_bundle_path is not None
        else passage_geometry.resolve_staged_embedder_bundle(model_id)
    )
    embedder_artifacts, tokenizer_artifacts = _embedder_artifact_sets(
        model_id,
        bundle,
    )

    _active = active_profile()
    _corpus = _active.profile.placement(ModelRole.CORPUS_EMBEDDING)
    _query = _active.profile.placement(ModelRole.QUERY_EMBEDDING)

    return BuildSemanticContract(
        build_state_version=BUILD_STATE_VERSION,
        index_schema_version=str(schema.SCHEMA_VERSION),
        resolved_config_sha256=resolved_config_sha256,
        reader_contract_version=READER_CONTRACT_VERSION,
        chunking_contract_version=CHUNKING_CONTRACT_VERSION,
        resolver_contract_version=RESOLVER_CONTRACT_VERSION,
        embedding_contract_version=EMBEDDING_CONTRACT_VERSION,
        projection_contract_version=PROJECTION_CONTRACT_VERSION,
        passage_counter_sha256=passage_counter_sha256,
        passage_total_tokens=passage_total_tokens,
        embedder_model=model_id,
        embedder_dim=model_policy.infer_embed_dim(model_id),
        embedder_max_seq=effective_embedder_max_seq(model_id),
        embedder_artifacts=embedder_artifacts,
        tokenizer_artifacts=tokenizer_artifacts,
        precision="float32-le",
        encrypted_index=bool(encrypted_index),
        # The profile authority names the realization pair this build's
        # vectors belong to; the served generation republishes it so query
        # and delta paths can verify contract membership without guessing
        # from whatever provider the serving process prefers.
        embed_compat_contract=(
            _active.profile.embedding_compatibility.contract_id
        ),
        corpus_embed_provider=str(_corpus.provider),
        corpus_embed_realization=str(_corpus.realization),
        query_embed_realization=str(_query.realization),
        execution_profile=_active.profile.profile_id,
    )


def semantic_contract_for_workspaces(
    config,
    workspace_configs: Iterable[object],
    *,
    geometry,
    embedder_bundle_path: str | Path | None,
) -> BuildSemanticContract:
    """The contract a build of these workspaces is cut and embedded under; a build with no workspace has no
    passage geometry."""
    return semantic_contract_for_build(
        config,
        resolved_config_sha256=resolved_config_sha256_from_configs(workspace_configs),
        encrypted_index=True,
        embedder_bundle_path=embedder_bundle_path,
        passage_counter_sha256=geometry.counter.identity if geometry is not None else "0" * 64,
        passage_total_tokens=geometry.max_total_tokens if geometry is not None else 1,
    )


def stamp_index_identity(
    conn,
    config,
    *,
    embedder_model: str,
    embedder_dim: int,
    watermark: metadata.IndexWatermark,
    config_hash: str,
) -> None:
    """Stamp what every whole or scoped build records: embedder, freshness and configuration."""
    from daecore.config import AUTHORITY_GEOMETRY_HASH_META, effective_embedder_max_seq
    from daecore.inference.model.registry import embed_model_fingerprint

    metadata.set_meta(conn, "embedder_model", embedder_model)
    metadata.set_meta(conn, "embedder_fingerprint", embed_model_fingerprint(embedder_model))
    metadata.set_meta(conn, "embedder_dim", str(embedder_dim))
    metadata.set_meta(conn, "embedder_max_seq", str(effective_embedder_max_seq(embedder_model)))
    watermark.stamp(conn)
    metadata.set_meta(conn, "config_hash", config_hash)
    authority_geometry_hash = getattr(config, "authority_geometry_hash", None)
    if authority_geometry_hash:
        metadata.set_meta(conn, AUTHORITY_GEOMETRY_HASH_META, authority_geometry_hash)


__all__ = [
    "BuildIdentityError",
    "embedding_semantic_sha256_for_config",
    "resolved_config_sha256_from_configs",
    "semantic_contract_for_build",
    "semantic_contract_for_workspaces",
    "stamp_index_identity",
]
