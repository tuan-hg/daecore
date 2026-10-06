"""Build identity derivation from frozen workspace inputs."""
from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Iterable
from functools import lru_cache
from pathlib import Path

from daecore.retrieval.build.contract import (
    BUILD_STATE_VERSION,
    ArtifactDigest,
    BuildSemanticContract,
    SourceRevision,
    SourceSnapshotItem,
    embedding_semantic_sha256,
)
from daecore.storage.index import model_policy, schema


class BuildIdentityError(ValueError):
    """Raised when one candidate would mix incompatible build identities."""


def _classifier_identity(classifier: object) -> tuple[str, str, str, str | None]:
    model_dir = getattr(classifier, "model_dir", None)
    normalized_model_dir = None
    if model_dir is not None:
        normalized_model_dir = os.path.normcase(
            str(Path(model_dir).expanduser().resolve())
        )
    cls = type(classifier)
    return (
        f"{cls.__module__}.{cls.__qualname__}",
        str(getattr(classifier, "version", None) or ""),
        str(getattr(classifier, "tau_version", None) or ""),
        normalized_model_dir,
    )


def select_build_classifier(classifiers: Iterable[object | None]) -> object | None:
    """Return the shared classifier after rejecting mixed build identities.

    A global candidate may contain workspace-specific enablement, but every
    classifier that contributes stamps must resolve to the same implementation,
    version, thresholds, and artifact directory. The workspace registry hash
    binds which workspaces enable classification; this check prevents one
    resumable candidate from combining incompatible inference outputs.
    """
    selected = None
    selected_identity = None
    for classifier in classifiers:
        if classifier is None:
            continue
        identity = _classifier_identity(classifier)
        if selected is None:
            selected = classifier
            selected_identity = identity
            continue
        if identity != selected_identity:
            raise BuildIdentityError(
                "registered workspaces resolved different classifier identities; "
                "one index generation cannot mix their inference outputs"
            )
    return selected


def source_revision_from_configs(configs: Iterable[object]) -> SourceRevision:
    """Derive exact source membership from admission-frozen content bytes."""
    items: list[SourceSnapshotItem] = []
    for config in configs:
        workspace_id = str(getattr(config, "workspace_id", "") or "")
        if not workspace_id:
            raise ValueError("resolved build config has no workspace id")
        store = getattr(config, "discovery_content_snapshot_store", None)
        if store is None:
            raise ValueError(
                f"workspace {workspace_id!r} has no frozen source snapshot"
            )
        for source in getattr(config, "sources", ()):
            source_name = str(getattr(source, "name", "") or "")
            if not source_name:
                raise ValueError(
                    f"workspace {workspace_id!r} has a source without a name"
                )
            for fingerprint in store.source_inventory_for(source_name):
                items.append(
                    SourceSnapshotItem(
                        workspace_id=workspace_id,
                        source_name=source_name,
                        normalized_path=str(fingerprint.rel_path).replace("\\", "/"),
                        content_sha256=str(fingerprint.sha256),
                    )
                )
    return SourceRevision.from_items(items)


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


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def _bundle_artifacts(root: Path) -> tuple[ArtifactDigest, ...]:
    """Digest the MODEL files under a bundle directory.

    Daecore's own delivery metadata (`.daecore-bundle.json`, the
    `.daecore-verified.json` stamp) is lifecycle state, not model identity:
    the verification stamp is written by the first readiness probe AFTER
    staging publishes the bundle, so including it would flip the embedding
    semantic identity between a build and the next scoped-rebuild gate over
    byte-identical model artifacts — collapsing every scoped update into a
    full rebuild."""
    if not root.is_dir():
        raise ValueError(f"model bundle is not a directory: {root}")
    return tuple(
        ArtifactDigest(path.relative_to(root).as_posix(), _file_sha256(path))
        for path in sorted(root.rglob("*"))
        if path.is_file()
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


def resolve_staged_embedder_bundle(model_id: str) -> Path | None:
    """Return an already-qualified bundle without downloading or migrating it."""
    from daecore.inference.model.assets import bundle_ready
    from daecore.inference.model.registry import embed_bundle

    bundle = embed_bundle(model_id)
    if bundle is None:
        return None
    return bundle.dir() if bundle_ready(bundle) else None


def stage_embedder_bundle(model_id: str) -> Path | None:
    """Stage registered artifacts without constructing an inference session."""
    from daecore.inference.model.registry import register_embed_model

    staged = register_embed_model(model_id)
    return Path(staged)


def stage_passage_tokenizer(
    model_id: str,
    *,
    embedder_bundle_path: str | Path | None,
) -> Path:
    """Return staged tokenizer bytes without constructing an ONNX session."""

    if embedder_bundle_path is not None:
        tokenizer = Path(embedder_bundle_path) / "tokenizer.json"
        if not tokenizer.is_file():
            raise ValueError(f"embedder bundle has no tokenizer.json: {embedder_bundle_path}")
        return tokenizer
    raise ValueError(
        f"release embedder {model_id!r} requires its verified managed bundle"
    )


def _tokenizer_file_stamp(path: Path) -> tuple[int, int, int, int, int]:
    stat = path.stat()
    return (
        int(stat.st_dev),
        int(stat.st_ino),
        int(stat.st_size),
        int(stat.st_mtime_ns),
        int(stat.st_ctime_ns),
    )


@lru_cache(maxsize=16)
def _cached_content_tokenizer_fingerprint(
    tokenizer_path: str,
    tokenizer_stamp: tuple[int, int, int, int, int],
) -> str:
    del tokenizer_stamp
    from daecore.inference.sequence_budget import content_tokenizer_fingerprint

    return content_tokenizer_fingerprint(tokenizer_path)


@lru_cache(maxsize=16)
def _cached_passage_counter(
    retrieval_tokenizer: str,
    retrieval_stamp: tuple[int, int, int, int, int],
    reranker_tokenizer: str | None,
    reranker_stamp: tuple[int, int, int, int, int] | None,
):
    """Reuse tokenizer parses and token-count caches until staged bytes move."""

    del retrieval_stamp, reranker_stamp
    from daecore.chunking.counter import CompositeTotalTokenCounter

    files = {"retrieval": Path(retrieval_tokenizer)}
    if reranker_tokenizer is not None:
        files["reranker"] = Path(reranker_tokenizer)
    return CompositeTotalTokenCounter.from_files(files)


def passage_geometry_for_config(
    config,
    *,
    embedder_bundle_path: str | Path | None = None,
):
    """Construct exact passage geometry for every registered consumer."""

    from daecore.chunking.geometry import HybridChunkGeometry
    from daecore.config import effective_embedder_max_seq
    from daecore.inference.roles.lora_reranker import RERANK_BUNDLE_SPECS
    from daecore.inference.sequence_budget import (
        RETRIEVAL_PASSAGE_TOTAL_TOKENS,
    )

    model_id = str(config.embedder_model)
    bundle = (
        embedder_bundle_path
        if embedder_bundle_path is not None
        else stage_embedder_bundle(model_id)
    )
    tokenizer = stage_passage_tokenizer(
        model_id,
        embedder_bundle_path=bundle,
    )
    reranker_tokenizer: Path | None = None
    total_token_limits = [
        RETRIEVAL_PASSAGE_TOTAL_TOKENS,
        effective_embedder_max_seq(model_id),
    ]
    reranker_model = str(config.reranker_model)
    reranker_spec = RERANK_BUNDLE_SPECS.get(reranker_model)
    if reranker_spec is not None:
        reranker_profile = reranker_spec.sequence_profile
        if reranker_profile is None:
            raise BuildIdentityError("registered reranker has no sequence profile")
        passage_contract = reranker_spec.passage_geometry_identity()
        if passage_contract is None:
            raise BuildIdentityError("registered reranker has no passage geometry identity")
        observed_content_tokenizer = _cached_content_tokenizer_fingerprint(
            str(tokenizer.resolve()),
            _tokenizer_file_stamp(tokenizer),
        )
        if observed_content_tokenizer == reranker_spec.content_tokenizer_sha256:
            reranker_tokenizer = tokenizer
        else:
            from daecore.inference.roles.lora_reranker import stage_reranker_tokenizer

            reranker_tokenizer = stage_reranker_tokenizer(reranker_model)
            if reranker_tokenizer is None:
                raise BuildIdentityError(
                    "registered reranker tokenizer could not be staged for passage geometry"
                )
            if (
                _cached_content_tokenizer_fingerprint(
                    str(reranker_tokenizer.resolve()),
                    _tokenizer_file_stamp(reranker_tokenizer),
                )
                != reranker_spec.content_tokenizer_sha256
            ):
                raise BuildIdentityError(
                    "staged reranker tokenizer does not match its registered passage geometry"
                )
        total_token_limits.append(int(reranker_profile.passage_total_tokens))
    counter = _cached_passage_counter(
        str(tokenizer.resolve()),
        _tokenizer_file_stamp(tokenizer),
        str(reranker_tokenizer.resolve()) if reranker_tokenizer is not None else None,
        (
            _tokenizer_file_stamp(reranker_tokenizer)
            if reranker_tokenizer is not None
            else None
        ),
    )
    if reranker_spec is not None:
        observed_template_tokens = counter.count_each("")["reranker"]
        if observed_template_tokens != reranker_profile.single_template_tokens:
            raise BuildIdentityError(
                "retrieval and reranker single-passage template costs differ"
            )
    return HybridChunkGeometry(
        counter=counter,
        max_total_tokens=min(total_token_limits),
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
        else resolve_staged_embedder_bundle(model_id)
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
    classifier,
    encrypted_index: bool,
    embedder_bundle_path: str | Path | None = None,
    passage_counter_sha256: str,
    passage_total_tokens: int,
) -> BuildSemanticContract:
    """Bind every semantic input that permits durable inference reuse."""
    from daecore.chunking.contract import CHUNKING_CONTRACT_VERSION
    from daecore.config import effective_embedder_max_seq
    from daecore.documents.text import RESOLVER_CONTRACT_VERSION
    from daecore.inference.model.registry import EMBEDDING_CONTRACT_VERSION
    from daecore.inference.profile import ModelRole, active_profile
    from daecore.memory.index_projection import PROJECTION_CONTRACT_VERSION
    from daecore.parsers import PARSER_CONTRACT_VERSION
    from daecore.retrieval.recall_policy import FACET_CONTRACT_VERSION

    model_id = str(config.embedder_model)
    bundle = (
        Path(embedder_bundle_path)
        if embedder_bundle_path is not None
        else resolve_staged_embedder_bundle(model_id)
    )
    embedder_artifacts, tokenizer_artifacts = _embedder_artifact_sets(
        model_id,
        bundle,
    )

    _active = active_profile()
    _corpus = _active.profile.placement(ModelRole.CORPUS_EMBEDDING)
    _query = _active.profile.placement(ModelRole.QUERY_EMBEDDING)

    classifier_artifacts: tuple[ArtifactDigest, ...] = ()
    classifier_version = None
    tau_version = None
    if classifier is not None:
        classifier_version = str(getattr(classifier, "version", None) or "") or None
        tau_version = str(getattr(classifier, "tau_version", None) or "") or None
        model_dir = getattr(classifier, "model_dir", None)
        if model_dir is not None:
            classifier_artifacts = _bundle_artifacts(Path(model_dir))

    return BuildSemanticContract(
        build_state_version=BUILD_STATE_VERSION,
        index_schema_version=str(schema.SCHEMA_VERSION),
        resolved_config_sha256=resolved_config_sha256,
        parser_contract_version=PARSER_CONTRACT_VERSION,
        chunking_contract_version=CHUNKING_CONTRACT_VERSION,
        resolver_contract_version=RESOLVER_CONTRACT_VERSION,
        facet_contract_version=FACET_CONTRACT_VERSION,
        embedding_contract_version=EMBEDDING_CONTRACT_VERSION,
        projection_contract_version=PROJECTION_CONTRACT_VERSION,
        passage_counter_sha256=passage_counter_sha256,
        passage_total_tokens=passage_total_tokens,
        embedder_model=model_id,
        embedder_dim=model_policy.infer_embed_dim(model_id),
        embedder_max_seq=effective_embedder_max_seq(model_id),
        embedder_artifacts=embedder_artifacts,
        tokenizer_artifacts=tokenizer_artifacts,
        classifier_version=classifier_version,
        classifier_artifacts=classifier_artifacts,
        tau_version=tau_version,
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


__all__ = [
    "BuildIdentityError",
    "embedding_semantic_sha256_for_config",
    "passage_geometry_for_config",
    "resolve_staged_embedder_bundle",
    "resolved_config_sha256_from_configs",
    "select_build_classifier",
    "semantic_contract_for_build",
    "source_revision_from_configs",
    "stage_embedder_bundle",
    "stage_passage_tokenizer",
]
