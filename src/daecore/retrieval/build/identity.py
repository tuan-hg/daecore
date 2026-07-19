"""Build identity derivation from frozen workspace inputs."""
from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Iterable, Mapping
from pathlib import Path

from daecore import envconf, storage
from daecore.retrieval.build.contract import (
    BUILD_STATE_VERSION,
    ArtifactDigest,
    BuildSemanticContract,
    SourceRevision,
    SourceSnapshotItem,
    WorkspaceSourcePosture,
    embedding_semantic_sha256,
)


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


def source_revision_from_configs(
    configs: Iterable[object],
    *,
    include_auto_by_workspace: Mapping[str, bool] | None = None,
) -> SourceRevision:
    """Derive exact source membership from admission-frozen content bytes."""
    items: list[SourceSnapshotItem] = []
    postures: list[WorkspaceSourcePosture] = []
    for config in configs:
        workspace_id = str(getattr(config, "workspace_id", "") or "")
        if not workspace_id:
            raise ValueError("resolved build config has no workspace id")
        has_auto = any(
            getattr(source, "parser", None) == "auto"
            for source in getattr(config, "sources", ())
        )
        if has_auto and include_auto_by_workspace is None:
            raise ValueError(
                f"workspace {workspace_id!r} has auto sources without an "
                "effective scanner posture"
            )
        postures.append(
            WorkspaceSourcePosture(
                workspace_id=workspace_id,
                include_auto=bool(
                    include_auto_by_workspace
                    and include_auto_by_workspace.get(workspace_id, False)
                ),
            )
        )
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
    return SourceRevision.from_items(items, workspace_postures=postures)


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


def induction_artifacts_from_configs(
    configs: Iterable[object],
) -> tuple[ArtifactDigest, ...]:
    """Bind each workspace's generated parser rules, including absence."""
    from daecore.parsers.induced_rules import SIDECAR_PATH

    absent = hashlib.sha256(b"daecore:induced-rules:absent").hexdigest()
    artifacts = []
    for config in configs:
        workspace_id = str(getattr(config, "workspace_id", "") or "")
        if not workspace_id:
            raise ValueError("resolved build config has no workspace id")
        path = Path(config.repo_root) / SIDECAR_PATH
        artifacts.append(
            ArtifactDigest(
                name=f"{workspace_id}/{SIDECAR_PATH}",
                sha256=_file_sha256(path) if path.is_file() else absent,
            )
        )
    return tuple(sorted(artifacts))


def _bundle_artifacts(root: Path) -> tuple[ArtifactDigest, ...]:
    if not root.is_dir():
        raise ValueError(f"model bundle is not a directory: {root}")
    return tuple(
        ArtifactDigest(path.relative_to(root).as_posix(), _file_sha256(path))
        for path in sorted(root.rglob("*"))
        if path.is_file() and ".tmp." not in path.name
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


def _resolve_embedder_bundle(model_id: str) -> Path | None:
    if model_id.startswith("daecore/"):
        configured = envconf.get("DAECORE_LORA_ONNX_DIR")
        return Path(configured) if configured else None
    from daecore.inference.model_registry import (
        _staged_dir,
        _staged_ok,
        get_embed_spec,
    )

    spec = get_embed_spec(model_id)
    if spec is None:
        return None
    staged = _staged_dir(model_id)
    return staged if _staged_ok(staged, spec) else None


def stage_embedder_bundle(model_id: str) -> Path | None:
    """Stage registered artifacts without constructing an inference session."""
    if model_id.startswith("daecore/"):
        return _resolve_embedder_bundle(model_id)
    from daecore.inference.model_registry import register_embed_model

    staged = register_embed_model(model_id)
    return Path(staged) if staged is not None else None


def embedding_semantic_sha256_for_config(
    config,
    *,
    embedder_bundle_path: str | Path | None = None,
) -> str:
    """Compute the cache key used by every generation producer."""
    from daecore.config.schema import _effective_embedder_max_seq
    from daecore.inference import EMBEDDING_CONTRACT_VERSION

    model_id = str(config.embedder_model)
    bundle = (
        Path(embedder_bundle_path)
        if embedder_bundle_path is not None
        else _resolve_embedder_bundle(model_id)
    )
    artifacts, tokenizer_artifacts = _embedder_artifact_sets(model_id, bundle)
    return embedding_semantic_sha256(
        contract_version=EMBEDDING_CONTRACT_VERSION,
        model=model_id,
        dimension=storage.infer_embed_dim(model_id),
        max_sequence=_effective_embedder_max_seq(model_id),
        artifacts=artifacts,
        tokenizer_artifacts=tokenizer_artifacts,
        precision="float32-le",
    )


def semantic_contract_for_build(
    config,
    *,
    resolved_config_sha256: str,
    classifier,
    encrypted_index: bool,
    embedder_bundle_path: str | Path | None = None,
    parser_artifacts: Iterable[ArtifactDigest] = (),
) -> BuildSemanticContract:
    """Bind every semantic input that permits durable inference reuse."""
    from daecore.config.schema import _effective_embedder_max_seq
    from daecore.inference import EMBEDDING_CONTRACT_VERSION
    from daecore.memory.index_projection import PROJECTION_CONTRACT_VERSION
    from daecore.parsers import PARSER_CONTRACT_VERSION
    from daecore.retrieval.recall_policy import FACET_CONTRACT_VERSION

    model_id = str(config.embedder_model)
    bundle = (
        Path(embedder_bundle_path)
        if embedder_bundle_path is not None
        else _resolve_embedder_bundle(model_id)
    )
    embedder_artifacts, tokenizer_artifacts = _embedder_artifact_sets(
        model_id,
        bundle,
    )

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
        index_schema_version=str(storage.SCHEMA_VERSION),
        resolved_config_sha256=resolved_config_sha256,
        parser_contract_version=PARSER_CONTRACT_VERSION,
        facet_contract_version=FACET_CONTRACT_VERSION,
        embedding_contract_version=EMBEDDING_CONTRACT_VERSION,
        projection_contract_version=PROJECTION_CONTRACT_VERSION,
        parser_artifacts=tuple(sorted(parser_artifacts)),
        embedder_model=model_id,
        embedder_dim=storage.infer_embed_dim(model_id),
        embedder_max_seq=_effective_embedder_max_seq(model_id),
        embedder_artifacts=embedder_artifacts,
        tokenizer_artifacts=tokenizer_artifacts,
        classifier_version=classifier_version,
        classifier_artifacts=classifier_artifacts,
        tau_version=tau_version,
        precision="float32-le",
        encrypted_index=bool(encrypted_index),
    )


__all__ = [
    "BuildIdentityError",
    "embedding_semantic_sha256_for_config",
    "induction_artifacts_from_configs",
    "resolved_config_sha256_from_configs",
    "select_build_classifier",
    "semantic_contract_for_build",
    "source_revision_from_configs",
    "stage_embedder_bundle",
]
