"""Rebuilding one workspace's rows into the index."""
from __future__ import annotations

from daecore import file_probe
from daecore.config import Config
from daecore.retrieval import freshness
from daecore.retrieval.build import global_build
from daecore.storage.index import (
    connections,
    metadata,
)


def workspace_refresh_requires_global(config: Config, registry, workspace_id: str) -> bool:
    """Read-only projection of the scoped builder's full-rebuild fallbacks."""
    entry = next(
        (item for item in registry.workspaces if item.workspace_id == workspace_id),
        None,
    )
    serving, pointer_repair_required = global_build.resolve_rebuild_source(config.index_path)
    if pointer_repair_required:
        return True
    if entry is None or not file_probe.path_exists(serving):
        return True
    # One read-only connection answers every check below.
    try:
        probe = connections.open_db_readonly(serving, allow_wal=True, require_current_schema=True, metadata_only=True)
    except Exception:  # noqa: BLE001 - uncertainty requires the safe full path
        return True
    try:
        if probe.execute('SELECT 1 FROM chunks LIMIT 1').fetchone() is None:
            return True
        indexed_model = metadata.get_meta(probe, 'embedder_model')
        if indexed_model and indexed_model != config.embedder_model:
            return True
        from daecore.retrieval.build.identity import (
            embedding_semantic_sha256_for_config,
            passage_geometry_for_config,
            resolve_staged_embedder_bundle,
        )

        expected_embedding_semantics = embedding_semantic_sha256_for_config(config)
        staged_bundle = resolve_staged_embedder_bundle(config.embedder_model)
        if staged_bundle is None:
            return True
        expected_geometry = passage_geometry_for_config(
            config,
            embedder_bundle_path=staged_bundle,
        )
        if metadata.get_meta(probe, 'embedding_semantic_sha256') != expected_embedding_semantics:
            return True
        return bool(freshness.copy_contract_mismatches(probe, expected_geometry))
    except Exception:  # noqa: BLE001 - uncertainty requires the safe full path
        return True
    finally:
        probe.close()
