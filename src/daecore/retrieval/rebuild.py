"""Rebuild preparation and dispatch, independent of command rendering.

Callers retain admission, generation leases they already hold, and outer
transactions. This owner selects the existing build path and carries the
publication callbacks through without acquiring another maintenance fence.
"""
from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING

from daecore import envconf, exception_text, file_probe
from daecore.retrieval.index_state import (
    derived_index_artifacts_exist as derived_index_artifacts_exist,
)
from daecore.retrieval.index_state import memory_only_index_exists as memory_only_index_exists

if TYPE_CHECKING:
    from daecore.config import Config
    from daecore.retrieval.build.source_selection import CapturedSources


@dataclass(frozen=True)
class RebuildPreflightState:
    """Read-only evidence available before a refresh starts expensive work."""

    served_chunks: int | None = None
    served_embedder_model: str | None = None
    served_embedder_dim: str | None = None
    served_embedder_max_seq: str | None = None
    served_embedding_semantic_sha256: str | None = None
    served_geometry_version: str | None = None
    served_chunking_contract_version: str | None = None
    candidate_name: str | None = None
    candidate_chunks: int | None = None
    candidate_vectors: int | None = None
    candidate_top_sources: tuple[tuple[str, int], ...] = ()
    historical_embed_ms: float | None = None
    historical_perf_sig: str | None = None
    inspection_error: str | None = None


def inspect_rebuild(config) -> RebuildPreflightState:
    """Inspect served/candidate generations without opening a writer."""
    from daecore.storage.index import connections, metadata, pointer
    from daecore.storage.index import generations as gens

    values: dict[str, object] = {}
    errors: list[str] = []
    base = Path(config.index_path)
    try:
        served = pointer.resolve_index_path(base)
        if file_probe.path_exists(served):
            conn = connections.open_db_readonly(served, allow_wal=True)
            try:
                values.update(
                    served_chunks=int(conn.execute(
                        "SELECT COUNT(*) FROM chunks WHERE memory_id IS NULL"
                    ).fetchone()[0]),
                    served_embedder_model=metadata.get_meta(conn, "embedder_model"),
                    served_embedder_dim=metadata.get_meta(conn, "embedder_dim"),
                    served_embedder_max_seq=metadata.get_meta(
                        conn, "embedder_max_seq"
                    ),
                    served_embedding_semantic_sha256=metadata.get_meta(
                        conn, "embedding_semantic_sha256"
                    ),
                    served_geometry_version=metadata.get_meta(
                        conn, "geometry_version"
                    ),
                    served_chunking_contract_version=metadata.get_meta(
                        conn, "chunking_contract_version"
                    ),
                )
                try:
                    perf = json.loads(
                        metadata.get_meta(conn, "ingest_perf") or "{}"
                    )
                    last = perf.get("last") if isinstance(perf, dict) else None
                    if isinstance(last, dict) and last.get("embed_ms") is not None:
                        values["historical_embed_ms"] = float(last["embed_ms"])
                        values["historical_perf_sig"] = str(perf.get("sig") or "")
                except (TypeError, ValueError):
                    pass
            finally:
                conn.close()
    except Exception as exc:  # noqa: BLE001 - preflight evidence is advisory
        errors.append(f"served index: {exception_text.error_kind(exc)}")

    try:
        candidate = gens.next_generation_candidate(base)
        if candidate is not None:
            values["candidate_name"] = candidate.name
            conn = connections.open_db_readonly(candidate, allow_wal=True)
            try:
                try:
                    values["candidate_chunks"] = int(conn.execute(
                        "SELECT COUNT(*) FROM chunks WHERE memory_id IS NULL"
                    ).fetchone()[0])
                    values["candidate_vectors"] = int(conn.execute(
                        "SELECT COUNT(*) FROM chunks "
                        "JOIN chunk_vectors ON chunk_vectors.rowid = chunks.rowid "
                        "WHERE chunks.memory_id IS NULL"
                    ).fetchone()[0])
                    values["candidate_top_sources"] = tuple(
                        (str(row[0] or "<unknown>"), int(row[1]))
                        for row in conn.execute(
                            "SELECT COALESCE(NULLIF(source_path, ''), source, '<unknown>'), "
                            "COUNT(*) AS chunk_count FROM chunks "
                            "WHERE memory_id IS NULL GROUP BY 1 "
                            "ORDER BY chunk_count DESC, 1 LIMIT 3"
                        ).fetchall()
                    )
                except Exception:  # noqa: BLE001 - a pre-schema candidate is valid
                    pass
            finally:
                conn.close()
    except Exception as exc:  # noqa: BLE001 - build performs authoritative validation
        errors.append(f"candidate: {exception_text.error_kind(exc)}")

    if errors:
        values["inspection_error"] = "; ".join(errors)
    return RebuildPreflightState(**values)


def wait_for_manual_build(run_build, *, on_wait=None):
    """Wait once for an automatic build to yield to held manual priority."""
    from daecore.storage.index.generations import GenerationLeaseHeldError

    budget = float(envconf.get('DAECORE_REFRESH_PRIORITY_WAIT_SEC'))
    deadline = time.monotonic() + max(0.0, budget)
    announced = False
    while True:
        try:
            return run_build()
        except GenerationLeaseHeldError:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise
            if not announced:
                announced = True
                if on_wait is not None:
                    on_wait(budget)
            time.sleep(min(2.0, remaining))


def rebuild_index(
    config, registry, *, workspace_id=None, cold=False,
    workspace_config_overrides=None, precommit_validator=None,
    yield_to_manual_priority=False,
    persist_workspace_availability=True,
    checked_sources=None,
):
    """Select one full or scoped rebuild of the same kernel.

    This is an execution boundary, not operation admission. The caller has
    already resolved its allowed sources and owns any outer recovery fence.
    A fenced restore can observe roots without changing configuration; every
    ordinary refresh also publishes those observations to the registry.
    """
    if workspace_id is not None:
        if not persist_workspace_availability:
            raise ValueError('read-only workspace observations require a fenced whole-index rebuild')
        if cold or precommit_validator is not None or checked_sources is not None:
            raise ValueError('workspace rebuild received whole-index publication options')
        options = {}
        if workspace_config_overrides is not None:
            options['workspace_config_overrides'] = workspace_config_overrides
        if yield_to_manual_priority:
            options['yield_to_manual_priority'] = True
        return build_workspace_index(config, registry, workspace_id, **options)
    options = {}
    for name, value in (
        ('workspace_config_overrides', workspace_config_overrides),
        ('precommit_validator', precommit_validator),
        ('checked_sources', checked_sources),
    ):
        if value is not None:
            options[name] = value
    if cold:
        options['cold'] = True
    if yield_to_manual_priority:
        options['yield_to_manual_priority'] = True
    if not persist_workspace_availability:
        options['persist_workspace_availability'] = False
    return build_global_index(config, registry, **options)


def build_global_index(
    config: Config,
    registry,
    *,
    cold: bool = False,
    persist_workspace_availability: bool = True,
    workspace_config_overrides: dict[str, Config | None] | None = None,
    precommit_validator: Callable[[Path], None] | None = None,
    target_encryption_key: bytes | None = None,
    yield_to_manual_priority: bool = False,
    checked_sources: CapturedSources | None = None,
    restore_memory_only: bool = False,
) -> dict:
    """Pin the corpus policy and build a full generation under the lease.

    A completed publication records the elapsed time for reports after the
    lease is released. A withheld publication keeps the prior duration.
    """
    from daecore.retrieval.build import discovery, global_build
    from daecore.storage.index import generations as gens

    config = discovery._pin_build_authority_revision(config, registry)
    started = time.perf_counter()
    with gens.generation_lease(config.index_path):
        result = rebuild_index_leased(
            config,
            registry,
            cold=cold,
            persist_workspace_availability=persist_workspace_availability,
            workspace_config_overrides=workspace_config_overrides,
            precommit_validator=precommit_validator,
            target_encryption_key=target_encryption_key,
            yield_to_manual_priority=yield_to_manual_priority,
            checked_sources=checked_sources,
            restore_memory_only=restore_memory_only,
        )
    global_build.finish_global_build(config, result, started=started)
    return result


def build_workspace_index(
    config: Config,
    registry,
    workspace_id: str,
    *,
    workspace_config_override: Config | None = None,
    workspace_config_overrides: dict[str, Config | None] | None = None,
    yield_to_manual_priority: bool = False,
) -> dict:
    """Incrementally (re)index ONLY `workspace_id` into the shared global index,
    surgically replacing that workspace's rows in one transaction and leaving
    every OTHER workspace + the memory store untouched. `daecore add <dir>`
    uses this so adding/updating one repo is O(that repo), not O(all registered
    workspaces) -- no re-walk / re-admit / re-embed of the others.

    Falls back to the trusted full `build_global_index` whenever a scoped update
    is not provably safe: the index is absent or empty (nothing to merge into),
    or the on-disk embedder differs from the configured one (every stored
    vector would be a stale / dim-mismatched cache miss). An index holding only
    memory still takes the scoped path for its first workspace; document writes
    judge memory citations again in the same transaction.

    Embeddings are computed BEFORE the write transaction (ONNX inference is slow);
    the delete+insert+meta then commit atomically, so a mid-embed failure leaves
    the live index untouched and a tx error rolls back cleanly.

    The surgical replacement runs against a fresh GENERATION copy of the
    serving index (``VACUUM INTO`` — consistent under a concurrent WAL
    writer), installed by atomic pointer flip only after the transaction
    commits and the artifact passes quick_check. The serving generation is
    never written, so a live daemon's own index writers cannot interleave
    with this out-of-process build.
    """
    from daecore.retrieval import workspace_resolution
    from daecore.retrieval.build import discovery, global_build, results, workspace_build
    from daecore.storage.index import generations as gens
    from daecore.storage.index import metadata, model_policy

    # Intentionally NOT residency-gated: a scoped/delta update is BuildClass.DELTA,
    # which never escalates to the offline path (it degrades to the least
    # restrictive non-offline mode instead), so there is nothing for a gate to
    # decide here. The full-build fallback below re-enters `build_global_index`,
    # which gates as FULL/COLD.
    src_path = Path(config.index_path)
    serving, _pointer_repair_required = global_build.resolve_rebuild_source(src_path)
    entry = next(
        (e for e in registry.workspaces if e.workspace_id == workspace_id), None,
    )
    if entry is not None and entry.disabled:
        raise ValueError(
            f"workspace {entry.display_name!r} is disabled and cannot be "
            f"rebuilt — enable it with `daecore enable {entry.display_name}` "
            "first"
        )
    if workspace_config_overrides is None:
        workspace_config_overrides = (
            {workspace_id: workspace_config_override}
            if workspace_config_override is not None else None
        )
    elif workspace_config_override is None:
        workspace_config_override = workspace_config_overrides.get(workspace_id)
    if (workspace_config_overrides is not None and workspace_id in workspace_config_overrides
            and workspace_config_overrides[workspace_id] is None):
        return results.publication_result(
            mode='workspace', skipped=[workspace_id], publication_incomplete='workspace-unavailable-at-approval',
        )
    if workspace_build.workspace_refresh_requires_global(config, registry, workspace_id):
        return build_global_index(
            config, registry,
            workspace_config_overrides=workspace_config_overrides,
            yield_to_manual_priority=yield_to_manual_priority,
        )

    config = discovery._pin_build_authority_revision(config, registry)
    effective_embedder = config.embedder_model
    effective_dim = model_policy.infer_embed_dim(effective_embedder)

    if config.authority_geometry_hash is not None:
        from daecore.workspace.availability import prepare_refresh

        registry, unavailable = prepare_refresh(registry, {workspace_id})
        entry = registry.get(workspace_id)
        if entry is None:
            raise ValueError('workspace is no longer registered')
        if unavailable:
            return results.publication_result(
                mode='workspace', skipped=[workspace_id], unavailable_workspaces=unavailable,
                publication_incomplete='workspace-unavailable',
            )

    pcfg = workspace_config_override or workspace_resolution.resolve_workspace_config(
        entry, embedder_model=effective_embedder, freeze_inputs=True,
    )
    if pcfg is None:
        return build_global_index(config, registry, yield_to_manual_priority=yield_to_manual_priority)
    if pcfg.workspace_id != workspace_id:
        pcfg = replace(pcfg, workspace_id=workspace_id)
    # Lets an operator force a populated→empty scoped wipe past the fail-closed
    # guards when the rows are replaced.
    allow_empty = bool(envconf.get('DAECORE_ALLOW_EMPTY_REBUILD'))
    watermark = metadata.IndexWatermark.now()
    with gens.generation_lease(src_path):
        return rebuild_index_leased(
            config, registry, workspace=pcfg, entry=entry, serving=serving,
            embedder_dim=effective_dim, allow_empty=allow_empty, watermark=watermark,
        )


def rebuild_index_leased(config, registry, *, workspace=None, **options):
    """Build the selected scope while the caller holds the generation lease.

    A scoped caller supplies the workspace it resolved during preflight,
    including any approved inputs. A scoped request that fell back to a
    full build enters here with the full build's options.
    """
    if workspace is not None:
        from daecore.retrieval.build.workspace_build import build_workspace_index_leased

        return build_workspace_index_leased(config, registry, workspace, **options)
    from daecore.retrieval.build.global_build import build_global_index_leased

    return build_global_index_leased(config, registry, **options)


def rebuild_restored_memories(config, registry):
    """Publish restored memory when no workspace is enabled."""
    from daecore.workspace.registry import Registry

    return build_global_index(
        config, registry if registry is not None else Registry(), cold=True,
        persist_workspace_availability=False, restore_memory_only=True,
    )


def addition_index_target(base):
    """Return the serving path, or prove a private first generation can be reserved."""
    from daecore.storage.index import generations
    from daecore.storage.index.pointer import resolve_index_path

    serving = resolve_index_path(base)
    if file_probe.path_exists(serving):
        return serving
    generations.refuse_next_generation_candidate(base)
    return None


def project_additions(config, records, *, encryption_key, undo, roots, kept=None, scopes=(), on_embed=None, on_projected=None):
    """Project the selected canonical rows under one generation lease, then return the generation verified."""
    import hashlib
    from contextlib import closing
    from itertools import batched
    from pathlib import Path

    from daecore.config import registry_signature
    from daecore.memory.index_projection import (
        project_linked_citations,
        project_selected,
        require_projection_profile,
        verify_selected_projection,
    )
    from daecore.operations.context import require_operation_authority
    from daecore.operations.contract import Authority, Effect
    from daecore.retrieval.build import identity
    from daecore.retrieval.embedders import BuildEmbedderLease
    from daecore.storage.index import connections, generations, metadata, model_policy
    from daecore.storage.index.chunk_projection import init_schema
    from daecore.workspace.registry import Registry

    require_operation_authority(Authority.INDEX_GENERATION, Effect.REPLACE)
    from daecore.testing.crashpoints import crashpoint

    base = Path(config.index_path)
    dimensions = model_policy.infer_embed_dim(config.embedder_model)
    judgements = hashlib.sha256()
    scopes = frozenset(scopes)
    with generations.generation_lease(base):
        serving = addition_index_target(base)
        first = serving is None
        target = generations.begin_generation(base) if first else serving
        undo.select_target(target, first=first)
        embedder = BuildEmbedderLease(model_id=config.embedder_model)
        try:
            with closing(connections.open_db(target, encryption_key=encryption_key)) as conn:
                with undo.track_catalog(conn):
                    if first:
                        init_schema(conn, embed_dim=dimensions)
                        contract = identity.semantic_contract_for_build(
                            config, resolved_config_sha256=identity.resolved_config_sha256_from_configs(()),
                            encrypted_index=True, passage_counter_sha256='0' * 64, passage_total_tokens=1,
                            embedder_bundle_path=identity.stage_embedder_bundle(config.embedder_model),
                        )
                        empty_signature = registry_signature(Registry(), config.embedder_model, config.reranker_model,
                                                             authority_geometry_hash=config.authority_geometry_hash)
                        identity.stamp_index_identity(conn, config, embedder_model=config.embedder_model,
                                                      embedder_dim=dimensions, watermark=metadata.IndexWatermark.now(),
                                                      config_hash=empty_signature)
                        for key, value in contract.serving_meta().items():
                            metadata.set_meta(conn, key, value)
                    require_projection_profile(conn, config, dimensions)
                    if not first:
                        undo.capture(conn)
                    with closing(records()) as additions:
                        projected = project_selected(conn, additions, embedder=embedder, citation_roots=roots,
                                                     on_embed=on_embed, on_projected=on_projected)
                    if scopes:
                        with closing(kept()) as holders:
                            for batch in batched(holders, 64):
                                project_linked_citations(conn, batch, scopes, roots, judgements)
                                projected += len(batch)
                                if on_projected:
                                    on_projected(projected)
                    conn.commit(before_publish=undo.seal_rows)
                    crashpoint('import-index-descriptor-committed')
            if first:
                # Read the completed private generation before making it visible. Keyword and
                # payload writes become readable when the index connection commits.
                with (closing(connections.open_db_readonly(target, encryption_key=encryption_key)) as private,
                      closing(records()) as additions):
                    for batch in batched(additions, 64):
                        verify_selected_projection(private, batch, dimensions=dimensions, citation_roots=roots)
                crashpoint('import-private-generation-verified')
                generations.commit_generation(base, target, encryption_key=encryption_key)
                crashpoint('import-pointer-activated')
        finally:
            embedder.release()
    return target.name, judgements.hexdigest()


def rebuild_while_leased(config, registry):
    """Run the daemon's automatic build while its caller owns the generation lease.

    The caller also owns residency deferral and its serving-resource lock.
    Cooperative manual preemption stays enabled for this entry point. The
    daemon may have started on older settings, so the build takes the corpus
    policy saved in the settings file, as an operator refresh does.
    """
    from daecore.retrieval.build import discovery

    config = discovery._pin_build_authority_revision(config, registry)
    return rebuild_index_leased(config, registry, yield_to_manual_priority=True)


def complete_interrupted_publication(config, registry):
    """Finish the already-selected generation; never replace it on failure."""
    from daecore.retrieval.build import publication as build_publication

    return build_publication.complete_interrupted_publication(config, registry)


def rebuild_in_maintenance(
    config, *, before_publish, cold=False,
    registry_override=None, workspace_config_overrides=None,
):
    """Rebuild inside the caller's existing transaction and publication gate.

    Full builds call ``before_publish`` exactly at cutover.
    """
    from daecore.storage.index.generations import index_exists
    from daecore.workspace.registry import load_registry

    registry = registry_override or load_registry()
    if not registry.workspaces and index_exists(config.index_path) and not memory_only_index_exists(config):
        raise RuntimeError('the index contains corpus state but its workspace registry is absent; restore the registry before rebuilding')
    return rebuild_index(
        config, registry, cold=cold,
        workspace_config_overrides=workspace_config_overrides,
        precommit_validator=before_publish,
    )
