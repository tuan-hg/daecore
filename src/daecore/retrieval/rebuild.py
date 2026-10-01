"""Rebuild preparation and dispatch, independent of command rendering.

Callers retain admission, generation leases they already hold, and outer
transactions. This owner selects the existing build path and carries the
publication callbacks through without acquiring another maintenance fence.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

from daecore import envconf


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
    from daecore import storage
    from daecore.storage.index import generations as gens
    from daecore.storage.index import pointer

    values: dict[str, object] = {}
    errors: list[str] = []
    base = Path(config.index_path)
    try:
        served = pointer.resolve_index_path(base)
        if served.exists():
            conn = storage.open_db_readonly(served, allow_wal=True)
            try:
                values.update(
                    served_chunks=int(conn.execute(
                        "SELECT COUNT(*) FROM chunks WHERE memory_id IS NULL"
                    ).fetchone()[0]),
                    served_embedder_model=storage.get_meta(conn, "embedder_model"),
                    served_embedder_dim=storage.get_meta(conn, "embedder_dim"),
                    served_embedder_max_seq=storage.get_meta(
                        conn, "embedder_max_seq"
                    ),
                    served_embedding_semantic_sha256=storage.get_meta(
                        conn, "embedding_semantic_sha256"
                    ),
                    served_geometry_version=storage.get_meta(
                        conn, "geometry_version"
                    ),
                    served_chunking_contract_version=storage.get_meta(
                        conn, "chunking_contract_version"
                    ),
                )
                try:
                    perf = json.loads(
                        storage.get_meta(conn, "ingest_perf") or "{}"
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
        errors.append(f"served index: {type(exc).__name__}")

    try:
        candidate = gens.next_generation_candidate(base)
        if candidate is not None:
            values["candidate_name"] = candidate.name
            conn = storage.open_db_readonly(candidate, allow_wal=True)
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
        errors.append(f"candidate: {type(exc).__name__}")

    if errors:
        values["inspection_error"] = "; ".join(errors)
    return RebuildPreflightState(**values)


def memory_only_index_exists(config) -> bool:
    """Prove an existing shared index has no corpus rows.

    A memory projection can exist before the first corpus workspace is
    absorbed.  ``refresh --all`` is the migration owner for that index too,
    but an absent registry must never authorize deleting corpus rows whose
    registry was lost.  Read the served generation without mutation and fail
    closed on every unreadable or ambiguous state.
    """
    from daecore import storage
    from daecore.storage.index import generations as gens
    from daecore.storage.index import pointer

    try:
        if not gens.index_exists(config.index_path):
            return False
        conn = storage.open_db_readonly(
            pointer.resolve_index_path(config.index_path),
            allow_wal=True,
        )
        try:
            corpus_row = conn.execute(
                "SELECT 1 FROM chunks WHERE memory_id IS NULL LIMIT 1"
            ).fetchone()
            if corpus_row is None:
                corpus_row = conn.execute(
                    'SELECT 1 FROM chunk_parents WHERE memory_id IS NULL LIMIT 1'
                ).fetchone()
        finally:
            conn.close()
    except Exception:  # noqa: BLE001 - uncertainty must preserve the refusal
        return False
    return corpus_row is None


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
    config, registry, *, workspace_id=None, reembed_only=False, cold=False,
    workspace_config_overrides=None, workspace_source_preimages=None,
    precommit_validator=None, generation_activator=None,
    yield_to_manual_priority=False,
    persist_workspace_availability=True,
):
    """Select one full, scoped, or embedding-only rebuild of the same kernel.

    This is an execution boundary, not operation admission. The caller has
    already resolved its allowed sources and owns any outer recovery fence.
    Fenced restore/transfer can observe roots without changing configuration; every
    ordinary refresh also publishes those observations to the registry.
    """
    from daecore.retrieval.build import global_build, reembed, workspace_build

    if reembed_only:
        if not persist_workspace_availability:
            raise ValueError('workspace observation controls require a whole-index source rebuild')
        if cold or workspace_id is not None:
            raise ValueError('an embedding-only rebuild cannot be cold or workspace-scoped')
        if (workspace_config_overrides is not None or precommit_validator is not None
                or workspace_source_preimages is not None or yield_to_manual_priority):
            raise ValueError('embedding-only rebuild received unsupported publication controls')
        return reembed.reembed_index(config, generation_activator=generation_activator)
    if workspace_id is not None:
        if not persist_workspace_availability:
            raise ValueError('read-only workspace observations require a fenced whole-index rebuild')
        if cold or precommit_validator is not None or generation_activator is not None:
            raise ValueError('workspace rebuild received whole-index publication options')
        options = {}
        if workspace_config_overrides is not None:
            options['workspace_config_overrides'] = workspace_config_overrides
        if workspace_source_preimages is not None:
            if set(workspace_source_preimages) != {workspace_id}:
                raise ValueError('workspace rebuild source preimages must match its workspace')
            options['expected_source_preimages'] = workspace_source_preimages[workspace_id]
        if yield_to_manual_priority:
            options['yield_to_manual_priority'] = True
        return workspace_build.build_workspace_index(config, registry, workspace_id, **options)
    options = {}
    for name, value in (
        ('workspace_config_overrides', workspace_config_overrides),
        ('workspace_source_preimages', workspace_source_preimages),
        ('precommit_validator', precommit_validator),
        ('generation_activator', generation_activator),
    ):
        if value is not None:
            options[name] = value
    if cold:
        options['cold'] = True
    if yield_to_manual_priority:
        options['yield_to_manual_priority'] = True
    if not persist_workspace_availability:
        options['persist_workspace_availability'] = False
    return global_build.build_global_index(config, registry, **options)


def rebuild_while_leased(config, registry):
    """Run the daemon's automatic build while its caller owns the generation lease.

    The caller also owns residency deferral and its serving-resource lock.
    Cooperative manual preemption stays enabled for this entry point.
    """
    from daecore.retrieval.build.global_build import _build_global_index_leased

    return _build_global_index_leased(config, registry, yield_to_manual_priority=True)


def complete_interrupted_publication(config, registry):
    """Finish the already-selected generation; never replace it on failure."""
    from daecore.retrieval.build import publication as build_publication

    return build_publication.complete_interrupted_publication(config, registry)


def rebuild_in_maintenance(
    config, *, before_publish, reembed_only=False, cold=False,
    registry_override=None, workspace_config_overrides=None,
    generation_activator=None,
):
    """Rebuild inside the caller's existing transaction and publication gate.

    Full builds call ``before_publish`` exactly at cutover. Embedding-only
    builds retain the predecessor and have no precommit hook; the fence's
    FENCED-to-VERIFYING transition remains valid for that non-destructive flip.
    Pair activation, when needed, still supplies its own publication action.
    """
    from daecore.storage.index.generations import index_exists
    from daecore.workspace.registry import load_registry

    if reembed_only:
        return rebuild_index(config, registry_override, reembed_only=True, generation_activator=generation_activator)
    registry = registry_override or load_registry()
    if not registry.workspaces and index_exists(config.index_path) and not memory_only_index_exists(config):
        raise RuntimeError('the index contains corpus state but its workspace registry is absent; restore the registry before rebuilding')
    return rebuild_index(
        config, registry, cold=cold,
        workspace_config_overrides=workspace_config_overrides,
        precommit_validator=before_publish,
        generation_activator=generation_activator,
    )
