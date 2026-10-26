"""Resolve and freeze the source population shared by builds and recovery proofs."""
from __future__ import annotations

import dataclasses
import hashlib
import sys
from collections import deque
from contextlib import ExitStack, contextmanager
from pathlib import Path

from daecore import term
from daecore.config import Config
from daecore.retrieval import workspace_resolution
from daecore.retrieval.build import discovery

CAPTURED_SOURCES_SCHEMA_VERSION = 1


def _source_meaning():
    from daecore.documents.text import RESOLVER_CONTRACT_VERSION
    from daecore.parsers import PARSER_CONTRACT_VERSION

    return {'parser': PARSER_CONTRACT_VERSION, 'resolver': RESOLVER_CONTRACT_VERSION}


@dataclasses.dataclass(frozen=True)
class CapturedSources:
    """One admitted source population and its exact private byte snapshots."""

    workspaces: tuple
    registry: object
    skipped: tuple[str, ...]
    unavailable: dict[str, str]

    def validate(self, registry):
        if not self.registry.same_registrations(registry):
            raise ValueError('the source population changed after its dependency proof')
        for item in self.workspaces:
            discovery.validated_source_snapshots(item.config)

    def inventory(self):
        from daecore.retrieval.build.identity import source_revision_from_configs
        from daecore.retrieval.build.inventory import InventoryItem, SourceInventory

        for item in self.workspaces:
            discovery.validated_source_snapshots(item.config)
        revision = source_revision_from_configs(item.config for item in self.workspaces)
        return SourceInventory.from_items(InventoryItem(item.workspace_id, item.source_name,
                                                        item.normalized_path, item.content_sha256)
                                           for item in revision.items)

    def dependency_texts(self):
        """Use the same parser/document meaning without embeddings or ranking."""
        from daecore.documents.record_units import record_dependency_texts
        from daecore.retrieval.build.source import iter_workspace_chunk_windows
        from daecore.retrieval.document_projection import document_for_file
        from daecore.retrieval.projection import CorpusProjector
        from daecore.storage.index.schema import PROJECTION_VERSION
        from daecore.time_utils import format_time, utc_now

        projector = CorpusProjector(projection_version=PROJECTION_VERSION, updated_at=format_time(utc_now()))
        for item in self.workspaces:
            discovery.validated_source_snapshots(item.config)
            documents = deque()

            def projected(_source, _path, outcome, chunks, *, workspace=item.entry.workspace_id, collected=documents):
                document = document_for_file(workspace_id=workspace, outcome=outcome,
                                              projected_chunks=chunks)
                if document is not None:
                    collected.append(document)

            for _window in iter_workspace_chunk_windows(item.config, max_groups=1, projector=projector,
                                                       on_projected=projected):
                while documents:
                    document = documents.popleft()
                    units = (record_dependency_texts(document.id, document.record_units)
                             if document.outline is None else
                             [(document.id, hashlib.sha256(document.outline.text.encode('utf-8')).hexdigest(),
                               document.outline.text)])
                    for identity, digest, text in units:
                        yield identity, document.id, document.format, digest, text
            discovery.validated_source_snapshots(item.config)

    @contextmanager
    def dependency_view(self):
        from daecore.memory.correction_dependencies import source_dependencies
        from daecore.operations.context import current_operation_context

        context = current_operation_context()
        deadline = context.deadline_monotonic if context is not None else None
        yield source_dependencies(self.dependency_texts(), deadline=deadline), deadline

    def export(self, root, *, registry, config, authority_payload=None):
        """Persist checked inputs beneath the caller's leased private work area."""
        from daecore.config import (
            authority_config_path,
            parse_authority_document,
            workspace_policy_hash,
        )
        from daecore.retrieval.source_snapshots import export_workspace_snapshot

        self.validate(registry)
        raw = authority_config_path().read_bytes() if authority_payload is None else authority_payload
        authority = parse_authority_document(raw, source=None)
        for item in self.workspaces:
            if workspace_policy_hash(authority, item.entry.workspace_id) != item.config.policy_hash:
                raise ValueError('workspace policy changed after its sources were checked')
        root = Path(root).resolve()
        root.mkdir(mode=0o700, parents=True)
        return {
            'schema_version': CAPTURED_SOURCES_SCHEMA_VERSION, 'meaning': _source_meaning(),
            'authority': raw.decode('utf-8'), 'embedder_model': config.embedder_model,
            'registry': dataclasses.asdict(self.registry),
            'workspaces': [export_workspace_snapshot(item.config, root, entry=item.entry) for item in self.workspaces],
            'signatures': {item.entry.workspace_id: item.config.index_signature(full=True) for item in self.workspaces},
            'skipped': list(self.skipped), 'unavailable': dict(self.unavailable),
            'inventory_sha256': self.inventory().sha256,
        }


@contextmanager
def load_captured_sources(root, payload, *, registry):
    """Resume checked inputs; later file edits never replace their private copies."""
    from daecore.config import (
        load_authority_document,
        parse_authority_document,
        workspace_policy_hash,
    )
    from daecore.retrieval.build.pipeline import PreparedWorkspace
    from daecore.retrieval.source_snapshots import load_workspace_snapshot
    from daecore.workspace.registry import Registry, WorkspaceEntry

    if (not isinstance(payload, dict) or set(payload) != {'schema_version', 'meaning', 'authority', 'embedder_model',
                                                         'registry', 'workspaces', 'signatures', 'skipped',
                                                         'unavailable', 'inventory_sha256'}
            or type(payload['schema_version']) is not int or payload['schema_version'] != CAPTURED_SOURCES_SCHEMA_VERSION
            or payload['meaning'] != _source_meaning()):
        raise ValueError('unsupported checked source snapshot')
    if (not isinstance(payload['workspaces'], list) or not isinstance(payload['skipped'], list)
            or not isinstance(payload['unavailable'], dict) or not isinstance(payload['signatures'], dict)):
        raise ValueError('invalid checked source population')
    saved = payload['registry']
    if not isinstance(saved, dict) or set(saved) != {'registry_version', 'workspaces'}:
        raise ValueError('invalid checked source registry')
    saved_registry = Registry(registry_version=saved['registry_version'],
                              workspaces=tuple(WorkspaceEntry(**item) for item in saved['workspaces']))
    authority = parse_authority_document(payload['authority'].encode('utf-8'), source=None)
    current = load_authority_document()
    root = Path(root).resolve()
    resolved = {}
    try:
        for item in payload['workspaces']:
            identity = item['workspace_id']
            if identity in resolved or workspace_policy_hash(current, identity) != item['policy_hash']:
                raise ValueError('checked source identity or policy changed')
            config = load_workspace_snapshot(item, root=root, registry=saved_registry,
                                             authority_doc=authority, embedder_model=payload['embedder_model'])
            if config is None:
                raise ValueError('a checked source selection cannot be replaced by an exclusion')
            resolved[identity] = config
            if config.index_signature(full=True) != payload['signatures'].get(identity):
                raise ValueError('checked source configuration or model contract changed')
        selected, skipped, unavailable = set(resolved), set(payload['skipped']), set(payload['unavailable'])
        if (len(skipped) != len(payload['skipped']) or selected & skipped or selected & unavailable or skipped & unavailable
                or selected | skipped | unavailable != {entry.workspace_id for entry in saved_registry.enabled_workspaces()}
                or set(payload['signatures']) != selected):
            raise ValueError('checked source population is incomplete or contradictory')
        captured = CapturedSources(tuple(PreparedWorkspace(entry=saved_registry.get(identity), config=value)
                                          for identity, value in resolved.items()),
                                    saved_registry, tuple(payload['skipped']), dict(payload['unavailable']))
        captured.validate(registry)
        if captured.inventory().sha256 != payload['inventory_sha256']:
            raise ValueError('checked source inventory changed')
        yield captured
    finally:
        release_sources(resolved.values())


@contextmanager
def capture_sources(config, registry, *, workspace_config_overrides=None, allow_empty=False):
    """Share ordinary admission, then own the selected snapshots through publication."""
    from daecore.retrieval.embedders import BuildEmbedderLease

    resolved = {}
    embedder = BuildEmbedderLease(model_id=config.embedder_model)
    try:
        selected, workspaces, skipped, unavailable = prepare_workspaces(
            config, registry, cold=True, allow_empty=allow_empty, persist_workspace_availability=False,
            workspace_config_overrides=workspace_config_overrides, embed_lease=embedder,
            resolved_workspace_configs=resolved,
        )
        yield CapturedSources(tuple(workspaces), selected, tuple(skipped), unavailable)
    finally:
        try:
            embedder.release()
        finally:
            release_sources(resolved.values())


def release_sources(configs):
    """Attempt every owned snapshot cleanup even if an earlier close fails."""
    with ExitStack() as resources:
        for config in configs:
            resources.callback(discovery.release_discovery_content_snapshot, config)


def prepare_workspaces(
    config: Config,
    registry,
    *,
    cold: bool,
    allow_empty: bool,
    persist_workspace_availability: bool,
    workspace_config_overrides: dict[str, Config | None] | None,
    embed_lease,
    resolved_workspace_configs: dict[str, Config],
):
    """Resolve, admit and freeze every enabled workspace for the build.

    Returns the registry (availability may replace it), the prepared workspaces, the workspaces skipped, and
    the unavailable ones with their reasons. Each resolved config is registered in
    ``resolved_workspace_configs`` as soon as it exists, so the caller's release sees every snapshot store
    even when preparation raises midway.
    """
    from daecore.retrieval.build.pipeline import PreparedWorkspace

    prepared: list[PreparedWorkspace] = []
    skipped: list[str] = []
    disabled_entries = registry.disabled_workspaces()
    if disabled_entries:
        term.step(
            'skip',
            'Disabled workspaces excluded',
            detail=(
                f"{term.count(len(disabled_entries), 'workspace')} left out of this "
                "build: "
                + ", ".join(e.display_name for e in disabled_entries)
                + "; re-enable with `daecore enable <workspace>`"
            ),
            stream=sys.stderr,
        )
        if not registry.enabled_workspaces():
            # A registry whose every workspace is disabled must not
            # publish: the zero-membership build below would replace the
            # served generation with an empty one. (A registry with zero
            # REGISTERED workspaces keeps its existing semantics — the
            # empty-install paths pin them.)
            raise discovery.EmptyRebuildError(
                "every registered workspace is disabled — refusing to "
                "publish an empty index. Re-enable one with "
                "`daecore enable <workspace>`."
            )
    unavailable = {}
    if config.authority_geometry_hash is not None:
        from daecore.workspace.availability import prepare_refresh

        registry, unavailable = prepare_refresh(registry, persist=persist_workspace_availability)
    for entry in registry.enabled_workspaces():
        if entry.workspace_id in unavailable:
            continue
        if (workspace_config_overrides is not None
                and entry.workspace_id in workspace_config_overrides
                and workspace_config_overrides[entry.workspace_id] is None):
            unavailable[entry.workspace_id] = 'unavailable when sources were approved'
            continue
        pcfg = (
            workspace_config_overrides.get(entry.workspace_id)
            if workspace_config_overrides is not None
            else None
        )
        if pcfg is None:
            # --cold re-derives EVERYTHING from scratch, admission
            # verdicts included: the flag's contract is a trust-nothing
            # rebuild, so it must not read the decision cache even though
            # re-scoring identical content is expensive (Stage-3 runs
            # deliberate batch-1 CPU forwards for determinism).
            pcfg = workspace_resolution.resolve_workspace_config(
                entry,
                embedder_model=config.embedder_model,
                embed_for_admission=True,
                scope_label='all workspaces',
                reuse_admission_decisions=not cold,
                embed_lease=embed_lease,
            )
        if pcfg is None:
            skipped.append(entry.workspace_id)
            continue
        # Register for the finally-release IMMEDIATELY: the identity check,
        # snapshot admission, and source-plan freeze below can all raise
        # while pcfg's discovery_content_snapshot_store is already live —
        # an unregistered raise would leak its transient on-disk copies on
        # every retried build. Re-registered after each transform so the
        # release always sees the current store.
        resolved_workspace_configs[entry.workspace_id] = pcfg
        configured_workspace_id = str(pcfg.workspace_id or "")
        if configured_workspace_id and configured_workspace_id != entry.workspace_id:
            raise ValueError(
                "workspace config identity does not match its registry entry"
            )
        if not configured_workspace_id:
            pcfg = dataclasses.replace(
                pcfg,
                workspace_id=entry.workspace_id,
            )
            resolved_workspace_configs[entry.workspace_id] = pcfg
        discovery.require_complete_discovery_snapshot(pcfg)
        if pcfg.discovery_content_snapshot_store is None:
            from daecore.admission.discovery import DiscoveryContentSnapshotStore

            pcfg = dataclasses.replace(
                pcfg,
                discovery_content_snapshot_store=DiscoveryContentSnapshotStore(),
            )
            resolved_workspace_configs[entry.workspace_id] = pcfg
        pcfg = discovery.freeze_build_source_plan(pcfg)
        resolved_workspace_configs[entry.workspace_id] = pcfg
        prepared.append(PreparedWorkspace(
            entry=entry,
            config=pcfg,
        ))
    # Admission uses a deterministic CPU-only session shared across the
    # workspace loop. Drop it before any dense-provider session can be
    # constructed by the pipeline.
    embed_lease.release_admission()
    if skipped and not allow_empty:
        raise discovery.EmptyRebuildError(
            "registered workspace(s) could not be resolved completely; "
            "refusing to publish an index that would remove their content: "
            f"{skipped}. Restore the workspace roots or set "
            "DAECORE_ALLOW_EMPTY_REBUILD=1 to authorize destructive removal."
        )
    if skipped:
        term.step(
            'warn',
            'Registered workspaces skipped',
            detail=(
                f'{term.count(len(skipped), "missing or unbuildable workspace")}: {skipped}'
            ),
            stream=sys.stderr,
        )
    if unavailable:
        term.step('skip', 'Unavailable workspace roots excluded',
                  detail='; '.join(f'{key} ({registry.get(key).root_path}): {reason}' for key, reason in unavailable.items()),
                  stream=sys.stderr)
    return registry, prepared, skipped, unavailable
