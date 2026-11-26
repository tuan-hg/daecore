"""Resolve the source population shared by builds and recovery proofs: frozen for a build, or read live for a proof
that builds nothing."""
from __future__ import annotations

import dataclasses
import sys
import time
from collections import deque
from contextlib import ExitStack, closing, contextmanager

from daecore import term
from daecore.config import Config
from daecore.retrieval import workspace_resolution
from daecore.retrieval.build import discovery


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
        from daecore.documents.record_units import document_dependency_texts
        from daecore.retrieval.build.source import iter_workspace_chunk_windows
        from daecore.retrieval.document_projection import CorpusPass

        corpus = CorpusPass.opened(None, at=time.time())
        for item in self.workspaces:
            discovery.validated_source_snapshots(item.config)
            documents = deque()

            def projected(_source, _path, outcome, chunks, *, workspace=item.entry.workspace_id, collected=documents):
                document = corpus.document(workspace_id=workspace, outcome=outcome, chunks=chunks)
                if document is not None:
                    collected.append(document)

            with closing(iter_workspace_chunk_windows(item.config, max_groups=1, projector=corpus.projector,
                                                      on_projected=projected)) as windows:
                for _window in windows:
                    while documents:
                        yield from document_dependency_texts(documents.popleft())
            discovery.validated_source_snapshots(item.config)

    def dependency_view(self):
        from daecore.memory.correction_dependencies import source_view

        return source_view(self.dependency_texts())

@contextmanager
def capture_sources(config, registry, *, workspace_config_overrides=None, allow_empty=False):
    """Share ordinary discovery, then own the selected snapshots through publication."""
    resolved = {}
    try:
        selected, workspaces, skipped, unavailable = prepare_workspaces(
            config, registry, allow_empty=allow_empty, persist_workspace_availability=False,
            workspace_config_overrides=workspace_config_overrides, resolved_workspace_configs=resolved,
        )
        yield CapturedSources(tuple(workspaces), selected, tuple(skipped), unavailable)
    finally:
        release_sources(resolved.values())


@dataclasses.dataclass(frozen=True)
class LiveSources:
    """Enabled workspaces' eligible files as they are now, for a dependency proof that builds nothing."""

    workspaces: tuple

    def dependency_texts(self):
        """Read every eligible file once through the checked reader, under the owner a ledger build reads it under,
        and store nothing.

        A proof cannot rest on a workspace it cannot see whole: one with a folder or a name it could not list or
        examine raises ``ProofIncomplete``, and a file whose read fails raises that read's error.
        """
        from daecore.documents.record_units import document_dependency_texts
        from daecore.retrieval import file_ingest, sweep
        from daecore.retrieval.build.ledger_candidate import ProofIncomplete
        from daecore.retrieval.corpus_date import GitState
        from daecore.retrieval.document_projection import CorpusPass

        corpus = CorpusPass.opened(None, at=time.time())
        with closing(GitState()) as dates:
            for workspace in self.workspaces:
                survey = workspace.survey()
                if not survey.complete:
                    unseen = [*survey.unlisted, *survey.unexamined] or [survey.error]
                    more = f' (and {len(unseen) - 5} more)' if len(unseen) > 5 else ''
                    raise ProofIncomplete(f'{workspace.workspace_id}: names it could not list or examine: '
                                          f'{", ".join(map(str, unseen[:5]))}{more}')
                owners = sweep.workspace_sources(workspace.policy)
                date_cache: dict = {}
                for key in sorted(survey.files):
                    document = file_ingest.read_document(
                        workspace.config, owners[survey.files[key].source_name], workspace.root / key, corpus=corpus,
                        git_state=dates, date_cache=date_cache)
                    if document is not None:
                        yield from document_dependency_texts(document)

    def dependency_view(self):
        from daecore.memory.correction_dependencies import source_view

        return source_view(self.dependency_texts())


def live_sources(config, registry) -> LiveSources:
    """The registry's enabled workspaces as a ledger build would read them now, for a proof read from their files.

    Their availability is observed without being recorded, as a fenced publication must, and a workspace found
    unavailable is left out.
    """
    from pathlib import Path

    from daecore.config import load_authority_document, resolve_workspace_policy
    from daecore.retrieval.build.ledger_candidate import CandidateWorkspace

    unavailable = {}
    if config.authority_geometry_hash is not None:
        from daecore.workspace.availability import prepare_refresh

        registry, unavailable = prepare_refresh(registry, persist=False)
    document = load_authority_document()
    # A read needs only the workspace's identity and root. Resolving its whole configuration would list and read its
    # files a second time.
    return LiveSources(tuple(
        CandidateWorkspace(entry, dataclasses.replace(config, workspace_id=entry.workspace_id,
                                                      repo_root=Path(entry.root_path)),
                           resolve_workspace_policy(document, entry.workspace_id))
        for entry in registry.enabled_workspaces() if entry.workspace_id not in unavailable))


def release_sources(configs):
    """Attempt every owned snapshot cleanup even if an earlier close fails."""
    with ExitStack() as resources:
        for config in configs:
            resources.callback(discovery.release_discovery_content_snapshot, config)


def prepare_workspaces(
    config: Config,
    registry,
    *,
    allow_empty: bool,
    persist_workspace_availability: bool,
    workspace_config_overrides: dict[str, Config | None] | None,
    resolved_workspace_configs: dict[str, Config],
):
    """Resolve, discover and freeze every enabled workspace for the build.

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
            pcfg = workspace_resolution.resolve_workspace_config(
                entry,
                embedder_model=config.embedder_model,
                freeze_inputs=True,
                scope_label='all workspaces',
            )
        if pcfg is None:
            skipped.append(entry.workspace_id)
            continue
        # Register for the finally-release IMMEDIATELY: the identity check,
        # snapshot capture, and source-plan freeze below can all raise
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
