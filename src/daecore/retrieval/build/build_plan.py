"""Decide what one build makes: the settings and workspaces it takes, the approvals it publishes under, and whether it
can start as a copy of the served index."""
from __future__ import annotations

import sys
from collections.abc import Mapping
from contextlib import ExitStack
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING

from daecore import envconf, term
from daecore.config import Config
from daecore.retrieval.build import candidate_start
from daecore.retrieval.build.candidate_start import CandidateRequest, LedgerStart
from daecore.retrieval.build.loss_checks import EmptyRebuildError, LossNotProven
from daecore.retrieval.build.workspaces import CandidateWorkspace
from daecore.retrieval.index_state import derived_index_artifacts_exist, memory_only_index_exists

if TYPE_CHECKING:
    from daecore.retrieval.rebuild import RefreshRequest


def current_settings(config, registry, *, approved: bool):
    """Return the configuration and registry as they are saved now.

    Intake may save the registry and settings after a caller loaded its own but before the build takes its lease, and
    the build works from what was saved. The caller's fixed settings for the process stay as they are. An approval
    holds only for the registrations it was given under. A configuration with no settings file behind it stays as it is.
    """
    if config.authority_geometry_hash is None:
        return config, registry

    from daecore.config import (
        config_from_authority,
        load_authority,
        project_corpus_plane,
        validate_authority_document,
    )
    from daecore.workspace.registry import load_registry

    live = load_registry()
    if approved and not live.same_registrations(registry):
        raise ValueError('workspace registration changed after approval')
    document = load_authority('exact')
    validate_authority_document(document, live)
    return project_corpus_plane(config, config_from_authority(document, registry=live)), live


def select_refresh(config, registry, refresh: RefreshRequest, *, workspace_id, approved: bool):
    """Return the workspace a refresh takes, whether it builds cold, and whether the settings need a whole new index."""
    from daecore.config import hard_refresh_required
    from daecore.storage.index.generations import candidates

    hard_refresh = not approved and hard_refresh_required(config)
    waiting = candidates.next_generation_candidate(Path(config.index_path)) if hard_refresh else None
    if refresh.root is not None:
        workspace_id = _workspace_at(config, registry, refresh.root, workspace_id, hard_refresh=hard_refresh, waiting=waiting)
    # A missing or incompatible predecessor can still have a compatible unfinished first build.
    # Only an explicit cold request discards that work without first assessing it.
    return workspace_id, refresh.cold or (hard_refresh and waiting is None), hard_refresh


def _workspace_at(config, registry, path, expected, *, hard_refresh: bool, waiting) -> str | None:
    """The workspace registered at ``path``. Only a refresh the settings require may go on without one, and not while
    an unfinished candidate waits."""
    from daecore.storage.index.generations import candidates
    from daecore.workspace.scope import workspace_owning_path

    selected = workspace_owning_path(registry, path)
    if selected is None:
        if waiting:
            candidates.refuse_next_generation_candidate(Path(config.index_path))
        if expected is None and hard_refresh:
            return None
    elif expected is None or expected == selected.workspace_id:
        return selected.workspace_id
    raise ValueError('the requested workspace is no longer registered at this path')


def enabled_workspaces(config, registry, *, workspace_id, restore_memory_only: bool):
    """Return the enabled workspaces, or refuse a request they cannot answer."""
    enabled = registry.enabled_workspaces()
    if workspace_id is not None:
        _require_enabled(registry, workspace_id)
    if not enabled:
        _require_nothing_lost(config, registry, restore_memory_only=restore_memory_only)
    elif restore_memory_only:
        raise ValueError('a memory-only restore requires no enabled workspaces')
    return enabled


def _require_enabled(registry, workspace_id: str) -> None:
    entry = registry.get(workspace_id)
    if entry is None:
        raise ValueError(f'workspace {workspace_id!r} is no longer registered')
    if entry.disabled:
        raise ValueError(f'workspace {entry.display_name!r} is disabled; run daecore enable {entry.display_name}')


def _require_nothing_lost(config, registry, *, restore_memory_only: bool) -> None:
    """With no workspace enabled, a build would hold memories alone: refuse one that could drop documents."""
    if registry.workspaces and not restore_memory_only:
        raise EmptyRebuildError('every registered workspace is disabled; run daecore enable <workspace>')
    if derived_index_artifacts_exist(config) and not memory_only_index_exists(config):
        raise EmptyRebuildError('no workspace is enabled and the existing index may contain documents')


@dataclass(frozen=True)
class Plan:
    """The candidate one build makes. ``start`` is how it would begin now, or None when the one workspace it would
    take is unavailable. ``unavailable`` gives the reason for each workspace it has to leave as it is."""

    request: CandidateRequest
    start: LedgerStart | None
    unavailable: dict


def plan_candidate(config, registry, enabled, request: CandidateRequest, approvals, *, persist: bool) -> Plan:
    """Fill in the request's workspaces and approvals, and widen a scoped build that cannot copy the others."""
    from daecore.config import load_authority_document

    if (approvals or {}).keys() - {entry.workspace_id for entry in enabled}:
        raise ValueError('approved workspace identity does not match its registry entry')
    inputs = _PlanInputs(config, load_authority_document(), approvals, persist)
    entries = enabled if request.scope is None else [registry.get(request.scope)]
    plan, registry = inputs.plan(request, entries, registry)
    if plan.start is None:
        return plan
    if plan.request.scope is not None and plan.start.start != 'copy':
        # A new layout cannot copy the other workspaces. Recompute the whole population; retain the request
        # in the basis so another workspace's refresh cannot adopt this build.
        plan, registry = inputs.plan(replace(plan.request, scope=None), enabled, registry)
    if plan.unavailable:
        term.step('skip', 'Unavailable workspace roots excluded',
                  detail='; '.join(f'{key} ({registry.get(key).root_path}): {reason}'
                                   for key, reason in plan.unavailable.items()), stream=sys.stderr)
    return plan


def require_every_held_workspace(config, registry, plan: Plan) -> None:
    """Refuse a build that starts empty and leaves out a workspace the served index holds.

    The build refuses this too, but only once its candidate exists, and a candidate left behind blocks the
    `daecore remove` that the refusal asks for.
    """
    from daecore.retrieval.build.pipeline import open_serving
    from daecore.retrieval.build.served_evidence import served_workspaces
    from daecore.retrieval.build.source_selection import LEFT_OUT, unread_refusal
    from daecore.retrieval.workspace_withdrawal import leftover_labels
    from daecore.workspace.availability import left_out_now

    request = plan.request
    if plan.start.start == 'copy' or envconf.get('DAECORE_ALLOW_EMPTY_REBUILD'):
        return
    with ExitStack() as stack:
        serving, _reusable = open_serving(request.serving_path, reuse_inference_artifacts=False, connections=stack)
        held = served_workspaces(serving)
    taken = {workspace.workspace_id for workspace in request.workspaces} - plan.unavailable.keys()
    if lost := held - taken:
        # The plan's own reasons are worded for a report, and the refusal picks its advice by ``left_out``'s.
        reasons = left_out_now([entry for entry in registry.enabled_workspaces() if entry.workspace_id in lost])
        unlisted = held - {entry.workspace_id for entry in registry.workspaces}
        raise LossNotProven(unread_refusal(dict.fromkeys(lost, LEFT_OUT) | reasons,
                                           leftover_labels(registry, unlisted, config=config)))


@dataclass(frozen=True)
class _PlanInputs:
    """What each attempt at a plan is made from: the saved settings, the approvals given for the build, if any, and
    whether to save what it finds of each workspace's availability."""

    config: Config
    document: object
    approvals: Mapping | None
    persist: bool

    def plan(self, request: CandidateRequest, entries, registry):
        """Plan the request over these registry entries. Returns the plan and the registry as it then stands."""
        from daecore.workspace.availability import prepare_refresh

        registry, unavailable = prepare_refresh(registry, {entry.workspace_id for entry in entries}, persist=self.persist)
        workspaces, selections = self._resolve(registry, [entry.workspace_id for entry in entries], unavailable)
        request = replace(request, workspaces=workspaces, approvals=selections)
        if request.scope is not None and request.scope in unavailable:
            return Plan(request, None, unavailable), registry
        return Plan(request, candidate_start.ledger_start(self.config, request), unavailable), registry

    def _resolve(self, registry, workspace_ids, unavailable: dict):
        """Return each workspace under its current policy and the approvals given for them. When a build is approved, a
        workspace without an approval joins ``unavailable``; one listed there is taken without a config."""
        from daecore.config import resolve_workspace_policy
        from daecore.workspace.intake import WorkspaceApproval

        workspaces, selections = [], {}
        for key in workspace_ids:
            entry = registry.get(key)
            workspace = CandidateWorkspace.from_policy(self.config, entry, resolve_workspace_policy(self.document, key))
            approved = (self.approvals or {}).get(key)
            if approved is not None:
                if not isinstance(approved, WorkspaceApproval):
                    raise ValueError('approved workspace identity does not match its registry entry')
                approved.validate(entry)
                selections[key] = approved.selection
                workspace = replace(workspace, approved_identity=approved.root_identity)
            elif self.approvals is not None:
                unavailable[key] = 'unavailable when sources were approved'
            if key in unavailable:
                workspace = replace(workspace, config=None)
            workspaces.append(workspace)
        return tuple(workspaces), selections


__all__ = ['Plan', 'current_settings', 'enabled_workspaces', 'plan_candidate', 'require_every_held_workspace',
           'select_refresh']
