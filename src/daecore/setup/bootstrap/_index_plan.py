"""The workspaces that one setup indexes again, and what a person sees of them before approval."""
from __future__ import annotations

import sys
from contextlib import closing
from dataclasses import replace
from pathlib import Path

from daecore import file_probe, term
from daecore.setup.bootstrap._settings_plan import settings_changed
from daecore.setup.bootstrap.types import RefreshInstallPlan, SetupRefused
from daecore.time_utils import utc_now


def registered():
    """The workspaces that are registered now."""
    from daecore.workspace.registry import load_registry

    return load_registry()


def workspaces_changed(plan: RefreshInstallPlan | None) -> bool:
    """Whether the registered workspaces are no longer the reviewed ones."""
    return plan is not None and plan.registry is not None and registered() != plan.registry


def resolve_indexes(runtime_config, registry) -> RefreshInstallPlan:
    """Reuse current generations; freeze every enabled source before approving repair."""
    from daecore.setup.refresh_snapshot import resolve_frozen_refresh_inputs

    plan = RefreshInstallPlan(runtime_config=runtime_config, registry=registry)
    entries = registry.enabled_workspaces()
    if not entries:
        return replace(plan, action='no-work', detail='no enabled workspaces to repair', corpus_applicable=False)
    current, detail, indexable = currentness(plan)
    if current:
        return replace(plan, action='skip-current', detail=detail, corpus_applicable=indexable)
    try:
        with term.task('Checking your workspaces', stream=sys.stderr):
            frozen = resolve_frozen_refresh_inputs(
                registry, tuple(entry.workspace_id for entry in entries),
                embedder_model=runtime_config.config.embedder_model,
                authority_payload=runtime_config.authority_payload,
            )
    except Exception as exc:
        raise SetupRefused('Workspace repair could not be planned', str(exc)) from exc
    try:
        return replace(plan, workspace_configs=tuple(frozen.workspace_configs.items()), frozen_inputs=frozen,
                       **_repair(runtime_config, registry, frozen.workspace_configs, detail))
    except BaseException:
        frozen.cleanup()
        raise


def _repair(runtime_config, registry, approved, stale: str) -> dict[str, object]:
    """What setup does about indexes that are ``stale``, given the approved files of each workspace."""
    from daecore.storage.index.pointer import resolve_index_path

    if missing := [registry.get(key).display_name for key, config in approved.items() if config is None]:
        return {'action': 'unavailable', 'corpus_applicable': None,
                'detail': f'repair blocked by unavailable workspaces: {", ".join(missing)}; existing index retained'}
    indexable = any(config.selection.files for config in approved.values())
    if indexable or file_probe.path_exists(resolve_index_path(runtime_config.config.index_path)):
        return {'action': 'refresh', 'corpus_applicable': indexable, 'detail': stale}
    return {'action': 'no-work', 'corpus_applicable': False, 'detail': 'no indexable content or previous index'}


def currentness(plan: RefreshInstallPlan) -> tuple[bool, str, bool | None]:
    """Prove whether install can skip a workspace rebuild without mutation.

    The proof is deliberately conservative: the serving generation must exist,
    its document contracts must match, and the workspace's current source bytes
    must match the file ledger under the current workspace policy. Any
    read or schema error resolves to a refresh, never to a false no-op.
    Only a proved current result also establishes whether sources are present.
    """
    config = plan.runtime_config.config
    if config is None:
        return False, 'runtime config is unavailable', None
    try:
        from daecore.retrieval.freshness import index_contracts_current
        from daecore.storage.index.pointer import resolve_index_path

        serving = resolve_index_path(Path(config.index_path))
        if not file_probe.path_exists(serving):
            return False, 'no serving index exists', None
        if not index_contracts_current(config):
            return False, 'serving index config or document contracts are stale', None
        if workspaces_changed(plan):
            return False, 'workspace registration changed', None
        changed, indexable = _compare_sources(config, serving, plan.registry.enabled_workspaces())
    except Exception as exc:  # noqa: BLE001 - uncertainty requires refresh
        return False, f'index currentness could not be proven: {term.reason(exc)}', None
    if changed is not None:
        return False, f'{changed}: sources changed or could not be verified', None
    return True, 'registered workspace indexes already match their sources and config', indexable


def _compare_sources(config, serving: Path, entries) -> tuple[str | None, bool]:
    """The first workspace whose files the index does not hold as they are, and whether any workspace has files."""
    from daecore.config import load_authority, resolve_workspace_policy
    from daecore.retrieval import applied_rules
    from daecore.retrieval.build.workspaces import CandidateWorkspace
    from daecore.storage.index.connections import open_db_readonly

    indexable, authority = False, load_authority('exact')
    with closing(open_db_readonly(serving, allow_wal=True, require_current_schema=True)) as conn:
        for entry in entries:
            workspace = CandidateWorkspace.from_policy(config, entry, resolve_workspace_policy(authority, entry.workspace_id))
            survey = workspace.survey()
            if entry.availability != 'available' or not applied_rules.matches_survey(conn, workspace.rules, survey, utc_now()):
                return entry.display_name, indexable
            indexable = indexable or bool(survey.files)
    return None, indexable


def index_review(plan) -> tuple[str, ...]:
    """Preview just the workspaces this setup is about to refresh. Setup never registers its launch folder."""
    from daecore.config import parse_authority_document

    refresh = plan.refresh
    if refresh is None or plan.options.yes or not sys.stdin.isatty():
        return ()
    if not refresh.registry.enabled_workspaces():
        return ('When you add your first workspace, daecore add lets you review suggested exclusions before indexing.',)
    if refresh.action != 'refresh':
        return ()
    if stale := settings_changed(refresh.runtime_config):
        return (f'Workspace preview unavailable: {stale}',)
    authority = parse_authority_document(refresh.runtime_config.authority_payload, source=refresh.runtime_config.source_path)
    return tuple(line for workspace_id, approved in refresh.workspace_configs if approved is not None
                 for line in _workspace_review(refresh.registry.get(workspace_id), approved, authority))


def _workspace_review(entry, approved, authority) -> list[str]:
    from daecore.config import resolve_workspace_policy
    from daecore.workspace.intake_review import (
        intake_review_lines,
        review_intake,
        unread_lines,
    )

    gaps = unread_lines(approved.selection.unread)
    unread = [f"Not readable: {'; '.join(gaps)}"] if gaps else []
    if not approved.selection.files:
        return [entry.display_name, *unread] if unread else []
    report = review_intake(approved, entry, resolve_workspace_policy(authority, entry.workspace_id))
    return [entry.display_name, *unread, *intake_review_lines(report),
            *(f"Suggested ignore line: {group['ignore_line']}" for group in report['groups'] if group['ignore_line'])]


__all__ = ['currentness', 'index_review', 'registered', 'resolve_indexes', 'workspaces_changed']
