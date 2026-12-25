"""Rebuild preparation and dispatch, independent of command rendering.

Callers retain admission, generation leases they already hold, and outer
transactions. This owner selects the existing build path and carries the
publication callbacks through without acquiring another maintenance fence.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

from daecore import envconf, file_probe
from daecore.retrieval.index_state import (
    derived_index_artifacts_exist as derived_index_artifacts_exist,
)
from daecore.retrieval.index_state import memory_only_index_exists as memory_only_index_exists


@dataclass(frozen=True)
class RefreshRequest:
    """The operator's selection before preflight estimates the work and memory it will need."""

    root: Path | None
    cold: bool


class ManualBuildWait:
    """Share one priority wait across a manual operation's index acquisitions."""

    def __init__(self, *, on_wait=None):
        self._budget = float(envconf.get('DAECORE_REFRESH_PRIORITY_WAIT_SEC'))
        self._remaining = self._budget
        self._on_wait = on_wait

    def run(self, acquire):
        """Wait only for a held lease. Work between acquisitions spends no wait time."""
        from daecore.storage.index.generations.lease import GenerationLeaseHeldError

        deadline = time.monotonic() + self._remaining
        waiting = False
        while True:
            try:
                return acquire()
            except GenerationLeaseHeldError:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise
                if not waiting:
                    waiting = True
                    if self._on_wait is not None:
                        self._on_wait(self._budget)
                time.sleep(min(2.0, remaining))
                self._remaining = max(0.0, deadline - time.monotonic())


def wait_for_manual_build(run_build, *, on_wait=None):
    """Wait once for an automatic build to yield to held manual priority."""
    return ManualBuildWait(on_wait=on_wait).run(run_build)


def rebuild_index(config, registry, *, workspace_id=None, cold=False, workspace_config_overrides=None,
                  precommit_validator=None, yield_to_manual_priority=False, persist_workspace_availability=True,
                  restore=None, documents_sealed=None, refresh_request: RefreshRequest | None = None,
                  on_first_search=None, embedder_factory=None):
    """Dispatch a build request. All authoritative decisions are made under the generation lease."""
    options = dict(workspace_config_overrides=workspace_config_overrides, precommit_validator=precommit_validator,
                   yield_to_manual_priority=yield_to_manual_priority)
    if embedder_factory is not None:
        options['embedder_factory'] = embedder_factory
    if refresh_request is not None:
        options['refresh_request'] = refresh_request
    if workspace_id is not None:
        if cold or restore or not persist_workspace_availability:
            raise ValueError('a cold build or restore requires a whole-index request')
        if on_first_search is not None:
            options['on_first_search'] = on_first_search
        return build_workspace_index(config, registry, workspace_id, **options)
    return build_global_index(config, registry, cold=cold, persist_workspace_availability=persist_workspace_availability,
                              restore=restore, documents_sealed=documents_sealed, **options)


def build_global_index(config, registry, **options) -> dict:
    """Acquire the generation lease once and record the elapsed time of a completed global publication."""
    from daecore.retrieval.build import global_build
    from daecore.storage.index.generations import lease

    started = time.perf_counter()
    with lease.generation_lease(config.index_path):
        result = rebuild_index_leased(config, registry, **options)
        global_build.finish_global_build(config, result, started=started)
    return result


def build_workspace_index(config, registry, workspace_id, *, workspace_config_override=None,
                          workspace_config_overrides=None, **options) -> dict:
    """Acquire the lease before resolving the serving generation or choosing a scoped or full build."""
    from daecore.storage.index.generations import lease

    if workspace_config_override is not None:
        if workspace_config_overrides is not None:
            raise ValueError('two approvals were supplied for one workspace')
        workspace_config_overrides = {workspace_id: workspace_config_override}

    with lease.generation_lease(config.index_path):
        return rebuild_index_leased(config, registry, workspace_id=workspace_id,
                                    workspace_config_overrides=workspace_config_overrides, **options)


def rebuild_index_leased(config, registry, *, workspace_id=None, cold=False, workspace_config_overrides=None,
                         precommit_validator=None, target_encryption_key=None, yield_to_manual_priority=False,
                         persist_workspace_availability=True, restore=None, documents_sealed=None, restore_memory_only=False,
                         refresh_request: RefreshRequest | None = None, on_first_search=None, embedder_factory=None):
    """Resolve, build and publish this request under the generation lease its caller already holds."""
    from daecore.memory.store import ensure_master_key_provisioned
    from daecore.retrieval.build import after_publication, build_plan, global_build, results
    from daecore.retrieval.build.candidate_start import CandidateRequest
    from daecore.retrieval.build.leased_build import CallerHooks, LeasedBuild

    ensure_master_key_provisioned(config)
    recovered = after_publication.complete_served(config, encryption_key=target_encryption_key)
    if recovered is not None and not recovered.complete:
        return results.publication_result(publication_incomplete=recovered.reason, serving_incomplete=True)
    approvals = workspace_config_overrides
    config, registry = build_plan.current_settings(config, registry, approved=approvals is not None)
    hard_refresh = False
    if refresh_request is not None:
        workspace_id, cold, hard_refresh = build_plan.select_refresh(
            config, registry, refresh_request, workspace_id=workspace_id, approved=approvals is not None)
    enabled = build_plan.enabled_workspaces(config, registry, workspace_id=workspace_id,
                                            restore_memory_only=restore_memory_only)

    serving, broken = global_build.resolve_rebuild_source(Path(config.index_path))
    predecessor = serving if file_probe.path_exists(serving) else None
    scope = workspace_id if predecessor is not None and not (broken or cold or hard_refresh) else None
    plan = build_plan.plan_candidate(
        config, registry, enabled,
        CandidateRequest(
            workspaces=(), serving_path=predecessor, target_encryption_key=target_encryption_key,
            reuse_inference_artifacts=not cold, restore=restore, scope=scope, requested_workspace=workspace_id),
        approvals, persist=persist_workspace_availability)
    if plan.start is None:
        return results.publication_result(mode='workspace', skipped=[scope], unavailable_workspaces=plan.unavailable,
                                          publication_incomplete='workspace-unavailable')
    build_plan.require_every_held_workspace(config, registry, plan)
    hooks = CallerHooks(precommit_validator=precommit_validator, documents_sealed=documents_sealed,
                        on_first_search=on_first_search, embedder_factory=embedder_factory,
                        yield_to_manual_priority=yield_to_manual_priority)
    return LeasedBuild(config, plan, approvals, hooks).run(serving, renew=hard_refresh)


def rebuild_restored_memories(config, registry, **options):
    """Publish restored memory when no workspace is enabled."""
    from daecore.workspace.registry import Registry

    return build_global_index(config, registry if registry is not None else Registry(), cold=True,
                              persist_workspace_availability=False, restore_memory_only=True, **options)


def rebuild_while_leased(config, registry, *, embedder_factory=None):
    """Run the daemon's automatic build while its caller owns the generation lease.

    The caller also owns residency deferral and its serving-resource lock.
    Cooperative manual preemption stays enabled for this entry point. The
    daemon may have started on older settings, so the build takes the corpus
    policy saved in the settings file, as an operator refresh does.
    """
    return rebuild_index_leased(config, registry, yield_to_manual_priority=True, embedder_factory=embedder_factory)


def complete_interrupted_publication(config, registry):
    """Finish the already-selected generation; never replace it on failure."""
    from daecore.retrieval.build import after_publication
    from daecore.storage.index.generations import lease

    with lease.generation_lease(config.index_path):
        return after_publication.complete_served(config)


def rebuild_in_maintenance(
    config, *, before_publish, cold=False,
    registry_override=None, workspace_config_overrides=None, refresh_request=None,
):
    """Rebuild inside the caller's existing transaction and publication gate.

    Full builds call ``before_publish`` exactly at cutover.
    """
    from daecore.storage.index.pointer import index_exists
    from daecore.workspace.registry import load_registry

    registry = registry_override or load_registry()
    if not registry.workspaces and index_exists(config.index_path) and not memory_only_index_exists(config):
        raise RuntimeError('the index contains corpus state but its workspace registry is absent; restore the registry before rebuilding')
    return rebuild_index(
        config, registry, cold=cold,
        workspace_config_overrides=workspace_config_overrides,
        precommit_validator=before_publish, refresh_request=refresh_request,
    )
