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
from typing import TYPE_CHECKING

from daecore import envconf, exception_text, file_probe
from daecore.retrieval.index_state import (
    derived_index_artifacts_exist as derived_index_artifacts_exist,
)
from daecore.retrieval.index_state import memory_only_index_exists as memory_only_index_exists
from daecore.time_utils import utc_now

if TYPE_CHECKING:
    from daecore.retrieval.build.ledger_candidate import CandidateRequest, LedgerStart


@dataclass(frozen=True)
class RefreshRequest:
    """The operator's selection before preflight estimates the work and memory it will need."""

    root: Path | None
    cold: bool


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


def _pin_corpus_config(config, registry):
    """Pin the corpus plane represented by the build's registry snapshot.

    Intake may commit a registry+authority transaction after a caller loaded
    its process config but before it enters the build core.  Re-resolving the
    corpus plane here makes that already-committed snapshot the build preimage
    while preserving the caller's process-stable and hard-geometry settings.
    Synthetic configs carry no configuration geometry identity and stay untouched.
    """
    if getattr(config, 'authority_geometry_hash', None) is None:
        return config

    from daecore.config import (
        config_from_authority,
        load_authority,
        project_corpus_plane,
        validate_authority_document,
    )

    doc = load_authority('exact')
    validate_authority_document(doc, registry)
    requested = config_from_authority(doc, registry=registry)
    return project_corpus_plane(config, requested)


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


class ManualBuildWait:
    """Share one priority wait across a manual operation's index acquisitions."""

    def __init__(self, *, on_wait=None):
        self._budget = float(envconf.get('DAECORE_REFRESH_PRIORITY_WAIT_SEC'))
        self._remaining = self._budget
        self._on_wait = on_wait

    def run(self, acquire):
        """Wait only for a held lease. Work between acquisitions spends no wait time."""
        from daecore.storage.index.generations import GenerationLeaseHeldError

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
    from daecore.storage.index import generations

    started = time.perf_counter()
    with generations.generation_lease(config.index_path):
        result = rebuild_index_leased(config, registry, **options)
        global_build.finish_global_build(config, result, started=started)
    return result


def build_workspace_index(config, registry, workspace_id, *, workspace_config_override=None,
                          workspace_config_overrides=None, **options) -> dict:
    """Acquire the lease before resolving the serving generation or choosing a scoped or full build."""
    from daecore.storage.index import generations

    if workspace_config_override is not None:
        if workspace_config_overrides is not None:
            raise ValueError('two approvals were supplied for one workspace')
        workspace_config_overrides = {workspace_id: workspace_config_override}

    with generations.generation_lease(config.index_path):
        return rebuild_index_leased(config, registry, workspace_id=workspace_id,
                                    workspace_config_overrides=workspace_config_overrides, **options)


def _clear_corpus_watcher_pause(*, scope: str | None = None) -> None:
    """Clear only pause state repaired by a completed publication."""
    import sys

    from daecore import term

    try:
        from daecore.corpus_pause import clear_corpus_pause

        clear_corpus_pause(scope=scope)
    except OSError as exc:
        term.step('warn', 'Watcher remains paused',
                  detail=f'index published, but the durable pause could not be cleared: {exc}', stream=sys.stderr)


def _finish_publication(basis: dict, outcomes: dict, unavailable: dict) -> None:
    from daecore.retrieval.build import precommit
    from daecore.workspace.availability import finish_catchup
    from daecore.workspace.registry import load_registry

    _clear_corpus_watcher_pause(scope=basis['scope'])
    if basis['restore'] is not None:
        return
    registry = load_registry()
    revision = precommit.ConfigRevision(**basis['config_revision'])
    for key, outcome in outcomes.items():
        if outcome not in ('settled', 'approved'):
            continue
        entry = registry.get(key)
        if revision.includes_entry(entry):
            finish_catchup(entry, {'unavailable_workspaces': unavailable})
        else:
            unavailable[key] = 'availability changed after publication; catch-up remains pending'


def _complete_served(config, *, encryption_key=None):
    """Finish a served handoff before starting another build. The caller holds the generation lease."""
    from contextlib import closing

    from daecore.retrieval.build import global_build, ledger_publication
    from daecore.retrieval.build.results import PublicationCompletion
    from daecore.schema_versions import INDEX_SCHEMA_VERSION
    from daecore.storage.index import connections, metadata

    path, broken = global_build.resolve_rebuild_source(config.index_path)
    if broken or not file_probe.path_exists(path):
        return None
    try:
        with closing(connections.open_db_readonly(path, encryption_key=encryption_key, allow_wal=True,
                                                  metadata_only=True)) as conn:
            if metadata.get_meta(conn, 'schema_version') != str(INDEX_SCHEMA_VERSION):
                return None
        if ledger_publication.complete_ledger_publication(
                config, target_encryption_key=encryption_key, after_switch=lambda basis, outcomes: _finish_publication(basis, outcomes, {})):
            return PublicationCompletion()
    except Exception as exc:  # noqa: BLE001 - report the served handoff that cannot finish; never replace it
        return PublicationCompletion(reason=f'could not complete the served publication: {exc}')
    return None


def _select_refresh(config, registry, refresh: RefreshRequest, *, workspace_id, approved: bool):
    """Return the workspace a refresh takes, whether it builds cold, and whether the settings need a whole new index."""
    from daecore.config import hard_refresh_required
    from daecore.storage.index import generations
    from daecore.workspace.scope import workspace_owning_path

    base = Path(config.index_path)
    hard_refresh = not approved and hard_refresh_required(config)
    waiting = generations.next_generation_candidate(base) if hard_refresh else None
    if refresh.root is not None:
        selected = workspace_owning_path(registry, refresh.root)
        if selected is None and waiting:
            generations.refuse_next_generation_candidate(base)
        selected_id = None if selected is None else selected.workspace_id
        if (workspace_id is not None and workspace_id != selected_id) or (selected is None and not hard_refresh):
            raise ValueError('the requested workspace is no longer registered at this path')
        workspace_id = selected_id
    # A missing or incompatible predecessor can still have a compatible unfinished first build.
    # Only an explicit cold request discards that work without first assessing it.
    return workspace_id, refresh.cold or (hard_refresh and waiting is None), hard_refresh


def _enabled_workspaces(config, registry, *, workspace_id, restore_memory_only: bool):
    """Return the enabled workspaces, or refuse a request they cannot answer."""
    from daecore.retrieval.build import ledger_candidate

    enabled = registry.enabled_workspaces()
    if workspace_id is not None:
        entry = registry.get(workspace_id)
        if entry is None:
            raise ValueError(f'workspace {workspace_id!r} is no longer registered')
        if entry.disabled:
            raise ValueError(f'workspace {entry.display_name!r} is disabled; run daecore enable {entry.display_name}')
    if not enabled:
        if registry.workspaces and not restore_memory_only:
            raise ledger_candidate.EmptyRebuildError('every registered workspace is disabled; run daecore enable <workspace>')
        if derived_index_artifacts_exist(config) and not memory_only_index_exists(config):
            raise ledger_candidate.EmptyRebuildError('no workspace is enabled and the existing index may contain documents')
    elif restore_memory_only:
        raise ValueError('a memory-only restore requires no enabled workspaces')
    return enabled


@dataclass(frozen=True)
class _Plan:
    """The candidate one build makes. ``start`` is how it would begin now, or None when the one workspace it would
    take is unavailable. ``unavailable`` gives the reason for each workspace it has to leave as it is."""

    request: CandidateRequest
    start: LedgerStart | None
    unavailable: dict


def _plan_candidate(config, registry, enabled, request: CandidateRequest, overrides, *, persist: bool) -> _Plan:
    """Fill in the request's workspaces and approvals, and widen a scoped build that cannot copy the others."""
    import sys
    from dataclasses import replace

    from daecore import term
    from daecore.config import load_authority_document
    from daecore.retrieval.build import ledger_candidate
    from daecore.workspace.availability import prepare_refresh

    if (overrides or {}).keys() - {entry.workspace_id for entry in enabled}:
        raise ValueError('approved workspace identity does not match its registry entry')
    document = load_authority_document()
    while True:
        entries = enabled if request.scope is None else [registry.get(request.scope)]
        registry, unavailable = prepare_refresh(registry, {e.workspace_id for e in entries}, persist=persist)
        workspaces, approvals = _resolve_workspaces(
            config, registry, [entry.workspace_id for entry in entries], document, overrides, unavailable)
        request = replace(request, workspaces=workspaces, approvals=approvals)
        if request.scope is not None and request.scope in unavailable:
            return _Plan(request, None, unavailable)
        start = ledger_candidate.ledger_start(config, request)
        if request.scope is None or start.start == 'copy':
            break
        # A new layout cannot copy the other workspaces. Recompute the whole population; retain the request
        # in the basis so another workspace's refresh cannot adopt this build.
        request = replace(request, scope=None)
    if unavailable:
        term.step('skip', 'Unavailable workspace roots excluded',
                  detail='; '.join(f'{key} ({registry.get(key).root_path}): {reason}'
                                   for key, reason in unavailable.items()), stream=sys.stderr)
    return _Plan(request, start, unavailable)


def _resolve_workspaces(config, registry, workspace_ids, document, overrides, unavailable: dict):
    """Return each workspace under its current policy and the approvals given for them. When a build is approved, a
    workspace without an approval joins ``unavailable``; one listed there is taken without a config."""
    from dataclasses import replace

    from daecore.config import resolve_workspace_policy
    from daecore.retrieval.build import ledger_candidate
    from daecore.workspace.intake import WorkspaceApproval

    workspaces, approvals = [], {}
    for key in workspace_ids:
        entry = registry.get(key)
        workspace = ledger_candidate.CandidateWorkspace.from_policy(config, entry, resolve_workspace_policy(document, key))
        approved = (overrides or {}).get(key)
        if approved is not None:
            if not isinstance(approved, WorkspaceApproval):
                raise ValueError('approved workspace identity does not match its registry entry')
            approved.validate(entry)
            approvals[key] = approved.selection
            workspace = replace(workspace, approved_identity=approved.root_identity)
        elif overrides is not None:
            unavailable[key] = 'unavailable when sources were approved'
        if key in unavailable:
            workspace = replace(workspace, config=None)
        workspaces.append(workspace)
    return tuple(workspaces), approvals


class _AdoptionProbe:
    """Decide whether the plan's build may continue the stopped candidate at a path. ``assessment`` keeps what the
    candidate was found to be."""

    def __init__(self, base: Path, plan: _Plan):
        self._base, self._request, self._start = base, plan.request, plan.start
        self.assessment = None

    def __call__(self, path) -> bool:
        from contextlib import closing, nullcontext

        from daecore.retrieval.build import candidate, ledger_publication
        from daecore.storage.index import connections

        request = self._request
        if not request.reuse_inference_artifacts:
            return False
        self.assessment = candidate.assess_ledger_candidate(
            path, expected_contract=self._start.contract, expected_basis_sha256=self._start.basis_sha256,
            encryption_key=request.target_encryption_key)
        if not self.assessment.resumable:
            if request.requested_workspace is not None:
                self._refuse_to_retire_another_request(path)
            return False
        with (closing(connections.open_db_readonly(path, encryption_key=request.target_encryption_key,
                                                   metadata_only=True, allow_wal=True)) as stopped,
              closing(connections.open_db_readonly(request.serving_path, metadata_only=True, allow_wal=True))
              if request.serving_path else nullcontext() as previous):
            return ledger_publication.can_adopt(stopped, previous, finalized=self.assessment.finalized)

    def _refuse_to_retire_another_request(self, path) -> None:
        """A scoped refresh cannot retire a whole-index candidate or another workspace's work. It only retires its
        own candidate, when this request now requires another basis."""
        from contextlib import closing

        from daecore.retrieval.build import state
        from daecore.schema_versions import INDEX_SCHEMA_VERSION
        from daecore.storage.index import connections, generations, metadata

        with closing(connections.open_db_readonly(path, encryption_key=self._request.target_encryption_key,
                                                  metadata_only=True, allow_wal=True)) as stopped:
            if metadata.get_meta(stopped, 'schema_version') != str(INDEX_SCHEMA_VERSION):
                generations.refuse_next_generation_candidate(self._base)
            handoff = state.read_ledger_handoff(stopped)
            if handoff is None:
                generations.refuse_next_generation_candidate(self._base)
            basis = handoff.basis_json or state.read_ledger_build_record(stopped).basis_json
            if json.loads(basis)['requested_workspace'] != self._request.requested_workspace:
                generations.refuse_next_generation_candidate(self._base)


def _sealed_result(target, plan: _Plan) -> dict:
    """The result of a candidate an earlier build sealed and did not publish."""
    from contextlib import closing

    from daecore.retrieval.build import results, state
    from daecore.storage.index import connections, metadata

    with closing(connections.open_db_readonly(target, encryption_key=plan.request.target_encryption_key, allow_wal=True,
                                              metadata_only=True)) as conn:
        built = results.build_result(conn, embedded=0, cached=conn.execute(
            'SELECT COUNT(*) FROM chunks WHERE memory_id IS NULL').fetchone()[0], start=plan.start.start,
            start_reason=plan.start.reason, build_id=state.read_finalized_build_receipt(conn).build_id,
            outcomes=state.read_ledger_handoff(conn).outcomes)
        if plan.request.scope is None:
            projection = json.loads(metadata.get_meta(conn, 'memory_projection_status') or '{}')
            built.update(memory_projection_degraded=projection.get('status') == 'degraded',
                         memory_rows=projection.get('projected', 0), memory_projection_error_type=projection.get('error_type'))
    return built


def _publish(config, plan: _Plan, target, built: dict, overrides, *, adopted: bool, now, precommit_validator) -> dict:
    """Switch to the built candidate once every approval still describes its workspace, and report the result."""
    from daecore.retrieval.build import ledger_publication, results

    request = plan.request

    def before_switch(path):
        if precommit_validator is not None:
            precommit_validator(path)
        for ws in request.workspaces:
            if ws.workspace_id in request.approvals:
                overrides[ws.workspace_id].validate(ws.entry)

    switch = ledger_publication.publish_ledger_candidate(
        config, candidate_path=target, target_encryption_key=request.target_encryption_key, now=now,
        built=None if adopted else built['build_id'],
        approved=[(ws, request.approvals[ws.workspace_id]) for ws in request.workspaces
                  if ws.workspace_id in request.approvals],
        precommit_validator=before_switch,
        after_switch=lambda basis, outcomes: _finish_publication(basis, outcomes, plan.unavailable))
    mode = 'workspace' if request.scope else 'full' if request.reuse_inference_artifacts else 'cold'
    result = results.publication_result({**built, **switch}, mode=mode, unavailable_workspaces=plan.unavailable)
    if request.scope is not None:
        result.update(scoped=True, workspace=request.scope)
    return result


def _finish_first_indexing(config, plan: _Plan, target, result: dict, approval, lease, *, now) -> None:
    """Read the rest of an added workspace that was published as soon as its first files could be searched.

    There is now one writer and one visible index. A second candidate would either miss the intervening file commits
    or overwrite them at its switch."""
    from contextlib import closing

    from daecore.retrieval import embedders
    from daecore.retrieval.build import ledger_candidate, precommit
    from daecore.storage.index import connections

    request, start = plan.request, plan.start
    workspace, = request.workspaces
    revision = precommit.ConfigRevision(**start.basis['config_revision'])

    def validate():
        approval.validate(workspace.entry)
        if reason := precommit.check(target, revision):
            raise ledger_candidate.ApprovalStale(reason)

    with closing(connections.open_db(target, encryption_key=request.target_encryption_key)) as conn:
        ledger_candidate.finish_initial_indexing(
            conn, workspace, request.approvals[workspace.workspace_id], now=now, validate=validate, result=result,
            start=start, embed=lambda passages: embedders.embed_passages(passages, lease))
    if not result.get('publication_incomplete'):
        _finish_publication(start.basis, result['outcomes'], plan.unavailable)


def rebuild_index_leased(config, registry, *, workspace_id=None, cold=False, workspace_config_overrides=None,
                         precommit_validator=None, target_encryption_key=None, yield_to_manual_priority=False,
                         persist_workspace_availability=True, restore=None, documents_sealed=None, restore_memory_only=False,
                         refresh_request: RefreshRequest | None = None, on_first_search=None, embedder_factory=None):
    """Resolve, build and publish this request under the generation lease its caller already holds."""
    import sys
    from contextlib import ExitStack
    from dataclasses import replace

    from daecore import term
    from daecore.memory.store import ensure_master_key_provisioned
    from daecore.retrieval import embedders
    from daecore.retrieval.build import global_build, ledger_candidate, results
    from daecore.storage.index import generations
    from daecore.workspace.registry import load_registry

    ensure_master_key_provisioned(config)
    recovered = _complete_served(config, encryption_key=target_encryption_key)
    if recovered is not None and not recovered.complete:
        return results.publication_result(publication_incomplete=recovered.reason, serving_incomplete=True)
    if config.authority_geometry_hash is not None:
        live = load_registry()
        if workspace_config_overrides is not None and not live.same_registrations(registry):
            raise ValueError('workspace registration changed after approval')
        registry = live
    config = _pin_corpus_config(config, registry)
    base = Path(config.index_path)
    hard_refresh = False
    if refresh_request is not None:
        workspace_id, cold, hard_refresh = _select_refresh(
            config, registry, refresh_request, workspace_id=workspace_id, approved=workspace_config_overrides is not None)
    enabled = _enabled_workspaces(config, registry, workspace_id=workspace_id, restore_memory_only=restore_memory_only)

    serving, broken = global_build.resolve_rebuild_source(base)
    predecessor = serving if file_probe.path_exists(serving) else None
    scope = workspace_id if predecessor is not None and not (broken or cold or hard_refresh) else None
    plan = _plan_candidate(
        config, registry, enabled,
        ledger_candidate.CandidateRequest(
            workspaces=(), serving_path=predecessor, target_encryption_key=target_encryption_key,
            reuse_inference_artifacts=not cold, restore=restore, scope=scope, requested_workspace=workspace_id),
        workspace_config_overrides, persist=persist_workspace_availability)
    if plan.start is None:
        return results.publication_result(mode='workspace', skipped=[scope], unavailable_workspaces=plan.unavailable,
                                          publication_incomplete='workspace-unavailable')

    may_adopt = _AdoptionProbe(base, plan)
    acquired = generations.adopt_or_begin_generation(base, adopt_probe=may_adopt)
    if acquired.quarantined:
        term.step('warn', 'Previous candidate kept aside', detail=', '.join(map(str, acquired.quarantined)),
                  stream=sys.stderr)
    if hard_refresh and not acquired.adopted:
        plan = replace(plan, request=replace(plan.request, reuse_inference_artifacts=False))
    request = plan.request
    now = utc_now()
    target = acquired.target
    with ExitStack() as resources:
        lease = None
        if acquired.adopted and may_adopt.assessment.finalized:
            built = _sealed_result(target, plan)
        else:
            decision = None
            if request.scope is None:
                decision, lease = global_build._plan_build_residency(
                    config, serving, cold=not request.reuse_inference_artifacts, embedder_factory=embedder_factory)
            else:
                lease = embedders.BuildEmbedderLease(model_id=config.embedder_model, embedder_factory=embedder_factory)
            resources.callback(lease.release)
            built = ledger_candidate.build_ledger_candidate(
                config, request, candidate_path=target, now=now, adopted=acquired.adopted,
                embed=lambda passages: embedders.embed_passages(passages, lease), embedder=lease,
                documents_sealed=documents_sealed, yield_to_manual_priority=yield_to_manual_priority,
                residency_decision=decision, quarantined_files=len(acquired.quarantined))
        initial = workspace_id in request.approvals and built['outcomes'].get(workspace_id) == 'indexing'
        if not initial:
            resources.close()  # Ordinary builds release the model before publication.
        if restore is not None and built.get('memory_projection_degraded'):
            raise ValueError('restored memory projection is degraded')
        result = _publish(config, plan, target, built, workspace_config_overrides, adopted=acquired.adopted, now=now,
                          precommit_validator=precommit_validator)
        if initial and not result.get('publication_incomplete'):
            if on_first_search is not None:
                on_first_search(result['workspace_chunks'][workspace_id])
            if lease is None:  # Adopted a sealed first publication after an interruption.
                lease = embedders.BuildEmbedderLease(model_id=config.embedder_model, embedder_factory=embedder_factory)
                resources.callback(lease.release)
            _finish_first_indexing(config, plan, target, result, workspace_config_overrides[workspace_id], lease, now=now)
        return result


def rebuild_restored_memories(config, registry, **options):
    """Publish restored memory when no workspace is enabled."""
    from daecore.workspace.registry import Registry

    return build_global_index(config, registry if registry is not None else Registry(), cold=True,
                              persist_workspace_availability=False, restore_memory_only=True, **options)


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
    from daecore.inference import passage_geometry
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
                            embedder_bundle_path=passage_geometry.stage_embedder_bundle(config.embedder_model),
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
    from daecore.storage.index import generations

    with generations.generation_lease(config.index_path):
        return _complete_served(config)


def rebuild_in_maintenance(
    config, *, before_publish, cold=False,
    registry_override=None, workspace_config_overrides=None, refresh_request=None,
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
        precommit_validator=before_publish, refresh_request=refresh_request,
    )
