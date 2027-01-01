"""Carry out one planned build under the generation lease its caller holds."""
from __future__ import annotations

import json
import sys
from collections.abc import Callable
from contextlib import ExitStack, closing
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path

from daecore import term
from daecore.retrieval import embedders
from daecore.retrieval.build import (
    candidate_seal,
    first_indexing,
    global_build,
    ledger_candidate,
    ledger_publication,
    live_add,
    precommit,
    results,
    state,
)
from daecore.retrieval.build.adoption import AdoptionProbe
from daecore.retrieval.build.after_publication import finish_publication
from daecore.retrieval.build.build_plan import Plan
from daecore.retrieval.build.workspace_progress import WorkspaceProgress
from daecore.retrieval.build.workspaces import ApprovalStale
from daecore.storage.index import connections, metadata
from daecore.storage.index.generations import candidates
from daecore.time_utils import utc_now


@dataclass(frozen=True)
class CallerHooks:
    """What a build takes from its caller: ``precommit_validator`` is its last check before the switch,
    ``documents_sealed`` the proof of a restore, and ``embedder_factory`` the model to embed with.
    ``on_first_search`` hears how many passages of an added workspace can be searched while the rest is read. With
    ``yield_to_manual_priority``, a build a person starts may interrupt this one."""

    precommit_validator: Callable | None = None
    documents_sealed: Callable | None = None
    on_first_search: Callable | None = None
    embedder_factory: Callable | None = None
    yield_to_manual_priority: bool = False


class LeasedBuild:
    """One planned build, from taking its candidate to serving it.

    ``approvals`` holds the approval each workspace of a setup or ``add`` build is published by, checked again just
    before the switch. An added workspace can be published as soon as its first files can be searched; the build then
    reads the rest into the index it serves."""

    def __init__(self, config, plan: Plan, approvals, hooks: CallerHooks):
        self._config, self._plan, self._approvals, self._hooks = config, plan, approvals, hooks
        self._unfinished = None

    def run(self, serving: Path, *, renew: bool) -> dict:
        """Continue the stopped candidate this build may continue, or build a new one, then publish it and report.

        ``serving`` is the index served now. ``renew`` embeds everything again unless a stopped candidate continues.
        An added workspace needs no candidate when the index in use can take it."""
        if not renew and live_add.index_in_use_takes(self._config, self._plan.request, self._plan.start, serving):
            return self._add_to_index_in_use(serving, utc_now())
        adoption = AdoptionProbe(Path(self._config.index_path), self._plan)
        acquired = candidates.adopt_or_begin_generation(Path(self._config.index_path), adopt_probe=adoption)
        if acquired.quarantined:
            term.step('warn', 'Previous candidate kept aside', detail=', '.join(map(str, acquired.quarantined)),
                      stream=sys.stderr)
        if renew and not acquired.adopted:
            self._plan = replace(self._plan, request=replace(self._plan.request, reuse_inference_artifacts=False))
        now = utc_now()
        with ExitStack() as models:
            if acquired.adopted and adoption.assessment.finalized:
                built, lease = _sealed_result(acquired.target, self._plan), None
            else:
                built, lease = self._build(acquired, serving, now, models)
            return self._serve(acquired, built, lease, now, models)

    def _add_to_index_in_use(self, serving: Path, now: datetime) -> dict:
        """Queue the approved files in the index readers use now, then read them there."""
        request, start = self._plan.request, self._plan.start
        workspace, = request.workspaces
        progress = WorkspaceProgress(workspace.entry.display_name, None, None, workspace.root, stream=sys.stderr)
        with progress as watch, closing(connections.open_db(serving)) as conn:
            watch.unfinished = True
            result = live_add.enroll(conn, self._config, workspace, request.approvals[request.scope], start,
                                     now=now, watch=watch)
        self._unfinished = progress
        with ExitStack() as models:
            self._read_the_rest(serving, result, self._lease(models), now, on_first_search=self._hooks.on_first_search)
        return results.publication_result(result, mode='workspace', unavailable_workspaces=self._plan.unavailable)

    def _build(self, acquired, serving: Path, now: datetime, models: ExitStack):
        """Build the candidate and return its result with the model lease, which ``models`` releases."""
        request, hooks = self._plan.request, self._hooks
        decision = None
        if request.scope is None:
            decision, lease = global_build.plan_build_residency(
                self._config, serving, cold=not request.reuse_inference_artifacts, embedder_factory=hooks.embedder_factory)
            models.callback(lease.release)
        else:
            lease = self._lease(models)
        built = ledger_candidate.build_ledger_candidate(
            self._config, request, candidate_path=acquired.target, now=now, adopted=acquired.adopted,
            embed=lambda passages: embedders.embed_passages(passages, lease), embedder=lease,
            documents_sealed=hooks.documents_sealed, yield_to_manual_priority=hooks.yield_to_manual_priority,
            residency_decision=decision, quarantined_files=len(acquired.quarantined))
        self._unfinished = built.pop('unfinished')
        return built, lease

    def _lease(self, models: ExitStack):
        lease = embedders.BuildEmbedderLease(model_id=self._config.embedder_model,
                                             embedder_factory=self._hooks.embedder_factory)
        models.callback(lease.release)
        return lease

    def _serve(self, acquired, built: dict, lease, now: datetime, models: ExitStack) -> dict:
        """Publish the built candidate, and read the rest of an added workspace published with its first files."""
        request = self._plan.request
        added = request.requested_workspace
        first_files = added in request.approvals and built['outcomes'].get(added) == 'indexing'
        if not first_files:
            models.close()  # Ordinary builds release the model before publication.
        if request.restore is not None and built.get('memory_projection_degraded'):
            raise ValueError('restored memory projection is degraded')
        result = self._publish(acquired, built, now)
        if first_files and not result.get('publication_incomplete'):
            if self._hooks.on_first_search is not None:
                self._hooks.on_first_search(result['workspace_chunks'][added])
            # A sealed first publication adopted after an interruption has loaded no model yet.
            self._read_the_rest(acquired.target, result, self._lease(models) if lease is None else lease, now)
        return result

    def _publish(self, acquired, built: dict, now: datetime) -> dict:
        """Switch to the built candidate once every approval still describes its workspace, and report the result."""
        plan, request = self._plan, self._plan.request
        approved = [(ws, request.approvals[ws.workspace_id]) for ws in request.workspaces
                    if ws.workspace_id in request.approvals]

        def before_switch(path):
            if self._hooks.precommit_validator is not None:
                self._hooks.precommit_validator(path)
            for ws, _ in approved:
                self._approvals[ws.workspace_id].validate(ws.entry)

        with term.loading('Checking the index', stream=sys.stderr):
            switch = ledger_publication.publish_ledger_candidate(
                self._config, candidate_path=acquired.target, target_encryption_key=request.target_encryption_key, now=now,
                built=None if acquired.adopted else built['build_id'], approved=approved,
                precommit_validator=before_switch,
                after_switch=lambda basis, outcomes: finish_publication(basis, outcomes, plan.unavailable))
        mode = 'workspace' if request.scope else 'full' if request.reuse_inference_artifacts else 'cold'
        result = results.publication_result({**built, **switch}, mode=mode, unavailable_workspaces=plan.unavailable)
        if request.scope is not None:
            result.update(scoped=True, workspace=request.scope)
        return result

    def _read_the_rest(self, target, result: dict, lease, now: datetime, *, on_first_search=None) -> None:
        """Read the files of an added workspace that still wait in the index readers use now.

        There is now one writer and one visible index. A second candidate would either miss the intervening file commits
        or overwrite them at its switch."""
        request, start = self._plan.request, self._plan.start
        workspace, = request.workspaces
        revision = precommit.ConfigRevision(**start.basis['config_revision'])

        def validate():
            self._approvals[workspace.workspace_id].validate(workspace.entry)
            if reason := precommit.check(target, revision):
                raise ApprovalStale(reason)

        with closing(connections.open_db(target, encryption_key=request.target_encryption_key)) as conn:
            first_indexing.finish_initial_indexing(
                conn, workspace, request.approvals[workspace.workspace_id], now=now, validate=validate, result=result,
                start=start, embed=lambda passages: embedders.embed_passages(passages, lease),
                progress=self._unfinished, on_first_search=on_first_search)
        if not result.get('publication_incomplete'):
            finish_publication(start.basis, result['outcomes'], self._plan.unavailable)


def _sealed_result(target, plan: Plan) -> dict:
    """The result of a candidate an earlier build sealed and did not publish."""
    with closing(connections.open_db_readonly(target, encryption_key=plan.request.target_encryption_key, allow_wal=True,
                                              metadata_only=True)) as conn:
        built = results.build_result(conn, embedded=0, cached=conn.execute(
            'SELECT COUNT(*) FROM chunks WHERE memory_id IS NULL').fetchone()[0], start=plan.start.start,
            start_reason=plan.start.reason, build_id=candidate_seal.read_finalized_build_receipt(conn).build_id,
            outcomes=state.read_ledger_handoff(conn).outcomes)
        if plan.request.scope is None:
            projection = json.loads(metadata.get_meta(conn, 'memory_projection_status') or '{}')
            built.update(memory_projection_degraded=projection.get('status') == 'degraded',
                         memory_rows=projection.get('projected', 0), memory_projection_error_type=projection.get('error_type'))
    return built


__all__ = ['CallerHooks', 'LeasedBuild']
