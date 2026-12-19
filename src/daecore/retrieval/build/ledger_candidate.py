"""A private candidate built on the file ledger, one file at a time.

The candidate starts as a copy of the served generation when that generation was cut and embedded under this
build's contracts, and empty otherwise, or when the build is cold. Each workspace the build brings up to date is
compared with its files by the sweep and read by the ingestion step, file by file; in a copy, every other workspace
keeps what the copy holds. Publication uses the receipt sealed with the finished candidate.
"""
from __future__ import annotations

import sys
from collections.abc import Callable
from contextlib import ExitStack
from datetime import datetime
from functools import cache, partial
from pathlib import Path
from uuid import uuid4

from daecore import envconf, file_probe
from daecore.chunk_identity import canonical_json
from daecore.config import Config
from daecore.retrieval import embedders, freshness
from daecore.retrieval.build import candidate, pipeline, settling, state, vectors
from daecore.retrieval.build.candidate_start import CandidateRequest, start_against
from daecore.retrieval.build.contract import BuildSemanticContract
from daecore.retrieval.build.counted_embedding import CountedEmbedding
from daecore.retrieval.build.ledger_checks import NO_ROWS, kept_faults, verify_ledger
from daecore.retrieval.build.loss_checks import (
    LossNotProven,
    emptied_workspaces,
    guard_declarations,
    unproven_losses,
)
from daecore.retrieval.build.metrics import BuildMetrics
from daecore.retrieval.build.served_evidence import (
    holds_ledger,
    ledger_digests,
    recorded_membership,
    same_ledger,
    served_state,
    served_workspaces,
)
from daecore.retrieval.build.workspace_progress import WorkspaceProgress
from daecore.retrieval.build.workspaces import ApprovalStale, CandidateWorkspace, check_approval
from daecore.retrieval.due_files import Reading
from daecore.retrieval.survey_storage import runtime_survey_storage
from daecore.storage.index import chunk_projection, file_ledger, metadata
from daecore.time_utils import utc_now


class CannotContinue(ValueError):
    """A stopped candidate this build may not continue, though it is sound: the caller sets it aside and starts a
    new candidate."""


@runtime_survey_storage()
def build_ledger_candidate(root_config: Config, request: CandidateRequest, *, candidate_path: Path,
                           embed: Callable[[list[dict]], dict[str, bytes]], embedder, now: datetime,
                           adopted: bool = False, documents_sealed: Callable[[object], None] | None = None,
                           yield_to_manual_priority: bool = False, residency_decision=None,
                           quarantined_files: int = 0) -> dict:
    """Build a private candidate that brings the request's workspaces up to their files, then seal it unpublished.

    The candidate starts as a copy of the served generation when that generation was cut and embedded under this
    build's contracts, and every workspace outside the request keeps what the copy holds. Otherwise, and always in
    a cold build, it starts empty and holds only the request's workspaces, each read in full. An empty candidate has no rows of its own to keep, so it refuses with ``LossNotProven`` to drop what
    the generation before it serves without proof that it is gone: a workspace whose folder is unavailable or cannot
    be listed, before any file is read, and after reading, a file it could not read or examine and a loss a sweep's
    guard would hold. ``DAECORE_ALLOW_EMPTY_REBUILD=1`` drops them, and the result's ``dropped`` names them. The
    result's ``start`` says how the candidate started, with ``start_reason`` naming why a warm build could not copy.

    A workspace whose policy changed is brought under the new policy first, and a workspace new to the index takes
    the files it could list. In a copy, one whose folder is unavailable, or whose new policy cannot be applied yet
    because part of it could not be listed, keeps what the copy holds, with that policy still owed; the result's
    ``outcomes`` says which. ``embed`` gives the vectors of passages a file read adds, after the ingestion step has
    reused any vector the candidate holds for the same text and a warm build any the predecessor holds for it under
    the same embedding contract; ``embedder`` projects memories.

    ``adopted`` continues a candidate an earlier build of the same basis left unsealed, which the caller has
    assessed with ``assess_ledger_candidate``: each file transaction it committed stands, its sealed stages are
    checked before anything is written and then reopened, and it keeps the instant it took before reading any
    file. A cold build always starts new.

    An automatic build opts into manual priority. It yields between committed files so a compatible warm build
    can continue those commits. The caller owns the generation lease through this call.

    A workspace in ``approvals`` ends as a setup or ``add`` build: it is brought to exactly the files its approval
    listed, under the rules it was made with, and owes a sweep for the rest. An approval that no longer describes
    its workspace raises ``ApprovalStale`` before anything is read or written.

    ``documents_sealed`` is the proof of the request's ``restore``: it is called with the candidate,
    every file read and nothing written to it after, before memories are projected, so the memories it converges
    are the ones projected. It reads the documents through ``sealed_document_texts`` and writes nothing to the
    candidate; a change to them after it leaves the candidate unsealed. The restore is part of the basis, so only
    the same restore continues a candidate it left. ``ledger_start`` says how a build of this request starts.
    """
    if adopted != file_probe.path_exists(candidate_path):
        raise ValueError('a ledger candidate continues only one that exists, and starts new only where none does')
    if adopted and not request.reuse_inference_artifacts:
        raise ValueError('a cold build starts new')
    if (request.restore is None) != (documents_sealed is None):
        raise ValueError('a restore build names its restore and gives its proof together')
    from daecore.retrieval import ingest_governor
    from daecore.retrieval.build import cancellation
    from daecore.storage.index import generations

    with ExitStack() as stack:
        cancelled = stack.enter_context(cancellation.defer_first_sigint())

        requested = cancellation.build_cancellation(cancelled, yield_to_manual_priority=yield_to_manual_priority)

        def checkpoint():
            if requested():
                if cancelled():
                    raise vectors.BuildCancelled('build cancelled at a durable file boundary')
                raise vectors.BuildCancelled('automatic build yielded to manual priority at a candidate checkpoint')

        serving, reusable = pipeline.open_serving(
            request.serving_path, reuse_inference_artifacts=request.reuse_inference_artifacts, connections=stack)
        begun = start_against(root_config, request, serving)
        contract, start, reason = begun.contract, begun.start, begun.reason
        if request.scope is not None and start != 'copy':
            raise CannotContinue(f'a scoped build requires a compatible serving generation: {reason or start}')
        # A warm build reuses the predecessor's vector for a text it holds, when that vector is the one this build's
        # model would give; a cold build embeds every text.
        lends = reusable and pipeline.serving_vectors_compatible(serving, contract, for_reuse=True)
        governor = ingest_governor.IngestRamGovernor(embedders.EMBED_BATCH_SIZE)
        embedded = CountedEmbedding(embed, lender=serving if lends else None, governor=governor)
        approved = {workspace.workspace_id: check_approval(workspace, request.approvals[workspace.workspace_id])
                    for workspace in request.workspaces if workspace.workspace_id in request.approvals}
        # An existing candidate is never copied over: a continued one opens as it stands.
        conn, _seeded = pipeline.open_candidate(candidate_path, serving, request.serving_path, may_seed=start == 'copy',
                                                 target_encryption_key=request.target_encryption_key, connections=stack)
        if adopted:
            record = _continued(conn, begun.basis, serving)
            watermark = metadata.IndexWatermark(record.watermark_epoch, record.watermark_micro)
        else:
            from daecore.testing.crashpoints import crashpoint

            record = None
            crashpoint('build-pre-manifest')
            watermark = _begun(conn, contract, begun.basis, start=start, serving=serving)
        projections = stack.enter_context(ExitStack())
        window = None
        if (_takes_memories_saved_meanwhile(request, serving)
                and (lends or pipeline.serving_vectors_compatible(serving, contract, for_reuse=True))):
            window = projections.enter_context(generations.projection_window(root_config.index_path))
        files = _CandidateFiles(conn, serving, request, approved, copied=start == 'copy', continues=record, now=now,
                                checkpoint=checkpoint)
        files.apply_policies()
        files.settle(embedded)
        checkpoint()
        files.account_for_losses()
        files.seal()
        # The copy can hold a passage without a vector, as an older update could leave one: it is embedded here as
        # in a full build, and the stage then requires one vector per passage.
        checkpoint()
        repaired = vectors.embed_missing_vectors(
            conn, embedder, batch_size=embedders.EMBED_BATCH_SIZE, cancel_requested=requested, governor=governor,
            verify_only=request.scope is not None)
        proved = None
        if documents_sealed is not None:
            proved = state.corpus_payload_sha256(conn)
            documents_sealed(conn)
        run = pipeline.CandidateRun(
            root_config=root_config,
            workspace_count=sum(outcome in ('settled', 'approved') for outcome in files.outcomes.values()),
            contract=contract, metrics=BuildMetrics(vectors_reused_serving=embedded.lent,
                                                     vectors_embedded=embedded.count + repaired.embedded,
                                                     candidate_adopted=adopted, quarantined_files=quarantined_files),
            conn=conn, serving=serving, watermark=watermark,
            reuse_inference_artifacts=request.reuse_inference_artifacts,
        )
        result = run.finish(embedder=embedder, count=embedded.count + repaired.embedded, seconds=embedded.seconds,
                            scoped=request.scope is not None, checkpoint=checkpoint, corpus_proof=proved,
                            decision=residency_decision, reader_rules=start != 'copy',
                            close_projections=projections.close, window=window)
        return {**result, 'outcomes': files.outcomes,
                'start': start, 'start_reason': reason, 'dropped': files.dropped,
                'build_id': state.read_finalized_build_receipt(conn).build_id}


def _takes_memories_saved_meanwhile(request: CandidateRequest, serving) -> bool:
    """Whether memories saved while the build runs can go into the candidate too: only when it replaces the whole
    served index, and not for an approval, a restore or a new key."""
    return (serving is not None and request.scope is None and request.restore is None and not request.approvals
            and request.target_encryption_key is None and holds_ledger(serving))


class _CandidateFiles:
    """The open candidate of one build while its workspaces are brought up to their files.

    The steps run once each, in this order: ``apply_policies``, ``settle``, ``account_for_losses`` and ``seal``. Every
    refusal comes before ``seal``, so a refused candidate stays unsealed. ``outcomes`` says what became of each
    workspace and ``dropped`` names what the operator allowed the candidate to lose.

    ``approved`` holds the look that checked each approved workspace, ``copied`` says the candidate started as a copy
    of the served generation, and ``continues`` is the build record of the stopped candidate this run continues.
    """

    def __init__(self, conn, serving, request: CandidateRequest, approved: dict, *, copied: bool,
                 continues: state.LedgerBuildRecord | None, now: datetime, checkpoint: Callable[[], None]):
        self._conn, self._serving, self._request = conn, serving, request
        self._approved, self._copied, self._continues = approved, copied, continues
        self._now, self._checkpoint = now, checkpoint
        self._allow_loss = bool(envconf.get('DAECORE_ALLOW_EMPTY_REBUILD'))
        self._recorded = cache(partial(recorded_membership, serving))
        self._positions = {workspace.workspace_id: index for index, workspace in enumerate(request.workspaces, 1)}
        self.outcomes: dict[str, str] = {}
        self.dropped: list[str] = []
        self._looks: dict[str, settling.Look] = {}
        self._first_surveys: dict = {}
        self._partial_policies: dict = {}

    def apply_policies(self) -> None:
        """Bring each workspace under its policy, and refuse when an empty candidate could not read one it serves.

        The policy passes list folders and read no file, so a refusal comes before any file is read. An approved
        workspace takes its policy from its approval when it settles."""
        for workspace in self._request.workspaces:
            self._checkpoint()
            key = workspace.workspace_id
            self.outcomes[key] = 'ready' if key in self._approved else self._apply_policy(workspace)
        if self._continues is not None:
            _require_unchanged_since_it_began(self._conn, self._request.workspaces, self.outcomes, self._continues.copied)
        if not self._copied:
            self.dropped = sorted(f'{key} ({self.outcomes.get(key, "not in this build")})'
                                  for key in served_workspaces(self._serving) if self.outcomes.get(key) != 'ready')
        if self.dropped and not self._allow_loss:
            raise LossNotProven(f'an empty candidate must read every workspace it serves: {", ".join(self.dropped)}')

    def _apply_policy(self, workspace: CandidateWorkspace) -> str:
        """Run one workspace's policy pass, and keep the look it took when a later step can use it."""
        key = workspace.workspace_id
        finding = self._progress(workspace)
        try:
            outcome, first, applied = settling.policy_pass(
                self._conn, workspace, now=self._now, release_held=self._allow_loss,
                predecessor=partial(self._previous, key), found=finding.found)
        finally:
            finding.close()
        if applied and not first.complete:
            self._partial_policies[key] = first
        elif not applied and first is not None:
            self._first_surveys[key] = first
        return outcome

    def settle(self, embed: CountedEmbedding) -> None:
        """Bring every workspace that is ready up to its files, or to the files its approval listed."""
        # A file the candidate holds no history for, as in an empty candidate, inherits the predecessor's, as a full
        # build's files do.
        ready = [workspace for workspace in self._request.workspaces if self.outcomes[workspace.workspace_id] == 'ready']
        for workspace in ready:
            key = workspace.workspace_id
            with self._progress(workspace) as watch:
                reading = Reading(workspace.config, embed, self._now, history=self._serving, checkpoint=self._checkpoint,
                                  watch=watch, can_prepare=embed.governor.can_prepare_next)
                self._looks[key] = (self._settle_approved(workspace, reading) if key in self._approved else
                                    self._settle(workspace, reading))

    def _settle(self, workspace: CandidateWorkspace, reading: Reading) -> settling.Look:
        """Settle one workspace, starting from the look its policy pass took when there is one."""
        key = workspace.workspace_id
        first = self._first_surveys.pop(key, None)

        def survey():
            nonlocal first
            if first is None:
                return workspace.survey(found=reading.watch.found)
            current, first = first, None
            return current

        return settling.settle_candidate(self._conn, workspace.rules, reading, survey_for=survey,
                                         ignore_rules_for=workspace.ignore_rules, release_held=self._allow_loss,
                                         predecessor=partial(self._previous, key))

    def _settle_approved(self, workspace: CandidateWorkspace, reading: Reading) -> settling.Look:
        """Bring an approved workspace to exactly the files its approval listed, from the look that checked it."""
        key = workspace.workspace_id
        approval, survey = self._request.approvals[key], self._approved[key]
        initial_add = self._can_publish_early(key)
        result = settling.settle_approved(
            self._conn, approval.rules_for(workspace), workspace.ignore_rules(), reading, survey, approval.files,
            predecessor=partial(self._previous, key), initial_add=initial_add)
        if result is None:
            raise ApprovalStale(f'the approval of {key} cannot be applied: part of the workspace could not be '
                                f'listed, or a loss could not be proven')
        return settling.Look(survey.restricted_to(approval.files), result, False)

    def account_for_losses(self) -> None:
        """Record each settled workspace's outcome, then refuse a loss nothing proves and a ledger that disagrees
        with what the build saw."""
        self.outcomes.update({key: 'approved' if key in self._approved else 'settled' for key in self._looks})
        self.outcomes.update({key: 'indexing' for key in self._approved
                              if file_ledger.initial_indexing(self._conn, (key,))})
        self.dropped += self._unproven_losses()
        verify_ledger(self._conn, state.read_ledger_build_record(self._conn).copied if self._copied else None,
                      self._request.workspaces, self.outcomes, self._looks)
        surveys = {**self._first_surveys, **{key: look.survey for key, look in self._looks.items()}}
        for key, survey in surveys.items():
            if survey is not None:
                self.dropped.extend(guard_declarations(self._conn, self._serving, key, survey,
                                                       allow_loss=self._allow_loss))

    def _unproven_losses(self) -> list[str]:
        """What the settled candidate lost without proof. Refuses it unless the operator allowed the loss."""
        lost = unproven_losses(self._conn, self._serving, self._request.workspaces, self._looks,
                               self._partial_policies, self._recorded, copied=self._copied)
        if lost and not self._allow_loss:
            kind = 'a copied' if self._copied else 'an empty'
            more = f' (and {len(lost) - 5} more)' if len(lost) > 5 else ''
            raise LossNotProven(f'{kind} candidate would drop what it could not see: {"; ".join(lost[:5])}{more}')
        return lost

    def seal(self) -> None:
        """Seal the rows and the file ledger together, so a resumed build checks both before it writes."""
        completed_at = _utc_text()
        state.complete_stage(self._conn, stage='rows', item_ids=state.corpus_membership(self._conn),
                             completed_at=completed_at, ordered_unique=True)
        state.complete_stage(self._conn, stage='ledger', item_ids=file_ledger.membership(self._conn),
                             completed_at=completed_at, ordered_unique=True)
        # Publication asks for the operator's leave again before it drops what this run dropped.
        state.record_ledger_dropped(self._conn, self.dropped, outcomes=self.outcomes,
                                    emptied=emptied_workspaces(self._conn, self._serving, self._looks))
        self._conn.commit()

    def _previous(self, key: str, survey):
        # A complete survey of a copy can use its own ledger. An empty start, or a later incomplete look
        # after private turns have run, needs the original evidence for the files the predecessor held.
        if self._serving is None or (self._copied and survey.complete):
            return None
        return self._recorded(key)

    def _progress(self, workspace: CandidateWorkspace) -> WorkspaceProgress:
        return WorkspaceProgress(workspace.entry.display_name, self._positions[workspace.workspace_id],
                                 len(self._positions), workspace.root, stream=sys.stderr)

    def _can_publish_early(self, key: str) -> bool:
        """Only an individually approved addition can publish early. A workspace with a previous complete version
        serves that version until the switch."""
        request = self._request
        return (key == request.requested_workspace and len(request.workspaces) == 1
                and self._continues is None and request.restore is None and request.reuse_inference_artifacts
                and (self._serving is None or self._copied)
                and (file_ledger.read_workspace(self._conn, key) is None
                     or file_ledger.initial_indexing(self._conn, (key,))))


def _begun(conn, contract: BuildSemanticContract, basis: dict, *, start: str, serving) -> metadata.IndexWatermark:
    """Set up a new candidate's state and return the instant it takes before reading any file."""
    # Taken before any file is read, so an edit made while the build runs is newer than the candidate.
    watermark = metadata.IndexWatermark.now()
    chunk_projection.init_schema(conn, embed_dim=contract.embedder_dim)
    contracts = contract.serving_meta()
    if start == 'copy':
        contracts = freshness.first_passage_sizing(conn, contracts)
    # The reader stamp advances at the seal after files have been read.
    for key, value in contracts.items():
        if key != 'reader_contract_version':
            metadata.set_meta(conn, key, value)
    # The record keeps what the copy holds before the build writes to it: the served generation may change
    # meanwhile.
    copied = ledger_digests(conn) if start == 'copy' else None
    state.initialize_ledger_build_state(
        conn, contract=contract, basis=basis, build_id=uuid4().hex, started_at=_utc_text(),
        watermark_epoch=watermark.epoch, watermark_micro=watermark.micro,
        copied=copied or {}, fork=served_state(serving, copied=copied))
    return watermark


def _continued(conn, basis: dict, serving) -> state.LedgerBuildRecord:
    """Check a stopped candidate before anything is written to it, reopen its sealed stages, and return its build
    record."""
    if state.read_finalized_build_receipt(conn) is not None:
        raise ValueError('a sealed candidate is published, not continued')
    record = state.read_ledger_build_record(conn)
    if record.basis_json != canonical_json(basis):
        raise CannotContinue('the candidate was started from another basis')
    # A file the served generation took in while the build was stopped, even one whose size and time did not
    # change, is not something a look at the folders can find again: the build starts new instead.
    now = served_state(serving)
    fork = state.read_ledger_handoff(conn).fork
    if not same_ledger(fork, now, rechecked={workspace_id for workspace_id, _ in basis['workspaces']}):
        raise CannotContinue('the served index took in changes to files while the build was stopped')
    candidate.verify_completed_stages(conn)
    state.reopen_stages(conn)
    # While it was stopped, the generation before it could change: its publication owes each workspace a sweep.
    # The continued run projects the memories saved meanwhile itself.
    # Only memory is reprojected across the stop. Keep the original ledger evidence until publication knows
    # which workspaces this run actually settled.
    state.record_ledger_resumed(conn, {**fork, 'search_revision': now['search_revision']})
    conn.commit()
    return record


def _require_unchanged_since_it_began(conn, workspaces: tuple[CandidateWorkspace, ...], outcomes: dict[str, str],
                                      copied: dict[str, tuple[str, str | None]]) -> None:
    """Refuse to continue when a workspace this run will not bring up to date no longer holds what the candidate held
    when its build began: the stopped run changed it, and nothing now proves those changes or takes them back."""
    by_id = {workspace.workspace_id: workspace for workspace in workspaces}
    changed = sorted(workspace_id for workspace_id, outcome in outcomes.items() if outcome != 'ready' and kept_faults(
        conn, copied.get(workspace_id, (NO_ROWS, None)), workspace_id,
        by_id[workspace_id].policy.policy_hash if outcome == 'root unlisted' else None))
    if changed:
        raise CannotContinue(f'the stopped build changed workspaces it can no longer bring up to date: '
                             f'{", ".join(changed)}')


def _utc_text() -> str:
    return utc_now().strftime('%Y-%m-%dT%H:%M:%SZ')


__all__ = ['CannotContinue', 'build_ledger_candidate']
