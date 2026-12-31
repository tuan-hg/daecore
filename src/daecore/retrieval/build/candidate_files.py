"""Bring the workspaces of an open candidate up to their files, and refuse to seal what nothing proves."""
from __future__ import annotations

import sys
from collections.abc import Callable
from datetime import datetime
from functools import cache, partial

from daecore import envconf
from daecore.retrieval.build import settling, state
from daecore.retrieval.build.candidate_start import CandidateRequest, CannotContinue
from daecore.retrieval.build.counted_embedding import CountedEmbedding
from daecore.retrieval.build.ledger_checks import NO_ROWS, kept_faults, verify_ledger
from daecore.retrieval.build.loss_checks import (
    LossNotProven,
    emptied_workspaces,
    guard_declarations,
    unproven_losses,
)
from daecore.retrieval.build.served_evidence import recorded_membership, served_workspaces
from daecore.retrieval.build.source_selection import LEFT_OUT, unread_refusal
from daecore.retrieval.build.workspace_progress import WorkspaceProgress
from daecore.retrieval.build.workspaces import ApprovalStale, CandidateWorkspace
from daecore.retrieval.due_files import Reading
from daecore.storage.index import file_ledger
from daecore.time_utils import utc_now


class CandidateFiles:
    """The open candidate of one build while its workspaces are brought up to their files.

    The steps run once each, in this order: ``apply_policies``, ``settle``, ``account_for_losses`` and ``seal``. Every
    refusal comes before ``seal``, so a refused candidate stays unsealed. ``outcomes`` says what became of each
    workspace and ``dropped`` names what the operator allowed the candidate to lose. ``unfinished`` is the progress of
    an added workspace that is published with its first files, for the part of the build that reads the rest.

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
        self.unfinished: WorkspaceProgress | None = None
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
            unread = {key: self.outcomes.get(key, LEFT_OUT)
                      for key in served_workspaces(self._serving) if self.outcomes.get(key) != 'ready'}
            if unread and not self._allow_loss:
                raise LossNotProven(unread_refusal(unread))
            self.dropped = sorted(f'{key} ({why})' for key, why in unread.items())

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
        ready = [workspace for workspace in self._request.workspaces if self.outcomes[workspace.workspace_id] == 'ready']
        # Nobody can search this candidate yet, so its files need not each write their keywords.
        with self._conn.keywords_in_groups():
            for workspace in ready:
                key = workspace.workspace_id
                with self._progress(workspace) as watch:
                    # A file the candidate holds no history for, as in an empty candidate, inherits the predecessor's,
                    # as a full build's files do.
                    reading = Reading(workspace.config, embed, self._now, history=self._serving,
                                      checkpoint=self._checkpoint, watch=watch, can_prepare=embed.governor.can_prepare_next)
                    self._looks[key] = (self._settle_approved(workspace, reading) if key in self._approved else
                                        self._settle(workspace, reading))
                    if key in self._approved and file_ledger.initial_indexing(self._conn, (key,)):
                        watch.unfinished, self.unfinished = True, watch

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
            raise ApprovalStale(f'the approval of {key} cannot be applied: its folder could not be listed')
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

    @property
    def settled_count(self) -> int:
        """How many workspaces the build brought up to their files."""
        return sum(outcome in ('settled', 'approved') for outcome in self.outcomes.values())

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
        completed_at = utc_text()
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


def utc_text() -> str:
    """The time now, as a candidate's build state records it."""
    return utc_now().strftime('%Y-%m-%dT%H:%M:%SZ')


__all__ = ['CandidateFiles', 'utc_text']
