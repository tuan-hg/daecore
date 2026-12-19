"""Bring one workspace's rows in a candidate under its policy and up to its files."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

from daecore import file_probe
from daecore.retrieval import sweep
from daecore.retrieval.build.workspaces import Approval, ApprovalStale, CandidateWorkspace


def _available(workspace: CandidateWorkspace) -> bool:
    if workspace.config is None:
        return False
    try:
        return file_probe.path_is_dir(workspace.root)
    except OSError:
        return False


@dataclass(frozen=True)
class Look:
    """The last look a settled workspace's build wrote, what its rows are checked against before the seal, or None
    when a look met rules its policy was not applied with before any was written; and whether its files met such
    rules, so it owes its policy pass."""

    survey: object | None
    result: sweep.SweepResult | None
    policy_owed: bool


def policy_pass(conn, workspace: CandidateWorkspace, *, now: datetime, release_held: bool, predecessor,
                 found=None):
    """Bring one workspace's rows under its policy, reading no file, and say whether its files can be brought up
    to date (``ready``) or why its rows are carried as the candidate holds them: ``unavailable`` or
    ``root unlisted``. ``found`` receives each eligible file the look finds."""
    if not _available(workspace):
        return 'unavailable', None, False
    policy_sha256 = workspace.policy.policy_hash
    # Compare this root's current listing. Checking only the old absolute ignore paths misses a moved root.
    first = workspace.survey(found=found)
    if '.' in first.inaccessible or sweep.needs_policy_pass(conn, workspace.workspace_id, policy_sha256, survey=first):
        passed = sweep.apply_policy(conn, workspace.workspace_id, workspace.root, lambda: first,
                                    policy_sha256=policy_sha256, sources=sweep.workspace_sources(workspace.policy),
                                    now=now, release_held=release_held, predecessor=predecessor)
        if not passed.applied:
            # No concurrent writer operates on this private candidate.
            return 'root unlisted', first, False
        return 'ready', first, True
    return 'ready', first, False


def settle(conn, workspace: CandidateWorkspace, *, embed, now: datetime, history, checkpoint, release_held, first,
            predecessor, watch: sweep.SettleWatch) -> Look:
    """Bring one workspace's rows in the candidate up to its files and return its last look; ``history`` is the
    generation before the candidate, for a file the candidate holds no history of. ``watch`` shows the work."""
    def survey():
        nonlocal first
        if first is None:
            return workspace.survey(found=watch.found)
        current, first = first, None
        return current

    settled = sweep.settle_candidate(workspace.config, conn, workspace.workspace_id, workspace.root,
                                     survey_for=survey, sources=sweep.workspace_sources(workspace.policy),
                                     policy_sha256=workspace.policy.policy_hash,
                                     ignore_rules_for=workspace.ignore_rules, embed=embed, now=now, history=history,
                                     checkpoint=checkpoint, release_held=release_held, predecessor=predecessor,
                                     watch=watch, can_prepare=embed.governor.can_prepare_next)
    return Look(settled.survey, settled.last, settled.policy_owed)


def settle_approved(conn, workspace: CandidateWorkspace, approval: Approval, survey, *, embed, now: datetime,
                     history, checkpoint, predecessor, watch: sweep.SettleWatch, initial_add: bool) -> Look:
    """Bring an approved workspace's rows in the candidate to exactly the files its approval listed, from
    ``survey``, the look that checked the approval, and return the look its rows are checked against.
    ``watch`` shows the work."""
    workspace_id = workspace.workspace_id
    result = sweep.settle_approved(workspace.config, conn, workspace_id, workspace.root, survey, approval.files,
                                   sources=sweep.workspace_sources(workspace.policy),
                                   policy_sha256=approval.policy_sha256, ignore_rules=workspace.ignore_rules(),
                                   embed=embed, now=now, history=history, checkpoint=checkpoint, predecessor=predecessor,
                                   watch=watch, initial_add=initial_add, can_prepare=embed.governor.can_prepare_next)
    if result is None:
        raise ApprovalStale(f'the approval of {workspace_id} cannot be applied: part of the workspace could not be '
                            f'listed, or a loss could not be proven')
    return Look(survey.restricted_to(approval.files), result, False)
