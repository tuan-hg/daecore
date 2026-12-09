"""Approval for command-specific resolved plans: the question and the screen around it.

``ask`` owns the steps every reviewed plan shares on screen: the blank line
that sets the question apart from the review, the approval row, the question,
and that row settled with what was accepted or a ``Not approved`` row with the
reason. ``close_unapproved`` ends a plan that was not approved. The question
helpers answer only the approval question. None of these resolve actions,
select sources or hosts, run preflight, or apply mutations; callers keep that
ordering explicit in their command-specific plan code, along with their own
review, output stream, exit codes and machine output.
"""
from __future__ import annotations

import sys
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum
from typing import TextIO

from daecore import exit_codes, term

# The words a settled approval row ends with: what was accepted, the flag or the person's own answer.
APPROVED_BY_YES = 'approved by --yes'
ANSWERED_YES = 'you answered yes'


# Why a typed question was declined: text that did not match is usually a typo, not a no.
TYPED_MISMATCH = 'the typed text did not match'


def typed(token: str) -> str:
    """What a typed approval row says was accepted."""
    return f'you typed {token}'


class ApprovalStatus(str, Enum):
    """Outcome of an approval boundary."""

    APPROVED = 'approved'
    DECLINED = 'declined'
    REFUSED = 'refused'
    NOT_REQUIRED = 'not-required'


@dataclass(frozen=True)
class ApprovalDecision:
    """Structured result shared by interactive and unattended callers.

    ``detail`` says what was accepted for an approval, the words its settled
    row ends with, and why for a refusal or a no.
    """

    status: ApprovalStatus
    detail: str = ''

    @property
    def approved(self) -> bool:
        return self.status in {
            ApprovalStatus.APPROVED,
            ApprovalStatus.NOT_REQUIRED,
        }

    @property
    def exit_code(self) -> int:
        return exit_codes.OK if self.approved else exit_codes.FAILED


def ask(flow, decide: Callable[[], ApprovalDecision], *, step: str, stream: TextIO,
        apart: bool = True) -> ApprovalDecision:
    """Ask a reviewed plan's one question, beneath its review.

    One blank line sets the question apart from the review above it, unless
    ``apart`` is false because no review is shown above it, as when setup's
    wizard shows its review on its own page. The line goes where the flow
    writes the review and the approval row, which can differ from the
    question's ``stream``. The approval row starts as ``step``, ``decide``
    asks, and the row settles with the decision's own words for what was
    accepted. A refusal, such as no terminal to ask on, shows its reason on a
    ``Not approved`` row; a no shows nothing here, because the verdict says the
    plan was cancelled. Without a flow, machine output reports a refusal itself.
    """
    if apart:
        term.emit_line('', stream=flow.stream if flow is not None else stream)
    if flow is not None:
        flow.stage('approval', step)
    decision = decide()
    if flow is not None:
        if decision.approved:
            flow.approval_granted(detail=decision.detail)
        elif decision.status is ApprovalStatus.REFUSED:
            term.step('fail', 'Not approved', detail=decision.detail, stream=stream)
    return decision


def close_unapproved(flow, decision: ApprovalDecision, *, unchanged: str, title: str | None = None) -> None:
    """End a plan that was not approved: a no cancels it, and a refusal, already named on its row, did not
    finish. Either way the verdict says what stayed unchanged; a typed answer that did not match also says so,
    because it is usually a typo rather than a no."""
    if decision.status is ApprovalStatus.DECLINED:
        flow.finish('interrupted', detail=f'{TYPED_MISMATCH}, so {unchanged}' if decision.detail == TYPED_MISMATCH
                    else unchanged)
    else:
        flow.finish('failed', title=title, detail=unchanged)


def approve_binary(
    *,
    prompt: str,
    assume_yes: bool,
    dry_run: bool,
    stream: TextIO | None = None,
    input_fn: Callable[[], str] | None = None,
) -> ApprovalDecision:
    """Approve one already-resolved binary plan.

    ``--yes`` is represented solely by ``assume_yes`` and has exactly the
    same affirmative result as entering ``y``. A dry-run cannot apply the plan,
    so it records that approval was not required instead of pretending the
    operator approved a destructive mutation.
    """
    if dry_run:
        return ApprovalDecision(
            ApprovalStatus.NOT_REQUIRED,
            'dry-run cannot apply the plan',
        )
    if assume_yes:
        return ApprovalDecision(ApprovalStatus.APPROVED, APPROVED_BY_YES)
    try:
        confirmed = term.confirm(
            prompt,
            default=False,
            assume_yes=False,
            stream=stream,
            input_fn=input_fn,
        )
    except RuntimeError as exc:
        return ApprovalDecision(ApprovalStatus.REFUSED, str(exc))
    if confirmed:
        return ApprovalDecision(ApprovalStatus.APPROVED, ANSWERED_YES)
    return ApprovalDecision(ApprovalStatus.DECLINED, 'operator declined the plan')


def approve_typed_intent(
    *,
    prompt: str,
    expected_token: str,
    assume_yes: bool,
    supplied_token: str | None,
    dry_run: bool,
    required_invocation: str,
    token_option: str,
    interactive: bool | None = None,
    stream: TextIO | None = None,
    input_fn: Callable[[], str] | None = None,
) -> ApprovalDecision:
    """Approve one typed-intent destructive plan.

    Unattended approval is deliberately composite: the ordinary affirmative
    contract (``assume_yes``) and the exact intent token must both be present.
    Supplying the token without ``--yes`` never bypasses an available
    interactive typed prompt.
    """
    if dry_run:
        return ApprovalDecision(
            ApprovalStatus.NOT_REQUIRED,
            'dry-run cannot apply the destructive plan',
        )

    invocation_hint = f'use `{required_invocation}` for unattended purge'
    if assume_yes:
        if supplied_token == expected_token:
            return ApprovalDecision(
                ApprovalStatus.APPROVED,
                f'approved by --yes and {token_option} {expected_token}',
            )
        return ApprovalDecision(ApprovalStatus.REFUSED, invocation_hint)

    if interactive is None:
        try:
            interactive = bool(sys.stdin.isatty())
        except Exception:  # noqa: BLE001 - an unknown stream is non-interactive
            interactive = False
    if not interactive:
        return ApprovalDecision(ApprovalStatus.REFUSED, invocation_hint)

    try:
        confirmed = term.typed_confirm(
            prompt,
            expected_token,
            stream=stream,
            input_fn=input_fn,
        )
    except RuntimeError as exc:
        return ApprovalDecision(
            ApprovalStatus.REFUSED,
            f'{exc}; {invocation_hint}',
        )
    if confirmed:
        return ApprovalDecision(ApprovalStatus.APPROVED, typed(expected_token))
    return ApprovalDecision(ApprovalStatus.DECLINED, TYPED_MISMATCH)


__all__ = [
    'ANSWERED_YES',
    'APPROVED_BY_YES',
    'ApprovalDecision',
    'ApprovalStatus',
    'approve_binary',
    'approve_typed_intent',
    'ask',
    'close_unapproved',
    'typed',
]
