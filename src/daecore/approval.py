"""Narrow approval primitives for command-specific resolved plans.

These helpers answer only the approval question. They do not resolve actions,
select sources/hosts, run preflight, or apply mutations; callers must keep that
ordering explicit in their command-specific plan code.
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


def granted(*, assume_yes: bool) -> str:
    """What a yes-or-no approval row says was accepted."""
    return APPROVED_BY_YES if assume_yes else ANSWERED_YES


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
    """Structured result shared by interactive and unattended callers."""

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
        return ApprovalDecision(ApprovalStatus.APPROVED, 'approved interactively')
    return ApprovalDecision(ApprovalStatus.DECLINED, 'operator declined the plan')


def approve_typed_intent(
    *,
    prompt: str,
    expected_token: str,
    assume_yes: bool,
    supplied_token: str | None,
    dry_run: bool,
    required_invocation: str,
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
                'approved by --yes plus the typed-intent token',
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
        return ApprovalDecision(ApprovalStatus.APPROVED, 'typed intent confirmed')
    return ApprovalDecision(
        ApprovalStatus.DECLINED,
        f'expected the exact token {expected_token!r}',
    )


__all__ = [
    'ApprovalDecision',
    'ApprovalStatus',
    'approve_binary',
    'approve_typed_intent',
]
