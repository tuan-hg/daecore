"""Render update results without deciding whether installation or recovery succeeded."""
from __future__ import annotations

import sys
from dataclasses import dataclass
from typing import TYPE_CHECKING

from daecore import exit_codes, term
from daecore.cli.commands.update.screen import close
from daecore.daemon.update import progress as update_progress

if TYPE_CHECKING:
    from daecore.daemon.runtime_switch import ActivationOutcome


@dataclass(frozen=True)
class UpdateReceipt:
    version_before: str | None
    version_after: str | None
    restarted: bool
    release_notes_url: str | None = None
    remains_disabled: bool = False
    index_rebuild: tuple[str, dict | None] | None = None
    repaired: bool = False

    @property
    def success_title(self) -> str:
        if self.repaired:
            version = display_version(self.version_after)
            return f'Repaired {term.version(version)}' if version else 'Installation repaired'
        return 'Updated'


@dataclass(frozen=True)
class CompletionIssues:
    """One verdict and ordered explanation for the installation's remaining work."""

    host_rc: int = 0
    relay_error: str | None = None
    launcher_error: str | None = None
    migration_error: str | None = None
    service_error: str | None = None
    intent_error: str | None = None
    state_error: str | None = None

    def unfinished(self) -> list[str]:
        return [label for pending, label in (
            (bool(self.host_rc), 'agent connections'),
            (self.relay_error is not None, 'the MCP relay'),
            (self.launcher_error is not None, 'the Daecore command'),
            (self.migration_error is not None, 'stored data'),
            (self.service_error is not None, 'cleaning up and starting Daecore'),
            (self.intent_error is not None, 'health-check settings'),
            (self.state_error is not None, 'the installed-version record'),
        ) if pending]

    @property
    def failed(self) -> bool:
        return bool(self.unfinished())

    def detail(self) -> str:
        return f'Still to do: {", ".join(self.unfinished())}'


def display_version(version: str | None) -> str | None:
    """Return the package version without a content-addressed source suffix."""
    if version is None:
        return None
    return version.partition('+src')[0]


def finish_blocked(version: str | None, flow) -> int | None:
    """Read startup permission at the verdict, after all required install work succeeded."""
    from daecore.daemon.uninstall_transaction import RecoveryStatus, inspect_uninstall_transaction
    from daecore.relay_support.startup import refusal_sentence

    recovery = inspect_uninstall_transaction()
    if recovery.spawn_allowed:
        return None
    needs_setup = recovery.status is RecoveryStatus.UNINSTALLED
    shown = display_version(version)
    release = 'Version' if shown is None else term.version(shown)
    title = f'{release} installed · ' + ('setup required' if needs_setup else 'startup blocked')
    detail = ('Run `daecore setup` to clear the startup block left by the previous uninstall.'
              if needs_setup else refusal_sentence(recovery.as_dict()))
    if flow is not None:
        close(flow, 'partial' if needs_setup else 'failed', title=title, detail=detail)
    else:
        term.step('warn' if needs_setup else 'fail', title, detail=detail, stream=sys.stdout)
    return exit_codes.PARTIAL if needs_setup else exit_codes.FAILED


def _release(receipt: UpdateReceipt) -> str:
    """The version, or the change of version, as screens show it."""
    before = display_version(receipt.version_before)
    after = display_version(receipt.version_after)
    if before and after and before != after:
        return f'{term.version(before)} {term.arrow(sys.stdout)} {term.version(after)}'
    shown = after or before
    return term.version(shown) if shown else 'version unknown'


def _service(receipt: UpdateReceipt) -> str:
    """How the update left Daecore, in one line beneath the result."""
    if receipt.remains_disabled:
        state, note = 'Disabled', 'run `daecore enable` when ready'
    elif receipt.restarted:
        state, note = 'Running', 'open agent sessions reconnect by themselves'
    else:
        state, note = 'Stopped', 'starts on the next tool call'
    return f"{state} {term.glyph('·', sys.stdout)} {note}"


def render_receipt(receipt: UpdateReceipt, flow) -> None:
    """Close a finished update: the version beside the logo, what needs a person's attention, the result with how
    Daecore was left, and what else to know."""
    flow.complete_stage()
    term.brand_panel(_release(receipt), stream=sys.stdout)
    outlook, pause = receipt.index_rebuild or (None, None)
    if outlook == 'paused':
        update_progress.warn('Index rebuild paused', pause.get('detail') or '', pause.get('required_action'))
    close(flow, 'complete', title=receipt.success_title, detail=_service(receipt))
    rows: list[tuple] = []
    if receipt.release_notes_url is not None:
        rows.append(('Release notes', receipt.release_notes_url))
    if outlook == 'background':
        # Pending settings, not observed work: automatic sync starts the work once Daecore runs.
        rows.append(('Workspace files', ('Daecore updates them in the background', 'follow it with `daecore status --watch`')))
    if rows:
        term.panel('', rows, stream=sys.stdout)


def render_activation_problem(outcome: ActivationOutcome, *, flow, remains_disabled: bool) -> int | None:
    """Report an activation that did not commit, or whose completion failed. ``None`` for one that did both."""
    if outcome.status == 'committed':
        return None
    if outcome.status == 'failed-restored':
        # The step that failed has its row already, with its one fix.
        close(flow, 'failed', detail=_restored(outcome, remains_disabled=remains_disabled))
    elif outcome.status == 'committed-incomplete':
        update_progress.fail(outcome.detail, 'daecore update', otherwise=update_progress.FINISH)
        close(flow, 'failed', title='Update not finished', detail='what it changed stays, and the next update goes on')
    elif outcome.status == 'restoration-failed':
        # The next update goes on with the recovery, so this is never shown as an ordinary failure.
        term.step('fail', 'The previous installation was not fully restored', detail=outcome.detail,
                  fix='run `daecore update`; if it fails again, run `daecore doctor`', stream=sys.stderr)
        close(flow, 'failed', detail='recovery is incomplete; the recovery record was kept')
    else:
        update_progress.fail(outcome.detail, outcome.repair)
        close(flow, 'failed', title='Update not applied', detail='nothing changed')
    return exit_codes.FAILED


def _restored(outcome: ActivationOutcome, *, remains_disabled: bool) -> str:
    """How a restored update left Daecore, with the command that starts it again."""
    before = 'everything is as it was before'
    if outcome.daemon_restarted:
        return f'{before}, and Daecore is running'
    if remains_disabled:
        return f'{before}; Daecore stays disabled until `daecore enable`'
    return f'{before}, but Daecore did not restart; `daecore restart` starts it'
