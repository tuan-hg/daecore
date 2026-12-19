"""Render update results without deciding whether installation or recovery succeeded."""
from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from typing import TYPE_CHECKING

from daecore import term
from daecore.cli import data
from daecore.relay_support.protocol import maintenance_refusal

if TYPE_CHECKING:
    from daecore.daemon.runtime_switch import ActivationOutcome


def show_installation_check(flow) -> None:
    """One progress row stays open until the update receipt confirms the selection."""
    if flow is not None:
        flow.stage('preflight', 'Checking the installation', settled='Installation verified')


@dataclass(frozen=True)
class UpdateReceipt:
    version_before: str | None
    version_after: str | None
    elapsed: str
    host_rc: int
    restarted: bool
    ok: bool
    release_notes_url: str | None = None
    remains_disabled: bool = False
    source_refresh: bool = False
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
    intent_error: str | None = None
    state_error: str | None = None

    def unfinished(self) -> list[str]:
        return [label for pending, label in (
            (bool(self.host_rc), 'agent connections'),
            (self.relay_error is not None, 'the MCP relay'),
            (self.launcher_error is not None, 'the Daecore command'),
            (self.migration_error is not None, 'stored data'),
            (self.intent_error is not None, 'health-check settings'),
            (self.state_error is not None, 'the installed-version record'),
        ) if pending]

    @property
    def failed(self) -> bool:
        return self.host_rc != 0 or bool(self.unfinished())

    def detail(self) -> str:
        joined = ', '.join(self.unfinished()) or 'final verification'
        return f'Daecore was installed, but setup did not finish: {joined}'


def display_version(version: str | None) -> str | None:
    """Return the package version without a content-addressed source suffix."""
    if version is None:
        return None
    return version.partition('+src')[0]


def finish_blocked(version: str | None, flow) -> int | None:
    """Read startup permission at the verdict, after all required install work succeeded."""
    from daecore import exit_codes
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
        flow.finish('partial' if needs_setup else 'failed', title=title, detail=detail)
    else:
        term.step('warn' if needs_setup else 'fail', title, detail=detail, stream=sys.stdout)
    return exit_codes.PARTIAL if needs_setup else exit_codes.FAILED


def _release(receipt: UpdateReceipt) -> tuple[str, str | None]:
    """The version change as screens show it, and a note when only local source changed."""
    before = display_version(receipt.version_before)
    after = display_version(receipt.version_after)
    if before and after and before != after:
        release = f'{term.version(before)} {term.arrow(sys.stdout)} {term.version(after)}'
    else:
        shown = after or before
        release = term.version(shown) if shown else 'version unknown'
    note = 'local source refreshed' if receipt.source_refresh and before == after else None
    return release, note


def _service_row(receipt: UpdateReceipt) -> tuple[str, str]:
    if receipt.remains_disabled:
        return 'Disabled', 'run `daecore enable` when ready'
    if receipt.restarted:
        return 'Online', 'open agent sessions reconnect on their next request'
    return 'Stopped', 'starts on the next tool call'


def render_receipt(receipt: UpdateReceipt, *, flow=None) -> None:
    """Report the command's verdict, including post-commit failures and rebuild pauses."""
    if not receipt.ok:
        if receipt.host_rc:
            term.fix_hint('daecore setup', stream=sys.stdout)
        if flow is None:
            term.summary('Update failed', elapsed=receipt.elapsed, ok=False, stream=sys.stdout)
        return
    rows = []
    if receipt.release_notes_url is not None:
        rows.append(('Release notes', receipt.release_notes_url))
    rows.append(_service_row(receipt))
    outlook, pause = receipt.index_rebuild or (None, None)
    if outlook == 'background':
        # Pending settings, not observed work: automatic sync starts the work once Daecore runs.
        rows.append(('Workspace files', f'update queued {term.glyph("·", sys.stdout)} '
                                        'Daecore applies it in the background'))
        rows.append(('', 'follow it with `daecore status --watch`'))
    if flow is not None:
        # The work row spans the whole update; the verdict carries its time.
        flow.complete_stage(timed=False)
    release, note = _release(receipt)
    term.brand_panel(release, rows, note=note, stream=sys.stdout)
    if outlook == 'paused':
        term.step('warn', 'Index rebuild paused', detail=pause.get('detail') or None,
                  fix=pause.get('required_action') or None, stream=sys.stdout)
    if flow is None:
        term.summary(receipt.success_title, elapsed=receipt.elapsed, stream=sys.stdout)


def render_not_applied(outcome, *, flow=None) -> None:
    """An update that changed nothing: its cause once, then an honest verdict."""
    for note in outcome.notes:
        term.step('warn', 'Cleanup', detail=note, stream=sys.stderr)
    term.step('fail', 'Could not switch installations', detail=outcome.detail,
              fix=outcome.repair, stream=sys.stderr)
    if flow is not None:
        flow.finish('failed', title='Update not applied', detail='nothing changed')


def render_restored_failure(outcome, *, service: str, flow=None) -> None:
    """Report restoration after the update worker has shown the original failure.

    The failing step already closed with its one fix; the verdict says how
    Daecore was left and, when it is not running, the command that resumes it.
    """
    for note in outcome.notes:
        term.step('warn', 'Recovery', detail=note, stream=sys.stdout)
    detail = f'Previous installation restored {term.glyph("·", sys.stdout)} {service}'
    if flow is not None:
        flow.finish('failed', title='Update failed', detail=detail)
    else:
        term.step('fail', 'Update failed', detail=detail, stream=sys.stderr)


def _restored_service(outcome, *, remains_disabled: bool) -> str:
    """How Daecore was left after a restored update, with the command that resumes it."""
    if outcome.daemon_restarted:
        return 'Daecore is running it again'
    if remains_disabled:
        return 'Daecore stays disabled until `daecore enable`'
    return 'Daecore did not restart; `daecore restart` starts it'


def _render_maintenance_refusal(outcome, flow) -> None:
    payload = outcome.maintenance_payload or {
        'operation': 'update',
        'reason': outcome.detail,
    }
    with term.suspend_live_output(stream=sys.stderr):
        data.emit(json.dumps(
            maintenance_refusal(**payload), sort_keys=True,
        ), stream=sys.stderr)
    if flow is not None:
        flow.finish('failed', detail='another maintenance operation is active')


def _render_selection_refusal(outcome, flow) -> None:
    for note in outcome.notes:
        term.step('warn', 'Cleanup', detail=note, stream=sys.stderr)
    term.step(
        'fail',
        'Could not switch installations'
        if outcome.status == 'refused-state'
        else 'Older version refused',
        detail=outcome.detail,
        stream=sys.stderr,
    )
    if flow is not None:
        flow.finish(
            'failed',
            detail=(
                'the selected release is older than the running version'
                if outcome.status == 'refused-downgrade'
                else 'the prepared installation could not be selected safely'
            ),
        )


def _render_committed_incomplete(outcome, flow) -> None:
    term.step('fail', 'Installation selected; update completion needs a retry', detail=outcome.detail, stream=sys.stderr)
    term.fix_hint('daecore update', stream=sys.stderr)
    if flow is not None:
        flow.finish('failed', title='Update applied; completion needs attention', detail='Startup or cleanup remains incomplete')


def _render_restoration_failed(outcome, flow) -> None:
    for note in outcome.notes:
        term.step('warn', 'Recovery', detail=note, stream=sys.stderr)
    term.step(
        'fail',
        'Update failed and the previous installation was not fully restored',
        detail=outcome.detail,
        stream=sys.stderr,
    )
    # The next update resumes the recovery; Doctor is the fallback.
    term.fix_hint('run `daecore update`; if it fails again, run `daecore doctor`', stream=sys.stderr)
    if flow is not None:
        flow.finish(
            'failed',
            detail=(
                'recovery is incomplete; the recovery record was kept'
            ),
        )


def _render_unknown_outcome(outcome, flow) -> None:
    term.step(
        'fail',
        'Runtime activation returned an unrecognized outcome',
        detail=f'status {outcome.status!r}; the update did not converge',
        stream=sys.stderr,
    )
    if flow is not None:
        flow.finish('failed', detail='the updater returned an unknown result')


def render_activation_problem(outcome: ActivationOutcome, *, flow, remains_disabled: bool) -> int | None:
    """Report refusals, failures and committed updates whose completion failed."""
    from daecore import exit_codes

    if outcome.status == 'refused-maintenance':
        _render_maintenance_refusal(outcome, flow)
        return exit_codes.FAILED
    if outcome.status in ('refused-state', 'refused-downgrade'):
        _render_selection_refusal(outcome, flow)
        return exit_codes.FAILED
    if outcome.status == 'committed-incomplete':
        _render_committed_incomplete(outcome, flow)
        return exit_codes.FAILED
    if outcome.status == 'failed':
        render_not_applied(outcome, flow=flow)
        return exit_codes.FAILED
    if outcome.status == 'restoration-failed':
        # A failed restoration is never an ordinary update failure: the
        # transition journal still holds the exact predecessor, and the next
        # update resumes recovery rather than starting fresh.
        _render_restoration_failed(outcome, flow)
        return exit_codes.FAILED
    if outcome.status == 'failed-restored':
        render_restored_failure(outcome, flow=flow, service=_restored_service(
            outcome, remains_disabled=remains_disabled,
        ))
        return exit_codes.FAILED
    if outcome.status != 'committed':
        _render_unknown_outcome(outcome, flow)
        return exit_codes.FAILED
    return None
