"""Change to a new runtime through the activation transaction, then bring the rest of the installation with it."""
from __future__ import annotations

import sys
import time
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from daecore import exit_codes, term
from daecore.cli.commands.update import installed_runtime, surfaces
from daecore.cli.commands.update import receipt as update_receipt
from daecore.cli.commands.update.candidate import Candidate, prepare_candidate
from daecore.cli.commands.update.screen import stop
from daecore.daemon import runtime_change
from daecore.package_install import runtime_executable

if TYPE_CHECKING:
    from daecore.cli.commands.update.needs import UpdateNeeds
    from daecore.daemon.runtime_switch import ActivationOutcome


@dataclass(frozen=True)
class _Attempt:
    candidate: Candidate
    outcome: ActivationOutcome
    started: float


def install(needs: UpdateNeeds, update_lock, flow) -> int:
    """Change to the runtime ``needs`` ask for, and return the exit code its receipt earned."""
    return _finished(needs, _attempt(needs, update_lock, flow), flow)


def try_gpu(needs: UpdateNeeds, update_lock, flow) -> int | None:
    """Change to the GPU's runtime if it wins its timing there.

    ``None`` says the runtime that serves now stays: the GPU lost, or could not be timed. The trial is gone
    before any update record exists, so the rest of the update goes on as if it never started.
    """
    attempt = _attempt(needs, update_lock, flow)
    if attempt.outcome.status == 'declined':
        return None
    if attempt.outcome.status == 'trial-unavailable':
        try:
            needs.execution.timing.unavailable(attempt.outcome.detail)
        except (OSError, ValueError, RuntimeError) as exc:
            stop('GPU timing', term.reason(exc))
        return None
    return _finished(needs, attempt, flow)


def _attempt(needs: UpdateNeeds, update_lock, flow) -> _Attempt:
    from daecore.daemon import activation

    needs.packages.build(needs.installed.runtime)
    started = time.monotonic()
    if not needs.execution.timing:
        update_receipt.show_installation_check(flow)
    with ExitStack() as resources:
        candidate = prepare_candidate(needs, flow, resources)
        outcome = activation.run_update_transition(candidate.request, notify=_show_step, update_lock=update_lock)
    return _Attempt(candidate, outcome, started)


def _show_step(kind: str, label: str, detail: str | None = None) -> None:
    # Subprocess stages update the live row without claiming completion.
    term.step('warn' if kind == 'warn' else 'info', label, detail=detail, stream=sys.stdout)


def _finished(needs: UpdateNeeds, attempt: _Attempt, flow) -> int:
    """Report an activation that did not commit, or finish the installation around one that did."""
    outcome, stopped = attempt.outcome, attempt.candidate.kept_stopped
    selected = outcome.target_dir if outcome.status in ('committed', 'committed-incomplete') else None
    needs.packages.keep_core(selected)
    failure = update_receipt.render_activation_problem(outcome, flow=flow, remains_disabled=stopped)
    if failure is not None:
        return failure
    version = installed_runtime.installed_version(outcome.target_dir)
    issues = _bring_along(outcome.target_dir, version, attempt.candidate.request.new_update_state)
    elapsed = term.fmt_secs(time.monotonic() - attempt.started)
    if not issues.failed and (blocked := update_receipt.finish_blocked(version, flow)) is not None:
        return blocked
    receipt = update_receipt.UpdateReceipt(
        needs.installed.version,
        version,
        elapsed,
        host_rc=issues.host_rc,
        restarted=outcome.daemon_restarted,
        ok=not issues.failed,
        repaired=needs.repairs,
        release_notes_url=needs.packages.release_notes,
        remains_disabled=stopped,
        source_refresh=needs.packages.is_local,
        index_rebuild=_index_rebuild_outlook() if outcome.daemon_restarted and not issues.failed else None,
    )
    update_receipt.render_receipt(receipt, flow=flow)
    if issues.failed:
        flow.finish('failed', title='Update applied; completion needs attention', detail=issues.detail())
        return exit_codes.FAILED
    flow.finish('complete', title=receipt.success_title)
    return exit_codes.OK


def _bring_along(runtime_dir: Path, version: str | None, recorded: dict) -> update_receipt.CompletionIssues:
    """Bring agent files, the command and health checks to the committed runtime, and read its record back.

    A failure here is an update failure, but it never rolls the committed runtime back. Stored data is not
    planned again: the candidate verified it under its exclusive fence, and writes accepted since then are not
    evidence that the decided update failed.
    """
    term.step('info', 'Verifying installation', detail='updating agent connections', stream=sys.stdout)
    host_rc = surfaces.refresh_connections(str(runtime_executable(runtime_dir, 'daecore')))
    term.step('info', 'Updating the Daecore command', detail='keeping the stable command current')
    command_error = surfaces.publish_command(runtime_dir)
    intent_error = surfaces.reconcile_intents()
    term.step('info', 'Verifying the installed version', detail='reading back the update record')
    state_error = _record_problem(recorded, version)
    if state_error is not None:
        term.step(
            'fail',
            'Update receipt publication failed',
            detail=(
                f'{state_error}; the runtime was installed, but its source '
                'provenance was not recorded'
            ),
            stream=sys.stderr,
        )
    return update_receipt.CompletionIssues(
        host_rc=host_rc, state_error=state_error, launcher_error=command_error, intent_error=intent_error)


def _record_problem(recorded: dict, version: str | None) -> str | None:
    """Why the committed record does not name the selected runtime and the version it reports, or ``None``.

    The commit wrote the record. It is only read back here, because publishing a second one after the commit
    would not be part of it.
    """
    from daecore.daemon import runtime
    from daecore.daemon.update import state as update_state

    current = runtime.current_target()
    if version is None or current is None:
        return 'the promoted runtime identity could not be read'
    expected = update_state.update_state_from_payload(recorded)
    try:
        mismatch = runtime_change.RuntimeSelection(receipt=expected).mismatch()
    except (OSError, update_state.UpdateStateError, ValueError) as exc:
        return str(exc)
    # A matching receipt has the expected target and version: provenance compares both.
    if (
        mismatch is not None
        or Path(expected.runtime_target).resolve() != current.resolve()
        or version != expected.installed_version
    ):
        return 'the committed update receipt does not match the active runtime'
    return None


def _index_rebuild_outlook() -> tuple[str, dict | None] | None:
    """What becomes of the index rebuild the restarted Daecore needs for the new version's policy."""
    from daecore.daemon.status import build_snapshot, rebuild_outlook

    try:
        return rebuild_outlook(build_snapshot())
    except Exception:  # noqa: BLE001 - a status probe never fails the receipt
        return None


__all__ = ['install', 'try_gpu']
