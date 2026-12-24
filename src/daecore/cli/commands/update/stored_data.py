"""The stored-data migrations an installed runtime still plans, and running them through its transaction.

A plan is trusted only from the exact runtime asked, and only as actions from a closed vocabulary. Any other answer
counts as a failed probe, so the update fails closed.
"""
from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from daecore import runtime_use
from daecore.cli.commands.update import installed_runtime
from daecore.subprocesses import no_window_kwargs

if TYPE_CHECKING:
    from daecore.daemon.runtime_switch import ActivationOutcome


@dataclass(frozen=True)
class ReconcileAction:
    name: str
    command: tuple[str, ...]


_SAFE_RECONCILE_COMMANDS = frozenset({
    ('refresh', '--all'),
    ('update',),
})

# The bridge answer is a plan over already-persisted fingerprints: config
# load plus a handful of index/store meta reads, with no model work. The
# bound is generous because a cold candidate venv pays full interpreter and
# import start-up; a probe that cannot answer inside it is treated as failed
# and the update fails closed.
_DRIFT_PLAN_TIMEOUT_SEC = 300.0

# The internal `_drift-plan` protocol version this updater understands. A
# candidate emitting a different integer changed the protocol deliberately;
# the probe fails closed rather than guessing at its plan.
_DRIFT_PLAN_SCHEMA = 2


def _reconcile_action(rule) -> ReconcileAction | None:
    """Accept one named action only from the updater's closed command vocabulary."""
    if not isinstance(rule, dict):
        return None
    name = rule.get('name')
    command = rule.get('command')
    if not isinstance(name, str) or not name:
        return None
    if not isinstance(command, list) or not command:
        return None
    if not all(isinstance(part, str) and part for part in command):
        return None
    command_tuple = tuple(command)
    if command_tuple not in _SAFE_RECONCILE_COMMANDS:
        return None
    return ReconcileAction(name, command_tuple)


def _reconcile_plan(payload, returncode: int, expected_version: str) -> list[ReconcileAction] | None:
    """Bind a candidate's plan to its independently observed version and exit verdict."""
    if not isinstance(payload, dict):
        return None
    if payload.get('ok') is not True or payload.get('schema_version') != _DRIFT_PLAN_SCHEMA:
        return None
    responder = payload.get('runtime_version')
    if not isinstance(responder, str) or not responder:
        return None
    if not installed_runtime.versions_equal(responder, expected_version):
        return None
    planned = payload.get('planned')
    if not isinstance(planned, list):
        return None
    drift = payload.get('drift')
    if not isinstance(drift, bool) or drift != bool(planned):
        return None
    if returncode != (3 if drift else 0):
        return None
    actions = []
    for rule in planned:
        action = _reconcile_action(rule)
        if action is None:
            return None
        actions.append(action)
    return actions


def remaining_reconcile_rules(
    new_exe: str, cwd: str, *, expected_version: str | None,
) -> list[ReconcileAction] | None:
    """Actions the NEW runtime still plans (``[]`` = provably
    nothing), or ``None`` on any probe failure.

    The probe is plan-only (the hidden ``_drift-plan`` bridge) and runs
    through the NEW runtime so the hint reflects the fingerprints the installed
    code actually carries, and it names the actual owning command.

    Fail closed on every irregular answer: a timeout, an exit code other than
    the plan verdicts (0 clean / 3 drift), stdout that is not exactly one JSON
    object, an unexpected protocol version, an answer from a runtime other
    than ``expected_version``, or a planned command outside the closed safe
    vocabulary."""
    if not isinstance(expected_version, str) or not expected_version:
        # Without an independently read distribution version, the caller
        # cannot prove that the subprocess answer came from the runtime it
        # intended to probe.
        return None
    cmd = [new_exe, '_drift-plan']
    try:
        proc = runtime_use.runtime_run(cmd, capture_output=True, text=True,
                              encoding='utf-8', errors='replace', cwd=cwd,
                              env=installed_runtime.update_environment(),
                              timeout=_DRIFT_PLAN_TIMEOUT_SEC, **no_window_kwargs())
        if proc.returncode not in (0, 3):
            return None
        # One JSON object and nothing else: json.loads refuses trailing text,
        # and any leading chrome breaks the parse, so a noisy child cannot
        # smuggle a plan past this read.
        return _reconcile_plan(json.loads(proc.stdout), proc.returncode, expected_version)
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return None


def converge_data_migrations(
    new_exe: str,
    rules: list[ReconcileAction] | None,
    *,
    expected_version: str | None,
    update_lock,
) -> ActivationOutcome:
    """Run ``rules`` through the transaction a new runtime uses, for packages that are already current."""
    from daecore.daemon.runtime_switch import ActivationOutcome

    if rules is None:
        return ActivationOutcome('failed', 'the runtime could not inspect required data migrations')
    from types import SimpleNamespace

    from daecore.daemon.update import dispatch as update_dispatch
    from daecore.daemon.update import journal as update_journal
    from daecore.daemon.update import state as update_state
    from daecore.inference import profile

    candidate = Path(new_exe).resolve().parent.parent
    receipt = update_state.read_update_state()
    record = profile.load_state_strict()
    if receipt is None or record is None or expected_version is None:
        return ActivationOutcome('failed', 'installed runtime provenance is required before data migration')
    request = SimpleNamespace(
        candidate_version=expected_version, predecessor_exe=new_exe,
        requested_mode=record.requested_mode, requested_source=record.requested_source,
        restart_daemon=True,
        new_update_state=update_state.update_state_payload(receipt),
    )
    update_dispatch.verify_protocol(candidate)
    journal_id = update_journal.prepare_request(request, candidate)
    return update_dispatch.dispatch(update_lock=update_lock, journal_id=journal_id)


__all__ = [
    'ReconcileAction',
    'converge_data_migrations',
    'remaining_reconcile_rules',
]
