"""Full installation verification in the interpreter that will serve agents.

When setup runs in another runtime, it asks the selected one through the ``doctor`` entry of
:mod:`daecore.entry`.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import sys
import time
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import asdict
from pathlib import Path

from daecore import term
from daecore.setup.bootstrap.types import StepResult

HEALTH_RECORD_WAIT_SECONDS = 30.0
DOCTOR_INVALIDATION_RETRIES = 3
DOCTOR_INVALIDATION_RETRY_DELAY_SECONDS = 1.0


def _inspect(config):
    from daecore.doctor.contracts import DoctorVerdict, ScanCompleteness
    from daecore.doctor.render import WAITING, message_for_reason, render_human, tally
    from daecore.doctor.session import run_doctor
    from daecore.operations.contract import Initiator
    from daecore.operations.runtime import operation_scope

    with operation_scope('daecore.cli.doctor', initiator=Initiator.CLI,
                         on_wait=lambda: term.step('info', WAITING,
                                                   detail='Ctrl-C stops only verification', stream=sys.stderr)) as context:
        for retry in range(DOCTOR_INVALIDATION_RETRIES + 1):
            result = run_doctor(config_override=config)
            observations = {'project_stores', *(record.health_id for record in result.scan.providers)}
            # A background write can change the memory store or the inputs to
            # one of the checks Doctor actually ran. A change of installation
            # identity or an unidentifiable change still ends verification.
            changed = result.scan.changed
            retryable = (
                result.scan.completeness is ScanCompleteness.INVALIDATED
                and changed and observations.issuperset(changed)
            )
            if not retryable or retry == DOCTOR_INVALIDATION_RETRIES:
                break
            term.step('info', 'Data changed during verification', detail='running Doctor again', stream=sys.stdout)
            time.sleep(DOCTOR_INVALIDATION_RETRY_DELAY_SECONDS)
        # Setup's own flow and receipt carry the verdict; Doctor adds a row for each area with a problem.
        with term.child_flow(stream=sys.stdout) as flow:
            render_human(result, flow=flow, stream=sys.stdout, only_problems=True)
        if result.blocker and result.blocker.get('reason_code') == 'operator_interrupted':
            raise KeyboardInterrupt
        failed = not result.completed or not result.evidence_persisted or result.verdict is DoctorVerdict.FAILED
        context.cli_exit_code = int(failed)
    status = 'failed' if failed else 'advisory' if result.verdict is DoctorVerdict.ATTENTION else 'ok'
    notes = [tally(result.areas)]
    for area in result.areas:
        for check in area.checks:
            if check.verdict in {DoctorVerdict.ATTENTION, DoctorVerdict.FAILED}:
                # One line for the problem and one for its fix, which the receipt shows beneath its row.
                notes.append(f'{check.name}: {check.message or message_for_reason(check.reason_code)}')
                if check.action:
                    notes.append(f'fix: {check.action}')
    return StepResult('doctor', status, int(failed), '\n'.join(notes))


def await_health_record(config) -> None:
    """Give a daemon started moments ago time to create its encrypted health record.

    It creates the record as background work once it is listening, so readiness can
    pass before the record exists, and Doctor reads an absent one as a failure. A
    record that never appears stays Doctor's to report.
    """
    from daecore.assurance.access import AssuranceAuthorityError, AuthorityState
    from daecore.assurance_runtime.authority import open_assurance_authority

    deadline = time.monotonic() + HEALTH_RECORD_WAIT_SECONDS
    while True:
        try:
            with open_assurance_authority(config_override=config):
                return
        except AssuranceAuthorityError as exc:
            if exc.state is AuthorityState.LOCKED or time.monotonic() >= deadline:
                return
        time.sleep(0.2)


def _authority_digest():
    from daecore.config import authority_config_path
    return hashlib.sha256(authority_config_path().read_bytes()).hexdigest()


def _not_checked(note: str) -> StepResult:
    """A final check that gave no result: Doctor showed nothing for it, so its own row says why."""
    from daecore.setup.bootstrap.types import STEP_LABELS

    term.step('fail', STEP_LABELS['doctor'], detail=note, persistent=True, stream=sys.stdout)
    return StepResult('doctor', 'failed', 1, note)


def verify(runtime_config):
    from daecore.operations.runtime import yield_operation_admission
    from daecore.paths import home
    from daecore.relay_support.runtime_selection import select_runtime
    from daecore.setup.bootstrap.planning import _validate_runtime_config_plan
    from daecore.subprocesses import run_captured

    stale = _validate_runtime_config_plan(runtime_config)
    if stale:
        return _not_checked(f'the approved settings changed: {stale}')
    target = select_runtime(home()).require_target()
    digest = _authority_digest()
    await_health_record(runtime_config.config)
    with yield_operation_admission():
        if target is None or Path(sys.prefix).resolve() == target.resolve():
            result = _inspect(runtime_config.config)
        else:
            executable = target / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python')
            completed = run_captured([str(executable), '-I', '-X', 'utf8', '-m', 'daecore.entry', 'doctor',
                                      '--authority', digest, '--runtime', str(target)], cwd=home())
            if completed.returncode == 130:
                raise KeyboardInterrupt
            try:
                payload = json.loads(completed.stdout)
                step, text = payload['step'], payload['text']
                if (set(payload) != {'step', 'text'} or set(step) != {'name', 'status', 'rc', 'note'}
                        or step['name'] != 'doctor' or step['status'] not in {'ok', 'advisory', 'failed'}
                        or type(step['rc']) is not int or step['rc'] != completed.returncode
                        or step['rc'] != int(step['status'] == 'failed')
                        or not isinstance(step['note'], str) or not isinstance(text, str)):
                    raise ValueError('invalid Doctor completion evidence')
                result = StepResult(**step)
            except (KeyError, TypeError, ValueError) as exc:
                detail = completed.stderr.strip() or str(exc)
                return _not_checked(f'the check did not finish in the runtime that serves agents: {detail}')
            term.block(text, stream=sys.stdout)
    # Reacquire bootstrap's admission before accepting the proof. A queued
    # runtime change may complete while that admission is being returned.
    if (_validate_runtime_config_plan(runtime_config)
            or select_runtime(home()).require_target() != target or _authority_digest() != digest):
        return _not_checked('the runtime or settings changed while the check ran')
    return result


def report(arguments: list[str]) -> int:
    """Verify this runtime for the setup that asked, and print the step and its text as one JSON line.

    Its entry ends an interruption with status 130, which the asking setup turns back into one.
    """
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--authority', required=True)
    parser.add_argument('--runtime', required=True, type=Path)
    args = parser.parse_args(arguments)
    from daecore.config import load_daemon_config
    from daecore.paths import home
    from daecore.relay_support.runtime_selection import select_runtime

    def validate():
        if (args.runtime.resolve() != Path(sys.prefix).resolve()
                or select_runtime(home()).require_target() != args.runtime
                or _authority_digest() != args.authority):
            raise RuntimeError('approved runtime or configuration changed')
    validate()
    output = io.StringIO()
    with redirect_stdout(output), redirect_stderr(output):
        result = _inspect(load_daemon_config())
    validate()
    term.emit_line(json.dumps({'step': asdict(result), 'text': output.getvalue()}))
    return result.rc
