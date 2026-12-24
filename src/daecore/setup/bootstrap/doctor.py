"""Setup's final check of the whole installation, run by the runtime that will serve agents."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import sys
import time
from collections.abc import Iterator
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import asdict
from pathlib import Path

from daecore import term
from daecore.setup.bootstrap.types import StepResult
from daecore.setup.bootstrap.words import step_name

HEALTH_RECORD_WAIT_SECONDS = 30.0
# What one runtime tells another about its check. The setup that asked times the step itself.
_ANSWER = {'name': str, 'status': str, 'rc': int, 'note': str}


class UnfinishedCheck(RuntimeError):
    """The runtime that serves agents gave no answer; the text is what it said instead."""


def _run_doctor(config, screen):
    """Doctor's result, from a second run when something it read changed meanwhile. ``screen`` shows its progress."""
    from daecore.doctor.contracts import ScanCompleteness
    from daecore.doctor.progress import CheckProgress
    from daecore.doctor.session import run_doctor

    def run():
        progress = CheckProgress(screen)
        progress.reading()
        try:
            return run_doctor(config_override=config, progress=progress)
        finally:
            progress.stop()

    result = run()
    # A background write can change the memory store or what a check read. A change of installation, or one that
    # cannot be identified, still ends verification at once.
    changed = result.scan.changed
    observations = {'project_stores', *(record.health_id for record in result.scan.providers)}
    if result.scan.completeness is ScanCompleteness.INVALIDATED and changed and observations.issuperset(changed):
        term.step('info', 'Data changed during verification', detail='running Doctor again', stream=sys.stdout)
        result = run()
    return result


def _notes(result) -> Iterator[str]:
    """The closing words, then one line for each problem and one for its fix, which the receipt shows beneath its row."""
    from daecore.doctor.closing import closing_words
    from daecore.doctor.contracts import DoctorVerdict
    from daecore.doctor.findings import message_for_reason

    yield ' · '.join(filter(None, closing_words(result)))
    problems = (check for area in result.areas for check in area.checks
                if check.verdict in {DoctorVerdict.ATTENTION, DoctorVerdict.FAILED})
    for check in problems:
        yield f'{check.name}: {check.message or message_for_reason(check.reason_code)}'
        if check.action:
            yield f'fix: {check.action}'


def _refused_for_now(result) -> bool:
    """Whether nothing failed but a model test that could not run for now, as when memory was short."""
    from daecore.doctor.contracts import DoctorVerdict

    failed = [check for area in result.areas for check in area.checks if check.verdict is DoctorVerdict.FAILED]
    return (result.evidence_persisted and bool(failed)
            and all(not check.available and check.reason_code == 'model_probe_unavailable' for check in failed))


def _inspect(config, screen):
    """Check everything, and once more after a wait when nothing failed but a model test refused for now.

    That test loads each model beside the running service, so another program's short use of memory can refuse it."""
    step = _inspect_once(config, screen, may_wait=True)
    if step is None:
        from daecore.assurance_runtime.model_wait import wait_until_models_run

        label = 'Waiting to test the models again'
        term.step('info', label, detail='memory was short or the accelerator busy', persistent=True, stream=sys.stdout)
        with term.waiting(label, stream=screen):
            # Only the model test repeats: each full check adds to the health record and holds up Daecore's own work.
            wait_until_models_run(config)
        step = _inspect_once(config, screen, may_wait=False)
    return step


def _inspect_once(config, screen, *, may_wait: bool) -> StepResult | None:
    """One full check and its rows, or ``None``, with nothing shown, when it is worth waiting for another."""
    from daecore.doctor.contracts import DoctorVerdict
    from daecore.doctor.render import WAITING, render_human
    from daecore.operations.contract import Initiator
    from daecore.operations.runtime import operation_scope

    with operation_scope('daecore.cli.doctor', initiator=Initiator.CLI,
                         on_wait=lambda: term.step('info', WAITING,
                                                   detail='Ctrl-C stops only verification', stream=sys.stderr)) as context:
        result = _run_doctor(config, screen)
        if may_wait and _refused_for_now(result):
            context.cli_exit_code = 1
            return None
        # Setup's own flow and receipt carry the verdict; Doctor adds a row for each area with a problem.
        with term.child_flow(stream=sys.stdout) as flow:
            render_human(result, flow=flow, stream=sys.stdout, only_problems=True)
        if result.blocker and result.blocker.get('reason_code') == 'operator_interrupted':
            raise KeyboardInterrupt
        failed = not result.completed or not result.evidence_persisted or result.verdict is DoctorVerdict.FAILED
        context.cli_exit_code = int(failed)
    status = 'failed' if failed else 'advisory' if result.verdict is DoctorVerdict.ATTENTION else 'ok'
    return StepResult('doctor', status, int(failed), '\n'.join(_notes(result)))


def await_health_record(config) -> None:
    """Give a daemon started moments ago time to create its encrypted health record.

    It does so in the background, after readiness can pass, and Doctor reads an absent record as a failure."""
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
    term.step('fail', step_name('doctor'), detail=note, persistent=True, stream=sys.stdout)
    return StepResult('doctor', 'failed', 1, note)


def _read_answer(completed) -> tuple[StepResult, str]:
    """The other runtime's step and the text it showed. An answer that is damaged, or that its exit contradicts,
    raises ``ValueError``."""
    try:
        payload = json.loads(completed.stdout)
        kinds = {name: type(value) for name, value in payload['step'].items()} | {'text': type(payload['text'])}
        result, text = StepResult(**payload['step']), payload['text']
    except (AttributeError, KeyError, TypeError, ValueError) as exc:
        raise ValueError(str(exc)) from exc
    if len(payload) != 2 or kinds != {**_ANSWER, 'text': str}:
        raise ValueError('invalid Doctor completion evidence')
    expected = {'ok': 0, 'advisory': 0, 'failed': 1}.get(result.status)
    if result.name != 'doctor' or not result.rc == expected == completed.returncode:
        raise ValueError('invalid Doctor completion evidence')
    return result, text


def _last_words(screen) -> str:
    """The last line another runtime wrote, when its errors went to Setup's screen."""
    if screen is None:
        return ''
    screen.settle()
    return next((line.strip() for line in reversed(screen.snapshot()) if line.strip()), '')


def _inspect_in(target: Path, digest: str) -> StepResult:
    """Have the runtime that serves agents check itself, and show what it found."""
    from daecore.paths import home
    from daecore.subprocesses import run_captured

    executable = target / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python')
    screen = sys.stdout if getattr(sys.stdout, 'draws_progress', False) else None
    completed = run_captured([str(executable), '-I', '-X', 'utf8', '-m', 'daecore.entry', 'doctor',
                              '--authority', digest, '--runtime', str(target)], cwd=home(), screen=screen)
    if completed.returncode == 130:
        raise KeyboardInterrupt
    try:
        result, text = _read_answer(completed)
    except ValueError as exc:
        raise UnfinishedCheck(completed.stderr.strip() or _last_words(screen) or str(exc)) from exc
    term.block(text, stream=sys.stdout)
    return result


def verify(runtime_config):
    from daecore.operations.runtime import yield_operation_admission
    from daecore.paths import home
    from daecore.relay_support.runtime_selection import select_runtime
    from daecore.setup.bootstrap._settings_plan import settings_changed

    stale = settings_changed(runtime_config)
    if stale:
        return _not_checked(f'the approved settings changed: {stale}')
    target = select_runtime(home()).require_target()
    digest = _authority_digest()
    await_health_record(runtime_config.config)
    with yield_operation_admission():
        if target is None or Path(sys.prefix).resolve() == target.resolve():
            result = _inspect(runtime_config.config, sys.stdout)
        else:
            try:
                result = _inspect_in(target, digest)
            except UnfinishedCheck as exc:
                return _not_checked(f'the check did not finish in the runtime that serves agents: {exc}')
    # Reacquire bootstrap's admission before accepting the proof. A queued
    # runtime change may complete while that admission is being returned.
    unchanged = (not settings_changed(runtime_config)
                 and (select_runtime(home()).require_target(), _authority_digest()) == (target, digest))
    return result if unchanged else _not_checked('the runtime or settings changed while the check ran')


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
    output, screen = io.StringIO(), sys.stderr
    with redirect_stdout(output), redirect_stderr(output):
        result = _inspect(load_daemon_config(), screen)
    validate()
    step = {name: value for name, value in asdict(result).items() if name in _ANSWER}
    term.emit_line(json.dumps({'step': step, 'text': output.getvalue()}))
    return result.rc
