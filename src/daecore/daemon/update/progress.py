"""What an update shows while it works: its steps in order, each with its time, and each failure told once.

The command begins the steps and its worker, a process of its own, goes on with them on the same row.
"""
from __future__ import annotations

import contextlib
import json
import sys
import tempfile
import time
from collections.abc import Iterator
from contextvars import ContextVar
from pathlib import Path
from typing import NamedTuple

from daecore import file_probe
from daecore._exclusive_lock import lock_fault
from daecore.relay_support.environment import SCREEN_HANDOFF, handoff_value


class Step(NamedTuple):
    """One part of an update: what it does while it runs, and what it has done."""

    running: str
    done: str


CHECK = Step('Checking the installation', 'Installation checked')
PAUSE = Step('Pausing Daecore', 'Daecore paused')
SAVE = Step('Saving a recovery copy', 'Recovery copy saved')
PREPARE = Step('Preparing the new version', 'New version prepared')
TEST = Step('Testing the new version', 'New version tested')
RESTART = Step('Restarting Daecore', 'Daecore restarted')
FINISH = Step('Finishing the installation', 'Installation finished')
"""The last step when nothing is to restart."""
RESTORE = Step('Restoring the previous version', 'Previous version restored')
RESUME = Step('Finishing the interrupted update', 'Interrupted update finished')

# What an update changes decides what some steps are called. The same version again is no new version, and an update of
# the stored data alone installs nothing.
_CALLED: dict[str, dict[Step, Step]] = {
    'version': {},
    'installation': {
        PREPARE: Step('Preparing the new installation', 'New installation prepared'),
        TEST: Step('Testing the new installation', 'New installation tested'),
        RESTORE: Step('Restoring the previous installation', 'Previous installation restored'),
    },
    'data': {
        PREPARE: Step('Updating the stored data', 'Stored data updated'),
        TEST: Step('Testing the installation', 'Installation tested'),
        RESTORE: Step('Restoring the previous data', 'Previous data restored'),
    },
}
_ORDER = (CHECK, PAUSE, SAVE, PREPARE, TEST, RESTART)
_PLACES = {step: place for place, step in enumerate(_ORDER, start=1)} | {FINISH: len(_ORDER)}
_START_SECONDS = 30.0
_TAKEOVER_SECONDS = 2.0


class ShownFailure(RuntimeError):
    """A failure the worker already showed where it happened."""


class _Numbered:
    """The steps of one update on this process's flow. Each that finishes leaves a row with its time."""

    def __init__(self, flow) -> None:
        self.flow = flow
        self.changes = 'version'
        self.warnings: list[dict[str, str]] = []
        self._current: tuple[Step, float] | None = None
        self._begun: set[Step] = set()
        self._undone = False

    def called(self, step: Step) -> Step:
        return _CALLED[self.changes].get(step, step)

    @property
    def current(self) -> tuple[Step, float] | None:
        """The step in progress and when it began, as ``time.time()``. Another stage on the flow ended it."""
        return self._current if self._current and self.flow.stage_label == self.called(self._current[0]).running else None

    def show(self, step: Step, detail: str | None = None, *, began: float | None = None) -> None:
        current = self.current
        if current is not None and current[0] == step:
            self.flow.describe(detail)
            return
        if step == RESTORE:
            # Without the new version there is nothing left to count, or to warn about.
            self._undone, self.warnings = True, []
        began = time.time() if began is None else began
        counted = step in _PLACES and not self._undone
        words = self.called(step)
        # A step that has its row already gets no second one.
        settled = None if step in self._begun else words.done
        self._current = (step, began)
        self._begun.add(step)
        self.flow.stage('apply', words.running, detail=detail, settled=settled,
                        numbered=f'step {_PLACES[step]} of {len(_ORDER)}' if counted else '',
                        began=time.monotonic() - (time.time() - began))

    def left(self) -> dict[str, object]:
        """What the other process needs to go on with these steps."""
        current = None if self._undone else self.current
        begun = self._begun - {current[0]} if current else self._begun
        return {'changes': self.changes, 'begun': sorted(step.running for step in begun), 'warnings': self.warnings,
                **({'step': current[0].running, 'began': current[1]} if current else {})}

    def go_on(self, state: dict) -> None:
        """Go on with the steps the other process :meth:`left`."""
        steps = {step.running: step for step in _PLACES}
        warnings = [{name: str(warning[name]) for name in ('label', 'detail', 'fix') if name in warning}
                    for warning in state['warnings']]
        began = float(state.get('began', 0))
        if state['changes'] in _CALLED:
            self.changes = state['changes']
        self._begun |= {steps[name] for name in state['begun'] if name in steps}
        self.warnings += warnings
        if state.get('step') in steps:
            self.show(steps[state['step']], began=began)


_STEPS: ContextVar[_Numbered | None] = ContextVar('daecore_update_steps', default=None)
# The step a failure belongs to; an update's worker reports one at a time.
_LAST = [CHECK]


@contextlib.contextmanager
def numbered(flow) -> Iterator[None]:
    """Show this update's steps on ``flow``, one after the other, with their number."""
    token = _STEPS.set(_Numbered(flow))
    try:
        yield
    finally:
        _STEPS.reset(token)


def show(step: Step, detail: str | None = None, *, began: float | None = None) -> None:
    """Name the work that runs now, or that ``began`` at an earlier ``time.time()``. Without numbered steps, as inside a
    setup, it is a plain row that leaves nothing."""
    from daecore import term

    _LAST[0], steps = step, _STEPS.get()
    with contextlib.suppress(OSError, ValueError):
        if steps is not None:
            steps.show(step, detail, began=began)
        else:
            term.step('info', _words(step), detail=detail, stream=sys.stdout)


def _words(step: Step) -> str:
    """What ``step`` does. Without numbered steps a setup changes the device, or a start finishes an earlier change."""
    steps = _STEPS.get()
    return (steps.called(step) if steps is not None else _CALLED['installation'].get(step, step)).running


def changes(what: str) -> None:
    """Name the steps for an update of the ``version``, of the same version's ``installation``, or of its ``data``."""
    if (steps := _STEPS.get()) is not None:
        steps.changes = what


def now(detail: str) -> None:
    """Say what the current step does now."""
    steps = _STEPS.get()
    current = steps.current if steps is not None else None
    if current is not None:
        steps.show(current[0], detail)


def warn(label: str, detail: str, fix: str | None = None) -> None:
    """Warn about the new version. With numbered steps that waits for :func:`tell_warnings`, because a warning belongs
    directly above the result."""
    from daecore import term

    steps = _STEPS.get()
    if steps is not None:
        steps.warnings.append({'label': label, 'detail': detail} | ({'fix': fix} if fix else {}))
    else:
        term.step('warn', label, detail=detail, fix=fix, stream=sys.stdout)


def tell_warnings() -> None:
    """Write the warnings that waited, set apart from what stands above them."""
    from daecore import term

    steps = _STEPS.get()
    if steps is None or not steps.warnings:
        return
    term.emit_line('', stream=sys.stdout)
    for warning in steps.warnings:
        term.step('warn', persistent=True, stream=sys.stdout, **warning)


def show_failure(exc: BaseException) -> None:
    """Tell a failure once, on the step it stopped, instead of a traceback,
    and keep an unexpected failure's traceback in the crash log."""
    from daecore import term
    from daecore.observability.crash_log import write_crash_log

    label, elapsed = _stopped(_LAST[0])
    if isinstance(exc, ShownFailure):
        return
    repairable = _repairable(exc)
    with contextlib.suppress(OSError, ValueError):
        term.step('fail', label, elapsed=elapsed, stream=sys.stdout, **(repairable or {'detail': term.reason(exc)}))
    # A failure re-told from an interrupted run has no traceback to keep.
    if repairable is None and exc.__traceback__ is not None:
        write_crash_log(exc, ['update'])


def fail(detail: str, fix: str | None = None, *, otherwise: Step = CHECK) -> None:
    """Tell what stopped the update in the command itself, on the step in progress or else on ``otherwise``."""
    from daecore import term

    label, elapsed = _stopped(otherwise)
    term.step('fail', label, detail=detail, fix=fix, elapsed=elapsed, stream=sys.stderr)


def _repairable(exc: BaseException) -> dict[str, str] | None:
    """The words for a fault that is a person's to repair: with its fix, and without a crash log."""
    from daecore.private_files import ControlCustodyError, custody_refusal

    if isinstance(exc, ControlCustodyError):
        problem, remedy = custody_refusal(exc)
        return {'detail': problem, 'path': exc.path, 'fix': f'{remedy}, then run daecore update'}
    fault = lock_fault(exc)
    return None if fault is None else {'detail': fault.problem, 'fix': fault.action}


def _stopped(otherwise: Step) -> tuple[str, str | None]:
    """What the step in progress is called and how long it ran, or the words of ``otherwise`` without one. The step
    leaves the row, so that nothing calls it done."""
    from daecore import term

    steps = _STEPS.get()
    current = steps.current if steps is not None else None
    if current is None:
        return _words(otherwise), None
    label = _words(current[0])
    with contextlib.suppress(OSError, ValueError):
        steps.flow.drop_stage()
    return label, term.fmt_secs(max(0.0, time.time() - current[1]))


# From the command to its worker and back.

class _Lease:
    """The steps, lent to a worker process until it ends. ``row`` is the one file that both write: the worker says
    there that it can draw, and later which step it leaves in progress."""

    def __init__(self, steps: _Numbered | None, row: Path) -> None:
        self._steps, self._row = steps, row

    @property
    def handoff(self) -> dict[str, str]:
        """The settings that let the worker go on with the steps. Empty when this process numbers none."""
        if self._steps is None:
            return {}
        return {SCREEN_HANDOFF: json.dumps({'row': str(self._row), **self._steps.left(), 'warnings': []})}

    @contextlib.contextmanager
    def drawn_by(self, worker) -> Iterator[None]:
        """Leave the terminal to ``worker`` until it ends. The step goes on here until the worker can draw it: a
        process takes a second or two to start, and the row would vanish meanwhile. Another release never says so."""
        from daecore import term

        if self._steps is not None:
            until = time.monotonic() + _START_SECONDS
            while worker.poll() is None and not file_probe.path_exists(self._row) and time.monotonic() < until:
                time.sleep(.02)
            self._steps.flow.drop_stage()
        with term.suspend_live_output(stream=sys.stdout):
            self._row.unlink(missing_ok=True)
            yield
        if self._steps is not None:
            # A worker that stopped early left nothing to go on with.
            with contextlib.suppress(OSError, ValueError, KeyError, TypeError, AttributeError):
                self._steps.go_on(json.loads(self._row.read_text(encoding='utf-8')))


@contextlib.contextmanager
def lent() -> Iterator[_Lease]:
    """The terminal and the numbered steps, for a worker process that goes on with them."""
    with tempfile.TemporaryDirectory(prefix='daecore-screen-', ignore_cleanup_errors=True) as folder:
        yield _Lease(_STEPS.get(), Path(folder) / 'row')


@contextlib.contextmanager
def worker_screen(stream) -> Iterator[None]:
    """The worker's one row on ``stream``: the command's numbered steps when it handed them over, and otherwise a
    plain one. Models report on standard output and indexing on standard error, and both use this row."""
    from daecore import term

    state = _handed_over()
    if state is None:
        with term.ChildFlow(stream=stream):
            yield
        return
    row = Path(state['row'])
    _take_row(row)
    # The command's first second passed long ago, so the row shows at once.
    with term.lifecycle(None, stream=stream, started=time.monotonic() - 60) as flow, numbered(flow):
        steps = _STEPS.get()
        with contextlib.suppress(ValueError, KeyError, TypeError, AttributeError):
            steps.go_on(state)
        try:
            yield
        finally:
            _give_back(row, steps)
            flow.hand_over()


def _handed_over() -> dict | None:
    try:
        state = json.loads(handoff_value(SCREEN_HANDOFF) or '')
    except ValueError:
        return None
    return state if isinstance(state, dict) and isinstance(state.get('row'), str) else None


def _take_row(row: Path) -> None:
    """Tell the command that this process can draw, and wait until its row is gone."""
    with contextlib.suppress(OSError):
        row.touch()
        until = time.monotonic() + _TAKEOVER_SECONDS
        while file_probe.path_exists(row) and time.monotonic() < until:
            time.sleep(.01)


def _give_back(row: Path, steps: _Numbered) -> None:
    """Leave the step in progress and the warnings to the command, which finishes both."""
    with contextlib.suppress(OSError):
        row.write_text(json.dumps(steps.left()), encoding='utf-8')


__all__ = [
    'CHECK',
    'FINISH',
    'PAUSE',
    'PREPARE',
    'RESTART',
    'RESTORE',
    'RESUME',
    'SAVE',
    'ShownFailure',
    'Step',
    'TEST',
    'changes',
    'fail',
    'lent',
    'now',
    'numbered',
    'show',
    'show_failure',
    'tell_warnings',
    'warn',
    'worker_screen',
]
